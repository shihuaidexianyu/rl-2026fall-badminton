"""Bounded reward, rollout, bootstrap and gradient checks on a contact checkpoint.

    python code/check_pipeline.py --headless --checkpoint /abs/model.pt --output /abs/new_check_dir

Uses 32 envs and 16 updates by default. This checks warmup mechanics, not match skill.
"""
import argparse
import json
import math
import datetime
import sys
from pathlib import Path
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="A current-format checkpoint with contact ability")
parser.add_argument("--output", type=Path, required=True, help="New directory for JSON/event diagnostics")
parser.add_argument("--log_root", type=Path, default=Path("logs/rsl_rl"))
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--iterations", type=int, default=16)
parser.add_argument("--seed", type=int, default=44123)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 4 or args.iterations < 1:
    parser.error("--num_envs must be at least 4 and --iterations must be positive")
if not Path(args.checkpoint).is_file():
    parser.error("checkpoint does not exist")
args.output = args.output.expanduser().resolve()
args.output.mkdir(parents=True, exist_ok=False)
app = AppLauncher(args).app

import gymnasium as gym
import torch
import rsl_rl.runners.on_policy_runner
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from tensordict import TensorDict

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.checkpoint import install_saved_config
from badmintonlab_game import observations, rewards
from badmintonlab_game.policy import PipelinePPO, PipelineRunner

OUT = args.output
CHECKPOINT = Path(args.checkpoint).expanduser().resolve()
RUN = args.log_root.expanduser().resolve() / "pipeline_checks" / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
torch.set_num_threads(4)
torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
rsl_rl.runners.on_policy_runner.PipelinePPO = PipelinePPO
results = {'passed': False, 'seed': args.seed, 'num_envs': args.num_envs, 'checkpoint': str(CHECKPOINT), 'run_dir': str(RUN), 'updates': [],
           'optimizer_steps': [], 'events': {}, 'max_errors': {}, 'phase': 'fall_probe'}
event_file = (OUT / 'events.jsonl').open('w')
env = None


def close(actual, expected, name, atol=3e-5):
    error = float((actual.float() - expected.float()).abs().max()) if actual.numel() else 0.0
    results['max_errors'][name] = max(results['max_errors'].get(name, 0.0), error)
    torch.testing.assert_close(actual, expected.to(actual), atol=atol, rtol=2e-5, msg=name)


def count(name, mask):
    results['events'][name] = results['events'].get(name, 0) + int(mask.sum())


def dump():
    (OUT / 'live_summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')


try:
    install_saved_config("BadmintonLab-Pipeline-v4", CHECKPOINT)
    spec = gym.spec("BadmintonLab-Pipeline-v4")
    cfg = spec.kwargs["env_cfg_entry_point"].copy()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.lesson = 5
    cfg.adaptive_curriculum = False
    cfg.contact_warmup = True
    cfg.contact_warmup_level = 0.
    cfg.incoming_velocity_min = cfg.incoming_velocity_max = (0., 0., 0.)
    cfg.log_dir = str(RUN)
    agent = spec.kwargs["rsl_rl_cfg_entry_point"].copy()
    agent.seed = args.seed
    agent.algorithm.num_learning_epochs = 5
    agent.algorithm.num_mini_batches = 4
    agent.num_steps_per_env = 24
    agent.algorithm.learning_rate = 1e-5
    agent.save_interval = 8
    agent.run_name = 'live_reward_gradient_audit'
    env = RslRlVecEnvWrapper(gym.make('BadmintonLab-Pipeline-v4', cfg=cfg), clip_actions=agent.clip_actions)
    runner = PipelineRunner(env, agent.to_dict(), log_dir=str(RUN), device=agent.device)
    runner.load(str(CHECKPOINT), load_optimizer=False, restore_rng=False)
    runner.current_learning_iteration = 0
    runner.alg.learning_rate = 1e-5
    for group in runner.alg.optimizer.param_groups:
        group['lr'] = 1e-5
    runner.alg.clamp_action_std()
    env.reset()
    dump_yaml(str(RUN / 'params/env.yaml'), cfg)
    dump_yaml(str(RUN / 'params/agent.yaml'), agent)
    base, alg = env.unwrapped, runner.alg
    episode = torch.zeros(base.num_envs, dtype=torch.long, device=base.device)
    latest = {}
    updated_parameters = set()
    original_task = rewards.update_task

    def task_probe(e):
        before = {name: getattr(e, name).clone() for name in (
            'reward_components', 'fault_rewarded', 'legal_rewarded', 'command_scored',
            'contact_reward_paid', 'quality_reward_paid', 'successful_commands', 'ready_seen',
            'stable_time', 'previous_potential', 'previous_racket_distance', 'holding',
            'hold_good_steps', 'hold_total_steps', 'foot_air_time', 'foot_contact_time', 'step_reward_paid')}
        success, fell = original_task(e)
        fault = e.double_fault | e.serve_fault | e.net_fault | e.out_fault
        # Oracle for discrete events, independent of shaping and success helper functions.
        eligible_contact = (e.hit_seen & (e.contact_count == 1) & e.grounded_hit & e.hit_ready
                            & e.ready_seen & ((e.hit_time - e.deadline).abs() <= .08 + 1e-6)
                            & (e.hit_position_error <= .15 + 1e-6) & ~fault & ~fell)
        new_fault = fault & ~before['fault_rewarded']
        expected_contact = 4.0 * (e.hit_event & eligible_contact)
        expected_contact -= (before['contact_reward_paid'] + expected_contact) * new_fault
        impulse = e.measured_impulse
        goal = e.target_delta_v * e.cfg.shuttle_mass
        angle = torch.rad2deg(torch.acos(((impulse * goal).sum(-1) /
                   (impulse.norm(dim=-1) * goal.norm(dim=-1)).clamp_min(1e-9)).clamp(-1, 1)))
        magnitude = (impulse.norm(dim=-1) - goal.norm(dim=-1)).abs() / goal.norm(dim=-1).clamp_min(1e-8)
        q = torch.exp(-((e.hit_time - e.deadline).abs() / .08).square())
        q *= torch.where(e.lesson_table.direction_required[e.lesson], torch.exp(-(angle / 10).square()),
                     .5 + .5 * torch.exp(-(angle / 30).square()))
        q *= torch.where(e.lesson_table.magnitude_required[e.lesson], torch.exp(-(magnitude / .2).square()),
                     .5 + .5 * torch.exp(-(magnitude / .5).square()))
        expected_quality = 8 * q * e.contact_end_event * eligible_contact * ~e.contact_open
        expected_quality -= (before['quality_reward_paid'] + expected_quality) * new_fault
        expected_rule = 4.0 * (e.legal_return & ~fault & ~before['legal_rewarded']) - 4.0 * new_fault
        full_tail = e.clock >= e.deadline + torch.where(e.require_hit, e.hit_tail, .3) - 1e-6
        # 击球结果已定、接触结束且重新稳定 0.3 s 时提前结算（stable_time 已是本步更新后的值）
        early = (e.require_hit & e.rule_resolved & ~e.contact_open
                 & (e.clock >= e.deadline + .6 - e.physics_dt * .1) & (e.stable_time >= .3 - 1e-6))
        settled = ~before['command_scored'] & (full_tail | early)
        succeeded = e.successful_commands > before['successful_commands']
        expected_settlement = 8.0 * succeeded - 4.0 * (settled & ~succeeded & ~e.recovery_command)
        delta = e.reward_components - before['reward_components']
        totals = results.setdefault('phase_totals', {}).setdefault(results['phase'],
                    {'task_components': [0.] * 5, 'manager_terms': {}})
        for i, value in enumerate(delta.sum(0).tolist()):
            totals['task_components'][i] += value
        for index, (name, expected) in enumerate((('contact', expected_contact), ('quality', expected_quality),
                                                 ('rule', expected_rule), ('settlement', expected_settlement))):
            close(delta[:, index], expected, 'event_' + name, atol=5e-5)
        # Recompute continuous shaping from the physical state and the previous
        # step, including the common feedback window for misses and contacts.
        root = e.robot.data.root_pos_w - e.scene.env_origins
        distance = (root[:, :2] - e.stand_target).norm(dim=-1)
        speed = e.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        angular = e.robot.data.root_ang_vel_w.norm(dim=-1)
        tilt = torch.acos((-e.robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
        support = observations.foot_support(e).any(-1)
        racket = e.scene.sensors['racket_ground_contact_0'].data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1) > 3
        stable = ((distance <= .200001) & (speed <= .250001) & (angular <= .500001)
                  & (e.robot.data.projected_gravity_b[:, 2] <= -math.cos(math.pi/12)) & support & ~racket)
        close(e.stable_time, torch.where(stable, before['stable_time'] + e.step_dt, 0.), 'stable_duration')
        quality = torch.exp(-(distance/.2)**2 - (speed/.25)**2 - (angular/.5)**2
                            - ((tilt-math.pi/36).clamp_min(0)/(math.pi/18))**2) * support * ~racket
        eps = e.physics_dt * .1
        moving = ~before['command_scored']
        timely = e.clock <= e.deadline + eps
        ready = moving & timely & (e.stable_time >= .3-1e-6) & ~before['ready_seen']
        potential = 1 - (distance/e.initial_distance.clamp_min(.5)).clamp(0, 1)
        expected_shaping = rewards.MOVE_POTENTIAL_WEIGHT * (potential-before['previous_potential']) * moving * timely
        holding_before_settlement = before['holding'] | (ready & ~e.require_hit)
        holding_before_settlement |= e.hit_seen & ~e.contact_open & (e.clock >= e.hit_time+.12-eps)
        feedback = torch.where(e.require_hit, e.clock >= e.deadline+.2-eps, holding_before_settlement)
        expected_shaping += e.step_dt * (quality + stable.float()
                                - .5*(1-torch.exp(-(angular/.5)**2)) - .5*racket.float()) * feedback
        expected_shaping += e.step_dt/.6 * quality * moving * timely * (e.clock >= e.deadline-.6-eps)
        expected_shaping += 2 * ready
        fraction = ((e.clock-e.command_issue)/(e.command_budget-.3).clamp_min(.1)).clamp(0, 1)
        expected_shaping -= .25*e.step_dt * (potential-fraction).abs() * moving * timely * (e.initial_distance > .2)
        racket_distance = (e.robot.data.body_pos_w[:, e.sweet_id]-e.scene.env_origins-e.strike_target).norm(dim=-1)
        expected_shaping += (4*(before['previous_racket_distance']-racket_distance)
                           +2*e.step_dt/(1+(racket_distance/.4)**2)) * moving * timely * e.require_hit * ~e.hit_seen
        landed = observations.foot_support(e) & (before['foot_air_time'] > 0)
        air = (before['foot_air_time']*e.step_dt-.05).clamp(0, .3)
        step = e.cfg.step_reward_weight * (landed*air).sum(-1) * moving * timely * (distance > .200001)
        expected_shaping += torch.minimum(step, (e.cfg.step_reward_cap-before['step_reward_paid']).clamp_min(0))
        need = moving & timely & (distance > .200001)
        fast = speed > .05
        cosine = (e.robot.data.root_lin_vel_w[:, :2]*(e.stand_target-root[:, :2])).sum(-1)/(speed*distance).clamp_min(1e-6)
        expected_shaping += e.step_dt*e.cfg.direction_reward_weight*cosine*fast*need
        expected_shaping -= e.step_dt*e.cfg.stall_penalty*(~fast)*need
        to_target = e.stand_target-root[:, :2]
        v_ref = to_target/distance.clamp_min(1e-6)[:, None]*(2*(distance-.1)).clamp(0, e.cfg.velocity_tracking_speed)[:, None]
        v_err = (e.robot.data.root_lin_vel_w[:, :2]-v_ref).square().sum(-1)
        expected_shaping += e.step_dt*e.cfg.velocity_tracking_weight*torch.exp(-v_err/e.cfg.velocity_tracking_sigma)*need
        feet_down = observations.foot_support(e)
        air_now = torch.where(feet_down, 0., before['foot_air_time']+1)
        contact_now = torch.where(feet_down, before['foot_contact_time']+1, 0.)
        mode = torch.where(feet_down, contact_now, air_now)*e.step_dt
        single = feet_down.sum(-1) == 1
        expected_shaping += e.step_dt*e.cfg.single_stance_weight*torch.where(single[:, None], mode, 0.).amin(-1).clamp(max=.4)*need
        settle = moving & timely & (distance <= .200001) & feet_down.all(-1)
        expected_shaping += e.step_dt*e.cfg.settle_weight*torch.exp(-(speed/.25)**2)*settle
        expected_shaping += e.step_dt*e.cfg.survival_reward*(~fell)
        expected_shaping -= e.cfg.fall_penalty*fell
        close(delta[:, 4], expected_shaping, 'continuous_shaping', atol=1e-4)
        close(delta.sum(-1), e.step_task_reward, 'task_breakdown', atol=6e-5)
        assert (e.contact_reward_paid <= 4 + 1e-5).all(), 'Repeated contact bonus'
        assert (e.quality_reward_paid <= 8 + 1e-5).all(), 'Repeated quality bonus'
        assert not ((delta[:, 1] > 0) & e.contact_open).any(), 'Quality before contact ended'
        expected_fall = ((e.robot.data.root_pos_w[:, 2] - e.scene.env_origins[:, 2]) < .45)
        expected_fall |= e.robot.data.projected_gravity_b[:, 2] > -.70710678
        assert torch.equal(fell, expected_fall)
        metric_hold = e.holding & (before['command_scored'] | settled)
        close(e.hold_total_steps-before['hold_total_steps'], metric_hold.float(), 'hold_metric_window')
        close(e.hold_good_steps-before['hold_good_steps'], (stable & metric_hold).float(), 'hold_quality_window')
        count('contact_bonus', delta[:, 0] > 0)
        count('quality_bonus', delta[:, 1] > 0)
        count('revoked_bonus', (delta[:, 0] < 0) | (delta[:, 1] < 0))
        count('first_fault_penalty', new_fault)
        count('legal_reward', expected_rule > 0)
        count('settled_success', succeeded)
        count('settled_failure', expected_settlement < 0)
        count('fall_penalty', fell)
        changed = (delta[:, :4].abs().sum(-1) > 1e-6) | fell | (e.ready_seen & ~before['ready_seen'])
        for i in changed.nonzero().flatten().tolist():
            event_file.write(json.dumps({'phase': results['phase'], 'env': i, 'episode': int(episode[i]),
                'clock': float(e.clock[i]), 'command': int(e.issued_commands[i]), 'deadline': float(e.deadline[i]),
                'contact_count': int(e.contact_count[i]), 'contact_open': bool(e.contact_open[i]),
                'hit_ready': bool(e.hit_ready[i]), 'grounded_hit': bool(e.grounded_hit[i]),
                'time_error': float(e.time_error[i]), 'position_error': float(e.hit_position_error[i]),
                'stable_time': float(e.stable_time[i]), 'fault': bool(fault[i]),
                'reward_components': delta[i].tolist(), 'task_reward': float(e.step_task_reward[i]),
                'succeeded': bool(succeeded[i]), 'fell': bool(fell[i])}) + '\n')
        latest['task'] = e.step_task_reward.clone()
        latest['fell'] = fell.clone()
        return success, fell

    rewards.update_task = task_probe
    original_forces = base._apply_ball_forces

    def forces_probe():
        previous = base.released.clone()
        result = original_forces()
        released = base.released & ~previous
        if released.any():
            target_ticks = (base.deadline[released] / base.physics_dt).round().long() - round(.23 / base.physics_dt)
            assert torch.equal(base.physics_ticks[released], target_ticks), 'Ball released on the wrong physics tick'
            results['max_errors']['release_physics_tick'] = 0
            count('ball_release', released)
        return result

    base._apply_ball_forces = forces_probe
    original_reward = base.reward_manager.compute

    def reward_probe(dt):
        actual = original_reward(dt)
        terms = base.reward_manager._step_reward * dt
        totals = results['phase_totals'][results['phase']]['manager_terms']
        for name, value in zip(base.reward_manager._term_names, terms.sum(0).tolist()):
            totals[name] = totals.get(name, 0.) + value
        close(terms.sum(-1), actual, 'manager_sum')
        index = base.reward_manager._term_names.index('task')
        close(terms[:, index], latest['task'], 'manager_task_dt')
        close(base.action_manager.action, latest['sampled_action'], 'action_reaches_environment')
        assert (terms[:, [i for i in range(terms.shape[1]) if i != index]] <= 1e-7).all()
        robot = base.robot.data
        effort_scale = robot.joint_effort_limits * robot.joint_vel_limits
        effort_scale = torch.where(torch.isfinite(effort_scale) & (effort_scale > .001), effort_scale, 1000.)
        limits = robot.soft_joint_pos_limits
        history = base.scene.sensors['racket_ground_contact_0'].data.force_matrix_w_history.norm(dim=-1).amax(-1)
        ground = (history > 3).all(dim=1).any(dim=-1) * (history[:, 0].amax(-1)/10).clamp(0, 1)
        regularizers = {
            'upright': -robot.projected_gravity_b[:, :2].square().sum(-1),
            'power': -1.5*((robot.applied_torque*robot.joint_vel).abs()/effort_scale).sum(-1),
            'action_rate': -.05*(base.action_manager.action-base.action_manager.prev_action).square().sum(-1),
            'joint_limits': -2*((limits[..., 0]-robot.joint_pos).clamp_min(0)
                                +(robot.joint_pos-limits[..., 1]).clamp_min(0)).sum(-1),
            'racket_ground': -2*ground,
        }
        for name, expected in regularizers.items():
            i = base.reward_manager._term_names.index(name)
            close(terms[:, i], expected*dt, 'regularizer_' + name)
        latest['reward'] = (rewards.clip_living_reward(actual, base.cfg.fall_penalty, latest['fell'])
              if base.cfg.only_positive_rewards else actual.clone())
        return actual

    base.reward_manager.compute = reward_probe
    original_termination = base.termination_manager.compute

    def termination_probe():
        actual = original_termination()
        close(base.termination_manager.terminated.float(), latest['fell'].float(), 'fall_termination')
        expected_timeout = (torch.isfinite(base.window_end)
                            & (base.physics_ticks.double() >= (base.window_end.double() / base.physics_dt).round()))
        expected_timeout |= base.episode_length_buf >= base.max_episode_length
        assert torch.equal(base.termination_manager.time_outs, expected_timeout)
        latest['terminal_ids'] = (expected_timeout & ~latest['fell']).nonzero().flatten()
        latest['terminal_obs'] = observations.critic_observation(base)[latest['terminal_ids']].clone()
        return actual

    base.termination_manager.compute = termination_probe
    original_log = base._episode_log

    def log_probe(ids, success, fell):
        episode[ids] += 1
        count('completed_episodes', torch.ones_like(ids, dtype=torch.bool))
        count('timeout_episodes', ~fell[ids])
        result = original_log(ids, success, fell)
        return result

    base._episode_log = log_probe
    original_act = alg.act

    def act_probe(obs):
        latest['input_observations'] = obs.clone()
        if alg.storage.step == 0:
            latest['rollout_weights'] = {name: parameter.detach().clone()
                                        for name, parameter in alg.policy.named_parameters()}
        actions = original_act(obs)
        latest['sampled_action'] = actions.clone()
        latest['old_value'] = alg.transition.values.clone()
        latest['old_log_prob'] = alg.transition.actions_log_prob.clone()
        return actions

    alg.act = act_probe
    original_step = alg.process_env_step

    def step_probe(obs, reward, dones, extras):
        index = alg.storage.step
        close(reward, latest['reward'], 'wrapper_reward')
        expected = reward.clone()
        ids = extras['terminal_ids']
        assert torch.equal(ids, latest['terminal_ids'])
        if len(ids):
            close(extras['terminal_obs']['critic'], latest['terminal_obs'], 'terminal_before_reset')
            terminal = TensorDict(extras['terminal_obs'], batch_size=[len(ids)])
            expected[ids] += alg.gamma * alg.policy.evaluate(terminal).squeeze(-1)
            count('terminal_bootstraps', torch.ones_like(ids, dtype=torch.bool))
        original_step(obs, reward, dones, extras)
        close(alg.storage.rewards[index, :, 0], expected, 'storage_reward_bootstrap')
        close(alg.storage.dones[index, :, 0].float(), dones.float(), 'storage_dones')
        for key, expected_obs in latest['input_observations'].items():
            close(alg.storage.observations[index][key], expected_obs, 'storage_pre_action_' + key)
        close(alg.storage.actions[index], latest['sampled_action'], 'storage_actions')
        close(alg.storage.values[index], latest['old_value'], 'storage_old_value')
        close(alg.storage.actions_log_prob[index, :, 0], latest['old_log_prob'], 'storage_old_log_prob')
        assert not alg.storage.observations[index].requires_grad

    alg.process_env_step = step_probe
    original_returns = alg.compute_returns

    def returns_probe(obs):
        for name, parameter in alg.policy.named_parameters():
            assert torch.equal(parameter, latest['rollout_weights'][name]), 'Weights changed during rollout: ' + name
        results['rollouts_without_weight_mutation'] = results.get('rollouts_without_weight_mutation', 0) + 1
        original_returns(obs)
        storage = alg.storage
        r, v, done = (tensor.detach().cpu().double() for tensor in (storage.rewards, storage.values, storage.dones))
        last = alg.policy.evaluate(obs).detach().cpu().double()
        advantage = torch.zeros_like(last)
        reference = torch.zeros_like(v)
        for t in range(len(r)-1, -1, -1):
            alive = 1 - done[t]
            delta = r[t] + alg.gamma * alive * (last if t == len(r)-1 else v[t+1]) - v[t]
            advantage = delta + alg.gamma * alg.lam * alive * advantage
            reference[t] = advantage + v[t]
        close(storage.returns.cpu(), reference.float(), 'gae_returns', atol=1e-4)
        advantages = reference - v
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        close(storage.advantages.cpu(), advantages.float(), 'gae_advantages', atol=1e-4)
        assert torch.isfinite(storage.observations['policy']).all()
        assert torch.isfinite(storage.observations['critic']).all()
        latest['update_reference'] = {
            'observations': storage.observations.flatten(0, 1).clone(),
            'actions': storage.actions.flatten(0, 1).clone(),
            'old_log_prob': storage.actions_log_prob.flatten().clone(),
            'advantages': storage.advantages.flatten().clone(),
            'returns': storage.returns.flatten().clone(),
        }

    alg.compute_returns = returns_probe
    names = dict(alg.policy.named_parameters())
    before_optimizer = {}

    def pre_optimizer(optimizer, args, kwargs):
        before_optimizer.clear()
        stats = {'actor_grad_norm': 0., 'critic_grad_norm': 0., 'std_grad_norm': 0., 'lr': optimizer.param_groups[0]['lr']}
        for name, parameter in names.items():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            group = 'actor' if name.startswith('actor.') else 'critic' if name.startswith('critic.') else 'std'
            stats[group + '_grad_norm'] += float(parameter.grad.square().sum())
            before_optimizer[name] = parameter.detach().clone()
        for key in ('actor_grad_norm', 'critic_grad_norm', 'std_grad_norm'):
            stats[key] = math.sqrt(stats[key])
            assert stats[key] > 0 and math.isfinite(stats[key]), stats
        assert math.sqrt(sum(stats[key]**2 for key in ('actor_grad_norm', 'critic_grad_norm', 'std_grad_norm'))) <= 1.0001
        latest['optimizer_stats'] = stats

    def post_optimizer(optimizer, args, kwargs):
        stats = latest['optimizer_stats']
        for group in ('actor', 'critic', 'std'):
            stats[group + '_max_change'] = 0.
        for name, parameter in names.items():
            assert torch.isfinite(parameter).all(), name
            change = float((parameter.detach() - before_optimizer[name]).abs().max())
            group = 'actor' if name.startswith('actor.') else 'critic' if name.startswith('critic.') else 'std'
            stats[group + '_max_change'] = max(stats[group + '_max_change'], change)
            if change > 0:
                updated_parameters.add(name)
        assert stats['actor_max_change'] > 0 and stats['critic_max_change'] > 0
        results['optimizer_steps'].append(stats)

    alg.optimizer.register_step_pre_hook(pre_optimizer)
    alg.optimizer.register_step_post_hook(post_optimizer)
    original_update = alg.update

    def evaluate_reference():
        ref = latest['update_reference']
        actor_obs = alg.policy.actor_obs_normalizer(alg.policy.get_actor_obs(ref['observations']))
        alg.policy._update_distribution(actor_obs)
        ratio = (alg.policy.get_actions_log_prob(ref['actions']) - ref['old_log_prob']).exp()
        objective = torch.minimum(ratio * ref['advantages'], ratio.clamp(.8, 1.2) * ref['advantages']).mean()
        mse = (alg.policy.evaluate(ref['observations']).flatten() - ref['returns']).square().mean()
        return {'surrogate_objective': float(objective), 'critic_mse': float(mse)}

    def update_probe():
        with torch.no_grad():
            before = evaluate_reference()
        losses = original_update()
        with torch.no_grad():
            after = evaluate_reference()
        assert all(math.isfinite(value) for value in losses.values())
        results['updates'].append({'before': before, 'after': after, 'losses': losses})
        dump()
        return losses

    alg.update = update_probe
    # A labeled failure probe, separate from learning: tilt four robots and check true terminal reward/storage.
    ids = torch.arange(4, device=base.device)
    root = base.robot.data.root_state_w[ids].clone()
    root[:, 3:7] = torch.tensor([math.cos(math.pi/6), math.sin(math.pi/6), 0., 0.], device=base.device)
    base.robot.write_root_state_to_sim(root, env_ids=ids)
    with torch.inference_mode():
        obs = env.get_observations()
        obs, reward, dones, extras = env.step(alg.act(obs))
        alg.process_env_step(obs, reward, dones, extras)
    assert dones[ids].bool().all(), 'Tilt probe did not terminate'
    assert not torch.isin(ids, extras['terminal_ids']).any(), 'Fall must not bootstrap'
    results['fall_probe'] = {'terminated': int(dones[ids].sum()), 'rewards': reward[ids].tolist()}
    alg.storage.clear()
    with torch.inference_mode():
        env.reset()
    episode.zero_()
    results['phase'] = 'training'
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
    assert len(results['updates']) == args.iterations
    assert len(results['optimizer_steps']) == args.iterations * 5 * 4
    assert results['events'].get('contact_bonus', 0) > 0
    assert results['events'].get('quality_bonus', 0) > 0
    assert results['events'].get('terminal_bootstraps', 0) > 0
    results['updated_parameter_tensors'] = sorted(updated_parameters)
    results['surrogate_improved_updates'] = sum(item['after']['surrogate_objective'] > item['before']['surrogate_objective'] for item in results['updates'])
    results['critic_mse_improved_updates'] = sum(item['after']['critic_mse'] < item['before']['critic_mse'] for item in results['updates'])
    results['passed'] = True
    dump()
    print('[AUDIT] ' + json.dumps({key: value for key, value in results.items() if key not in ('updates', 'optimizer_steps')}, ensure_ascii=False))
except Exception:
    results['failure'] = traceback.format_exc()
    dump()
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    app.app.post_quit(1)
    raise
finally:
    event_file.close()
    if env is not None:
        env.close()
    app.close()
