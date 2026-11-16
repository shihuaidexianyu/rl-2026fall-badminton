"""Isaac App内严格准备课检查；所有门槛与能力考试分开记录。"""
import hashlib
import json
import subprocess

import numpy as np
import torch
from tensordict import TensorDict
from isaaclab.managers import ObservationManager
import carb.settings

from badmintonlab_game.tasks.manager_based.badmintonlab_game import player_cfg, pipeline_terms
from badmintonlab_game.tasks.manager_based.badmintonlab_game.strict_hold_cfg import StrictHoldCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.strict_hold_env import StrictHoldEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.strict_hold_state import PRE, WAIT, HOLD
from badmintonlab_game.tasks.manager_based.badmintonlab_game.recovery_cfg import RecoveryCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.recovery_env import RecoveryEnv
from ground_command_run import EngineLogGuard, physics_signature


def _freeze(a, env, policy, helpers):
    original, index = a.mode, a.fixture_indices
    # 原冻结检查器负责完整manifest/初态/延迟/刷新证据；这里只选择冻结成员。
    a.mode = 'baseline' if a.num_envs == 192 else 'video'
    try:
        manifest = helpers['frozen_manifest'](env, policy)
    finally:
        a.mode, a.fixture_indices = original, index
    return manifest


def _zero_events(env):
    composers = [env.robot.instantaneous_wrench_composer, env.robot.permanent_wrench_composer]
    return (not bool(env.strict_hold.sent.any()) and not bool(env.applied_ticks.any())
        and not bool(env.push_force.any()) and not bool(env.push_torque.any())
        and all(not bool(c.composed_force_as_torch.any()) and not bool(c.composed_torque_as_torch.any()) for c in composers))


def _functional(env, policy, obs, guard):
    checks = {}; api = {}
    eligible = torch.empty(0, device=env.device, dtype=torch.long)
    for step in range(500):
        obs, reward, *_ = env.step(policy.act_inference(TensorDict(obs, [env.num_envs])))
        assert torch.isfinite(reward).all() and all(torch.isfinite(v).all() for v in obs.values())
        strict = env._strict_state()[0]
        eligible = ((env.strict_hold_lesson == 2) & (env.strict_hold.phase == WAIT) & strict).nonzero().flatten()
        if len(eligible):
            break
        if step % 50 == 0:
            guard.check()
    if not len(eligible):
        raise RuntimeError('10秒内未自然进入严格WAIT，不得绕过PRE')
    checks['natural_50_control_step_pre_gate'] = True
    api['natural_gate_control_step'] = step+1
    checks['mixed_reset_distribution'] = bool((env.reset_counts > 0).all())
    checks['no_push_or_recovery_event'] = _zero_events(env)
    # 实际根速度及位置阴性；时间仅移至边界用于API诊断，不作为考试。
    ids = torch.arange(3, device=env.device)
    env._reset_idx(ids)
    env.strict_hold_lesson[ids] = 2
    env.strict_hold.phase[ids] = torch.tensor([PRE, WAIT, HOLD], device=env.device)
    env.strict_hold.tick[0] = 499
    env.strict_hold.due_tick[1] = 999
    state = env.robot.data.root_state_w[ids].clone()
    state[:2, 7] = .5
    state[2, 0] += .6
    env.robot.write_root_state_to_sim(state, env_ids=ids)
    env.sim.forward(); env.scene.update(dt=.001)
    assert not bool(env._strict_state()[0][ids].any())
    checks['real_velocity_and_drift_negative_strict'] = True
    env.strict_hold_rows.clear()
    obs = env.observation_manager.compute()
    env.step(policy.act_inference(TensorDict(obs, [env.num_envs])))
    reasons = {row['id']: row['reason'] for row in env.strict_hold_rows if row['id'] in (0, 1, 2)}
    if reasons != {0: 1, 1: 2, 2: 6}:
        raise RuntimeError('真实PRE超时/WAIT失稳/HOLD漂移路径不符:'+str(reasons))
    checks['real_timeout_wait_drift_paths'] = True
    pending_force = torch.ones((1, 1, 3), device=env.device)
    for composer in (env.robot.instantaneous_wrench_composer, env.robot.permanent_wrench_composer):
        composer.set_forces_and_torques(forces=pending_force, body_ids=[0], env_ids=ids[:1], is_global=True)
        assert bool(composer.composed_force_as_torch.any())
    # 仅设置待施加wrench后reset；期间不推进物理，不施扰。
    env._reset_idx(ids[:1])
    checks['reset_clears_real_pending_wrench_and_event'] = _zero_events(env)
    api['real_state_negative_reasons'] = reasons
    guard.check()
    return checks, api


def _reward_fixture(env, helpers):
    if env.num_envs != 192:
        raise ValueError('奖励诊断固定192环境')
    check = helpers['clone_initial'](env, list(range(96)), list(range(96, 192)))
    env.strict_hold_lesson.fill_(2)
    ids = torch.arange(192, device=env.device)
    windows = torch.tensor([w*50 for w in (6, 20, 60, 120) for _ in range(24)]*2, device=env.device)
    waits = torch.randint(25, 76, (96,), device=env.device).repeat(2)
    env.strict_hold.reset(ids, waits, windows)
    env.window_index[:] = torch.tensor([j for j in range(4) for _ in range(24)]*2, device=env.device)
    env.window_end.fill_(float('inf'))
    return check


def _encode(a, frames, camera, probe):
    import imageio.v2 as imageio
    if not frames or not a.video:
        raise RuntimeError('缺少录像帧或目标路径')
    a.video.parent.mkdir(parents=True, exist_ok=True)
    temp = a.video.with_name(a.video.stem+'.partial.mp4')
    imageio.mimwrite(str(temp), frames, fps=30, codec='libx264', macro_block_size=None,
        output_params=['-pix_fmt', 'yuv420p', '-maxrate', '8M', '-bufsize', '16M', '-an'])
    probe.mark('encoding')
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(temp)],
                            capture_output=True, text=True, check=True)
    stream = json.loads(result.stdout)['streams'][0]
    if (stream['codec_name'] != 'h264' or stream['pix_fmt'] != 'yuv420p'
        or (stream['width'], stream['height']) != (1280, 720)
        or float(stream['duration']) > 15.001 or temp.stat().st_size > 32*1024**2):
        raise RuntimeError('录像格式/时长/大小超出约束')
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(temp), '-f', 'null', '-'], capture_output=True, check=True)
    temp.replace(a.video)
    return dict(video=str(a.video), video_sha256=hashlib.sha256(a.video.read_bytes()).hexdigest(),
        video_frames=len(frames), video_stream=stream, camera=camera, diagnostic_only=True,
        full_trial_success=None, clip_start_s=0., clip_end_s=len(frames)/30)


def run(a, probe, root, helpers):
    if a.mode not in ('functional', 'rewards', 'exam', 'contact', 'video'):
        raise ValueError('严格准备课未开放此mode')
    a.no_push = True
    contact = a.mode == 'contact'
    cfg = RecoveryCfg() if contact else StrictHoldCfg()
    cfg.scene.num_envs = a.num_envs; cfg.seed = a.seed
    cfg.evaluation = a.mode in ('exam', 'video', 'contact')
    cfg.recovery_replay = False
    cfg.recovery_window_s = a.window
    cfg.recovery_no_push = True
    cfg.recovery_diagnostics = contact
    if not contact:
        cfg.strict_hold_replay = a.mode == 'functional'
        cfg.strict_hold_diagnostics = True
        cfg.strict_hold_window_s = a.window
    cfg.episode_length_s = 132.
    if a.mode == 'video':
        camera = helpers['CAMERA']
        cfg.viewer.resolution = tuple(camera['resolution']); cfg.viewer.eye = tuple(camera['eye'])
        cfg.viewer.lookat = tuple(camera['lookat'])
    env = (RecoveryEnv if contact else StrictHoldEnv)(cfg, render_mode='rgb_array' if a.mode == 'video' else None)
    audit = None
    try:
        obs, _ = env.reset(); policy = helpers['policy_for'](obs, env)
        guard = EngineLogGuard(carb.settings.get_settings().get('/log/file'))
        checks = dict(interface=obs['policy'].shape == (a.num_envs, 206) and obs['critic'].shape == (a.num_envs, 238))
        masses = env.robot.root_physx_view.get_masses().sum(-1)
        checks['loaded_mass_matches_nominal_reference'] = bool(torch.isfinite(masses).all()
            and ((masses-31.83).abs() < .1).all())
        torch.testing.assert_close(ObservationManager({'policy': player_cfg.PipelineObsCfg()}, env).compute()['policy'], obs['policy'])
        original = pipeline_terms.actor_observation(env).clone(); critic = pipeline_terms.critic_observation(env).clone()
        env.recovery.due_tick += 1000; env.request_theta += .3
        torch.testing.assert_close(pipeline_terms.actor_observation(env), original, atol=0, rtol=0)
        torch.testing.assert_close(pipeline_terms.critic_observation(env), critic, atol=0, rtol=0)
        env.recovery.due_tick -= 1000; env.request_theta -= .3
        checks['future_not_in_actor_or_critic'] = True
        manifest = _freeze(a, env, policy, helpers) if cfg.evaluation else None
        if contact:
            from strict_contact_audit import ContactAudit
            audit = ContactAudit(env, root)
        pair_check = _reward_fixture(env, helpers) if a.mode == 'rewards' else None
        obs = env.observation_manager.compute(); starts = env.trial_id.cpu().numpy().copy()
        captured = {}; traces = []; signals = []; interventions = []; frames = []; next_frame = 0
        injected = torch.zeros(96, device=env.device, dtype=torch.bool) if a.mode == 'rewards' else None
        probe.mark('construction')
        api = {}
        with torch.inference_mode():
            if a.mode == 'functional':
                more, api = _functional(env, policy, obs, guard); checks.update(more)
            else:
                for step in range(6600 if a.mode == 'rewards' else (a.window+12)*50):
                    if a.mode == 'rewards':
                        # 同初态/延迟、相同指令的第二组，在自然进入HOLD后写入真实速度/位移阴性。
                        eligible = ((env.strict_hold.phase[:96] == HOLD) & (env.strict_hold.phase[96:] == HOLD)
                            & (env.trial_id[:96] == torch.as_tensor(starts[:96], device=env.device))
                            & (env.trial_id[96:] == torch.as_tensor(starts[96:], device=env.device))
                            & env._strict_state()[0][:96] & ~injected).nonzero().flatten()
                        if len(eligible):
                            ids = eligible+96
                            state = env.robot.data.root_state_w[ids].clone(); state[:, 7] = .5; state[:, 0] += .35
                            env.robot.write_root_state_to_sim(state, env_ids=ids)
                            env.sim.forward(); env.scene.update(dt=.001)
                            interventions.extend(dict(control_id=int(i), negative_id=int(i)+96, trace_index=step,
                                actual_root_velocity_x=.5, actual_root_offset_x=.35) for i in eligible.cpu().tolist())
                            injected[eligible] = True
                            obs = env.observation_manager.compute()
                    obs, reward, _, _, extras = env.step(policy.act_inference(TensorDict(obs, [env.num_envs])))
                    if not torch.isfinite(reward).all() or not all(torch.isfinite(v).all() for v in obs.values()):
                        raise RuntimeError('非有限物理观测或奖励')
                    for row in env.recovery_rows:
                        if row['id'] not in captured and row.get('trial_id') == int(starts[row['id']]):
                            captured[row['id']] = row
                    env.recovery_rows.clear()
                    if a.mode == 'rewards':
                        traces.append(extras['recovery_reward_trace'].numpy().copy())
                        signals.append(extras['strict_hold_signal_trace'].numpy().copy())
                    if step % 25 == 0:
                        guard.check()
                        if not contact and not _zero_events(env):
                            raise RuntimeError('严格准备课出现了施扰或恢复事件')
                    if a.mode == 'video':
                        now = (step+1)*.02
                        if now+1e-9 >= next_frame/30 and next_frame < 450:
                            image = env.render()
                            if image is None:
                                raise RuntimeError('视频没有图像')
                            while next_frame/30 <= now+1e-9 and next_frame < 450:
                                frames.append(np.asarray(image).copy()); next_frame += 1
                        if captured or next_frame == 450:
                            break
                    elif len(captured) == env.num_envs:
                        break
        guard.check(); checks['finite_engine_clean'] = True
        if a.mode != 'functional' and a.mode != 'video' and len(captured) != env.num_envs:
            raise RuntimeError('首试次没有完整结束，不得使用自动reset新试次补齐')
        if not contact:
            checks['no_push_or_recovery_event'] = _zero_events(env)
        if manifest:
            for i, row in captured.items():
                row['env_id'] = i
                row['source_fixture_id'] = manifest['rows'][i].get('source_fixture_id', manifest['rows'][i]['id'])
        report = dict(runtime_passed=all(checks.values()), checks=checks, api=api, rows=list(captured.values()),
            strict_hold_warmup=True, curriculum_passed=False, safe_promotion_allowed=False, window_s=a.window,
            recovery_report=env.recovery_report(), physics=physics_signature(env), schema=helpers['schema'](env, policy),
            environment_steps=env.control_steps_executed*env.num_envs,
            loaded_total_mass_kg=dict(min=float(masses.min()), max=float(masses.max()),
                margin_reward_reference=31.83, urdf_reference=31.82535778),
            input_manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest() if a.manifest else None,
            manifest_sha256=hashlib.sha256(a.out.with_suffix('.manifest.json').read_bytes()).hexdigest() if manifest else None,
            initialization_refresh=manifest.get('initialization_refresh') if manifest else None)
        probe.mark('simulation')
        if a.mode == 'contact':
            report['contact_audit'] = audit.finish(a.out.with_suffix('.contact.npz')); audit = None
            report['contact_environment'] = 'RecoveryEnv no_push diagnostic; not a preparation or recovery pass'
        if a.mode == 'exam':
            from queue_strict_hold_warmup import validate_strict_exam
            # 先独立计算，再交由队列以相同行定义复核。
            rows = report['rows']; count = len(rows)
            rate = sum(r['hold_good_steps'] for r in rows)/(count*a.window*50)
            passed = (sum(r['success'] for r in rows) >= int(np.ceil(.99*count))
                and not any(r['fall'] for r in rows) and rate >= .99
                and max(r['max_nonrecovery_bad_ticks'] for r in rows) <= 10
                and max(r['max_nonrecovery_drift'] for r in rows) <= .30)
            report['warmup_passed'] = passed
            report['metrics'] = validate_strict_exam(report, count=count)
        if a.mode == 'rewards':
            names = extras['recovery_reward_names']; signal_names = extras['strict_hold_signal_names']
            raw = a.out.with_suffix('.rewards.npz')
            np.savez_compressed(raw, trace=np.stack(traces), names=names, starts=starts,
                signals=np.stack(signals), signal_names=signal_names)
            report.update(reward_trace=str(raw), reward_trace_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                paired_interventions=interventions, pair_initial_state_check=pair_check,
                reward_diagnostic='four_window_same_initial_state_real_velocity_and_drift_negative')
        if a.mode == 'video':
            report.update(_encode(a, frames, helpers['CAMERA'], probe)); probe.mark('video_validation_and_write')
        return report
    finally:
        if audit is not None:
            audit.finish(a.out.with_suffix('.contact.partial.npz'))
        env.close()
