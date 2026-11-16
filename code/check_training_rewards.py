"""Isaac integration checks for the reviewed real-shuttle rewards (no policy training).

    source /personal_fast_storage/badminton/activate.sh
    python code/check_training_rewards.py

Uses original PhysX contacts plus explicitly staged rule/net/timeout boundaries.
"""

import os
import sys
import traceback

from isaaclab.app import AppLauncher

AppLauncher(headless=True)

import torch  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import (  # noqa: E402
    LearnerVecEnvWrapper,
)
from badmintonlab_game.tasks.manager_based.badmintonlab_game.training_env import (  # noqa: E402
    REWARD_TERMS,
    DualAgentBadmintonTrainEnv,
    DualAgentBadmintonTrainEnvCfg,
)
from isaaclab.utils.math import quat_apply  # noqa: E402

checks = 0


def check(name, condition, detail=""):
    global checks
    checks += 1
    if not bool(condition):
        raise AssertionError(f"{name}: {detail}")
    print(f"PASS {name} {detail}", flush=True)


def run(base, env):
    col = {name: i for i, name in enumerate(REWARD_TERMS)}
    zero = torch.zeros(base.num_envs, 23, device=base.device)
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_player_cfg import _heading_vector

    raw = base.obs_buf["player_0"]
    root = base.scene["robot_0"].data.root_pos_w - base.scene.env_origins
    expected_target = _heading_vector(raw[:, :2], base.command.racket_target - root)
    check(
        "actor sees the racket-center target used by shaping",
        torch.allclose(raw[:, 94:97], torch.where(base.command.active[:, None], expected_target, 0.0), atol=1e-6),
    )

    # Random control steps validate actual terminal boundaries and log snapshots.
    gen = torch.Generator(device=base.device).manual_seed(20)
    ended = 0
    retained = []
    for _ in range(100):
        phi = base._command_potential().clone()
        _, reward, _, extra = env.step(0.35 * torch.randn(zero.shape, device=base.device, generator=gen))
        ended += int(extra["rally_resolved"].sum())
        expected = base.cfg.progress_weight * (
            base.cfg.reward_gamma * torch.where(extra["rally_resolved"], 0.0, base._command_potential()) - phi
        )
        check_finite = torch.isfinite(reward).all() and torch.isfinite(base.reward_terms).all()
        if not check_finite:
            raise AssertionError("nonfinite actual environment reward")
        if not torch.allclose(base.reward_terms[:, col["progress"]], expected, atol=1e-6):
            raise AssertionError("potential/reset boundary differs from full-transition formula")
        if not torch.allclose(reward, base.reward_terms.sum(-1), atol=1e-6):
            raise AssertionError("reward != sum of parts")
        retained.append((reward.clone(), extra["log"]["Reward/total"]))
    check(
        "random actual steps: rewards finite, parts sum, potential includes true terminal boundaries",
        ended > 0,
        f"{ended} rule endings",
    )
    check("reward log snapshots survive subsequent buffer reuse", all(torch.equal(a, b) for a, b in retained))

    def stage_ball(position, velocity, last=0, valid_hit=True):
        state = torch.zeros(base.num_envs, 13, device=base.device)
        state[:, :3] = torch.tensor(position, device=base.device) + base.scene.env_origins
        state[:, 3] = 1.0
        state[:, 7:10] = torch.tensor(velocity, device=base.device)
        base._shuttle.write_root_state_to_sim(state)
        base.prev_shuttle_pos_w.copy_(state[:, :3])
        base.curr_shuttle_pos_w.copy_(state[:, :3])
        base.idle_left.zero_()
        base.rally_resolved.zero_()
        base.last_hitter.fill_(last)
        base.next_hitter.fill_(1 - last)
        base.hits_by.zero_()
        base.hits_by[:, 0] = int(valid_hit)
        base.net_pending.fill_(valid_hit)
        base.scene.write_data_to_sim()
        base.sim.forward()
        base.scene.update(base.physics_dt)

    env.reset()
    stage_ball((-0.01, 0.0, 2.0), (5.0, 0.0, 0.0))
    _, _, _, extra = env.step(zero)
    check("valid outgoing shot gets net reward", (base.reward_terms[:, col["net"]] == 1).all())
    check("crossing consumes the per-shot flag", (~base.net_pending).all())
    env.step(zero)
    check("no repeated reward while shuttle remains beyond net", (base.reward_terms[:, col["net"]] == 0).all())
    stage_ball((-0.01, 0.0, 2.0), (5.0, 0.0, 0.0), valid_hit=False)
    env.step(zero)
    check("a crossing without learner contact is not paid", (base.reward_terms[:, col["net"]] == 0).all())
    stage_ball((-0.01, 0.0, 1.0), (5.0, 0.0, 0.0))
    env.step(zero)
    check(
        "below-net outgoing shot loses without net reward",
        (base.reward_terms[:, col["net"]] == 0).all() and (base.reward_terms[:, col["loss"]] == -10).all(),
    )

    def stage_contact(distance=0.04):
        env.reset()
        robot = base.scene["robot_0"]
        root = robot.data.root_state_w.clone()
        root[:, 2] += 2.0  # airborne diagnostic so the real racket cannot be blocked by ground
        root[:, 7:] = 0
        robot.write_root_state_to_sim(root)
        base.scene.write_data_to_sim()
        base.sim.forward()
        base.scene.update(base.physics_dt)
        center = robot.data.body_pos_w[:, base.sweet_id].clone()
        normal = quat_apply(
            robot.data.body_quat_w[:, base.sweet_id],
            torch.tensor((1.0, 0.0, 0.0), device=base.device).expand(base.num_envs, -1),
        )
        state = torch.zeros(base.num_envs, 13, device=base.device)
        state[:, :3] = center + distance * normal
        state[:, 3] = 1.0
        state[:, 7:10] = -8 * normal
        base._shuttle.write_root_state_to_sim(state)
        base.prev_shuttle_pos_w.copy_(state[:, :3])
        base.curr_shuttle_pos_w.copy_(state[:, :3])
        base.idle_left.zero_()
        base.next_hitter.zero_()
        base.last_hitter.fill_(1)  # a feed: receive height is not subject to serve-height rule
        base.hits_by.zero_()
        base.command.active[:] = True
        base.command.attempted[:] = True
        base.command.hit_done[:] = False
        base.command.strike[:] = center + 0.03 * normal - base.scene.env_origins
        base.command.delta_v[:] = 13.28 * normal
        base.command.incoming[:] = -8 * normal
        base.command.deadline[:] = base.command.clock + 0.003
        base.scene.write_data_to_sim()
        base.sim.forward()
        base.scene.update(base.physics_dt)

    stage_contact()
    _, _, _, extra = env.step(zero)
    check("real PhysX racket-shuttle contact is detected and paid", (base.reward_terms[:, col["touch"]] == 1).any())
    check(
        "real contact quality is finite, nonzero, and capped at one per shot",
        (base.reward_terms[:, col["quality"]] > 0.5).any() and (base.reward_terms[:, col["quality"]] <= 1.0).all(),
        str(base.reward_terms[:, col["quality"]].tolist()),
    )
    check(
        "one quality measurement per planned real contact",
        extra["log"]["Cmd/dv_relative_error"].numel() == int((base.reward_terms[:, col["touch"]] > 0).sum()),
    )
    env.step(zero)
    check("real contact quality is not paid twice", (base.reward_terms[:, col["quality"]] == 0).all())

    stage_contact()
    base.last_hitter.fill_(-1)
    env.step(zero)
    check(
        "actual high-serve contact gives loss without touch or quality bonus",
        (base.reward_terms[:, col["loss"]] == -10).all()
        and (base.reward_terms[:, col["touch"]] == 0).all()
        and (base.reward_terms[:, col["quality"]] == 0).all(),
    )

    # Force a rule ending in the very same substep as a genuine contact. This
    # isolates premature reset handling without requiring a special natural shot.
    stage_contact()
    original_update = base._update_hits
    injected = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)

    def hit_then_out():
        old_hits = base.hits_by[:, 0].clone()
        original_update()
        ids = ((base.hits_by[:, 0] > old_hits) & ~injected).nonzero().flatten()
        if ids.numel():
            state = base._shuttle.data.root_state_w[ids].clone()
            state[:, 0] = base.scene.env_origins[ids, 0] - 7.0
            base._shuttle.write_root_state_to_sim(state, env_ids=ids)
            injected[ids] = True

    base._update_hits = hit_then_out
    _, _, _, extra = env.step(zero)
    base._update_hits = original_update
    check("short terminal measurement was exercised", injected.any())
    check(
        "quality settled before same-substep rule reset",
        (base.reward_terms[injected, col["quality"]] > 0.5).all()
        and extra["log"]["Cmd/dv_relative_error"].numel() == int(injected.sum()),
    )
    check(
        "short terminal contact paid one loss and one touch",
        (base.reward_terms[injected, col["loss"]] == -10).all()
        and (base.reward_terms[injected, col["touch"]] == 1).all(),
    )

    # A real contact near the end of the control step leaves fewer than ten
    # physics substeps before timeout; the reset must flush its partial window.
    stage_contact(distance=0.18)
    base.rally_steps.fill_(base.cfg.max_rally_steps - 1)
    _, _, _, extra = env.step(zero)
    check(
        "late real contact was exercised on a timeout step",
        extra["time_outs"].all() and (base.reward_terms[:, col["touch"]] == 1).any(),
    )
    check(
        "timeout flushes pending contact quality before resetting",
        (base.reward_terms[:, col["quality"]] > 0.5).any()
        and not base.measure_left.any()
        and extra["log"]["Cmd/dv_relative_error"].numel() > 0,
    )

    env.reset()
    base.rally_steps.fill_(base.cfg.max_rally_steps - 1)
    captured = []
    original_reset = base._reset_idx

    def tap(ids):
        captured.append((base._command_potential().clone(), base._regularization().clone()))
        return original_reset(ids)

    base._reset_idx = tap
    phi = base._command_potential().clone()
    obs, reward, _, extra = env.step(zero)
    base._reset_idx = original_reset
    check("all courts timed out and final state was captured", extra["time_outs"].all() and len(captured) == 1)
    final_phi, final_penalty = captured[0]
    expected = base.cfg.progress_weight * (base.cfg.reward_gamma * final_phi - phi)
    check(
        "timeout uses final potential, not reset or absorbing potential",
        final_phi.abs().max() > 0.01 and torch.allclose(base.reward_terms[:, col["progress"]], expected, atol=1e-6),
    )
    check(
        "timeout pays the actual final stability/action costs",
        torch.allclose(
            base.reward_terms[:, col["action_rate"]] + base.reward_terms[:, col["stability"]], final_penalty
        ),
    )
    check(
        "timeout final observation remains finite and separate from reset observation",
        extra["final_obs"]["policy"].shape == (base.num_envs, 103)
        and torch.isfinite(extra["final_obs"]["policy"]).all()
        and not torch.equal(extra["final_obs"]["policy"], obs["policy"]),
    )


env = None
status = 1
try:
    cfg = DualAgentBadmintonTrainEnvCfg()
    cfg.scene.num_envs = 8
    cfg.feed_bank_size = 256
    cfg.seed = 17
    cfg.command_mode = "racket"
    base = DualAgentBadmintonTrainEnv(cfg)
    env = LearnerVecEnvWrapper(base)
    run(base, env)
    status = 0
except BaseException:
    traceback.print_exc()
finally:
    if env is not None:
        try:
            env.close()
        except BaseException:
            traceback.print_exc()
            status = 1
print(f"RESULT {'OK' if status == 0 else 'FAILED'}: {checks} checks", flush=True)
sys.stdout.flush()
sys.stderr.flush()
os._exit(status)
