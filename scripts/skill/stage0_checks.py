"""Stage 0 low-level checks (TODO §4 Stage 0); all must pass before any training.

Runs in Isaac Sim with 64 environments::

    python scripts/skill/stage0_checks.py --headless                 # all checks
    python scripts/skill/stage0_checks.py --headless --only probe    # one check

Checks
  probe     standing probe: zero action holds the default pose; calibrates root height / sole offset
  delay     1  single-joint step: torque onset inside the configured delay window; history stores a_sent
  latch     2  1 ms pre-contact latch: falling ball on a static racket, latched once, pre-contact values
  additive  3  no product of narrow kernels in any reward source (static AST scan)
  reset     4  terminated vs truncated: terminal_obs is pre-reset obs; single-env reset isolation
  play      5  training vs official play: joint order, action scale, default pose, clock, delay bounds
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

CHECKS = ("probe", "delay", "latch", "additive", "reset", "play")
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--only", choices=CHECKS, nargs="*", default=None)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--output", default="logs/stage0/stage0_report.json")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.skill import contract as C  # noqa: E402
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import T1SkillEnvCfg  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def make_env(**overrides):
    cfg = T1SkillEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 7
    cfg.curriculum.enabled = False
    for key, value in overrides.items():
        target = cfg
        *path, leaf = key.split(".")
        for part in path:
            target = getattr(target, part)
        setattr(target, leaf, value)
    env = gym.make("T1-Skill-Move-v0", cfg=cfg).unwrapped
    env.reset()
    return env


def zero_action(env):
    return torch.zeros((env.num_envs, 23), device=env.device)


# ---------------------------------------------------------------- probe
def check_probe(env):
    """Zero action for 2 s: count terminations by reason; report standing heights."""
    reasons = {"height": 0, "tilt": 0, "fall_contact": 0, "support_contact": 0}
    heights, soles = [], []
    cfg = env.cfg.termination
    for step in range(100):
        env.step(zero_action(env))
        root = env._root_local()
        tilt = torch.acos((-env.robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
        fall_force = env.fall_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 3))  # (N, B)
        reasons["height"] += int((root[:, 2] < cfg.min_root_height).sum())
        reasons["tilt"] += int((tilt > cfg.max_tilt_rad).sum())
        reasons["fall_contact"] += int((fall_force.amax(-1) > cfg.contact_force).sum())
        reasons["support_contact"] += int(env.non_foot_support.sum())
        if step == 0 and (fall_force > cfg.contact_force).any():
            bodies = env.fall_contact.body_names
            hit = (fall_force > cfg.contact_force).any(0).nonzero().flatten().tolist()
            print(f"[probe] fall-contact bodies at step 0: {[bodies[i] for i in hit]}")
        if step >= 50:
            heights.append(root[:, 2].mean().item())
            feet = env.robot.data.body_link_pos_w[:, env.foot_ids, 2] - env.scene.env_origins[:, 2:3]
            soles.append(feet.min(dim=-1).values.mean().item())
    support = env.support_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 3))
    names = env.support_contact.body_names
    touching = (support > cfg.contact_force).any(0).nonzero().flatten().tolist()
    # random actions at the initial policy std: what ends episodes?
    std = 0.3
    rand_reasons = {"height": 0, "tilt": 0, "fall_contact": 0}
    bodies = {}
    env.reset()
    for _ in range(50):
        env.step(torch.randn((env.num_envs, 23), device=env.device) * std)
        root = env._root_local()
        tilt = torch.acos((-env.robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
        fall_force = env.fall_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 3))
        rand_reasons["height"] += int((root[:, 2] < cfg.min_root_height).sum())
        rand_reasons["tilt"] += int((tilt > cfg.max_tilt_rad).sum())
        rand_reasons["fall_contact"] += int((fall_force.amax(-1) > cfg.contact_force).sum())
        for i in (fall_force > cfg.contact_force).any(0).nonzero().flatten().tolist():
            bodies[env.fall_contact.body_names[i]] = bodies.get(env.fall_contact.body_names[i], 0) + 1
    result = {
        "support_bodies_touching_when_standing": [names[i] for i in touching],
        "random_action_std": std,
        "random_action_terminations": rand_reasons,
        "random_action_fall_bodies": bodies,
        "terminations_by_reason": reasons,
        "standing_root_height": sum(heights) / len(heights),
        "standing_foot_link_height": sum(soles) / len(soles),
        "sole_offset_assumed": C.SOLE_OFFSET,
    }
    result["passed"] = reasons["height"] + reasons["tilt"] + reasons["fall_contact"] == 0
    return result


# ---------------------------------------------------------------- 1. delay and action separation
def check_delay(env):
    """0.05 rad step on the right shoulder pitch at 1 ms resolution.

    Onset = first substep where the applied torque leaves the PD torque of the *old*
    target by more than half the step's PD torque.  It must equal each env's lag + 1 substep.
    Also checks a_raw != a_sent under soft-limit clipping and that observations store a_sent.
    """
    from badmintonlab_game.skill.obs_layout import ACTOR_SLICES

    joint = env.joint_names.index("Right_Shoulder_Pitch")
    actuator, local = None, None
    for act in env.robot.actuators.values():
        idx = list(range(23)) if act.joint_indices == slice(None) else list(act.joint_indices)
        if joint in idx:
            actuator, local = act, idx.index(joint)
    for _ in range(25):
        env.step(zero_action(env))
    lag_steps = actuator.positions_delay_buffer.time_lags.clone().float()
    kp, kd = actuator.stiffness[:, local], actuator.damping[:, local]
    old_target = env.q_target[:, joint].clone()
    action = torch.zeros((env.num_envs, 23), device=env.device)
    action[:, joint] = (old_target - env.contract.default_q[joint] + 0.05) / env.contract.scale[joint]
    over = env.joint_names.index("Left_Knee_Pitch")
    action[:, over] = 50.0  # far beyond the soft limit
    q_target, a_sent = env.contract(action)
    env.robot.set_joint_position_target(q_target)
    onset = torch.full((env.num_envs,), math.nan, device=env.device)
    step_torque = kp * 0.05
    for k in range(60):
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        q = env.robot.data.joint_pos[:, joint]
        qd = env.robot.data.joint_vel[:, joint]
        tau_old = kp * (old_target - q) - kd * qd
        moved = (env.robot.data.applied_torque[:, joint] - tau_old).abs() > 0.5 * step_torque
        onset = torch.where(torch.isnan(onset) & moved, torch.full_like(onset, k + 1.0), onset)
    env.a_sent = a_sent
    obs = env._compute_obs()["policy"]
    separated = bool((a_sent[:, over] - action[:, over]).abs().min() > 1.0)
    history_ok = bool(torch.allclose(obs[:, ACTOR_SLICES["last_a_sent"]], a_sent, atol=1e-6))
    err = onset - (lag_steps + 1)
    within = bool((~torch.isnan(onset)).all() and (err.abs() <= 1).all())
    return {
        "lag_steps_min": float(lag_steps.min()),
        "lag_steps_max": float(lag_steps.max()),
        "onset_minus_lag_plus_one": [float(err.nan_to_num(99).min()), float(err.nan_to_num(99).max())],
        "a_raw_ne_a_sent": separated,
        "obs_stores_a_sent": history_ok,
        "passed": within and separated and history_ok,
    }


# ---------------------------------------------------------------- 2. pre-contact latch
def check_latch(env):
    """Drop the shuttle from 0.30 m onto the static sweet spot; verify the 1 ms pre-contact latch."""
    for _ in range(25):
        env.step(zero_action(env))
    ids = torch.arange(env.num_envs, device=env.device)
    centre = env.robot.data.body_link_pos_w[:, env.sweet_id] - env.scene.env_origins
    drop = 0.30
    env.launch_ball(
        ids,
        centre + torch.tensor((0.0, 0.0, drop), device=env.device),
        torch.zeros((env.num_envs, 3), device=env.device),
    )
    shot = env.shot_id.clone()
    n = env.num_envs
    first_values = {
        "pre_ball_vel_z": torch.zeros(n, device=env.device),
        "pre_u_contact": torch.zeros((n, 3), device=env.device),
        "contact_z": torch.zeros(n, device=env.device),
        "local_yz": torch.zeros((n, 2), device=env.device),
    }
    contact_events = torch.zeros(n, device=env.device)
    for _ in range(30):
        env.step(zero_action(env))
        new = env.contact_new
        contact_events += new.float()
        first_values["pre_ball_vel_z"] = torch.where(new, env.pre_ball_vel_w[:, 2], first_values["pre_ball_vel_z"])
        first_values["pre_u_contact"] = torch.where(new[:, None], env.pre_u_contact_w, first_values["pre_u_contact"])
        first_values["contact_z"] = torch.where(new, env.contact_z_w, first_values["contact_z"])
        first_values["local_yz"] = torch.where(new[:, None], env.contact_local_yz, first_values["local_yz"])
        if env.reset_buf.any():
            break
    hit = env.has_contact & (env.shot_id == shot)
    if not hit.any():
        return {"passed": False, "reason": "no racket-shuttle contact detected"}
    # pre-contact speed must match free fall over the actual drop height (drag ~10 % at 2 m/s)
    launch_z = centre[:, 2] + drop
    fall_h = (launch_z - first_values["contact_z"]).clamp_min(0.0)
    expected_all = -torch.sqrt(2 * 9.81 * fall_h)
    expected = float(expected_all[hit].mean())
    vz = first_values["pre_ball_vel_z"][hit]
    once = bool((contact_events[hit] == 1).all())
    still_latched = torch.allclose(env.pre_ball_vel_w[hit, 2], vz)
    pre_ok = bool(((vz - expected_all[hit]).abs() <= 0.15 * expected_all[hit].abs() + 0.1).all() and (vz < 0).all())
    racket_static = bool(first_values["pre_u_contact"][hit].norm(dim=-1).max() < 0.5)
    return {
        "envs_with_contact": int(hit.sum()),
        "pre_ball_vel_z_mean": float(vz.mean()),
        "free_fall_vz": expected,
        "contact_z_mean": float(first_values["contact_z"][hit].mean()),
        "local_yz_abs_max": float(first_values["local_yz"][hit].abs().max()),
        "settled_exactly_once": once,
        "latch_not_overwritten": bool(still_latched),
        "racket_pre_speed_max": float(first_values["pre_u_contact"][hit].norm(dim=-1).max()),
        "passed": once and bool(still_latched) and pre_ok and racket_static and int(hit.sum()) >= env.num_envs // 2,
    }


# ---------------------------------------------------------------- 3. additive rewards
def check_additive():
    """AST scan: no multiplication whose two operands both contain a kernel (gauss/exp) call."""
    import ast

    sources = [
        os.path.join(REPO, "source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_skill/skill_env.py"),
        os.path.join(REPO, "source/badmintonlab_game/badmintonlab_game/skill/rewards.py"),
    ]
    kernels = {"gauss", "exp"}

    def has_kernel(node):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                fn = sub.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if name in kernels:
                    return True
        return False

    offences = []
    for path in sources:
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path).read())
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                if has_kernel(node.left) and has_kernel(node.right):
                    offences.append(f"{os.path.basename(path)}:{node.lineno}")
    return {
        "files": [os.path.relpath(p, REPO) for p in sources if os.path.exists(p)],
        "offences": offences,
        "passed": not offences,
    }


# ---------------------------------------------------------------- 4. termination / reset isolation
def check_reset(env):
    """Force one env to fall and one to time out; check terminal_obs and isolation of the rest."""
    for _ in range(10):
        env.step(zero_action(env))
    fall_id, timeout_id, other = 0, 1, 2
    # truncation: push env 1 to the episode limit
    env.episode_length_buf[timeout_id] = env.max_episode_length - 2
    # termination: lay env 0 on its back
    state = env.robot.data.root_state_w[fall_id : fall_id + 1].clone()
    state[:, 2] = env.scene.env_origins[fall_id, 2] + 0.25
    state[:, 3:7] = torch.tensor((0.7071, 0.0, 0.7071, 0.0), device=env.device)
    env.robot.write_root_state_to_sim(state, env_ids=torch.tensor([fall_id], device=env.device))
    hist_before = env.history.q[:, other].clone()
    obs, _, terminated, truncated, extras = env.step(zero_action(env))
    terminal = extras.get("terminal_obs")
    result = {
        "fall_terminated": bool(terminated[fall_id]) and not bool(truncated[fall_id]),
        "timeout_truncated": bool(truncated[timeout_id]) and not bool(terminated[timeout_id]),
        "terminal_obs_present": terminal is not None,
    }
    if terminal is not None:
        # terminal obs must be the pre-reset obs_{t+1}: its proprio differs from the post-reset obs
        differs = not torch.allclose(terminal["critic"][timeout_id], obs["critic"][timeout_id])
        result["terminal_obs_is_pre_reset"] = differs
    hist_after = env.history.q[1, other]
    result["other_env_history_intact"] = torch.allclose(hist_after, hist_before[0])
    result["other_env_not_reset"] = int(env.episode_length_buf[other]) > 1
    reset_hist = env.history.q[:, timeout_id]
    result["reset_env_history_refilled"] = bool(torch.allclose(reset_hist[0], reset_hist[1]))
    result["passed"] = all(v for k, v in result.items() if isinstance(v, bool))
    return result


# ---------------------------------------------------------------- 5. play-entry consistency
def check_play(env):
    """Compare against the official play config (eval-play worktree) for joint order, scale, pose, clock."""
    import isaaclab.utils.string as string_utils
    from badmintonlab_game.assets.robots.booster import BOOSTER_T1_CFG, T1_ACTION_SCALE

    ids, _, values = string_utils.resolve_matching_names_values(T1_ACTION_SCALE, env.joint_names)
    official_scale = torch.ones(23, device=env.device)
    official_scale[ids] = torch.tensor(values, device=env.device)
    result = {
        "num_joints": len(env.joint_names),
        "action_scale_matches_joint_position_action": bool(torch.allclose(official_scale, env.contract.scale)),
        "default_pose_matches_asset": bool(torch.allclose(env.contract.default_q, env.robot.data.default_joint_pos[0])),
        "physics_dt": env.physics_dt,
        "decimation": env.cfg.decimation,
        "clock_is_official": math.isclose(env.physics_dt, 0.001) and env.cfg.decimation == 20,
        "official_delay_steps": [
            BOOSTER_T1_CFG.actuators["legs"].min_delay,
            BOOSTER_T1_CFG.actuators["legs"].max_delay,
        ],
    }
    lo, hi = C.delay_steps(env.physics_dt)
    result["delay_bounds_match"] = result["official_delay_steps"] == [lo, hi]
    result["passed"] = all(
        result[k]
        for k in (
            "action_scale_matches_joint_position_action",
            "default_pose_matches_asset",
            "clock_is_official",
            "delay_bounds_match",
        )
    )
    result["note"] = "obs alignment with player_cfg.py is checked at export time (Stage 3)"
    return result


def main():
    selected = args.only or list(CHECKS)
    report = {}
    if "additive" in selected:
        report["additive"] = check_additive()
    env_checks = [c for c in selected if c != "additive"]
    env = make_env() if env_checks else None
    for name in env_checks:
        env.reset()
        try:
            report[name] = globals()[f"check_{name}"](env)
        except Exception as exc:  # report and continue with the others
            import traceback

            traceback.print_exc()
            report[name] = {"passed": False, "error": repr(exc)}
        print(f"[stage0] {name}: {json.dumps(report[name], default=float)}", flush=True)
    if env is not None:
        env.close()
    report["all_passed"] = all(v.get("passed") for v in report.values() if isinstance(v, dict))
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # SimulationApp.close() can hang after an exception; never leave a zombie run
    app.close()
