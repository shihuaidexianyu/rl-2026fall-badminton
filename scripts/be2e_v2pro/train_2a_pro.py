"""Production V2-Pro L1 Stage 1 Trainer: Stage 2A-Pro Lower-Body Chassis (Dual Static+Dynamic Homeostasis).

Two-phase recommended single-process GPU recipe (zero PhysX context-switch loss!):
  Phase 1A (5 ms fast pretrain, 32,768 envs, ~1500 iters):
    python -u scripts/be2e_v2pro/train_2a_pro.py \
      --mode fast --num_envs 32768 --max_iterations 1500 --seed 20261209 \
      --log_dir logs/v2pro/s1a_2a_pro_5ms

  Phase 1B (exact 1 ms eval-play polish, 16,384 envs, ~600 iters):
    python -u scripts/be2e_v2pro/train_2a_pro.py \
      --mode exact --num_envs 16384 --max_iterations 600 --std_profile polish --seed 20261210 \
      --init_checkpoint logs/v2pro/s1a_2a_pro_5ms/model_1499.pt \
      --log_dir logs/v2pro/s1b_2a_pro_1ms
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from copy import deepcopy
from pathlib import Path

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "source/badmintonlab_game"))
sys.path.insert(0, str(REPO / "scripts/be2e"))
sys.path.insert(0, str(REPO / "scripts/rsl_rl"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--mode", choices=("fast", "exact"), default="fast", help="fast = 5ms x 4 pretrain; exact = 1ms x 20 eval-play physics")
parser.add_argument("--reward_mode", choices=("minimal", "legacy"), default="legacy", help="minimal = B2-LHS 6-term first-principles reward; legacy = 28-term pro wrapper")
parser.add_argument("--num_envs", type=int, default=None, help="Defaults to 32768 (fast) or 16384 (exact)")
parser.add_argument("--max_iterations", type=int, default=1500)
parser.add_argument("--save_interval", type=int, default=100)
parser.add_argument("--keep_checkpoints", type=int, default=6)
parser.add_argument("--seed", type=int, default=20261209)
parser.add_argument("--num_threads", type=int, default=16, help="PyTorch CPU thread cap (respect <=20 core quota on rl)")
parser.add_argument("--log_dir", required=True)
parser.add_argument("--init_checkpoint", default=None, help="Warm-start actor weights (fresh or warm critics)")
parser.add_argument("--warm_critics", action="store_true", help="Also warm-start 3-head critics from init_checkpoint")
parser.add_argument("--resume", default=None, help="Resume full training state (actor + critics + optimizer) from checkpoint")
parser.add_argument("--std_profile", choices=("default", "polish", "unleash"), default=None)
parser.add_argument("--lr", type=float, default=None, help="Optional actor learning rate override")
parser.add_argument("--critic_warmup_iters", type=int, default=None, help="Optional critic warmup iterations before actor unfreezes")
parser.add_argument("--actor_reference_checkpoint", default=None, help="Optional frozen reference actor for action-MSE regularization")
parser.add_argument("--actor_reference_coef", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.kit.app  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)

# Compat shim for IsaacLab 0.54.2 + IsaacSim urdf importer 2.4.30 (lacks set_merge_fixed_ignore_inertia)
import isaaclab.sim.converters.urdf_converter as _uc  # noqa: E402
import omni.kit.commands as _okc  # noqa: E402


def _safe_get_urdf_import_config(self):
    _, cfg = _okc.execute("URDFCreateImportConfig")
    cfg.set_distance_scale(1.0)
    cfg.set_make_default_prim(True)
    cfg.set_create_physics_scene(False)
    cfg.set_density(self.cfg.link_density)
    cfg.set_convex_decomp(self.cfg.collider_type == "convex_decomposition")
    cfg.set_collision_from_visuals(self.cfg.collision_from_visuals)
    cfg.set_merge_fixed_joints(self.cfg.merge_fixed_joints)
    if hasattr(cfg, "set_merge_fixed_ignore_inertia"):
        cfg.set_merge_fixed_ignore_inertia(self.cfg.merge_fixed_joints)
    cfg.set_fix_base(self.cfg.fix_base)
    cfg.set_self_collision(self.cfg.self_collision)
    cfg.set_parse_mimic(self.cfg.convert_mimic_joints_to_normal_joints)
    cfg.set_replace_cylinders_with_capsules(self.cfg.replace_cylinders_with_capsules)
    return cfg


_uc.UrdfConverter._get_urdf_import_config = _safe_get_urdf_import_config

import badmintonlab_game.tasks  # noqa: E402, F401
import carb.settings  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.pipeline import interrupt_on_termination  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv  # noqa: E402
from badmintonlab_game.be2e_v2.multi_critic_ppo import install_v2_ppo_classes  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import READY_PITCH_RAD, READY_ROOT_Z, per_leg_std_bounds  # noqa: E402
from badmintonlab_game.be2e_v2pro.rewards_2a_pro import foot_capture_point_penalty  # noqa: E402
from badmintonlab_game.be2e_v2pro.stage2a_pro_env import T1V2ProStage2AEnv, make_stage2a_pro_env_cfg  # noqa: E402
from badmintonlab_game.skill.contract import world_to_heading  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e_v2.agents import (  # noqa: E402
    V2Stage2AFastPPORunnerCfg,
    V2Stage2APolishPPORunnerCfg,
)
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2a_cfg import SUBTASK_HEIGHT_LUNGE, SUBTASK_SPRINT_STOP  # noqa: E402
from console_runner import ConsoleOnPolicyRunner  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402

torch.set_num_threads(max(1, int(args_cli.num_threads)))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
install_v2_ppo_classes()


class V2ProOnPolicyRunner(ConsoleOnPolicyRunner):
    """Unions ep_infos across steps so late-step diagnostic/reward metrics are never dropped."""

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        ep_infos = locs.get("ep_infos") or []
        if ep_infos:
            groups: dict[str, list[torch.Tensor]] = {}
            for info in ep_infos:
                for key, value in info.items():
                    t = torch.as_tensor(value, device=self.device).reshape(-1)
                    if t.numel() > 0:
                        groups.setdefault(key, []).append(t.float())
            merged = {k: torch.cat(vals).mean() for k, vals in groups.items()}
            locs = {**locs, "ep_infos": [merged]}
        super().log(locs, width=width, pad=pad)


def _prune_old_checkpoints(log_dir: str, keep: int) -> None:
    if keep <= 0:
        return
    numbered = []
    for path in glob.glob(os.path.join(log_dir, "model_*.pt")):
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
        if m:
            numbered.append((int(m.group(1)), path))
    numbered.sort()
    for _, path in numbered[:-keep]:
        try:
            os.remove(path)
        except OSError:
            pass


@torch.inference_mode()
def run_2a_pro_stress_battery(env: T1V2ProStage2AEnv, actor: torch.nn.Module, label: str) -> dict:
    """Deterministic 1024-env stress battery: BackBrake(256) + Lateral(256) + Back->Front(256) + DeepLunge(256)."""
    actor.eval()
    dev = env.device
    k = 256
    m = 4 * k
    assert env.num_envs >= m

    env.reset()
    ids = torch.arange(m, device=dev, dtype=torch.long)
    rs = env.robot.data.default_root_state[ids].clone()
    rs[:, 0] = env.scene.env_origins[ids, 0] - 2.2
    rs[:, 1] = env.scene.env_origins[ids, 1] + 0.0
    rs[:, 2] = env.scene.env_origins[ids, 2] + READY_ROOT_Z
    rs[:, 3:7] = quat_from_euler_xyz(
        torch.zeros(m, device=dev),
        torch.full((m,), READY_PITCH_RAD, device=dev),
        torch.zeros(m, device=dev),
    )
    rs[:, 7:] = 0.0
    env.robot.write_root_state_to_sim(rs, env_ids=ids)
    q_r = env.contract.q_ready.unsqueeze(0).expand(m, -1).clone()
    env.robot.write_joint_state_to_sim(q_r, torch.zeros_like(q_r), None, env_ids=ids)
    env.scene.write_data_to_sim()
    env.sim.forward()

    env.next_command_time[:m] = float("inf")
    env.retarget_time[:m] = float("inf")
    env.push_next_t[:m] = float("inf")
    env.subtask[: 3 * k] = SUBTASK_SPRINT_STOP
    env.subtask[3 * k : m] = SUBTASK_HEIGHT_LUNGE
    env.active_move[:m] = True
    env.i_non_strike[: 3 * k] = True
    env.i_non_strike[3 * k : m] = False
    env.target_h[: 3 * k] = READY_ROOT_Z
    env.target_h[3 * k : m] = 0.54  # Deep net-rescue lunge!
    env.target_yaw[:m] = 0.0

    # Group 0: Backward 3.6m sprint -> sudden emergency brake at step 40
    env.target_xy[:k, 0] = -5.8
    env.target_xy[:k, 1] = 0.0
    # Group 1: Pure lateral 2.8m sprint
    env.target_xy[k : 2 * k, 0] = -2.2
    env.target_xy[k : 2 * k, 1] = torch.where(torch.arange(k, device=dev) % 2 == 0, 2.8, -2.8)
    # Group 2: Backward 3.4m -> sudden net reversal to -1.4m at step 38
    env.target_xy[2 * k : 3 * k, 0] = -5.6
    env.target_xy[2 * k : 3 * k, 1] = 0.0
    # Group 3: Forward 1.0m deep lunge to h=0.54m (tight net scoop)
    env.target_xy[3 * k : m, 0] = -1.2
    env.target_xy[3 * k : m, 1] = 0.0

    fell = torch.zeros(m, dtype=torch.bool, device=dev)
    peak_back_spd = torch.zeros(k, device=dev)
    peak_lat_spd = torch.zeros(k, device=dev)
    max_brake_whip = torch.zeros(k, device=dev)
    max_back_ov = torch.zeros(k, device=dev)
    prev_pr = torch.zeros(k, device=dev)

    for step in range(1, 131):
        if step == 40:
            env.target_xy[:k] = env._pelvis_pos_local()[:k, :2]
        if step == 38:
            env.target_xy[2 * k : 3 * k, 0] = -1.4
            env.target_xy[2 * k : 3 * k, 1] = 0.0

        obs_d = env._compute_obs_idx(None)
        act = actor(obs_d["policy"])
        _, _, term, _, extras = env.step(act)
        env.next_command_time[:m] = float("inf")
        env.retarget_time[:m] = float("inf")

        fell |= extras["fallen"][:m] | term[:m]
        p_vel_w = env.robot.data.body_com_lin_vel_w[:m, env.waist_id]
        p_yaw = env._pelvis_yaw()[:m]
        p_vel_p = world_to_heading(p_vel_w, p_yaw)

        alive0 = ~fell[:k]
        peak_back_spd = torch.where(alive0, torch.maximum(peak_back_spd, (-p_vel_p[:k, 0]).clamp_min(0.0)), peak_back_spd)
        pr_now = env.robot.data.root_ang_vel_b[:k, 1]
        if 40 <= step <= 85:
            max_brake_whip = torch.where(alive0, torch.maximum(max_brake_whip, (pr_now - prev_pr).abs()), max_brake_whip)
        prev_pr = pr_now.clone()

        fp = env.robot.data.body_link_pos_w[:k, env.foot_ids]
        pp = env.robot.data.body_link_pos_w[:k, env.waist_id]
        lf_p = world_to_heading(fp[:, 0] - pp, p_yaw[:k])
        rf_p = world_to_heading(fp[:, 1] - pp, p_yaw[:k])
        _, b_ov = foot_capture_point_penalty(torch.zeros((k, 2), device=dev), p_vel_p[:k, :2], lf_p[:, :2], rf_p[:, :2])
        max_back_ov = torch.where(alive0, torch.maximum(max_back_ov, b_ov), max_back_ov)

        alive1 = ~fell[k : 2 * k]
        peak_lat_spd = torch.where(alive1, torch.maximum(peak_lat_spd, p_vel_p[k : 2 * k, 1].abs()), peak_lat_spd)

    p_end = env._pelvis_pos_local()[:m, :2]
    z_end = env.robot.data.root_pos_w[:m, 2] - env.scene.env_origins[:m, 2]
    lat_err = (p_end[k : 2 * k] - env.target_xy[k : 2 * k]).norm(dim=-1)
    rev_err = (p_end[2 * k : 3 * k] - env.target_xy[2 * k : 3 * k]).norm(dim=-1)
    lunge_h_err = (z_end[3 * k : m] - 0.54).abs()

    res = {
        "back_brake_fall_pct": round(100.0 * float(fell[:k].float().mean().item()), 2),
        "back_peak_speed_mps": round(float(peak_back_spd.mean().item()), 3),
        "back_brake_whip_rad_s": round(float(max_brake_whip.mean().item()), 3),
        "back_overhang_max_m": round(float(max_back_ov.mean().item()), 3),
        "lat_fall_pct": round(100.0 * float(fell[k : 2 * k].float().mean().item()), 2),
        "lat_peak_speed_mps": round(float(peak_lat_spd.mean().item()), 3),
        "lat_final_err_m": round(float(lat_err[~fell[k : 2 * k]].mean().item()), 3) if bool((~fell[k : 2 * k]).any()) else 9.9,
        "rev_fall_pct": round(100.0 * float(fell[2 * k : 3 * k].float().mean().item()), 2),
        "rev_final_err_m": round(float(rev_err[~fell[2 * k : 3 * k]].mean().item()), 3) if bool((~fell[2 * k : 3 * k]).any()) else 9.9,
        "deep_lunge_fall_pct": round(100.0 * float(fell[3 * k : m].float().mean().item()), 2),
        "deep_lunge_h_err_cm": round(100.0 * float(lunge_h_err[~fell[3 * k : m]].mean().item()), 2) if bool((~fell[3 * k : m]).any()) else 99.0,
    }
    print(
        f"  [{label}] BackBrake: fall={res['back_brake_fall_pct']:.1f}% spd={res['back_peak_speed_mps']:.2f}m/s "
        f"whip={res['back_brake_whip_rad_s']:.2f} ov={res['back_overhang_max_m']:.2f}m | "
        f"Lat: fall={res['lat_fall_pct']:.1f}% spd={res['lat_peak_speed_mps']:.2f}m/s err={res['lat_final_err_m']:.2f}m | "
        f"Rev: fall={res['rev_fall_pct']:.1f}% err={res['rev_final_err_m']:.2f}m | "
        f"Lunge54: fall={res['deep_lunge_fall_pct']:.1f}% h_err={res['deep_lunge_h_err_cm']:.1f}cm",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.perf_counter()
    fast_5ms = args_cli.mode == "fast"
    gpu_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
        if torch.cuda.is_available()
        else 0.0
    )
    default_exact_envs = 32768 if gpu_gb >= 48.0 else 16384
    num_envs = int(args_cli.num_envs or (32768 if fast_5ms else default_exact_envs))
    log_dir = Path(args_cli.log_dir).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = make_stage2a_pro_env_cfg(fast_5ms=fast_5ms, num_envs=num_envs, reward_mode=args_cli.reward_mode)
    env_cfg.seed = int(args_cli.seed)
    env_cfg.log_dir = str(log_dir)

    is_polish = (not fast_5ms) and bool(args_cli.init_checkpoint)
    agent_cfg = V2Stage2APolishPPORunnerCfg() if is_polish else V2Stage2AFastPPORunnerCfg()
    agent_cfg.seed = int(args_cli.seed)
    agent_cfg.max_iterations = int(args_cli.max_iterations)
    agent_cfg.save_interval = int(args_cli.save_interval)
    agent_cfg.experiment_name = "v2pro_s1_2a_pro"
    # From-scratch (both 5ms and direct 1ms!) keeps Head-0 Task dominant + full exploration; 1ms polish tightens Head-1 & LR
    agent_cfg.algorithm.head_adv_weights = (1.0, 0.60, 0.08) if is_polish else (1.0, 0.45, 0.06)
    if args_cli.lr is not None:
        agent_cfg.algorithm.learning_rate = float(args_cli.lr)
    # Keep ~49,152 samples per mini-batch (32k->16, 16k->8, 1k->4) so 16k direct-1ms runs match
    # 32k gradient variance and do not suffer single-minibatch KL spikes that throttle actor_lr to 1e-4.
    agent_cfg.algorithm.num_mini_batches = max(4, min(16, num_envs // 2048))
    # Cap adaptive actor LR for late-run stability while scaling KL/LR cleanly for >=24k PRO 6000 batches.
    if is_polish and args_cli.lr is None:
        agent_cfg.algorithm.max_actor_lr = 2.2e-4
        agent_cfg.algorithm.desired_kl = 0.010
        agent_cfg.algorithm.max_kl = 0.030
    elif num_envs >= 24576:
        agent_cfg.algorithm.max_actor_lr = 4.5e-4
        agent_cfg.algorithm.desired_kl = 0.025
        agent_cfg.algorithm.max_kl = 0.060
    else:
        agent_cfg.algorithm.max_actor_lr = 4.0e-4
        agent_cfg.algorithm.desired_kl = 0.022
        agent_cfg.algorithm.max_kl = 0.055
    if args_cli.critic_warmup_iters is not None:
        agent_cfg.algorithm.critic_warmup_max_iterations = int(args_cli.critic_warmup_iters)

    print(
        f"[V2Pro-2A] mode={args_cli.mode} reward={args_cli.reward_mode} envs={num_envs} dt={env_cfg.sim.dt}x{env_cfg.decimation} "
        f"iters={agent_cfg.max_iterations} lr={agent_cfg.algorithm.learning_rate} log_dir={log_dir}",
        flush=True,
    )

    kit_log = Path(carb.settings.get_settings().get("/log/file"))
    log_reader = kit_log.open(encoding="utf-8", errors="replace")

    raw_env = T1V2ProStage2AEnv(cfg=env_cfg)
    try:
        vec_env = Be2eVecEnv(raw_env)
        runner = V2ProOnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=str(log_dir), device=str(raw_env.device))

        std_profile = args_cli.std_profile or ("polish" if is_polish else "default")
        init_s, min_s, max_s = per_leg_std_bounds(std_profile)
        if not args_cli.resume:
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)

        if args_cli.resume:
            print(f"[V2Pro-2A] Resuming full state from {args_cli.resume}", flush=True)
            runner.load(args_cli.resume)
            if args_cli.lr is not None:
                lr_ov = float(args_cli.lr)
                runner.alg.learning_rate = lr_ov
                runner.alg.actor_target_lr = lr_ov
                runner.alg.optimizer.meta["actor_lr"] = lr_ov
                runner.alg.optimizer.meta["actor_target_lr"] = lr_ov
                for pg in runner.alg.actor_optimizer.param_groups:
                    pg["lr"] = lr_ov
                print(f"[V2Pro-2A] Overrode resumed actor LR -> {lr_ov:.5g}", flush=True)
            if args_cli.std_profile is not None:
                runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
        elif args_cli.init_checkpoint:
            payload = torch.load(args_cli.init_checkpoint, map_location=raw_env.device, weights_only=False)
            sd = payload["model_state_dict"]
            actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
            runner.alg.policy.actor.load_state_dict(actor_sd, strict=True)
            if args_cli.warm_critics:
                critic_sd = {k[len("critics.") :]: v for k, v in sd.items() if k.startswith("critics.")}
                runner.alg.policy.critics.load_state_dict(critic_sd, strict=True)
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)
            runner.current_learning_iteration = 0
            print(
                f"[V2Pro-2A] Warm-started actor ({'actor+critics' if args_cli.warm_critics else 'actor-only'}) "
                f"from {args_cli.init_checkpoint} (std_profile={std_profile})",
                flush=True,
            )

        if args_cli.actor_reference_checkpoint and args_cli.actor_reference_coef > 0.0:
            ref = deepcopy(runner.alg.policy.actor)
            ref_sd = torch.load(args_cli.actor_reference_checkpoint, map_location=raw_env.device, weights_only=False)["model_state_dict"]
            ref.load_state_dict({k[len("actor.") :]: v for k, v in ref_sd.items() if k.startswith("actor.")}, strict=True)
            runner.alg.set_actor_reference(ref, float(args_cli.actor_reference_coef))
            print(f"[V2Pro-2A] Actor reference anchor enabled (coef={args_cli.actor_reference_coef})", flush=True)

        orig_save = runner.save

        def save_and_prune(path: str, infos=None):
            orig_save(path, infos=infos)
            _prune_old_checkpoints(str(log_dir), args_cli.keep_checkpoints)

        runner.save = save_and_prune
        (log_dir / "params").mkdir(parents=True, exist_ok=True)
        dump_yaml(str(log_dir / "params/env.yaml"), env_cfg)
        dump_yaml(str(log_dir / "params/agent.yaml"), agent_cfg)

        before_res = run_2a_pro_stress_battery(raw_env, runner.alg.policy.actor, "START")
        interrupt_on_termination()
        runner.learn(num_learning_iterations=int(agent_cfg.max_iterations), init_at_random_ep_len=True)
        after_res = run_2a_pro_stress_battery(raw_env, runner.alg.policy.actor, "FINAL")

        physx_errs = []
        for line in log_reader:
            low = line.lower()
            if ("[error]" in low and ("[omni.physx" in low or "cuda" in low)) or "buffer overflow" in low or "out of memory" in low:
                physx_errs.append(line.strip())

        report = {
            "mode": args_cli.mode,
            "num_envs": num_envs,
            "max_iterations": int(agent_cfg.max_iterations),
            "wall_seconds": round(time.perf_counter() - t0, 1),
            "physx_errors": len(physx_errs),
            "physx_error_samples": physx_errs[:5],
            "start_stress": before_res,
            "final_stress": after_res,
        }
        (log_dir / "stress_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[V2Pro-2A DONE in {report['wall_seconds']}s | physx_errors={len(physx_errs)}] -> {log_dir / 'stress_report.json'}", flush=True)
        assert not physx_errs, f"PhysX errors detected: {physx_errs[:3]}"
    finally:
        raw_env.close()
        log_reader.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(exit_code)
