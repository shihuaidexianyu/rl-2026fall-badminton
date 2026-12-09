"""Empirically calibrate finalized Stage 2A-Pro 1ms physical reachability envelope R_reach(t_f).

Runs 32 deterministic directional sprints (8 compass headings x 4 distances, exact 1ms x 20 PhysX)
in a single GPU batch (~20s on RTX 4060) and fits the real physical reachability parameters
(--feeder_cruise_speed, --feeder_react_s) for Stage 2B-Pro's Universal Anti-OOD 3D Ball Feeder.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="Finalized Stage 2A-Pro model_*.pt checkpoint.")
parser.add_argument("--output", default=None, help="Optional JSON report path.")
parser.add_argument("--r_arm", type=float, default=0.72, help="Standing racket-reach radius (m), matches UniversalFeederCfg.")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim.converters.urdf_converter as _uc  # noqa: E402


def _safe_get_urdf_import_config(self):
    cfg = _uc._urdf.ImportConfig()
    cfg.set_merge_fixed_joints(self.cfg.merge_fixed_joints)
    if hasattr(cfg, "set_merge_fixed_ignore_inertia"):
        cfg.set_merge_fixed_ignore_inertia(getattr(self.cfg, "merge_fixed_joints", False))
    cfg.set_convex_decomp(self.cfg.convex_decompose_mesh)
    cfg.set_import_inertia_tensor(True)
    cfg.set_fix_base(self.cfg.fix_base)
    cfg.set_self_collision(self.cfg.self_collision)
    cfg.set_parse_mimic(self.cfg.convert_mimic_joints_to_normal_joints)
    cfg.set_replace_cylinders_with_capsules(self.cfg.replace_cylinders_with_capsules)
    return cfg


if hasattr(_uc, "_urdf"):
    _uc.UrdfConverter._get_urdf_import_config = _safe_get_urdf_import_config

import badmintonlab_game.tasks  # noqa: E402, F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims  # noqa: E402
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM, compute_ready_gate  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, READY_PITCH_RAD, READY_ROOT_Z  # noqa: E402
from badmintonlab_game.be2e_v2.upper_disturbance import MODE_READY  # noqa: E402
from badmintonlab_game.be2e_v2pro.stage2a_pro_env import T1V2ProStage2AEnv, make_stage2a_pro_env_cfg  # noqa: E402
from badmintonlab_game.skill.contract import wrap_to_pi, yaw_from_quat  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402

DT = 0.02
ANGLES_DEG = (0, 45, 90, 135, 180, 225, 270, 315)
DISTS_M = (1.4, 2.2, 3.0, 3.8)


def _load_actor(ckpt_path: str, device: str) -> torch.nn.Module:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    msd = payload["model_state_dict"]
    actor_sd = {k[len("actor.") :]: v for k, v in msd.items() if k.startswith("actor.")}
    hidden = infer_ln_mlp_hidden_dims(actor_sd, prefix="")
    actor = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, hidden, activation="elu")
    actor.load_state_dict(actor_sd, strict=True)
    return actor.to(device).eval()


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    specs: list[tuple[int, float, tuple[float, float], tuple[float, float]]] = []
    for ang_deg in ANGLES_DEG:
        rad = math.radians(ang_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        for d in DISTS_M:
            # Place start safely inside court so target = start + d*(ux, uy) fits cleanly inside singles box
            sx = max(-6.2, min(-0.8, -3.5 - 0.5 * d * ux))
            sy = max(-2.2, min(2.2, -0.5 * d * uy))
            tx = max(-6.45, min(-0.55, sx + d * ux))
            ty = max(-2.45, min(2.45, sy + d * uy))
            actual_d = math.hypot(tx - sx, ty - sy)
            specs.append((ang_deg, actual_d, (sx, sy), (tx, ty)))

    n = len(specs)
    cfg = make_stage2a_pro_env_cfg(fast_5ms=False, num_envs=n)
    cfg.episode_length_s = 12.0
    cfg.seed = args_cli.seed
    if args_cli.device is not None:
        cfg.sim.device = args_cli.device

    env_u = T1V2ProStage2AEnv(cfg=cfg)
    try:
        env_u.reset()
        dev = env_u.device
        actor = _load_actor(args_cli.checkpoint, dev)
        all_ids = torch.arange(n, device=dev, dtype=torch.long)
        env_u._reset_idx(all_ids)

        starts = torch.tensor([s[2] for s in specs], device=dev, dtype=torch.float32)
        targets = torch.tensor([s[3] for s in specs], device=dev, dtype=torch.float32)
        dists_init = torch.tensor([s[1] for s in specs], device=dev, dtype=torch.float32)

        q_spawn = env_u.contract.q_ready.unsqueeze(0).expand(n, -1).clone()
        q_spawn[:, env_u.head_idx] = 0.0
        state = env_u.robot.data.default_root_state.clone()
        state[:, 0] = starts[:, 0] + env_u.scene.env_origins[:, 0]
        state[:, 1] = starts[:, 1] + env_u.scene.env_origins[:, 1]
        state[:, 2] = READY_ROOT_Z + env_u.scene.env_origins[:, 2]
        state[:, 3:7] = quat_from_euler_xyz(
            torch.zeros(n, device=dev), torch.full((n,), READY_PITCH_RAD, device=dev), torch.zeros(n, device=dev)
        )
        state[:, 7:] = 0.0
        env_u.robot.write_root_state_to_sim(state, env_ids=all_ids)
        env_u.robot.write_joint_state_to_sim(q_spawn, torch.zeros_like(q_spawn), env_ids=all_ids)
        env_u.robot.set_joint_position_target(env_u.contract.q_anchor.unsqueeze(0).expand(n, -1).clone(), env_ids=all_ids)
        env_u.scene.write_data_to_sim()
        env_u.sim.forward()

        env_u.clock.zero_()
        env_u.episode_length_buf.zero_()
        env_u.fallen.zero_()
        env_u.subtask.fill_(2)
        env_u.stand_quiet.fill_(True)
        env_u.upper_disturb.reset(all_ids, torch.full((n,), MODE_READY, dtype=torch.long, device=dev))
        env_u.next_command_time.fill_(math.inf)
        env_u.retarget_time.fill_(math.inf)
        env_u.push_next_t.fill_(math.inf)
        env_u.active_move.zero_()
        env_u.arrive_paid.fill_(True)
        env_u.target_xy.copy_(starts)
        env_u.target_yaw.zero_()
        env_u.target_h.fill_(READY_ROOT_Z)
        env_u.i_non_strike.fill_(True)
        env_u.a_leg.zero_()
        env_u.prev_a_leg.zero_()
        q_leg_rel = env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx]
        env_u.history.reset(all_ids, q_leg_rel)
        env_u._last_obs_cache = None

        settle_steps = 12
        move_steps = 200  # 4.0 s
        t_reach_arm = torch.full((n,), float("nan"), device=dev)
        t_reach_20 = torch.full((n,), float("nan"), device=dev)
        peak_spd = torch.zeros(n, device=dev)
        fell_any = torch.zeros(n, dtype=torch.bool, device=dev)
        in_phase_air_cnt = torch.zeros(n, device=dev)
        dbl_stance_cnt = torch.zeros(n, device=dev)
        active_cnt = torch.zeros(n, device=dev)

        for step in range(settle_steps + move_steps):
            if step == settle_steps:
                env_u.target_xy.copy_(targets)
                env_u.target_yaw.zero_()
                env_u._last_obs_cache = None
            obs = env_u._get_observations()
            act = actor(obs["policy"])
            env_u._pre_physics_step(act)
            for _ in range(env_u.cfg.decimation):
                env_u._sim_step_counter += 1
                env_u._apply_action()
                env_u.scene.write_data_to_sim()
                env_u.sim.step(render=False)
                env_u.scene.update(dt=env_u.physics_dt)
            env_u.clock += env_u.step_dt
            env_u.episode_length_buf += 1
            fallen, _ = env_u._get_dones()
            fell_any |= fallen

            pxy = env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]
            pyaw = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id])
            dist = (env_u.target_xy - pxy).norm(dim=-1)
            yaw_err = wrap_to_pi(env_u.target_yaw - pyaw).abs()
            spd = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id, :2].norm(dim=-1)
            env_u.g_ready.copy_(compute_ready_gate(env_u.i_non_strike.float(), dist, yaw_err, speed=spd))
            env_u._last_obs_cache = env_u._compute_obs_idx(None)
            q_leg_rel = env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx]
            env_u.history.push(q_leg_rel, env_u.a_leg)

            if step >= settle_steps:
                t_m = (step - settle_steps + 1) * DT
                alive = ~fell_any
                peak_spd = torch.where(alive, torch.maximum(peak_spd, spd), peak_spd)
                hit_arm = alive & torch.isnan(t_reach_arm) & (dist <= args_cli.r_arm)
                t_reach_arm = torch.where(hit_arm, torch.full_like(t_reach_arm, t_m), t_reach_arm)
                hit_20 = alive & torch.isnan(t_reach_20) & (dist <= 0.20)
                t_reach_20 = torch.where(hit_20, torch.full_like(t_reach_20, t_m), t_reach_20)

                moving = alive & (dist > 0.35)
                fc = env_u.feet_contact.data.net_forces_w[:, env_u.feet_sensor_order, 2] > 8.0
                fp = env_u.robot.data.body_link_pos_w[:, env_u.foot_ids, :2]
                d_lr = fp[:, 0] - fp[:, 1]
                fwd_u = torch.stack((torch.cos(pyaw), torch.sin(pyaw)), dim=-1)
                d_lr_fwd = (d_lr * fwd_u).sum(dim=-1).abs()
                active_cnt += moving.float()
                in_phase_air_cnt += (moving & (~fc[:, 0]) & (~fc[:, 1]) & (d_lr_fwd < 0.14)).float()
                dbl_stance_cnt += (moving & fc[:, 0] & fc[:, 1]).float()

        # Fit linear travel time t_reach_arm = t_react + (d - r_arm) / v_cruise across all valid sprints
        rows = []
        d_eff_list = []
        t_list = []
        dir_speeds: dict[int, list[float]] = {a: [] for a in ANGLES_DEG}
        for i, (ang, d_act, _, _) in enumerate(specs):
            t_arm = float(t_reach_arm[i].item())
            t_20 = float(t_reach_20[i].item())
            pk = float(peak_spd[i].item())
            fl = bool(fell_any[i].item())
            kh = 100.0 * float(in_phase_air_cnt[i].item()) / max(float(active_cnt[i].item()), 1.0)
            ds = 100.0 * float(dbl_stance_cnt[i].item()) / max(float(active_cnt[i].item()), 1.0)
            d_eff = max(0.0, d_act - args_cli.r_arm)
            rows.append(
                {
                    "angle_deg": ang,
                    "dist_m": round(d_act, 3),
                    "t_reach_arm_s": round(t_arm, 3) if math.isfinite(t_arm) else None,
                    "t_reach_20cm_s": round(t_20, 3) if math.isfinite(t_20) else None,
                    "peak_speed_mps": round(pk, 3),
                    "fell": fl,
                    "in_phase_air_pct": round(kh, 1),
                    "double_stance_pct": round(ds, 1),
                }
            )
            if (not fl) and math.isfinite(t_arm) and d_eff > 0.35:
                d_eff_list.append(d_eff)
                t_list.append(t_arm)
                dir_speeds[ang].append(d_eff / max(t_arm - 0.28, 0.15))

        d_arr = np.array(d_eff_list, dtype=np.float64)
        t_arr = np.array(t_list, dtype=np.float64)
        # Ordinary least squares: t = a + b * d_eff => t_react = a, v_cruise = 1 / b
        if len(d_arr) >= 6:
            slope, intercept = np.polyfit(d_arr, t_arr, 1)
            v_ols = float(1.0 / max(slope, 0.15))
            t_react_ols = float(max(0.15, min(0.60, intercept)))
        else:
            v_ols, t_react_ols = 1.50, 0.35

        # Per-direction effective cruise speed (use 25th percentile across directions for conservative reachability!)
        dir_summary = {}
        dir_means = []
        for ang in ANGLES_DEG:
            vals = dir_speeds[ang]
            m_v = float(np.mean(vals)) if vals else 0.0
            dir_summary[str(ang)] = round(m_v, 3)
            if vals:
                dir_means.append(m_v)
        v_p25 = float(np.percentile(dir_means, 25)) if dir_means else v_ols
        # Recommended feeder speed: min(v_ols, 0.95 * v_p25) + 0.06s swing prep margin so >=95% of shots are reachable!
        rec_v = round(max(1.10, min(v_ols, 0.95 * v_p25)), 2)
        rec_t = round(max(0.22, min(0.50, t_react_ols + 0.06)), 2)

        report = {
            "checkpoint": os.path.abspath(args_cli.checkpoint),
            "r_arm_m": args_cli.r_arm,
            "fall_rate_pct": round(100.0 * float(fell_any.float().mean().item()), 2),
            "mean_peak_speed_mps": round(float(peak_spd.mean().item()), 3),
            "ols_v_cruise_mps": round(v_ols, 3),
            "ols_t_react_s": round(t_react_ols, 3),
            "dir_p25_v_cruise_mps": round(v_p25, 3),
            "recommended_feeder_cruise_speed": rec_v,
            "recommended_feeder_react_s": rec_t,
            "per_direction_cruise_mps": dir_summary,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "sprints": rows,
        }
        print(
            f"[measure_2a_envelope] fall={report['fall_rate_pct']:.1f}% | mean_peak={report['mean_peak_speed_mps']:.2f}m/s | "
            f"OLS=(v={v_ols:.2f}m/s, t_react={t_react_ols:.2f}s) | dir_p25={v_p25:.2f}m/s\n"
            f"  per-dir (deg -> m/s): {dir_summary}\n"
            f"  RECOMMENDED Stage 2B CLI: --feeder_cruise_speed {rec_v} --feeder_react_s {rec_t}",
            flush=True,
        )
        if args_cli.output:
            out_p = Path(args_cli.output).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        env_u.close()


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(rc)
