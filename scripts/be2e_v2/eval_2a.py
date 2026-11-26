"""Phase 1 deterministic acceptance benchmark for Stage 2A under exact ``1 ms x 20`` ``eval-play`` physics."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, help="Trained Stage 2A MultiCritic checkpoint .pt.")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, default=Path("logs/phase1/stage2a_eval.json"))
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims  # noqa: E402
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM, compute_ready_gate  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import (  # noqa: E402
    DEFAULT_ROOT_Z,
    NUM_LEG_JOINTS,
    READY_PITCH_RAD,
    READY_ROOT_Z,
)
from badmintonlab_game.be2e_v2.upper_disturbance import MODE_EXPLOSIVE_SWING, MODE_READY  # noqa: E402
from badmintonlab_game.skill.contract import world_to_heading, wrap_to_pi, yaw_from_quat  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


def _load_deterministic_actor(ckpt_path: str, device: str) -> torch.nn.Module:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    msd = payload["model_state_dict"]
    actor_sd = {k[len("actor.") :]: v for k, v in msd.items() if k.startswith("actor.")}
    hidden = infer_ln_mlp_hidden_dims(actor_sd, prefix="")
    in_dim = int(actor_sd["0.weight"].shape[1])
    if in_dim != STAGE2A_ACTOR_DIM:
        raise ValueError(f"Expected actor input dim {STAGE2A_ACTOR_DIM}, got {in_dim}")
    actor = build_ln_mlp(in_dim, NUM_LEG_JOINTS, hidden, activation="elu")
    actor.load_state_dict(actor_sd, strict=True)
    return actor.to(device).eval()


def _setup_suite(
    env_u,
    *,
    spawn_default_q: bool = False,
    upper_mode: int = MODE_READY,
    i_non_strike: bool = True,
    target_h: float = READY_ROOT_Z,
    spawn_x: float = -3.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, dev = env_u.num_envs, env_u.device
    all_ids = torch.arange(n, device=dev, dtype=torch.long)
    env_u._reset_idx(all_ids)

    q_spawn = (env_u.contract.default_q if spawn_default_q else env_u.contract.q_ready).unsqueeze(0).expand(n, -1).clone()
    q_spawn[:, env_u.head_idx] = 0.0
    pitch0 = 0.0 if spawn_default_q else READY_PITCH_RAD
    z0 = DEFAULT_ROOT_Z if spawn_default_q else READY_ROOT_Z

    state = env_u.robot.data.default_root_state.clone()
    state[:, 0] = spawn_x + env_u.scene.env_origins[:, 0]
    state[:, 1] = 0.0 + env_u.scene.env_origins[:, 1]
    state[:, 2] = z0 + env_u.scene.env_origins[:, 2]
    state[:, 3:7] = quat_from_euler_xyz(torch.zeros(n, device=dev), torch.full((n,), pitch0, device=dev), torch.zeros(n, device=dev))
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
    env_u.stand_quiet.fill_(upper_mode == MODE_READY)
    env_u.upper_disturb.reset(all_ids, torch.full((n,), upper_mode, dtype=torch.long, device=dev))
    env_u.next_command_time.fill_(math.inf)
    env_u.retarget_time.fill_(math.inf)
    env_u.push_next_t.fill_(math.inf)
    env_u.active_move.zero_()
    env_u.arrive_paid.fill_(True)

    pelvis_xy0 = (env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]).clone()
    pelvis_yaw0 = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id]).clone()
    env_u.target_xy.copy_(pelvis_xy0)
    env_u.target_yaw.copy_(pelvis_yaw0)
    env_u.target_h.fill_(float(target_h))
    env_u.i_non_strike.fill_(bool(i_non_strike))
    env_u.g_ready.copy_(
        compute_ready_gate(
            env_u.i_non_strike.float(),
            torch.zeros(n, device=dev),
            torch.zeros(n, device=dev),
            speed=torch.zeros(n, device=dev),
        )
    )
    env_u.a_leg.zero_()
    env_u.prev_a_leg.zero_()
    q_leg_rel = env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx]
    env_u.history.reset(all_ids, q_leg_rel)
    env_u._last_obs_cache = None
    return pelvis_xy0, pelvis_yaw0


def _step_frozen(env_u, actor: torch.nn.Module, actions_override: torch.Tensor | None = None):
    """Run one 50 Hz step without triggering random task resets mid-suite (records fallen_ever)."""
    obs = env_u._get_observations()
    with torch.no_grad():
        act = actor(obs["policy"]) if actions_override is None else actions_override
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
        pelvis_xy = env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]
        pelvis_yaw = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id])
        pos_err = (env_u.target_xy - pelvis_xy).norm(dim=-1)
        yaw_err = wrap_to_pi(env_u.target_yaw - pelvis_yaw).abs()
        spd = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id, :2].norm(dim=-1)
        env_u.g_ready.copy_(compute_ready_gate(env_u.i_non_strike.float(), pos_err, yaw_err, speed=spd))
        env_u._last_obs_cache = env_u._compute_obs_idx(None)
        q_leg_rel = env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx]
        env_u.history.push(q_leg_rel, env_u.a_leg)
    return fallen


@hydra_task_config("T1-Be2eV2-Stage2A-v0", "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 12.0
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    env = gym.make("T1-Be2eV2-Stage2A-v0", cfg=env_cfg)
    try:
        env.reset()
        env_u = env.unwrapped
        n, dev = env_u.num_envs, env_u.device
        actor = _load_deterministic_actor(args_cli.checkpoint, dev)
        results: dict = {"checkpoint": str(args_cli.checkpoint), "num_envs": n, "dt": env_u.physics_dt}

        # 1. 5 s Closed-Loop Quiet Ready Stance (Gate: mean max XY drift < 1.0 cm, 0 falls)
        p0, y0 = _setup_suite(env_u, spawn_default_q=False, upper_mode=MODE_READY, i_non_strike=True)
        z0 = READY_ROOT_Z
        fallen_ever = torch.zeros(n, dtype=torch.bool, device=dev)
        max_xy_drift = torch.zeros(n, device=dev)
        max_z_drift = torch.zeros(n, device=dev)
        q_rms_acc = torch.zeros(n, device=dev)
        for _ in range(250):  # 5.0 s
            f = _step_frozen(env_u, actor)
            fallen_ever |= f
            alive = ~fallen_ever
            pxy = env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]
            rz = env_u.robot.data.root_pos_w[:, 2] - env_u.scene.env_origins[:, 2]
            max_xy_drift = torch.where(alive, torch.maximum(max_xy_drift, (pxy - p0).norm(dim=-1)), max_xy_drift)
            max_z_drift = torch.where(alive, torch.maximum(max_z_drift, (rz - z0).abs()), max_z_drift)
            q_rms = (env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx]).square().mean(dim=-1).sqrt()
            q_rms_acc += q_rms
        results["quiet_ready_5s"] = {
            "falls": int(fallen_ever.sum().item()),
            "mean_max_xy_drift_cm": float(100.0 * max_xy_drift.mean().item()),
            "p95_max_xy_drift_cm": float(100.0 * torch.quantile(max_xy_drift, 0.95).item()),
            "mean_max_z_drift_cm": float(100.0 * max_z_drift.mean().item()),
            "mean_q_leg_rms_rad": float((q_rms_acc / 250.0).mean().item()),
        }

        # 2. Full-Torque Waist Twist + Explosive Arm Whip Disturbance (4 s)
        p0, y0 = _setup_suite(env_u, spawn_default_q=False, upper_mode=MODE_EXPLOSIVE_SWING, i_non_strike=True)
        fallen_ever.zero_()
        yaw_err_sum = torch.zeros(n, device=dev)
        pos_err_sum = torch.zeros(n, device=dev)
        for _ in range(200):
            f = _step_frozen(env_u, actor)
            fallen_ever |= f
            pxy = env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]
            pyaw = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id])
            pos_err_sum += (pxy - p0).norm(dim=-1)
            yaw_err_sum += wrap_to_pi(pyaw - y0).abs()
        results["waist_whip_disturbance_4s"] = {
            "falls": int(fallen_ever.sum().item()),
            "fall_rate": float(fallen_ever.float().mean().item()),
            "mean_pelvis_yaw_err_deg": float(math.degrees(1.0) * (yaw_err_sum / 200.0).mean().item()),
            "mean_pos_err_cm": float(100.0 * (pos_err_sum / 200.0).mean().item()),
        }

        # 3. Omnidirectional 3.5 m Sprint & Stop across 8 compass angles (4.5 s)
        p0, y0 = _setup_suite(env_u, spawn_default_q=False, upper_mode=MODE_READY, i_non_strike=True, spawn_x=-4.5)
        angles = torch.arange(n, device=dev, dtype=torch.float32) * (2.0 * math.pi / 8.0)
        targets = p0 + 3.5 * torch.stack((angles.cos(), angles.sin()), dim=-1)
        env_u.target_xy.copy_(targets)
        env_u.g_ready.zero_()
        fallen_ever.zero_()
        peak_spd = torch.zeros(n, device=dev)
        sprint_yaw_sum = torch.zeros(n, device=dev)
        sprint_yaw_cnt = torch.zeros(n, device=dev)
        sprint_yaw_max = torch.zeros(n, device=dev)
        body_vx_sum = torch.zeros(n, device=dev)
        accel_pitch_sum = torch.zeros(n, device=dev)
        accel_pitch_cnt = torch.zeros(n, device=dev)
        brake_pitch_min = torch.full((n,), math.pi, device=dev)
        for _ in range(225):
            f = _step_frozen(env_u, actor)
            fallen_ever |= f
            pxy = env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]
            vel_w = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id]
            spd = vel_w[:, :2].norm(dim=-1)
            peak_spd = torch.where(~fallen_ever, torch.maximum(peak_spd, spd), peak_spd)
            dist_now = (pxy - targets).norm(dim=-1)
            moving = (dist_now > 0.40) & (~fallen_ever)
            pyaw = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id])
            yerr = wrap_to_pi(pyaw - y0).abs()
            vel_p = world_to_heading(vel_w, pyaw)
            gx, gy, gz = env_u.robot.data.projected_gravity_b.unbind(-1)
            pitch = torch.atan2(gx, torch.hypot(gy, gz).clamp_min(1e-6))
            sprint_yaw_sum += torch.where(moving, yerr, torch.zeros_like(yerr))
            sprint_yaw_cnt += moving.float()
            sprint_yaw_max = torch.where(moving, torch.maximum(sprint_yaw_max, yerr), sprint_yaw_max)
            body_vx_sum += torch.where(moving, vel_p[:, 0], torch.zeros_like(yerr))
            accel_mask = (dist_now > 1.50) & (vel_p[:, 0] > 0.25) & (~fallen_ever)
            accel_pitch_sum += torch.where(accel_mask, pitch, torch.zeros_like(pitch))
            accel_pitch_cnt += accel_mask.float()
            brake_mask = (dist_now < 1.20) & (vel_p[:, 0] > 0.25) & (~fallen_ever)
            brake_pitch_min = torch.where(brake_mask, torch.minimum(brake_pitch_min, pitch), brake_pitch_min)
        final_pxy = env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]
        final_err = (final_pxy - targets).norm(dim=-1)
        final_spd = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id, :2].norm(dim=-1)
        dir_names = ("fwd", "dFL", "left", "dBL", "back", "dBR", "right", "dFR")
        fwd_mask = (torch.arange(n, device=dev) % 8) == 0
        lat_mask = ((torch.arange(n, device=dev) % 8) == 2) | ((torch.arange(n, device=dev) % 8) == 6)
        back_mask = (torch.arange(n, device=dev) % 8) == 4
        fwd_brake_valid = brake_pitch_min[fwd_mask] < 3.0
        results["omni_sprint_stop_350cm"] = {
            "falls": int(fallen_ever.sum().item()),
            "per_direction_falls": {
                nm: int(fallen_ever[(torch.arange(n, device=dev) % 8) == k].sum().item())
                for k, nm in enumerate(dir_names)
            },
            "peak_speed_all_mps": float(peak_spd.mean().item()),
            "peak_speed_fwd_mps": float(peak_spd[fwd_mask].mean().item()),
            "peak_speed_lat_mps": float(peak_spd[lat_mask].mean().item()),
            "peak_speed_back_mps": float(peak_spd[back_mask].mean().item()),
            "sprint_mean_yaw_err_deg": float(
                math.degrees(1.0) * (sprint_yaw_sum / sprint_yaw_cnt.clamp_min(1.0)).mean().item()
            ),
            "sprint_max_yaw_err_deg": float(math.degrees(1.0) * sprint_yaw_max.mean().item()),
            "fwd_sprint_mean_yaw_err_deg": float(
                math.degrees(1.0) * (sprint_yaw_sum[fwd_mask] / sprint_yaw_cnt[fwd_mask].clamp_min(1.0)).mean().item()
            ),
            "fwd_sprint_mean_body_vx_mps": float(
                (body_vx_sum[fwd_mask] / sprint_yaw_cnt[fwd_mask].clamp_min(1.0)).mean().item()
            ),
            "fwd_accel_mean_pitch_deg": float(
                math.degrees(1.0) * (accel_pitch_sum[fwd_mask] / accel_pitch_cnt[fwd_mask].clamp_min(1.0)).mean().item()
            ),
            "fwd_brake_min_pitch_deg": float(
                math.degrees(1.0) * brake_pitch_min[fwd_mask][fwd_brake_valid].mean().item()
            )
            if fwd_brake_valid.any()
            else 0.0,
            "arrive_within_25cm_rate": float(((final_err < 0.25) & (~fallen_ever)).float().mean().item()),
            "mean_final_pos_err_cm": float(100.0 * final_err[~fallen_ever].mean().item()) if (~fallen_ever).any() else -1.0,
            "mean_final_speed_mps": float(final_spd[~fallen_ever].mean().item()) if (~fallen_ever).any() else -1.0,
        }

        # 4. Ground Height Lunge Tracking across [0.55, 0.60, 0.6548, 0.69] m
        p0, y0 = _setup_suite(env_u, spawn_default_q=False, upper_mode=MODE_READY, i_non_strike=False)
        fallen_ever.zero_()
        heights = (0.55, 0.60, READY_ROOT_Z, 0.69)
        per_h_err: dict[str, float] = {}
        sq_all = torch.zeros(n, device=dev)
        cnt_all = 0
        for h_val in heights:
            env_u.target_h.fill_(h_val)
            env_u.i_non_strike.fill_(abs(h_val - READY_ROOT_Z) < 1e-3)
            for s in range(60):  # 1.2 s per step
                f = _step_frozen(env_u, actor)
                fallen_ever |= f
                if s >= 30:  # steady second half
                    rz = env_u.robot.data.root_pos_w[:, 2] - env_u.scene.env_origins[:, 2]
                    err = rz - h_val
                    sq_all += err.square()
                    cnt_all += 1
            rz = env_u.robot.data.root_pos_w[:, 2] - env_u.scene.env_origins[:, 2]
            per_h_err[f"h_{h_val:.2f}_abs_err_cm"] = float(100.0 * (rz - h_val).abs().mean().item())
        results["height_lunge_tracking"] = {
            "falls": int(fallen_ever.sum().item()),
            "steady_rmse_cm": float(100.0 * (sq_all / max(cnt_all, 1)).sqrt().mean().item()),
            **per_h_err,
        }

        # 5. Default-q Fallback Recovery (3 s)
        p0, y0 = _setup_suite(env_u, spawn_default_q=True, upper_mode=MODE_READY, i_non_strike=True)
        fallen_ever.zero_()
        for _ in range(150):
            f = _step_frozen(env_u, actor)
            fallen_ever |= f
        final_q_rms = (env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx]).square().mean(dim=-1).sqrt()
        results["default_q_recovery_3s"] = {
            "falls": int(fallen_ever.sum().item()),
            "final_q_leg_rms_rad": float(final_q_rms[~fallen_ever].mean().item()) if (~fallen_ever).any() else -1.0,
        }

        args_cli.output.parent.mkdir(parents=True, exist_ok=True)
        args_cli.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("=== STAGE 2A PHASE 1 EVALUATION ===", flush=True)
        print(json.dumps(results, indent=2), flush=True)
    finally:
        env.close()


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
