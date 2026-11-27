"""Phase 2 deterministic acceptance benchmark for Stage 2B under exact ``1 ms x 20`` ``eval-play`` physics."""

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
parser.add_argument("--checkpoint", required=True, help="Trained Stage 2B (13-D) or Stage 2C (25-D) checkpoint .pt.")
parser.add_argument("--stage2a_checkpoint", required=True, help="Frozen Stage 2A checkpoint .pt.")
parser.add_argument(
    "--stage2b_base_checkpoint",
    default=None,
    help="Optional override for frozen Stage 2B base checkpoint (auto-read from Stage 2C dual_frozen checkpoint).",
)
parser.add_argument(
    "--leg_residual_scale",
    type=float,
    default=None,
    help="Override Stage 2C leg residual scale (auto-detected from checkpoint infos or 0.25 for 25-D).",
)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, default=Path("logs/phase2/stage2b_eval.json"))
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e import ball_feeder as BF  # noqa: E402
from badmintonlab_game.be2e import ball_state as BS  # noqa: E402
from badmintonlab_game.be2e import rewards as RW  # noqa: E402
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims  # noqa: E402
from badmintonlab_game.be2e_v2.obs_2b import (  # noqa: E402
    DEFAULT_LEG_RESIDUAL_SCALE,
    STAGE2B_ACTOR_DIM,
    STAGE2C_ACTION_DIM,
    infer_stage2b_actor_out_dim,
)
from badmintonlab_game.be2e_v2.obs_v2 import compute_ready_gate  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import (  # noqa: E402
    READY_PITCH_RAD,
    READY_ROOT_Z,
    V2_SERVE_SPAWN_X,
    V2_SERVE_SPAWN_Y,
    V2_SERVE_SPAWN_YAW,
)
from badmintonlab_game.skill.contract import wrap_to_pi  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2b_cfg import (  # noqa: E402
    SUBTASK_2B_RALLY,
    SUBTASK_2B_RECEIVE,
    SUBTASK_2B_SERVE,
)
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


def _load_deterministic_actor_2b(ckpt_path: str, device: torch.device) -> tuple[torch.nn.Module, int, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"]
    out_dim = infer_stage2b_actor_out_dim(sd)
    hdims = infer_ln_mlp_hidden_dims(sd, "actor.")
    actor = build_ln_mlp(STAGE2B_ACTOR_DIM, out_dim, hdims).to(device)
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    actor.load_state_dict(actor_sd, strict=True)
    actor.eval()
    infos = ckpt.get("infos") if isinstance(ckpt.get("infos"), dict) else {}
    res_mode = str(infos.get("residual_mode", "leg_only" if out_dim >= STAGE2C_ACTION_DIM else "none"))
    base_ckpt = args_cli.stage2b_base_checkpoint or str(infos.get("stage2b_base_checkpoint", ""))
    leg_scale = (
        float(args_cli.leg_residual_scale)
        if args_cli.leg_residual_scale is not None
        else float(infos.get("leg_residual_scale", DEFAULT_LEG_RESIDUAL_SCALE if out_dim >= STAGE2C_ACTION_DIM else 0.0))
    )
    meta = {
        "residual_mode": res_mode,
        "stage2b_base_checkpoint": base_ckpt,
        "upper_residual_scale": float(infos.get("upper_residual_scale", 0.0)),
        "offset_residual_scale": float(infos.get("offset_residual_scale", 0.0)),
        "leg_residual_scale": leg_scale,
    }
    return actor, out_dim, meta


def _reset_robot_clean(env_u, xy: torch.Tensor, yaw: torch.Tensor, subtask: int) -> None:
    n, dev = env_u.num_envs, env_u.device
    all_ids = torch.arange(n, device=dev, dtype=torch.long)
    env_u.subtask.fill_(subtask)

    root_state = env_u.robot.data.default_root_state.clone()
    root_state[:, :2] = env_u.scene.env_origins[:, :2] + xy
    root_state[:, 2] = env_u.scene.env_origins[:, 2] + READY_ROOT_Z
    root_state[:, 3:7] = quat_from_euler_xyz(
        torch.zeros(n, device=dev), torch.full((n,), READY_PITCH_RAD, device=dev), yaw
    )
    root_state[:, 7:] = 0.0
    env_u.robot.write_root_state_to_sim(root_state, all_ids)

    q0 = env_u.contract.q_ready.unsqueeze(0).expand(n, -1).clone()
    env_u.robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, all_ids)
    env_u.q_target.copy_(env_u.contract.q_anchor.unsqueeze(0).expand(n, -1))
    env_u.robot.set_joint_position_target(env_u.q_target, env_ids=all_ids)
    env_u.scene.write_data_to_sim()
    env_u.sim.step(render=False)
    env_u.scene.update(dt=env_u.physics_dt)

    env_u.clock.zero_()
    env_u.episode_length_buf.zero_()
    env_u.a_2b.zero_()
    env_u.prev_a_2b.zero_()
    env_u.delta_a_2b.zero_()
    env_u.prev_delta_a_2b.zero_()
    env_u.delta_a_leg.zero_()
    env_u.prev_delta_a_leg.zero_()
    env_u.a_leg.zero_()
    env_u.fallen.zero_()
    env_u.home_xy[:, 0] = -3.6
    env_u.home_xy[:, 1] = 0.0
    env_u.leg_history.reset(all_ids, q0[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx])
    env_u.upper_history.reset(all_ids, q0[:, env_u.upper_idx] - env_u.contract.q_ready[env_u.upper_idx])
    env_u._last_obs_cache = None


def _step_frozen(env_u, actor_2b: torch.nn.Module) -> torch.Tensor:
    obs = env_u._get_observations()
    with torch.no_grad():
        act = actor_2b(obs["policy"])
        env_u._pre_physics_step(act)
        for k in range(env_u.cfg.decimation):
            env_u._record_substep(k)
            env_u._apply_shuttle_forces()
            env_u._sim_step_counter += 1
            env_u._apply_action()
            env_u.scene.write_data_to_sim()
            env_u.sim.step(render=False)
            env_u.scene.update(dt=env_u.physics_dt)
        env_u._record_substep(env_u.cfg.decimation)
        env_u._locate_fall_substep()
        env_u._latch_ball_events()
        env_u.clock += env_u.step_dt
        env_u.episode_length_buf += 1
        fallen, _ = env_u._get_dones()

        # Release pending serve if due
        release = env_u.serve_pending & (env_u.clock >= env_u.serve_release_t - 1e-6)
        if release.any():
            r_ids = release.nonzero(as_tuple=False).squeeze(-1)
            env_u._launch_shuttle(
                r_ids,
                env_u._serve_release_local.unsqueeze(0).expand(len(r_ids), 3),
                torch.zeros((len(r_ids), 3), device=env_u.device),
            )
            env_u.serve_pending[r_ids] = False
            env_u.serve_release_t[r_ids] = math.inf

        env_u._refresh_ball_predictions()
        env_u.latched |= (
            env_u.ball_active
            & (~env_u.has_contact)
            & (~env_u.has_landed)
            & (~env_u.i_non_strike)
            & (env_u.intercept_t_imp <= env_u.cfg.task.latch_time_s)
        )
        done_hit = (env_u.has_contact | env_u.has_landed | env_u.missed) & (~env_u.i_non_strike)
        if done_hit.any():
            env_u.i_non_strike |= done_hit
            env_u.latched[done_hit] = False

        pelvis_xy = env_u._pelvis_pos_local()[:, :2]
        pelvis_yaw = env_u._pelvis_yaw()
        speed = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id, :2].norm(dim=-1)
        pos_err = (env_u.home_xy - pelvis_xy).norm(dim=-1)
        yaw_err = wrap_to_pi(0.0 - pelvis_yaw).abs()
        env_u.g_ready.copy_(compute_ready_gate(env_u.i_non_strike.float(), pos_err, yaw_err, speed=speed))

        env_u._last_obs_cache = env_u._compute_obs_idx(None)
        # Note: env_u._pre_physics_step already pushed leg_history; push only upper_history here.
        q_up_rel = env_u.robot.data.joint_pos[:, env_u.upper_idx] - env_u.contract.q_ready[env_u.upper_idx]
        env_u.upper_history.push(q_up_rel, env_u.a_2b)
    return fallen


@hydra_task_config("T1-Be2eV2-Stage2B-v0", "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    probe_actor, out_dim, meta = _load_deterministic_actor_2b(args_cli.checkpoint, torch.device("cpu"))
    del probe_actor
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 20.0
    env_cfg.seed = args_cli.seed
    env_cfg.stage2a_checkpoint = os.path.abspath(args_cli.stage2a_checkpoint)
    env_cfg.stage2b_base_checkpoint = (
        os.path.abspath(meta["stage2b_base_checkpoint"]) if meta["stage2b_base_checkpoint"] else ""
    )
    env_cfg.upper_residual_scale = meta["upper_residual_scale"]
    env_cfg.offset_residual_scale = meta["offset_residual_scale"]
    env_cfg.leg_residual_scale = meta["leg_residual_scale"]
    if out_dim >= STAGE2C_ACTION_DIM:
        env_cfg.action_space = STAGE2C_ACTION_DIM
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    env = gym.make("T1-Be2eV2-Stage2B-v0", cfg=env_cfg)
    try:
        env.reset()
        env_u = env.unwrapped
        n, dev = env_u.num_envs, env_u.device
        all_ids = torch.arange(n, device=dev, dtype=torch.long)
        actor_2b, out_dim, meta = _load_deterministic_actor_2b(args_cli.checkpoint, dev)
        gen = torch.Generator(device=dev).manual_seed(args_cli.seed)

        results: dict = {
            "checkpoint": str(args_cli.checkpoint),
            "stage2a_checkpoint": str(args_cli.stage2a_checkpoint),
            "action_dim": out_dim,
            **meta,
            "num_envs": n,
            "dt": env_u.physics_dt,
        }

        # 1. Official Static-Drop Serve Legality (Gate: >98% legal, 0 high_serve_fault, 0 double_hit)
        sx = (
            V2_SERVE_SPAWN_X[0]
            + torch.rand(n, device=dev, generator=gen) * (V2_SERVE_SPAWN_X[1] - V2_SERVE_SPAWN_X[0])
            + (torch.rand(n, device=dev, generator=gen) * 2.0 - 1.0) * 0.10
        )
        sy = (
            V2_SERVE_SPAWN_Y[0]
            + torch.rand(n, device=dev, generator=gen) * (V2_SERVE_SPAWN_Y[1] - V2_SERVE_SPAWN_Y[0])
            + (torch.rand(n, device=dev, generator=gen) * 2.0 - 1.0) * 0.10
        )
        s_xy = torch.stack((sx, sy), dim=-1)
        s_yaw = (
            V2_SERVE_SPAWN_YAW[0]
            + torch.rand(n, device=dev, generator=gen) * (V2_SERVE_SPAWN_YAW[1] - V2_SERVE_SPAWN_YAW[0])
            + (torch.rand(n, device=dev, generator=gen) * 2.0 - 1.0) * 0.06
        )
        _reset_robot_clean(env_u, s_xy, s_yaw, SUBTASK_2B_SERVE)
        env_u._start_serve_shot(all_ids)
        env_u._refresh_ball_predictions()
        fallen_ever = torch.zeros(n, dtype=torch.bool, device=dev)
        pred_clear = torch.zeros(n, dtype=torch.bool, device=dev)
        pred_in = torch.zeros(n, dtype=torch.bool, device=dev)
        pred_err = torch.full((n,), float("nan"), device=dev)
        settled = torch.zeros(n, dtype=torch.bool, device=dev)
        for _ in range(150):  # 3.0 s
            fallen_ever |= _step_frozen(env_u, actor_2b)
            due = env_u.has_contact & (~settled) & (env_u.episode_length_buf >= env_u.contact_step + 2)
            if due.any():
                d_ids = due.nonzero(as_tuple=False).squeeze(-1)
                bp = env_u.shuttle.data.root_pos_w[d_ids] - env_u.scene.env_origins[d_ids]
                bv = env_u.shuttle.data.root_lin_vel_w[d_ids]
                pv = BS.preview_ball_trajectory_fast(bp, bv)
                pred_clear[d_ids] = pv["net_clear"]
                pred_in[d_ids] = pv["land_in_opp"]
                pred_err[d_ids] = (pv["land_p"][:, :2] - env_u.target_landing_court[d_ids]).norm(dim=-1)
                settled[d_ids] = True
        srv_legal = pred_in & (~env_u.high_serve_fault) & (~env_u.double_hit_fault) & (~fallen_ever)
        valid_err = pred_err[pred_clear & torch.isfinite(pred_err)]
        results["serve_legality"] = {
            "falls": int(fallen_ever.sum().item()),
            "contact_rate": float(env_u.has_contact.float().mean().item()),
            "net_clear_rate": float(pred_clear.float().mean().item()),
            "legal_rate": float(srv_legal.float().mean().item()),
            "high_serve_fault_rate": float(env_u.high_serve_fault.float().mean().item()),
            "double_hit_rate": float(env_u.double_hit_fault.float().mean().item()),
            "median_land_err_m": float(valid_err.median().item()) if valid_err.numel() > 0 else -1.0,
        }

        # 2. Symmetric 50/50 FH/BH Receive across Low/Mid/High (0.65 / 1.05 / 1.55 m) + Post-Hit Ready Retraction
        r_xy = torch.tensor([[-3.6, 0.0]] * n, device=dev, dtype=torch.float32)
        r_yaw = torch.zeros(n, device=dev)
        _reset_robot_clean(env_u, r_xy, r_yaw, SUBTASK_2B_RECEIVE)
        env_u._clear_shot(all_ids)
        side = torch.where((torch.arange(n, device=dev) % 2) == 0, -torch.ones(n, device=dev), torch.ones(n, device=dev))
        feed = BF.sample_incoming_feed(
            r_xy,
            dist_range=(1.0, 2.2),
            flight_time_range=(1.15, 1.55),
            hit_height_range=(0.65, 1.58),
            target_bounds=(-6.0, -0.8, -2.2, 2.2),
            max_req_move_speed=2.4,
            min_time_margin=0.40,
            dist_min_per_env=torch.full((n,), 1.0, device=dev),
            dist_max_per_env=torch.full((n,), 2.2, device=dev),
            lateral_heading=r_yaw,
            lateral_side=side,
            generator=gen,
        )
        env_u._launch_shuttle(all_ids, feed["start"], feed["velocity"])
        tgt, arc = BF.sample_target_command(n, dev, (1.2, 5.8), 2.1, (-0.8, 0.8), generator=gen)
        env_u.target_landing_court.copy_(tgt)
        env_u.shot_arc.copy_(arc)
        env_u.required_face.copy_(torch.where(side < 0.0, RW.FOREHAND, RW.BACKHAND).to(torch.int8))
        v_in = (feed["target"] - feed["start"]) / feed["flight_time"].clamp_min(0.25).unsqueeze(-1)
        v_in[:, 2] = (v_in[:, 2] - 3.5).clamp(-12.0, -0.5)
        env_u._plan_target_normal(all_ids, feed["target"], v_in, RW.arc_net_height(arc, tempo=True))
        env_u._refresh_ball_predictions()

        fallen_ever.zero_()
        pred_clear.zero_()
        pred_in.zero_()
        pred_err.fill_(float("nan"))
        settled.zero_()
        for _ in range(180):  # 3.6 s (includes ~1.5 s post-hit return to ready stance)
            fallen_ever |= _step_frozen(env_u, actor_2b)
            due = env_u.has_contact & (~settled) & (env_u.episode_length_buf >= env_u.contact_step + 2)
            if due.any():
                d_ids = due.nonzero(as_tuple=False).squeeze(-1)
                bp = env_u.shuttle.data.root_pos_w[d_ids] - env_u.scene.env_origins[d_ids]
                bv = env_u.shuttle.data.root_lin_vel_w[d_ids]
                pv = BS.preview_ball_trajectory_fast(bp, bv)
                pred_clear[d_ids] = pv["net_clear"]
                pred_in[d_ids] = pv["land_in_opp"]
                pred_err[d_ids] = (pv["land_p"][:, :2] - env_u.target_landing_court[d_ids]).norm(dim=-1)
                settled[d_ids] = True
        fh_mask = env_u.required_face == RW.FOREHAND
        bh_mask = env_u.required_face == RW.BACKHAND
        q_up_end = env_u.robot.data.joint_pos[:, env_u.upper_idx]
        q_up_rms = (q_up_end - env_u.contract.q_ready[env_u.upper_idx]).square().mean(dim=-1).sqrt()
        valid_err = pred_err[pred_clear & torch.isfinite(pred_err)]
        results["receive_fh_bh_balance"] = {
            "falls": int(fallen_ever.sum().item()),
            "contact_rate": float(env_u.has_contact.float().mean().item()),
            "net_clear_rate": float(pred_clear.float().mean().item()),
            "land_in_rate": float(pred_in.float().mean().item()),
            "fh_net_clear_rate": float(pred_clear[fh_mask].float().mean().item()),
            "bh_net_clear_rate": float(pred_clear[bh_mask].float().mean().item()),
            "fh_face_match_rate": float((env_u.has_contact & env_u.shot_face_match)[fh_mask].float().mean().item()),
            "bh_face_match_rate": float((env_u.has_contact & env_u.shot_face_match)[bh_mask].float().mean().item()),
            "median_land_err_m": float(valid_err.median().item()) if valid_err.numel() > 0 else -1.0,
            "post_hit_ready_upper_rms_rad": float(q_up_rms[~fallen_ever].mean().item()) if (~fallen_ever).any() else -1.0,
        }

        # 3. 3-Shot Multi-Rally Chain (consecutive returns with recovery)
        _reset_robot_clean(env_u, r_xy, r_yaw, SUBTASK_2B_RALLY)
        fallen_ever.zero_()
        rally_clears = torch.zeros(n, dtype=torch.long, device=dev)
        alive_chain = torch.ones(n, dtype=torch.bool, device=dev)
        for shot_idx in range(3):
            env_u._start_receive_shot(all_ids)
            env_u._refresh_ball_predictions()
            shot_clear = torch.zeros(n, dtype=torch.bool, device=dev)
            settled.zero_()
            for _ in range(135):  # 2.7 s per rally shot + recovery
                fallen_ever |= _step_frozen(env_u, actor_2b)
                due = env_u.has_contact & (~settled) & (env_u.episode_length_buf >= env_u.contact_step + 2)
                if due.any():
                    d_ids = due.nonzero(as_tuple=False).squeeze(-1)
                    bp = env_u.shuttle.data.root_pos_w[d_ids] - env_u.scene.env_origins[d_ids]
                    bv = env_u.shuttle.data.root_lin_vel_w[d_ids]
                    pv = BS.preview_ball_trajectory_fast(bp, bv)
                    shot_clear[d_ids] = pv["net_clear"] & (~env_u.fault[d_ids])
                    settled[d_ids] = True
            ok_step = alive_chain & shot_clear & (~fallen_ever)
            rally_clears += ok_step.long()
            alive_chain &= ok_step
        results["multi_rally_3shot"] = {
            "falls": int(fallen_ever.sum().item()),
            "three_shot_clear_rate": float((rally_clears >= 3).float().mean().item()),
            "avg_consecutive_clears": float(rally_clears.float().mean().item()),
        }

        args_cli.output.parent.mkdir(parents=True, exist_ok=True)
        args_cli.output.write_text(json.dumps(results, indent=2))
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
