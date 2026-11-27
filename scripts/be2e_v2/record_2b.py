"""Record a Chinese-annotated MP4 showcase video of a trained ``be2e_v2`` Stage 2B policy + frozen Stage 2A.

Example:
    python scripts/be2e_v2/record_2b.py \
        --checkpoint logs/rsl_rl/t1_be2e_v2_s2b/s2b_v2_1ms/model_1999.pt \
        --stage2a_checkpoint logs/rsl_rl/t1_be2e_v2_s2a/s2a_v2_1ms_polish/model_399.pt \
        --output outputs/videos/be2e_v2_s2b_demo.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="Path to Stage 2B (13-D) or Stage 2C (25-D) model_*.pt.")
parser.add_argument("--stage2a_checkpoint", required=True, help="Path to frozen Stage 2A model_*.pt checkpoint.")
parser.add_argument("--stage2b_base_checkpoint", default=None, help="Optional override for dual-frozen Stage 2B base.")
parser.add_argument("--leg_residual_scale", type=float, default=None, help="Optional override for Stage 2C residual.")
parser.add_argument("--output", default="outputs/videos/be2e_v2_s2b_demo.mp4", help="Output MP4 path.")
parser.add_argument("--tag", default="be2e_v2_2B", help="Short label shown in the HUD.")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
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
from badmintonlab_game.be2e_v2.ready_anchor import READY_PITCH_RAD, READY_ROOT_Z  # noqa: E402
from badmintonlab_game.skill.contract import wrap_to_pi  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2b_cfg import (  # noqa: E402
    SUBTASK_2B_RALLY,
    SUBTASK_2B_RECEIVE,
    SUBTASK_2B_SERVE,
    T1Be2eV2Stage2BEnvCfg,
)
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
DT = 0.02


def _font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size, index=2)
    except OSError:
        return ImageFont.load_default()


F_TITLE, F_TEXT, F_SMALL = _font(30, True), _font(22), _font(18)


def _compose(frame: np.ndarray, lines: list[tuple[str, object, tuple[int, int, int]]], width: int = 920) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    box_w = min(width, max(image.size[0] - 32, 320))
    height = sum(getattr(f, "size", 20) + 10 for _, f, _ in lines) + 16
    draw.rounded_rectangle((16, 16, 16 + box_w, 16 + height), 12, fill=(0, 0, 0, 155))
    cy = 24
    for text, f, color in lines:
        draw.text((30, cy), text, font=f, fill=(*color, 255))
        cy += getattr(f, "size", 20) + 10
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def _load_actor_2b(ckpt_path: str, device: torch.device) -> tuple[torch.nn.Module, int, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"]
    out_dim = infer_stage2b_actor_out_dim(sd)
    hdims = infer_ln_mlp_hidden_dims(sd, "actor.")
    actor = build_ln_mlp(STAGE2B_ACTOR_DIM, out_dim, hdims).to(device)
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    actor.load_state_dict(actor_sd, strict=True)
    actor.eval()
    infos = ckpt.get("infos") if isinstance(ckpt.get("infos"), dict) else {}
    leg_scale = (
        float(args_cli.leg_residual_scale)
        if args_cli.leg_residual_scale is not None
        else float(infos.get("leg_residual_scale", DEFAULT_LEG_RESIDUAL_SCALE if out_dim >= STAGE2C_ACTION_DIM else 0.0))
    )
    meta = {
        "stage2b_base_checkpoint": args_cli.stage2b_base_checkpoint or str(infos.get("stage2b_base_checkpoint", "")),
        "upper_residual_scale": float(infos.get("upper_residual_scale", 0.0)),
        "offset_residual_scale": float(infos.get("offset_residual_scale", 0.0)),
        "leg_residual_scale": leg_scale,
    }
    return actor, out_dim, meta


def _reset_scene(env_u, xy: tuple[float, float], yaw: float, subtask: int) -> None:
    dev = env_u.device
    ids = torch.zeros(1, dtype=torch.long, device=dev)
    env_u.subtask.fill_(subtask)
    root = env_u.robot.data.default_root_state.clone()
    root[:, 0] = env_u.scene.env_origins[:, 0] + xy[0]
    root[:, 1] = env_u.scene.env_origins[:, 1] + xy[1]
    root[:, 2] = env_u.scene.env_origins[:, 2] + READY_ROOT_Z
    root[:, 3:7] = quat_from_euler_xyz(
        torch.zeros(1, device=dev), torch.full((1,), READY_PITCH_RAD, device=dev), torch.full((1,), yaw, device=dev)
    )
    root[:, 7:] = 0.0
    env_u.robot.write_root_state_to_sim(root, ids)
    q0 = env_u.contract.q_ready.unsqueeze(0).clone()
    env_u.robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, ids)
    env_u.q_target.copy_(env_u.contract.q_anchor.unsqueeze(0))
    env_u.robot.set_joint_position_target(env_u.q_target, env_ids=ids)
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
    env_u.leg_history.reset(ids, q0[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx])
    env_u.upper_history.reset(ids, q0[:, env_u.upper_idx] - env_u.contract.q_ready[env_u.upper_idx])
    env_u._last_obs_cache = None


def _step_visual(env_u, actor_2b: torch.nn.Module) -> bool:
    """Run one 50 Hz control tick while keeping the shuttle visible through real flight in the video."""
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
            if env_u._sim_step_counter % env_u.cfg.sim.render_interval == 0:
                env_u.sim.render()
            env_u.scene.update(dt=env_u.physics_dt)
        env_u._record_substep(env_u.cfg.decimation)
        env_u._locate_fall_substep()
        env_u._latch_ball_events()
        env_u.clock += env_u.step_dt
        env_u.episode_length_buf += 1
        fallen, _ = env_u._get_dones()

        release = env_u.serve_pending & (env_u.clock >= env_u.serve_release_t - 1e-6)
        if release.any():
            r_ids = release.nonzero(as_tuple=False).squeeze(-1)
            env_u._launch_shuttle(
                r_ids,
                env_u._serve_release_local.unsqueeze(0),
                torch.zeros((1, 3), device=env_u.device),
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
    return bool(fallen[0].item())


def _launch_deterministic_receive(
    env_u, hit_xyz: tuple[float, float, float], flight_s: float, target_xy: tuple[float, float], arc: float, req_face: int
) -> None:
    dev = env_u.device
    ids = torch.zeros(1, dtype=torch.long, device=dev)
    env_u._clear_shot(ids)
    start = torch.tensor([[3.8, -0.4 * hit_xyz[1], 1.75]], device=dev)
    tgt_hit = torch.tensor([[hit_xyz[0], hit_xyz[1], hit_xyz[2]]], device=dev)
    t_f = torch.tensor([flight_s], device=dev)
    vel, _ = BF.solve_launch(start, tgt_hit, t_f, iters=5)
    env_u._launch_shuttle(ids, start, vel)
    env_u.target_landing_court.copy_(torch.tensor([[target_xy[0], target_xy[1]]], device=dev))
    env_u.shot_arc.fill_(arc)
    env_u.required_face.fill_(req_face)
    v_in = (tgt_hit - start) / max(flight_s, 0.25)
    v_in[:, 2] = (v_in[:, 2] - 3.5).clamp(-12.0, -0.5)
    env_u._plan_target_normal(ids, tgt_hit, v_in, RW.arc_net_height(env_u.shot_arc, tempo=True))
    env_u._refresh_ball_predictions()


def main() -> None:
    probe_actor, out_dim, meta = _load_actor_2b(args_cli.checkpoint, torch.device("cpu"))
    del probe_actor
    cfg = T1Be2eV2Stage2BEnvCfg()
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 60.0
    cfg.seed = args_cli.seed
    cfg.stage2a_checkpoint = os.path.abspath(args_cli.stage2a_checkpoint)
    cfg.stage2b_base_checkpoint = (
        os.path.abspath(meta["stage2b_base_checkpoint"]) if meta["stage2b_base_checkpoint"] else ""
    )
    cfg.upper_residual_scale = meta["upper_residual_scale"]
    cfg.offset_residual_scale = meta["offset_residual_scale"]
    cfg.leg_residual_scale = meta["leg_residual_scale"]
    if out_dim >= STAGE2C_ACTION_DIM:
        cfg.action_space = STAGE2C_ACTION_DIM
    if args_cli.device is not None:
        cfg.sim.device = args_cli.device

    raw_env = gym.make("T1-Be2eV2-Stage2B-v0", cfg=cfg, render_mode="rgb_array")
    raw_env.reset()
    env_u = raw_env.unwrapped
    dev = env_u.device
    actor_2b, out_dim, meta = _load_actor_2b(args_cli.checkpoint, dev)

    markers = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/Visuals/be2e_v2_2b",
            markers={
                "target": sim_utils.SphereCfg(
                    radius=0.09,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.85, 0.15), emissive_color=(1.0, 0.85, 0.15)
                    ),
                ),
                "ball_hl": sim_utils.SphereCfg(
                    radius=0.045,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.15, 0.95, 0.35), emissive_color=(0.15, 0.95, 0.35)
                    ),
                ),
            },
        )
    )

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.output)), exist_ok=True)
    writer = imageio.get_writer(
        args_cli.output, fps=int(round(1.0 / DT)), codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=8
    )
    summary: list[dict] = []

    def _run_shot_clip(title: str, total_steps: int) -> dict:
        fell = False
        pred_err = None
        pred_in = False
        pred_clear = False
        settled = False
        for step in range(total_steps):
            fell |= _step_visual(env_u, actor_2b)
            if env_u.has_contact[0] and (not settled) and int(env_u.episode_length_buf[0]) >= int(env_u.contact_step[0]) + 2:
                bp = env_u.shuttle.data.root_pos_w - env_u.scene.env_origins
                bv = env_u.shuttle.data.root_lin_vel_w
                pv = BS.preview_ball_trajectory_fast(bp, bv)
                pred_clear = bool(pv["net_clear"][0].item())
                pred_in = bool(pv["land_in_opp"][0].item())
                pred_err = float((pv["land_p"][0, :2] - env_u.target_landing_court[0]).norm().item())
                settled = True

            # Update court target & shuttle highlight markers + camera
            orig = env_u.scene.env_origins[0]
            t_pos = torch.tensor(
                [[orig[0] + env_u.target_landing_court[0, 0], orig[1] + env_u.target_landing_court[0, 1], orig[2] + 0.05]],
                device=dev,
            )
            b_pos = env_u.shuttle.data.root_pos_w[0:1]
            markers.visualize(
                translations=torch.cat((t_pos, b_pos), dim=0),
                marker_indices=torch.tensor([0, 1], device=dev),
            )
            env_u.viewport_camera_controller.update_view_location(
                eye=(-1.2, -7.2, 3.6), lookat=(0.2, 0.0, 1.0)
            )
            frame = raw_env.render()
            if frame is not None:
                status = (
                    f"已触球 | 过网={'是' if pred_clear else '否'} | 界内={'是' if pred_in else '否'}"
                    + (f" | 落点误差={pred_err:.2f} m" if pred_err is not None else "")
                    if env_u.has_contact[0]
                    else f"来球追踪中 | t={step * DT:.2f} s | g_ready={float(env_u.g_ready[0]):.2f}"
                )
                lines = [
                    (f"[{args_cli.tag}] {title}", F_TITLE, (255, 235, 120)),
                    (status, F_TEXT, (220, 255, 220) if not fell else (255, 110, 110)),
                    (
                        f"发球超限={'是' if env_u.high_serve_fault[0] else '否'} | 连击={'是' if env_u.double_hit_fault[0] else '否'} | 摔倒={'是' if fell else '否'}",
                        F_SMALL,
                        (210, 225, 240),
                    ),
                ]
                writer.append_data(_compose(frame, lines))
        return {
            "scenario": title,
            "fell": fell,
            "contact": bool(env_u.has_contact[0].item()),
            "net_clear": pred_clear,
            "land_in": pred_in,
            "land_err_m": round(pred_err, 3) if pred_err is not None else None,
            "high_serve_fault": bool(env_u.high_serve_fault[0].item()),
            "double_hit_fault": bool(env_u.double_hit_fault[0].item()),
        }

    try:
        # 1. Official static-drop serve (calibrated right-hand forehand serve stance)
        _reset_scene(env_u, (-2.75, 0.58), 0.0, SUBTASK_2B_SERVE)
        env_u._start_serve_shot(torch.zeros(1, dtype=torch.long, device=dev))
        env_u._refresh_ball_predictions()
        summary.append(_run_shot_clip("1/4 官方静态落体发球（<= 1.15 m + 击后收拍）", 145))

        # 2. Forehand right-side mid-high receive
        _reset_scene(env_u, (-3.6, 0.0), 0.0, SUBTASK_2B_RECEIVE)
        _launch_deterministic_receive(env_u, (-2.8, -1.2, 1.15), 1.15, (4.2, 1.2), 0.2, RW.FOREHAND)
        summary.append(_run_shot_clip("2/4 右侧正手中高位回球 → 定点落点", 160))

        # 3. Backhand left-side high receive
        _reset_scene(env_u, (-3.6, 0.0), 0.0, SUBTASK_2B_RECEIVE)
        _launch_deterministic_receive(env_u, (-3.0, 1.3, 1.48), 1.25, (4.8, -1.4), -0.4, RW.BACKHAND)
        summary.append(_run_shot_clip("3/4 左侧反手高球截击 → 击后回防准备姿", 165))

        # 4. 3-shot multi-rally chain
        _reset_scene(env_u, (-3.6, 0.0), 0.0, SUBTASK_2B_RALLY)
        rally_shots = [
            ((-2.8, -1.0, 1.10), 1.10, (4.5, 1.4), 0.3, RW.FOREHAND),
            ((-3.2, 1.1, 1.35), 1.15, (3.2, -1.3), -0.3, RW.BACKHAND),
            ((-2.2, -0.6, 0.90), 1.15, (5.2, 0.8), 0.5, RW.FOREHAND),
        ]
        for idx_s, (h_xyz, fl_s, t_xy, arc_v, rf) in enumerate(rally_shots, 1):
            _launch_deterministic_receive(env_u, h_xyz, fl_s, t_xy, arc_v, rf)
            summary.append(_run_shot_clip(f"4/4 连续多拍第 {idx_s}/3 拍", 125))
    finally:
        writer.close()
        raw_env.close()

    json_path = os.path.splitext(args_cli.output)[0] + ".json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "checkpoint": os.path.abspath(args_cli.checkpoint),
                "stage2a_checkpoint": os.path.abspath(args_cli.stage2a_checkpoint),
                "task": "T1-Be2eV2-Stage2B-v0",
                "dt": 0.001,
                "decimation": 20,
                "scenarios": summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[record_2b] Saved {args_cli.output} & {json_path}", flush=True)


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
