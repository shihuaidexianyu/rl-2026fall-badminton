"""Record a Chinese-annotated MP4 showcase video of a trained ``be2e_v2`` Stage 2A policy.

Example:
    python scripts/be2e_v2/record_2a.py \
        --checkpoint logs/rsl_rl/t1_be2e_v2_s2a/s2a_v2_1ms_polish/model_400.pt \
        --output outputs/videos/be2e_v2_s2a_model400_demo.mp4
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
parser.add_argument("--checkpoint", required=True, help="Path to Stage 2A model_*.pt checkpoint.")
parser.add_argument("--output", default="outputs/videos/be2e_v2_s2a_model400_demo.mp4", help="Output MP4 path.")
parser.add_argument("--tag", default="be2e_v2_2A", help="Short label shown in the HUD.")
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
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims  # noqa: E402
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM, compute_ready_gate  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, READY_PITCH_RAD, READY_ROOT_Z  # noqa: E402
from badmintonlab_game.be2e_v2.upper_disturbance import MODE_EXPLOSIVE_SWING, MODE_READY  # noqa: E402
from badmintonlab_game.skill.contract import wrap_to_pi, yaw_from_quat  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2a_cfg import T1Be2eV2Stage2AEnvCfg  # noqa: E402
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


F_TITLE, F_TEXT, F_SMALL = _font(32, True), _font(23), _font(18)


def _compose(frame: np.ndarray, lines: list[tuple[str, object, tuple[int, int, int]]], width: int = 880) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    box_w = min(width, max(image.size[0] - 32, 320))
    height = sum(getattr(f, "size", 20) + 10 for _, f, _ in lines) + 16
    draw.rounded_rectangle((16, 16, 16 + box_w, 16 + height), 12, fill=(0, 0, 0, 155))
    cy = 24
    for text, f, color in lines:
        draw.text((30, cy), text, font=f, fill=color)
        cy += getattr(f, "size", 20) + 10
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def _badge(frame: np.ndarray, text: str, color: tuple[int, int, int] = (255, 100, 100)) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    w = int(draw.textlength(text, font=F_TITLE)) + 28
    x = image.size[0] - w - 16
    draw.rounded_rectangle((x, 16, x + w, 16 + getattr(F_TITLE, "size", 32) + 22), 12, fill=(0, 0, 0, 175))
    draw.text((x + 14, 24), text, font=F_TITLE, fill=color)
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def _frame_of(env_u, eye: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    env_u.sim.set_camera_view(eye=tuple(float(v) for v in eye), target=tuple(float(v) for v in target))
    return env_u.render()


def _warm_up(env_u, eye: torch.Tensor, target: torch.Tensor, steps: int = 30) -> None:
    for _ in range(steps):
        frame = _frame_of(env_u, eye, target)
        if frame is not None and frame.any():
            return
    print("[record_2a] warning: renderer still empty after warm-up", flush=True)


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


def _setup_scene_state(
    env_u,
    *,
    start_xy: tuple[float, float],
    target_xy: tuple[float, float],
    target_yaw_rad: float = 0.0,
    upper_mode: int = MODE_READY,
    i_non_strike: bool = True,
    target_h: float = READY_ROOT_Z,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, dev = env_u.num_envs, env_u.device
    all_ids = torch.arange(n, device=dev, dtype=torch.long)
    env_u._reset_idx(all_ids)

    q_spawn = env_u.contract.q_ready.unsqueeze(0).expand(n, -1).clone()
    q_spawn[:, env_u.head_idx] = 0.0

    state = env_u.robot.data.default_root_state.clone()
    state[:, 0] = float(start_xy[0]) + env_u.scene.env_origins[:, 0]
    state[:, 1] = float(start_xy[1]) + env_u.scene.env_origins[:, 1]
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
    env_u.stand_quiet.fill_(upper_mode == MODE_READY)
    env_u.upper_disturb.reset(all_ids, torch.full((n,), upper_mode, dtype=torch.long, device=dev))
    env_u.next_command_time.fill_(math.inf)
    env_u.retarget_time.fill_(math.inf)
    env_u.push_next_t.fill_(math.inf)
    env_u.active_move.zero_()
    env_u.arrive_paid.fill_(True)

    pelvis_xy0 = (env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]).clone()
    pelvis_yaw0 = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id]).clone()
    tgt_xy = torch.tensor(target_xy, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1)
    if abs(target_xy[0] - start_xy[0]) < 1e-6 and abs(target_xy[1] - start_xy[1]) < 1e-6:
        env_u.target_xy.copy_(pelvis_xy0)
    else:
        env_u.target_xy.copy_(tgt_xy)
    env_u.target_yaw.fill_(float(target_yaw_rad))
    env_u.target_h.fill_(float(target_h))
    env_u.i_non_strike.fill_(bool(i_non_strike))

    pos_err = (env_u.target_xy - pelvis_xy0).norm(dim=-1)
    yaw_err = wrap_to_pi(env_u.target_yaw - pelvis_yaw0).abs()
    spd0 = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id, :2].norm(dim=-1)
    env_u.g_ready.copy_(compute_ready_gate(env_u.i_non_strike.float(), pos_err, yaw_err, speed=spd0))

    env_u.a_leg.zero_()
    env_u.prev_a_leg.zero_()
    q_leg_rel = env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx]
    env_u.history.reset(all_ids, q_leg_rel)
    env_u._last_obs_cache = None
    return pelvis_xy0, pelvis_yaw0


def _step_frozen(env_u, actor: torch.nn.Module):
    """Run one 50 Hz step matching exact training observation & history timing."""
    obs = env_u._get_observations()
    with torch.no_grad():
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


def main() -> None:
    cfg = T1Be2eV2Stage2AEnvCfg()
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 60.0
    cfg.seed = args_cli.seed
    if args_cli.device is not None:
        cfg.sim.device = args_cli.device

    raw_env = gym.make("T1-Be2eV2-Stage2A-v0", cfg=cfg, render_mode="rgb_array")
    raw_env.reset()
    env_u = raw_env.unwrapped
    dev = env_u.device
    actor = _load_deterministic_actor(args_cli.checkpoint, dev)

    dots = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/Visuals/be2e_v2_2a",
            markers={
                "ring": sim_utils.SphereCfg(
                    radius=0.03,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.15, 0.95, 0.35), emissive_color=(0.15, 0.95, 0.35)
                    ),
                ),
                "center": sim_utils.SphereCfg(
                    radius=0.055,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.85, 0.15), emissive_color=(1.0, 0.85, 0.15)
                    ),
                ),
                "robot": sim_utils.SphereCfg(
                    radius=0.038,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.30, 0.10), emissive_color=(1.0, 0.30, 0.10)
                    ),
                ),
            },
        )
    )

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.output)), exist_ok=True)
    writer = imageio.get_writer(
        args_cli.output, fps=int(round(1.0 / DT)), codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=8
    )

    ring_angles = torch.linspace(0.0, 2.0 * math.pi, 17)[:-1]
    ring_offsets = torch.stack((0.16 * ring_angles.cos(), 0.16 * ring_angles.sin()), dim=-1)

    scenarios = [
        {
            "kind": "quiet_ready",
            "title": "1/6 默认准备姿态吸引子（原地静立 3.5 s）",
            "start_xy": (-3.2, 0.0),
            "target_xy": (-3.2, 0.0),
            "upper_mode": MODE_READY,
            "i_non_strike": True,
            "steps": 175,
            "camera": "closeup",
        },
        {
            "kind": "waist_whip",
            "title": "2/6 满力矩扭腰 + 爆发挥拍抗扰动（3.5 s）",
            "start_xy": (-3.2, 0.0),
            "target_xy": (-3.2, 0.0),
            "upper_mode": MODE_EXPLOSIVE_SWING,
            "i_non_strike": True,
            "steps": 175,
            "camera": "closeup",
        },
        {
            "kind": "sprint",
            "title": "3/6 前冲上网急停 → 自动锁回准备姿（3.0 m）",
            "start_xy": (-4.5, 0.0),
            "target_xy": (-1.5, 0.0),
            "upper_mode": MODE_READY,
            "i_non_strike": True,
            "settle_steps": 20,
            "move_steps": 180,
            "post_hold_steps": 50,
            "camera": "follow",
        },
        {
            "kind": "sprint",
            "title": "4/6 左侧高速滑步防守 → 急停回正（2.5 m）",
            "start_xy": (-3.2, -1.2),
            "target_xy": (-3.2, 1.3),
            "upper_mode": MODE_READY,
            "i_non_strike": True,
            "settle_steps": 20,
            "move_steps": 180,
            "post_hold_steps": 50,
            "camera": "follow",
        },
        {
            "kind": "sprint",
            "title": "5/6 后退斜撤步法 → 急停稳态（2.86 m）",
            "start_xy": (-2.5, 0.8),
            "target_xy": (-5.0, -0.6),
            "upper_mode": MODE_READY,
            "i_non_strike": True,
            "settle_steps": 20,
            "move_steps": 180,
            "post_hold_steps": 50,
            "camera": "follow",
        },
        {
            "kind": "height_lunge",
            "title": "6/6 弓步重心高度跟踪（0.55 → 0.69 → 0.655 m）",
            "start_xy": (-3.2, 0.0),
            "target_xy": (-3.2, 0.0),
            "upper_mode": MODE_READY,
            "heights": (0.55, 0.69, READY_ROOT_Z),
            "steps_per_h": 80,  # 1.6 s each -> 4.8 s
            "camera": "closeup",
        },
    ]

    summary: list[dict] = []
    warmed = False
    try:
        for sc in scenarios:
            kind = sc["kind"]
            title = sc["title"]
            s_xy = sc["start_xy"]
            t_xy = sc["target_xy"]

            p0, y0 = _setup_scene_state(
                env_u,
                start_xy=s_xy,
                target_xy=t_xy,
                target_yaw_rad=0.0,
                upper_mode=sc["upper_mode"],
                i_non_strike=sc.get("i_non_strike", True),
                target_h=READY_ROOT_Z,
            )

            origin = env_u.scene.env_origins[0].cpu()
            pelvis0 = env_u.robot.data.body_link_pos_w[0, env_u.waist_id].cpu()
            cam_pos = pelvis0.clone()
            if not warmed:
                _warm_up(env_u, pelvis0 + torch.tensor([-1.8, -2.5, 1.5]), pelvis0 + torch.tensor([0.1, 0.0, 0.1]))
                warmed = True

            settle_steps = sc.get("settle_steps", 0)
            total_steps = sc["steps"] if kind in ("quiet_ready", "waist_whip") else (
                sc["steps_per_h"] * len(sc["heights"]) if kind == "height_lunge" else settle_steps + sc["move_steps"]
            )
            if kind == "sprint":
                env_u.target_xy.copy_(p0)
                env_u.target_yaw.copy_(y0)

            fell = False
            peak_speed = 0.0
            max_xy_drift_cm = 0.0
            max_yaw_err_deg = 0.0
            q_rms_list: list[float] = []
            h_err_sq_steady: list[float] = []
            arrived_t: float | None = None
            stable_s = 0.0
            post_arrive_hold = 0
            last_frame: np.ndarray | None = None

            tgt_tensor = torch.tensor([t_xy], device=dev, dtype=torch.float32)

            for step in range(total_steps):
                if kind == "sprint" and step == settle_steps:
                    env_u.target_xy.copy_(tgt_tensor)
                    env_u.target_yaw.fill_(0.0)
                    env_u._last_obs_cache = None

                if kind == "height_lunge":
                    stage_idx = min(step // sc["steps_per_h"], len(sc["heights"]) - 1)
                    h_val = float(sc["heights"][stage_idx])
                    env_u.target_h.fill_(h_val)
                    env_u.i_non_strike.fill_(abs(h_val - READY_ROOT_Z) < 1e-3)
                    env_u._last_obs_cache = None

                f = _step_frozen(env_u, actor)
                fell_now = bool(f[0].item())
                fell = fell or fell_now

                data = env_u.robot.data
                pelvis_w = data.body_link_pos_w[0, env_u.waist_id].cpu()
                root_z = float(data.root_pos_w[0, 2].cpu() - origin[2])
                pelvis_local_xy = pelvis_w[:2] - origin[:2]
                tgt_cur_xy = env_u.target_xy[0].cpu()
                dist = float((pelvis_local_xy - tgt_cur_xy).norm().item())
                drift_p0_cm = 100.0 * float((pelvis_local_xy - p0[0].cpu()).norm().item())
                speed = float(data.body_com_lin_vel_w[0, env_u.waist_id, :2].norm().cpu().item())
                pyaw = yaw_from_quat(data.body_link_quat_w[:, env_u.waist_id])
                yaw_err_deg = math.degrees(float(wrap_to_pi(env_u.target_yaw - pyaw)[0].cpu().item()))
                q_rms = float(
                    (data.joint_pos[0, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx])
                    .square()
                    .mean()
                    .sqrt()
                    .cpu()
                    .item()
                )
                g_r = float(env_u.g_ready[0].cpu().item())

                max_xy_drift_cm = max(max_xy_drift_cm, drift_p0_cm)
                max_yaw_err_deg = max(max_yaw_err_deg, abs(yaw_err_deg))
                q_rms_list.append(q_rms)

                if kind == "sprint" and step >= settle_steps:
                    t_move = (step - settle_steps) * DT
                    peak_speed = max(peak_speed, speed)
                    if dist <= 0.16 and speed <= 0.25 and abs(math.radians(yaw_err_deg)) <= 0.20 and not fell_now:
                        stable_s += DT
                    else:
                        stable_s = 0.0
                    if arrived_t is None and stable_s >= 0.25 - 1e-6:
                        arrived_t = t_move

                if kind == "height_lunge":
                    local_s = step % sc["steps_per_h"]
                    if local_s >= sc["steps_per_h"] // 2:
                        h_err_sq_steady.append((root_z - float(env_u.target_h[0].cpu().item())) ** 2)

                # Update 3D ground markers
                vis_xy = tgt_cur_xy if kind != "sprint" else torch.tensor(t_xy)
                tgt_w = origin[:2] + vis_xy
                ring_pts = torch.cat(
                    (tgt_w.unsqueeze(0) + ring_offsets, torch.full((len(ring_offsets), 1), origin[2] + 0.028)), dim=-1
                )
                center_pt = torch.tensor([[tgt_w[0], tgt_w[1], origin[2] + 0.045]])
                robot_pt = torch.tensor([[pelvis_w[0], pelvis_w[1], origin[2] + 0.032]])
                all_pts = torch.cat((ring_pts, center_pt, robot_pt), dim=0)
                all_ids = torch.cat(
                    (torch.zeros(len(ring_offsets), dtype=torch.long), torch.tensor([1, 2], dtype=torch.long))
                )
                dots.visualize(all_pts, marker_indices=all_ids)

                # Camera update
                if sc["camera"] == "closeup":
                    focus = torch.tensor([pelvis_w[0] + 0.10, pelvis_w[1], origin[2] + 0.58])
                    eye = torch.tensor([pelvis_w[0] - 1.70, pelvis_w[1] - 2.40, origin[2] + 1.45])
                else:
                    mid = 0.72 * pelvis_w + 0.28 * torch.tensor([tgt_w[0], tgt_w[1], pelvis_w[2]])
                    cam_pos = 0.88 * cam_pos + 0.12 * mid
                    focus = torch.tensor([cam_pos[0] + 0.25, cam_pos[1], origin[2] + 0.55])
                    eye = torch.tensor([cam_pos[0] - 2.35, cam_pos[1] - 3.35, origin[2] + 2.25])

                frame = _frame_of(env_u, eye, focus)

                if kind == "quiet_ready":
                    lines = [
                        (title, F_TITLE, (255, 255, 255)),
                        (
                            f"状态：吸引子稳态保持 (g_ready={g_r:.2f}) · t={step * DT:.2f} s",
                            F_TEXT,
                            (120, 255, 150),
                        ),
                        (
                            f"XY 漂移 {drift_p0_cm:4.2f} cm  |  腿关节误差 q_leg_rms {q_rms:.3f} rad  |  高度 {root_z:.3f} m",
                            F_TEXT,
                            (235, 235, 235),
                        ),
                        (
                            f"{args_cli.tag} · 1ms×20 · 绿圈=0.16m · 黄点=锚定点 · 红点=骨盆投影",
                            F_SMALL,
                            (195, 205, 215),
                        ),
                    ]
                elif kind == "waist_whip":
                    lines = [
                        (title, F_TITLE, (255, 255, 255)),
                        (
                            f"状态：上肢 25Nm 扭腰 + 18Nm 甩臂扰动中 · t={step * DT:.2f} s",
                            F_TEXT,
                            (255, 220, 120),
                        ),
                        (
                            f"骨盆偏航角误差 {yaw_err_deg:+5.2f}°  |  XY 偏移 {drift_p0_cm:4.2f} cm  |  高度 {root_z:.3f} m",
                            F_TEXT,
                            (235, 235, 235),
                        ),
                        (
                            f"{args_cli.tag} · 1ms×20 · 无手撑地/无跌倒即抗扰成功",
                            F_SMALL,
                            (195, 205, 215),
                        ),
                    ]
                elif kind == "sprint":
                    if step < settle_steps:
                        status, st_col = "准备姿态起跑...", (230, 230, 230)
                    elif arrived_t is not None:
                        status, st_col = f"到位锁回准备姿 (用时 {arrived_t:.2f} s · g_ready={g_r:.2f})", (120, 255, 150)
                    elif dist <= 0.16:
                        status, st_col = f"刹停稳态中 ({stable_s:.2f}/0.25 s · g_ready={g_r:.2f})", (255, 230, 120)
                    else:
                        status, st_col = f"全向全速冲刺 · t={(step - settle_steps) * DT:.2f} s", (120, 210, 255)
                    lines = [
                        (title, F_TITLE, (255, 255, 255)),
                        (f"状态：{status}", F_TEXT, st_col),
                        (
                            f"距目标 {dist:4.2f} m  |  水平速度 {speed:4.2f} m/s  |  骨盆偏角 {yaw_err_deg:+5.1f}°  |  q_rms {q_rms:.3f}",
                            F_TEXT,
                            (235, 235, 235),
                        ),
                        (
                            f"{args_cli.tag} · 1ms×20 · 绿圈=0.16m 到位半径 · 黄点=目标点 · 红点=骨盆投影",
                            F_SMALL,
                            (195, 205, 215),
                        ),
                    ]
                else:
                    tgt_h_cur = float(env_u.target_h[0].cpu().item())
                    h_err_cm = 100.0 * abs(root_z - tgt_h_cur)
                    lines = [
                        (title, F_TITLE, (255, 255, 255)),
                        (
                            f"目标高度 h={tgt_h_cur:.3f} m  |  实测 root_z={root_z:.3f} m  |  误差 {h_err_cm:4.2f} cm",
                            F_TEXT,
                            (120, 225, 255) if g_r < 0.5 else (120, 255, 150),
                        ),
                        (
                            f"XY 漂移 {drift_p0_cm:4.2f} cm  |  g_ready={g_r:.2f}  |  t={step * DT:.2f} s",
                            F_TEXT,
                            (235, 235, 235),
                        ),
                        (
                            f"{args_cli.tag} · 1ms×20 · 验证深蹲 0.55m 到站伸 0.69m 再回准备高 0.655m",
                            F_SMALL,
                            (195, 205, 215),
                        ),
                    ]

                frame = _compose(frame, lines, width=880)
                if fell_now:
                    frame = _badge(frame, "跌倒!", (255, 85, 85))
                last_frame = frame
                writer.append_data(frame)

                if fell_now:
                    for _ in range(25):
                        writer.append_data(frame)
                    break

                if kind == "sprint" and arrived_t is not None:
                    post_arrive_hold += 1
                    if post_arrive_hold >= sc["post_hold_steps"]:
                        break

            # Brief hold on final crisp frame between scenes
            if last_frame is not None and not fell:
                for _ in range(10):
                    writer.append_data(last_frame)

            row: dict = {"scenario": title, "fell": fell}
            if kind == "quiet_ready":
                row["max_xy_drift_cm"] = round(max_xy_drift_cm, 3)
                row["mean_q_leg_rms_rad"] = round(sum(q_rms_list) / max(len(q_rms_list), 1), 4)
            elif kind == "waist_whip":
                row["max_xy_drift_cm"] = round(max_xy_drift_cm, 3)
                row["max_pelvis_yaw_err_deg"] = round(max_yaw_err_deg, 3)
            elif kind == "sprint":
                row["peak_speed_mps"] = round(peak_speed, 3)
                row["arrived_s"] = round(arrived_t, 3) if arrived_t is not None else None
                row["final_dist_cm"] = round(100.0 * dist, 2)
            else:
                rmse_cm = 100.0 * math.sqrt(sum(h_err_sq_steady) / max(len(h_err_sq_steady), 1))
                row["steady_height_rmse_cm"] = round(rmse_cm, 3)
            summary.append(row)
            print(f"[record_2a] {row}", flush=True)

        writer.close()
        json_path = os.path.splitext(args_cli.output)[0] + ".json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": os.path.abspath(args_cli.checkpoint),
                    "task": "T1-Be2eV2-Stage2A-v0",
                    "dt": env_u.physics_dt,
                    "decimation": env_u.cfg.decimation,
                    "scenarios": summary,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"[record_2a] saved video: {args_cli.output} ({os.path.getsize(args_cli.output) / 1e6:.2f} MB)", flush=True)
    finally:
        raw_env.close()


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
