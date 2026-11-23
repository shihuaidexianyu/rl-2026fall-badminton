"""Record a Chinese-annotated MP4 showcase video of a trained Stage 2 (2A/2B/2C) be2e hitting policy.

Example:
    python scripts/be2e/record_hit.py \
        --checkpoint logs/rsl_rl/t1_be2e_hit/2026-11-21_02-25-36_s2a_fast16k_v2/model_1200.pt \
        --task T1-Be2e-Hit2BFast-v0 \
        --output outputs/videos/be2e_s2b_iter1200_2ms.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import deque

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="Path to Stage 2 model_*.pt checkpoint.")
parser.add_argument(
    "--ll_overshoot_scale",
    type=float,
    default=None,
    help="Explicit low-level PD target overshoot override; otherwise read checkpoint metadata or its params/env.yaml.",
)
parser.add_argument(
    "--task", default="T1-Be2e-Hit2BFast-v0", help="Env task (e.g. T1-Be2e-Hit2BFast-v0 or T1-Be2e-Hit2B-v0)."
)
parser.add_argument("--output", default="outputs/videos/be2e_s2_hit_demo.mp4", help="Output MP4 path.")
parser.add_argument("--tag", default="be2e_s2b", help="Short label shown in the HUD.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--receive_dist", type=float, default=0.45, help="Receive distance for multi-rally scenario.")
parser.add_argument(
    "--suite",
    choices=("near", "fullcourt"),
    default="near",
    help="Scenario suite: 'near' (0.3-0.5 m) or 'fullcourt' (1.5-2.2 m full-court running & multi-rally).",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e import ball_feeder as BF  # noqa: E402
from badmintonlab_game.be2e.action_contract import per_joint_std_bounds  # noqa: E402
from badmintonlab_game.be2e.low_level_contract import resolve_low_level_contract  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv, install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.skill.kinematics import grounded_root_height  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.agents import Be2eHitPPORunnerCfg  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import (  # noqa: E402
    HIT_RALLY,
    HIT_RECEIVE,
    HIT_SERVE,
    T1Be2eHit2AEnvCfg,
    T1Be2eHit2AFastEnvCfg,
    T1Be2eHit2BEnvCfg,
    T1Be2eHit2BFastEnvCfg,
    T1Be2eHit2BPolishEnvCfg,
    T1Be2eHit2CEnvCfg,
)
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

install_be2e_ppo_classes()

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
DT = 0.02

CFG_MAP = {
    "T1-Be2e-Hit2A-v0": T1Be2eHit2AEnvCfg,
    "T1-Be2e-Hit2AFast-v0": T1Be2eHit2AFastEnvCfg,
    "T1-Be2e-Hit2B-v0": T1Be2eHit2BEnvCfg,
    "T1-Be2e-Hit2BFast-v0": T1Be2eHit2BFastEnvCfg,
    "T1-Be2e-Hit2BPolish-v0": T1Be2eHit2BPolishEnvCfg,
    "T1-Be2e-Hit2C-v0": T1Be2eHit2CEnvCfg,
}


def _font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size, index=2)
    except OSError:
        return ImageFont.load_default()


F_TITLE, F_TEXT, F_SMALL = _font(30, True), _font(23), _font(18)


def _compose(frame: np.ndarray, lines: list[tuple[str, object, tuple[int, int, int]]], width: int = 920) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    height = sum(getattr(f, "size", 20) + 9 for _, f, _ in lines) + 16
    draw.rounded_rectangle((16, 16, 16 + width, 16 + height), 12, fill=(0, 0, 0, 155))
    cy = 24
    for text, f, color in lines:
        draw.text((30, cy), text, font=f, fill=color)
        cy += getattr(f, "size", 20) + 9
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def _badge(frame: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    w = int(draw.textlength(text, font=F_TITLE)) + 28
    x = image.size[0] - w - 16
    draw.rounded_rectangle((x, 16, x + w, 16 + getattr(F_TITLE, "size", 30) + 22), 12, fill=(0, 0, 0, 180))
    draw.text((x + 14, 24), text, font=F_TITLE, fill=color)
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def _frame_of(base, eye: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    base.sim.set_camera_view(eye=tuple(float(v) for v in eye), target=tuple(float(v) for v in target))
    return base.render()


def _warm_up(base, eye: torch.Tensor, target: torch.Tensor, steps: int = 30) -> None:
    for _ in range(steps):
        frame = _frame_of(base, eye, target)
        if frame is not None and frame.any():
            return
    print("[record_hit] warning: renderer still empty after warm-up", flush=True)


def _set_robot_pose(base, xy: tuple[float, float], yaw: float) -> None:
    dev = base.device
    id0 = torch.tensor([0], device=dev, dtype=torch.long)
    joints = base.robot.data.default_joint_pos[id0].clone()
    z0 = torch.zeros(1, device=dev)
    quat = quat_from_euler_xyz(z0, z0, torch.tensor([yaw], device=dev))
    state = base.robot.data.default_root_state[id0].clone()
    state[:, 0] = xy[0] + base.scene.env_origins[0, 0]
    state[:, 1] = xy[1] + base.scene.env_origins[0, 1]
    state[:, 3:7] = quat
    grounded = grounded_root_height(base.fk, joints, base.joint_names, matrix_from_quat(quat))
    state[:, 2] = grounded + base.scene.env_origins[0, 2]
    state[:, 7:] = 0.0
    base.robot.write_root_state_to_sim(state, env_ids=id0)
    base.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=id0)
    base.robot.set_joint_position_target(joints, env_ids=id0)
    base.q_target[id0] = joints
    base.q_raw[id0] = joints
    base.prev_q_target[id0] = joints
    base.a_sent[id0] = 0.0
    q_rel = joints - base.contract.default_q
    base.history.reset(id0, q_rel, torch.zeros_like(q_rel))
    base.scene.write_data_to_sim()
    base.sim.step(render=False)
    base.scene.update(dt=base.physics_dt)


SCENARIOS = [
    {
        "title": "1/6 官方静态下落发球 · 目标后场中路",
        "kind": "serve",
        "robot_xy": (-2.85, -0.55),
        "robot_yaw": 0.0,
        "target_xy": (4.5, 0.0),
        "arc": 0.3,
        "max_s": 3.4,
    },
    {
        "title": "2/6 官方静态下落发球 · 目标对角斜线",
        "kind": "serve",
        "robot_xy": (-2.80, -0.50),
        "robot_yaw": 0.04,
        "target_xy": (3.8, -1.2),
        "arc": 0.1,
        "max_s": 3.4,
    },
    {
        "title": "3/6 中场来球回击 (中腰 1.05m · 甜区平抽)",
        "kind": "receive",
        "robot_xy": (-3.50, 0.0),
        "robot_yaw": 0.0,
        "ball_start": (3.5, 0.4, 1.8),
        "ball_hit": (-3.30, -0.25, 1.05),
        "flight_s": 1.30,
        "target_xy": (4.2, 0.6),
        "arc": 0.1,
        "max_s": 4.2,
    },
    {
        "title": "4/6 左侧低位挑球 (低球 0.72m · 2B 高低球考验)",
        "kind": "receive",
        "robot_xy": (-3.20, 0.25),
        "robot_yaw": 0.0,
        "ball_start": (3.2, -0.6, 1.9),
        "ball_hit": (-2.95, 0.40, 0.72),
        "flight_s": 1.25,
        "target_xy": (4.6, -0.8),
        "arc": 0.4,
        "max_s": 4.2,
    },
    {
        "title": "5/6 右前高位截击 (高球 1.40m · 2B 高低球考验)",
        "kind": "receive",
        "robot_xy": (-3.70, -0.20),
        "robot_yaw": 0.0,
        "ball_start": (3.8, 0.5, 2.0),
        "ball_hit": (-3.40, -0.45, 1.40),
        "flight_s": 1.35,
        "target_xy": (3.6, 1.0),
        "arc": -0.2,
        "max_s": 4.2,
    },
    {
        "title": "6/6 连续 3 拍多拍回合 (打完回防连击)",
        "kind": "rally",
        "robot_xy": (-3.50, 0.0),
        "robot_yaw": 0.0,
        "shots": [
            {
                "ball_start": (3.4, 0.3, 1.8),
                "ball_hit": (-3.25, -0.20, 1.02),
                "flight_s": 1.25,
                "target_xy": (4.2, -0.5),
                "arc": 0.2,
            },
            {
                "ball_start": (3.6, -0.7, 1.9),
                "ball_hit": (-3.30, 0.15, 0.90),
                "flight_s": 1.25,
                "target_xy": (4.0, 0.8),
                "arc": 0.3,
            },
            {
                "ball_start": (3.2, 0.6, 1.8),
                "ball_hit": (-3.45, -0.30, 1.15),
                "flight_s": 1.20,
                "target_xy": (4.5, 0.0),
                "arc": 0.0,
            },
        ],
        "max_s": 9.8,
    },
]

FULLCOURT_SCENARIOS = [
    {
        "title": "1/6 官方静态下落发球 · 目标后场大角",
        "kind": "serve",
        "robot_xy": (-2.85, -0.55),
        "robot_yaw": 0.0,
        "target_xy": (5.2, -1.4),
        "arc": 0.4,
        "max_s": 3.6,
    },
    {
        "title": "2/6 右后场 1.8m 奔跑救球 · 斜线精准落点",
        "kind": "receive",
        "robot_xy": (-3.20, 0.40),
        "robot_yaw": 0.0,
        "ball_start": (3.6, 0.9, 1.9),
        "ball_hit": (-4.60, -0.70, 1.05),
        "flight_s": 1.45,
        "target_xy": (2.4, 1.5),
        "arc": -0.2,
        "max_s": 4.6,
    },
    {
        "title": "3/6 网前 1.9m 冲刺低球挑高远 (0.75m -> 后场)",
        "kind": "receive",
        "robot_xy": (-3.60, -0.50),
        "robot_yaw": 0.0,
        "ball_start": (2.6, -0.5, 1.7),
        "ball_hit": (-1.80, 0.10, 0.75),
        "flight_s": 1.45,
        "target_xy": (5.3, -1.2),
        "arc": 0.75,
        "max_s": 4.8,
    },
    {
        "title": "4/6 左侧 1.7m 横移高位截击 (1.35m · 低平直线)",
        "kind": "receive",
        "robot_xy": (-3.40, -0.80),
        "robot_yaw": 0.0,
        "ball_start": (3.8, -0.4, 2.0),
        "ball_hit": (-3.20, 0.90, 1.35),
        "flight_s": 1.40,
        "target_xy": (4.6, 1.4),
        "arc": -0.45,
        "max_s": 4.5,
    },
    {
        "title": "5/6 超远 2.2m 后场退防反拉 (满场极限救球)",
        "kind": "receive",
        "robot_xy": (-2.80, 0.0),
        "robot_yaw": 0.0,
        "ball_start": (3.2, 0.4, 1.8),
        "ball_hit": (-5.00, -0.30, 1.10),
        "flight_s": 1.60,
        "target_xy": (4.8, 1.0),
        "arc": 0.5,
        "max_s": 4.8,
    },
    {
        "title": "6/6 全场连续 3 拍多拍调动 (奔跑回防连击)",
        "kind": "rally",
        "robot_xy": (-3.40, 0.0),
        "robot_yaw": 0.0,
        "shots": [
            {
                "ball_start": (3.5, 0.6, 1.9),
                "ball_hit": (-4.20, -0.85, 1.05),
                "flight_s": 1.35,
                "target_xy": (4.6, -1.0),
                "arc": 0.35,
            },
            {
                "ball_start": (3.4, -0.8, 1.8),
                "ball_hit": (-2.30, 0.55, 0.88),
                "flight_s": 1.40,
                "target_xy": (4.8, 1.2),
                "arc": 0.45,
            },
            {
                "ball_start": (3.6, 0.5, 1.9),
                "ball_hit": (-4.10, 0.65, 1.18),
                "flight_s": 1.35,
                "target_xy": (3.4, -1.4),
                "arc": -0.15,
            },
        ],
        "max_s": 11.2,
    },
]


def main() -> None:
    cfg_cls = CFG_MAP.get(args.task, T1Be2eHit2BFastEnvCfg)
    cfg = cfg_cls()
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.episode_length_s = 15.0
    cfg.hit_curriculum.enabled = False
    cfg.hit.receive_dist_start = args.receive_dist
    cfg.hit.moving_start_prob_2b = 0.0
    cfg.hit.post_land_tail_s = 0.55
    cfg.hit.post_hit_recover_s = 1.60
    ll_contract = resolve_low_level_contract(
        args.checkpoint,
        target_overshoot_override=args.ll_overshoot_scale,
    )
    cfg.action_target_overshoot_scale = ll_contract["target_overshoot_scale"]
    print(
        f"[Stage2-Record] Low-level contract: overshoot={ll_contract['target_overshoot_scale']:.3f} "
        f"source={ll_contract['contract_source']} overridden={ll_contract['overshoot_overridden']}",
        flush=True,
    )
    if args.device is not None:
        cfg.sim.device = args.device

    raw_env = gym.make(args.task, cfg=cfg, render_mode="rgb_array")
    vec_env = Be2eVecEnv(raw_env)
    base = vec_env.unwrapped
    base.record_shots = True

    try:
        runner_cfg = Be2eHitPPORunnerCfg()
        runner_cfg.seed = args.seed
        runner = OnPolicyRunner(vec_env, runner_cfg.to_dict(), log_dir=None, device=vec_env.device)
        init_s, min_s, max_s = per_joint_std_bounds(base.joint_names)
        runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
        runner.load(args.checkpoint, load_optimizer=False)
        policy = runner.alg.policy.eval()

        # Visual overlays: glowing orange shuttle marker, faded trail dots, green target ring + gold target center
        markers = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/be2e_hit",
                markers={
                    "shuttle": sim_utils.SphereCfg(
                        radius=0.055,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.55, 0.05), emissive_color=(1.0, 0.50, 0.05)
                        ),
                    ),
                    "trail": sim_utils.SphereCfg(
                        radius=0.025,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.85, 0.25), emissive_color=(0.95, 0.75, 0.15)
                        ),
                    ),
                    "ring": sim_utils.SphereCfg(
                        radius=0.04,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.15, 0.95, 0.35), emissive_color=(0.15, 0.95, 0.35)
                        ),
                    ),
                    "center": sim_utils.SphereCfg(
                        radius=0.075,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.90, 0.15), emissive_color=(1.0, 0.85, 0.10)
                        ),
                    ),
                },
            )
        )

        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        writer = imageio.get_writer(
            args.output, fps=int(round(1.0 / DT)), codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=8
        )

        ring_angles = torch.linspace(0.0, 2.0 * math.pi, 17)[:-1]
        ring_offsets = torch.stack((0.45 * ring_angles.cos(), 0.45 * ring_angles.sin()), dim=-1)
        dev = base.device
        id0 = torch.tensor([0], device=dev, dtype=torch.long)
        summary: list[dict] = []
        warmed = False

        scenarios = FULLCOURT_SCENARIOS if args.suite == "fullcourt" else SCENARIOS
        for sc in scenarios:
            vec_env.reset()
            base.shot_records.clear()
            base.in_2b_plus = True
            base.bridge_scale = 0.0
            base.planned_commands[:] = 0
            base.next_command_time[:] = math.inf
            base.window_end[:] = math.inf
            base.retarget_time[:] = math.inf
            base.feed_time[:] = math.inf
            base.fed[:] = True
            base.rally_next_feed_t[:] = math.inf

            kind = sc["kind"]
            if kind == "serve":
                base.hit_task[0] = HIT_SERVE
            elif kind == "receive":
                base.hit_task[0] = HIT_RECEIVE
            else:
                base.hit_task[0] = HIT_RALLY
                base.rally_target_shots[0] = len(sc["shots"])

            _set_robot_pose(base, sc["robot_xy"], sc["robot_yaw"])
            base._park_ball(id0)
            base.stand_target[0] = torch.tensor(sc["robot_xy"], device=dev)
            base.target_yaw[0] = 0.0

            def _launch_scripted(shot_spec: dict, is_serve: bool) -> None:
                base.target_landing_court[0] = torch.tensor(shot_spec["target_xy"], device=dev, dtype=torch.float32)
                base.shot_arc[0] = float(shot_spec["arc"])
                if is_serve:
                    rel = torch.tensor([BF.SERVE_RELEASE_LOCAL], device=dev, dtype=torch.float32)
                    base.launch_ball(id0, rel, torch.zeros_like(rel), is_serve=True)
                else:
                    # Aim relative to live robot xy for rally shots 2..N so it stays in current trained radius
                    start = torch.tensor([shot_spec["ball_start"]], device=dev, dtype=torch.float32)
                    hit_pt = torch.tensor([shot_spec["ball_hit"]], device=dev, dtype=torch.float32)
                    if kind == "rally":
                        r_xy = base._root_local()[0, :2]
                        off_xy = hit_pt[0, :2] - torch.tensor(sc["robot_xy"], device=dev)
                        hit_pt[0, 0] = (r_xy[0] + off_xy[0]).clamp(-5.8, -1.2)
                        hit_pt[0, 1] = (r_xy[1] + off_xy[1]).clamp(-2.1, 2.1)
                    t_f = torch.tensor([shot_spec["flight_s"]], device=dev, dtype=torch.float32)
                    vel, _ = BF.solve_launch(start, hit_pt, t_f)
                    base.launch_ball(id0, start, vel, is_serve=False)
                base.fed[0] = True
                base._ball_cache = None
                base._obs_cache = None

            origin = base.scene.env_origins[0].cpu()
            eye_base = origin + torch.tensor([-5.8, -5.8, 3.25])
            focus_base = origin + torch.tensor([-0.6, 0.0, 1.00])
            if not warmed:
                _warm_up(base, eye_base, focus_base)
                warmed = True

            trail: deque[torch.Tensor] = deque(maxlen=18)
            pre_steps = 12  # 0.24 s settle before first ball release
            max_steps = int(round(sc["max_s"] / DT))
            rally_idx = 0
            rally_pending_t: float | None = None
            rally_outcomes: list[dict] = []
            cam_focus = focus_base.clone()
            last_frame: np.ndarray | None = None

            base._obs_cache = None
            obs = vec_env.get_observations()

            # Track snapshot right before any reset
            snap: dict = {
                "contact": False,
                "sweet": False,
                "net_cross": False,
                "landed": False,
                "landed_in": False,
                "missed": False,
                "fault": False,
                "high_serve": False,
                "contact_z": 0.0,
                "land_err": float("nan"),
                "fell": False,
            }

            for step in range(pre_steps + max_steps):
                if step == pre_steps:
                    if kind == "serve":
                        _launch_scripted(sc, is_serve=True)
                    elif kind == "receive":
                        _launch_scripted(sc, is_serve=False)
                    else:
                        _launch_scripted(sc["shots"][0], is_serve=False)
                    trail.clear()
                    obs = vec_env.get_observations()

                # Manual multi-rally chaining with scripted shots so camera & HUD stay synced
                if kind == "rally" and rally_pending_t is not None and float(base.clock[0]) >= rally_pending_t:
                    rally_idx += 1
                    rally_pending_t = None
                    if rally_idx < len(sc["shots"]):
                        _launch_scripted(sc["shots"][rally_idx], is_serve=False)
                        trail.clear()
                        obs = vec_env.get_observations()

                with torch.no_grad():
                    action = policy.act_inference(obs)

                # Prevent env's internal rally scheduler from firing an unscripted ball during our scripted rally
                if kind == "rally":
                    base.rally_next_feed_t[:] = math.inf
                    if rally_idx < len(sc["shots"]) - 1:
                        base.shot_end_time[:] = math.inf

                obs, _, dones, _ = vec_env.step(action)

                if bool(dones[0]):
                    rec = base.shot_records[-1] if base.shot_records else None
                    fell_now = bool(rec["fell"]) if rec else bool(base.reset_terminated[0])
                    snap["fell"] = fell_now
                    if rec is not None:
                        snap["contact"] = bool(rec["contact"])
                        snap["sweet"] = bool(rec["sweet"])
                        snap["net_cross"] = bool(rec["net_cross"])
                        snap["landed_in"] = bool(rec["legal_in"])
                        snap["high_serve"] = bool(rec["high_serve_fault"])
                        snap["land_err"] = float(rec["land_err"])
                    if last_frame is not None:
                        if fell_now:
                            b_txt, b_col = "摔倒", (255, 85, 85)
                        elif snap["landed_in"]:
                            b_txt, b_col = "合法进界!", (110, 255, 140)
                        elif snap["net_cross"]:
                            b_txt, b_col = "过网出界", (255, 215, 90)
                        elif snap["contact"]:
                            b_txt, b_col = "触球未过网", (255, 170, 80)
                        else:
                            b_txt, b_col = "漏球", (255, 100, 100)
                        badged = _badge(last_frame, b_txt, b_col)
                        for _ in range(30):
                            writer.append_data(badged)
                    break

                # Live physics readouts
                b_active = bool(base.ball_active[0])
                b_pos_w = base.shuttle.data.root_pos_w[0].cpu()
                b_vel_w = base.shuttle.data.root_lin_vel_w[0].cpu()
                b_speed = float(b_vel_w.norm())
                sw_w = base.robot.data.body_link_pos_w[0, base.sweet_id].cpu()
                rb_dist = float((sw_w - b_pos_w).norm())

                if b_active:
                    trail.append(b_pos_w.clone())

                has_c = bool(base.has_contact[0])
                sweet = bool(base.sweet_hit[0])
                crossed = bool(base.has_crossed_net[0])
                landed = bool(base.has_landed[0])
                landed_in = bool(base.has_landed_in[0])
                missed = bool(base.missed[0])
                fault = bool(base.fault[0])
                hi_srv = bool(base.high_serve_fault[0])
                c_z = float(base.contact_z_w[0])
                tgt_xy = base.target_landing_court[0].cpu()
                l_err = (
                    float((base.landing_xy[0].cpu() - tgt_xy).norm())
                    if landed and crossed
                    else float(base.pred40_land_err[0])
                )

                snap.update(
                    {
                        "contact": has_c,
                        "sweet": sweet,
                        "net_cross": crossed,
                        "landed": landed,
                        "landed_in": landed_in and not fault,
                        "missed": missed,
                        "fault": fault,
                        "high_serve": hi_srv,
                        "contact_z": c_z,
                        "land_err": l_err,
                    }
                )

                # For scripted multi-rally: once shot lands, schedule next shot 0.70 s later!
                if kind == "rally" and b_active and (landed or missed) and rally_pending_t is None:
                    if rally_idx < len(sc["shots"]) - 1:
                        rally_outcomes.append(dict(snap))
                        rally_pending_t = float(base.clock[0]) + 0.70
                    elif len(rally_outcomes) < len(sc["shots"]):
                        rally_outcomes.append(dict(snap))

                # Update 3D markers: shuttle glow + trail + opponent target landing ring
                tgt_w = origin[:2] + tgt_xy
                ring_pts = torch.cat(
                    (tgt_w.unsqueeze(0) + ring_offsets, torch.full((len(ring_offsets), 1), origin[2] + 0.035)), dim=-1
                )
                center_pt = torch.tensor([[tgt_w[0], tgt_w[1], origin[2] + 0.06]])
                pts_list = [ring_pts, center_pt]
                ids_list = [torch.full((len(ring_offsets),), 2, dtype=torch.long), torch.tensor([3], dtype=torch.long)]
                if b_active:
                    pts_list.append(b_pos_w.unsqueeze(0))
                    ids_list.append(torch.tensor([0], dtype=torch.long))
                    if len(trail) > 1:
                        t_pts = torch.stack(list(trail)[:-1], dim=0)
                        pts_list.append(t_pts)
                        ids_list.append(torch.ones(len(t_pts), dtype=torch.long))
                markers.visualize(torch.cat(pts_list, dim=0), marker_indices=torch.cat(ids_list, dim=0))

                # Smooth broadcast camera: robot always in left frame, net & target landing in right frame
                desired_focus = focus_base.clone()
                if b_active and has_c:
                    desired_focus[0] = float(origin[0] - 0.6 + min(max(b_pos_w[0] - origin[0], -1.0), 3.0) * 0.35)
                cam_focus = 0.90 * cam_focus + 0.10 * desired_focus
                frame = _frame_of(base, eye_base, cam_focus)

                # HUD status (pure CJK/ASCII - no emoji glyphs that render as missing boxes in NotoSansCJK)
                if step < pre_steps:
                    status, st_col = "准备站位...", (230, 230, 230)
                elif fault:
                    status = f"[违例] {'发球超高' if hi_srv else '二次击球'} (z={c_z:.2f}m)"
                    st_col = (255, 90, 90)
                elif landed_in:
                    err_str = f"落点误差 {l_err:.2f} m" if math.isfinite(l_err) else ""
                    status, st_col = f"[合法进界] 成功落进对方单打界内! {err_str}", (110, 255, 145)
                elif landed and crossed:
                    status, st_col = f"[过网出界] 误差 {l_err:.2f} m", (255, 220, 100)
                elif landed and has_c:
                    status, st_col = "[未过网] 触球下网", (255, 175, 90)
                elif missed:
                    status, st_col = "[漏球] 未触球落地", (255, 100, 100)
                elif crossed:
                    status, st_col = "[已过网] 正飞向对方半场目标区...", (120, 245, 255)
                elif has_c:
                    s_lbl = "甜区命中" if sweet else "拍框触球"
                    z_tag = f"(发球高度 {c_z:.2f}m <=1.15m 合法)" if kind == "serve" else f"(击球高度 {c_z:.2f}m)"
                    status, st_col = f"[{s_lbl}] {z_tag}", (140, 255, 160)
                else:
                    status = "[发球下落] 引拍准备合法低位发球..." if kind == "serve" else "[来球逼近] 移动选位挥拍..."
                    st_col = (130, 215, 255)

                power_w = float(base.last_mech_power_w[0].cpu())
                extra_rally = f"  |  多拍进度: 第 {rally_idx + 1}/{len(sc['shots'])} 拍" if kind == "rally" else ""
                lines = [
                    (sc["title"], F_TITLE, (255, 255, 255)),
                    (f"状态：{status}{extra_rally}", F_TEXT, st_col),
                    (
                        f"球速 {b_speed:4.1f} m/s  |  球高 {max(0.0, float(b_pos_w[2] - origin[2])):4.2f} m  |  "
                        f"拍球距 {rb_dist:4.2f} m  |  电机功耗 {power_w:5.0f} W  |  目标 ({tgt_xy[0]:.1f}, {tgt_xy[1]:+.1f})",
                        F_TEXT,
                        (235, 235, 235),
                    ),
                    (
                        f"{args.tag} · {args.task} (dt={cfg.sim.dt * 1000:.0f}ms×{cfg.decimation}) · 橙球/黄线=羽毛球轨迹 · 绿圈=指令目标落点",
                        F_SMALL,
                        (195, 205, 215),
                    ),
                ]
                frame = _compose(frame, lines, width=920)
                last_frame = frame
                writer.append_data(frame)

                if kind == "rally" and len(rally_outcomes) >= len(sc["shots"]) and step > pre_steps + 20:
                    # Wait ~0.7s after final shot lands so viewer sees recovery
                    if float(base.clock[0]) >= float(base.land_time[0]) + 0.65 and float(base.land_time[0]) > 0:
                        legal_n = sum(1 for r in rally_outcomes if r["landed_in"])
                        badged = _badge(frame, f"多拍 {legal_n}/{len(sc['shots'])} 进界", (110, 255, 140))
                        for _ in range(30):
                            writer.append_data(badged)
                        break

            row = {
                "scenario": sc["title"],
                "kind": kind,
                "contact": snap["contact"],
                "sweet": snap["sweet"],
                "net_cross": snap["net_cross"],
                "legal_in": snap["landed_in"],
                "contact_z": round(snap["contact_z"], 3),
                "land_err_m": round(snap["land_err"], 3) if math.isfinite(snap["land_err"]) else None,
                "fell": snap["fell"],
            }
            if kind == "rally":
                row["rally_shots"] = rally_outcomes
                row["rally_legal_count"] = sum(1 for r in rally_outcomes if r["landed_in"])
            summary.append(row)
            print(f"[record_hit] {row}", flush=True)

        writer.close()
        json_path = os.path.splitext(args.output)[0] + ".json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": os.path.abspath(args.checkpoint),
                    "task": args.task,
                    "low_level_contract": ll_contract,
                    "scenarios": summary,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"[record_hit] saved video: {args.output} ({os.path.getsize(args.output) / 1e6:.2f} MB)", flush=True)
    finally:
        raw_env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
