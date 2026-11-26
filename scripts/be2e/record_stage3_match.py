"""Record a full first-to-N-points (default 11) TV-broadcast mirror match video for Stage 3 self-play.

Runs BOTH Player 0 (left, -x) and Player 1 (right, +x) on the exact official 1 ms x 20
``DualAgentBadmintonEnv`` physics with full court visuals, elevated courtside net camera,
glowing shuttle trail, P0/P1 foot halos, and live Chinese broadcast scoreboard HUD.

Example:
    python scripts/be2e/record_stage3_match.py \
        --low_level_checkpoint logs/rsl_rl/t1_be2e_hit/2026-11-21_14-28-43_s2b_polish1ms_pro6k/model_200.pt \
        --high_level_checkpoint logs/rsl_rl/t1_be2e_selfplay/2026-11-21_17-11-56_s3_physx_alphago/model_50.pt \
        --target_points 11 \
        --output outputs/videos/be2e_s3_iter50_mirror_11pt.mp4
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
parser.add_argument("--low_level_checkpoint", required=True, help="Frozen Stage 2 1 ms low-level model_*.pt.")
parser.add_argument("--high_level_checkpoint", required=True, help="Stage 3 high-level tactical model_*.pt.")
parser.add_argument("--target_points", type=int, default=11, help="Points required to win the match.")
parser.add_argument(
    "--macro_steps", type=int, default=10, help="Low-level 50 Hz steps per tactical decision (10=5Hz, 1=50Hz)."
)
parser.add_argument(
    "--ll_overshoot_scale",
    type=float,
    default=None,
    help="Explicit low-level PD target overshoot override; otherwise read checkpoint metadata or its params/env.yaml.",
)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--tag", default="Stage3 Iter50 · 1ms PhysX 镜像自对弈")
parser.add_argument(
    "--cam_eye", type=float, nargs=3, default=(0.0, -12.0, 5.2), help="Courtside elevated camera eye (x y z)."
)
parser.add_argument("--cam_target", type=float, nargs=3, default=(0.0, 0.2, 1.35), help="Camera lookat point (x y z).")
parser.add_argument("--output", default="outputs/videos/be2e_s3_iter50_mirror_11pt.mp4")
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
from badmintonlab_game.be2e import ball_state as BS  # noqa: E402
from badmintonlab_game.be2e import obs_layout as OL  # noqa: E402
from badmintonlab_game.be2e.action_contract import (  # noqa: E402
    TRAIN_ACTION_SCALE,
    Be2eActionContract,
    action_overshoot_mask,
)
from badmintonlab_game.be2e.low_level_contract import resolve_low_level_contract  # noqa: E402
from badmintonlab_game.be2e.selfplay_env import _quat_rotate_x, _resolve_official_scale  # noqa: E402
from badmintonlab_game.be2e.tactical import (  # noqa: E402
    TacticalHistory,
    build_stage3_hl_obs,
    canonicalize_pos,
    canonicalize_vel,
    canonicalize_yaw,
    decode_tactical_action,
    load_frozen_actor_mlp,
    pack_agent_frame_7d,
    pack_ball_frame_6d,
)
from badmintonlab_game.skill.contract import NUM_JOINTS, world_to_heading, wrap_to_pi, yaw_from_quat  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import (  # noqa: E402
    DualAgentBadmintonEnvCfg,
)
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
DT = 0.02


def _font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size, index=2)
    except OSError:
        return ImageFont.load_default()


F_SCORE = _font(32, True)
F_BANNER = _font(38, True)
F_TEXT = _font(21, True)
F_SMALL = _font(17, False)


def _draw_hud(
    frame: np.ndarray,
    *,
    score0: int,
    score1: int,
    target_pts: int,
    rally_idx: int,
    server: int,
    hits: int,
    ball_z: float,
    ball_speed: float,
    tag: str,
    banner: tuple[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    w, h = img.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    # Top-center TV broadcast scoreboard pill (compact, never blocks high shuttle arcs)
    box_w, box_h = 840, 56
    bx0 = (w - box_w) // 2
    by0 = 12
    draw.rounded_rectangle(
        (bx0, by0, bx0 + box_w, by0 + box_h), 14, fill=(10, 14, 24, 195), outline=(95, 115, 145, 220), width=2
    )

    # Left P0 badge (cyan-blue) & Right P1 badge (coral-red)
    p0_srv = "● " if server == 0 else "  "
    p1_srv = " ●" if server == 1 else "  "
    left_txt = f"{p0_srv}蓝方 P0 (左)"
    right_txt = f"红方 P1 (右){p1_srv}"
    score_txt = f"{score0:2d}  :  {score1:<2d}"
    meta_txt = f"{target_pts}分制 · 第{rally_idx}球 · {hits}拍"

    draw.text((bx0 + 22, by0 + 14), left_txt, font=F_TEXT, fill=(95, 210, 255))
    sw = int(draw.textlength(score_txt, font=F_SCORE))
    draw.text((bx0 + 305 - sw // 2, by0 + 8), score_txt, font=F_SCORE, fill=(255, 245, 140))
    draw.text((bx0 + 395, by0 + 14), right_txt, font=F_TEXT, fill=(255, 120, 110))
    draw.text((bx0 + 600, by0 + 16), meta_txt, font=F_SMALL, fill=(215, 225, 235))

    # Compact bottom-left telemetry strip
    bot_txt = f"{tag}  |  发球方: {'蓝方 P0' if server == 0 else '红方 P1'}  |  球高 {ball_z:4.2f} m  |  球速 {ball_speed:4.1f} m/s  |  橙球/黄尾=羽毛球"
    bw = int(draw.textlength(bot_txt, font=F_SMALL)) + 32
    draw.rounded_rectangle((16, h - 42, 16 + bw, h - 10), 10, fill=(10, 14, 24, 175))
    draw.text((32, h - 36), bot_txt, font=F_SMALL, fill=(225, 232, 240))

    # Optional point-scored / match-winner center banner
    if banner is not None:
        b_txt, b_col = banner
        tw = int(draw.textlength(b_txt, font=F_BANNER)) + 64
        th = 74
        cx0 = (w - tw) // 2
        cy0 = int(h * 0.16)
        draw.rounded_rectangle(
            (cx0, cy0, cx0 + tw, cy0 + th), 16, fill=(8, 12, 22, 220), outline=b_col + (255,), width=3
        )
        draw.text((cx0 + 32, cy0 + 14), b_txt, font=F_BANNER, fill=b_col)

    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))


def _frame_of(base, eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    base.sim.set_camera_view(eye=eye, target=target)
    return base.render()


def _warm_up(base, eye: tuple[float, float, float], target: tuple[float, float, float], steps: int = 25) -> None:
    for _ in range(steps):
        frame = _frame_of(base, eye, target)
        if frame is not None and frame.any():
            return


def _set_server_drop(base, server_side: int) -> None:
    """Force opening static-drop serve on ``server_side`` (standard badminton winner-serves rule)."""
    dev = base.device
    id0 = torch.tensor([0], dtype=torch.long, device=dev)
    sign = 1.0 if server_side == 0 else -1.0
    root_state = torch.zeros((1, 13), device=dev, dtype=base._shuttle.data.root_pos_w.dtype)
    root_state[0, 0] = sign * BF.SERVE_RELEASE_LOCAL[0] + base.scene.env_origins[0, 0]
    root_state[0, 1] = sign * BF.SERVE_RELEASE_LOCAL[1] + base.scene.env_origins[0, 1]
    root_state[0, 2] = BF.SERVE_RELEASE_LOCAL[2] + base.scene.env_origins[0, 2]
    root_state[0, 3] = 1.0
    base._shuttle.write_root_state_to_sim(root_state, env_ids=id0)
    base.initial_hitter[0] = server_side
    base.next_hitter[0] = server_side
    base.prev_shuttle_pos_w[0] = root_state[0, :3]
    base.curr_shuttle_pos_w[0] = root_state[0, :3]
    base.scene.write_data_to_sim()


def _fault_reason_cn(base, winner: int) -> str:
    loser_cn = "红方 P1" if winner == 0 else "蓝方 P0"
    if bool(base.serve_height_fault[0].item()):
        return f"{loser_cn}发球过高违例"
    if bool(base.double_hit_fault[0].item()):
        return f"{loser_cn}连击违例"
    if bool(base.net_fault[0].item()):
        return f"{loser_cn}击球下网"
    if bool(base.out_fault[0].item()):
        return f"{loser_cn}击球出界"
    return f"{loser_cn}半场落地未接起"


@torch.no_grad()
def main() -> None:
    torch.manual_seed(args.seed)

    # Full-visual official 1 ms x 20 dual-agent court (keeps floor, lines, net, posts!)
    cfg = DualAgentBadmintonEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.episode_length_s = 25.0
    cfg.defer_reset = True
    cfg.skip_manager_obs_rew = True
    cfg.viewer.resolution = (1280, 720)
    cfg.events.reset_robot_0_root.params["pose_range"]["x"] = BF.EVENTS_CFG_SPAWN_X
    cfg.events.reset_robot_0_root.params["pose_range"]["y"] = BF.EVENTS_CFG_SPAWN_Y
    cfg.events.reset_robot_0_root.params["pose_range"]["yaw"] = BF.EVENTS_CFG_SPAWN_YAW
    cfg.events.reset_robot_1_root.params["pose_range"]["x"] = (-BF.EVENTS_CFG_SPAWN_X[1], -BF.EVENTS_CFG_SPAWN_X[0])
    cfg.events.reset_robot_1_root.params["pose_range"]["y"] = (-BF.EVENTS_CFG_SPAWN_Y[1], -BF.EVENTS_CFG_SPAWN_Y[0])
    cfg.events.reset_robot_1_root.params["pose_range"]["yaw"] = (
        math.pi + BF.EVENTS_CFG_SPAWN_YAW[0],
        math.pi + BF.EVENTS_CFG_SPAWN_YAW[1],
    )

    dev = torch.device(cfg.sim.device)
    ll_contract = resolve_low_level_contract(
        args.low_level_checkpoint,
        target_overshoot_override=args.ll_overshoot_scale,
    )
    print(
        f"[Stage3-Record] Low-level contract: overshoot={ll_contract['target_overshoot_scale']:.3f} "
        f"source={ll_contract['contract_source']} overridden={ll_contract['overshoot_overridden']}",
        flush=True,
    )
    ll_actor = load_frozen_actor_mlp(
        args.low_level_checkpoint, device=dev, expected_in_dim=OL.ACTOR_DIM, expected_out_dim=NUM_JOINTS
    )
    hl_actor = load_frozen_actor_mlp(
        args.high_level_checkpoint, device=dev, expected_in_dim=OL.HL_DIM, expected_out_dim=OL.HL_ACT_DIM
    )

    raw_env = gym.make("T1-Be2e-SelfPlay-v0", cfg=cfg, render_mode="rgb_array")
    base = raw_env.unwrapped
    base.defer_reset = True
    base.skip_manager_obs_rew = True

    try:
        robots = base._robots
        shuttle = base._shuttle
        sweet_ids = tuple(int(r.find_bodies("racket_sweet_spot")[0][0]) for r in robots)
        racket_ids = tuple(int(r.find_bodies("racket_link")[0][0]) for r in robots)
        contracts = []
        for robot in robots:
            joint_names = list(robot.joint_names)
            scale = _resolve_official_scale(joint_names, dev)
            limits = robot.data.soft_joint_pos_limits[0]
            contracts.append(
                Be2eActionContract(
                    robot.data.default_joint_pos[0].clone().to(dev),
                    scale,
                    limits[:, 0].clone().to(dev),
                    limits[:, 1].clone().to(dev),
                    train_scale=TRAIN_ACTION_SCALE,
                    target_overshoot_scale=ll_contract["target_overshoot_scale"],
                    overshoot_mask=action_overshoot_mask(joint_names),
                )
            )

        a_sent = [torch.zeros((1, NUM_JOINTS), device=dev), torch.zeros((1, NUM_JOINTS), device=dev)]
        stroke_side = [
            torch.zeros(1, dtype=torch.int8, device=dev),
            torch.zeros(1, dtype=torch.int8, device=dev),
        ]
        stroke_was_incoming = [
            torch.zeros(1, dtype=torch.bool, device=dev),
            torch.zeros(1, dtype=torch.bool, device=dev),
        ]
        proprio_hist = [OL.ProprioHistory(1, dev), OL.ProprioHistory(1, dev)]
        tactical_hist = [TacticalHistory(1, dev), TacticalHistory(1, dev)]
        id0 = torch.tensor([0], dtype=torch.long, device=dev)

        # Glowing shuttle + trajectory trail + subtle blue/red player base rings
        markers = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/be2e_match",
                markers={
                    "shuttle": sim_utils.SphereCfg(
                        radius=0.065,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.50, 0.05), emissive_color=(1.0, 0.48, 0.05)
                        ),
                    ),
                    "trail": sim_utils.SphereCfg(
                        radius=0.028,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.88, 0.25), emissive_color=(0.95, 0.78, 0.12)
                        ),
                    ),
                    "p0_ring": sim_utils.SphereCfg(
                        radius=0.045,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.15, 0.72, 1.0), emissive_color=(0.12, 0.65, 1.0)
                        ),
                    ),
                    "p1_ring": sim_utils.SphereCfg(
                        radius=0.045,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.28, 0.22), emissive_color=(1.0, 0.24, 0.18)
                        ),
                    ),
                },
            )
        )
        ring_ang = torch.linspace(0.0, 2.0 * math.pi, 13)[:-1]
        ring_off = torch.stack((0.36 * ring_ang.cos(), 0.36 * ring_ang.sin()), dim=-1).to(dev)

        def _canon_frames(side: int):
            orig = base.scene.env_origins
            rs, ro, sh = robots[side].data, robots[1 - side].data, shuttle.data
            sf = pack_agent_frame_7d(
                canonicalize_pos(rs.root_pos_w - orig, side),
                canonicalize_vel(rs.root_lin_vel_w, side),
                canonicalize_yaw(yaw_from_quat(rs.root_quat_w), side),
                rs.projected_gravity_b,
            )
            of = pack_agent_frame_7d(
                canonicalize_pos(ro.root_pos_w - orig, side),
                canonicalize_vel(ro.root_lin_vel_w, side),
                canonicalize_yaw(yaw_from_quat(ro.root_quat_w), side),
                ro.projected_gravity_b,
            )
            bf = pack_ball_frame_6d(
                canonicalize_pos(sh.root_pos_w - orig, side),
                canonicalize_vel(sh.root_lin_vel_w, side),
            )
            return sf, of, bf

        def _ball_and_hl(side: int):
            orig = base.scene.env_origins
            sh = shuttle.data
            bp = canonicalize_pos(sh.root_pos_w - orig, side)
            bv = canonicalize_vel(sh.root_lin_vel_w, side)
            flags = BS.compute_ball_flags(bp, bv)
            prev = BS.preview_ball_trajectory_fast(bp, bv)
            hl = build_stage3_hl_obs(tactical_hist[side], prev, *flags)
            return bp, bv, prev, flags, hl

        def _ll_obs(side: int, tgt_xy, arc, home_xy, bp, bv, prev, ball_inc, is_srv):
            orig = base.scene.env_origins
            data = robots[side].data
            yaw_w = yaw_from_quat(data.root_quat_w)
            yaw_c = canonicalize_yaw(yaw_w, side)
            receiving = ball_inc & (~is_srv)
            newly_incoming = receiving & (~stroke_was_incoming[side])
            _, anchor_xy = BS.causal_intercept_anchor(prev)
            root_canon = canonicalize_pos(data.root_pos_w - orig, side)
            anchor_h = world_to_heading(anchor_xy - root_canon[:, :2], yaw_c)
            internal_side = torch.where(anchor_h[:, 1] <= 0.0, -1, 1).to(torch.int8)
            stroke_side[side] = torch.where(newly_incoming, internal_side, stroke_side[side])
            stroke_was_incoming[side].copy_(receiving)
            return OL.build_actor_obs(
                root_pos_court=root_canon,
                yaw=yaw_c,
                gravity_b=data.projected_gravity_b,
                lin_vel_h=world_to_heading(data.root_lin_vel_w, yaw_w),
                ang_vel_b=data.root_ang_vel_b,
                q_rel=data.joint_pos - contracts[side].default_q,
                qd=data.joint_vel,
                last_a_sent=a_sent[side],
                **proprio_hist[side].fields(),
                racket_pos_h=world_to_heading(data.body_link_pos_w[:, sweet_ids[side]] - data.root_pos_w, yaw_w),
                racket_vel_h=world_to_heading(data.body_com_lin_vel_w[:, sweet_ids[side]], yaw_w),
                racket_normal_h=world_to_heading(_quat_rotate_x(data.body_link_quat_w[:, racket_ids[side]]), yaw_w),
                ball_pos_court=bp,
                ball_vel_court=bv,
                preview=prev,
                home_pos_court=home_xy,
                home_heading_err=wrap_to_pi(-yaw_c),
                target_landing_court=tgt_xy,
                shot_arc=arc,
                ball_incoming=ball_inc,
                is_serve=is_srv,
                req_stroke=-stroke_side[side].float(),
            )

        def _reset_point(server_side: int):
            base._reset_idx(id0)
            _set_server_drop(base, server_side)
            for side in (0, 1):
                stroke_side[side][id0] = 0
                stroke_was_incoming[side][id0] = False
                q_rel = robots[side].data.joint_pos[id0] - contracts[side].default_q
                a_sent[side].zero_()
                proprio_hist[side].reset(id0, q_rel, torch.zeros_like(q_rel))
                sf, of, bf = _canon_frames(side)
                tactical_hist[side].reset(id0, sf, of, bf)

        raw_env.reset()
        origin = base.scene.env_origins[0].cpu()
        eye = tuple(float(origin[i] + args.cam_eye[i]) for i in range(3))
        target = tuple(float(origin[i] + args.cam_target[i]) for i in range(3))
        _warm_up(base, eye, target)

        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        writer = imageio.get_writer(
            args.output, fps=int(round(1.0 / DT)), codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=8
        )

        score = [0, 0]
        server = 0
        rally_idx = 0
        rally_log: list[dict] = []

        while max(score) < args.target_points and rally_idx < 60:
            rally_idx += 1
            _reset_point(server)
            trail: deque[torch.Tensor] = deque(maxlen=20)
            cmds = [None, None]
            last_frame = None
            winner = -1
            reason = "超时重发"
            resolved_step = -1

            for step_i in range(int(round(25.0 / DT))):
                # Refresh 5 Hz (or configured cadence) tactical decisions
                if step_i % args.macro_steps == 0:
                    for side in (0, 1):
                        _, _, _, _, hl_obs = _ball_and_hl(side)
                        a_raw_hl = hl_actor(hl_obs)
                        tgt, arc, home, inc_gate, _ = decode_tactical_action(a_raw_hl)
                        cmds[side] = (tgt, arc, home, inc_gate)

                # Step 50 Hz frozen Stage 2 low-level chassis for both players
                ll_pair = []
                for side in (0, 1):
                    bp, bv, prev, flags, _ = _ball_and_hl(side)
                    eff_inc = (flags[0] & cmds[side][3]) | flags[1]
                    ll_obs = _ll_obs(side, cmds[side][0], cmds[side][1], cmds[side][2], bp, bv, prev, eff_inc, flags[1])
                    q_rel_pre = robots[side].data.joint_pos - contracts[side].default_q
                    proprio_hist[side].push(q_rel_pre, a_sent[side])
                    ll_pair.append(ll_obs)
                a_raw_both = ll_actor(torch.cat(ll_pair, dim=0))
                a0_raw, a1_raw = a_raw_both.split(1, dim=0)
                _, a0_sent, _ = contracts[0](a0_raw)
                _, a1_sent, _ = contracts[1](a1_raw)
                a_sent[0].copy_(a0_sent)
                a_sent[1].copy_(a1_sent)

                _, _, terminated, truncated, _ = raw_env.step(torch.cat((a0_sent, a1_sent), dim=-1))

                for side in (0, 1):
                    sf, of, bf = _canon_frames(side)
                    tactical_hist[side].push(sf, of, bf)

                # Update visual markers: glowing shuttle, trail, P0 blue foot ring, P1 red foot ring
                bp_w = shuttle.data.root_pos_w[0]
                bv_w = shuttle.data.root_lin_vel_w[0]
                trail.append(bp_w.clone())
                p0_xy = robots[0].data.root_pos_w[0, :2]
                p1_xy = robots[1].data.root_pos_w[0, :2]
                z_ring = base.scene.env_origins[0, 2] + 0.03
                pts_p0 = torch.cat((p0_xy + ring_off, torch.full((len(ring_off), 1), z_ring, device=dev)), dim=-1)
                pts_p1 = torch.cat((p1_xy + ring_off, torch.full((len(ring_off), 1), z_ring, device=dev)), dim=-1)
                pts_tr = torch.stack(list(trail)[:-1], dim=0) if len(trail) > 1 else torch.empty((0, 3), device=dev)
                all_pts = torch.cat((bp_w.unsqueeze(0), pts_tr, pts_p0, pts_p1), dim=0)
                all_idx = torch.cat(
                    (
                        torch.zeros(1, dtype=torch.long, device=dev),
                        torch.ones(len(pts_tr), dtype=torch.long, device=dev),
                        torch.full((len(pts_p0),), 2, dtype=torch.long, device=dev),
                        torch.full((len(pts_p1),), 3, dtype=torch.long, device=dev),
                    )
                )
                markers.visualize(translations=all_pts, marker_indices=all_idx)

                hits = int(base.hit_count[0].sum().item())
                ball_z = max(0.0, float(bp_w[2].item() - base.scene.env_origins[0, 2].item()))
                ball_spd = float(bv_w.norm().item())

                if resolved_step < 0 and (bool(base.rally_resolved[0].item()) or bool(terminated[0].item())):
                    loser = int(base.rally_loser[0].item())
                    if loser in (0, 1):
                        winner = 1 - loser
                        reason = _fault_reason_cn(base, winner)
                        resolved_step = step_i
                elif resolved_step < 0 and bool(truncated[0].item()):
                    resolved_step = step_i

                raw_frame = _frame_of(base, eye, target)
                banner = None
                if resolved_step >= 0 and winner in (0, 1):
                    w_cn = "蓝方 P0" if winner == 0 else "红方 P1"
                    col = (95, 215, 255) if winner == 0 else (255, 120, 110)
                    ns0 = score[0] + (1 if winner == 0 else 0)
                    ns1 = score[1] + (1 if winner == 1 else 0)
                    banner = (f"{w_cn} 得分! ({reason})  {ns0} : {ns1}", col)

                frame = _draw_hud(
                    raw_frame,
                    score0=score[0] + (1 if resolved_step >= 0 and winner == 0 else 0),
                    score1=score[1] + (1 if resolved_step >= 0 and winner == 1 else 0),
                    target_pts=args.target_points,
                    rally_idx=rally_idx,
                    server=server,
                    hits=hits,
                    ball_z=ball_z,
                    ball_speed=ball_spd,
                    tag=args.tag,
                    banner=banner,
                )
                last_frame = frame
                writer.append_data(frame)

                # Let ball finish bouncing for 0.45 s after resolution, then show brief score pause
                if resolved_step >= 0 and (step_i - resolved_step) >= 22:
                    break

            if winner in (0, 1):
                score[winner] += 1
                server = winner  # Official badminton rule: winner of point serves next
                rally_log.append(
                    {
                        "rally": rally_idx,
                        "winner": f"P{winner}",
                        "hits": hits,
                        "reason": reason,
                        "score": f"{score[0]}:{score[1]}",
                    }
                )
                print(
                    f"[Match] Rally #{rally_idx:2d} | P{winner} won ({reason}) | hits={hits:2d} | Score {score[0]}:{score[1]}",
                    flush=True,
                )
                if last_frame is not None:
                    for _ in range(18):  # 0.36 s crisp pause between points
                        writer.append_data(last_frame)
            else:
                print(f"[Match] Rally #{rally_idx:2d} | Timeout replay | hits={hits:2d}", flush=True)

        # Final 2.2 s championship banner
        if last_frame is not None:
            champ = 0 if score[0] >= score[1] else 1
            c_cn = "蓝方 P0 (左)" if champ == 0 else "红方 P1 (右)"
            c_col = (95, 220, 255) if champ == 0 else (255, 130, 115)
            end_frame = _draw_hud(
                _frame_of(base, eye, target),
                score0=score[0],
                score1=score[1],
                target_pts=args.target_points,
                rally_idx=rally_idx,
                server=server,
                hits=hits,
                ball_z=0.0,
                ball_speed=0.0,
                tag=args.tag,
                banner=(f"比赛结束! {c_cn} {score[0]} : {score[1]} 获胜!", c_col),
            )
            for _ in range(110):
                writer.append_data(end_frame)

        writer.close()
        meta_path = os.path.splitext(args.output)[0] + ".json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "high_level_checkpoint": os.path.abspath(args.high_level_checkpoint),
                    "low_level_checkpoint": os.path.abspath(args.low_level_checkpoint),
                    "final_score": {"P0": score[0], "P1": score[1]},
                    "total_rallies": len(rally_log),
                    "mean_hits": sum(r["hits"] for r in rally_log) / max(len(rally_log), 1),
                    "rallies": rally_log,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(
            f"[Match] Saved {args.output} ({os.path.getsize(args.output) / 1e6:.2f} MB) | "
            f"Final P0 {score[0]} : {score[1]} P1 | mean_hits={sum(r['hits'] for r in rally_log) / max(len(rally_log), 1):.2f}",
            flush=True,
        )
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
    os._exit(0)
