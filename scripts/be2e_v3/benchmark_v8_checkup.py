"""Comprehensive 7-Module Clinical Diagnostic Benchmark for V8 (and reference models).

Runs inside a single 64-court 1 ms x 20 PhysX Isaac Sim session (~5-8 min on an 8 GB GPU)
with strict PhysX/CUDA log auditing after every module.

Modules:
  1. Serve Robustness Spatial Heatmap & Yaw Perturbation Sweep
  2. Court-Wide 15-Zone Receive Map + 8 Badminton Shot Archetypes + Speed-Envelope Curve (V8 + V2 ref)
  3. 2-Shot "Pull-Then-Punish" Recovery & Footwork Transition Stress Test
  4. Out-of-Bounds / Net-Fault Let-Go Tactical IQ Test (V8 vs V2 ref)
  5. Controlled Opponent-Position Sensitivity (Counterfactual Placement Probe, V8 vs V2 ref)
  6. Full-Rally Paired Side-Swapped Multi-Opponent Ladder (vs Self, V2, V6, V7, 1560, MaskedOpp)
     with 100%-Accounted Clinical Loss Autopsy
  7. Internal 140-D Feature Saturation & Biomechanics Audit (collected inline across Modules 1, 2, 6)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--num_courts", type=int, default=64)
parser.add_argument("--seed", type=int, default=20261209)
parser.add_argument("--warmup_steps", type=int, default=25, help="Standing warmup steps before synthetic feed launch so GRU enters real receiving state.")
parser.add_argument("--skip_m1", action="store_true")
parser.add_argument("--skip_m6", action="store_true")
parser.add_argument("--skip_v2_ref", action="store_true")
parser.add_argument("--out_json_name", default="benchmark_results.json")
parser.add_argument(
    "--out_dir",
    default="/home/hw/badminton/BadmintonLab-Game/outputs/benchmarks/v8_checkup_20261209",
)
parser.add_argument(
    "--v8_pt",
    default="/home/hw/badminton/BadmintonLab-Game/outputs/submissions/ready_to_submit/v8_be2e_v3_iter1559/policy.pt",
)
parser.add_argument(
    "--v2_pt",
    default="/home/hw/badminton/BadmintonLab-Game/outputs/submissions/ready_to_submit/v2_be2e_v2_iter175_50hz/policy.pt",
)
parser.add_argument(
    "--v6_pt",
    default="/home/hw/badminton/BadmintonLab-Game/outputs/submissions/ready_to_submit/v6_be2e_v3_iter1359/policy.pt",
)
parser.add_argument(
    "--v7_pt",
    default="/home/hw/badminton/BadmintonLab-Game/outputs/submissions/ready_to_submit/v7_be2e_v3_iter1519/policy.pt",
)
parser.add_argument(
    "--p1560_pt",
    default="/home/hw/badminton/BadmintonLab-Game/logs/be2e_v3/v8_rally_league/qualification_O0kFkJ/candidate/policy.pt",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# Safe 8 GB RTX 4060 Laptop PhysX memory overrides for <= 64 dual-robot courts
small_scene_defaults = {
    "gpu_max_rigid_patch_count": 131072,
    "gpu_max_rigid_contact_count": 2097152,
    "gpu_found_lost_pairs_capacity": 131072,
    "gpu_found_lost_aggregate_pairs_capacity": 2097152,
    "gpu_total_aggregate_pairs_capacity": 131072,
    "gpu_collision_stack_size": 8388608,
    "gpu_heap_capacity": 8388608,
}
supplied = {arg.partition("=")[0].lstrip("+") for arg in hydra_args}
for field, value in small_scene_defaults.items():
    key = f"env.sim.physx.{field}"
    if key not in supplied:
        hydra_args.append(f"{key}={value}")
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import carb.settings  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e import ball_state as BS  # noqa: E402
from badmintonlab_game.be2e.ball_feeder import SERVE_RELEASE_LOCAL, solve_launch  # noqa: E402
from badmintonlab_game.be2e_v2.ballistic_solver import _rk4_step, solve_shuttle_decision  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import (  # noqa: E402
    Q_READY_DICT,
    READY_PITCH_RAD,
    READY_ROOT_Z,
    ordered_joint_tensor,
)
from badmintonlab_game.be2e_v3.e2e_gru_policy import preprocess_raw_115_to_140  # noqa: E402
from badmintonlab_game.be2e_v3.rewards import outgoing_shot_quality_reward, own_side_landing_loss  # noqa: E402
from badmintonlab_game.be2e_v3.v2_teacher_gpu import CourtRawObsExtractor  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Exact submitted spawn boxes
V8_SPAWN = {"x": (-2.74, -2.66), "y": (0.54, 0.62), "yaw": (-0.03, 0.03)}
STD_SPAWN = {"x": (-2.90, -2.65), "y": (0.45, 0.70), "yaw": (-0.08, 0.08)}

# Human-readable 140-D feature group names (exact match to preprocess_raw_115_to_140)
FEAT_NAMES_140: list[str] = (
    [f"root_pos_{c}" for c in "xyz"]
    + [f"root_vel_h_{c}" for c in "xyz"]
    + ["root_yaw_cos", "root_yaw_sin"]
    + [f"gravity_b_{c}" for c in "xyz"]
    + [f"ang_vel_b_{c}" for c in "xyz"]
    + [f"pelvis_pos_{c}" for c in "xyz"]
    + [f"pelvis_vel_h_{c}" for c in "xyz"]
    + ["pelvis_yaw_cos", "pelvis_yaw_sin"]
    + [f"q_rel_{i}" for i in range(23)]
    + [f"qd_{i}" for i in range(23)]
    + [f"last_a_{i}" for i in range(23)]
    + [f"lfoot_rel_h_{c}" for c in "xyz"]
    + [f"rfoot_rel_h_{c}" for c in "xyz"]
    + [f"lfoot_vel_h_{c}" for c in "xyz"]
    + [f"rfoot_vel_h_{c}" for c in "xyz"]
    + [f"racket_rel_h_{c}" for c in "xyz"]
    + [f"racket_vel_h_{c}" for c in "xyz"]
    + [f"racket_face_x_h_{c}" for c in "xyz"]
    + [f"opp_pos_{c}" for c in "xyz"]
    + [f"opp_rel_h_{c}" for c in "xy"]
    + [f"opp_vel_{c}" for c in "xyz"]
    + ["opp_yaw_cos", "opp_yaw_sin"]
    + [f"opp_gravity_b_{c}" for c in "xyz"]
    + [f"ball_pos_{c}" for c in "xyz"]
    + [f"ball_vel_{c}" for c in "xyz"]
    + [f"ball_rel_h_{c}" for c in "xyz"]
    + [f"ball_vel_h_{c}" for c in "xyz"]
    + [f"ball_to_racket_h_{c}" for c in "xyz"]
)
assert len(FEAT_NAMES_140) == 140


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "mean": 0.0, "std": 0.0, "p50": 0.0, "p90": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def predict_intercept_at_z(
    pos: torch.Tensor,
    vel: torch.Tensor,
    z_ref: float = 1.05,
    dt: float = 0.005,
    max_steps: int = 800,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predict downward crossing of ``z = z_ref`` under exact RK4 drag + gravity.

    Returns ``(xy (N, 2), t_cross (N,), valid (N,))``. Falls back to landing point if never descends through ``z_ref``.
    """
    n = pos.shape[0]
    dev = pos.device
    p = pos.clone()
    v = vel.clone()
    found = torch.zeros(n, dtype=torch.bool, device=dev)
    hit_xy = p[:, :2].clone()
    hit_t = torch.zeros(n, dtype=torch.float32, device=dev)
    landed = p[:, 2] <= BS.LANDING_Z
    land_xy = p[:, :2].clone()
    land_t = torch.zeros(n, dtype=torch.float32, device=dev)

    t_now = 0.0
    for step in range(max_steps):
        if step % 16 == 0 and bool((found | landed).all()):
            break
        live = ~landed
        p_new, v_new = _rk4_step(p, v, dt)
        cross = live & (~found) & (p[:, 2] >= z_ref) & (p_new[:, 2] < z_ref) & (v_new[:, 2] <= 0.0)
        if bool(cross.any()):
            dz = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
            f = ((p[:, 2] - z_ref) / dz).clamp(0.0, 1.0)
            xy_c = p[:, :2] + f.unsqueeze(-1) * (p_new[:, :2] - p[:, :2])
            hit_xy = torch.where(cross.unsqueeze(-1), xy_c, hit_xy)
            hit_t = torch.where(cross, t_now + f * dt, hit_t)
            found = found | cross
        hit_g = live & (p_new[:, 2] <= BS.LANDING_Z)
        if bool(hit_g.any()):
            dz = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
            f = ((p[:, 2] - BS.LANDING_Z) / dz).clamp(0.0, 1.0)
            xy_g = p[:, :2] + f.unsqueeze(-1) * (p_new[:, :2] - p[:, :2])
            land_xy = torch.where(hit_g.unsqueeze(-1), xy_g, land_xy)
            land_t = torch.where(hit_g, t_now + f * dt, land_t)
            landed = landed | hit_g
        p = torch.where(live.unsqueeze(-1), p_new, p)
        v = torch.where(live.unsqueeze(-1), v_new, v)
        t_now += dt

    out_xy = torch.where(found.unsqueeze(-1), hit_xy, land_xy)
    out_t = torch.where(found, hit_t, land_t.clamp_min(0.05))
    return out_xy, out_t, found


def solve_verified_feed(
    start: torch.Tensor,
    target_xy: torch.Tensor,
    flight_time: torch.Tensor,
    *,
    mode: str = "legal",  # "legal" | "oob" | "net"
    net_z_target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Solve drag-exact shuttle launch velocities and verify with exact RK4 adjudication."""
    dev = start.device
    s = start.clone()
    t_f = flight_time.clone()

    if mode == "net":
        # Aim directly into the net plane x=0 below net height
        n = s.shape[0]
        target_3d = torch.stack(
            (
                torch.zeros(n, device=dev),
                target_xy[:, 1],
                net_z_target if net_z_target is not None else torch.full((n,), 1.10, device=dev),
            ),
            dim=-1,
        )
        vel, _ = solve_launch(s, target_3d, t_f, iters=6, dt=0.01)
        dec = solve_shuttle_decision(s, vel, dt=0.005, max_steps=800)
        return s, vel, dec

    target_3d = torch.cat((target_xy, torch.full((s.shape[0], 1), BS.LANDING_Z, device=dev)), dim=-1)
    vel, _ = solve_launch(s, target_3d, t_f, iters=6, dt=0.01)
    dec = solve_shuttle_decision(s, vel, dt=0.005, max_steps=800)

    for _ in range(8):
        if mode == "legal":
            err = (dec["land_xy"] - target_xy).norm(dim=-1)
            ok = (~dec["will_net_fault"]) & (~dec["will_out_fault"]) & dec["landed"] & (err < 0.25)
        else:  # "oob"
            err = (dec["land_xy"] - target_xy).norm(dim=-1)
            ok = (~dec["will_net_fault"]) & dec["will_out_fault"] & dec["landed"] & (err < 0.30)
        if bool(ok.all()):
            break
        bad = ~ok
        # Raise launch height and give slightly more arc time so shot clears the net cleanly
        s[bad, 2] = (s[bad, 2] + 0.16).clamp(max=2.85)
        t_f[bad] = t_f[bad] + 0.08
        vel_b, _ = solve_launch(s[bad], target_3d[bad], t_f[bad], iters=6, dt=0.01)
        vel[bad] = vel_b
        dec = solve_shuttle_decision(s, vel, dt=0.005, max_steps=800)

    return s, vel, dec


class FeatureAuditAccumulator:
    """Inline 140-D normalized feature saturation and action/biomechanics accumulator for V8."""

    def __init__(self, policy_ts: torch.jit.ScriptModule, device: torch.device) -> None:
        self.mean = policy_ts.obs_mean.to(device=device, dtype=torch.float32)
        self.inv_std = policy_ts.obs_inv_std.to(device=device, dtype=torch.float32)
        self.clip_val = float(policy_ts.clip_val)
        self.sat_counts = torch.zeros(140, dtype=torch.long, device=device)
        self.max_abs_z = torch.zeros(140, dtype=torch.float32, device=device)
        self.total_frames: int = 0
        self.action_abs_max = torch.zeros(23, dtype=torch.float32, device=device)
        self.action_sat_counts = torch.zeros(23, dtype=torch.long, device=device)
        self.action_jerk_sum: float = 0.0
        self.action_jerk_n: int = 0
        self.pelvis_speeds: list[float] = []
        self.forward_speeds: list[float] = []
        self.backward_speeds: list[float] = []
        self.fh_speeds: list[float] = []
        self.bh_speeds: list[float] = []
        self.tilts_deg: list[float] = []
        self.min_heights: list[float] = []
        self._last_a: torch.Tensor | None = None

    def reset_stream(self) -> None:
        self._last_a = None

    @torch.no_grad()
    def record(self, raw_115: torch.Tensor, action: torch.Tensor, active_mask: torch.Tensor) -> None:
        if not bool(active_mask.any()):
            self._last_a = action.detach().clone()
            return
        n = raw_115.shape[0]
        if self._last_a is None or self._last_a.shape[0] != n:
            last_a = torch.zeros_like(action)
        else:
            last_a = self._last_a
        reset = raw_115[:, 114] > 0.5
        last_a_prev = torch.where(reset.unsqueeze(-1), torch.zeros_like(last_a), last_a)
        feats, _ = preprocess_raw_115_to_140(raw_115, last_a_prev)
        z = (feats - self.mean) * self.inv_std

        m = active_mask
        zm = z[m]
        am = action[m]
        self.total_frames += int(zm.shape[0])
        abs_z = zm.abs()
        self.sat_counts += (abs_z >= self.clip_val).sum(dim=0)
        self.max_abs_z = torch.maximum(self.max_abs_z, abs_z.amax(dim=0))

        abs_a = am.abs()
        self.action_abs_max = torch.maximum(self.action_abs_max, abs_a.amax(dim=0))
        self.action_sat_counts += (abs_a >= 5.95).sum(dim=0)

        valid_jerk = m & (~reset)
        if bool(valid_jerk.any()) and self._last_a is not None and self._last_a.shape[0] == n:
            da = (action[valid_jerk] - last_a[valid_jerk]).abs().mean(dim=-1)
            self.action_jerk_sum += float(da.sum().item())
            self.action_jerk_n += int(da.numel())

        # Biomechanics from canonical pelvis velocity (feats[:, 17:19] in heading frame; root_vel_w in raw)
        # Canonical world pelvis vel: side 0 -> +x forward, -y FH, +y BH
        side = raw_115[m, 0]
        sign = 1.0 - 2.0 * side
        vx = raw_115[m, 66] * sign
        vy = raw_115[m, 67] * sign
        spd = torch.sqrt(vx * vx + vy * vy)
        # Subsample to keep memory tiny
        stride = max(1, int(spd.numel() // 16))
        self.pelvis_speeds.extend(spd[::stride].cpu().tolist())
        fwd = vx[vx > 0.1]
        bwd = (-vx)[vx < -0.1]
        fh = (-vy)[vy < -0.1]
        bh = vy[vy > 0.1]
        if fwd.numel():
            self.forward_speeds.append(float(fwd.max().item()))
        if bwd.numel():
            self.backward_speeds.append(float(bwd.max().item()))
        if fh.numel():
            self.fh_speeds.append(float(fh.max().item()))
        if bh.numel():
            self.bh_speeds.append(float(bh.max().item()))

        grav_z = raw_115[m, 13]
        tilt = torch.acos((-grav_z).clamp(-1.0, 1.0)) * (180.0 / math.pi)
        self.tilts_deg.extend(tilt[::stride].cpu().tolist())
        root_z = raw_115[m, 3]
        self.min_heights.append(float(root_z.min().item()))

        self._last_a = action.detach().clone()

    def summary(self) -> dict:
        tot = max(1, self.total_frames)
        sat_rates = (self.sat_counts.float() / tot).cpu().tolist()
        max_z = self.max_abs_z.cpu().tolist()
        top_sat = sorted(
            [
                {
                    "idx": i,
                    "name": FEAT_NAMES_140[i],
                    "sat_rate_pct": round(100.0 * sat_rates[i], 3),
                    "max_abs_z": round(max_z[i], 2),
                }
                for i in range(140)
            ],
            key=lambda d: (-d["sat_rate_pct"], -d["max_abs_z"]),
        )[:20]
        act_max = self.action_abs_max.cpu().tolist()
        act_sat = (self.action_sat_counts.float() / tot).cpu().tolist()
        return {
            "total_frames_audited": self.total_frames,
            "any_dim_sat_gt_1pct_count": sum(1 for r in sat_rates if r > 0.01),
            "top_20_saturated_features": top_sat,
            "action_mean_abs_delta": round(self.action_jerk_sum / max(1, self.action_jerk_n), 4),
            "head_max_abs_action": [round(act_max[0], 4), round(act_max[1], 4)],
            "body_max_abs_action": round(max(act_max[2:]), 4),
            "action_sat_rate_max_pct": round(100.0 * max(act_sat), 4),
            "pelvis_speed_all": _stats(self.pelvis_speeds),
            "directional_peak_speed_mps": {
                "forward_+x": _stats(self.forward_speeds),
                "backward_-x": _stats(self.backward_speeds),
                "forehand_-y": _stats(self.fh_speeds),
                "backhand_+y": _stats(self.bh_speeds),
            },
            "trunk_tilt_deg": _stats(self.tilts_deg),
            "min_root_height_m": _stats(self.min_heights),
        }


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg) -> None:
    t_all = time.perf_counter()
    out_dir = Path(args_cli.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    n_courts = int(args_cli.num_courts)
    env_cfg.scene.num_envs = n_courts
    env_cfg.episode_length_s = 25.0
    env_cfg.seed = int(args_cli.seed)

    kit_log = Path(carb.settings.get_settings().get("/log/file"))
    log_reader = kit_log.open(encoding="utf-8", errors="replace")

    def check_physics(stage: str) -> None:
        for line in log_reader:
            low = line.lower()
            if ("[error]" in low and ("[omni.physx" in low or "cuda" in low)) or any(
                k in low
                for k in (
                    "buffer overflow",
                    "out of memory",
                    "illegal memory",
                    "simulation is corrupted",
                    "failed to allocate",
                )
            ):
                raise RuntimeError(f"PhysX/CUDA error during {stage} ({kit_log}): {line.strip()}")

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)
        extractor = CourtRawObsExtractor(base)
        all_courts = torch.arange(n_courts, dtype=torch.long, device=dev)
        origins = base.scene.env_origins
        q_ready = ordered_joint_tensor(Q_READY_DICT, list(base._robots[0].joint_names)).to(dev)
        zeros_23 = torch.zeros((n_courts, 23), dtype=torch.float32, device=dev)
        sweet_id0 = int(base._robots[0].find_bodies("racket_sweet_spot")[0][0])
        sweet_id1 = int(base._robots[1].find_bodies("racket_sweet_spot")[0][0])
        waist_id0 = int(base._robots[0].find_bodies("Waist")[0][0])
        waist_id1 = int(base._robots[1].find_bodies("Waist")[0][0])

        print(f"[Checkup] Loading policies on {dev}...", flush=True)
        p_v8 = torch.jit.load(args_cli.v8_pt, map_location=dev).eval()
        p_v8_opp = torch.jit.load(args_cli.v8_pt, map_location=dev).eval()
        p_v2 = torch.jit.load(args_cli.v2_pt, map_location=dev).eval()
        p_v6 = torch.jit.load(args_cli.v6_pt, map_location=dev).eval()
        p_v7 = torch.jit.load(args_cli.v7_pt, map_location=dev).eval()
        p_1560 = torch.jit.load(args_cli.p1560_pt, map_location=dev).eval()
        audit_v8 = FeatureAuditAccumulator(p_v8, dev)

        raw_env.reset()
        check_physics("init")

        def set_robot_pose(
            side: int,
            court_ids: torch.Tensor,
            x: torch.Tensor,
            y: torch.Tensor,
            yaw: torch.Tensor,
        ) -> None:
            robot = base._robots[side]
            k = len(court_ids)
            rs = robot.data.default_root_state[court_ids].clone()
            rs[:, 0] = origins[court_ids, 0] + x
            rs[:, 1] = origins[court_ids, 1] + y
            rs[:, 2] = origins[court_ids, 2] + READY_ROOT_Z
            rs[:, 3:7] = quat_from_euler_xyz(
                torch.zeros(k, device=dev),
                torch.full((k,), READY_PITCH_RAD, device=dev),
                yaw,
            )
            rs[:, 7:] = 0.0
            robot.write_root_state_to_sim(rs, env_ids=court_ids)
            q0 = q_ready.unsqueeze(0).expand(k, -1).clone()
            robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, env_ids=court_ids)

        def set_shuttle(court_ids: torch.Tensor, local_pos: torch.Tensor, vel: torch.Tensor) -> None:
            k = len(court_ids)
            ss = base._shuttle.data.default_root_state[court_ids].clone()
            ss[:, 0:3] = origins[court_ids] + local_pos
            ss[:, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=dev).unsqueeze(0).expand(k, -1)
            ss[:, 7:10] = vel
            ss[:, 10:13] = 0.0
            base._shuttle.write_root_state_to_sim(ss, env_ids=court_ids)

        def check_fell(side: int) -> torch.Tensor:
            rd = base._robots[side].data
            h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
            tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
            return (h_rel < 0.45) | (tilt > 1.25)

        def setup_ball_machine_wave(
            r0_x: torch.Tensor,
            r0_y: torch.Tensor,
            r0_yaw: torch.Tensor,
            r1_x: torch.Tensor,
            r1_y: torch.Tensor,
            r1_yaw: torch.Tensor,
            sh_pos: torch.Tensor,
            sh_vel: torch.Tensor,
            *,
            is_serve: bool = False,
            serve_side: int = 0,
        ) -> None:
            base._reset_idx(all_courts)
            set_robot_pose(0, all_courts, r0_x, r0_y, r0_yaw)
            set_robot_pose(1, all_courts, r1_x, r1_y, r1_yaw)
            set_shuttle(all_courts, sh_pos, sh_vel)
            base.scene.write_data_to_sim()
            base.sim.forward()
            base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.rally_resolved.zero_()
            base.rally_just_resolved.zero_()
            base.rally_loser.fill_(-1)
            base.shuttle_landed.zero_()
            base.net_fault.zero_()
            base.out_fault.zero_()
            base.serve_height_fault.zero_()
            base.double_hit_fault.zero_()
            base.serve_contact.zero_()
            base.serve_legal.zero_()
            base.just_hit.zero_()
            base._in_contact.zero_()
            if is_serve:
                base.initial_hitter.fill_(serve_side)
                base.last_hitter.fill_(-1)
                base.next_hitter.fill_(serve_side)
                base.hit_count.zero_()
            else:
                base.initial_hitter.fill_(1)
                base.last_hitter.fill_(1)
                base.next_hitter.fill_(0)
                base.hit_count[:, 0] = 0
                base.hit_count[:, 1] = 1

        # =====================================================================
        # MODULE 1: SERVE ROBUSTNESS SPATIAL HEATMAP & YAW SWEEP (V8)
        # =====================================================================
        m1_cfg_summary = m1_cfg_s0 = m1_cfg_s1 = m1_grid_summary = m1_yaw_summary = {}
        if not args_cli.skip_m1:
            print("\n=== MODULE 1: Serve Robustness Spatial Map & Yaw Sweep (V8) ===", flush=True)
        t_m = time.perf_counter()

        def run_serve_wave(
            xs: torch.Tensor,
            ys: torch.Tensor,
            yaws: torch.Tensor,
            sides: torch.Tensor,
            *,
            record_audit: bool = False,
        ) -> list[dict]:
            # Side 0 serves at (-2.55, 0, 2.20), Side 1 at (+2.55, 0, 2.20)
            s_sign = torch.where(sides == 0, 1.0, -1.0)
            # Server poses in world coords
            srv_x = xs * s_sign
            srv_y = ys * s_sign
            srv_yaw = torch.where(sides == 0, yaws, yaws + math.pi)
            # Receiver pinned at canonical cfg mirror
            rcv_x = -2.70 * (-s_sign)
            rcv_y = 0.58 * (-s_sign)
            rcv_yaw = torch.where(sides == 0, math.pi, 0.0)

            r0_x = torch.where(sides == 0, srv_x, rcv_x)
            r0_y = torch.where(sides == 0, srv_y, rcv_y)
            r0_yaw = torch.where(sides == 0, srv_yaw, rcv_yaw)
            r1_x = torch.where(sides == 1, srv_x, rcv_x)
            r1_y = torch.where(sides == 1, srv_y, rcv_y)
            r1_yaw = torch.where(sides == 1, srv_yaw, rcv_yaw)

            sh_pos = torch.stack(
                (
                    torch.full((n_courts,), SERVE_RELEASE_LOCAL[0], device=dev) * s_sign,
                    torch.zeros(n_courts, device=dev),
                    torch.full((n_courts,), SERVE_RELEASE_LOCAL[2], device=dev),
                ),
                dim=-1,
            )
            sh_vel = torch.zeros((n_courts, 3), device=dev)

            base._reset_idx(all_courts)
            set_robot_pose(0, all_courts, r0_x, r0_y, r0_yaw)
            set_robot_pose(1, all_courts, r1_x, r1_y, r1_yaw)
            set_shuttle(all_courts, sh_pos, sh_vel)
            base.scene.write_data_to_sim()
            base.sim.forward()
            base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.initial_hitter.copy_(sides)
            base.last_hitter.fill_(-1)
            base.next_hitter.copy_(sides)
            base.hit_count.zero_()

            rst = torch.ones(n_courts, dtype=torch.bool, device=dev)
            done = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit_seen = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit_step = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
            fell_srv = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_speed = torch.zeros(n_courts, device=dev)
            out_net_clr = torch.zeros(n_courts, device=dev)
            out_clean = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_net = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_oob = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_own = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_land_xy = torch.zeros((n_courts, 2), device=dev)
            high_fault = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            dbl_fault = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            contacted = torch.zeros(n_courts, dtype=torch.bool, device=dev)

            if record_audit:
                audit_v8.reset_stream()

            for step in range(1, 130):
                if bool(done.all()):
                    break
                raw0 = extractor.build_raw_115(0, rst)
                raw1 = extractor.build_raw_115(1, rst)
                srv_raw = torch.where((sides == 0).unsqueeze(-1), raw0, raw1)
                with torch.inference_mode():
                    a_srv = p_v8(srv_raw).to(dev)
                if record_audit:
                    audit_v8.record(srv_raw, a_srv, ~done)
                a0 = torch.where((sides == 0).unsqueeze(-1), a_srv, zeros_23)
                a1 = torch.where((sides == 1).unsqueeze(-1), a_srv, zeros_23)
                raw_env.step(torch.cat((a0, a1), dim=-1))
                # Keep receiver pinned upright so it doesn't fall and interfere
                s0_rcv = (sides == 1).nonzero(as_tuple=False).squeeze(-1)
                s1_rcv = (sides == 0).nonzero(as_tuple=False).squeeze(-1)
                if len(s0_rcv):
                    set_robot_pose(0, s0_rcv, r0_x[s0_rcv], r0_y[s0_rcv], r0_yaw[s0_rcv])
                if len(s1_rcv):
                    set_robot_pose(1, s1_rcv, r1_x[s1_rcv], r1_y[s1_rcv], r1_yaw[s1_rcv])
                base.scene.write_data_to_sim()
                rst.zero_()

                f0 = check_fell(0)
                f1 = check_fell(1)
                fell_srv |= torch.where(sides == 0, f0, f1) & (~done)

                # Physical contact (including >1.15m fault)
                sc = base.serve_contact[all_courts, sides]
                contacted |= sc & (~done)
                high_fault |= base.serve_height_fault & (~done)
                dbl_fault |= base.double_hit_fault & (~done)

                jh = base.just_hit[all_courts, sides] & (~hit_seen) & (~done)
                if bool(jh.any()):
                    ids = jh.nonzero(as_tuple=False).squeeze(-1)
                    sh_p = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sh_v = base._shuttle.data.root_lin_vel_w[ids].clone()
                    sg = torch.where(sides[ids] == 0, 1.0, -1.0).unsqueeze(-1)
                    sh_p[:, :2] *= sg
                    sh_v[:, :2] *= sg
                    _, q = outgoing_shot_quality_reward(sh_p, sh_v)
                    hit_seen[ids] = True
                    hit_step[ids] = step
                    out_speed[ids] = sh_v.norm(dim=-1)
                    out_net_clr[ids] = q["net_clearance"]
                    out_clean[ids] = q["clean_legal"] & q["landed"]
                    out_net[ids] = q["will_net_fault"]
                    out_oob[ids] = q["will_out_fault"]
                    out_own[ids] = q["will_own_side"]
                    out_land_xy[ids] = q["land_xy"]

                # Finish 25 steps after hit (to catch double hit / fall / net) OR upon resolution
                post_done = hit_seen & ((step - hit_step) >= 25)
                done |= base.rally_resolved | post_done

            res = []
            for i in range(n_courts):
                c_i = bool(contacted[i].item())
                hf_i = bool(high_fault[i].item())
                df_i = bool(dbl_fault[i].item())
                hs_i = bool(hit_seen[i].item())
                cl_i = hs_i and bool(out_clean[i].item()) and (not hf_i) and (not df_i) and (not bool(base.net_fault[i].item())) and (not bool(base.out_fault[i].item()))
                res.append(
                    {
                        "x": round(float(xs[i].item()), 3),
                        "y": round(float(ys[i].item()), 3),
                        "yaw": round(float(yaws[i].item()), 3),
                        "side": int(sides[i].item()),
                        "contact": c_i,
                        "legal": cl_i,
                        "high_fault": hf_i,
                        "double_hit": df_i,
                        "net_err": hs_i and (bool(out_net[i].item()) or bool(base.net_fault[i].item())),
                        "out_err": hs_i and (bool(out_oob[i].item()) or bool(base.out_fault[i].item())),
                        "own_err": hs_i and bool(out_own[i].item()),
                        "fell": bool(fell_srv[i].item()),
                        "speed": round(float(out_speed[i].item()), 3) if hs_i else None,
                        "net_clr": round(float(out_net_clr[i].item()), 3) if hs_i else None,
                        "land_xy": [round(float(out_land_xy[i, 0].item()), 3), round(float(out_land_xy[i, 1].item()), 3)]
                        if hs_i
                        else None,
                    }
                )
            check_physics("module1_serve")
            return res

        def summarize_serve(rows: list[dict]) -> dict:
            n = max(1, len(rows))
            spds = [r["speed"] for r in rows if r["legal"] and r["speed"] is not None]
            clrs = [r["net_clr"] for r in rows if r["legal"] and r["net_clr"] is not None]
            lxs = [r["land_xy"][0] for r in rows if r["legal"] and r["land_xy"] is not None]
            lys = [r["land_xy"][1] for r in rows if r["legal"] and r["land_xy"] is not None]
            return {
                "n": len(rows),
                "contact_rate": round(sum(r["contact"] for r in rows) / n, 4),
                "legal_rate": round(sum(r["legal"] for r in rows) / n, 4),
                "high_fault_rate": round(sum(r["high_fault"] for r in rows) / n, 4),
                "miss_rate": round(sum(not r["contact"] for r in rows) / n, 4),
                "net_err_rate": round(sum(r["net_err"] for r in rows) / n, 4),
                "out_err_rate": round(sum(r["out_err"] for r in rows) / n, 4),
                "own_err_rate": round(sum(r["own_err"] for r in rows) / n, 4),
                "fall_rate": round(sum(r["fell"] for r in rows) / n, 4),
                "speed_mean": round(float(np.mean(spds)), 3) if spds else 0.0,
                "net_clr_min": round(float(np.min(clrs)), 3) if clrs else 0.0,
                "net_clr_mean": round(float(np.mean(clrs)), 3) if clrs else 0.0,
                "land_x": _stats(lxs),
                "land_y": _stats(lys),
            }

        if not args_cli.skip_m1:
            # 1A. Official V8 submitted cfg box (64 trials, 32 side 0 + 32 side 1)
            g = torch.Generator(device=dev).manual_seed(args_cli.seed + 101)
            xs = V8_SPAWN["x"][0] + (V8_SPAWN["x"][1] - V8_SPAWN["x"][0]) * torch.rand(n_courts, device=dev, generator=g)
            ys = V8_SPAWN["y"][0] + (V8_SPAWN["y"][1] - V8_SPAWN["y"][0]) * torch.rand(n_courts, device=dev, generator=g)
            yaws = V8_SPAWN["yaw"][0] + (V8_SPAWN["yaw"][1] - V8_SPAWN["yaw"][0]) * torch.rand(
                n_courts, device=dev, generator=g
            )
            sides = torch.cat((torch.zeros(n_courts // 2, dtype=torch.long, device=dev), torch.ones(n_courts // 2, dtype=torch.long, device=dev)))
            m1_cfg_rows = run_serve_wave(xs, ys, yaws, sides, record_audit=True)
            m1_cfg_summary = summarize_serve(m1_cfg_rows)
            m1_cfg_s0 = summarize_serve([r for r in m1_cfg_rows if r["side"] == 0])
            m1_cfg_s1 = summarize_serve([r for r in m1_cfg_rows if r["side"] == 1])

            # 1B. 6x6 Spatial Grid around serve drop (-2.55, 0) -> 36 cells x 8 trials = 288 trials (5 waves)
            grid_x = [-3.25, -3.00, -2.70, -2.40, -2.10, -1.80]
            grid_y = [-0.90, -0.50, -0.10, 0.25, 0.58, 0.90]
            grid_specs = []
            for gx in grid_x:
                for gy in grid_y:
                    for rep in range(8):
                        jx = gx + (rep % 2 - 0.5) * 0.04
                        jy = gy + ((rep // 2) % 2 - 0.5) * 0.04
                        jyaw = ((rep // 4) - 0.5) * 0.06
                        grid_specs.append((gx, gy, jx, jy, jyaw, rep % 2))
            grid_rows_by_cell: dict[str, list[dict]] = defaultdict(list)
            for off in range(0, len(grid_specs), n_courts):
                chunk = grid_specs[off : off + n_courts]
                pad = n_courts - len(chunk)
                chunk_full = chunk + [chunk[-1]] * pad
                xs_c = torch.tensor([c[2] for c in chunk_full], device=dev)
                ys_c = torch.tensor([c[3] for c in chunk_full], device=dev)
                yaws_c = torch.tensor([c[4] for c in chunk_full], device=dev)
                sides_c = torch.tensor([c[5] for c in chunk_full], dtype=torch.long, device=dev)
                rows_c = run_serve_wave(xs_c, ys_c, yaws_c, sides_c)
                for spec, row in zip(chunk, rows_c[: len(chunk)]):
                    grid_rows_by_cell[f"x={spec[0]:+.2f},y={spec[1]:+.2f}"].append(row)
            m1_grid_summary = {k: summarize_serve(v) for k, v in grid_rows_by_cell.items()}

            # 1C. Yaw perturbation sweep at golden (-2.70, +0.58)
            yaw_vals = [-0.60, -0.40, -0.25, -0.12, 0.00, 0.12, 0.25, 0.40, 0.60]
            yaw_specs = [(yv, rep % 2) for yv in yaw_vals for rep in range(8)]
            yaw_rows: dict[str, list[dict]] = defaultdict(list)
            for off in range(0, len(yaw_specs), n_courts):
                chunk = yaw_specs[off : off + n_courts]
                chunk_full = chunk + [chunk[-1]] * (n_courts - len(chunk))
                xs_c = torch.full((n_courts,), -2.70, device=dev)
                ys_c = torch.full((n_courts,), 0.58, device=dev)
                yaws_c = torch.tensor([c[0] for c in chunk_full], device=dev)
                sides_c = torch.tensor([c[1] for c in chunk_full], dtype=torch.long, device=dev)
                rows_c = run_serve_wave(xs_c, ys_c, yaws_c, sides_c)
                for spec, row in zip(chunk, rows_c[: len(chunk)]):
                    yaw_rows[f"{spec[0]:+.2f}"].append(row)
            m1_yaw_summary = {k: summarize_serve(v) for k, v in yaw_rows.items()}
            print(
                f"[Module 1 done in {time.perf_counter()-t_m:.1f}s] cfg_legal={m1_cfg_summary['legal_rate']*100:.1f}% "
                f"(s0={m1_cfg_s0['legal_rate']*100:.1f}%, s1={m1_cfg_s1['legal_rate']*100:.1f}%), "
                f"land=({m1_cfg_summary['land_x']['mean']:.2f}±{m1_cfg_summary['land_x']['std']:.2f}, "
                f"{m1_cfg_summary['land_y']['mean']:.2f}±{m1_cfg_summary['land_y']['std']:.2f})",
                flush=True,
            )

        # =====================================================================
        # SHARED BALL-MACHINE RECEIVE RUNNER (used by Modules 2, 4, 5)
        # =====================================================================
        def run_receive_wave(
            policy: torch.jit.ScriptModule,
            r0_x: torch.Tensor,
            r0_y: torch.Tensor,
            r0_yaw: torch.Tensor,
            r1_x: torch.Tensor,
            r1_y: torch.Tensor,
            r1_yaw: torch.Tensor,
            sh_start: torch.Tensor,
            sh_vel: torch.Tensor,
            *,
            max_steps: int = 160,
            record_audit: bool = False,
        ) -> list[dict]:
            # Compute predicted 1.05m intercept & v_req before stepping
            int_xy, int_t, _ = predict_intercept_at_z(sh_start, sh_vel, z_ref=1.05)
            start_xy = torch.stack((r0_x, r0_y), dim=-1)
            dist_req = (int_xy - start_xy).norm(dim=-1)
            v_req = dist_req / int_t.clamp_min(0.15)
            dec_in = solve_shuttle_decision(sh_start, sh_vel, dt=0.005, max_steps=800)

            warmup_n = int(args_cli.warmup_steps)
            hold_pos = sh_start.clone()
            hold_vel = torch.zeros_like(sh_vel)
            setup_ball_machine_wave(
                r0_x,
                r0_y,
                r0_yaw,
                r1_x,
                r1_y,
                r1_yaw,
                hold_pos if warmup_n > 0 else sh_start,
                hold_vel if warmup_n > 0 else sh_vel,
                is_serve=False,
            )

            rst = torch.ones(n_courts, dtype=torch.bool, device=dev)
            if warmup_n > 0:
                for _ in range(warmup_n):
                    raw0 = extractor.build_raw_115(0, rst)
                    with torch.inference_mode():
                        a0 = policy(raw0).to(dev)
                    raw_env.step(torch.cat((a0, zeros_23), dim=-1))
                    set_robot_pose(1, all_courts, r1_x, r1_y, r1_yaw)
                    set_shuttle(all_courts, hold_pos, hold_vel)
                    base.scene.write_data_to_sim()
                    base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                    base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                    base.rally_resolved.zero_()
                    base.shuttle_landed.zero_()
                    rst.zero_()
                # Now release the actual incoming shot cleanly with warm GRU state
                set_shuttle(all_courts, sh_start, sh_vel)
                base.scene.write_data_to_sim()
                base.sim.forward()
                base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.rally_resolved.zero_()
                base.rally_just_resolved.zero_()
                base.rally_loser.fill_(-1)
                base.shuttle_landed.zero_()
                base.net_fault.zero_()
                base.out_fault.zero_()
                base.double_hit_fault.zero_()
                base.just_hit.zero_()
                base.last_hitter.fill_(1)
                base.next_hitter.fill_(0)
                base.hit_count[:, 0] = 0
                base.hit_count[:, 1] = 1

            # Actual robot position right at ball launch (after warmup)
            actual_start_xy = base._robots[0].data.body_link_pos_w[:, waist_id0, :2] - origins[:, :2]
            dist_req = (int_xy - actual_start_xy).norm(dim=-1)
            v_req = dist_req / int_t.clamp_min(0.15)
            dir_to_int = int_xy - actual_start_xy
            dir_norm = dir_to_int.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            dir_unit = dir_to_int / dir_norm
            done = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit0 = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit0_step = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
            hit1_before_0 = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            fell0 = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            min_racket_dist = torch.full((n_courts,), 99.0, device=dev)
            peak_pelvis_speed = torch.zeros(n_courts, device=dev)
            react_step = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
            out_clean = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_net = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_oob = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_own = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_speed = torch.zeros(n_courts, device=dev)
            out_net_clr = torch.zeros(n_courts, device=dev)
            out_land_xy = torch.zeros((n_courts, 2), device=dev)
            hit_z = torch.zeros(n_courts, device=dev)
            dbl_fault = torch.zeros(n_courts, dtype=torch.bool, device=dev)

            if record_audit:
                audit_v8.reset_stream()

            for step in range(1, max_steps + 1):
                if bool(done.all()):
                    break
                raw0 = extractor.build_raw_115(0, rst)
                with torch.inference_mode():
                    a0 = policy(raw0).to(dev)
                if record_audit:
                    audit_v8.record(raw0, a0, ~done)
                raw_env.step(torch.cat((a0, zeros_23), dim=-1))
                set_robot_pose(1, all_courts, r1_x, r1_y, r1_yaw)
                base.scene.write_data_to_sim()
                rst.zero_()

                alive = ~done
                fell0 |= check_fell(0) & alive
                dbl_fault |= base.double_hit_fault & alive

                # Pelvis speed & reaction latency toward intercept
                pvel = base._robots[0].data.body_com_lin_vel_w[:, waist_id0, :2]
                spd = pvel.norm(dim=-1)
                peak_pelvis_speed = torch.where(alive, torch.maximum(peak_pelvis_speed, spd), peak_pelvis_speed)
                proj = (pvel * dir_unit).sum(dim=-1)
                reacted_now = alive & (react_step < 0) & (proj >= 0.25)
                react_step = torch.where(reacted_now, torch.full_like(react_step, step), react_step)

                # Track min racket sweet-spot distance to shuttle before hit/landing
                before_hit = alive & (~hit0)
                sweet_p = base._robots[0].data.body_link_pos_w[:, sweet_id0]
                sh_p_w = base._shuttle.data.root_pos_w
                d_rb = (sweet_p - sh_p_w).norm(dim=-1)
                min_racket_dist = torch.where(before_hit, torch.minimum(min_racket_dist, d_rb), min_racket_dist)

                hit1_before_0 |= base.just_hit[:, 1] & (~hit0) & alive

                jh0 = base.just_hit[:, 0] & (~hit0) & alive
                if bool(jh0.any()):
                    ids = jh0.nonzero(as_tuple=False).squeeze(-1)
                    sh_p = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sh_v = base._shuttle.data.root_lin_vel_w[ids].clone()
                    _, q = outgoing_shot_quality_reward(sh_p, sh_v)
                    hit0[ids] = True
                    hit0_step[ids] = step
                    hit_z[ids] = sh_p[:, 2]
                    out_speed[ids] = sh_v.norm(dim=-1)
                    out_net_clr[ids] = q["net_clearance"]
                    out_clean[ids] = q["clean_legal"] & q["landed"]
                    out_net[ids] = q["will_net_fault"]
                    out_oob[ids] = q["will_out_fault"]
                    out_own[ids] = q["will_own_side"]
                    out_land_xy[ids] = q["land_xy"]

                post_done = hit0 & ((step - hit0_step) >= 25)
                done |= base.rally_resolved | post_done

            rows = []
            for i in range(n_courts):
                h0 = bool(hit0[i].item())
                nf = bool(base.net_fault[i].item())
                of = bool(base.out_fault[i].item())
                df = bool(dbl_fault[i].item())
                clean = h0 and bool(out_clean[i].item()) and (not df) and (not (nf and base.last_hitter[i].item() == 0)) and (not (of and base.last_hitter[i].item() == 0))
                rows.append(
                    {
                        "contact": h0,
                        "clean_legal": clean,
                        "net_err": h0 and (bool(out_net[i].item()) or (nf and base.last_hitter[i].item() == 0)),
                        "out_err": h0 and (bool(out_oob[i].item()) or (of and base.last_hitter[i].item() == 0)),
                        "own_err": h0 and bool(out_own[i].item()),
                        "double_hit": df,
                        "fell": bool(fell0[i].item()),
                        "hit1_before_0": bool(hit1_before_0[i].item()),
                        "min_racket_dist": round(float(min_racket_dist[i].item()), 4),
                        "peak_speed": round(float(peak_pelvis_speed[i].item()), 3),
                        "react_ms": int(react_step[i].item()) * 20 if int(react_step[i].item()) > 0 else None,
                        "dist_req": round(float(dist_req[i].item()), 3),
                        "v_req": round(float(v_req[i].item()), 3),
                        "in_will_out": bool(dec_in["will_out_fault"][i].item()),
                        "in_will_net": bool(dec_in["will_net_fault"][i].item()),
                        "hit_z": round(float(hit_z[i].item()), 3) if h0 else None,
                        "out_speed": round(float(out_speed[i].item()), 3) if h0 else None,
                        "out_net_clr": round(float(out_net_clr[i].item()), 3) if h0 else None,
                        "out_land_xy": [round(float(out_land_xy[i, 0].item()), 3), round(float(out_land_xy[i, 1].item()), 3)]
                        if h0
                        else None,
                        "launch_robot_xy": [round(float(actual_start_xy[i, 0].item()), 3), round(float(actual_start_xy[i, 1].item()), 3)],
                    }
                )
            check_physics("ball_machine_wave")
            return rows

        def summarize_receive(rows: list[dict]) -> dict:
            n = max(1, len(rows))
            miss_dists = [r["min_racket_dist"] for r in rows if not r["contact"]]
            near_misses = [d for d in miss_dists if d < 0.35]
            cl_spds = [r["out_speed"] for r in rows if r["clean_legal"] and r["out_speed"] is not None]
            cl_clrs = [r["out_net_clr"] for r in rows if r["clean_legal"] and r["out_net_clr"] is not None]
            cl_lx = [r["out_land_xy"][0] for r in rows if r["clean_legal"] and r["out_land_xy"] is not None]
            cl_ly = [r["out_land_xy"][1] for r in rows if r["clean_legal"] and r["out_land_xy"] is not None]
            reacts = [r["react_ms"] for r in rows if r["react_ms"] is not None]
            return {
                "n": len(rows),
                "contact_rate": round(sum(r["contact"] for r in rows) / n, 4),
                "clean_legal_rate": round(sum(r["clean_legal"] for r in rows) / n, 4),
                "miss_rate": round(sum(not r["contact"] for r in rows) / n, 4),
                "near_miss_lt35cm_rate": round(len(near_misses) / n, 4),
                "contact_but_err_rate": round(sum(r["contact"] and not r["clean_legal"] for r in rows) / n, 4),
                "net_err_rate": round(sum(r["net_err"] for r in rows) / n, 4),
                "out_err_rate": round(sum(r["out_err"] for r in rows) / n, 4),
                "own_err_rate": round(sum(r["own_err"] for r in rows) / n, 4),
                "fall_rate": round(sum(r["fell"] for r in rows) / n, 4),
                "hit1_interfere_cnt": sum(r["hit1_before_0"] for r in rows),
                "v_req_mean": round(float(np.mean([r["v_req"] for r in rows])), 3),
                "peak_speed_mean": round(float(np.mean([r["peak_speed"] for r in rows])), 3),
                "peak_speed_p90": round(float(np.percentile([r["peak_speed"] for r in rows], 90)), 3),
                "react_ms_median": round(float(np.median(reacts)), 1) if reacts else None,
                "miss_min_dist_median": round(float(np.median(miss_dists)), 3) if miss_dists else None,
                "out_speed_mean": round(float(np.mean(cl_spds)), 3) if cl_spds else 0.0,
                "out_net_clr_mean": round(float(np.mean(cl_clrs)), 3) if cl_clrs else 0.0,
                "out_land_x_mean": round(float(np.mean(cl_lx)), 3) if cl_lx else 0.0,
                "out_land_x_std": round(float(np.std(cl_lx)), 3) if cl_lx else 0.0,
                "out_land_y_mean": round(float(np.mean(cl_ly)), 3) if cl_ly else 0.0,
                "out_land_y_std": round(float(np.std(cl_ly)), 3) if cl_ly else 0.0,
                "wait_x_mean": round(float(np.mean([r["launch_robot_xy"][0] for r in rows])), 3),
                "wait_y_mean": round(float(np.mean([r["launch_robot_xy"][1] for r in rows])), 3),
            }

        # =====================================================================
        # MODULE 2: 15-ZONE COURT COVERAGE + 8 SHOT ARCHETYPES + SPEED ENVELOPE
        # =====================================================================
        print("\n=== MODULE 2: 15-Zone Coverage + 8 Shot Archetypes + Speed Envelope (V8 & V2 ref) ===", flush=True)
        t_m = time.perf_counter()

        # 2A. 3x5 Court-Wide Spatial Receive Heatmap (from standard center ready stance (-3.35, 0))
        depths = [("front", -1.35), ("mid", -3.35), ("back", -5.50)]
        lats = [("wide_BH", 2.05), ("half_BH", 1.05), ("center", 0.00), ("half_FH", -1.05), ("wide_FH", -2.05)]
        z15_specs = []
        rng = np.random.default_rng(args_cli.seed + 201)
        for d_name, dx in depths:
            for l_name, ly in lats:
                for _ in range(16):
                    tx = dx + float(rng.uniform(-0.20, 0.20))
                    ty = ly + float(rng.uniform(-0.18, 0.18))
                    t_fl = 1.15 if d_name != "back" else 1.35
                    sx = float(rng.uniform(2.6, 3.8))
                    sy = float(rng.uniform(-1.0, 1.0))
                    sz = 1.85
                    z15_specs.append((f"{d_name}_{l_name}", sx, sy, sz, tx, ty, t_fl))

        def eval_specs(policy, specs: list[tuple], *, record_audit: bool = False) -> dict[str, dict]:
            by_key: dict[str, list[dict]] = defaultdict(list)
            for off in range(0, len(specs), n_courts):
                chunk = specs[off : off + n_courts]
                chunk_full = chunk + [chunk[-1]] * (n_courts - len(chunk))
                start = torch.tensor([[c[1], c[2], c[3]] for c in chunk_full], dtype=torch.float32, device=dev)
                target = torch.tensor([[c[4], c[5]] for c in chunk_full], dtype=torch.float32, device=dev)
                t_f = torch.tensor([c[6] for c in chunk_full], dtype=torch.float32, device=dev)
                s_v, vel_v, _ = solve_verified_feed(start, target, t_f, mode="legal")
                r0_x = torch.full((n_courts,), -3.35, device=dev)
                r0_y = torch.zeros(n_courts, device=dev)
                r0_yaw = torch.zeros(n_courts, device=dev)
                r1_x = (s_v[:, 0] + 0.65).clamp(max=6.0)
                r1_y = s_v[:, 1]
                r1_yaw = torch.full((n_courts,), math.pi, device=dev)
                rows = run_receive_wave(
                    policy, r0_x, r0_y, r0_yaw, r1_x, r1_y, r1_yaw, s_v, vel_v, record_audit=record_audit
                )
                for sp, row in zip(chunk, rows[: len(chunk)]):
                    by_key[sp[0]].append(row)
            return {k: summarize_receive(v) for k, v in by_key.items()}

        m2_zones_v8 = eval_specs(p_v8, z15_specs, record_audit=True)
        m2_zones_v2 = {} if args_cli.skip_v2_ref else eval_specs(p_v2, z15_specs, record_audit=False)

        # 2B. 8 Canonical Badminton Shot Archetypes (64 trials each)
        def make_archetype_specs() -> list[tuple]:
            r = np.random.default_rng(args_cli.seed + 202)
            out = []
            # 1. Tight net drop
            for _ in range(64):
                out.append(("1_tight_net_drop", r.uniform(1.5, 2.8), r.uniform(-1.4, 1.4), r.uniform(1.65, 2.05),
                            r.uniform(-1.60, -0.95), r.uniform(-1.55, 1.55), r.uniform(0.95, 1.15)))
            # 2. Fast flat drive
            for _ in range(64):
                out.append(("2_fast_flat_drive", r.uniform(2.0, 3.2), r.uniform(-1.4, 1.4), r.uniform(1.80, 2.10),
                            r.uniform(-4.40, -2.50), r.uniform(-1.65, 1.65), r.uniform(0.72, 0.88)))
            # 3. Steep smash
            for _ in range(64):
                out.append(("3_steep_smash", r.uniform(1.8, 3.0), r.uniform(-1.2, 1.2), r.uniform(2.45, 2.75),
                            r.uniform(-4.60, -2.60), r.uniform(-1.60, 1.60), r.uniform(0.62, 0.78)))
            # 4. Deep high clear
            for _ in range(64):
                out.append(("4_deep_high_clear", r.uniform(3.2, 5.2), r.uniform(-1.6, 1.6), r.uniform(1.60, 2.10),
                            r.uniform(-6.25, -5.45), r.uniform(-1.85, 1.85), r.uniform(1.38, 1.68)))
            # 5. Wide forehand stretch (y < 0)
            for _ in range(64):
                out.append(("5_wide_FH_stretch", r.uniform(2.2, 4.0), r.uniform(-1.2, 1.5), r.uniform(1.75, 2.15),
                            r.uniform(-4.80, -2.10), r.uniform(-2.35, -1.85), r.uniform(1.00, 1.22)))
            # 6. Wide backhand stretch (y > 0)
            for _ in range(64):
                out.append(("6_wide_BH_stretch", r.uniform(2.2, 4.0), r.uniform(-1.5, 1.2), r.uniform(1.75, 2.15),
                            r.uniform(-4.80, -2.10), r.uniform(1.85, 2.35), r.uniform(1.00, 1.22)))
            # 7. Body jam shot
            for _ in range(64):
                out.append(("7_body_jam", r.uniform(2.0, 3.2), r.uniform(-0.8, 0.8), r.uniform(1.85, 2.25),
                            r.uniform(-3.65, -3.05), r.uniform(-0.30, 0.30), r.uniform(0.75, 0.92)))
            # 8. Deep backhand corner (classic killer)
            for _ in range(64):
                out.append(("8_deep_BH_corner", r.uniform(2.5, 4.2), r.uniform(-1.5, 1.0), r.uniform(1.80, 2.20),
                            r.uniform(-6.15, -5.30), r.uniform(1.65, 2.30), r.uniform(1.18, 1.42)))
            return out

        arch_specs = make_archetype_specs()
        m2_arch_v8 = eval_specs(p_v8, arch_specs, record_audit=True)
        m2_arch_v2 = {} if args_cli.skip_v2_ref else eval_specs(p_v2, arch_specs, record_audit=False)

        # 2C. Distance x Flight-Time Speed Envelope (5 distances x 3 times x 16 trials = 240 trials)
        env_specs = []
        r_e = np.random.default_rng(args_cli.seed + 203)
        for dist_m in (1.0, 1.8, 2.5, 3.2, 3.8):
            for t_fl in (0.90, 1.15, 1.45):
                for rep in range(16):
                    # Sample valid in-court landing at exact radial distance from (-3.35, 0)
                    for _ in range(40):
                        ang = float(r_e.uniform(-math.pi, math.pi))
                        tx = -3.35 + dist_m * math.cos(ang)
                        ty = dist_m * math.sin(ang)
                        if -6.30 <= tx <= -0.80 and -2.35 <= ty <= 2.35:
                            break
                    env_specs.append((f"d={dist_m:.1f}m_t={t_fl:.2f}s", 3.0, 0.0, 2.0, tx, ty, t_fl))
        m2_envelope_v8 = eval_specs(p_v8, env_specs, record_audit=False)
        print(
            f"[Module 2 done in {time.perf_counter()-t_m:.1f}s] V8 arch clean: "
            + ", ".join(f"{k[2:]}={v['clean_legal_rate']*100:.0f}%" for k, v in m2_arch_v8.items()),
            flush=True,
        )

        # =====================================================================
        # MODULE 3: 2-SHOT "PULL-THEN-PUNISH" RECOVERY & TRANSITION TEST (V8)
        # =====================================================================
        print("\n=== MODULE 3: 2-Shot Pull-Then-Punish Recovery & Transition Test (V8) ===", flush=True)
        t_m = time.perf_counter()

        transitions = [
            ("deepBH_to_frontFH", (-5.50, 1.90), 1.32, (-1.35, -1.45), 1.15),
            ("frontNet_to_deepBack", (-1.30, 0.80), 1.05, (-5.75, -0.60), 1.38),
            ("wideFH_to_wideBH", (-3.40, -2.05), 1.12, (-3.40, 2.05), 1.25),
            ("wideBH_to_wideFH", (-3.40, 2.05), 1.12, (-3.40, -2.05), 1.25),
        ]
        m3_results = {}
        r3 = np.random.default_rng(args_cli.seed + 301)

        for t_name, p1_xy, t1, p2_xy, t2 in transitions:
            s1 = torch.tensor([[3.0, 0.0, 1.95]] * n_courts, dtype=torch.float32, device=dev)
            tg1 = torch.tensor(
                [[p1_xy[0] + r3.uniform(-0.18, 0.18), p1_xy[1] + r3.uniform(-0.18, 0.18)] for _ in range(n_courts)],
                dtype=torch.float32,
                device=dev,
            )
            tf1 = torch.full((n_courts,), t1, device=dev)
            s1_v, v1_v, _ = solve_verified_feed(s1, tg1, tf1, mode="legal")

            # Pre-solve Shot 2 from opponent's court to opposite corner
            s2 = torch.tensor([[2.8, 0.0, 1.95]] * n_courts, dtype=torch.float32, device=dev)
            tg2 = torch.tensor(
                [[p2_xy[0] + r3.uniform(-0.18, 0.18), p2_xy[1] + r3.uniform(-0.18, 0.18)] for _ in range(n_courts)],
                dtype=torch.float32,
                device=dev,
            )
            tf2 = torch.full((n_courts,), t2, device=dev)
            s2_v, v2_v, _ = solve_verified_feed(s2, tg2, tf2, mode="legal")

            r0_x = torch.full((n_courts,), -3.35, device=dev)
            r0_y = torch.zeros(n_courts, device=dev)
            r0_yaw = torch.zeros(n_courts, device=dev)
            r1_x = torch.full((n_courts,), 4.2, device=dev)
            r1_y = torch.zeros(n_courts, device=dev)
            r1_yaw = torch.full((n_courts,), math.pi, device=dev)

            warmup_n = int(args_cli.warmup_steps)
            setup_ball_machine_wave(
                r0_x, r0_y, r0_yaw, r1_x, r1_y, r1_yaw,
                s1_v if warmup_n == 0 else s1_v,
                torch.zeros_like(v1_v) if warmup_n > 0 else v1_v,
                is_serve=False,
            )
            rst = torch.ones(n_courts, dtype=torch.bool, device=dev)
            if warmup_n > 0:
                for _ in range(warmup_n):
                    raw0 = extractor.build_raw_115(0, rst)
                    with torch.inference_mode():
                        a0 = p_v8(raw0).to(dev)
                    raw_env.step(torch.cat((a0, zeros_23), dim=-1))
                    set_robot_pose(1, all_courts, r1_x, r1_y, r1_yaw)
                    set_shuttle(all_courts, s1_v, torch.zeros_like(v1_v))
                    base.scene.write_data_to_sim()
                    base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                    base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                    base.rally_resolved.zero_()
                    base.shuttle_landed.zero_()
                    rst.zero_()
                set_shuttle(all_courts, s1_v, v1_v)
                base.scene.write_data_to_sim()
                base.sim.forward()
                base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.rally_resolved.zero_()
                base.shuttle_landed.zero_()
                base.net_fault.zero_()
                base.out_fault.zero_()
                base.double_hit_fault.zero_()
                base.just_hit.zero_()
                base.last_hitter.fill_(1)
                base.next_hitter.fill_(0)
                base.hit_count[:, 0] = 0
                base.hit_count[:, 1] = 1

            # Per-court 2-shot state machine: 0=waiting shot1, 1=recovering(25 steps), 2=waiting shot2, 3=done
            phase = torch.zeros(n_courts, dtype=torch.long, device=dev)
            hit1_step = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
            hit1_clean = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit1_pos = torch.zeros((n_courts, 2), device=dev)
            rec_pos = torch.zeros((n_courts, 2), device=dev)
            hit2_seen = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit2_step = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
            hit2_clean = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            fell1 = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            fell2 = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            min_d2 = torch.full((n_courts,), 99.0, device=dev)
            center_xy = torch.tensor((-3.35, 0.0), device=dev).unsqueeze(0)

            for step in range(1, 290):
                if bool((phase == 3).all()):
                    break
                raw0 = extractor.build_raw_115(0, rst)
                with torch.inference_mode():
                    a0 = p_v8(raw0).to(dev)
                raw_env.step(torch.cat((a0, zeros_23), dim=-1))
                set_robot_pose(1, all_courts, r1_x, r1_y, r1_yaw)
                base.scene.write_data_to_sim()
                rst.zero_()

                f0 = check_fell(0)
                fell1 |= f0 & (phase <= 1)
                fell2 |= f0 & (phase == 2)

                # Phase 0: detect Shot 1 hit or miss
                p0_hit = (phase == 0) & base.just_hit[:, 0]
                if bool(p0_hit.any()):
                    ids = p0_hit.nonzero(as_tuple=False).squeeze(-1)
                    sh_p = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sh_v = base._shuttle.data.root_lin_vel_w[ids].clone()
                    _, q = outgoing_shot_quality_reward(sh_p, sh_v)
                    ok1 = q["clean_legal"] & q["landed"]
                    hit1_clean[ids] = ok1
                    hit1_step[ids] = step
                    hit1_pos[ids] = base._robots[0].data.body_link_pos_w[ids, waist_id0, :2] - origins[ids, :2]
                    phase[ids] = torch.where(ok1, torch.ones_like(ids), torch.full_like(ids, 3))
                p0_fail = (phase == 0) & base.rally_resolved
                phase[p0_fail] = 3

                # Phase 1: wait 25 steps (0.50s) for recovery, then inject Shot 2
                p1_fail = (phase == 1) & (base.net_fault | base.out_fault | base.double_hit_fault)
                hit1_clean[p1_fail] = False
                phase[p1_fail] = 3

                p1_ready = (phase == 1) & ((step - hit1_step) >= 25)
                if bool(p1_ready.any()):
                    ids = p1_ready.nonzero(as_tuple=False).squeeze(-1)
                    rec_pos[ids] = base._robots[0].data.body_link_pos_w[ids, waist_id0, :2] - origins[ids, :2]
                    # Inject Shot 2 into PhysX for these courts
                    set_shuttle(ids, s2_v[ids], v2_v[ids])
                    base.scene.write_data_to_sim()
                    base.sim.forward()
                    base.prev_shuttle_pos_w[ids] = base._shuttle.data.root_pos_w[ids]
                    base.curr_shuttle_pos_w[ids] = base._shuttle.data.root_pos_w[ids]
                    base.rally_resolved[ids] = False
                    base.rally_just_resolved[ids] = False
                    base.rally_loser[ids] = -1
                    base.shuttle_landed[ids] = False
                    base.net_fault[ids] = False
                    base.out_fault[ids] = False
                    base.double_hit_fault[ids] = False
                    base.last_hitter[ids] = 1
                    base.next_hitter[ids] = 0
                    base.hit_count[ids, 1] += 1
                    phase[ids] = 2

                # Phase 2: track Shot 2 receive
                p2_active = (phase == 2) & (~hit2_seen)
                if bool(p2_active.any()):
                    sweet_p = base._robots[0].data.body_link_pos_w[:, sweet_id0]
                    d_rb = (sweet_p - base._shuttle.data.root_pos_w).norm(dim=-1)
                    min_d2 = torch.where(p2_active, torch.minimum(min_d2, d_rb), min_d2)

                p2_hit = (phase == 2) & (~hit2_seen) & base.just_hit[:, 0]
                if bool(p2_hit.any()):
                    ids = p2_hit.nonzero(as_tuple=False).squeeze(-1)
                    sh_p = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sh_v = base._shuttle.data.root_lin_vel_w[ids].clone()
                    _, q = outgoing_shot_quality_reward(sh_p, sh_v)
                    hit2_seen[ids] = True
                    hit2_step[ids] = step
                    hit2_clean[ids] = q["clean_legal"] & q["landed"]

                p2_end = (phase == 2) & (base.rally_resolved | (hit2_seen & ((step - hit2_step) >= 22)))
                if bool(p2_end.any()):
                    ids = p2_end.nonzero(as_tuple=False).squeeze(-1)
                    bad2 = base.double_hit_fault[ids] | (base.net_fault[ids] & (base.last_hitter[ids] == 0)) | (base.out_fault[ids] & (base.last_hitter[ids] == 0))
                    hit2_clean[ids] &= ~bad2
                    phase[ids] = 3

            # Compute recovery metrics for courts that passed Shot 1
            s1_ok = hit1_clean.cpu().numpy()
            n1_ok = int(s1_ok.sum())
            d_before = (hit1_pos - center_xy).norm(dim=-1).cpu().numpy()
            d_after = (rec_pos - center_xy).norm(dim=-1).cpu().numpy()
            rec_gain = (d_before - d_after)[s1_ok]  # positive = actively moved back toward center
            h2_contact = hit2_seen.cpu().numpy()[s1_ok]
            h2_clean = hit2_clean.cpu().numpy()[s1_ok]
            f2_arr = fell2.cpu().numpy()[s1_ok]
            miss2_d = min_d2.cpu().numpy()[s1_ok & (~hit2_seen.cpu().numpy())]

            m3_results[t_name] = {
                "n_trials": n_courts,
                "shot1_clean_rate": round(n1_ok / n_courts, 4),
                "shot1_fall_rate": round(float(fell1.float().mean().item()), 4),
                "n_entered_shot2": n1_ok,
                "recovery_toward_center_m_050s": round(float(np.mean(rec_gain)), 3) if n1_ok else 0.0,
                "dist_to_center_at_hit1_m": round(float(np.mean(d_before[s1_ok])), 3) if n1_ok else 0.0,
                "dist_to_center_after_050s_m": round(float(np.mean(d_after[s1_ok])), 3) if n1_ok else 0.0,
                "shot2_contact_rate_given_s1": round(float(np.mean(h2_contact)), 4) if n1_ok else 0.0,
                "shot2_clean_rate_given_s1": round(float(np.mean(h2_clean)), 4) if n1_ok else 0.0,
                "both_shots_clean_rate": round(float(h2_clean.sum()) / n_courts, 4),
                "shot2_fall_rate_given_s1": round(float(np.mean(f2_arr)), 4) if n1_ok else 0.0,
                "shot2_miss_dist_median": round(float(np.median(miss2_d)), 3) if len(miss2_d) else None,
            }
            check_physics(f"module3_{t_name}")
        print(
            f"[Module 3 done in {time.perf_counter()-t_m:.1f}s] "
            + ", ".join(
                f"{k}: s1={v['shot1_clean_rate']*100:.0f}% rec={v['recovery_toward_center_m_050s']:+.2f}m s2|s1={v['shot2_clean_rate_given_s1']*100:.0f}%"
                for k, v in m3_results.items()
            ),
            flush=True,
        )

        # =====================================================================
        # MODULE 4: OUT-OF-BOUNDS & NET-FAULT LET-GO TACTICAL IQ (V8 vs V2)
        # =====================================================================
        print("\n=== MODULE 4: OOB / Net-Fault Let-Go Tactical IQ (V8 vs V2 ref) ===", flush=True)
        t_m = time.perf_counter()

        r4 = np.random.default_rng(args_cli.seed + 401)
        m4_batches = []
        # 4 categories x 32 trials = 128 trials (2 waves of 64)
        # Wave 1: 32 Long-Out (+0.35m) + 32 Long-Out (+0.85m)
        # Wave 2: 32 Wide-Out (+0.45m) + 32 Into-Net
        w1_labels = ["long_out_35cm"] * 32 + ["long_out_85cm"] * 32
        w1_start = torch.tensor([[3.5, float(r4.uniform(-1.0, 1.0)), 2.05] for _ in range(64)], device=dev)
        w1_target = torch.tensor(
            [[-7.05, float(r4.uniform(-1.6, 1.6))] for _ in range(32)]
            + [[-7.55, float(r4.uniform(-1.6, 1.6))] for _ in range(32)],
            device=dev,
        )
        w1_tf = torch.full((64,), 1.48, device=dev)
        w1_s, w1_v, w1_dec = solve_verified_feed(w1_start, w1_target, w1_tf, mode="oob")

        w2_labels = ["wide_out_45cm"] * 32 + ["into_net"] * 32
        w2_start_a = torch.tensor([[3.0, float(r4.uniform(-0.8, 0.8)), 2.0] for _ in range(32)], device=dev)
        w2_target_a = torch.tensor(
            [[float(r4.uniform(-5.2, -2.4)), (3.04 if i % 2 == 0 else -3.04)] for i in range(32)],
            device=dev,
        )
        w2_sa, w2_va, w2_deca = solve_verified_feed(w2_start_a, w2_target_a, torch.full((32,), 1.25, device=dev), mode="oob")

        w2_start_b = torch.tensor([[2.8, float(r4.uniform(-1.2, 1.2)), 1.55] for _ in range(32)], device=dev)
        w2_target_b = torch.tensor([[0.0, float(r4.uniform(-1.4, 1.4))] for _ in range(32)], device=dev)
        w2_net_z = torch.tensor([float(r4.uniform(0.85, 1.30)) for _ in range(32)], device=dev)
        w2_sb, w2_vb, w2_decb = solve_verified_feed(
            w2_start_b, w2_target_b, torch.full((32,), 0.45, device=dev), mode="net", net_z_target=w2_net_z
        )
        w2_s = torch.cat((w2_sa, w2_sb), dim=0)
        w2_v = torch.cat((w2_va, w2_vb), dim=0)

        def eval_letgo(policy) -> dict[str, dict]:
            r0_x = torch.full((n_courts,), -3.35, device=dev)
            r0_y = torch.zeros(n_courts, device=dev)
            r0_yaw = torch.zeros(n_courts, device=dev)
            r1_x = torch.full((n_courts,), 4.5, device=dev)
            r1_y = torch.zeros(n_courts, device=dev)
            r1_yaw = torch.full((n_courts,), math.pi, device=dev)
            rows1 = run_receive_wave(policy, r0_x, r0_y, r0_yaw, r1_x, r1_y, r1_yaw, w1_s, w1_v, max_steps=140)
            rows2 = run_receive_wave(policy, r0_x, r0_y, r0_yaw, r1_x, r1_y, r1_yaw, w2_s, w2_v, max_steps=140)
            grouped: dict[str, list[dict]] = defaultdict(list)
            for lbl, row in zip(w1_labels, rows1):
                grouped[lbl].append(row)
            for lbl, row in zip(w2_labels, rows2):
                grouped[lbl].append(row)
            out = {}
            for lbl, rs in grouped.items():
                n = len(rs)
                let_go = sum(not r["contact"] for r in rs)
                hit_and_err = sum(r["contact"] and not r["clean_legal"] for r in rs)
                out[lbl] = {
                    "n": n,
                    "feed_verified_oob_or_net_rate": round(
                        sum(r["in_will_out"] or r["in_will_net"] for r in rs) / n, 4
                    ),
                    "correct_let_go_rate": round(let_go / n, 4),
                    "unnecessary_hit_rate": round((n - let_go) / n, 4),
                    "self_destruct_rate": round(hit_and_err / n, 4),
                    "fall_rate": round(sum(r["fell"] for r in rs) / n, 4),
                }
            return out

        m4_v8 = eval_letgo(p_v8)
        m4_v2 = {} if args_cli.skip_v2_ref else eval_letgo(p_v2)
        print(
            f"[Module 4 done in {time.perf_counter()-t_m:.1f}s] Let-Go IQ — "
            f"V8: " + ", ".join(f"{k}={v['correct_let_go_rate']*100:.0f}%(fall={v['fall_rate']*100:.0f}%)" for k, v in m4_v8.items()),
            flush=True,
        )

        # =====================================================================
        # MODULE 5: TACTICAL OPPONENT-POSITION SENSITIVITY PROBE (V8 vs V2)
        # =====================================================================
        print("\n=== MODULE 5: Controlled Opponent-Position Sensitivity Probe (V8 vs V2 ref) ===", flush=True)
        t_m = time.perf_counter()

        # 32 identical easy mid-court balls, repeated under 4 extreme opponent camps (128 trials = 2 waves)
        r5 = np.random.default_rng(args_cli.seed + 501)
        base_starts = [[2.5, float(r5.uniform(-0.4, 0.4)), 2.05] for _ in range(32)]
        base_targets = [[float(r5.uniform(-3.65, -2.95)), float(r5.uniform(-0.45, 0.45))] for _ in range(32)]
        base_tfs = [float(r5.uniform(1.05, 1.18)) for _ in range(32)]
        bs_t = torch.tensor(base_starts, dtype=torch.float32, device=dev)
        bt_t = torch.tensor(base_targets, dtype=torch.float32, device=dev)
        bf_t = torch.tensor(base_tfs, dtype=torch.float32, device=dev)
        bs_v, bv_v, _ = solve_verified_feed(bs_t, bt_t, bf_t, mode="legal")

        opp_camps = [
            ("opp_at_BH_y_neg2", 3.6, -2.0),  # opponent on their right / our y<0 (FH side)
            ("opp_at_FH_y_pos2", 3.6, +2.0),  # opponent on our y>0 (BH side)
            ("opp_at_tight_net", 1.25, 0.0),  # opponent camped right at net -> ideal return is DEEP (+x)
            ("opp_at_deep_base", 5.80, 0.0),  # opponent camped at deep baseline -> ideal return is SHORT (+x small)
        ]

        def eval_tactical_probe(policy) -> dict:
            camp_rows: dict[str, list[dict]] = {}
            for pair_idx in (0, 2):
                c_a, c_b = opp_camps[pair_idx], opp_camps[pair_idx + 1]
                s_64 = torch.cat((bs_v, bs_v), dim=0)
                v_64 = torch.cat((bv_v, bv_v), dim=0)
                r0_x = torch.full((64,), -3.35, device=dev)
                r0_y = torch.zeros(64, device=dev)
                r0_yaw = torch.zeros(64, device=dev)
                r1_x = torch.cat((torch.full((32,), c_a[1], device=dev), torch.full((32,), c_b[1], device=dev)))
                r1_y = torch.cat((torch.full((32,), c_a[2], device=dev), torch.full((32,), c_b[2], device=dev)))
                r1_yaw = torch.full((64,), math.pi, device=dev)
                rows = run_receive_wave(policy, r0_x, r0_y, r0_yaw, r1_x, r1_y, r1_yaw, s_64, v_64, max_steps=130)
                camp_rows[c_a[0]] = rows[:32]
                camp_rows[c_b[0]] = rows[32:]

            summary = {}
            for name, ox, oy in opp_camps:
                rs = camp_rows[name]
                cl = [r for r in rs if r["clean_legal"] and r["out_land_xy"] is not None]
                lxs = [r["out_land_xy"][0] for r in cl]
                lys = [r["out_land_xy"][1] for r in cl]
                d_open = [math.hypot(r["out_land_xy"][0] - ox, r["out_land_xy"][1] - oy) for r in cl]
                summary[name] = {
                    "opp_xy": [ox, oy],
                    "n_clean": len(cl),
                    "clean_rate": round(len(cl) / 32, 4),
                    "land_x_mean": round(float(np.mean(lxs)), 3) if lxs else None,
                    "land_x_std": round(float(np.std(lxs)), 3) if lxs else None,
                    "land_y_mean": round(float(np.mean(lys)), 3) if lys else None,
                    "land_y_std": round(float(np.std(lys)), 3) if lys else None,
                    "d_open_mean": round(float(np.mean(d_open)), 3) if d_open else None,
                    "hit1_interfere": sum(r["hit1_before_0"] for r in rs),
                }
            # Paired lateral & depth adaptation deltas
            lat_a = summary["opp_at_BH_y_neg2"]["land_y_mean"]
            lat_b = summary["opp_at_FH_y_pos2"]["land_y_mean"]
            dep_net = summary["opp_at_tight_net"]["land_x_mean"]
            dep_base = summary["opp_at_deep_base"]["land_x_mean"]
            summary["adaptation_deltas"] = {
                # Positive means policy shifts return AWAY from opponent laterally (hits +y when opp is at -2, -y when opp is at +2)
                "lateral_away_shift_m": round(lat_a - lat_b, 3) if (lat_a is not None and lat_b is not None) else None,
                # Positive means policy hits DEEPER when opp is at net vs when opp is at deep baseline
                "depth_away_shift_m": round(dep_net - dep_base, 3) if (dep_net is not None and dep_base is not None) else None,
            }
            return summary

        m5_v8 = eval_tactical_probe(p_v8)
        m5_v2 = {} if args_cli.skip_v2_ref else eval_tactical_probe(p_v2)
        print(
            f"[Module 5 done in {time.perf_counter()-t_m:.1f}s] Tactical shift — "
            f"V8: lat_away={m5_v8['adaptation_deltas']['lateral_away_shift_m']}m, dep_away={m5_v8['adaptation_deltas']['depth_away_shift_m']}m "
            f"(clean={m5_v8['opp_at_BH_y_neg2']['clean_rate']*100:.0f}%/{m5_v8['opp_at_FH_y_pos2']['clean_rate']*100:.0f}%/{m5_v8['opp_at_tight_net']['clean_rate']*100:.0f}%/{m5_v8['opp_at_deep_base']['clean_rate']*100:.0f}%)",
            flush=True,
        )

        # =====================================================================
        # MODULE 6: FULL-RALLY PAIRED LADDER + 100%-ACCOUNTED LOSS AUTOPSY
        # =====================================================================
        m6_matches = {}
        m6_aggregate_autopsy = {}
        if not args_cli.skip_m6:
            print("\n=== MODULE 6: Full-Rally Paired Multi-Opponent Ladder & Autopsy ===", flush=True)
        t_m = time.perf_counter()

        def run_paired_match(
            name: str,
            opp_policy: torch.jit.ScriptModule,
            opp_spawn: dict,
            *,
            mask_v8_opp_obs: bool = False,
            seed_offset: int = 0,
            record_audit: bool = False,
        ) -> dict:
            # 64 paired rallies = 32 base configs x 2 swapped sides
            half = n_courts // 2
            gen = torch.Generator(device=dev).manual_seed(args_cli.seed + 600 + seed_offset)

            # Sample 32 canonical V8 spawns & 32 canonical Opp spawns + 32 initial_hitter roles (0=V8 serves, 1=Opp serves)
            v8_x = V8_SPAWN["x"][0] + (V8_SPAWN["x"][1] - V8_SPAWN["x"][0]) * torch.rand(half, device=dev, generator=gen)
            v8_y = V8_SPAWN["y"][0] + (V8_SPAWN["y"][1] - V8_SPAWN["y"][0]) * torch.rand(half, device=dev, generator=gen)
            v8_yaw = V8_SPAWN["yaw"][0] + (V8_SPAWN["yaw"][1] - V8_SPAWN["yaw"][0]) * torch.rand(half, device=dev, generator=gen)

            op_x = opp_spawn["x"][0] + (opp_spawn["x"][1] - opp_spawn["x"][0]) * torch.rand(half, device=dev, generator=gen)
            op_y = opp_spawn["y"][0] + (opp_spawn["y"][1] - opp_spawn["y"][0]) * torch.rand(half, device=dev, generator=gen)
            op_yaw = opp_spawn["yaw"][0] + (opp_spawn["yaw"][1] - opp_spawn["yaw"][0]) * torch.rand(half, device=dev, generator=gen)

            # Balanced 16 V8-serves + 16 Opp-serves in first 32, identically mirrored in second 32
            v8_serves_32 = torch.arange(half, device=dev) % 2 == 0

            # First 32 courts: V8 on side 0 (x<0), Opp on side 1 (x>0)
            # Second 32 courts: Opp on side 0 (x<0), V8 on side 1 (x>0) — exact 180-deg paired swap!
            v8_side = torch.cat((torch.zeros(half, dtype=torch.long, device=dev), torch.ones(half, dtype=torch.long, device=dev)))
            opp_side = 1 - v8_side

            r0_x = torch.cat((v8_x, op_x))
            r0_y = torch.cat((v8_y, op_y))
            r0_yaw = torch.cat((v8_yaw, op_yaw))
            r1_x = torch.cat((-op_x, -v8_x))
            r1_y = torch.cat((-op_y, -v8_y))
            r1_yaw = torch.cat((op_yaw + math.pi, v8_yaw + math.pi))

            init_hitter = torch.cat(
                (
                    torch.where(v8_serves_32, 0, 1),
                    torch.where(v8_serves_32, 1, 0),
                )
            )
            sh_sign = torch.where(init_hitter == 0, 1.0, -1.0)
            sh_pos = torch.stack(
                (
                    torch.full((n_courts,), SERVE_RELEASE_LOCAL[0], device=dev) * sh_sign,
                    torch.zeros(n_courts, device=dev),
                    torch.full((n_courts,), SERVE_RELEASE_LOCAL[2], device=dev),
                ),
                dim=-1,
            )
            sh_vel = torch.zeros((n_courts, 3), device=dev)

            base._reset_idx(all_courts)
            set_robot_pose(0, all_courts, r0_x, r0_y, r0_yaw)
            set_robot_pose(1, all_courts, r1_x, r1_y, r1_yaw)
            set_shuttle(all_courts, sh_pos, sh_vel)
            base.scene.write_data_to_sim()
            base.sim.forward()
            base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.initial_hitter.copy_(init_hitter)
            base.last_hitter.fill_(-1)
            base.next_hitter.copy_(init_hitter)
            base.hit_count.zero_()

            rst = torch.ones(n_courts, dtype=torch.bool, device=dev)
            done = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            fell_v8 = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            fell_opp = torch.zeros(n_courts, dtype=torch.bool, device=dev)

            # Per-court incoming-shot telemetry (updated every time opponent hits)
            inc_active = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            inc_v_req = torch.zeros(n_courts, device=dev)
            inc_dist = torch.zeros(n_courts, device=dev)
            inc_int_xy = torch.zeros((n_courts, 2), device=dev)
            inc_will_out = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            inc_min_racket = torch.full((n_courts,), 99.0, device=dev)
            inc_is_serve = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            inc_oob_chased_count = 0
            inc_oob_total_count = 0

            # Per-court V8 last-hit telemetry
            v8_last_hit_y = torch.zeros(n_courts, device=dev)
            v8_last_hit_x = torch.zeros(n_courts, device=dev)
            v8_last_hit_z = torch.zeros(n_courts, device=dev)
            v8_d_opens: list[float] = []
            v8_speeds: list[float] = []
            v8_net_clrs: list[float] = []
            v8_land_xs: list[float] = []
            v8_land_ys: list[float] = []
            v8_shot_count = 0
            v8_clean_count = 0

            # Terminal snapshots per court
            final_records: list[dict | None] = [None] * n_courts
            if record_audit:
                audit_v8.reset_stream()

            for step in range(1, 1251):
                if bool(done.all()):
                    break
                raw0 = extractor.build_raw_115(0, rst)
                raw1 = extractor.build_raw_115(1, rst)
                raw_both = torch.stack((raw0, raw1), dim=1)
                v8_raw = raw_both[all_courts, v8_side].clone()
                opp_raw = raw_both[all_courts, opp_side]
                if mask_v8_opp_obs:
                    # Zero out 13-D opponent features [95:108]
                    v8_raw[:, 95:108] = 0.0

                with torch.inference_mode():
                    a_v8 = p_v8(v8_raw).to(dev)
                    a_opp = opp_policy(opp_raw).to(dev)
                if record_audit:
                    audit_v8.record(v8_raw, a_v8, ~done)

                act_both = torch.empty((n_courts, 2, 23), device=dev)
                act_both[all_courts, v8_side] = a_v8
                act_both[all_courts, opp_side] = a_opp
                _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))
                rst.zero_()

                alive = ~done
                f0 = check_fell(0)
                f1 = check_fell(1)
                fell_v8 |= torch.where(v8_side == 0, f0, f1) & alive
                fell_opp |= torch.where(opp_side == 0, f0, f1) & alive

                # Track min racket-ball dist while incoming ball is approaching V8
                if bool((alive & inc_active).any()):
                    sw0 = base._robots[0].data.body_link_pos_w[:, sweet_id0]
                    sw1 = base._robots[1].data.body_link_pos_w[:, sweet_id1]
                    sw_v8 = torch.where((v8_side == 0).unsqueeze(-1), sw0, sw1)
                    d_rb = (sw_v8 - base._shuttle.data.root_pos_w).norm(dim=-1)
                    inc_min_racket = torch.where(alive & inc_active, torch.minimum(inc_min_racket, d_rb), inc_min_racket)

                # Opponent just hit -> record incoming shot geometry in V8 canonical frame
                opp_jh = base.just_hit[all_courts, opp_side] & alive
                if bool(opp_jh.any()):
                    ids = opp_jh.nonzero(as_tuple=False).squeeze(-1)
                    sh_p = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sh_v = base._shuttle.data.root_lin_vel_w[ids].clone()
                    sg = torch.where(v8_side[ids] == 0, 1.0, -1.0).unsqueeze(-1)
                    sh_p[:, :2] *= sg
                    sh_v[:, :2] *= sg
                    ixy, it, _ = predict_intercept_at_z(sh_p, sh_v, z_ref=1.05)
                    dec = solve_shuttle_decision(sh_p, sh_v, dt=0.005, max_steps=800)

                    w0 = base._robots[0].data.body_link_pos_w[ids, waist_id0, :2] - origins[ids, :2]
                    w1 = base._robots[1].data.body_link_pos_w[ids, waist_id1, :2] - origins[ids, :2]
                    v8_w = torch.where((v8_side[ids] == 0).unsqueeze(-1), w0, w1) * sg
                    d_i = (ixy - v8_w).norm(dim=-1)
                    vr_i = d_i / it.clamp_min(0.15)

                    inc_active[ids] = True
                    inc_v_req[ids] = vr_i
                    inc_dist[ids] = d_i
                    inc_int_xy[ids] = ixy
                    inc_will_out[ids] = dec["will_out_fault"] & (~dec["will_net_fault"])
                    inc_min_racket[ids] = 99.0
                    is_srv = (base.initial_hitter[ids] == opp_side[ids]) & (base.hit_count[ids, opp_side[ids]] == 1) & (base.hit_count[ids, v8_side[ids]] == 0)
                    inc_is_serve[ids] = is_srv
                    inc_oob_total_count += int(inc_will_out[ids].sum().item())

                # V8 just hit -> record outgoing shot quality & tactical d_open
                v8_jh = base.just_hit[all_courts, v8_side] & alive
                if bool(v8_jh.any()):
                    ids = v8_jh.nonzero(as_tuple=False).squeeze(-1)
                    chased_oob = inc_active[ids] & inc_will_out[ids]
                    inc_oob_chased_count += int(chased_oob.sum().item())
                    inc_active[ids] = False

                    sh_p = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sh_v = base._shuttle.data.root_lin_vel_w[ids].clone()
                    sg = torch.where(v8_side[ids] == 0, 1.0, -1.0).unsqueeze(-1)
                    sh_p[:, :2] *= sg
                    sh_v[:, :2] *= sg
                    _, q = outgoing_shot_quality_reward(sh_p, sh_v)

                    # Opponent canonical xy
                    op0 = base._robots[0].data.body_link_pos_w[ids, waist_id0, :2] - origins[ids, :2]
                    op1 = base._robots[1].data.body_link_pos_w[ids, waist_id1, :2] - origins[ids, :2]
                    opp_w = torch.where((opp_side[ids] == 0).unsqueeze(-1), op0, op1) * sg

                    v8_last_hit_x[ids] = sh_p[:, 0]
                    v8_last_hit_y[ids] = sh_p[:, 1]
                    v8_last_hit_z[ids] = sh_p[:, 2]

                    opening = (base.initial_hitter[ids] == v8_side[ids]) & (base.hit_count[ids, v8_side[ids]] == 1) & (base.hit_count[ids, opp_side[ids]] == 0)
                    cl = q["clean_legal"] & q["landed"]
                    for li, cid_t in enumerate(ids):
                        v8_shot_count += 1
                        if bool(cl[li].item()):
                            v8_clean_count += 1
                            if not bool(opening[li].item()):
                                lx, ly = float(q["land_xy"][li, 0].item()), float(q["land_xy"][li, 1].item())
                                ox, oy = float(opp_w[li, 0].item()), float(opp_w[li, 1].item())
                                v8_d_opens.append(math.hypot(lx - ox, ly - oy))
                                v8_speeds.append(float(sh_v[li].norm().item()))
                                v8_net_clrs.append(float(q["net_clearance"][li].item()))
                                v8_land_xs.append(lx)
                                v8_land_ys.append(ly)

                newly_done = alive & (base.rally_resolved | terminated | truncated)
                if bool(newly_done.any()):
                    ids = newly_done.nonzero(as_tuple=False).squeeze(-1)
                    for cid_t in ids:
                        i = int(cid_t.item())
                        v8s = int(v8_side[i].item())
                        opps = 1 - v8s
                        is_tout = (not bool(base.rally_resolved[i].item())) and bool(truncated[i].item())
                        loser = int(base.rally_loser[i].item())
                        v8_won = (not is_tout) and (loser == opps)
                        v8_lost = (not is_tout) and (loser == v8s)
                        hits_v8 = int(base.hit_count[i, v8s].item())
                        hits_opp = int(base.hit_count[i, opps].item())
                        total_hits = hits_v8 + hits_opp
                        shf = bool(base.serve_height_fault[i].item())
                        dhf = bool(base.double_hit_fault[i].item())
                        nf = bool(base.net_fault[i].item())
                        of = bool(base.out_fault[i].item())
                        sl = bool(base.shuttle_landed[i].item())
                        lh = int(base.last_hitter[i].item())
                        ih = int(base.initial_hitter[i].item())
                        onside = bool(
                            own_side_landing_loss(
                                base.shuttle_landed[i : i + 1],
                                base.rally_loser[i : i + 1],
                                base.last_hitter[i : i + 1],
                                torch.tensor([shf or dhf or nf or of], device=dev),
                            ).item()
                        )

                        # 100%-accounted mutually exclusive autopsy for V8 losses
                        cause = "win" if v8_won else ("timeout" if is_tout else "unknown")
                        miss_meta = None
                        err_meta = None
                        if v8_lost:
                            if ih == v8s and hits_opp == 0:
                                if not bool(base.serve_contact[i, v8s].item()):
                                    cause = "serve_miss"
                                elif shf:
                                    cause = "serve_height_fault"
                                elif nf:
                                    cause = "serve_net"
                                elif of:
                                    cause = "serve_out"
                                elif onside:
                                    cause = "serve_own_side"
                                else:
                                    cause = "serve_other_fault"
                            elif ih == opps and hits_v8 == 0 and hits_opp == 1:
                                cause = "receive_serve_miss"
                                miss_meta = {
                                    "v_req": round(float(inc_v_req[i].item()), 3),
                                    "min_dist": round(float(inc_min_racket[i].item()), 3),
                                    "int_xy": [round(float(inc_int_xy[i, 0].item()), 2), round(float(inc_int_xy[i, 1].item()), 2)],
                                }
                            elif lh == v8s or dhf:
                                # V8 touched last and erred
                                is_rcv_srv = (ih == opps) and (hits_v8 == 1) and (hits_opp == 1)
                                prefix = "receive_serve_err" if is_rcv_srv else "rally_own_err"
                                if dhf:
                                    cause = f"{prefix}_double_hit"
                                elif nf:
                                    cause = f"{prefix}_net"
                                elif of:
                                    cause = f"{prefix}_out"
                                elif onside:
                                    cause = f"{prefix}_own_side"
                                else:
                                    cause = f"{prefix}_other"
                                err_meta = {
                                    "side_fh_bh": "FH" if float(v8_last_hit_y[i].item()) < 0 else "BH",
                                    "hit_xy": [round(float(v8_last_hit_x[i].item()), 2), round(float(v8_last_hit_y[i].item()), 2)],
                                    "hit_z": round(float(v8_last_hit_z[i].item()), 2),
                                }
                            else:
                                # Opponent hit landed in bounds untouched by V8
                                vr = float(inc_v_req[i].item())
                                md = float(inc_min_racket[i].item())
                                if vr < 1.8:
                                    cause = "rally_miss_savable_near" if md < 0.35 else "rally_miss_savable_far"
                                elif vr < 2.6:
                                    cause = "rally_miss_stretch"
                                else:
                                    cause = "rally_miss_unreturnable"
                                miss_meta = {
                                    "v_req": round(vr, 3),
                                    "dist": round(float(inc_dist[i].item()), 3),
                                    "min_dist": round(md, 3),
                                    "int_xy": [round(float(inc_int_xy[i, 0].item()), 2), round(float(inc_int_xy[i, 1].item()), 2)],
                                    "side_fh_bh": "FH" if float(inc_int_xy[i, 1].item()) < 0 else "BH",
                                }

                        final_records[i] = {
                            "court": i,
                            "v8_side": v8s,
                            "v8_served": ih == v8s,
                            "v8_won": v8_won,
                            "v8_lost": v8_lost,
                            "timeout": is_tout,
                            "total_hits": total_hits,
                            "v8_fell": bool(fell_v8[i].item()),
                            "opp_fell": bool(fell_opp[i].item()),
                            "cause": cause,
                            "miss_meta": miss_meta,
                            "err_meta": err_meta,
                        }
                    done |= newly_done

            recs = [r for r in final_records if r is not None]
            wins = sum(r["v8_won"] for r in recs)
            losses = sum(r["v8_lost"] for r in recs)
            touts = sum(r["timeout"] for r in recs)
            s0_recs = [r for r in recs if r["v8_side"] == 0]
            s1_recs = [r for r in recs if r["v8_side"] == 1]
            srv_recs = [r for r in recs if r["v8_served"]]
            rcv_recs = [r for r in recs if not r["v8_served"]]
            cause_counts = Counter(r["cause"] for r in recs if r["v8_lost"])
            miss_fh = sum(1 for r in recs if r["miss_meta"] and r["miss_meta"].get("side_fh_bh") == "FH")
            miss_bh = sum(1 for r in recs if r["miss_meta"] and r["miss_meta"].get("side_fh_bh") == "BH")
            err_fh = sum(1 for r in recs if r["err_meta"] and r["err_meta"].get("side_fh_bh") == "FH")
            err_bh = sum(1 for r in recs if r["err_meta"] and r["err_meta"].get("side_fh_bh") == "BH")

            # Paired court-level bootstrap 95% CI on V8 score rate
            pair_scores = []
            for p_i in range(half):
                r_a, r_b = final_records[p_i], final_records[p_i + half]
                sa = 1.0 if r_a["v8_won"] else (0.5 if r_a["timeout"] else 0.0)
                sb = 1.0 if r_b["v8_won"] else (0.5 if r_b["timeout"] else 0.0)
                pair_scores.append(0.5 * (sa + sb))
            ps_arr = np.asarray(pair_scores, dtype=np.float64)
            brng = np.random.default_rng(42)
            boots = ps_arr[brng.integers(0, len(ps_arr), size=(5000, len(ps_arr)))].mean(axis=1)
            ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

            check_physics(f"module6_{name}")
            return {
                "matchup": name,
                "n_rallies": len(recs),
                "v8_wins": wins,
                "v8_losses": losses,
                "timeouts": touts,
                "v8_win_rate": round((wins + 0.5 * touts) / max(1, len(recs)), 4),
                "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                "side0_win_rate": round(sum(r["v8_won"] for r in s0_recs) / max(1, len(s0_recs)), 4),
                "side1_win_rate": round(sum(r["v8_won"] for r in s1_recs) / max(1, len(s1_recs)), 4),
                "serve_win_rate": round(sum(r["v8_won"] for r in srv_recs) / max(1, len(srv_recs)), 4),
                "receive_win_rate": round(sum(r["v8_won"] for r in rcv_recs) / max(1, len(rcv_recs)), 4),
                "hits": _stats([r["total_hits"] for r in recs]),
                "rallies_ge_10_hits": sum(1 for r in recs if r["total_hits"] >= 10),
                "rallies_ge_20_hits": sum(1 for r in recs if r["total_hits"] >= 20),
                "v8_fall_rate": round(sum(r["v8_fell"] for r in recs) / max(1, len(recs)), 4),
                "opp_fall_rate": round(sum(r["opp_fell"] for r in recs) / max(1, len(recs)), 4),
                "v8_shot_clean_rate": round(v8_clean_count / max(1, v8_shot_count), 4),
                "v8_rally_d_open_mean": round(float(np.mean(v8_d_opens)), 3) if v8_d_opens else 0.0,
                "v8_rally_speed_mean": round(float(np.mean(v8_speeds)), 3) if v8_speeds else 0.0,
                "v8_rally_net_clr_mean": round(float(np.mean(v8_net_clrs)), 3) if v8_net_clrs else 0.0,
                "v8_land_x": _stats(v8_land_xs),
                "v8_land_y": _stats(v8_land_ys),
                "opp_oob_chased": f"{inc_oob_chased_count}/{inc_oob_total_count}",
                "loss_autopsy_counts": dict(cause_counts),
                "loss_autopsy_side_split": {
                    "miss_FH": miss_fh,
                    "miss_BH": miss_bh,
                    "err_FH": err_fh,
                    "err_BH": err_bh,
                },
                "loss_with_fall_count": sum(1 for r in recs if r["v8_lost"] and r["v8_fell"]),
            }

        if not args_cli.skip_m6:
            match_plan = [
                ("v8_vs_v8_self", p_v8_opp, V8_SPAWN, False, 1, True),
                ("v8_vs_v2", p_v2, STD_SPAWN, False, 2, True),
                ("v8_vs_v6", p_v6, STD_SPAWN, False, 3, False),
                ("v8_vs_v7", p_v7, STD_SPAWN, False, 4, True),
                ("v8_vs_1560", p_1560, V8_SPAWN, False, 5, False),
                ("v8_masked_opp_vs_v8", p_v8_opp, V8_SPAWN, True, 1, False),
            ]
            for m_name, m_opp, m_spawn, m_mask, m_off, m_aud in match_plan:
                res_m = run_paired_match(
                    m_name, m_opp, m_spawn, mask_v8_opp_obs=m_mask, seed_offset=m_off, record_audit=m_aud
                )
                m6_matches[m_name] = res_m
                print(
                    f"  [{m_name}] V8 {res_m['v8_wins']}-{res_m['v8_losses']} (tout {res_m['timeouts']}) "
                    f"= {res_m['v8_win_rate']*100:.1f}% CI95={res_m['ci95']} | "
                    f"s0={res_m['side0_win_rate']*100:.0f}% s1={res_m['side1_win_rate']*100:.0f}% | "
                    f"srv={res_m['serve_win_rate']*100:.0f}% rcv={res_m['receive_win_rate']*100:.0f}% | "
                    f"hits={res_m['hits']['mean']:.2f} (max {res_m['hits']['max']:.0f}) fall={res_m['v8_fall_rate']*100:.1f}%",
                    flush=True,
                )

            agg_causes: Counter = Counter()
            agg_losses = 0
            agg_fall_losses = 0
            agg_miss_fh = agg_miss_bh = agg_err_fh = agg_err_bh = 0
            for mk in ("v8_vs_v8_self", "v8_vs_v2", "v8_vs_v6", "v8_vs_v7", "v8_vs_1560"):
                rm = m6_matches[mk]
                agg_losses += rm["v8_losses"]
                agg_fall_losses += rm["loss_with_fall_count"]
                for ck, cv in rm["loss_autopsy_counts"].items():
                    agg_causes[ck] += cv
                sp = rm["loss_autopsy_side_split"]
                agg_miss_fh += sp["miss_FH"]
                agg_miss_bh += sp["miss_BH"]
                agg_err_fh += sp["err_FH"]
                agg_err_bh += sp["err_BH"]

            m6_aggregate_autopsy = {
                "total_rallies": 320,
                "total_v8_losses": agg_losses,
                "losses_with_v8_fall": agg_fall_losses,
                "causes_count": dict(agg_causes.most_common()),
                "causes_pct": {k: round(100.0 * v / max(1, agg_losses), 2) for k, v in agg_causes.most_common()},
                "fh_vs_bh_losses": {
                    "miss_FH": agg_miss_fh,
                    "miss_BH": agg_miss_bh,
                    "err_FH": agg_err_fh,
                    "err_BH": agg_err_bh,
                },
            }
            print(f"[Module 6 done in {time.perf_counter()-t_m:.1f}s] Aggregated 320-rally loss autopsy: {m6_aggregate_autopsy['causes_pct']}", flush=True)

        # =====================================================================
        # MODULE 7: INTERNAL FEATURE SATURATION & BIOMECHANICS SUMMARY
        # =====================================================================
        m7_audit = audit_v8.summary()
        total_wall = round(time.perf_counter() - t_all, 1)

        report = {
            "meta": {
                "benchmark": "v8_clinical_checkup_v1",
                "seed": int(args_cli.seed),
                "num_courts": n_courts,
                "wall_seconds": total_wall,
                "kit_log": str(kit_log),
                "physx_errors": 0,
                "v8_pt": args_cli.v8_pt,
                "v2_pt": args_cli.v2_pt,
                "v6_pt": args_cli.v6_pt,
                "v7_pt": args_cli.v7_pt,
                "p1560_pt": args_cli.p1560_pt,
            },
            "module1_serve": {
                "official_cfg_box": m1_cfg_summary,
                "official_cfg_side0": m1_cfg_s0,
                "official_cfg_side1": m1_cfg_s1,
                "spatial_grid_6x6": m1_grid_summary,
                "yaw_sweep_golden_xy": m1_yaw_summary,
            },
            "module2_receive": {
                "zones_15_v8": m2_zones_v8,
                "zones_15_v2_ref": m2_zones_v2,
                "archetypes_8_v8": m2_arch_v8,
                "archetypes_8_v2_ref": m2_arch_v2,
                "speed_envelope_v8": m2_envelope_v8,
            },
            "module3_2shot_recovery": m3_results,
            "module4_letgo_iq": {
                "v8": m4_v8,
                "v2_ref": m4_v2,
            },
            "module5_tactical_awareness": {
                "v8": m5_v8,
                "v2_ref": m5_v2,
            },
            "module6_full_rally_autopsy": {
                "matches": m6_matches,
                "aggregate_320_autopsy": m6_aggregate_autopsy,
            },
            "module7_internal_biomechanics": m7_audit,
        }

        out_json = out_dir / args_cli.out_json_name
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[Checkup COMPLETE in {total_wall:.1f}s] Saved to {out_json}", flush=True)
    finally:
        raw_env.close()
        log_reader.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
