"""BadmintonLab Clinical Benchmark v1.0 — Permanent Multi-Model Fundamentals + Combat Suite.

Standardized, deterministic, zero-OOM 128-court 1 ms PhysX benchmark designed to:
  1. Track longitudinal fundamentals vs combat strength across historical generations (V2 -> V8 -> L1560),
     pinpointing exact degradation inflection points;
  2. Serve as the permanent 2-minute regression gate for every future candidate model (V9+).

Supports BOTH exported 115-D TorchScript ``policy.pt`` files AND raw ``V3EndToEndGRUCore`` training
checkpoints (``student_state_dict``) via ``--models NAME=PATH[:spawn]``.

Dimensions (8 fixed GPU waves per model, ~2 min/model at 128 courts on an 8 GB GPU):
  D1. Serve Suite            (32 V8-cfg + 32 Std-cfg + 64 Wide-grid)
  D2. 15-Zone Court Coverage (Warm 20-step GRU, 15 zones x 8 = 120)
  D3. 8 Shot Archetypes      (Warm 20-step GRU, 8 archetypes x 16 = 128)
  D4. GRU Stability Index    (Cold GRU vs Warm GRU on identical 4 zones x 32 = 128)
  D5. 2-Shot Recovery        (Warm GRU, 64 wideFH->wideBH + 64 wideBH->wideFH)
  D6. Let-Go IQ & Back-Fall  (Warm GRU, 96 long-out + 16 wide-out + 16 into-net)
  D7. Tactical & Opp-OOD     (Warm GRU, 32 identical mid balls x 4 extreme opp camps)
  D8. Live Combat Matches    (64 paired side-swapped rallies vs V2 + 64 vs V8 simultaneously!)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from isaaclab.app import AppLauncher

REPO = Path("/home/hw/badminton/BadmintonLab-Game")

DEFAULT_LINEAGE: list[tuple[str, str, str]] = [
    ("V2_teacher", str(REPO / "outputs/submissions/ready_to_submit/v2_be2e_v2_iter175_50hz/policy.pt"), "std"),
    ("V3_DAgger224", str(REPO / "outputs/export_v3/v3_dagger_e2e/policy.pt"), "std"),
    ("V3_iter119", str(REPO / "outputs/submissions/ready_to_submit/v3_be2e_v3_pure_gru/policy.pt"), "std"),
    ("V3_iter439", str(REPO / "logs/be2e_v3/v3_fault_rewards_200_w8c3qgqx/model_final.pt"), "std"),
    ("V4_iter799", str(REPO / "outputs/submissions/ready_to_submit/v4_be2e_v3_iter799/policy.pt"), "std"),
    ("V5_iter959", str(REPO / "outputs/submissions/ready_to_submit/v5_be2e_v3_iter959/policy.pt"), "std"),
    ("V6_iter1359", str(REPO / "outputs/submissions/ready_to_submit/v6_be2e_v3_iter1359/policy.pt"), "std"),
    ("V7_iter1519", str(REPO / "outputs/submissions/ready_to_submit/v7_be2e_v3_iter1519/policy.pt"), "std"),
    ("V8_iter1559", str(REPO / "outputs/submissions/ready_to_submit/v8_be2e_v3_iter1559/policy.pt"), "v8"),
    ("L1560_league", str(REPO / "logs/be2e_v3/v8_rally_league/qualification_O0kFkJ/candidate/policy.pt"), "v8"),
]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--num_courts", type=int, default=128)
parser.add_argument("--seed", type=int, default=20261209)
parser.add_argument("--warmup_steps", type=int, default=20)
parser.add_argument("--suite", choices=("lineage", "custom"), default="lineage")
parser.add_argument(
    "--models",
    nargs="*",
    default=[],
    help="Custom list of NAME=PATH or NAME=PATH:v8|std (used when --suite custom or appended).",
)
parser.add_argument(
    "--out_dir",
    default=str(REPO / "outputs/benchmarks/clinical_v1_lineage_20261209"),
)
parser.add_argument(
    "--v2_anchor",
    default=str(REPO / "outputs/submissions/ready_to_submit/v2_be2e_v2_iter175_50hz/policy.pt"),
)
parser.add_argument(
    "--v8_anchor",
    default=str(REPO / "outputs/submissions/ready_to_submit/v8_be2e_v3_iter1559/policy.pt"),
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# Safe 8 GB RTX 4060 Laptop PhysX caps for 128 dual-robot courts (~2.5 GB VRAM)
physx_caps = {
    "gpu_max_rigid_patch_count": 262144,
    "gpu_max_rigid_contact_count": 4194304,
    "gpu_found_lost_pairs_capacity": 262144,
    "gpu_found_lost_aggregate_pairs_capacity": 4194304,
    "gpu_total_aggregate_pairs_capacity": 262144,
    "gpu_collision_stack_size": 16777216,
    "gpu_heap_capacity": 16777216,
}
supplied = {arg.partition("=")[0].lstrip("+") for arg in hydra_args}
for field, val in physx_caps.items():
    key = f"env.sim.physx.{field}"
    if key not in supplied:
        hydra_args.append(f"{key}={val}")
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
from badmintonlab_game.be2e_v3.e2e_gru_policy import (  # noqa: E402
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    V3EndToEndGRUCore,
    V3EndToEndGRUPolicyExport,
)
from badmintonlab_game.be2e_v3.rewards import outgoing_shot_quality_reward, own_side_landing_loss  # noqa: E402
from badmintonlab_game.be2e_v3.v2_teacher_gpu import CourtRawObsExtractor  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SPAWN_BOXES = {
    "v8": {"x": (-2.74, -2.66), "y": (0.54, 0.62), "yaw": (-0.03, 0.03)},
    "std": {"x": (-2.90, -2.65), "y": (0.45, 0.70), "yaw": (-0.08, 0.08)},
}


def load_policy_universal(path_str: str, device: torch.device) -> torch.nn.Module:
    """Load either an exported TorchScript policy.pt OR a raw V3EndToEndGRUCore checkpoint."""
    path = Path(path_str).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    try:
        mod = torch.jit.load(str(path), map_location=device).eval()
        return mod
    except Exception:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        sd = payload["student_state_dict"] if isinstance(payload, dict) and "student_state_dict" in payload else payload
        hdim = int(payload.get("hidden_dim", 256)) if isinstance(payload, dict) else 256
        core = V3EndToEndGRUCore(feat_dim=E2E_FEAT_DIM, hidden_dim=hdim, action_dim=E2E_ACTION_DIM)
        core.load_state_dict(sd, strict=True)
        core.eval()
        # Wrap in the exact deployment graph (zero-RK4 stateful GRU wrapper)
        return V3EndToEndGRUPolicyExport(core).to(device).eval()


def predict_intercept_at_z(
    pos: torch.Tensor, vel: torch.Tensor, z_ref: float = 1.05, dt: float = 0.005, max_steps: int = 800
) -> tuple[torch.Tensor, torch.Tensor]:
    n = pos.shape[0]
    dev = pos.device
    p, v = pos.clone(), vel.clone()
    found = torch.zeros(n, dtype=torch.bool, device=dev)
    hit_xy = p[:, :2].clone()
    hit_t = torch.zeros(n, device=dev)
    landed = p[:, 2] <= BS.LANDING_Z
    land_xy = p[:, :2].clone()
    land_t = torch.zeros(n, device=dev)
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
            hit_xy = torch.where(cross.unsqueeze(-1), p[:, :2] + f.unsqueeze(-1) * (p_new[:, :2] - p[:, :2]), hit_xy)
            hit_t = torch.where(cross, t_now + f * dt, hit_t)
            found |= cross
        hit_g = live & (p_new[:, 2] <= BS.LANDING_Z)
        if bool(hit_g.any()):
            dz = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
            f = ((p[:, 2] - BS.LANDING_Z) / dz).clamp(0.0, 1.0)
            land_xy = torch.where(hit_g.unsqueeze(-1), p[:, :2] + f.unsqueeze(-1) * (p_new[:, :2] - p[:, :2]), land_xy)
            land_t = torch.where(hit_g, t_now + f * dt, land_t)
            landed |= hit_g
        p = torch.where(live.unsqueeze(-1), p_new, p)
        v = torch.where(live.unsqueeze(-1), v_new, v)
        t_now += dt
    return torch.where(found.unsqueeze(-1), hit_xy, land_xy), torch.where(found, hit_t, land_t.clamp_min(0.05))


def solve_verified_feed(
    start: torch.Tensor,
    target_xy: torch.Tensor,
    flight_time: torch.Tensor,
    *,
    mode: str = "legal",
    net_z_target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = start.device
    s, tf = start.clone(), flight_time.clone()
    if mode == "net":
        n = s.shape[0]
        t3 = torch.stack(
            (torch.zeros(n, device=dev), target_xy[:, 1], net_z_target if net_z_target is not None else torch.full((n,), 1.10, device=dev)),
            dim=-1,
        )
        vel, _ = solve_launch(s, t3, tf, iters=6, dt=0.01)
        return s, vel

    t3 = torch.cat((target_xy, torch.full((s.shape[0], 1), BS.LANDING_Z, device=dev)), dim=-1)
    vel, _ = solve_launch(s, t3, tf, iters=6, dt=0.01)
    dec = solve_shuttle_decision(s, vel, dt=0.005, max_steps=800)
    for _ in range(8):
        err = (dec["land_xy"] - target_xy).norm(dim=-1)
        if mode == "legal":
            ok = (~dec["will_net_fault"]) & (~dec["will_out_fault"]) & dec["landed"] & (err < 0.25)
        else:
            ok = (~dec["will_net_fault"]) & dec["will_out_fault"] & dec["landed"] & (err < 0.30)
        if bool(ok.all()):
            break
        bad = ~ok
        s[bad, 2] = (s[bad, 2] + 0.16).clamp(max=2.85)
        tf[bad] += 0.08
        vel[bad], _ = solve_launch(s[bad], t3[bad], tf[bad], iters=6, dt=0.01)
        dec = solve_shuttle_decision(s, vel, dt=0.005, max_steps=800)
    return s, vel


def write_markdown_scorecard(results: dict, md_path: Path) -> None:
    models = results["models"]
    lines = [
        "# BadmintonLab Clinical Benchmark v1.0 — 多代历史模型横向体检表",
        "",
        f"> 基准版本：`clinical_v1` · 128 球场 1 ms PhysX · Seed `{results['meta']['seed']}` · 预热 `{results['meta']['warmup_steps']}` 帧 · PhysX 错误 `0`",
        "",
        "## 1. 核心退化总览（基础能力 vs 稳定性 vs 实战对抗）",
        "",
        "| 模型 | 发球(cfg/std/wide) | 15区均值(前/中/后) | 高远球 | 正手大角 | 反手大角 | 追身球 | 2拍S1/回位(m)/S2 | GRU冷热差↓ | 后退放长跌倒↓ | 对手OOD接球 | 对V2胜率 | 对V8胜率 | 实战均拍 | 实战失误(正/反) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in models.items():
        d1 = m["d1_serve"]
        d2 = m["d2_zones15"]
        d3 = m["d3_archetypes"]
        d4 = m["d4_gru_stability"]
        d5 = m["d5_2shot_recovery"]
        d6 = m["d6_letgo_backfall"]
        d7 = m["d7_tactical_ood"]
        d8 = m["d8_combat"]
        srv = f"{d1['cfg_legal']*100:.0f}/{d1['std_legal']*100:.0f}/{d1['wide_legal']*100:.0f}%"
        z15 = f"{d2['all_15_clean']*100:.0f}% ({d2['front_clean']*100:.0f}/{d2['mid_clean']*100:.0f}/{d2['back_clean']*100:.0f})"
        clr = f"{d3['4_deep_high_clear']['clean']*100:.0f}%"
        wfh = f"{d3['5_wide_FH_stretch']['clean']*100:.0f}%"
        wbh = f"{d3['6_wide_BH_stretch']['clean']*100:.0f}%"
        jam = f"{d3['7_body_jam']['clean']*100:.0f}%"
        rec = f"{d5['s1_clean']*100:.0f}%/{d5['rec_center_m']:+.2f}/{d5['s2_clean_given_s1']*100:.0f}%"
        gap = f"{d4['mean_abs_gap_pp']:.1f}pp"
        bf = f"{d6['long_out_fall_rate']*100:.0f}%"
        ood = f"{d7['opp_ood_clean_mean']*100:.0f}%"
        wv2 = f"{d8['vs_v2']['win_rate']*100:.1f}%"
        wv8 = f"{d8['vs_v8']['win_rate']*100:.1f}%"
        hits = f"{0.5*(d8['vs_v2']['mean_hits']+d8['vs_v8']['mean_hits']):.2f}"
        ef = d8["vs_v2"]["own_err_fh"] + d8["vs_v8"]["own_err_fh"]
        eb = d8["vs_v2"]["own_err_bh"] + d8["vs_v8"]["own_err_bh"]
        lines.append(
            f"| **{name}** | {srv} | {z15} | {clr} | {wfh} | {wbh} | {jam} | {rec} | {gap} | {bf} | {ood} | {wv2} | {wv8} | {hits} | {ef}/{eb} |"
        )
    lines.append("")
    lines.append("## 2. 综合分趋势（Fundamentals vs Stability vs Combat）")
    lines.append("")
    lines.append("| 模型 | 基础球机总分 (0-100) | 稳定性与球商 (0-100) | 实战对V2胜率 | 实战对V8胜率 | 实战平均 `d_open` (m) | 横向/纵向调动 (m) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, m in models.items():
        sc = m["scores"]
        d7 = m["d7_tactical_ood"]
        d8 = m["d8_combat"]
        dopen = 0.5 * (d8["vs_v2"]["d_open_mean"] + d8["vs_v8"]["d_open_mean"])
        lat = f"{d7['lat_away_shift_m']:+.2f}" if d7["lat_away_shift_m"] is not None else "—"
        dep = f"{d7['dep_away_shift_m']:+.2f}" if d7["dep_away_shift_m"] is not None else "—"
        lines.append(
            f"| **{name}** | **{sc['fundamentals']:.1f}** | **{sc['stability_iq']:.1f}** | {d8['vs_v2']['win_rate']*100:.1f}% | {d8['vs_v8']['win_rate']*100:.1f}% | {dopen:.2f} | {lat} / {dep} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg) -> None:
    t_all = time.perf_counter()
    out_dir = Path(args_cli.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parse model list
    model_specs: list[tuple[str, str, str]] = []
    if args_cli.suite == "lineage":
        model_specs.extend(DEFAULT_LINEAGE)
    for item in args_cli.models:
        name, rest = item.split("=", 1)
        if ":" in rest and rest.rsplit(":", 1)[1] in ("v8", "std"):
            path_s, sp = rest.rsplit(":", 1)
        else:
            path_s, sp = rest, "std"
        model_specs.append((name, path_s, sp))
    if not model_specs:
        raise ValueError("No models specified.")

    n_courts = int(args_cli.num_courts)
    assert n_courts == 128, "Clinical Benchmark v1.0 is calibrated for 128 parallel courts."
    env_cfg.scene.num_envs = n_courts
    env_cfg.episode_length_s = 25.0
    env_cfg.seed = int(args_cli.seed)

    kit_log = Path(carb.settings.get_settings().get("/log/file"))
    log_reader = kit_log.open(encoding="utf-8", errors="replace")

    def check_physics(stage: str) -> None:
        for line in log_reader:
            low = line.lower()
            if ("[error]" in low and ("[omni.physx" in low or "cuda" in low)) or any(
                k in low for k in ("buffer overflow", "out of memory", "illegal memory", "simulation is corrupted", "failed to allocate")
            ):
                raise RuntimeError(f"PhysX/CUDA error during {stage} ({kit_log}): {line.strip()}")

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)
        ext = CourtRawObsExtractor(base)
        all_c = torch.arange(n_courts, dtype=torch.long, device=dev)
        origins = base.scene.env_origins
        q_ready = ordered_joint_tensor(Q_READY_DICT, list(base._robots[0].joint_names)).to(dev)
        z23 = torch.zeros((n_courts, 23), device=dev)
        sweet_id0 = int(base._robots[0].find_bodies("racket_sweet_spot")[0][0])
        sweet_id1 = int(base._robots[1].find_bodies("racket_sweet_spot")[0][0])
        waist_id0 = int(base._robots[0].find_bodies("Waist")[0][0])
        waist_id1 = int(base._robots[1].find_bodies("Waist")[0][0])

        raw_env.reset()
        check_physics("init")

        # Load fixed combat anchors (independent instances!)
        p_v2_anchor = load_policy_universal(args_cli.v2_anchor, dev)
        p_v8_anchor = load_policy_universal(args_cli.v8_anchor, dev)

        def set_r(side: int, ids: torch.Tensor, x: torch.Tensor, y: torch.Tensor, yaw: torch.Tensor) -> None:
            r = base._robots[side]
            k = len(ids)
            rs = r.data.default_root_state[ids].clone()
            rs[:, 0] = origins[ids, 0] + x
            rs[:, 1] = origins[ids, 1] + y
            rs[:, 2] = origins[ids, 2] + READY_ROOT_Z
            rs[:, 3:7] = quat_from_euler_xyz(torch.zeros(k, device=dev), torch.full((k,), READY_PITCH_RAD, device=dev), yaw)
            rs[:, 7:] = 0.0
            r.write_root_state_to_sim(rs, env_ids=ids)
            r.write_joint_state_to_sim(q_ready.unsqueeze(0).expand(k, -1).clone(), torch.zeros((k, 23), device=dev), None, env_ids=ids)

        def set_sh(ids: torch.Tensor, pos: torch.Tensor, vel: torch.Tensor) -> None:
            k = len(ids)
            ss = base._shuttle.data.default_root_state[ids].clone()
            ss[:, 0:3] = origins[ids] + pos
            ss[:, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=dev).unsqueeze(0).expand(k, -1)
            ss[:, 7:10] = vel
            ss[:, 10:13] = 0.0
            base._shuttle.write_root_state_to_sim(ss, env_ids=ids)

        def check_fell(side: int) -> torch.Tensor:
            rd = base._robots[side].data
            h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
            tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
            return (h_rel < 0.45) | (tilt > 1.25)

        def reset_referee_receive() -> None:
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
            base.initial_hitter.fill_(1)
            base.last_hitter.fill_(1)
            base.next_hitter.fill_(0)
            base.hit_count[:, 0] = 0
            base.hit_count[:, 1] = 1

        # =====================================================================
        # PRE-COMPUTE ALL FIXED DETERMINISTIC FEEDS (IDENTICAL ACROSS ALL MODELS)
        # =====================================================================
        print("[Benchmark v1.0] Pre-solving deterministic feeds for 8 standardized waves...", flush=True)
        rng = np.random.default_rng(args_cli.seed)

        # W1: Serve wave (32 V8-cfg + 32 Std-cfg + 64 Wide-grid)
        w1_xs, w1_ys, w1_yaws, w1_sides, w1_tags = [], [], [], [], []
        for idx in range(32):
            w1_xs.append(float(rng.uniform(*SPAWN_BOXES["v8"]["x"])))
            w1_ys.append(float(rng.uniform(*SPAWN_BOXES["v8"]["y"])))
            w1_yaws.append(float(rng.uniform(*SPAWN_BOXES["v8"]["yaw"])))
            w1_sides.append(idx % 2)
            w1_tags.append("cfg")
        for idx in range(32):
            w1_xs.append(float(rng.uniform(*SPAWN_BOXES["std"]["x"])))
            w1_ys.append(float(rng.uniform(*SPAWN_BOXES["std"]["y"])))
            w1_yaws.append(float(rng.uniform(*SPAWN_BOXES["std"]["yaw"])))
            w1_sides.append(idx % 2)
            w1_tags.append("std")
        for idx in range(64):
            w1_xs.append(float(rng.uniform(-3.20, -2.00)))
            w1_ys.append(float(rng.uniform(-0.75, 0.85)))
            w1_yaws.append(float(rng.uniform(-0.25, 0.25)))
            w1_sides.append(idx % 2)
            w1_tags.append("wide")
        w1_xs_t = torch.tensor(w1_xs, dtype=torch.float32, device=dev)
        w1_ys_t = torch.tensor(w1_ys, dtype=torch.float32, device=dev)
        w1_yaws_t = torch.tensor(w1_yaws, dtype=torch.float32, device=dev)
        w1_sides_t = torch.tensor(w1_sides, dtype=torch.long, device=dev)

        # W2: 15-Zone Warm (15 zones x 8 = 120 + 8 extra mid_center = 128)
        depths = [("front", -1.35), ("mid", -3.35), ("back", -5.50)]
        lats = [("wide_BH", 2.05), ("half_BH", 1.05), ("center", 0.00), ("half_FH", -1.05), ("wide_FH", -2.05)]
        w2_labels, w2_s, w2_tg, w2_tf = [], [], [], []
        for dn, dx in depths:
            for ln, ly in lats:
                for _ in range(8):
                    w2_labels.append(f"{dn}_{ln}")
                    w2_s.append([float(rng.uniform(2.6, 3.8)), float(rng.uniform(-1.0, 1.0)), 1.85])
                    w2_tg.append([dx + float(rng.uniform(-0.18, 0.18)), ly + float(rng.uniform(-0.16, 0.16))])
                    w2_tf.append(1.15 if dn != "back" else 1.35)
        for _ in range(8):
            w2_labels.append("_pad")
            w2_s.append([3.0, 0.0, 1.85])
            w2_tg.append([-3.35, 0.0])
            w2_tf.append(1.15)
        w2_sv, w2_vv = solve_verified_feed(
            torch.tensor(w2_s, dtype=torch.float32, device=dev),
            torch.tensor(w2_tg, dtype=torch.float32, device=dev),
            torch.tensor(w2_tf, dtype=torch.float32, device=dev),
            mode="legal",
        )

        # W3: 8 Shot Archetypes x 16 = 128
        w3_labels, w3_s, w3_tg, w3_tf = [], [], [], []
        arch_defs = [
            ("1_tight_net_drop", (1.5, 2.8), (-1.4, 1.4), (1.65, 2.05), (-1.60, -0.95), (-1.55, 1.55), (0.95, 1.15)),
            ("2_fast_flat_drive", (2.0, 3.2), (-1.4, 1.4), (1.80, 2.10), (-4.40, -2.50), (-1.65, 1.65), (0.72, 0.88)),
            ("3_steep_smash", (1.8, 3.0), (-1.2, 1.2), (2.45, 2.75), (-4.60, -2.60), (-1.60, 1.60), (0.62, 0.78)),
            ("4_deep_high_clear", (3.2, 5.2), (-1.6, 1.6), (1.60, 2.10), (-6.25, -5.45), (-1.85, 1.85), (1.38, 1.68)),
            ("5_wide_FH_stretch", (2.2, 4.0), (-1.2, 1.5), (1.75, 2.15), (-4.80, -2.10), (-2.35, -1.85), (1.00, 1.22)),
            ("6_wide_BH_stretch", (2.2, 4.0), (-1.5, 1.2), (1.75, 2.15), (-4.80, -2.10), (1.85, 2.35), (1.00, 1.22)),
            ("7_body_jam", (2.0, 3.2), (-0.8, 0.8), (1.85, 2.25), (-3.65, -3.05), (-0.30, 0.30), (0.75, 0.92)),
            ("8_deep_BH_corner", (2.5, 4.2), (-1.5, 1.0), (1.80, 2.20), (-6.15, -5.30), (1.65, 2.30), (1.18, 1.42)),
        ]
        for aname, sxr, syr, szr, txr, tyr, tfr in arch_defs:
            for _ in range(16):
                w3_labels.append(aname)
                w3_s.append([float(rng.uniform(*sxr)), float(rng.uniform(*syr)), float(rng.uniform(*szr))])
                w3_tg.append([float(rng.uniform(*txr)), float(rng.uniform(*tyr))])
                w3_tf.append(float(rng.uniform(*tfr)))
        w3_sv, w3_vv = solve_verified_feed(
            torch.tensor(w3_s, dtype=torch.float32, device=dev),
            torch.tensor(w3_tg, dtype=torch.float32, device=dev),
            torch.tensor(w3_tf, dtype=torch.float32, device=dev),
            mode="legal",
        )

        # W4: Cold-vs-Warm GRU Stability (exact 4 sensitive zones x 32 = 128, evaluated BOTH Cold and Warm!)
        stab_zones = [
            ("mid_wide_FH", -3.35, -2.05, 1.15),
            ("mid_wide_BH", -3.35, +2.05, 1.15),
            ("mid_center", -3.35, 0.00, 1.15),
            ("back_half_FH", -5.50, -1.05, 1.35),
        ]
        w4_labels, w4_s, w4_tg, w4_tf = [], [], [], []
        for zn, zx, zy, zt in stab_zones:
            for _ in range(32):
                w4_labels.append(zn)
                w4_s.append([3.2, float(rng.uniform(-0.6, 0.6)), 1.85])
                w4_tg.append([zx + float(rng.uniform(-0.15, 0.15)), zy + float(rng.uniform(-0.15, 0.15))])
                w4_tf.append(zt)
        w4_sv, w4_vv = solve_verified_feed(
            torch.tensor(w4_s, dtype=torch.float32, device=dev),
            torch.tensor(w4_tg, dtype=torch.float32, device=dev),
            torch.tensor(w4_tf, dtype=torch.float32, device=dev),
            mode="legal",
        )

        # W5: 2-Shot Recovery (64 wideFH->wideBH + 64 wideBH->wideFH)
        w5_s1 = torch.tensor([[3.0, 0.0, 1.95]] * 128, dtype=torch.float32, device=dev)
        w5_tg1 = torch.tensor(
            [[-3.40 + rng.uniform(-0.18, 0.18), -2.05 + rng.uniform(-0.18, 0.18)] for _ in range(64)]
            + [[-3.40 + rng.uniform(-0.18, 0.18), +2.05 + rng.uniform(-0.18, 0.18)] for _ in range(64)],
            dtype=torch.float32,
            device=dev,
        )
        w5_s1v, w5_v1v = solve_verified_feed(w5_s1, w5_tg1, torch.full((128,), 1.12, device=dev), mode="legal")
        w5_s2 = torch.tensor([[2.8, 0.0, 1.95]] * 128, dtype=torch.float32, device=dev)
        w5_tg2 = torch.tensor(
            [[-3.40 + rng.uniform(-0.18, 0.18), +2.05 + rng.uniform(-0.18, 0.18)] for _ in range(64)]
            + [[-3.40 + rng.uniform(-0.18, 0.18), -2.05 + rng.uniform(-0.18, 0.18)] for _ in range(64)],
            dtype=torch.float32,
            device=dev,
        )
        w5_s2v, w5_v2v = solve_verified_feed(w5_s2, w5_tg2, torch.full((128,), 1.25, device=dev), mode="legal")

        # W6: Let-Go IQ & Back-Retreat Fall (48 long_35 + 48 long_85 + 16 wide_45 + 16 into_net)
        w6_labels = ["long_out_35"] * 48 + ["long_out_85"] * 48 + ["wide_out_45"] * 16 + ["into_net"] * 16
        w6_sa, w6_va = solve_verified_feed(
            torch.tensor([[3.5, float(rng.uniform(-1.0, 1.0)), 2.05] for _ in range(96)], device=dev),
            torch.tensor(
                [[-7.05, float(rng.uniform(-1.5, 1.5))] for _ in range(48)]
                + [[-7.55, float(rng.uniform(-1.5, 1.5))] for _ in range(48)],
                device=dev,
            ),
            torch.full((96,), 1.48, device=dev),
            mode="oob",
        )
        w6_sb, w6_vb = solve_verified_feed(
            torch.tensor([[3.0, float(rng.uniform(-0.8, 0.8)), 2.0] for _ in range(16)], device=dev),
            torch.tensor([[float(rng.uniform(-5.2, -2.4)), (3.04 if i % 2 == 0 else -3.04)] for i in range(16)], device=dev),
            torch.full((16,), 1.25, device=dev),
            mode="oob",
        )
        w6_sc, w6_vc = solve_verified_feed(
            torch.tensor([[2.8, float(rng.uniform(-1.0, 1.0)), 1.55] for _ in range(16)], device=dev),
            torch.tensor([[0.0, float(rng.uniform(-1.4, 1.4))] for _ in range(16)], device=dev),
            torch.full((16,), 0.45, device=dev),
            mode="net",
            net_z_target=torch.tensor([float(rng.uniform(0.85, 1.30)) for _ in range(16)], device=dev),
        )
        w6_sv = torch.cat((w6_sa, w6_sb, w6_sc), dim=0)
        w6_vv = torch.cat((w6_va, w6_vb, w6_vc), dim=0)

        # W7: Tactical Opp-OOD Probe (32 identical easy mid balls x 4 opp camps = 128)
        b_s = torch.tensor([[2.5, float(rng.uniform(-0.4, 0.4)), 2.05] for _ in range(32)], device=dev)
        b_tg = torch.tensor([[float(rng.uniform(-3.65, -2.95)), float(rng.uniform(-0.45, 0.45))] for _ in range(32)], device=dev)
        b_tf = torch.tensor([float(rng.uniform(1.05, 1.18)) for _ in range(32)], device=dev)
        b_sv, b_vv = solve_verified_feed(b_s, b_tg, b_tf, mode="legal")
        w7_sv = b_sv.repeat(4, 1)
        w7_vv = b_vv.repeat(4, 1)
        opp_camps = [("opp_y_neg2", 3.6, -2.0), ("opp_y_pos2", 3.6, +2.0), ("opp_net", 1.25, 0.0), ("opp_deep", 5.80, 0.0)]
        w7_r1x = torch.cat([torch.full((32,), ox, device=dev) for _, ox, _ in opp_camps])
        w7_r1y = torch.cat([torch.full((32,), oy, device=dev) for _, _, oy in opp_camps])

        # Pre-generate fixed random u in [0,1] for 32 paired match starts (reused across all models!)
        g_m = torch.Generator(device=dev).manual_seed(args_cli.seed + 888)
        u_cx = torch.rand(32, device=dev, generator=g_m)
        u_cy = torch.rand(32, device=dev, generator=g_m)
        u_cyaw = torch.rand(32, device=dev, generator=g_m)
        u_ox = torch.rand(32, device=dev, generator=g_m)
        u_oy = torch.rand(32, device=dev, generator=g_m)
        u_oyaw = torch.rand(32, device=dev, generator=g_m)

        # =====================================================================
        # SHARED WAVE EXECUTORS
        # =====================================================================
        def run_serve_128(policy) -> dict:
            s_sign = torch.where(w1_sides_t == 0, 1.0, -1.0)
            srv_x, srv_y = w1_xs_t * s_sign, w1_ys_t * s_sign
            srv_yaw = torch.where(w1_sides_t == 0, w1_yaws_t, w1_yaws_t + math.pi)
            rcv_x, rcv_y = -2.70 * (-s_sign), 0.58 * (-s_sign)
            rcv_yaw = torch.where(w1_sides_t == 0, math.pi, 0.0)
            r0x = torch.where(w1_sides_t == 0, srv_x, rcv_x)
            r0y = torch.where(w1_sides_t == 0, srv_y, rcv_y)
            r0yaw = torch.where(w1_sides_t == 0, srv_yaw, rcv_yaw)
            r1x = torch.where(w1_sides_t == 1, srv_x, rcv_x)
            r1y = torch.where(w1_sides_t == 1, srv_y, rcv_y)
            r1yaw = torch.where(w1_sides_t == 1, srv_yaw, rcv_yaw)
            sh_p = torch.stack((torch.full((n_courts,), SERVE_RELEASE_LOCAL[0], device=dev) * s_sign, torch.zeros(n_courts, device=dev), torch.full((n_courts,), SERVE_RELEASE_LOCAL[2], device=dev)), dim=-1)

            base._reset_idx(all_c)
            set_r(0, all_c, r0x, r0y, r0yaw)
            set_r(1, all_c, r1x, r1y, r1yaw)
            set_sh(all_c, sh_p, torch.zeros((n_courts, 3), device=dev))
            base.scene.write_data_to_sim()
            base.sim.forward()
            base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.initial_hitter.copy_(w1_sides_t)
            base.last_hitter.fill_(-1)
            base.next_hitter.copy_(w1_sides_t)
            base.hit_count.zero_()

            rst = torch.ones(n_courts, dtype=torch.bool, device=dev)
            done = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit_seen = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit_step = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
            out_clean = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            high_f = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            dbl_f = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            contacted = torch.zeros(n_courts, dtype=torch.bool, device=dev)

            s0_rcv = (w1_sides_t == 1).nonzero(as_tuple=False).squeeze(-1)
            s1_rcv = (w1_sides_t == 0).nonzero(as_tuple=False).squeeze(-1)

            for step in range(1, 115):
                if bool(done.all()):
                    break
                raw0 = ext.build_raw_115(0, rst)
                raw1 = ext.build_raw_115(1, rst)
                srv_raw = torch.where((w1_sides_t == 0).unsqueeze(-1), raw0, raw1)
                with torch.inference_mode():
                    a_srv = policy(srv_raw).to(dev)
                a0 = torch.where((w1_sides_t == 0).unsqueeze(-1), a_srv, z23)
                a1 = torch.where((w1_sides_t == 1).unsqueeze(-1), a_srv, z23)
                raw_env.step(torch.cat((a0, a1), dim=-1))
                set_r(0, s0_rcv, r0x[s0_rcv], r0y[s0_rcv], r0yaw[s0_rcv])
                set_r(1, s1_rcv, r1x[s1_rcv], r1y[s1_rcv], r1yaw[s1_rcv])
                base.scene.write_data_to_sim()
                rst.zero_()

                alive = ~done
                contacted |= base.serve_contact[all_c, w1_sides_t] & alive
                high_f |= base.serve_height_fault & alive
                dbl_f |= base.double_hit_fault & alive
                jh = base.just_hit[all_c, w1_sides_t] & (~hit_seen) & alive
                if bool(jh.any()):
                    ids = jh.nonzero(as_tuple=False).squeeze(-1)
                    sp = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sv = base._shuttle.data.root_lin_vel_w[ids].clone()
                    sg = torch.where(w1_sides_t[ids] == 0, 1.0, -1.0).unsqueeze(-1)
                    sp[:, :2] *= sg
                    sv[:, :2] *= sg
                    _, q = outgoing_shot_quality_reward(sp, sv)
                    hit_seen[ids] = True
                    hit_step[ids] = step
                    out_clean[ids] = q["clean_legal"] & q["landed"]
                done |= base.rally_resolved | (hit_seen & ((step - hit_step) >= 22))

            legal = hit_seen & out_clean & (~high_f) & (~dbl_f) & (~base.net_fault) & (~base.out_fault)
            by_tag = defaultdict(list)
            for i, tg in enumerate(w1_tags):
                by_tag[tg].append((bool(legal[i].item()), bool(contacted[i].item()), bool(high_f[i].item())))
            return {
                "cfg_legal": round(sum(x[0] for x in by_tag["cfg"]) / 32, 4),
                "std_legal": round(sum(x[0] for x in by_tag["std"]) / 32, 4),
                "wide_legal": round(sum(x[0] for x in by_tag["wide"]) / 64, 4),
                "wide_contact": round(sum(x[1] for x in by_tag["wide"]) / 64, 4),
                "wide_high_fault": round(sum(x[2] for x in by_tag["wide"]) / 64, 4),
            }

        def run_receive_128(
            policy,
            sh_s: torch.Tensor,
            sh_v: torch.Tensor,
            *,
            warmup: int = 20,
            r1_x: torch.Tensor | None = None,
            r1_y: torch.Tensor | None = None,
            max_steps: int = 115,
        ) -> dict[str, torch.Tensor]:
            r0x = torch.full((n_courts,), -3.35, device=dev)
            r0y = torch.zeros(n_courts, device=dev)
            r0yaw = torch.zeros(n_courts, device=dev)
            rx1 = r1_x if r1_x is not None else (sh_s[:, 0] + 0.65).clamp(max=6.0)
            ry1 = r1_y if r1_y is not None else sh_s[:, 1]
            ryaw1 = torch.full((n_courts,), math.pi, device=dev)

            base._reset_idx(all_c)
            set_r(0, all_c, r0x, r0y, r0yaw)
            set_r(1, all_c, rx1, ry1, ryaw1)
            set_sh(all_c, sh_s, torch.zeros_like(sh_v) if warmup > 0 else sh_v)
            base.scene.write_data_to_sim()
            base.sim.forward()
            base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            reset_referee_receive()

            rst = torch.ones(n_courts, dtype=torch.bool, device=dev)
            for _ in range(warmup):
                raw0 = ext.build_raw_115(0, rst)
                with torch.inference_mode():
                    a0 = policy(raw0).to(dev)
                raw_env.step(torch.cat((a0, z23), dim=-1))
                set_r(1, all_c, rx1, ry1, ryaw1)
                set_sh(all_c, sh_s, torch.zeros_like(sh_v))
                base.scene.write_data_to_sim()
                base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.rally_resolved.zero_()
                base.shuttle_landed.zero_()
                rst.zero_()

            if warmup > 0:
                set_sh(all_c, sh_s, sh_v)
                base.scene.write_data_to_sim()
                base.sim.forward()
                base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                reset_referee_receive()

            done = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit0 = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit_step = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
            fell0 = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            min_d = torch.full((n_courts,), 99.0, device=dev)
            out_clean = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            out_land = torch.zeros((n_courts, 2), device=dev)
            dbl_f = torch.zeros(n_courts, dtype=torch.bool, device=dev)

            for step in range(1, max_steps + 1):
                if bool(done.all()):
                    break
                raw0 = ext.build_raw_115(0, rst)
                with torch.inference_mode():
                    a0 = policy(raw0).to(dev)
                raw_env.step(torch.cat((a0, z23), dim=-1))
                set_r(1, all_c, rx1, ry1, ryaw1)
                base.scene.write_data_to_sim()
                rst.zero_()

                alive = ~done
                fell0 |= check_fell(0) & alive
                dbl_f |= base.double_hit_fault & alive
                before = alive & (~hit0)
                if bool(before.any()):
                    d_rb = (base._robots[0].data.body_link_pos_w[:, sweet_id0] - base._shuttle.data.root_pos_w).norm(dim=-1)
                    min_d = torch.where(before, torch.minimum(min_d, d_rb), min_d)
                jh = base.just_hit[:, 0] & (~hit0) & alive
                if bool(jh.any()):
                    ids = jh.nonzero(as_tuple=False).squeeze(-1)
                    sp = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sv = base._shuttle.data.root_lin_vel_w[ids].clone()
                    _, q = outgoing_shot_quality_reward(sp, sv)
                    hit0[ids] = True
                    hit_step[ids] = step
                    out_clean[ids] = q["clean_legal"] & q["landed"]
                    out_land[ids] = q["land_xy"]
                done |= base.rally_resolved | (hit0 & ((step - hit_step) >= 20))

            bad = dbl_f | (base.net_fault & (base.last_hitter == 0)) | (base.out_fault & (base.last_hitter == 0))
            clean = hit0 & out_clean & (~bad)
            return {"contact": hit0, "clean": clean, "fell": fell0, "min_d": min_d, "land_xy": out_land}

        def run_2shot_128(policy, warmup: int = 20) -> dict:
            r0x = torch.full((n_courts,), -3.35, device=dev)
            r0y = torch.zeros(n_courts, device=dev)
            r0yaw = torch.zeros(n_courts, device=dev)
            r1x = torch.full((n_courts,), 4.2, device=dev)
            r1y = torch.zeros(n_courts, device=dev)
            r1yaw = torch.full((n_courts,), math.pi, device=dev)

            base._reset_idx(all_c)
            set_r(0, all_c, r0x, r0y, r0yaw)
            set_r(1, all_c, r1x, r1y, r1yaw)
            set_sh(all_c, w5_s1v, torch.zeros_like(w5_v1v) if warmup > 0 else w5_v1v)
            base.scene.write_data_to_sim()
            base.sim.forward()
            base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            reset_referee_receive()
            rst = torch.ones(n_courts, dtype=torch.bool, device=dev)

            for _ in range(warmup):
                raw0 = ext.build_raw_115(0, rst)
                with torch.inference_mode():
                    a0 = policy(raw0).to(dev)
                raw_env.step(torch.cat((a0, z23), dim=-1))
                set_r(1, all_c, r1x, r1y, r1yaw)
                set_sh(all_c, w5_s1v, torch.zeros_like(w5_v1v))
                base.scene.write_data_to_sim()
                base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.rally_resolved.zero_()
                base.shuttle_landed.zero_()
                rst.zero_()

            if warmup > 0:
                set_sh(all_c, w5_s1v, w5_v1v)
                base.scene.write_data_to_sim()
                base.sim.forward()
                base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
                reset_referee_receive()

            phase = torch.zeros(n_courts, dtype=torch.long, device=dev)
            hit1_step = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
            hit1_clean = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit1_pos = torch.zeros((n_courts, 2), device=dev)
            rec_pos = torch.zeros((n_courts, 2), device=dev)
            hit2_seen = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            hit2_step = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
            hit2_clean = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            fell2 = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            center = torch.tensor((-3.35, 0.0), device=dev).unsqueeze(0)

            for step in range(1, 220):
                if bool((phase == 3).all()):
                    break
                raw0 = ext.build_raw_115(0, rst)
                with torch.inference_mode():
                    a0 = policy(raw0).to(dev)
                raw_env.step(torch.cat((a0, z23), dim=-1))
                set_r(1, all_c, r1x, r1y, r1yaw)
                base.scene.write_data_to_sim()
                rst.zero_()

                fell2 |= check_fell(0) & (phase == 2)
                p0_hit = (phase == 0) & base.just_hit[:, 0]
                if bool(p0_hit.any()):
                    ids = p0_hit.nonzero(as_tuple=False).squeeze(-1)
                    sp = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sv = base._shuttle.data.root_lin_vel_w[ids].clone()
                    _, q = outgoing_shot_quality_reward(sp, sv)
                    ok1 = q["clean_legal"] & q["landed"]
                    hit1_clean[ids] = ok1
                    hit1_step[ids] = step
                    hit1_pos[ids] = base._robots[0].data.body_link_pos_w[ids, waist_id0, :2] - origins[ids, :2]
                    phase[ids] = torch.where(ok1, torch.ones_like(ids), torch.full_like(ids, 3))
                phase[(phase == 0) & base.rally_resolved] = 3

                p1_bad = (phase == 1) & (base.net_fault | base.out_fault | base.double_hit_fault)
                hit1_clean[p1_bad] = False
                phase[p1_bad] = 3

                p1_rdy = (phase == 1) & ((step - hit1_step) >= 25)
                if bool(p1_rdy.any()):
                    ids = p1_rdy.nonzero(as_tuple=False).squeeze(-1)
                    rec_pos[ids] = base._robots[0].data.body_link_pos_w[ids, waist_id0, :2] - origins[ids, :2]
                    set_sh(ids, w5_s2v[ids], w5_v2v[ids])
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

                p2_hit = (phase == 2) & (~hit2_seen) & base.just_hit[:, 0]
                if bool(p2_hit.any()):
                    ids = p2_hit.nonzero(as_tuple=False).squeeze(-1)
                    sp = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sv = base._shuttle.data.root_lin_vel_w[ids].clone()
                    _, q = outgoing_shot_quality_reward(sp, sv)
                    hit2_seen[ids] = True
                    hit2_step[ids] = step
                    hit2_clean[ids] = q["clean_legal"] & q["landed"]
                p2_end = (phase == 2) & (base.rally_resolved | (hit2_seen & ((step - hit2_step) >= 20)))
                if bool(p2_end.any()):
                    ids = p2_end.nonzero(as_tuple=False).squeeze(-1)
                    bad2 = base.double_hit_fault[ids] | (base.net_fault[ids] & (base.last_hitter[ids] == 0)) | (base.out_fault[ids] & (base.last_hitter[ids] == 0))
                    hit2_clean[ids] &= ~bad2
                    phase[ids] = 3

            s1 = hit1_clean.cpu().numpy()
            n1 = int(s1.sum())
            d_b = (hit1_pos - center).norm(dim=-1).cpu().numpy()
            d_a = (rec_pos - center).norm(dim=-1).cpu().numpy()
            rec_m = float(np.mean((d_b - d_a)[s1])) if n1 else 0.0
            s2_ct = float(hit2_seen.cpu().numpy()[s1].mean()) if n1 else 0.0
            s2_cl = float(hit2_clean.cpu().numpy()[s1].mean()) if n1 else 0.0
            s2_fl = float(fell2.cpu().numpy()[s1].mean()) if n1 else 0.0
            return {
                "n_trials": 128,
                "s1_clean": round(n1 / 128, 4),
                "n_entered_s2": n1,
                "rec_center_m": round(rec_m, 3),
                "s2_contact_given_s1": round(s2_ct, 4),
                "s2_clean_given_s1": round(s2_cl, 4),
                "s2_fall_given_s1": round(s2_fl, 4),
            }

        def run_combat_128(cand_policy, cand_spawn_key: str) -> dict:
            """Simultaneous 64 paired rallies vs V2 (courts 0..63) + 64 paired rallies vs V8 (courts 64..127)."""
            c_box = SPAWN_BOXES[cand_spawn_key]
            cx = c_box["x"][0] + (c_box["x"][1] - c_box["x"][0]) * u_cx
            cy = c_box["y"][0] + (c_box["y"][1] - c_box["y"][0]) * u_cy
            cyaw = c_box["yaw"][0] + (c_box["yaw"][1] - c_box["yaw"][0]) * u_cyaw

            def build_block(opp_box: dict):
                ox = opp_box["x"][0] + (opp_box["x"][1] - opp_box["x"][0]) * u_ox
                oy = opp_box["y"][0] + (opp_box["y"][1] - opp_box["y"][0]) * u_oy
                oyaw = opp_box["yaw"][0] + (opp_box["yaw"][1] - opp_box["yaw"][0]) * u_oyaw
                c_srv = torch.arange(32, device=dev) % 2 == 0
                c_side = torch.cat((torch.zeros(32, dtype=torch.long, device=dev), torch.ones(32, dtype=torch.long, device=dev)))
                r0x = torch.cat((cx, ox))
                r0y = torch.cat((cy, oy))
                r0yaw = torch.cat((cyaw, oyaw))
                r1x = torch.cat((-ox, -cx))
                r1y = torch.cat((-oy, -cy))
                r1yaw = torch.cat((oyaw + math.pi, cyaw + math.pi))
                ih = torch.cat((torch.where(c_srv, 0, 1), torch.where(c_srv, 1, 0)))
                return c_side, r0x, r0y, r0yaw, r1x, r1y, r1yaw, ih

            cs0, r0x0, r0y0, r0yw0, r1x0, r1y0, r1yw0, ih0 = build_block(SPAWN_BOXES["std"])
            cs1, r0x1, r0y1, r0yw1, r1x1, r1y1, r1yw1, ih1 = build_block(SPAWN_BOXES["v8"])
            cand_side = torch.cat((cs0, cs1))
            opp_side = 1 - cand_side
            r0x, r0y, r0yw = torch.cat((r0x0, r0x1)), torch.cat((r0y0, r0y1)), torch.cat((r0yw0, r0yw1))
            r1x, r1y, r1yw = torch.cat((r1x0, r1x1)), torch.cat((r1y0, r1y1)), torch.cat((r1yw0, r1yw1))
            ih = torch.cat((ih0, ih1))
            sh_sg = torch.where(ih == 0, 1.0, -1.0)
            sh_p = torch.stack((torch.full((n_courts,), SERVE_RELEASE_LOCAL[0], device=dev) * sh_sg, torch.zeros(n_courts, device=dev), torch.full((n_courts,), SERVE_RELEASE_LOCAL[2], device=dev)), dim=-1)

            base._reset_idx(all_c)
            set_r(0, all_c, r0x, r0y, r0yw)
            set_r(1, all_c, r1x, r1y, r1yw)
            set_sh(all_c, sh_p, torch.zeros((n_courts, 3), device=dev))
            base.scene.write_data_to_sim()
            base.sim.forward()
            base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
            base.initial_hitter.copy_(ih)
            base.last_hitter.fill_(-1)
            base.next_hitter.copy_(ih)
            base.hit_count.zero_()

            rst = torch.ones(n_courts, dtype=torch.bool, device=dev)
            done = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            fell_c = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            last_hit_y = torch.zeros(n_courts, device=dev)
            d_opens = [[], []]  # [vs_v2, vs_v8]
            records: list[dict | None] = [None] * n_courts

            for _ in range(1, 1251):
                if bool(done.all()):
                    break
                raw0 = ext.build_raw_115(0, rst)
                raw1 = ext.build_raw_115(1, rst)
                raw_b = torch.stack((raw0, raw1), dim=1)
                c_raw = raw_b[all_c, cand_side]
                o_raw = raw_b[all_c, opp_side]
                with torch.inference_mode():
                    a_c = cand_policy(c_raw).to(dev)
                    a_o_v2 = p_v2_anchor(o_raw[:64]).to(dev)
                    a_o_v8 = p_v8_anchor(o_raw[64:]).to(dev)
                a_o = torch.cat((a_o_v2, a_o_v8), dim=0)
                ab = torch.empty((n_courts, 2, 23), device=dev)
                ab[all_c, cand_side] = a_c
                ab[all_c, opp_side] = a_o
                _, _, term, trunc, _ = raw_env.step(torch.cat((ab[:, 0], ab[:, 1]), dim=-1))
                rst.zero_()

                alive = ~done
                f0, f1 = check_fell(0), check_fell(1)
                fell_c |= torch.where(cand_side == 0, f0, f1) & alive

                cjh = base.just_hit[all_c, cand_side] & alive
                if bool(cjh.any()):
                    ids = cjh.nonzero(as_tuple=False).squeeze(-1)
                    sp = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sv = base._shuttle.data.root_lin_vel_w[ids].clone()
                    sg = torch.where(cand_side[ids] == 0, 1.0, -1.0).unsqueeze(-1)
                    sp[:, :2] *= sg
                    sv[:, :2] *= sg
                    last_hit_y[ids] = sp[:, 1]
                    _, q = outgoing_shot_quality_reward(sp, sv)
                    op0 = base._robots[0].data.body_link_pos_w[ids, waist_id0, :2] - origins[ids, :2]
                    op1 = base._robots[1].data.body_link_pos_w[ids, waist_id1, :2] - origins[ids, :2]
                    op_w = torch.where((opp_side[ids] == 0).unsqueeze(-1), op0, op1) * sg
                    opening = (base.initial_hitter[ids] == cand_side[ids]) & (base.hit_count[ids, cand_side[ids]] == 1) & (base.hit_count[ids, opp_side[ids]] == 0)
                    cl = q["clean_legal"] & q["landed"] & (~opening)
                    for li, cid_t in enumerate(ids):
                        if bool(cl[li].item()):
                            ci = int(cid_t.item())
                            blk = 0 if ci < 64 else 1
                            d_opens[blk].append(float((q["land_xy"][li] - op_w[li]).norm().item()))

                nd = alive & (base.rally_resolved | term | trunc)
                if bool(nd.any()):
                    for cid_t in nd.nonzero(as_tuple=False).squeeze(-1):
                        i = int(cid_t.item())
                        cs = int(cand_side[i].item())
                        os_ = 1 - cs
                        tout = (not bool(base.rally_resolved[i].item())) and bool(trunc[i].item())
                        loser = int(base.rally_loser[i].item())
                        won = (not tout) and (loser == os_)
                        lost = (not tout) and (loser == cs)
                        hits = int(base.hit_count[i].sum().item())
                        lh = int(base.last_hitter[i].item())
                        dhf = bool(base.double_hit_fault[i].item())
                        own_err = lost and (lh == cs or dhf) and (not (int(base.initial_hitter[i].item()) == cs and int(base.hit_count[i, os_].item()) == 0))
                        srv_err = lost and (int(base.initial_hitter[i].item()) == cs and int(base.hit_count[i, os_].item()) == 0)
                        records[i] = {
                            "won": won,
                            "lost": lost,
                            "tout": tout,
                            "hits": hits,
                            "fell": bool(fell_c[i].item()),
                            "srv_err": srv_err,
                            "own_err": own_err,
                            "err_fh": own_err and float(last_hit_y[i].item()) < 0.0,
                            "err_bh": own_err and float(last_hit_y[i].item()) >= 0.0,
                        }
                    done |= nd

            def agg_block(sl: slice, blk_idx: int) -> dict:
                rs = records[sl]
                w = sum(r["won"] for r in rs)
                l = sum(r["lost"] for r in rs)
                t = sum(r["tout"] for r in rs)
                return {
                    "wins": w,
                    "losses": l,
                    "timeouts": t,
                    "win_rate": round((w + 0.5 * t) / 64, 4),
                    "mean_hits": round(float(np.mean([r["hits"] for r in rs])), 2),
                    "max_hits": int(max(r["hits"] for r in rs)),
                    "fall_rate": round(sum(r["fell"] for r in rs) / 64, 4),
                    "srv_err_cnt": sum(r["srv_err"] for r in rs),
                    "own_err_cnt": sum(r["own_err"] for r in rs),
                    "own_err_fh": sum(r["err_fh"] for r in rs),
                    "own_err_bh": sum(r["err_bh"] for r in rs),
                    "d_open_mean": round(float(np.mean(d_opens[blk_idx])), 3) if d_opens[blk_idx] else 0.0,
                }

            return {"vs_v2": agg_block(slice(0, 64), 0), "vs_v8": agg_block(slice(64, 128), 1)}

        # =====================================================================
        # RUN FULL 8-WAVE BENCHMARK FOR EVERY MODEL
        # =====================================================================
        all_results = {
            "meta": {
                "benchmark": "badmintonlab_clinical_v1",
                "seed": int(args_cli.seed),
                "num_courts": n_courts,
                "warmup_steps": int(args_cli.warmup_steps),
                "kit_log": str(kit_log),
                "v2_anchor": args_cli.v2_anchor,
                "v8_anchor": args_cli.v8_anchor,
            },
            "models": {},
        }
        out_json = out_dir / "benchmark_v1.json"
        out_md = out_dir / "scorecard.md"

        for idx, (m_name, m_path, m_spawn) in enumerate(model_specs, start=1):
            t_m = time.perf_counter()
            print(f"\n[{idx}/{len(model_specs)}] === Evaluating {m_name} ({Path(m_path).name}, spawn={m_spawn}) ===", flush=True)
            pol = load_policy_universal(m_path, dev)

            # D1: Serve
            d1 = run_serve_128(pol)

            # D2: 15-Zone Warm
            r2 = run_receive_128(pol, w2_sv, w2_vv, warmup=args_cli.warmup_steps)
            z_cl = defaultdict(list)
            z_ct = defaultdict(list)
            for i, lbl in enumerate(w2_labels):
                if lbl == "_pad":
                    continue
                z_cl[lbl].append(bool(r2["clean"][i].item()))
                z_ct[lbl].append(bool(r2["contact"][i].item()))
            zones_map = {k: {"clean": round(float(np.mean(v)), 4), "contact": round(float(np.mean(z_ct[k])), 4)} for k, v in z_cl.items()}
            d2 = {
                "all_15_clean": round(float(np.mean([v["clean"] for v in zones_map.values()])), 4),
                "front_clean": round(float(np.mean([zones_map[f"front_{l}"]["clean"] for _, l in [(0, x[0]) for x in lats]])), 4),
                "mid_clean": round(float(np.mean([zones_map[f"mid_{l}"]["clean"] for _, l in [(0, x[0]) for x in lats]])), 4),
                "back_clean": round(float(np.mean([zones_map[f"back_{l}"]["clean"] for _, l in [(0, x[0]) for x in lats]])), 4),
                "zones": zones_map,
            }

            # D3: 8 Archetypes Warm
            r3 = run_receive_128(pol, w3_sv, w3_vv, warmup=args_cli.warmup_steps)
            d3 = {}
            for ai, (aname, *_) in enumerate(arch_defs):
                sl = slice(ai * 16, (ai + 1) * 16)
                cl_a = r3["clean"][sl]
                ct_a = r3["contact"][sl]
                fl_a = r3["fell"][sl]
                md_a = r3["min_d"][sl][~ct_a]
                d3[aname] = {
                    "clean": round(float(cl_a.float().mean().item()), 4),
                    "contact": round(float(ct_a.float().mean().item()), 4),
                    "fall": round(float(fl_a.float().mean().item()), 4),
                    "miss_dist_med": round(float(md_a.median().item()), 3) if md_a.numel() else None,
                }

            # D4: Cold vs Warm GRU Stability
            r4_cold = run_receive_128(pol, w4_sv, w4_vv, warmup=0)
            r4_warm = run_receive_128(pol, w4_sv, w4_vv, warmup=args_cli.warmup_steps)
            gaps = []
            per_zone_stab = {}
            for zi, (zn, *_) in enumerate(stab_zones):
                sl = slice(zi * 32, (zi + 1) * 32)
                c_r = float(r4_cold["clean"][sl].float().mean().item())
                w_r = float(r4_warm["clean"][sl].float().mean().item())
                gaps.append(abs(w_r - c_r) * 100.0)
                per_zone_stab[zn] = {"cold": round(c_r, 4), "warm": round(w_r, 4), "abs_gap_pp": round(abs(w_r - c_r) * 100.0, 1)}
            d4 = {"mean_abs_gap_pp": round(float(np.mean(gaps)), 2), "zones": per_zone_stab}

            # D5: 2-Shot Recovery
            d5 = run_2shot_128(pol, warmup=args_cli.warmup_steps)

            # D6: Let-Go IQ & Back-Retreat Fall
            r6 = run_receive_128(pol, w6_sv, w6_vv, warmup=args_cli.warmup_steps)
            lg_all = (~r6["contact"]).float().mean().item()
            lo_fall = r6["fell"][:96].float().mean().item()
            d6 = {
                "letgo_iq_all": round(float(lg_all), 4),
                "long_out_letgo": round(float((~r6["contact"][:96]).float().mean().item()), 4),
                "long_out_fall_rate": round(float(lo_fall), 4),
                "wide_out_letgo": round(float((~r6["contact"][96:112]).float().mean().item()), 4),
                "into_net_letgo": round(float((~r6["contact"][112:128]).float().mean().item()), 4),
            }

            # D7: Tactical Adaptation & Opp-OOD Clean
            r7 = run_receive_128(pol, w7_sv, w7_vv, warmup=args_cli.warmup_steps, r1_x=w7_r1x, r1_y=w7_r1y)
            camp_stats = {}
            for ci, (cn, ox, oy) in enumerate(opp_camps):
                sl = slice(ci * 32, (ci + 1) * 32)
                cl_m = r7["clean"][sl]
                lxy = r7["land_xy"][sl][cl_m]
                camp_stats[cn] = {
                    "clean": round(float(cl_m.float().mean().item()), 4),
                    "land_x": round(float(lxy[:, 0].mean().item()), 3) if lxy.shape[0] else None,
                    "land_y": round(float(lxy[:, 1].mean().item()), 3) if lxy.shape[0] else None,
                }
            ya, yb = camp_stats["opp_y_neg2"]["land_y"], camp_stats["opp_y_pos2"]["land_y"]
            xn, xd = camp_stats["opp_net"]["land_x"], camp_stats["opp_deep"]["land_x"]
            d7 = {
                "opp_ood_clean_mean": round(float(np.mean([v["clean"] for v in camp_stats.values()])), 4),
                "lat_away_shift_m": round(ya - yb, 3) if (ya is not None and yb is not None) else None,
                "dep_away_shift_m": round(xn - xd, 3) if (xn is not None and xd is not None) else None,
                "camps": camp_stats,
            }

            # D8: Simultaneous Paired Matches vs V2 & V8
            d8 = run_combat_128(pol, m_spawn)

            # Composite summary scores (0-100, transparent unweighted averages)
            fund_score = 100.0 * float(
                np.mean(
                    [
                        d2["all_15_clean"],
                        d3["4_deep_high_clear"]["clean"],
                        d3["5_wide_FH_stretch"]["clean"],
                        d3["6_wide_BH_stretch"]["clean"],
                        d3["7_body_jam"]["clean"],
                        d3["1_tight_net_drop"]["clean"],
                        d5["s2_clean_given_s1"],
                    ]
                )
            )
            stab_score = 100.0 * float(
                np.mean(
                    [
                        max(0.0, 1.0 - d4["mean_abs_gap_pp"] / 100.0),
                        d6["letgo_iq_all"],
                        1.0 - d6["long_out_fall_rate"],
                        d7["opp_ood_clean_mean"],
                        d1["std_legal"],
                    ]
                )
            )
            wall_m = round(time.perf_counter() - t_m, 1)
            check_physics(f"model_{m_name}")

            all_results["models"][m_name] = {
                "path": m_path,
                "spawn_box": m_spawn,
                "eval_seconds": wall_m,
                "scores": {"fundamentals": round(fund_score, 2), "stability_iq": round(stab_score, 2)},
                "d1_serve": d1,
                "d2_zones15": d2,
                "d3_archetypes": d3,
                "d4_gru_stability": d4,
                "d5_2shot_recovery": d5,
                "d6_letgo_backfall": d6,
                "d7_tactical_ood": d7,
                "d8_combat": d8,
            }
            # Incremental save after every model
            all_results["meta"]["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
            out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            write_markdown_scorecard(all_results, out_md)
            print(
                f"  [{m_name} done in {wall_m:.1f}s] FUND={fund_score:.1f} STAB={stab_score:.1f} | "
                f"15z={d2['all_15_clean']*100:.0f}% clear={d3['4_deep_high_clear']['clean']*100:.0f}% "
                f"FH={d3['5_wide_FH_stretch']['clean']*100:.0f}% BH={d3['6_wide_BH_stretch']['clean']*100:.0f}% "
                f"jam={d3['7_body_jam']['clean']*100:.0f}% rec={d5['rec_center_m']:+.2f}m s2={d5['s2_clean_given_s1']*100:.0f}% | "
                f"gap={d4['mean_abs_gap_pp']:.1f}pp bfall={d6['long_out_fall_rate']*100:.0f}% ood={d7['opp_ood_clean_mean']*100:.0f}% | "
                f"vsV2={d8['vs_v2']['win_rate']*100:.1f}% vsV8={d8['vs_v8']['win_rate']*100:.1f}%",
                flush=True,
            )

            del pol
            torch.cuda.empty_cache()

        print(f"\n[Benchmark v1.0 COMPLETE in {time.perf_counter()-t_all:.1f}s] -> {out_md}", flush=True)
    finally:
        raw_env.close()
        log_reader.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
