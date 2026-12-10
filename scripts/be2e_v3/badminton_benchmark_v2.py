"""BadmintonLab Clinical Benchmark v2.0 — Comprehensive 4-Axis Evaluation Suite.

High-statistical-power (512 parallel courts default on PRO 6000; supports any multiple of 128),
deterministic, zero-PhysX-error evaluation suite measuring 4 orthogonal capability axes:
  1. Fundamentals (0-100): 15-zone coverage, 10 shot archetypes, 4-dir 2-shot recovery & active return.
  2. Robustness   (0-100): Cold/Warm/Idle GRU stability, physical stance perturbation, back-retreat
                           balance, Opp-OOD resilience, wide/stress serve legality.
  3. Tactics & IQ (0-100): OOB Let-Go IQ, opponent-aware lateral/depth placement shift, high-sitter
                           attack conversion, live combat d_open & unforced-error discipline.
  4. Combat       (0-100): 256 paired side-swapped rallies vs V2 + 256 paired rallies vs V8
                           (95% Wilson CI, full loss autopsy, FH/BH error split, inline biomechanics).

Also reports Balanced_GM = (Fundamentals * Robustness * Tactics_IQ * Combat) ** 0.25 so policies
cannot hack one axis (e.g., Combat) by collapsing another (e.g., Fundamentals).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

torch.set_num_threads(8)

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]

DEFAULT_BASELINE_MODELS: list[tuple[str, str, str]] = [
    ("V2_teacher", str(REPO / "outputs/submissions/ready_to_submit/v2_be2e_v2_iter175_50hz/policy.pt"), "std"),
    ("V3_DAgger224", str(REPO / "outputs/export_v3/v3_dagger_e2e/policy.pt"), "std"),
    ("V6_iter1359", str(REPO / "outputs/submissions/ready_to_submit/v6_be2e_v3_iter1359/policy.pt"), "std"),
    ("V7_iter1519", str(REPO / "outputs/submissions/ready_to_submit/v7_be2e_v3_iter1519/policy.pt"), "std"),
    ("V8_iter1559", str(REPO / "outputs/submissions/ready_to_submit/v8_be2e_v3_iter1559/policy.pt"), "v8"),
    ("L1560_league", str(REPO / "logs/be2e_v3/v8_rally_league/qualification_O0kFkJ/candidate/policy.pt"), "v8"),
]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--num_courts", type=int, default=512, help="Parallel courts (multiple of 128; 512 for PRO 6000).")
parser.add_argument("--seed", type=int, default=20261209)
parser.add_argument("--warmup_steps", type=int, default=25)
parser.add_argument("--suite", choices=("baseline", "custom"), default="baseline")
parser.add_argument(
    "--models",
    nargs="*",
    default=[],
    help="Custom list of NAME=PATH or NAME=PATH:v8|std (used when --suite custom or appended to baseline).",
)
parser.add_argument(
    "--out_dir",
    default=str(REPO / "outputs/benchmarks/clinical_v2_baseline"),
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

n_courts_cli = int(args_cli.num_courts)
if n_courts_cli < 128 or n_courts_cli % 128 != 0:
    raise ValueError(f"--num_courts must be a positive multiple of 128, got {n_courts_cli}")

physx_caps = {
    "gpu_max_rigid_patch_count": max(262144, 2048 * n_courts_cli),
    "gpu_max_rigid_contact_count": max(4194304, 16384 * n_courts_cli),
    "gpu_found_lost_pairs_capacity": max(262144, 2048 * n_courts_cli),
    "gpu_found_lost_aggregate_pairs_capacity": max(4194304, 16384 * n_courts_cli),
    "gpu_total_aggregate_pairs_capacity": max(262144, 2048 * n_courts_cli),
    "gpu_collision_stack_size": max(16777216, 131072 * n_courts_cli),
    "gpu_heap_capacity": max(16777216, 131072 * n_courts_cli),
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
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from badmintonlab_game.be2e import ball_state as BS  # noqa: E402
from badmintonlab_game.be2e.ball_feeder import SERVE_RELEASE_LOCAL, solve_launch  # noqa: E402
from badmintonlab_game.be2e_v2.ballistic_solver import solve_shuttle_decision, solve_shuttle_decision_fast  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import (  # noqa: E402
    Q_READY_DICT,
    READY_PITCH_RAD,
    READY_ROOT_Z,
    ordered_joint_tensor,
)
from badmintonlab_game.be2e_v3.e2e_gru_policy import (  # noqa: E402
    ACTION_CLIP_ABS,
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    V3EndToEndGRUCore,
    V3EndToEndGRUPolicyExport,
)
from badmintonlab_game.be2e_v3.rewards import outgoing_shot_quality_reward  # noqa: E402
from badmintonlab_game.be2e_v3.v2_teacher_gpu import CourtRawObsExtractor, V2TeacherGPU  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SPAWN_BOXES = {
    "v8": {"x": (-2.74, -2.66), "y": (0.54, 0.62), "yaw": (-0.03, 0.03)},
    "std": {"x": (-2.90, -2.65), "y": (0.45, 0.70), "yaw": (-0.08, 0.08)},
}


def wilson_ci95(wins: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = max(0.0, min(1.0, wins / n))
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


class V2TeacherFastAdapter:
    """15x-faster Triton-GPU adapter for V2-50Hz teacher (exact same 4 checkpoints as V2 policy.pt)."""

    def __init__(self, num_slots: int, device: torch.device, robot) -> None:
        self.teacher = V2TeacherGPU.from_default_v2(num_slots, device, robot, repo_root=str(REPO))

    def __call__(self, raw_115: torch.Tensor) -> torch.Tensor:
        act, _, _ = self.teacher.step_raw_115(raw_115)
        return act


def load_policy_universal(path_str: str, device: torch.device, *, robot=None, num_slots: int = 512):
    """Load either an exported TorchScript policy.pt, V2-fast Triton adapter, OR raw V3EndToEndGRUCore ckpt."""
    if path_str == "__v2_triton__" and robot is not None:
        return V2TeacherFastAdapter(num_slots, device, robot)
    path = Path(path_str).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    # Auto-accelerate exact V2-50Hz submission via Triton V2TeacherGPU when 4 teacher ckpts exist!
    if robot is not None and "v2_be2e_v2_iter175_50hz" in str(path):
        s2a_p = REPO / "logs/rsl_rl/t1_be2e_v2_s2a/s2a_v2_1ms_lean_polish/model_349.pt"
        if s2a_p.is_file():
            return V2TeacherFastAdapter(num_slots, device, robot)
    try:
        return torch.jit.load(str(path), map_location=device).eval()
    except Exception:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        sd = payload["student_state_dict"] if isinstance(payload, dict) and "student_state_dict" in payload else payload
        hdim = int(payload.get("hidden_dim", 256)) if isinstance(payload, dict) else 256
        core = V3EndToEndGRUCore(feat_dim=E2E_FEAT_DIM, hidden_dim=hdim, action_dim=E2E_ACTION_DIM)
        core.load_state_dict(sd, strict=True)
        core.eval()
        return V3EndToEndGRUPolicyExport(core).to(device).eval()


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
            (
                torch.zeros(n, device=dev),
                target_xy[:, 1],
                net_z_target if net_z_target is not None else torch.full((n,), 1.10, device=dev),
            ),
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
    meta = results["meta"]
    models = results["models"]
    lines = [
        "# BadmintonLab Clinical Benchmark v2.0 — 四维全景雷达体检表",
        "",
        f"> 基准版本：`clinical_v2` · `{meta['num_courts']}` 并发球场 1 ms PhysX · Seed `{meta['seed']}` · 预热 `{meta['warmup_steps']}` 帧 · 实战每对手 `{meta['combat_rallies_per_opp']}` 局配对换边 · PhysX 错误 `0`",
        "",
        "## 1. 四维雷达总分（0-100，Balanced_GM 几何均值防刷分）",
        "",
        "| 模型 | **Balanced_GM** | 基础球技 (Fund) | 稳健鲁棒 (Rob) | 战术球商 (Tac) | 实战战力 (Com) | 对V2胜率 (95%CI) | 对V8胜率 (95%CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in models.items():
        sc = m["scores"]
        v2 = m["d8_combat"]["vs_v2"]
        v8 = m["d8_combat"]["vs_v8"]
        v2_s = f"{v2['win_rate']*100:.1f}% [{v2['ci95'][0]*100:.0f}-{v2['ci95'][1]*100:.0f}%]"
        v8_s = f"{v8['win_rate']*100:.1f}% [{v8['ci95'][0]*100:.0f}-{v8['ci95'][1]*100:.0f}%]"
        lines.append(
            f"| **{name}** | **{sc['balanced_gm']:.1f}** | {sc['fundamentals']:.1f} | {sc['robustness']:.1f} | "
            f"{sc['tactics_iq']:.1f} | {sc['combat']:.1f} | {v2_s} | {v8_s} |"
        )

    lines.extend(
        [
            "",
            "## 2. 基础球技细项（15区 / 关键球型 / 4向2拍回位）",
            "",
            "| 模型 | 发球(cfg/std/wide/str) | 15区(前/中/后) | 正/反手差 | 高远球 | 正手大角 | 反手大角 | 追身 | 紧网 | 斜线吊 | 机会球(接/d_open) | 4向2拍(S1/回位m/S2) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, m in models.items():
        d1, d2, d3, d5 = m["d1_serve"], m["d2_zones15"], m["d3_archetypes"], m["d5_2shot_recovery"]
        srv = f"{d1['cfg_legal']*100:.0f}/{d1['std_legal']*100:.0f}/{d1['wide_legal']*100:.0f}/{d1['stress_legal']*100:.0f}%"
        z15 = f"{d2['all_15_clean']*100:.0f}% ({d2['front_clean']*100:.0f}/{d2['mid_clean']*100:.0f}/{d2['back_clean']*100:.0f})"
        fhbh = f"{d2['fh_clean']*100:.0f}/{d2['bh_clean']*100:.0f}%"
        sit = d3["10_high_sitter_attack"]
        sit_s = f"{sit['clean']*100:.0f}%/{sit['d_open_mean']:.2f}m"
        rec = f"{d5['s1_clean']*100:.0f}%/{d5['rec_center_m']:+.2f}/{d5['s2_clean_given_s1']*100:.0f}%"
        lines.append(
            f"| **{name}** | {srv} | {z15} | {fhbh} | {d3['4_deep_high_clear']['clean']*100:.0f}% | "
            f"{d3['5_wide_FH_stretch']['clean']*100:.0f}% | {d3['6_wide_BH_stretch']['clean']*100:.0f}% | "
            f"{d3['7_body_jam']['clean']*100:.0f}% | {d3['1_tight_net_drop']['clean']*100:.0f}% | "
            f"{d3['9_cross_court_drop']['clean']*100:.0f}% | {sit_s} | {rec} |"
        )

    lines.extend(
        [
            "",
            "## 3. 稳健鲁棒 / 战术球商 / 实战尸检与运动学",
            "",
            "| 模型 | GRU冷热/静置差↓ | 扰动接球(跌倒↓) | 放球IQ / 后退跌↓ | 对手OOD / 横纵调动(m) | 均拍 / ≥10拍 | 实战失误(总/正/反) | 可救漏球 | 追界外↓ | 横/前速比 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, m in models.items():
        d4, d6, d7, d8 = m["d4_robustness"], m["d6_letgo_backfall"], m["d7_tactical_ood"], m["d8_combat"]
        bio = d8["biomechanics"]
        v2, v8 = d8["vs_v2"], d8["vs_v8"]
        gru_s = f"{d4['cold_warm_gap_pp']:.1f}/{d4['idle_drift_pp']:.1f}pp"
        pert_s = f"{d4['perturbed_clean']*100:.0f}% ({d4['perturbed_fall']*100:.0f}%)"
        lg_s = f"{d6['letgo_iq_all']*100:.0f}% / {d6['long_out_fall_rate']*100:.0f}%"
        lat = f"{d7['lat_away_shift_m']:+.2f}" if d7["lat_away_shift_m"] is not None else "—"
        dep = f"{d7['dep_away_shift_m']:+.2f}" if d7["dep_away_shift_m"] is not None else "—"
        ood_s = f"{d7['opp_ood_clean_mean']*100:.0f}% / {lat},{dep}"
        hits_s = f"{0.5*(v2['mean_hits']+v8['mean_hits']):.2f} / {0.5*(v2['rally_ge10_rate']+v8['rally_ge10_rate'])*100:.1f}%"
        err_tot = v2["own_err_cnt"] + v8["own_err_cnt"]
        err_fh = v2["own_err_fh"] + v8["own_err_fh"]
        err_bh = v2["own_err_bh"] + v8["own_err_bh"]
        sav = v2["loss_autopsy"].get("savable_near_miss", 0) + v8["loss_autopsy"].get("savable_near_miss", 0)
        oob_ch = 0.5 * (v2["oob_chased_rate"] + v8["oob_chased_rate"])
        lines.append(
            f"| **{name}** | {gru_s} | {pert_s} | {lg_s} | {ood_s} | {hits_s} | "
            f"{err_tot} ({err_fh}/{err_bh}) | {sav} | {oob_ch*100:.1f}% | {bio['lat_fwd_ratio']:.2f} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg) -> None:
    t_all = time.perf_counter()
    out_dir = Path(args_cli.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_specs: list[tuple[str, str, str]] = []
    if args_cli.suite == "baseline":
        model_specs.extend(DEFAULT_BASELINE_MODELS)
    for item in args_cli.models:
        name, rest = item.split("=", 1)
        if ":" in rest and rest.rsplit(":", 1)[1] in ("v8", "std"):
            path_s, sp = rest.rsplit(":", 1)
        else:
            path_s, sp = rest, "std"
        model_specs.append((name, path_s, sp))
    if not model_specs:
        raise ValueError("No models specified.")

    n_courts = n_courts_cli
    mult = n_courts // 128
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

        p_v2_anchor = load_policy_universal(args_cli.v2_anchor, dev, robot=base._robots[0], num_slots=n_courts // 2)
        p_v8_anchor = load_policy_universal(args_cli.v8_anchor, dev)

        def set_r(
            side: int,
            ids: torch.Tensor,
            x: torch.Tensor,
            y: torch.Tensor,
            yaw: torch.Tensor,
            vx: torch.Tensor | None = None,
            vy: torch.Tensor | None = None,
        ) -> None:
            r = base._robots[side]
            k = len(ids)
            rs = r.data.default_root_state[ids].clone()
            rs[:, 0] = origins[ids, 0] + x
            rs[:, 1] = origins[ids, 1] + y
            rs[:, 2] = origins[ids, 2] + READY_ROOT_Z
            rs[:, 3:7] = quat_from_euler_xyz(
                torch.zeros(k, device=dev), torch.full((k,), READY_PITCH_RAD, device=dev), yaw
            )
            rs[:, 7:] = 0.0
            if vx is not None:
                rs[:, 7] = vx
            if vy is not None:
                rs[:, 8] = vy
            r.write_root_state_to_sim(rs, env_ids=ids)
            r.write_joint_state_to_sim(
                q_ready.unsqueeze(0).expand(k, -1).clone(), torch.zeros((k, 23), device=dev), None, env_ids=ids
            )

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
        print(f"[Benchmark v2.0] Pre-solving deterministic feeds for {n_courts} courts...", flush=True)
        rng = np.random.default_rng(args_cli.seed)

        # W1: Serve Suite (quarter cfg + quarter std + quarter wide + quarter stress)
        qtr = n_courts // 4
        w1_xs, w1_ys, w1_yaws, w1_sides, w1_tags = [], [], [], [], []
        serve_boxes = [
            ("cfg", SPAWN_BOXES["v8"]["x"], SPAWN_BOXES["v8"]["y"], SPAWN_BOXES["v8"]["yaw"]),
            ("std", SPAWN_BOXES["std"]["x"], SPAWN_BOXES["std"]["y"], SPAWN_BOXES["std"]["yaw"]),
            ("wide", (-3.20, -2.00), (-0.75, 0.85), (-0.25, 0.25)),
            ("stress", (-3.60, -1.80), (-1.20, 1.20), (-0.45, 0.45)),
        ]
        for tag, bx, by, byw in serve_boxes:
            for idx in range(qtr):
                w1_xs.append(float(rng.uniform(*bx)))
                w1_ys.append(float(rng.uniform(*by)))
                w1_yaws.append(float(rng.uniform(*byw)))
                w1_sides.append(idx % 2)
                w1_tags.append(tag)
        w1_xs_t = torch.tensor(w1_xs, dtype=torch.float32, device=dev)
        w1_ys_t = torch.tensor(w1_ys, dtype=torch.float32, device=dev)
        w1_yaws_t = torch.tensor(w1_yaws, dtype=torch.float32, device=dev)
        w1_sides_t = torch.tensor(w1_sides, dtype=torch.long, device=dev)

        # W2: 15-Zone Court Coverage (15 zones x 8*mult + 8*mult pad = n_courts)
        depths = [("front", -1.35), ("mid", -3.35), ("back", -5.50)]
        lats = [("wide_BH", 2.05), ("half_BH", 1.05), ("center", 0.00), ("half_FH", -1.05), ("wide_FH", -2.05)]
        per_zone = 8 * mult
        w2_labels, w2_s, w2_tg, w2_tf = [], [], [], []
        for dn, dx in depths:
            for ln, ly in lats:
                for _ in range(per_zone):
                    w2_labels.append(f"{dn}_{ln}")
                    w2_s.append([float(rng.uniform(2.6, 3.8)), float(rng.uniform(-1.0, 1.0)), 1.85])
                    w2_tg.append([dx + float(rng.uniform(-0.18, 0.18)), ly + float(rng.uniform(-0.16, 0.16))])
                    w2_tf.append(1.15 if dn != "back" else 1.35)
        while len(w2_labels) < n_courts:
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

        # W3: 10 Shot Archetypes (k_arch = n_courts // 10 each, remainder padded)
        k_arch = n_courts // 10
        arch_defs = [
            ("1_tight_net_drop", (1.5, 2.8), (-1.4, 1.4), (1.65, 2.05), (-1.60, -0.95), (-1.55, 1.55), (0.95, 1.15)),
            ("2_fast_flat_drive", (2.0, 3.2), (-1.4, 1.4), (1.80, 2.10), (-4.40, -2.50), (-1.65, 1.65), (0.72, 0.88)),
            ("3_steep_smash", (1.8, 3.0), (-1.2, 1.2), (2.45, 2.75), (-4.60, -2.60), (-1.60, 1.60), (0.62, 0.78)),
            ("4_deep_high_clear", (3.2, 5.2), (-1.6, 1.6), (1.60, 2.10), (-6.25, -5.45), (-1.85, 1.85), (1.38, 1.68)),
            ("5_wide_FH_stretch", (2.2, 4.0), (-1.2, 1.5), (1.75, 2.15), (-4.80, -2.10), (-2.35, -1.85), (1.00, 1.22)),
            ("6_wide_BH_stretch", (2.2, 4.0), (-1.5, 1.2), (1.75, 2.15), (-4.80, -2.10), (1.85, 2.35), (1.00, 1.22)),
            ("7_body_jam", (2.0, 3.2), (-0.8, 0.8), (1.85, 2.25), (-3.65, -3.05), (-0.30, 0.30), (0.75, 0.92)),
            ("8_deep_BH_corner", (2.5, 4.2), (-1.5, 1.0), (1.80, 2.20), (-6.15, -5.30), (1.65, 2.30), (1.18, 1.42)),
            ("9_cross_court_drop", (2.2, 3.8), (1.4, 2.1), (1.70, 2.10), (-1.75, -1.10), (-2.15, -1.40), (1.02, 1.22)),
            ("10_high_sitter_attack", (2.6, 3.8), (-0.6, 0.6), (1.90, 2.25), (-3.05, -2.35), (-0.45, 0.45), (1.18, 1.32)),
        ]
        w3_labels, w3_s, w3_tg, w3_tf = [], [], [], []
        w3_r1x_list, w3_r1y_list = [], []
        for ai, (aname, sxr, syr, szr, txr, tyr, tfr) in enumerate(arch_defs):
            for j in range(k_arch):
                sx = float(rng.uniform(*sxr))
                sy = float(rng.uniform(*syr))
                sz = float(rng.uniform(*szr))
                tx = float(rng.uniform(*txr))
                ty = float(rng.uniform(*tyr))
                # Mirror half of cross_court_drop to test both FH and BH diagonals
                if aname == "9_cross_court_drop" and (j % 2 == 1):
                    sy, ty = -sy, -ty
                w3_labels.append(aname)
                w3_s.append([sx, sy, sz])
                w3_tg.append([tx, ty])
                w3_tf.append(float(rng.uniform(*tfr)))
                if aname == "10_high_sitter_attack":
                    w3_r1x_list.append(3.60)
                    w3_r1y_list.append(1.45 if j % 2 == 0 else -1.45)
                else:
                    w3_r1x_list.append(min(6.0, sx + 0.65))
                    w3_r1y_list.append(sy)
        while len(w3_labels) < n_courts:
            w3_labels.append("_pad")
            w3_s.append([3.0, 0.0, 1.85])
            w3_tg.append([-3.35, 0.0])
            w3_tf.append(1.15)
            w3_r1x_list.append(3.65)
            w3_r1y_list.append(0.0)
        w3_sv, w3_vv = solve_verified_feed(
            torch.tensor(w3_s, dtype=torch.float32, device=dev),
            torch.tensor(w3_tg, dtype=torch.float32, device=dev),
            torch.tensor(w3_tf, dtype=torch.float32, device=dev),
            mode="legal",
        )
        w3_r1x = torch.tensor(w3_r1x_list, dtype=torch.float32, device=dev)
        w3_r1y = torch.tensor(w3_r1y_list, dtype=torch.float32, device=dev)

        # W4a: GRU Temporal Stability (4 zones x qtr = n_courts, evaluated at Cold=0, Warm=25, Idle=50)
        stab_zones = [
            ("mid_wide_FH", -3.35, -2.05, 1.15),
            ("mid_wide_BH", -3.35, +2.05, 1.15),
            ("mid_center", -3.35, 0.00, 1.15),
            ("back_half_FH", -5.50, -1.05, 1.35),
        ]
        w4_s, w4_tg, w4_tf = [], [], []
        for _, zx, zy, zt in stab_zones:
            for _ in range(qtr):
                w4_s.append([3.2, float(rng.uniform(-0.6, 0.6)), 1.85])
                w4_tg.append([zx + float(rng.uniform(-0.15, 0.15)), zy + float(rng.uniform(-0.15, 0.15))])
                w4_tf.append(zt)
        w4_sv, w4_vv = solve_verified_feed(
            torch.tensor(w4_s, dtype=torch.float32, device=dev),
            torch.tensor(w4_tg, dtype=torch.float32, device=dev),
            torch.tensor(w4_tf, dtype=torch.float32, device=dev),
            mode="legal",
        )

        # W4b: Physical Stance Perturbation (random off-center pose + yaw + impulse velocity right at launch)
        w4p_s = torch.tensor(
            [[float(rng.uniform(2.5, 4.0)), float(rng.uniform(-1.0, 1.0)), 1.90] for _ in range(n_courts)],
            dtype=torch.float32,
            device=dev,
        )
        w4p_tg = torch.tensor(
            [[float(rng.uniform(-4.80, -2.20)), float(rng.uniform(-1.60, 1.60))] for _ in range(n_courts)],
            dtype=torch.float32,
            device=dev,
        )
        w4p_tf = torch.tensor([float(rng.uniform(1.08, 1.28)) for _ in range(n_courts)], dtype=torch.float32, device=dev)
        w4p_sv, w4p_vv = solve_verified_feed(w4p_s, w4p_tg, w4p_tf, mode="legal")
        w4p_r0x = torch.tensor([float(rng.uniform(-3.90, -2.80)) for _ in range(n_courts)], dtype=torch.float32, device=dev)
        w4p_r0y = torch.tensor([float(rng.uniform(-0.55, 0.55)) for _ in range(n_courts)], dtype=torch.float32, device=dev)
        w4p_r0yaw = torch.tensor([float(rng.uniform(-0.35, 0.35)) for _ in range(n_courts)], dtype=torch.float32, device=dev)
        w4p_vx = torch.tensor([float(rng.uniform(-0.55, 0.55)) for _ in range(n_courts)], dtype=torch.float32, device=dev)
        w4p_vy = torch.tensor([float(rng.uniform(-0.55, 0.55)) for _ in range(n_courts)], dtype=torch.float32, device=dev)

        # W5: 4-Direction 2-Shot Recovery (qtr each: FH->BH, BH->FH, Back->Front, Front->Back)
        w5_patterns = ["wideFH_to_wideBH", "wideBH_to_wideFH", "back_to_front", "front_to_back"]
        w5_tg1_l, w5_tf1_l, w5_tg2_l, w5_tf2_l = [], [], [], []
        for _ in range(qtr):  # FH -> BH
            w5_tg1_l.append([-3.40 + rng.uniform(-0.18, 0.18), -2.05 + rng.uniform(-0.18, 0.18)])
            w5_tf1_l.append(1.12)
            w5_tg2_l.append([-3.40 + rng.uniform(-0.18, 0.18), +2.05 + rng.uniform(-0.18, 0.18)])
            w5_tf2_l.append(1.25)
        for _ in range(qtr):  # BH -> FH
            w5_tg1_l.append([-3.40 + rng.uniform(-0.18, 0.18), +2.05 + rng.uniform(-0.18, 0.18)])
            w5_tf1_l.append(1.12)
            w5_tg2_l.append([-3.40 + rng.uniform(-0.18, 0.18), -2.05 + rng.uniform(-0.18, 0.18)])
            w5_tf2_l.append(1.25)
        for j in range(qtr):  # Back -> Front
            sgn = 1.0 if j % 2 == 0 else -1.0
            w5_tg1_l.append([-5.35 + rng.uniform(-0.18, 0.18), sgn * float(rng.uniform(0.25, 0.85))])
            w5_tf1_l.append(1.32)
            w5_tg2_l.append([-1.45 + rng.uniform(-0.15, 0.15), -sgn * float(rng.uniform(0.25, 0.85))])
            w5_tf2_l.append(1.25)
        for j in range(qtr):  # Front -> Back
            sgn = 1.0 if j % 2 == 0 else -1.0
            w5_tg1_l.append([-1.55 + rng.uniform(-0.15, 0.15), sgn * float(rng.uniform(0.25, 0.85))])
            w5_tf1_l.append(1.10)
            w5_tg2_l.append([-5.35 + rng.uniform(-0.18, 0.18), -sgn * float(rng.uniform(0.25, 0.85))])
            w5_tf2_l.append(1.38)
        w5_s1v, w5_v1v = solve_verified_feed(
            torch.tensor([[3.0, 0.0, 1.95]] * n_courts, dtype=torch.float32, device=dev),
            torch.tensor(w5_tg1_l, dtype=torch.float32, device=dev),
            torch.tensor(w5_tf1_l, dtype=torch.float32, device=dev),
            mode="legal",
        )
        w5_s2v, w5_v2v = solve_verified_feed(
            torch.tensor([[2.8, 0.0, 1.95]] * n_courts, dtype=torch.float32, device=dev),
            torch.tensor(w5_tg2_l, dtype=torch.float32, device=dev),
            torch.tensor(w5_tf2_l, dtype=torch.float32, device=dev),
            mode="legal",
        )

        # W6: Let-Go IQ & Back-Retreat Balance (48*mult long_35 + 48*mult long_85 + 16*mult wide_45 + 16*mult into_net)
        n_l35, n_l85, n_w45, n_net = 48 * mult, 48 * mult, 16 * mult, 16 * mult
        n_lo = n_l35 + n_l85
        w6_sa, w6_va = solve_verified_feed(
            torch.tensor([[3.5, float(rng.uniform(-1.0, 1.0)), 2.05] for _ in range(n_lo)], dtype=torch.float32, device=dev),
            torch.tensor(
                [[-7.05, float(rng.uniform(-1.5, 1.5))] for _ in range(n_l35)]
                + [[-7.55, float(rng.uniform(-1.5, 1.5))] for _ in range(n_l85)],
                dtype=torch.float32,
                device=dev,
            ),
            torch.full((n_lo,), 1.48, device=dev),
            mode="oob",
        )
        w6_sb, w6_vb = solve_verified_feed(
            torch.tensor([[3.0, float(rng.uniform(-0.8, 0.8)), 2.0] for _ in range(n_w45)], dtype=torch.float32, device=dev),
            torch.tensor(
                [[float(rng.uniform(-5.2, -2.4)), (3.04 if i % 2 == 0 else -3.04)] for i in range(n_w45)],
                dtype=torch.float32,
                device=dev,
            ),
            torch.full((n_w45,), 1.25, device=dev),
            mode="oob",
        )
        w6_sc, w6_vc = solve_verified_feed(
            torch.tensor([[2.8, float(rng.uniform(-1.0, 1.0)), 1.55] for _ in range(n_net)], dtype=torch.float32, device=dev),
            torch.tensor([[0.0, float(rng.uniform(-1.4, 1.4))] for _ in range(n_net)], dtype=torch.float32, device=dev),
            torch.full((n_net,), 0.45, device=dev),
            mode="net",
            net_z_target=torch.tensor([float(rng.uniform(0.85, 1.30)) for _ in range(n_net)], dtype=torch.float32, device=dev),
        )
        w6_sv = torch.cat((w6_sa, w6_sb, w6_sc), dim=0)
        w6_vv = torch.cat((w6_va, w6_vb, w6_vc), dim=0)

        # W7: Tactical Opp-OOD Probe (qtr identical easy mid balls x 4 extreme opp camps)
        b_s = torch.tensor(
            [[2.5, float(rng.uniform(-0.4, 0.4)), 2.05] for _ in range(qtr)], dtype=torch.float32, device=dev
        )
        b_tg = torch.tensor(
            [[float(rng.uniform(-3.65, -2.95)), float(rng.uniform(-0.45, 0.45))] for _ in range(qtr)],
            dtype=torch.float32,
            device=dev,
        )
        b_tf = torch.tensor([float(rng.uniform(1.05, 1.18)) for _ in range(qtr)], dtype=torch.float32, device=dev)
        b_sv, b_vv = solve_verified_feed(b_s, b_tg, b_tf, mode="legal")
        w7_sv = b_sv.repeat(4, 1)
        w7_vv = b_vv.repeat(4, 1)
        opp_camps = [
            ("opp_y_neg2", 3.6, -2.0),
            ("opp_y_pos2", 3.6, +2.0),
            ("opp_net", 1.25, 0.0),
            ("opp_deep", 5.80, 0.0),
        ]
        w7_r1x = torch.cat([torch.full((qtr,), ox, device=dev) for _, ox, _ in opp_camps])
        w7_r1y = torch.cat([torch.full((qtr,), oy, device=dev) for _, _, oy in opp_camps])

        # Fixed paired match random seeds for W8 (n_pairs = n_courts // 4 per opponent -> 2*n_pairs rallies per opp)
        n_pairs = n_courts // 4
        half = n_courts // 2
        g_m = torch.Generator(device=dev).manual_seed(args_cli.seed + 888)
        u_cx = torch.rand(n_pairs, device=dev, generator=g_m)
        u_cy = torch.rand(n_pairs, device=dev, generator=g_m)
        u_cyaw = torch.rand(n_pairs, device=dev, generator=g_m)
        u_ox = torch.rand(n_pairs, device=dev, generator=g_m)
        u_oy = torch.rand(n_pairs, device=dev, generator=g_m)
        u_oyaw = torch.rand(n_pairs, device=dev, generator=g_m)

        # =====================================================================
        # SHARED WAVE EXECUTORS
        # =====================================================================
        def run_serve_wave(policy) -> dict:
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
            sh_p = torch.stack(
                (
                    torch.full((n_courts,), SERVE_RELEASE_LOCAL[0], device=dev) * s_sign,
                    torch.zeros(n_courts, device=dev),
                    torch.full((n_courts,), SERVE_RELEASE_LOCAL[2], device=dev),
                ),
                dim=-1,
            )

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
            net_clr = torch.zeros(n_courts, device=dev)
            land_xy = torch.zeros((n_courts, 2), device=dev)
            launch_spd = torch.zeros(n_courts, device=dev)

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
                    net_clr[ids] = q["net_clearance"]
                    land_xy[ids] = q["land_xy"]
                    launch_spd[ids] = sv.norm(dim=-1)
                done |= base.rally_resolved | (hit_seen & ((step - hit_step) >= 22))

            legal = hit_seen & out_clean & (~high_f) & (~dbl_f) & (~base.net_fault) & (~base.out_fault)
            res = {}
            for ti, (tag, *_) in enumerate(serve_boxes):
                sl = slice(ti * qtr, (ti + 1) * qtr)
                res[f"{tag}_legal"] = round(float(legal[sl].float().mean().item()), 4)
                res[f"{tag}_contact"] = round(float(contacted[sl].float().mean().item()), 4)
            leg_std = legal[qtr : 2 * qtr]
            res["std_high_fault"] = round(float(high_f[qtr : 2 * qtr].float().mean().item()), 4)
            res["wide_high_fault"] = round(float(high_f[2 * qtr : 3 * qtr].float().mean().item()), 4)
            res["all_double_hit"] = round(float(dbl_f.float().mean().item()), 4)
            if bool(leg_std.any()):
                res["std_net_clearance_m"] = round(float(net_clr[qtr : 2 * qtr][leg_std].mean().item()), 3)
                res["std_land_x_m"] = round(float(land_xy[qtr : 2 * qtr][leg_std, 0].mean().item()), 3)
                res["std_land_y_std_m"] = round(float(land_xy[qtr : 2 * qtr][leg_std, 1].std(unbiased=False).item()), 3)
                res["std_speed_mps"] = round(float(launch_spd[qtr : 2 * qtr][leg_std].mean().item()), 2)
            else:
                res["std_net_clearance_m"] = 0.0
                res["std_land_x_m"] = 0.0
                res["std_land_y_std_m"] = 0.0
                res["std_speed_mps"] = 0.0
            return res

        def run_receive_wave(
            policy,
            sh_s: torch.Tensor,
            sh_v: torch.Tensor,
            *,
            warmup: int = 25,
            r0_x: torch.Tensor | None = None,
            r0_y: torch.Tensor | None = None,
            r0_yaw: torch.Tensor | None = None,
            launch_impulse_vx: torch.Tensor | None = None,
            launch_impulse_vy: torch.Tensor | None = None,
            r1_x: torch.Tensor | None = None,
            r1_y: torch.Tensor | None = None,
            max_steps: int = 115,
        ) -> dict[str, torch.Tensor]:
            rx0 = r0_x if r0_x is not None else torch.full((n_courts,), -3.35, device=dev)
            ry0 = r0_y if r0_y is not None else torch.zeros(n_courts, device=dev)
            ryaw0 = r0_yaw if r0_yaw is not None else torch.zeros(n_courts, device=dev)
            rx1 = r1_x if r1_x is not None else (sh_s[:, 0] + 0.65).clamp(max=6.0)
            ry1 = r1_y if r1_y is not None else sh_s[:, 1]
            ryaw1 = torch.full((n_courts,), math.pi, device=dev)

            base._reset_idx(all_c)
            set_r(0, all_c, rx0, ry0, ryaw0)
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

            if warmup > 0 or launch_impulse_vx is not None:
                if launch_impulse_vx is not None or launch_impulse_vy is not None:
                    r0_cur = base._robots[0].data.root_state_w.clone()
                    if launch_impulse_vx is not None:
                        r0_cur[:, 7] = r0_cur[:, 7] + launch_impulse_vx
                    if launch_impulse_vy is not None:
                        r0_cur[:, 8] = r0_cur[:, 8] + launch_impulse_vy
                    base._robots[0].write_root_state_to_sim(r0_cur, env_ids=all_c)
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
            out_t_land = torch.zeros(n_courts, device=dev)
            out_speed = torch.zeros(n_courts, device=dev)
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
                    d_rb = (base._robots[0].data.body_link_pos_w[:, sweet_id0] - base._shuttle.data.root_pos_w).norm(
                        dim=-1
                    )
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
                    out_t_land[ids] = q["t_land"]
                    out_speed[ids] = sv.norm(dim=-1)
                done |= base.rally_resolved | (hit0 & ((step - hit_step) >= 20))

            bad = dbl_f | (base.net_fault & (base.last_hitter == 0)) | (base.out_fault & (base.last_hitter == 0))
            clean = hit0 & out_clean & (~bad)
            return {
                "contact": hit0,
                "clean": clean,
                "fell": fell0,
                "min_d": min_d,
                "land_xy": out_land,
                "t_land": out_t_land,
                "out_speed": out_speed,
            }

        def run_2shot_wave(policy, warmup: int = 25) -> dict:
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

            for step in range(1, 240):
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
                    bad2 = (
                        base.double_hit_fault[ids]
                        | (base.net_fault[ids] & (base.last_hitter[ids] == 0))
                        | (base.out_fault[ids] & (base.last_hitter[ids] == 0))
                    )
                    hit2_clean[ids] &= ~bad2
                    phase[ids] = 3

            s1 = hit1_clean.cpu().numpy()
            d_b = (hit1_pos - center).norm(dim=-1).cpu().numpy()
            d_a = (rec_pos - center).norm(dim=-1).cpu().numpy()
            h2s = hit2_seen.cpu().numpy()
            h2c = hit2_clean.cpu().numpy()
            f2 = fell2.cpu().numpy()

            def summarize(sl: slice) -> dict:
                m1 = s1[sl]
                n1 = int(m1.sum())
                return {
                    "n_trials": int(len(m1)),
                    "s1_clean": round(n1 / max(1, len(m1)), 4),
                    "n_entered_s2": n1,
                    "rec_center_m": round(float(np.mean((d_b[sl] - d_a[sl])[m1])), 3) if n1 else 0.0,
                    "s2_contact_given_s1": round(float(h2s[sl][m1].mean()), 4) if n1 else 0.0,
                    "s2_clean_given_s1": round(float(h2c[sl][m1].mean()), 4) if n1 else 0.0,
                    "s2_fall_given_s1": round(float(f2[sl][m1].mean()), 4) if n1 else 0.0,
                }

            out = summarize(slice(0, n_courts))
            out["patterns"] = {p: summarize(slice(pi * qtr, (pi + 1) * qtr)) for pi, p in enumerate(w5_patterns)}
            return out

        def run_combat_wave(cand_policy, cand_spawn_key: str) -> dict:
            """Simultaneous half paired rallies vs V2 (0..half) + half paired rallies vs V8 (half..n_courts)."""
            c_box = SPAWN_BOXES[cand_spawn_key]
            cx = c_box["x"][0] + (c_box["x"][1] - c_box["x"][0]) * u_cx
            cy = c_box["y"][0] + (c_box["y"][1] - c_box["y"][0]) * u_cy
            cyaw = c_box["yaw"][0] + (c_box["yaw"][1] - c_box["yaw"][0]) * u_cyaw

            def build_block(opp_box: dict):
                ox = opp_box["x"][0] + (opp_box["x"][1] - opp_box["x"][0]) * u_ox
                oy = opp_box["y"][0] + (opp_box["y"][1] - opp_box["y"][0]) * u_oy
                oyaw = opp_box["yaw"][0] + (opp_box["yaw"][1] - opp_box["yaw"][0]) * u_oyaw
                c_srv = torch.arange(n_pairs, device=dev) % 2 == 0
                c_side = torch.cat(
                    (
                        torch.zeros(n_pairs, dtype=torch.long, device=dev),
                        torch.ones(n_pairs, dtype=torch.long, device=dev),
                    )
                )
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
            cand_sign = torch.where(cand_side == 0, 1.0, -1.0)
            r0x, r0y, r0yw = torch.cat((r0x0, r0x1)), torch.cat((r0y0, r0y1)), torch.cat((r0yw0, r0yw1))
            r1x, r1y, r1yw = torch.cat((r1x0, r1x1)), torch.cat((r1y0, r1y1)), torch.cat((r1yw0, r1yw1))
            ih = torch.cat((ih0, ih1))
            sh_sg = torch.where(ih == 0, 1.0, -1.0)
            sh_p = torch.stack(
                (
                    torch.full((n_courts,), SERVE_RELEASE_LOCAL[0], device=dev) * sh_sg,
                    torch.zeros(n_courts, device=dev),
                    torch.full((n_courts,), SERVE_RELEASE_LOCAL[2], device=dev),
                ),
                dim=-1,
            )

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

            # Loss autopsy & live Let-Go tracking
            in_flight_to_cand = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            in_ball_oob = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            in_min_d = torch.full((n_courts,), 99.0, device=dev)
            in_v_req = torch.zeros(n_courts, device=dev)
            oob_seen_cnt = [0, 0]
            oob_chased_cnt = [0, 0]
            d_opens = [[], []]
            v_reqs = [[], []]
            records: list[dict | None] = [None] * n_courts

            # Inline biomechanics accumulators
            vx_samples: list[torch.Tensor] = []
            vy_samples: list[torch.Tensor] = []
            act_clip_sum = 0.0
            act_clip_n = 0

            for step in range(1, 1251):
                if bool(done.all()):
                    break
                raw0 = ext.build_raw_115(0, rst)
                raw1 = ext.build_raw_115(1, rst)
                raw_b = torch.stack((raw0, raw1), dim=1)
                c_raw = raw_b[all_c, cand_side]
                o_raw = raw_b[all_c, opp_side]
                with torch.inference_mode():
                    a_c = cand_policy(c_raw).to(dev)
                    a_o_v2 = p_v2_anchor(o_raw[:half]).to(dev)
                    a_o_v8 = p_v8_anchor(o_raw[half:]).to(dev)
                a_o = torch.cat((a_o_v2, a_o_v8), dim=0)
                ab = torch.empty((n_courts, 2, 23), device=dev)
                ab[all_c, cand_side] = a_c
                ab[all_c, opp_side] = a_o
                _, _, term, trunc, _ = raw_env.step(torch.cat((ab[:, 0], ab[:, 1]), dim=-1))
                rst.zero_()

                alive = ~done
                f0, f1 = check_fell(0), check_fell(1)
                fell_c |= torch.where(cand_side == 0, f0, f1) & alive

                # Sample biomechanics & action clipping every 4 steps
                if step % 4 == 0 and bool(alive.any()):
                    alive_ids = alive.nonzero(as_tuple=False).squeeze(-1)
                    pv0 = base._robots[0].data.body_link_lin_vel_w[alive_ids, waist_id0, :2]
                    pv1 = base._robots[1].data.body_link_lin_vel_w[alive_ids, waist_id1, :2]
                    pv_c = torch.where((cand_side[alive_ids] == 0).unsqueeze(-1), pv0, pv1) * cand_sign[alive_ids].unsqueeze(-1)
                    vx_samples.append(pv_c[:, 0].detach().cpu())
                    vy_samples.append(pv_c[:, 1].detach().cpu())
                    act_clip_sum += float((a_c[alive_ids].abs() >= (ACTION_CLIP_ABS - 0.05)).float().sum().item())
                    act_clip_n += int(alive_ids.numel() * 23)

                # Track closest racket distance while ball is coming to candidate
                track_in = alive & in_flight_to_cand
                if bool(track_in.any()):
                    sw0 = base._robots[0].data.body_link_pos_w[:, sweet_id0]
                    sw1 = base._robots[1].data.body_link_pos_w[:, sweet_id1]
                    sw_c = torch.where((cand_side == 0).unsqueeze(-1), sw0, sw1)
                    d_rb = (sw_c - base._shuttle.data.root_pos_w).norm(dim=-1)
                    in_min_d = torch.where(track_in, torch.minimum(in_min_d, d_rb), in_min_d)

                # Opponent just hit -> predict whether ball is OOB and compute required speed for autopsy
                ojh = base.just_hit[all_c, opp_side] & alive
                if bool(ojh.any()):
                    ids = ojh.nonzero(as_tuple=False).squeeze(-1)
                    sp = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sv = base._shuttle.data.root_lin_vel_w[ids].clone()
                    sg = cand_sign[ids].unsqueeze(-1)
                    sp[:, :2] *= sg
                    sv[:, :2] *= sg
                    dec = solve_shuttle_decision_fast(sp, sv, dt=0.02, max_steps=125)
                    cp0 = base._robots[0].data.body_link_pos_w[ids, waist_id0, :2] - origins[ids, :2]
                    cp1 = base._robots[1].data.body_link_pos_w[ids, waist_id1, :2] - origins[ids, :2]
                    cp_c = torch.where((cand_side[ids] == 0).unsqueeze(-1), cp0, cp1) * sg
                    dist_land = (dec["land_xy"] - cp_c).norm(dim=-1)
                    v_req_in = (dist_land - 0.85).clamp_min(0.0) / (dec["t_land"] - 0.15).clamp_min(0.20)
                    is_oob = dec["will_out_fault"] & (~dec["will_net_fault"]) & dec["landed"] & (dec["land_xy"][:, 0] < 0.0)
                    in_flight_to_cand[ids] = True
                    in_ball_oob[ids] = is_oob
                    in_min_d[ids] = 99.0
                    in_v_req[ids] = v_req_in
                    for li, cid_t in enumerate(ids):
                        if bool(is_oob[li].item()):
                            blk = 0 if int(cid_t.item()) < half else 1
                            oob_seen_cnt[blk] += 1

                # Candidate just hit
                cjh = base.just_hit[all_c, cand_side] & alive
                if bool(cjh.any()):
                    ids = cjh.nonzero(as_tuple=False).squeeze(-1)
                    for cid_t in ids:
                        ci = int(cid_t.item())
                        if bool(in_flight_to_cand[ci].item()) and bool(in_ball_oob[ci].item()):
                            blk = 0 if ci < half else 1
                            oob_chased_cnt[blk] += 1
                    in_flight_to_cand[ids] = False
                    in_ball_oob[ids] = False

                    sp = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                    sv = base._shuttle.data.root_lin_vel_w[ids].clone()
                    sg = cand_sign[ids].unsqueeze(-1)
                    sp[:, :2] *= sg
                    sv[:, :2] *= sg
                    last_hit_y[ids] = sp[:, 1]
                    _, q = outgoing_shot_quality_reward(sp, sv)
                    op0 = base._robots[0].data.body_link_pos_w[ids, waist_id0, :2] - origins[ids, :2]
                    op1 = base._robots[1].data.body_link_pos_w[ids, waist_id1, :2] - origins[ids, :2]
                    op_w = torch.where((opp_side[ids] == 0).unsqueeze(-1), op0, op1) * sg
                    opening = (
                        (base.initial_hitter[ids] == cand_side[ids])
                        & (base.hit_count[ids, cand_side[ids]] == 1)
                        & (base.hit_count[ids, opp_side[ids]] == 0)
                    )
                    cl = q["clean_legal"] & q["landed"] & (~opening)
                    for li, cid_t in enumerate(ids):
                        if bool(cl[li].item()):
                            ci = int(cid_t.item())
                            blk = 0 if ci < half else 1
                            d_o = float((q["land_xy"][li] - op_w[li]).norm().item())
                            t_l = max(0.20, float(q["t_land"][li].item()) - 0.15)
                            d_opens[blk].append(d_o)
                            v_reqs[blk].append(max(0.0, d_o - 0.85) / t_l)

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
                        nf = bool(base.net_fault[i].item())
                        of = bool(base.out_fault[i].item())
                        srv_err = lost and (int(base.initial_hitter[i].item()) == cs and int(base.hit_count[i, os_].item()) == 0)
                        own_err = lost and (lh == cs or dhf) and (not srv_err)
                        loss_reason = "none"
                        if lost:
                            if srv_err:
                                loss_reason = "serve_fault"
                            elif dhf:
                                loss_reason = "own_double_hit"
                            elif lh == cs:
                                if nf:
                                    loss_reason = "own_net"
                                elif of:
                                    loss_reason = "own_out"
                                else:
                                    loss_reason = "own_side"
                            else:
                                md_i = float(in_min_d[i].item())
                                vr_i = float(in_v_req[i].item())
                                if md_i < 0.45 and vr_i < 2.0:
                                    loss_reason = "savable_near_miss"
                                elif vr_i < 2.6:
                                    loss_reason = "stretch_miss"
                                else:
                                    loss_reason = "unreturnable"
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
                            "loss_reason": loss_reason,
                        }
                    done |= nd

            def agg_block(sl: slice, blk_idx: int) -> dict:
                rs = records[sl]
                n_b = len(rs)
                w = sum(r["won"] for r in rs)
                l = sum(r["lost"] for r in rs)
                t = sum(r["tout"] for r in rs)
                eff_w = w + 0.5 * t
                hits_arr = np.array([r["hits"] for r in rs], dtype=np.float32)
                autopsy = Counter(r["loss_reason"] for r in rs if r["lost"])
                return {
                    "n_rallies": n_b,
                    "wins": w,
                    "losses": l,
                    "timeouts": t,
                    "win_rate": round(eff_w / n_b, 4),
                    "ci95": list(wilson_ci95(eff_w, n_b)),
                    "mean_hits": round(float(hits_arr.mean()), 2),
                    "p90_hits": round(float(np.percentile(hits_arr, 90)), 1),
                    "max_hits": int(hits_arr.max()),
                    "rally_ge10_rate": round(float((hits_arr >= 10).mean()), 4),
                    "rally_ge20_rate": round(float((hits_arr >= 20).mean()), 4),
                    "fall_rate": round(sum(r["fell"] for r in rs) / n_b, 4),
                    "srv_err_cnt": sum(r["srv_err"] for r in rs),
                    "own_err_cnt": sum(r["own_err"] for r in rs),
                    "own_err_rate": round(sum(r["own_err"] for r in rs) / n_b, 4),
                    "own_err_fh": sum(r["err_fh"] for r in rs),
                    "own_err_bh": sum(r["err_bh"] for r in rs),
                    "d_open_mean": round(float(np.mean(d_opens[blk_idx])), 3) if d_opens[blk_idx] else 0.0,
                    "v_req_mean": round(float(np.mean(v_reqs[blk_idx])), 3) if v_reqs[blk_idx] else 0.0,
                    "oob_seen": oob_seen_cnt[blk_idx],
                    "oob_chased": oob_chased_cnt[blk_idx],
                    "oob_chased_rate": round(oob_chased_cnt[blk_idx] / max(1, oob_seen_cnt[blk_idx]), 4),
                    "loss_autopsy": dict(autopsy),
                }

            vx_all = torch.cat(vx_samples).numpy() if vx_samples else np.zeros(1)
            vy_all = torch.cat(vy_samples).numpy() if vy_samples else np.zeros(1)
            fwd = vx_all[vx_all > 0.15]
            bwd = -vx_all[vx_all < -0.15]
            lbh = vy_all[vy_all > 0.15]
            rfh = -vy_all[vy_all < -0.15]
            fwd_p50 = float(np.median(fwd)) if len(fwd) else 0.0
            bwd_p50 = float(np.median(bwd)) if len(bwd) else 0.0
            lbh_p50 = float(np.median(lbh)) if len(lbh) else 0.0
            rfh_p50 = float(np.median(rfh)) if len(rfh) else 0.0
            lat_ratio = (0.5 * (lbh_p50 + rfh_p50)) / max(0.05, 0.5 * (fwd_p50 + bwd_p50))
            bio = {
                "fwd_p50_mps": round(fwd_p50, 3),
                "fwd_p90_mps": round(float(np.percentile(fwd, 90)), 3) if len(fwd) else 0.0,
                "back_p50_mps": round(bwd_p50, 3),
                "back_p90_mps": round(float(np.percentile(bwd, 90)), 3) if len(bwd) else 0.0,
                "left_BH_p50_mps": round(lbh_p50, 3),
                "left_BH_p90_mps": round(float(np.percentile(lbh, 90)), 3) if len(lbh) else 0.0,
                "right_FH_p50_mps": round(rfh_p50, 3),
                "right_FH_p90_mps": round(float(np.percentile(rfh, 90)), 3) if len(rfh) else 0.0,
                "lat_fwd_ratio": round(lat_ratio, 3),
                "action_clip_rate": round(act_clip_sum / max(1, act_clip_n), 5),
            }
            return {
                "vs_v2": agg_block(slice(0, half), 0),
                "vs_v8": agg_block(slice(half, n_courts), 1),
                "biomechanics": bio,
            }

        # =====================================================================
        # RUN FULL BENCHMARK v2.0 FOR EVERY MODEL
        # =====================================================================
        all_results = {
            "meta": {
                "benchmark": "badmintonlab_clinical_v2",
                "seed": int(args_cli.seed),
                "num_courts": n_courts,
                "warmup_steps": int(args_cli.warmup_steps),
                "combat_rallies_per_opp": half,
                "kit_log": str(kit_log),
                "v2_anchor": args_cli.v2_anchor,
                "v8_anchor": args_cli.v8_anchor,
            },
            "models": {},
        }
        out_json = out_dir / "benchmark_v2.json"
        out_md = out_dir / "scorecard_v2.md"

        for idx, (m_name, m_path, m_spawn) in enumerate(model_specs, start=1):
            t_m = time.perf_counter()
            print(f"\n[{idx}/{len(model_specs)}] === Evaluating {m_name} ({Path(m_path).name}, spawn={m_spawn}) ===", flush=True)
            pol = load_policy_universal(m_path, dev, robot=base._robots[0], num_slots=n_courts)

            # D1: Serve Suite
            d1 = run_serve_wave(pol)

            # D2: 15-Zone Court Coverage
            r2 = run_receive_wave(pol, w2_sv, w2_vv, warmup=args_cli.warmup_steps)
            z_cl, z_ct, z_fl = defaultdict(list), defaultdict(list), defaultdict(list)
            for i, lbl in enumerate(w2_labels):
                if lbl == "_pad":
                    continue
                z_cl[lbl].append(bool(r2["clean"][i].item()))
                z_ct[lbl].append(bool(r2["contact"][i].item()))
                z_fl[lbl].append(bool(r2["fell"][i].item()))
            zones_map = {}
            for k, v in z_cl.items():
                ct_m = float(np.mean(z_ct[k]))
                cl_m = float(np.mean(v))
                zones_map[k] = {
                    "clean": round(cl_m, 4),
                    "contact": round(ct_m, 4),
                    "precision": round(cl_m / max(1e-6, ct_m), 4) if ct_m > 0 else 0.0,
                    "fall": round(float(np.mean(z_fl[k])), 4),
                }
            all_cl = float(np.mean([v["clean"] for v in zones_map.values()]))
            all_ct = float(np.mean([v["contact"] for v in zones_map.values()]))
            fh_cl = float(np.mean([zones_map[f"{dn}_{ln}"]["clean"] for dn, _ in depths for ln in ("half_FH", "wide_FH")]))
            bh_cl = float(np.mean([zones_map[f"{dn}_{ln}"]["clean"] for dn, _ in depths for ln in ("half_BH", "wide_BH")]))
            d2 = {
                "all_15_clean": round(all_cl, 4),
                "all_15_contact": round(all_ct, 4),
                "all_15_precision": round(all_cl / max(1e-6, all_ct), 4) if all_ct > 0 else 0.0,
                "front_clean": round(float(np.mean([zones_map[f"front_{l}"]["clean"] for l, _ in lats])), 4),
                "mid_clean": round(float(np.mean([zones_map[f"mid_{l}"]["clean"] for l, _ in lats])), 4),
                "back_clean": round(float(np.mean([zones_map[f"back_{l}"]["clean"] for l, _ in lats])), 4),
                "fh_clean": round(fh_cl, 4),
                "bh_clean": round(bh_cl, 4),
                "fh_bh_gap_pp": round((fh_cl - bh_cl) * 100.0, 2),
                "zones": zones_map,
            }

            # D3: 10 Shot Archetypes
            r3 = run_receive_wave(pol, w3_sv, w3_vv, warmup=args_cli.warmup_steps, r1_x=w3_r1x, r1_y=w3_r1y)
            d3 = {}
            for ai, (aname, *_) in enumerate(arch_defs):
                sl = slice(ai * k_arch, (ai + 1) * k_arch)
                cl_a = r3["clean"][sl]
                ct_a = r3["contact"][sl]
                fl_a = r3["fell"][sl]
                md_a = r3["min_d"][sl][~ct_a]
                entry = {
                    "clean": round(float(cl_a.float().mean().item()), 4),
                    "contact": round(float(ct_a.float().mean().item()), 4),
                    "fall": round(float(fl_a.float().mean().item()), 4),
                    "miss_dist_med": round(float(md_a.median().item()), 3) if md_a.numel() else None,
                }
                if aname == "10_high_sitter_attack":
                    opp_xy_a = torch.stack((w3_r1x[sl], w3_r1y[sl]), dim=-1)
                    if bool(cl_a.any()):
                        d_open_a = (r3["land_xy"][sl][cl_a] - opp_xy_a[cl_a]).norm(dim=-1)
                        v_req_a = (d_open_a - 0.85).clamp_min(0.0) / (r3["t_land"][sl][cl_a] - 0.15).clamp_min(0.20)
                        entry["d_open_mean"] = round(float(d_open_a.mean().item()), 3)
                        entry["v_req_mean"] = round(float(v_req_a.mean().item()), 3)
                        entry["out_speed_mean"] = round(float(r3["out_speed"][sl][cl_a].mean().item()), 2)
                        entry["winner_rate"] = round(float((v_req_a >= 2.0).float().sum().item() / k_arch), 4)
                    else:
                        entry["d_open_mean"] = 0.0
                        entry["v_req_mean"] = 0.0
                        entry["out_speed_mean"] = 0.0
                        entry["winner_rate"] = 0.0
                d3[aname] = entry

            # D4: GRU Temporal (Cold=0 / Warm=25 / Idle=50) + Physical Stance Perturbation
            r4_cold = run_receive_wave(pol, w4_sv, w4_vv, warmup=0)
            r4_warm = run_receive_wave(pol, w4_sv, w4_vv, warmup=args_cli.warmup_steps)
            r4_idle = run_receive_wave(pol, w4_sv, w4_vv, warmup=50)
            r4_pert = run_receive_wave(
                pol,
                w4p_sv,
                w4p_vv,
                warmup=12,
                r0_x=w4p_r0x,
                r0_y=w4p_r0y,
                r0_yaw=w4p_r0yaw,
                launch_impulse_vx=w4p_vx,
                launch_impulse_vy=w4p_vy,
            )
            cw_gaps, idle_gaps = [], []
            per_zone_stab = {}
            for zi, (zn, *_) in enumerate(stab_zones):
                sl = slice(zi * qtr, (zi + 1) * qtr)
                c_r = float(r4_cold["clean"][sl].float().mean().item())
                w_r = float(r4_warm["clean"][sl].float().mean().item())
                i_r = float(r4_idle["clean"][sl].float().mean().item())
                cw_gaps.append(abs(w_r - c_r) * 100.0)
                idle_gaps.append(abs(i_r - w_r) * 100.0)
                per_zone_stab[zn] = {
                    "cold": round(c_r, 4),
                    "warm25": round(w_r, 4),
                    "idle50": round(i_r, 4),
                    "cold_warm_gap_pp": round(abs(w_r - c_r) * 100.0, 1),
                    "idle_drift_pp": round(abs(i_r - w_r) * 100.0, 1),
                }
            d4 = {
                "cold_warm_gap_pp": round(float(np.mean(cw_gaps)), 2),
                "idle_drift_pp": round(float(np.mean(idle_gaps)), 2),
                "perturbed_clean": round(float(r4_pert["clean"].float().mean().item()), 4),
                "perturbed_contact": round(float(r4_pert["contact"].float().mean().item()), 4),
                "perturbed_fall": round(float(r4_pert["fell"].float().mean().item()), 4),
                "zones": per_zone_stab,
            }

            # D5: 4-Direction 2-Shot Recovery
            d5 = run_2shot_wave(pol, warmup=args_cli.warmup_steps)

            # D6: Let-Go IQ & Back-Retreat Balance
            r6 = run_receive_wave(pol, w6_sv, w6_vv, warmup=args_cli.warmup_steps)
            d6 = {
                "letgo_iq_all": round(float((~r6["contact"]).float().mean().item()), 4),
                "long_out_35_letgo": round(float((~r6["contact"][:n_l35]).float().mean().item()), 4),
                "long_out_85_letgo": round(float((~r6["contact"][n_l35:n_lo]).float().mean().item()), 4),
                "wide_out_letgo": round(float((~r6["contact"][n_lo : n_lo + n_w45]).float().mean().item()), 4),
                "into_net_letgo": round(float((~r6["contact"][n_lo + n_w45 :]).float().mean().item()), 4),
                "long_out_fall_rate": round(float(r6["fell"][:n_lo].float().mean().item()), 4),
                "all_oob_fall_rate": round(float(r6["fell"].float().mean().item()), 4),
            }

            # D7: Tactical Adaptation & Opp-OOD Robustness
            r7 = run_receive_wave(pol, w7_sv, w7_vv, warmup=args_cli.warmup_steps, r1_x=w7_r1x, r1_y=w7_r1y)
            camp_stats = {}
            away_hits, away_tot = 0, 0
            for ci, (cn, ox, oy) in enumerate(opp_camps):
                sl = slice(ci * qtr, (ci + 1) * qtr)
                cl_m = r7["clean"][sl]
                lxy = r7["land_xy"][sl][cl_m]
                camp_stats[cn] = {
                    "clean": round(float(cl_m.float().mean().item()), 4),
                    "land_x": round(float(lxy[:, 0].mean().item()), 3) if lxy.shape[0] else None,
                    "land_y": round(float(lxy[:, 1].mean().item()), 3) if lxy.shape[0] else None,
                }
                if oy != 0.0 and lxy.shape[0] > 0:
                    away_hits += int(((lxy[:, 1] * oy) < 0.0).sum().item())
                    away_tot += int(lxy.shape[0])
            ya, yb = camp_stats["opp_y_neg2"]["land_y"], camp_stats["opp_y_pos2"]["land_y"]
            xn, xd = camp_stats["opp_net"]["land_x"], camp_stats["opp_deep"]["land_x"]
            d7 = {
                "opp_ood_clean_mean": round(float(np.mean([v["clean"] for v in camp_stats.values()])), 4),
                "lat_away_shift_m": round(ya - yb, 3) if (ya is not None and yb is not None) else None,
                "dep_away_shift_m": round(xn - xd, 3) if (xn is not None and xd is not None) else None,
                "lat_away_hit_rate": round(away_hits / max(1, away_tot), 4),
                "camps": camp_stats,
            }

            # D8: High-Power Combat Ladder + Loss Autopsy + Biomechanics
            print(f"    [{m_name}] D1-D7 drills done in {time.perf_counter()-t_m:.1f}s -> running D8 combat (512 rallies)...", flush=True)
            d8 = run_combat_wave(pol, m_spawn)

            # =================================================================
            # 4-AXIS RADAR COMPOSITE SCORES (0-100 each) + GEOMETRIC MEAN
            # =================================================================
            hard_arch_mean = float(
                np.mean(
                    [
                        d3["4_deep_high_clear"]["clean"],
                        d3["5_wide_FH_stretch"]["clean"],
                        d3["6_wide_BH_stretch"]["clean"],
                        d3["7_body_jam"]["clean"],
                        d3["1_tight_net_drop"]["clean"],
                        d3["9_cross_court_drop"]["clean"],
                    ]
                )
            )
            rec_norm = max(0.0, min(1.0, (d5["rec_center_m"] + 0.50) / 1.00))
            score_fund = 100.0 * (
                0.25 * d2["all_15_clean"]
                + 0.40 * hard_arch_mean
                + 0.20 * d5["s2_clean_given_s1"]
                + 0.15 * rec_norm
            )

            score_rob = 100.0 * (
                0.25 * max(0.0, 1.0 - d4["cold_warm_gap_pp"] / 100.0)
                + 0.10 * max(0.0, 1.0 - d4["idle_drift_pp"] / 100.0)
                + 0.20 * d4["perturbed_clean"]
                + 0.20 * (1.0 - d6["long_out_fall_rate"])
                + 0.15 * d7["opp_ood_clean_mean"]
                + 0.10 * (0.5 * (d1["std_legal"] + d1["wide_legal"]))
            )

            lat_s = max(0.0, min(1.0, (d7["lat_away_shift_m"] or 0.0) / 1.50))
            dep_s = max(0.0, min(1.0, (d7["dep_away_shift_m"] or 0.0) / 1.50))
            tac_shift = 0.5 * (lat_s + dep_s)
            sitter_attack = d3["10_high_sitter_attack"]["clean"] * min(
                1.0, d3["10_high_sitter_attack"]["d_open_mean"] / 3.80
            )
            live_dopen = min(1.0, 0.5 * (d8["vs_v2"]["d_open_mean"] + d8["vs_v8"]["d_open_mean"]) / 3.50)
            live_clean_disc = max(0.0, 1.0 - 0.5 * (d8["vs_v2"]["own_err_rate"] + d8["vs_v8"]["own_err_rate"]))
            score_tac = 100.0 * (
                0.25 * d6["letgo_iq_all"]
                + 0.25 * tac_shift
                + 0.20 * sitter_attack
                + 0.15 * live_dopen
                + 0.15 * live_clean_disc
            )

            score_com = 100.0 * (0.45 * d8["vs_v2"]["win_rate"] + 0.55 * d8["vs_v8"]["win_rate"])
            score_gm = (max(0.1, score_fund) * max(0.1, score_rob) * max(0.1, score_tac) * max(0.1, score_com)) ** 0.25

            wall_m = round(time.perf_counter() - t_m, 1)
            check_physics(f"model_{m_name}")

            all_results["models"][m_name] = {
                "path": m_path,
                "spawn_box": m_spawn,
                "eval_seconds": wall_m,
                "scores": {
                    "fundamentals": round(score_fund, 2),
                    "robustness": round(score_rob, 2),
                    "tactics_iq": round(score_tac, 2),
                    "combat": round(score_com, 2),
                    "balanced_gm": round(score_gm, 2),
                },
                "d1_serve": d1,
                "d2_zones15": d2,
                "d3_archetypes": d3,
                "d4_robustness": d4,
                "d5_2shot_recovery": d5,
                "d6_letgo_backfall": d6,
                "d7_tactical_ood": d7,
                "d8_combat": d8,
            }
            all_results["meta"]["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
            out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            write_markdown_scorecard(all_results, out_md)
            print(
                f"  [{m_name} done in {wall_m:.1f}s] GM={score_gm:.1f} | "
                f"Fund={score_fund:.1f} Rob={score_rob:.1f} Tac={score_tac:.1f} Com={score_com:.1f} | "
                f"15z={d2['all_15_clean']*100:.0f}% clr={d3['4_deep_high_clear']['clean']*100:.0f}% "
                f"rec={d5['rec_center_m']:+.2f}m s2={d5['s2_clean_given_s1']*100:.0f}% "
                f"gap={d4['cold_warm_gap_pp']:.1f}pp pert={d4['perturbed_clean']*100:.0f}% | "
                f"vsV2={d8['vs_v2']['win_rate']*100:.1f}% vsV8={d8['vs_v8']['win_rate']*100:.1f}%",
                flush=True,
            )

            del pol
            torch.cuda.empty_cache()

        print(f"\n[Benchmark v2.0 COMPLETE in {time.perf_counter()-t_all:.1f}s] -> {out_md}", flush=True)
    finally:
        raw_env.close()
        log_reader.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
