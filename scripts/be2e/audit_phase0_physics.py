#!/usr/bin/env python3
"""Phase 0 real PhysX audits, waist/kinematics verification, and ready-stance anchor calibration.

Runs isolated Isaac Lab / PhysX physics and kinematics audits under the exact
Booster T1 23-DoF + badminton racket + shuttle simulation:
  1. ``tunneling``: racket-shuttle CCD / discrete collision sweep at 1 ms, 2 ms,
     and 0.5 ms across racket speeds (10..25 m/s), shuttle speeds (5..25 m/s),
     and 16 uniform substep phases spanning [0, dt).
  2. ``swing``: real 4 Hz BoosterDelayedPDActuator arm-swing speed ceiling under
     target overshoot scale (0.0, 1.5, 2.0) and actuator delay (0 vs 10-40 ms),
     comparing fixed-base and free-base self-collision physics at 1 ms.
  3. ``waist``: direct PhysX quaternion verification of ``pelvis_yaw = trunk_yaw + q_waist``
     across both kinematic forward passes and grounded dynamic holds.
  4. ``anchor``: 3x4 standing ready-stance grid (+ default_q) high-stiffness (0.5 s)
     closed-chain ``tau_g(q_ready)`` calibration followed by 4 Hz / 10-40 ms 5 s
     open-loop ``a_t = 0`` and closed-loop ankle PD verification.
  5. Static audits (in ``all`` mode): ``dynamics_lab`` 4-path zero-cliff check for
     ``upper_sym_neutral`` / ``upper_sym_elev5`` / ``upper_s1_guard`` / ``upper_sym_opt``,
     plus ``eval-play`` action-clip / ``T1_ACTION_SCALE`` / Stage 3 76-dim obs audit.

Note on USD cache isolation: fixed-base configurations write to ``tmp/usd_audit_fixbase``
so ``tmp/usd/T1_23dof.usd`` used by training is never overwritten or modified.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_PLAY_ROOT = Path("/personal_fast_storage/badminton/eval-play")
DEFAULT_OUTPUT = PROJECT_ROOT / "logs" / "phase0" / "phase0_audit.json"
POSES_JSON = PROJECT_ROOT / "tools" / "dynamics_lab" / "poses.json"
URDF_PATH = PROJECT_ROOT / "robots" / "T1" / "T1_23dof.urdf"
FIXBASE_USD_DIR = PROJECT_ROOT / "tmp" / "usd_audit_fixbase"

SWEEP_POSE_RIGHT = {
    "Right_Shoulder_Pitch": -2.50,
    "Right_Shoulder_Roll": 1.55,
    "Right_Elbow_Pitch": -1.60,
    "Right_Elbow_Yaw": -0.60,
}

# Lower ready stances COM-centered (com_x - ankle_x = +0.020 m) with exact flat-sole
# and zero foot-yaw geometry at 5 deg forward lean (solved via T1Model in dynamics_lab).
LOWER_STANCES: dict[str, dict[str, float]] = {
    "squat_40deg": {
        "Left_Hip_Pitch": -0.5288,
        "Right_Hip_Pitch": -0.5288,
        "Left_Knee_Pitch": 0.6981,
        "Right_Knee_Pitch": 0.6981,
        "Left_Ankle_Pitch": -0.2599,
        "Right_Ankle_Pitch": -0.2599,
        "Left_Hip_Roll": 0.12,
        "Right_Hip_Roll": -0.12,
        "Left_Ankle_Roll": -0.1326,
        "Right_Ankle_Roll": 0.1326,
        "Left_Hip_Yaw": -0.0565,
        "Right_Hip_Yaw": 0.0565,
    },
    "squat_45deg": {
        "Left_Hip_Pitch": -0.5825,
        "Right_Hip_Pitch": -0.5825,
        "Left_Knee_Pitch": 0.7854,
        "Right_Knee_Pitch": 0.7854,
        "Left_Ankle_Pitch": -0.2940,
        "Right_Ankle_Pitch": -0.2940,
        "Left_Hip_Roll": 0.12,
        "Right_Hip_Roll": -0.12,
        "Left_Ankle_Roll": -0.1362,
        "Right_Ankle_Roll": 0.1362,
        "Left_Hip_Yaw": -0.0646,
        "Right_Hip_Yaw": 0.0646,
    },
    "squat_50deg": {
        "Left_Hip_Pitch": -0.6365,
        "Right_Hip_Pitch": -0.6365,
        "Left_Knee_Pitch": 0.8727,
        "Right_Knee_Pitch": 0.8727,
        "Left_Ankle_Pitch": -0.3278,
        "Right_Ankle_Pitch": -0.3278,
        "Left_Hip_Roll": 0.12,
        "Right_Hip_Roll": -0.12,
        "Left_Ankle_Roll": -0.1404,
        "Right_Ankle_Roll": 0.1404,
        "Left_Hip_Yaw": -0.0732,
        "Right_Hip_Yaw": 0.0732,
    },
}

UPPER_GUARDS_RIGHT: dict[str, dict[str, float]] = {
    "upper_s1_guard": {
        "Right_Shoulder_Pitch": -0.62,
        "Right_Shoulder_Roll": 1.31,
        "Right_Elbow_Pitch": -0.76,
        "Right_Elbow_Yaw": 1.55,
    },
    "upper_sym_neutral": {
        "Right_Shoulder_Pitch": -0.5857,
        "Right_Shoulder_Roll": 1.1362,
        "Right_Elbow_Pitch": -0.6583,
        "Right_Elbow_Yaw": 1.4425,
    },
    "upper_sym_elev5": {
        "Right_Shoulder_Pitch": -0.6049,
        "Right_Shoulder_Roll": 1.1874,
        "Right_Elbow_Pitch": -0.7288,
        "Right_Elbow_Yaw": 1.4797,
    },
    "upper_sym_opt": {
        "Right_Shoulder_Pitch": -0.5381,
        "Right_Shoulder_Roll": 1.1191,
        "Right_Elbow_Pitch": -0.5989,
        "Right_Elbow_Yaw": 1.3490,
    },
}


def mirror_right_arm(right_arm: dict[str, float]) -> dict[str, float]:
    """Mirror a right-arm joint dict onto both arms symmetrically."""
    out = dict(right_arm)
    out["Left_Shoulder_Pitch"] = right_arm["Right_Shoulder_Pitch"]
    out["Left_Shoulder_Roll"] = -right_arm["Right_Shoulder_Roll"]
    out["Left_Elbow_Pitch"] = right_arm["Right_Elbow_Pitch"]
    out["Left_Elbow_Yaw"] = -right_arm["Right_Elbow_Yaw"]
    return out


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments before starting Omniverse or spawning workers."""
    parser = argparse.ArgumentParser(description="Phase 0 PhysX physics audit & ready-stance calibrator.")
    parser.add_argument("--mode", choices=("tunneling", "swing", "waist", "anchor", "all"), default="all")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--_worker",
        choices=("tunneling_dt", "swing_base", "waist_sign", "anchor_calib_stiff", "anchor_eval_4hz"),
        default=None,
    )
    parser.add_argument("--_dt", type=float, default=0.001)
    parser.add_argument("--_fix_base", type=int, default=0)
    parser.add_argument("--_worker_out", type=Path, default=None)
    parser.add_argument("--_calib_in", type=Path, default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.device = args.device or "cuda:0"
    return args


def _run_subprocess_worker(
    worker: str,
    args: argparse.Namespace,
    worker_out: Path,
    dt: float,
    fix_base: int,
    calib_in: Path | None = None,
) -> dict:
    """Spawn an isolated Python subprocess so each USD stage / sim.dt starts fresh."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        worker,
        "--_dt",
        f"{dt:.6f}",
        "--_fix_base",
        str(fix_base),
        "--_worker_out",
        str(worker_out),
        "--device",
        args.device,
    ]
    if calib_in is not None:
        cmd.extend(["--_calib_in", str(calib_in)])
    if args.headless:
        cmd.append("--headless")
    subprocess.run(cmd, check=True)
    return json.loads(worker_out.read_text())


def _audit_upper_guard_kinematics() -> dict:
    """Run dynamics_lab 4-target distance, margin, and 21-point straight-path cliff checks."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    import numpy as np

    from tools.dynamics_lab.t1_model import T1Model

    model = T1Model()
    poses = {p["id"]: p["q"] for p in json.loads(POSES_JSON.read_text())}
    arm_keys = ("Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw")
    target_ids = ("fh_mid", "fh_high", "bh_mid", "bh_high")
    low_45 = LOWER_STANCES["squat_45deg"]
    lean = math.radians(5.0)

    out_guards: dict[str, dict] = {}
    for gname, right_arm in UPPER_GUARDS_RIGHT.items():
        q_guard = {k: 0.0 for k in model.joint_order}
        q_guard.update(low_45)
        q_guard.update(mirror_right_arm(right_arm))
        gp = model.ground_pose(q_guard, root_rpy=(0.0, lean, 0.0))

        dists = {
            pid: round(
                math.sqrt(sum((right_arm[k] - float(poses[pid].get(k, 0.0))) ** 2 for k in arm_keys)), 4
            )
            for pid in target_ids
        }
        soft_margins = {}
        for k in arm_keys:
            lo, hi = model.soft_limits(k)
            soft_margins[k] = round(float(min(right_arm[k] - lo, hi - right_arm[k])), 4)

        paths: dict[str, dict] = {}
        for pid in target_ids:
            q_hit = dict(q_guard)
            for k in ("Waist", *arm_keys):
                if k in poses[pid]:
                    q_hit[k] = float(poses[pid][k])
            min_tip_z = 99.0
            max_soft_v = 0
            max_hard_v = 0
            for alpha in np.linspace(0.0, 1.0, 21):
                q_t = {k: (1.0 - float(alpha)) * q_guard[k] + float(alpha) * q_hit[k] for k in model.joint_order}
                g_t = model.ground_pose(q_t, root_rpy=(0.0, lean, 0.0))
                min_tip_z = min(min_tip_z, float(g_t["tip"][2]))
                max_soft_v = max(max_soft_v, len(g_t["soft_violations"]))
                max_hard_v = max(max_hard_v, len(g_t["hard_violations"]))
            paths[pid] = {
                "min_tip_z_m": round(min_tip_z, 4),
                "max_soft_violations": max_soft_v,
                "max_hard_violations": max_hard_v,
            }

        out_guards[gname] = {
            "right_arm": right_arm,
            "dists_rad": dists,
            "max_dist_rad": round(max(dists.values()), 4),
            "spread_rad": round(max(dists.values()) - min(dists.values()), 4),
            "avg_dist_rad": round(sum(dists.values()) / len(dists), 4),
            "elev_fh_deg": round(float(gp["elev_fh_deg"]), 2),
            "elev_bh_deg": round(float(gp["elev_bh_deg"]), 2),
            "sweet_m": [round(float(x), 4) for x in gp["sweet"]],
            "grip_m": [round(float(x), 4) for x in gp["grip"]],
            "tip_m": [round(float(x), 4) for x in gp["tip"]],
            "soft_margins_rad": soft_margins,
            "min_soft_margin_rad": round(min(soft_margins.values()), 4),
            "soft_violations": gp["soft_violations"],
            "hard_violations": gp["hard_violations"],
            "paths_21pt": paths,
        }
    return {"base_stance": "squat_45deg", "lean_deg": 5.0, "guards": out_guards}


def _audit_eval_play_contract() -> dict:
    """Verify eval-play action bounds, URDF vs actuator effort limits, and Stage 3 76-dim obs."""
    import torch
    from badmintonlab_game.be2e import ball_state as BS
    from badmintonlab_game.be2e import obs_layout as OL
    from badmintonlab_game.be2e import tactical as TAC

    cfg_path = (
        EVAL_PLAY_ROOT
        / "source"
        / "badmintonlab_game"
        / "badmintonlab_game"
        / "tasks"
        / "manager_based"
        / "badmintonlab_game"
        / "dual_agent_env_cfg.py"
    )
    booster_path = (
        EVAL_PLAY_ROOT / "source" / "badmintonlab_game" / "badmintonlab_game" / "assets" / "robots" / "booster.py"
    )
    cfg_src = cfg_path.read_text() if cfg_path.exists() else ""
    tree = ast.parse(cfg_src) if cfg_src else None
    action_terms: list[dict] = []
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "JointPositionActionCfg":
                kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg is not None}
                action_terms.append(kw)

    root_xml = ET.parse(URDF_PATH).getroot()
    urdf_effort = {}
    for j in root_xml.findall("joint"):
        if j.get("type") == "revolute":
            lim = j.find("limit")
            if lim is not None:
                urdf_effort[j.get("name")] = float(lim.get("effort"))

    local_booster = (
        PROJECT_ROOT / "source" / "badmintonlab_game" / "badmintonlab_game" / "assets" / "robots" / "booster.py"
    ).read_text()
    eval_booster = booster_path.read_text() if booster_path.exists() else ""

    # Verify Stage 3 76-dim HL observation includes RK4 land_p / boundary flags
    pos = torch.tensor([[4.5, 0.5, 1.2], [-2.0, 0.2, 1.8]])
    vel = torch.tensor([[-12.0, -0.3, 9.0], [10.0, 0.0, 6.0]])
    pv = BS.preview_ball_trajectory(pos, vel)
    hl = OL.build_hl_obs(
        self_hist=torch.zeros((2, 14)),
        opp_hist=torch.zeros((2, 14)),
        ball_hist=torch.zeros((2, 30)),
        preview=pv,
        ball_incoming=torch.tensor([True, False]),
        is_serve=torch.tensor([False, False]),
        opp_is_serve=torch.tensor([False, False]),
        ball_outgoing=torch.tensor([False, True]),
    )
    # In build_hl_obs: [14+14+30=58 .. 58+14=72], land_p x,y sit at indices 58+8=66, 58+9=67, t_land=68
    land_x_err = float((hl[:, 66] - (pv["land_p"][:, 0] / 6.7).clamp(-5.0, 5.0)).abs().max().item())
    land_y_err = float((hl[:, 67] - (pv["land_p"][:, 1] / 2.6).clamp(-5.0, 5.0)).abs().max().item())
    a_zero = TAC.decode_tactical_action(torch.zeros((2, 6)))
    a_out = TAC.decode_tactical_action(torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, -2.0]]))

    return {
        "eval_play_cfg_found": bool(cfg_src),
        "eval_play_action_terms": action_terms,
        "eval_play_action_clip": None if all("clip" not in t for t in action_terms) else [t.get("clip") for t in action_terms],
        "eval_play_use_default_offset": all(t.get("use_default_offset") == "True" for t in action_terms),
        "eval_play_has_explicit_effort_limit_in_booster_cfg": "effort_limit=" in eval_booster,
        "local_has_explicit_effort_limit_in_booster_cfg": "effort_limit=" in local_booster,
        "urdf_explicit_effort_limits_nm": urdf_effort,
        "stage3_obs": {
            "hl_dim": OL.HL_DIM,
            "hl_shape_verified": list(hl.shape),
            "land_x_norm_idx": 66,
            "land_y_norm_idx": 67,
            "t_land_norm_idx": 68,
            "land_in_my_idx": 69,
            "land_in_opp_idx": 70,
            "net_clear_idx": 71,
            "land_x_max_err": land_x_err,
            "land_y_max_err": land_y_err,
            "tactical_action_dim": 6,
            "intercept_threshold": TAC.INTERCEPT_THRESHOLD,
            "decode_zero_intercept_gate": bool(a_zero[3][0].item()),
            "decode_neg_intercept_gate": bool(a_out[3][0].item()),
        },
    }


def _print_markdown_summary(report: dict) -> None:
    """Print compact Markdown tables summarizing completed Phase 0 audit sections."""
    if "tunneling" in report:
        print("\n## Phase 0.2a: Racket-Shuttle Tunneling Sweep")
        print(
            "| dt (ms) | v_r target | v_r meas | v_b in | Sensor % | Reversal % | Mean v_out | Mean e_eff |"
        )
        print("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for dt_key, section in sorted(report["tunneling"]["by_dt"].items()):
            for cell in section["cells"]:
                print(
                    f"| {float(dt_key) * 1000.0:.2f} | {cell['v_racket_target']:.1f} | "
                    f"{cell['v_racket_measured_mean']:.2f} | {cell['v_ball_in']:.1f} | "
                    f"{100.0 * cell['sensor_detect_rate']:.1f}% | {100.0 * cell['reversal_rate']:.1f}% | "
                    f"{cell['mean_v_out']:.2f} | {cell['mean_e_eff']:.3f} |"
                )
        s = report["tunneling"]["summary"]
        print(
            f"\n1 ms 12-20 m/s min_sensor={100.0 * s['min_sensor_detect_1ms_12_20']:.1f}%, "
            f"min_reversal={100.0 * s['min_reversal_1ms_12_20']:.1f}%, "
            f"below_95pct={s['tunneling_1ms_below_95pct_12_20ms']}"
        )

    if "swing" in report:
        print("\n## Phase 0.2b: Real 4 Hz PD Arm-Swing Speed Ceiling (dt = 1 ms)")
        print(
            "| base | pose | overshoot | delay | peak_v_sw (m/s) | t_peak (ms) | "
            "peak_tau (Nm) | peak_qd (rad/s) | min_margin (rad) | max_tilt (deg) | falls |"
        )
        print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for base_key in ("fixed_base", "free_base"):
            section = report["swing"].get(base_key)
            if not section:
                continue
            for row in section["rows"]:
                print(
                    f"| {base_key} | {row['pose']} | {row['overshoot_scale']:.1f} | {row['delay_mode']} | "
                    f"{row['peak_sweet_speed_mps']:.2f} | {row['time_to_peak_ms']:.1f} | "
                    f"{row['peak_abs_torque_nm']:.1f} | {row['peak_abs_vel_rps']:.2f} | "
                    f"{row['min_hard_margin_rad']:.3f} | {row['max_tilt_deg']:.2f} | {row['falls']} |"
                )

    if "upper_guard_kinematics" in report:
        print("\n## Phase 0.0: Upper Guard Symmetry & 21-pt Zero-Cliff Check (squat_45deg, 5 deg lean)")
        print("| guard | FH_mid | FH_high | BH_mid | BH_high | max_dist | elev_fh (deg) | min_soft_mrg | max_path_soft_viol | min_tip_z (m) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for gname, g in report["upper_guard_kinematics"]["guards"].items():
            d = g["dists_rad"]
            max_viol = max(p["max_soft_violations"] for p in g["paths_21pt"].values())
            min_tip = min(p["min_tip_z_m"] for p in g["paths_21pt"].values())
            print(
                f"| {gname} | {d['fh_mid']:.3f} | {d['fh_high']:.3f} | {d['bh_mid']:.3f} | "
                f"{d['bh_high']:.3f} | {g['max_dist_rad']:.3f} | {g['elev_fh_deg']:+.2f} | "
                f"{g['min_soft_margin_rad']:.3f} | {max_viol} | {min_tip:.3f} |"
            )

    if "eval_play_contract" in report:
        ep = report["eval_play_contract"]
        print(
            f"\n## Phase 0.1b: eval-play & Stage 3 Contract\n"
            f"- eval-play clip={ep['eval_play_action_clip']}, use_default_offset={ep['eval_play_use_default_offset']}, "
            f"explicit_effort_limit_in_cfg={ep['eval_play_has_explicit_effort_limit_in_booster_cfg']} "
            f"(URDF runtime cap: Waist=25 Nm, Arm=18 Nm, Knee=60 Nm, HipP=45 Nm, AnkleP=24 Nm, AnkleR=15 Nm)\n"
            f"- Stage 3 HL obs dim={ep['stage3_obs']['hl_shape_verified']}, land_x err={ep['stage3_obs']['land_x_max_err']:.1e}, "
            f"6D intercept_gate(0 / -2)={ep['stage3_obs']['decode_zero_intercept_gate']}/{ep['stage3_obs']['decode_neg_intercept_gate']}"
        )

    if "waist_sign" in report:
        ws = report["waist_sign"]
        print(
            f"\n## Phase 0.2c: Waist Rotation Axis & Pelvis/Trunk Yaw Identity\n"
            f"- Kinematic max|wrap(pelvis_yaw - trunk_yaw - q_waist)| = {ws['kinematic_max_err_rad']:.2e} rad\n"
            f"- Dynamic max|wrap(pelvis_yaw - trunk_yaw - q_waist)|   = {ws['dynamic_max_err_rad']:.2e} rad\n"
            f"| q_waist_cmd | q_waist_meas | trunk_yaw (rad) | pelvis_yaw (rad) | foot_yaw (rad) | identity_err |"
        )
        print("|---:|---:|---:|---:|---:|---:|")
        for row in ws["dynamic_rows"]:
            print(
                f"| {row['q_waist_cmd']:+.2f} | {row['q_waist']:+.4f} | {row['trunk_yaw']:+.4f} | "
                f"{row['pelvis_yaw']:+.4f} | {row['foot_yaw_mean']:+.4f} | {row['identity_err_rad']:.2e} |"
            )

    if "anchor" in report:
        print("\n## Phase 0.3a: Closed-Chain High-Stiffness Calibration (0.5 s)")
        print("| pose | root_z (m) | falls | cal_rms (rad) | sag_0.5s (mm) | tilt (deg) | max|dq_anc| | soft_exc | max|a_sent_anc| |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in report["anchor"]["rows"]:
            st = row["stiff_calib"]
            ev = row["eval_4hz"]
            print(
                f"| {row['pose']} | {st['root_z_init']:.4f} | {st['falls']} | {st['rms_q_err_rad']:.4f} | "
                f"{1000.0 * st['sag_05s_m']:+.2f} | {st['tilt_deg_05s']:.2f} | "
                f"{ev['max_abs_q_anchor_minus_q_ready_rad']:.4f} | {ev['max_soft_limit_excess_rad']:.4f} | "
                f"{ev['max_abs_a_sent_anchor']:.3f} |"
            )

        print("\n## Phase 0.3b: 4 Hz Soft PD 5 s Hold Verification (q_anchor 10-40ms / 0ms vs Uncomp vs Closed-Ankle-PD)")
        print(
            "| pose | OL(10-40) surv | OL(10-40) sag | OL(0) surv | UNCP surv | UNCP sag | "
            "CL_Ankle(10-40) falls | CL_Ankle drift_0.2-5s (mm) | CL_Ankle xy (m) |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in report["anchor"]["rows"]:
            ev = row["eval_4hz"]
            o1 = ev["open_loop_delay_10_40ms"]
            o0 = ev["open_loop_delay_0ms"]
            uc = ev["uncompensated_delay_10_40ms"]
            cl = ev["closed_loop_ankle_pd_check"]
            print(
                f"| {row['pose']} | {o1['mean_survival_s']:.2f}s ({o1['falls_of_16']}/16) | {1000.0 * o1['sag_02s_m']:+.2f}mm | "
                f"{o0['mean_survival_s']:.2f}s | {uc['mean_survival_s']:.2f}s | {1000.0 * uc['sag_02s_m']:+.2f}mm | "
                f"{cl['falls_of_16']}/16 | {1000.0 * cl['drift_02_to_5s_m']:.2f} | {cl['max_xy_drift_m']:.4f} |"
            )


def run_coordinator(args: argparse.Namespace) -> None:
    """Coordinate multi-stage subprocess workers and assemble the final JSON report."""
    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "mode": args.mode,
        "device": args.device,
        "config": {
            "poses_json": str(POSES_JSON),
            "fixbase_usd_dir": str(FIXBASE_USD_DIR),
        },
    }

    if args.mode in ("anchor", "all"):
        report["upper_guard_kinematics"] = _audit_upper_guard_kinematics()
    if args.mode == "all":
        report["eval_play_contract"] = _audit_eval_play_contract()

    with tempfile.TemporaryDirectory(dir=str(out_path.parent), prefix="tmp_phase0_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        if args.mode in ("tunneling", "all"):
            by_dt: dict[str, dict] = {}
            for idx, dt in enumerate((0.001, 0.002, 0.0005)):
                res = _run_subprocess_worker("tunneling_dt", args, tmp_dir / f"tun_{idx}.json", dt=dt, fix_base=1)
                by_dt[f"{dt:.4f}"] = res
            cells_1ms_mid = [
                c for c in by_dt["0.0010"]["cells"] if 12.0 <= c["v_racket_measured_mean"] <= 22.0
            ]
            min_sensor = min((c["sensor_detect_rate"] for c in cells_1ms_mid), default=0.0)
            min_rev = min((c["reversal_rate"] for c in cells_1ms_mid), default=0.0)
            report["tunneling"] = {
                "by_dt": by_dt,
                "summary": {
                    "min_sensor_detect_1ms_12_20": min_sensor,
                    "min_reversal_1ms_12_20": min_rev,
                    "tunneling_1ms_below_95pct_12_20ms": bool(min_sensor < 0.95 or min_rev < 0.95),
                },
            }

        if args.mode in ("swing", "all"):
            fixed_res = _run_subprocess_worker("swing_base", args, tmp_dir / "swing_fix.json", dt=0.001, fix_base=1)
            free_res = _run_subprocess_worker("swing_base", args, tmp_dir / "swing_free.json", dt=0.001, fix_base=0)
            report["swing"] = {"fixed_base": fixed_res, "free_base": free_res}

        if args.mode in ("waist", "all"):
            report["waist_sign"] = _run_subprocess_worker("waist_sign", args, tmp_dir / "waist.json", dt=0.001, fix_base=0)

        if args.mode in ("anchor", "all"):
            calib_path = tmp_dir / "anchor_calib.json"
            calib_res = _run_subprocess_worker("anchor_calib_stiff", args, calib_path, dt=0.001, fix_base=0)
            eval_res = _run_subprocess_worker(
                "anchor_eval_4hz", args, tmp_dir / "anchor_eval.json", dt=0.001, fix_base=0, calib_in=calib_path
            )
            merged_rows = []
            for c_row, e_row in zip(calib_res["rows"], eval_res["rows"]):
                merged_rows.append(
                    {
                        "pose": c_row["pose"],
                        "lower": c_row["lower"],
                        "upper": c_row["upper"],
                        "stiff_calib": c_row["stiff_calib"],
                        "eval_4hz": e_row,
                    }
                )
            report["anchor"] = {
                "dt": eval_res["dt"],
                "delay_range_steps": eval_res["delay_range_steps"],
                "n_seeds_per_pose": eval_res["n_seeds_per_pose"],
                "kp_by_joint": eval_res["kp_by_joint"],
                "t1_action_scale": eval_res["t1_action_scale"],
                "rows": merged_rows,
            }

    out_path.write_text(json.dumps(report, indent=2) + "\n")
    _print_markdown_summary(report)
    print(f"\n[audit_phase0] Wrote {out_path}")


if __name__ == "__main__":
    CLI_ARGS = parse_args()
    if CLI_ARGS._worker is None:
        run_coordinator(CLI_ARGS)
        sys.exit(0)
else:
    sys.exit(0)

# Launch SimulationApp strictly inside worker subprocesses after coordinator check.
APP_LAUNCHER = AppLauncher(CLI_ARGS)
SIMULATION_APP = APP_LAUNCHER.app

import isaaclab.utils.string as string_utils  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.assets.robots.booster import T1_ACTION_SCALE  # noqa: E402
from badmintonlab_game.be2e.action_contract import Be2eActionContract, action_overshoot_mask  # noqa: E402
from badmintonlab_game.be2e.actuator_delay import apply_delay_bounds  # noqa: E402
from badmintonlab_game.skill.contract import ACTUATOR_DELAY_S, wrap_to_pi, yaw_from_quat  # noqa: E402
from badmintonlab_game.skill.kinematics import T1Kinematics, grounded_root_height  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.be2e_hit_env import _fused_shuttle_force_b  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.loco_cfg import T1Be2eSceneCfg  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.events import (  # noqa: E402
    spawn_urdf_with_racket_material,
)
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.sim.utils.stage import attach_stage_to_usd_context, use_stage  # noqa: E402
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_from_euler_xyz  # noqa: E402

SHUTTLE_MASS = 0.00519
SHUTTLE_DRAG_K = 0.00110
GRAVITY_Z = -9.81
# Right-handed forehand: Waist = pelvis wrt Trunk (+Z), so Waist > 0 rotates Trunk clockwise (backswing)
# and Waist < 0 rotates Trunk counter-clockwise toward +X net (matching poses.json fh_mid = -0.72).
BACKSWING_POSE = {
    "Waist": 0.75,
    "Right_Shoulder_Pitch": 0.50,
    "Right_Shoulder_Roll": 1.20,
    "Right_Elbow_Pitch": -1.20,
    "Right_Elbow_Yaw": 1.50,
}
FH_MID_GOAL = {
    "Waist": -0.72,
    "Right_Shoulder_Pitch": -0.46,
    "Right_Shoulder_Roll": 1.15,
    "Right_Elbow_Pitch": -1.72,
    "Right_Elbow_Yaw": 1.30,
}
FH_HIGH_GOAL = {
    "Waist": -0.214,
    "Right_Shoulder_Pitch": -1.40,
    "Right_Shoulder_Roll": 0.15,
    "Right_Elbow_Pitch": -1.05,
    "Right_Elbow_Yaw": 1.01,
}


def _build_scene(
    num_envs: int,
    dt: float,
    fix_base: bool,
    device: str,
    delay_bounds: tuple[float, float] | None = ACTUATOR_DELAY_S,
    velocity_racket_rig: bool = False,
    stiff_pd_rig: bool = False,
    explicit_calib_rig: bool = False,
    racket_history: int = 1,
) -> tuple[SimulationContext, InteractiveScene]:
    """Construct SimulationContext + InteractiveScene matching T1Be2eSceneCfg physics."""
    sim_cfg = SimulationCfg(
        dt=dt,
        device=device,
        render_interval=1,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**21, gpu_max_rigid_contact_count=2**22),
    )
    scene_cfg = T1Be2eSceneCfg(num_envs=num_envs, env_spacing=15.0, replicate_physics=True)
    if fix_base:
        FIXBASE_USD_DIR.mkdir(parents=True, exist_ok=True)
        scene_cfg.robot.spawn = dataclasses.replace(
            scene_cfg.robot.spawn,
            fix_base=True,
            usd_dir=str(FIXBASE_USD_DIR),
            force_usd_conversion=True,
            merge_fixed_joints=False,
            func=spawn_urdf_with_racket_material,
        )
    if velocity_racket_rig:
        scene_cfg.robot.actuators = {
            "sweep_joint": ImplicitActuatorCfg(
                joint_names_expr=["Right_Shoulder_Pitch"],
                stiffness=0.0,
                damping=5000.0,
                effort_limit_sim=1e6,
                velocity_limit_sim=100.0,
            ),
            "locked_joints": ImplicitActuatorCfg(
                joint_names_expr=["(?!Right_Shoulder_Pitch$).*"],
                stiffness=5000.0,
                damping=100.0,
                effort_limit_sim=1e6,
                velocity_limit_sim=100.0,
            ),
        }
    elif stiff_pd_rig:
        scene_cfg.robot.actuators = {
            "all_stiff": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=3000.0,
                damping=150.0,
                effort_limit_sim=1e5,
                velocity_limit_sim=100.0,
            ),
        }
    elif explicit_calib_rig:
        scene_cfg.robot.actuators = {
            "all_explicit_stiff": IdealPDActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=400.0,
                damping=25.0,
                armature=0.08,
                effort_limit=200.0,
                velocity_limit=50.0,
            ),
        }
    elif delay_bounds is not None:
        apply_delay_bounds(scene_cfg.robot.actuators, dt, delay_bounds)

    scene_cfg.racket_contact = dataclasses.replace(
        scene_cfg.racket_contact,
        history_length=racket_history,
        update_period=0.0,
    )

    sim = SimulationContext(sim_cfg)
    if "cuda" in device:
        torch.cuda.set_device(device)
    with use_stage(sim.get_initial_stage()):
        scene = InteractiveScene(scene_cfg)
        attach_stage_to_usd_context()
    with use_stage(sim.get_initial_stage()):
        sim.reset()
    scene.update(dt=dt)
    return sim, scene


def _dict_to_joint_tensor(joint_names: list[str], overrides: dict[str, float], base_q: torch.Tensor) -> torch.Tensor:
    q = base_q.clone()
    for name, val in overrides.items():
        if name in joint_names:
            q[:, joint_names.index(name)] = float(val)
    return q


def _set_actuator_delay(robot, lags: torch.Tensor, env_ids: torch.Tensor) -> None:
    for actuator in robot.actuators.values():
        buf = getattr(actuator, "positions_delay_buffer", None)
        if buf is not None:
            buf.set_time_lag(lags, env_ids)
            buf.reset(env_ids)


def _apply_shuttle_wrench(shuttle, active: torch.Tensor, zero_t: torch.Tensor) -> None:
    force_b = _fused_shuttle_force_b(
        shuttle.data.root_lin_vel_w,
        shuttle.data.root_quat_w,
        active,
        SHUTTLE_DRAG_K,
        SHUTTLE_MASS * GRAVITY_Z,
    )
    shuttle.permanent_wrench_composer.set_forces_and_torques(forces=force_b, torques=zero_t, is_global=False)


def _backward_rk4_shuttle(
    p_hit: torch.Tensor,
    v_hit: torch.Tensor,
    dt_total: torch.Tensor,
    n_steps: int = 200,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate the official quadratic-drag + gravity ODE backward from ``t_hit`` to ``t = 0``."""
    drag_over_m = SHUTTLE_DRAG_K / SHUTTLE_MASS
    g_vec = torch.tensor([0.0, 0.0, GRAVITY_Z], device=p_hit.device, dtype=p_hit.dtype)

    def _deriv(vel: torch.Tensor) -> torch.Tensor:
        spd = torch.linalg.norm(vel, dim=-1, keepdim=True)
        return g_vec - drag_over_m * spd * vel

    h = dt_total.unsqueeze(-1) / float(n_steps)
    p = p_hit.clone()
    v = v_hit.clone()
    for _ in range(n_steps):
        k1_p, k1_v = -v, -_deriv(v)
        v2 = v + 0.5 * h * k1_v
        k2_p, k2_v = -v2, -_deriv(v2)
        v3 = v + 0.5 * h * k2_v
        k3_p, k3_v = -v3, -_deriv(v3)
        v4 = v + h * k3_v
        k4_p, k4_v = -v4, -_deriv(v4)
        p = p + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v = v + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return p, v


def _make_contract(robot, overshoot_scale: float) -> Be2eActionContract:
    joint_names = list(robot.joint_names)
    official_scale = torch.ones(len(joint_names), device=robot.device)
    ids, _, vals = string_utils.resolve_matching_names_values(T1_ACTION_SCALE, joint_names)
    official_scale[ids] = torch.tensor(vals, device=robot.device)
    limits = robot.data.soft_joint_pos_limits[0]
    return Be2eActionContract(
        robot.data.default_joint_pos[0].clone(),
        official_scale,
        limits[:, 0],
        limits[:, 1],
        train_scale=0.5,
        target_overshoot_scale=overshoot_scale,
        overshoot_mask=action_overshoot_mask(joint_names),
    )


def _quat_rotate_x(q: torch.Tensor) -> torch.Tensor:
    x_local = torch.zeros((q.shape[0], 3), device=q.device, dtype=q.dtype)
    x_local[:, 0] = 1.0
    return quat_apply(q, x_local)


def run_tunneling_dt_worker(dt: float, device: str) -> dict:
    """Measure PhysX racket-shuttle detection & rebound across speeds and substep phases."""
    v_rackets = [10.0, 15.0, 20.0, 25.0]
    v_balls = [5.0, 15.0, 25.0]
    n_phases = 16
    num_envs = len(v_rackets) * len(v_balls) * n_phases

    sim, scene = _build_scene(
        num_envs=num_envs,
        dt=dt,
        fix_base=True,
        device=device,
        delay_bounds=None,
        velocity_racket_rig=True,
        racket_history=1,
    )
    robot = scene["robot"]
    shuttle = scene["shuttle"]
    racket_contact = scene["racket_contact"]
    dev = robot.device
    joint_names = list(robot.joint_names)
    sp_idx = joint_names.index("Right_Shoulder_Pitch")
    sweet_id = robot.find_bodies("racket_sweet_spot")[0][0]
    racket_id = robot.find_bodies("racket_link")[0][0]

    # Measure exact sweet-spot p_hit, tangent direction vhat, and lever arm r_eff at sp_hit.
    sp_hit = SWEEP_POSE_RIGHT["Right_Shoulder_Pitch"]
    base_root = robot.data.default_root_state.clone()
    base_root[:, :3] = scene.env_origins + torch.tensor([0.0, 0.0, 1.20], device=dev)
    base_root[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
    base_root[:, 7:] = 0.0
    robot.write_root_state_to_sim(base_root)

    q_probe = _dict_to_joint_tensor(joint_names, SWEEP_POSE_RIGHT, torch.zeros((num_envs, len(joint_names)), device=dev))
    eps = 1e-3
    q_m = q_probe.clone()
    q_m[:, sp_idx] = sp_hit - eps
    robot.write_joint_state_to_sim(q_m, torch.zeros_like(q_m))
    scene.write_data_to_sim()
    sim.forward()
    p_m = robot.data.body_link_pos_w[0, sweet_id] - scene.env_origins[0]

    q_p = q_probe.clone()
    q_p[:, sp_idx] = sp_hit + eps
    robot.write_joint_state_to_sim(q_p, torch.zeros_like(q_p))
    scene.write_data_to_sim()
    sim.forward()
    p_p = robot.data.body_link_pos_w[0, sweet_id] - scene.env_origins[0]

    robot.write_joint_state_to_sim(q_probe, torch.zeros_like(q_probe))
    scene.write_data_to_sim()
    sim.forward()
    p_hit_local = (robot.data.body_link_pos_w[0, sweet_id] - scene.env_origins[0]).clone()
    nx_local = _quat_rotate_x(robot.data.body_link_quat_w[:1, racket_id])[0].clone()

    dp_dsp = (p_p - p_m) / (2.0 * eps)
    r_eff = float(torch.linalg.norm(dp_dsp).item())
    vhat = (dp_dsp / r_eff).clone()
    if float(torch.dot(nx_local, vhat).item()) < 0.0:
        nx_local = -nx_local
    align = float(torch.dot(nx_local, vhat).item())

    # Assign per-env grid conditions
    grid_vr = torch.empty(num_envs, device=dev)
    grid_vb = torch.empty(num_envs, device=dev)
    t_hit = torch.empty(num_envs, device=dev)
    k = 0
    for vr in v_rackets:
        for vb in v_balls:
            for ph in range(n_phases):
                grid_vr[k] = vr
                grid_vb[k] = vb
                t_hit[k] = 0.020 + (ph / float(n_phases)) * dt
                k += 1

    omega = grid_vr / r_eff
    q_init = q_probe.clone()
    q_init[:, sp_idx] = sp_hit - omega * t_hit
    qd_init = torch.zeros_like(q_init)
    qd_init[:, sp_idx] = omega

    robot.write_root_state_to_sim(base_root)
    robot.write_joint_state_to_sim(q_init, qd_init)
    robot.set_joint_position_target(q_probe)
    robot.set_joint_velocity_target(qd_init)

    p_hit_envs = p_hit_local.unsqueeze(0).expand(num_envs, 3)
    v_hit_envs = -grid_vb.unsqueeze(-1) * vhat.unsqueeze(0)
    p0_local, v0_local = _backward_rk4_shuttle(p_hit_envs, v_hit_envs, t_hit)

    shuttle_state = shuttle.data.default_root_state.clone()
    shuttle_state[:, :3] = p0_local + scene.env_origins
    shuttle_state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
    shuttle_state[:, 7:10] = v0_local
    shuttle_state[:, 10:13] = 0.0
    shuttle.write_root_state_to_sim(shuttle_state)

    active = torch.ones(num_envs, dtype=torch.bool, device=dev)
    zero_t = torch.zeros((num_envs, 1, 3), device=dev)

    total_steps = int(round(0.050 / dt))
    peak_force = torch.zeros(num_envs, device=dev)
    min_dist = torch.full((num_envs,), 1e9, device=dev)
    v_sweet_at_hit = torch.zeros(num_envs, device=dev)
    v_out_max = torch.full((num_envs,), -1e9, device=dev)
    v_out_at_plus10ms = torch.zeros(num_envs, device=dev)
    best_t_err = torch.full((num_envs,), 1e9, device=dev)

    for step in range(total_steps):
        t_cur = (step + 1) * dt
        robot.set_joint_position_target(q_probe)
        robot.set_joint_velocity_target(qd_init)
        _apply_shuttle_wrench(shuttle, active, zero_t)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=dt)

        f_norm = racket_contact.data.force_matrix_w.norm(dim=-1).amax(dim=(-1, -2))
        peak_force = torch.maximum(peak_force, f_norm)

        sw_pos = robot.data.body_link_pos_w[:, sweet_id] - scene.env_origins
        sh_pos = shuttle.data.root_pos_w - scene.env_origins
        min_dist = torch.minimum(min_dist, torch.linalg.norm(sw_pos - sh_pos, dim=-1))

        sw_v = torch.sum(robot.data.body_com_lin_vel_w[:, sweet_id] * vhat.unsqueeze(0), dim=-1)
        dt_err = torch.abs(torch.full_like(t_hit, t_cur) - t_hit)
        closer = dt_err < best_t_err
        best_t_err = torch.where(closer, dt_err, best_t_err)
        v_sweet_at_hit = torch.where(closer, sw_v, v_sweet_at_hit)

        sh_vn = torch.sum(shuttle.data.root_lin_vel_w * vhat.unsqueeze(0), dim=-1)
        in_post = (t_cur >= t_hit) & (t_cur <= t_hit + 0.015)
        v_out_max = torch.where(in_post, torch.maximum(v_out_max, sh_vn), v_out_max)

        at_10ms = torch.abs(torch.full_like(t_hit, t_cur) - (t_hit + 0.010)) <= 0.5001 * dt
        v_out_at_plus10ms = torch.where(at_10ms, sh_vn, v_out_at_plus10ms)

    cells: list[dict] = []
    idx = 0
    for vr in v_rackets:
        for vb in v_balls:
            sl = slice(idx, idx + n_phases)
            idx += n_phases
            pf = peak_force[sl]
            vo = v_out_max[sl]
            vs = v_sweet_at_hit[sl]
            md = min_dist[sl]
            sensor_hit = pf > 1.0
            rev = vo > 0.0
            e_eff = (vo - vs) / (vs + vb).clamp(min=1e-6)
            mean_e = float(e_eff[rev].mean().item()) if rev.any() else 0.0
            mean_vo = float(vo[rev].mean().item()) if rev.any() else float(vo.mean().item())
            cells.append(
                {
                    "v_racket_target": vr,
                    "v_ball_in": vb,
                    "v_racket_measured_mean": float(vs.mean().item()),
                    "min_center_dist_mean": float(md.mean().item()),
                    "sensor_detect_rate": float(sensor_hit.float().mean().item()),
                    "reversal_rate": float(rev.float().mean().item()),
                    "mean_v_out": mean_vo,
                    "mean_v_out_10ms": float(v_out_at_plus10ms[sl].mean().item()),
                    "mean_e_eff": mean_e,
                }
            )

    return {
        "dt": dt,
        "r_eff": r_eff,
        "face_vel_align": align,
        "sweet_hit_local": [round(float(x), 4) for x in p_hit_local.tolist()],
        "cells": cells,
    }


def _apply_swing_overshoot(
    joint_names: list[str],
    backswing_t: torch.Tensor,
    goal_dict: dict[str, float],
    contract: Be2eActionContract,
    overshoot_scale: float,
) -> torch.Tensor:
    q_goal = _dict_to_joint_tensor(joint_names, goal_dict, backswing_t)
    if overshoot_scale > 0.0:
        for jname in goal_dict:
            j = joint_names.index(jname)
            delta = q_goal[:, j] - backswing_t[:, j]
            sgn = torch.sign(delta)
            q_goal[:, j] = q_goal[:, j] + sgn * overshoot_scale * contract.official_scale[j]
    return torch.clamp(q_goal, contract.target_lower, contract.target_upper)


def run_swing_base_worker(fix_base: bool, device: str) -> dict:
    """Measure real 4 Hz PD forehand swing speed ceiling with vs without overshoot & delay."""
    dt = 0.001
    overshoots = [0.0, 1.5, 2.0]
    goals = [("fh_mid", FH_MID_GOAL), ("fh_high", FH_HIGH_GOAL)]
    delay_modes = ["0ms", "10_40ms"]
    n_seeds = 4
    num_envs = len(overshoots) * len(goals) * len(delay_modes) * n_seeds

    sim, scene = _build_scene(
        num_envs=num_envs,
        dt=dt,
        fix_base=fix_base,
        device=device,
        delay_bounds=ACTUATOR_DELAY_S,
        velocity_racket_rig=False,
        racket_history=1,
    )
    robot = scene["robot"]
    shuttle = scene["shuttle"]
    dev = robot.device
    joint_names = list(robot.joint_names)
    sweet_id = robot.find_bodies("racket_sweet_spot")[0][0]
    fk = T1Kinematics()

    hard_limits = robot.data.joint_pos_limits[0]
    contracts = {sc: _make_contract(robot, sc) for sc in overshoots}
    arm_waist_ids = [
        joint_names.index(name)
        for name in (
            "Waist",
            "Right_Shoulder_Pitch",
            "Right_Shoulder_Roll",
            "Right_Elbow_Pitch",
            "Right_Elbow_Yaw",
        )
    ]

    q_ready_dict = {}
    q_ready_dict.update(LOWER_STANCES["squat_45deg"])
    q_ready_dict.update(mirror_right_arm(UPPER_GUARDS_RIGHT["upper_s1_guard"]))
    q_ready_base = _dict_to_joint_tensor(joint_names, q_ready_dict, robot.data.default_joint_pos)
    q_back = _dict_to_joint_tensor(joint_names, BACKSWING_POSE, q_ready_base)
    q_back = torch.clamp(q_back, contracts[0.0].soft_lower, contracts[0.0].soft_upper)

    q_fwd = torch.empty_like(q_ready_base)
    lags = torch.zeros(num_envs, dtype=torch.int64, device=dev)
    row_meta: list[tuple[str, float, str]] = []
    min_lag, max_lag = 10, 40
    k = 0
    for sc in overshoots:
        for pose_name, goal_dict in goals:
            for dmode in delay_modes:
                start_k = k
                for s in range(n_seeds):
                    if dmode == "10_40ms":
                        lags[k] = min_lag + round(s * (max_lag - min_lag) / max(n_seeds - 1, 1))
                    else:
                        lags[k] = 0
                    k += 1
                q_fwd[start_k:k] = _apply_swing_overshoot(
                    joint_names, q_back[start_k:k], goal_dict, contracts[sc], sc
                )
                row_meta.append((pose_name, sc, dmode))

    # Reset robot upright on grounded height (or elevated fixed base) and park shuttle away
    all_ids = torch.arange(num_envs, device=dev)
    root_state = robot.data.default_root_state.clone()
    root_state[:, :2] = scene.env_origins[:, :2]
    lean = torch.full((num_envs,), math.radians(5.0), device=dev)
    zeros = torch.zeros(num_envs, device=dev)
    root_state[:, 3:7] = quat_from_euler_xyz(zeros, lean, zeros)
    if fix_base:
        root_state[:, 2] = 0.70 + scene.env_origins[:, 2]
    else:
        root_state[:, 2] = grounded_root_height(fk, q_ready_base, joint_names, matrix_from_quat(root_state[:, 3:7]))
        root_state[:, 2] += scene.env_origins[:, 2]
    root_state[:, 7:] = 0.0
    robot.write_root_state_to_sim(root_state)
    robot.write_joint_state_to_sim(q_ready_base, torch.zeros_like(q_ready_base))
    _set_actuator_delay(robot, lags, all_ids)
    robot.set_joint_position_target(q_ready_base)

    shuttle_state = shuttle.data.default_root_state.clone()
    shuttle_state[:, :3] = scene.env_origins + torch.tensor([5.5, 4.0, 3.0], device=dev)
    shuttle_state[:, 7:] = 0.0
    shuttle.write_root_state_to_sim(shuttle_state)
    inactive = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    zero_t = torch.zeros((num_envs, 1, 3), device=dev)

    peak_speed = torch.zeros(num_envs, device=dev)
    peak_time_ms = torch.zeros(num_envs, device=dev)
    peak_tau = torch.zeros(num_envs, device=dev)
    peak_vel = torch.zeros(num_envs, device=dev)
    min_margin = torch.full((num_envs,), 1e9, device=dev)
    max_tilt_deg = torch.zeros(num_envs, device=dev)
    fallen = torch.zeros(num_envs, dtype=torch.bool, device=dev)

    n_settle = 250  # 0.00 - 0.25 s
    n_windup = 450  # 0.25 - 0.45 s
    n_total = 950  # 0.45 - 0.95 s
    for step in range(n_total):
        if step < n_settle:
            q_cmd = q_ready_base
        elif step < n_windup:
            q_cmd = q_back
        else:
            q_cmd = q_fwd
        robot.set_joint_position_target(q_cmd)
        _apply_shuttle_wrench(shuttle, inactive, zero_t)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=dt)

        if step >= n_windup:
            t_since_ms = float(step - n_windup + 1) * dt * 1000.0
            spd = torch.linalg.norm(robot.data.body_com_lin_vel_w[:, sweet_id], dim=-1)
            better = spd > peak_speed
            peak_speed = torch.where(better, spd, peak_speed)
            peak_time_ms = torch.where(better, torch.full_like(peak_time_ms, t_since_ms), peak_time_ms)

            tau_max = robot.data.applied_torque[:, arm_waist_ids].abs().amax(dim=-1)
            vel_max = robot.data.joint_vel[:, arm_waist_ids].abs().amax(dim=-1)
            peak_tau = torch.maximum(peak_tau, tau_max)
            peak_vel = torch.maximum(peak_vel, vel_max)

            q_cur = robot.data.joint_pos
            marg = torch.minimum(q_cur - hard_limits[:, 0], hard_limits[:, 1] - q_cur).amin(dim=-1)
            min_margin = torch.minimum(min_margin, marg)

        tilt_rad = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        max_tilt_deg = torch.maximum(max_tilt_deg, torch.rad2deg(tilt_rad))
        if not fix_base:
            rz = robot.data.root_pos_w[:, 2] - scene.env_origins[:, 2]
            fallen = fallen | (rz < 0.35) | (tilt_rad > math.radians(45.0))

    rows: list[dict] = []
    for r_idx, (pose_name, sc, dmode) in enumerate(row_meta):
        sl = slice(r_idx * n_seeds, (r_idx + 1) * n_seeds)
        rows.append(
            {
                "pose": pose_name,
                "overshoot_scale": sc,
                "delay_mode": dmode,
                "peak_sweet_speed_mps": float(peak_speed[sl].mean().item()),
                "time_to_peak_ms": float(peak_time_ms[sl].mean().item()),
                "peak_abs_torque_nm": float(peak_tau[sl].max().item()),
                "peak_abs_vel_rps": float(peak_vel[sl].max().item()),
                "min_hard_margin_rad": float(min_margin[sl].min().item()),
                "max_tilt_deg": float(max_tilt_deg[sl].max().item()),
                "falls": int(fallen[sl].sum().item()),
            }
        )
    return {"fix_base": fix_base, "dt": dt, "rows": rows}


def _arm_distances(right_arm: dict[str, float]) -> dict[str, float]:
    poses = json.loads(POSES_JSON.read_text())
    by_id = {p["id"]: p["q"] for p in poses}
    keys = ("Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw")
    out: dict[str, float] = {}
    for pid in ("fh_mid", "fh_high", "bh_mid", "bh_high"):
        ref = by_id[pid]
        sq = sum((right_arm[k] - float(ref.get(k, 0.0))) ** 2 for k in keys)
        out[pid] = math.sqrt(sq)
    return out


def _reset_anchor_envs(
    robot,
    shuttle,
    scene: InteractiveScene,
    fk: T1Kinematics,
    joint_names: list[str],
    q_init: torch.Tensor,
    lags: torch.Tensor,
    lean_rad: torch.Tensor,
) -> torch.Tensor:
    """Place envs upright at grounded height with per-env forward lean and reset delay buffers."""
    num_envs = q_init.shape[0]
    dev = robot.device
    all_ids = torch.arange(num_envs, device=dev)
    root_state = robot.data.default_root_state.clone()
    root_state[:, :2] = scene.env_origins[:, :2]
    zeros = torch.zeros(num_envs, device=dev)
    root_state[:, 3:7] = quat_from_euler_xyz(zeros, lean_rad, zeros)
    rz_init = grounded_root_height(fk, q_init, joint_names, matrix_from_quat(root_state[:, 3:7]))
    root_state[:, 2] = rz_init + scene.env_origins[:, 2]
    root_state[:, 7:] = 0.0
    robot.write_root_state_to_sim(root_state)
    robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init))
    _set_actuator_delay(robot, lags, all_ids)
    robot.set_joint_position_target(q_init)

    shuttle_state = shuttle.data.default_root_state.clone()
    shuttle_state[:, :3] = scene.env_origins + torch.tensor([5.5, 4.0, 3.0], device=dev)
    shuttle_state[:, 7:] = 0.0
    shuttle.write_root_state_to_sim(shuttle_state)
    return rz_init


def _run_5s_open_loop_eval(
    sim: SimulationContext,
    scene: InteractiveScene,
    fk: T1Kinematics,
    joint_names: list[str],
    q_ready_envs: torch.Tensor,
    q_cmd_envs: torch.Tensor,
    lags: torch.Tensor,
    lean_envs: torch.Tensor,
    n_poses: int,
    n_seeds: int,
    ankle_balance_gain: tuple[float, float, float, float] | None = None,
) -> list[dict]:
    """Run 5.0 s constant position hold (or optional lightweight closed-loop ankle PD check)."""
    robot = scene["robot"]
    shuttle = scene["shuttle"]
    dev = robot.device
    dt = 0.001
    num_envs = q_ready_envs.shape[0]
    upper_ids = [
        joint_names.index(n)
        for n in (
            "AAHead_yaw",
            "Head_pitch",
            "Waist",
            "Left_Shoulder_Pitch",
            "Left_Shoulder_Roll",
            "Left_Elbow_Pitch",
            "Left_Elbow_Yaw",
            "Right_Shoulder_Pitch",
            "Right_Shoulder_Roll",
            "Right_Elbow_Pitch",
            "Right_Elbow_Yaw",
        )
    ]
    lower_ids = [i for i in range(len(joint_names)) if i not in upper_ids]
    ap_ids = [joint_names.index("Left_Ankle_Pitch"), joint_names.index("Right_Ankle_Pitch")]
    ar_ids = [joint_names.index("Left_Ankle_Roll"), joint_names.index("Right_Ankle_Roll")]
    hard_limits = robot.data.joint_pos_limits[0]
    lean_sin = torch.sin(lean_envs)

    rz_init = _reset_anchor_envs(robot, shuttle, scene, fk, joint_names, q_ready_envs, lags, lean_envs)
    robot.set_joint_position_target(q_cmd_envs)

    inactive = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    zero_t = torch.zeros((num_envs, 1, 3), device=dev)

    fallen = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    survival_s = torch.full((num_envs,), 5.0, device=dev)
    rz_02s = torch.zeros(num_envs, device=dev)
    rz_5s = torch.zeros(num_envs, device=dev)
    max_drift_after_02s = torch.zeros(num_envs, device=dev)
    max_xy_drift = torch.zeros(num_envs, device=dev)
    max_tilt_deg = torch.zeros(num_envs, device=dev)
    q_last_upright = q_ready_envs.clone()

    for step in range(5000):
        t_cur = (step + 1) * dt
        if ankle_balance_gain is None:
            q_step = q_cmd_envs
        else:
            kp_ap, kd_ap, kp_ar, kd_ar = ankle_balance_gain
            gx = robot.data.projected_gravity_b[:, 0] - lean_sin
            gy = robot.data.projected_gravity_b[:, 1]
            wx = robot.data.root_ang_vel_b[:, 0]
            wy = robot.data.root_ang_vel_b[:, 1]
            q_step = q_cmd_envs.clone()
            d_ap = (kp_ap * gx + kd_ap * wy).clamp(-0.35, 0.35).unsqueeze(-1)
            d_ar = (-kp_ar * gy + kd_ar * wx).clamp(-0.35, 0.35).unsqueeze(-1)
            q_step[:, ap_ids] = torch.clamp(q_step[:, ap_ids] + d_ap, hard_limits[ap_ids, 0], hard_limits[ap_ids, 1])
            q_step[:, ar_ids] = torch.clamp(q_step[:, ar_ids] + d_ar, hard_limits[ar_ids, 0], hard_limits[ar_ids, 1])
        robot.set_joint_position_target(q_step)
        _apply_shuttle_wrench(shuttle, inactive, zero_t)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=dt)

        root_local = robot.data.root_pos_w - scene.env_origins
        rz = root_local[:, 2]
        xy = torch.linalg.norm(root_local[:, :2], dim=-1)
        tilt_rad = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        tilt_deg = torch.rad2deg(tilt_rad)

        newly_fallen = (~fallen) & ((rz < 0.35) | (tilt_rad > math.radians(45.0)))
        survival_s = torch.where(newly_fallen, torch.full_like(survival_s, t_cur), survival_s)
        fallen = fallen | newly_fallen

        upright = ~fallen
        max_xy_drift = torch.where(upright, torch.maximum(max_xy_drift, xy), max_xy_drift)
        max_tilt_deg = torch.where(upright, torch.maximum(max_tilt_deg, tilt_deg), max_tilt_deg)
        q_last_upright = torch.where(upright.unsqueeze(-1), robot.data.joint_pos, q_last_upright)

        if step == 199:
            rz_02s = torch.where(upright, rz, rz_init)
        elif step > 199:
            drift = torch.abs(rz - rz_02s)
            max_drift_after_02s = torch.where(upright, torch.maximum(max_drift_after_02s, drift), max_drift_after_02s)
        if step == 4999:
            rz_5s = torch.where(upright, rz, rz_02s)

    q_err = q_last_upright - q_ready_envs
    rms_all = q_err.square().mean(dim=-1).sqrt()
    rms_up = q_err[:, upper_ids].square().mean(dim=-1).sqrt()
    rms_low = q_err[:, lower_ids].square().mean(dim=-1).sqrt()

    metrics: list[dict] = []
    for p_idx in range(n_poses):
        sl = slice(p_idx * n_seeds, (p_idx + 1) * n_seeds)
        metrics.append(
            {
                "falls_of_16": int(fallen[sl].sum().item()),
                "mean_survival_s": float(survival_s[sl].mean().item()),
                "root_z_02s": float(rz_02s[sl].mean().item()),
                "root_z_5s": float(rz_5s[sl].mean().item()),
                "sag_02s_m": float((rz_02s[sl] - rz_init[sl]).mean().item()),
                "drift_02_to_5s_m": float(max_drift_after_02s[sl].max().item()),
                "max_xy_drift_m": float(max_xy_drift[sl].max().item()),
                "max_tilt_deg": float(max_tilt_deg[sl].max().item()),
                "rms_q_err_all_rad": float(rms_all[sl].mean().item()),
                "rms_q_err_upper_rad": float(rms_up[sl].mean().item()),
                "rms_q_err_lower_rad": float(rms_low[sl].mean().item()),
            }
        )
    return metrics


def _build_anchor_grid(
    joint_names: list[str],
    default_joint_pos: torch.Tensor,
) -> tuple[list[tuple[str, str, str, dict[str, float], float]], torch.Tensor, torch.Tensor]:
    """Construct the exact 3x4 ready-stance grid (+ default_q) shared across stiff & 4 Hz workers."""
    grid: list[tuple[str, str, str, dict[str, float], float]] = []
    for low_name, low_q in LOWER_STANCES.items():
        for up_name, up_right in UPPER_GUARDS_RIGHT.items():
            full_q = {}
            full_q.update(low_q)
            full_q.update(mirror_right_arm(up_right))
            grid.append((f"{low_name}+{up_name}", low_name, up_name, full_q, math.radians(5.0)))
    grid.append(("default_q", "default_q", "default_q", {}, 0.0))

    q_ready_unique = torch.stack(
        [
            _dict_to_joint_tensor(joint_names, qd, default_joint_pos[:1])[0]
            for _, _, _, qd, _ in grid
        ],
        dim=0,
    )
    lean_unique = torch.tensor([lean for _, _, _, _, lean in grid], device=default_joint_pos.device)
    return grid, q_ready_unique, lean_unique


def run_waist_sign_worker(device: str) -> dict:
    """Verify exact sign identity between pelvis_yaw (Waist link), trunk_yaw, and q_waist."""
    dt = 0.001
    waist_cmds = [-0.8, -0.4, 0.0, 0.4, 0.8]
    num_envs = len(waist_cmds)
    sim, scene = _build_scene(
        num_envs=num_envs,
        dt=dt,
        fix_base=False,
        device=device,
        delay_bounds=None,
        stiff_pd_rig=True,
        racket_history=1,
    )
    robot = scene["robot"]
    shuttle = scene["shuttle"]
    dev = robot.device
    joint_names = list(robot.joint_names)
    fk = T1Kinematics()

    waist_j = joint_names.index("Waist")
    waist_body_id = robot.find_bodies("Waist")[0][0]
    lf_id = robot.find_bodies("left_foot_link")[0][0]
    rf_id = robot.find_bodies("right_foot_link")[0][0]

    base_q_dict = {}
    base_q_dict.update(LOWER_STANCES["squat_45deg"])
    base_q_dict.update(mirror_right_arm(UPPER_GUARDS_RIGHT["upper_sym_neutral"]))
    q_init = _dict_to_joint_tensor(joint_names, base_q_dict, robot.data.default_joint_pos)
    q_cmd = q_init.clone()
    q_cmd[:, waist_j] = torch.tensor(waist_cmds, device=dev)

    zero_lags = torch.zeros(num_envs, dtype=torch.int64, device=dev)
    lean_envs = torch.full((num_envs,), math.radians(5.0), device=dev)

    # 1) Kinematic sim.forward() sweep with Trunk held at yaw=0
    _reset_anchor_envs(robot, shuttle, scene, fk, joint_names, q_cmd, zero_lags, lean_envs)
    scene.write_data_to_sim()
    sim.forward()
    t_yaw_kin = yaw_from_quat(robot.data.root_quat_w)
    p_yaw_kin = yaw_from_quat(robot.data.body_link_quat_w[:, waist_body_id])
    q_meas_kin = robot.data.joint_pos[:, waist_j]
    err_kin = wrap_to_pi(p_yaw_kin - t_yaw_kin - q_meas_kin)
    kin_rows = [
        {
            "q_waist": round(float(q_meas_kin[i].item()), 5),
            "trunk_yaw": round(float(t_yaw_kin[i].item()), 5),
            "pelvis_yaw": round(float(p_yaw_kin[i].item()), 5),
            "identity_err_rad": float(err_kin[i].abs().item()),
        }
        for i in range(num_envs)
    ]

    # 2) Dynamic 0.4 s grounded hold with feet planted at q_init and Waist swept to waist_cmds
    _reset_anchor_envs(robot, shuttle, scene, fk, joint_names, q_init, zero_lags, lean_envs)
    robot.set_joint_position_target(q_cmd)
    inactive = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    zero_t = torch.zeros((num_envs, 1, 3), device=dev)
    for _ in range(400):
        robot.set_joint_position_target(q_cmd)
        _apply_shuttle_wrench(shuttle, inactive, zero_t)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=dt)

    t_yaw = yaw_from_quat(robot.data.root_quat_w)
    p_yaw = yaw_from_quat(robot.data.body_link_quat_w[:, waist_body_id])
    lf_yaw = yaw_from_quat(robot.data.body_link_quat_w[:, lf_id])
    rf_yaw = yaw_from_quat(robot.data.body_link_quat_w[:, rf_id])
    foot_yaw = 0.5 * (lf_yaw + rf_yaw)
    q_meas = robot.data.joint_pos[:, waist_j]
    err_dyn = wrap_to_pi(p_yaw - t_yaw - q_meas)
    dyn_rows = [
        {
            "q_waist_cmd": waist_cmds[i],
            "q_waist": round(float(q_meas[i].item()), 5),
            "trunk_yaw": round(float(t_yaw[i].item()), 5),
            "pelvis_yaw": round(float(p_yaw[i].item()), 5),
            "foot_yaw_mean": round(float(foot_yaw[i].item()), 5),
            "identity_err_rad": float(err_dyn[i].abs().item()),
        }
        for i in range(num_envs)
    ]

    return {
        "formula": "pelvis_yaw = trunk_yaw + q_waist (waist joint +Z axis from Trunk parent to Waist child)",
        "kinematic_max_err_rad": float(err_kin.abs().max().item()),
        "dynamic_max_err_rad": float(err_dyn.abs().max().item()),
        "kinematic_rows": kin_rows,
        "dynamic_rows": dyn_rows,
    }


def run_anchor_calib_stiff_worker(device: str) -> dict:
    """Hold q_ready for 0.5 s with explicit PD to extract exact Newtonian closed-chain tau_g(q_ready)."""
    dt = 0.001
    sim, scene = _build_scene(
        num_envs=13,
        dt=dt,
        fix_base=False,
        device=device,
        delay_bounds=None,
        explicit_calib_rig=True,
        racket_history=1,
    )
    robot = scene["robot"]
    shuttle = scene["shuttle"]
    dev = robot.device
    joint_names = list(robot.joint_names)
    fk = T1Kinematics()
    hard_limits = robot.data.joint_pos_limits[0]

    grid, q_ready_unique, lean_unique = _build_anchor_grid(joint_names, robot.data.default_joint_pos)
    num_envs = len(grid)
    zero_lags = torch.zeros(num_envs, dtype=torch.int64, device=dev)
    rz_init = _reset_anchor_envs(robot, shuttle, scene, fk, joint_names, q_ready_unique, zero_lags, lean_unique)
    q_cmd = q_ready_unique.clone()
    robot.set_joint_position_target(q_cmd)

    inactive = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    zero_t = torch.zeros((num_envs, 1, 3), device=dev)
    fallen = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    tau_acc = torch.zeros((num_envs, len(joint_names)), device=dev)
    cnt = 0

    for step in range(500):
        robot.set_joint_position_target(q_cmd)
        _apply_shuttle_wrench(shuttle, inactive, zero_t)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=dt)

        rz = robot.data.root_pos_w[:, 2] - scene.env_origins[:, 2]
        tilt_rad = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        fallen = fallen | (rz < 0.35) | (tilt_rad > math.radians(45.0))
        if step < 350 and (step + 1) % 20 == 0:
            q_cmd = torch.clamp(q_cmd + 6.0 * (q_ready_unique - robot.data.joint_pos) * 0.02, hard_limits[:, 0], hard_limits[:, 1])
        elif step >= 350:
            tau_acc += robot.data.applied_torque
            cnt += 1

    tau_mean = tau_acc / float(max(cnt, 1))
    q_err = robot.data.joint_pos - q_ready_unique
    rms_q_err = q_err.square().mean(dim=-1).sqrt()
    max_q_err = q_err.abs().amax(dim=-1)
    rms_qd = robot.data.joint_vel.square().mean(dim=-1).sqrt()
    rz_final = robot.data.root_pos_w[:, 2] - scene.env_origins[:, 2]
    sag_05s = rz_final - rz_init
    tilt_deg = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))

    rows: list[dict] = []
    for idx, (pose_name, low_name, up_name, _, lean_rad) in enumerate(grid):
        rows.append(
            {
                "pose": pose_name,
                "lower": low_name,
                "upper": up_name,
                "stiff_calib": {
                    "root_z_init": float(rz_init[idx].item()),
                    "root_z_05s": float(rz_final[idx].item()),
                    "sag_05s_m": float(sag_05s[idx].item()),
                    "lean_target_deg": round(math.degrees(lean_rad), 2),
                    "tilt_deg_05s": float(tilt_deg[idx].item()),
                    "falls": int(fallen[idx].item()),
                    "rms_q_err_rad": float(rms_q_err[idx].item()),
                    "max_abs_q_err_rad": float(max_q_err[idx].item()),
                    "rms_qd_rps": float(rms_qd[idx].item()),
                    "q_ready": {joint_names[j]: round(float(q_ready_unique[idx, j].item()), 5) for j in range(len(joint_names))},
                    "tau_g_nm": {joint_names[j]: round(float(tau_mean[idx, j].item()), 4) for j in range(len(joint_names))},
                },
            }
        )
    return {"dt": dt, "hold_s": 0.5, "stiffness": 400.0, "damping": 25.0, "armature": 0.08, "rows": rows}


def run_anchor_eval_4hz_worker(calib_path: Path, device: str) -> dict:
    """Evaluate 5 s 4 Hz PD open-loop and closed-loop ankle PD stability using calibrated tau_g."""
    dt = 0.001
    calib = json.loads(calib_path.read_text())
    n_poses = len(calib["rows"])
    n_seeds = 16
    num_envs = n_poses * n_seeds

    sim, scene = _build_scene(
        num_envs=num_envs,
        dt=dt,
        fix_base=False,
        device=device,
        delay_bounds=ACTUATOR_DELAY_S,
        velocity_racket_rig=False,
        racket_history=1,
    )
    robot = scene["robot"]
    dev = robot.device
    joint_names = list(robot.joint_names)
    fk = T1Kinematics()
    contract = _make_contract(robot, overshoot_scale=0.0)
    hard_limits = robot.data.joint_pos_limits[0]

    kp_vec = torch.zeros(len(joint_names), device=dev)
    for actuator in robot.actuators.values():
        idx_list, _ = robot.find_joints(list(actuator.joint_names), preserve_order=True)
        kp_vec[idx_list] = actuator.stiffness[0]

    grid, q_ready_unique, lean_unique = _build_anchor_grid(joint_names, robot.data.default_joint_pos)
    tau_unique = torch.tensor(
        [[r["stiff_calib"]["tau_g_nm"][jn] for jn in joint_names] for r in calib["rows"]],
        device=dev,
        dtype=torch.float32,
    )
    q_anchor_unique = torch.clamp(
        q_ready_unique + tau_unique / kp_vec.clamp_min(1e-6), hard_limits[:, 0], hard_limits[:, 1]
    )

    q_ready_envs = q_ready_unique.repeat_interleave(n_seeds, dim=0)
    q_anchor_envs = q_anchor_unique.repeat_interleave(n_seeds, dim=0)
    lean_envs = lean_unique.repeat_interleave(n_seeds, dim=0)

    gen = torch.Generator(device=dev).manual_seed(42)
    rand_lags = torch.randint(10, 41, (n_seeds,), generator=gen, device=dev).repeat(n_poses)
    zero_lags = torch.zeros(num_envs, dtype=torch.int64, device=dev)

    ol_10_40 = _run_5s_open_loop_eval(
        sim, scene, fk, joint_names, q_ready_envs, q_anchor_envs, rand_lags, lean_envs, n_poses, n_seeds
    )
    ol_0 = _run_5s_open_loop_eval(
        sim, scene, fk, joint_names, q_ready_envs, q_anchor_envs, zero_lags, lean_envs, n_poses, n_seeds
    )
    unc_10_40 = _run_5s_open_loop_eval(
        sim, scene, fk, joint_names, q_ready_envs, q_ready_envs, rand_lags, lean_envs, n_poses, n_seeds
    )
    cl_ankle = _run_5s_open_loop_eval(
        sim,
        scene,
        fk,
        joint_names,
        q_ready_envs,
        q_anchor_envs,
        rand_lags,
        lean_envs,
        n_poses,
        n_seeds,
        ankle_balance_gain=(1.8, 0.30, 1.5, 0.25),
    )

    rows: list[dict] = []
    for idx in range(n_poses):
        qa = q_anchor_unique[idx]
        qr = q_ready_unique[idx]
        soft_exc = torch.maximum(contract.soft_lower - qa, qa - contract.soft_upper).clamp_min(0.0)
        a_sent_anc = (qa - contract.default_q) / contract.official_scale
        rows.append(
            {
                "max_abs_q_anchor_minus_q_ready_rad": float((qa - qr).abs().max().item()),
                "max_soft_limit_excess_rad": float(soft_exc.max().item()),
                "max_abs_a_sent_anchor": float(a_sent_anc.abs().max().item()),
                "q_anchor": {joint_names[j]: round(float(qa[j].item()), 5) for j in range(len(joint_names))},
                "a_sent_anchor": {joint_names[j]: round(float(a_sent_anc[j].item()), 5) for j in range(len(joint_names))},
                "open_loop_delay_10_40ms": ol_10_40[idx],
                "open_loop_delay_0ms": ol_0[idx],
                "uncompensated_delay_10_40ms": unc_10_40[idx],
                "closed_loop_ankle_pd_check": cl_ankle[idx],
            }
        )

    return {
        "dt": dt,
        "delay_range_steps": [10, 40],
        "n_seeds_per_pose": n_seeds,
        "kp_by_joint": {joint_names[j]: round(float(kp_vec[j].item()), 3) for j in range(len(joint_names))},
        "t1_action_scale": {
            joint_names[j]: round(float(contract.official_scale[j].item()), 5) for j in range(len(joint_names))
        },
        "rows": rows,
    }


def main() -> None:
    """Execute the single requested worker subprocess and write its JSON output."""
    exit_code = 0
    try:
        if CLI_ARGS._worker == "tunneling_dt":
            result = run_tunneling_dt_worker(CLI_ARGS._dt, CLI_ARGS.device)
        elif CLI_ARGS._worker == "swing_base":
            result = run_swing_base_worker(bool(CLI_ARGS._fix_base), CLI_ARGS.device)
        elif CLI_ARGS._worker == "waist_sign":
            result = run_waist_sign_worker(CLI_ARGS.device)
        elif CLI_ARGS._worker == "anchor_calib_stiff":
            result = run_anchor_calib_stiff_worker(CLI_ARGS.device)
        elif CLI_ARGS._worker == "anchor_eval_4hz":
            result = run_anchor_eval_4hz_worker(CLI_ARGS._calib_in, CLI_ARGS.device)
        else:
            raise ValueError(f"Unknown worker: {CLI_ARGS._worker}")

        CLI_ARGS._worker_out.parent.mkdir(parents=True, exist_ok=True)
        CLI_ARGS._worker_out.write_text(json.dumps(result, indent=2) + "\n")
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        # Omniverse SimulationApp.close() can deadlock in headless subprocesses; flush and exit cleanly.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)


main()
