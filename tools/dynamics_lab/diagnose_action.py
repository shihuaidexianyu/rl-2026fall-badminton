"""Action Feasibility & Reward-Cliff Diagnostic CLI for Booster T1.

Use this BEFORE writing a new RL reward term:
  1. Define the target strike/posture (sweet-spot xyz, required face, desired elevation).
  2. This tool searches the true URDF + actuator space for feasible solutions, checks if
     there is a local-gradient cliff from ``DEFAULT_Q``, compares effort against the
     alternative face (e.g. backhand shortcut), and simulates 4 Hz PD transition time.
  3. Optionally appends the verified solution to ``poses.json`` for 3D web inspection.

Examples:
    python tools/dynamics_lab/diagnose_action.py --xyz 0.35 -0.45 1.10 --face forehand --elev 30
    python tools/dynamics_lab/diagnose_action.py --xyz 0.25 -0.35 1.55 --face forehand --elev 5 --save_id fh_overhead_new --save_name "正手头顶快杀"
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

try:
    from .t1_model import (
        DEFAULT_Q,
        E4310,
        E6408,
        HIT_CHAIN_JOINTS,
        RIGHT_ARM_JOINTS,
        T1Model,
        racket_target_score_np,
    )
except ImportError:
    from t1_model import (
        DEFAULT_Q,
        E4310,
        E6408,
        HIT_CHAIN_JOINTS,
        RIGHT_ARM_JOINTS,
        T1Model,
        racket_target_score_np,
    )

LAB_DIR = Path(__file__).resolve().parent
POSES_PATH = LAB_DIR / "poses.json"


def sim_pd_time_to_goal(
    model: T1Model, q_start: np.ndarray, q_goal: np.ndarray, max_s: float = 0.60, delay_ms: int = 25
) -> dict:
    """Simulate 4 Hz overdamped PD + speed-torque knee + delay along the 5-DOF hitting chain."""
    lo5 = np.array([model.joints[jn]["lower"] for jn in HIT_CHAIN_JOINTS], dtype=np.float64)
    hi5 = np.array([model.joints[jn]["upper"] for jn in HIT_CHAIN_JOINTS], dtype=np.float64)
    motors = [E4310, E4310, E4310, E4310, E6408]
    dt = 0.001
    q = q_start.copy()
    qd = np.zeros_like(q)
    t_90 = None
    init_err = float(np.linalg.norm(q_goal - q_start))
    for k in range(int(max_s / dt)):
        if k >= delay_ms:
            for i, m in enumerate(motors):
                tau = m.kp * (q_goal[i] - q[i]) - m.kd * qd[i]
                tmax = m.max_effort_at_vel(qd[i])
                tau = max(-tmax, min(tmax, tau))
                i_eff = m.armature * (3.5 if i < 4 else 6.0)
                qd[i] += (tau / i_eff) * dt
                q[i] = float(np.clip(q[i] + qd[i] * dt, lo5[i], hi5[i]))
        err = float(np.linalg.norm(q_goal - q))
        if t_90 is None and (init_err < 1e-3 or err <= 0.15 * init_err):
            t_90 = k
    return {
        "init_dq_rad": round(init_err, 2),
        "t_85pct_ms": t_90 if t_90 is not None else int(max_s * 1000),
        "final_err_rad": round(float(np.linalg.norm(q_goal - q)), 3),
    }


def diagnose(
    target_xyz: tuple[float, float, float],
    face: str,
    elev_deg: float,
    tol_pos: float = 0.12,
    tol_elev: float = 18.0,
    min_align: float = 0.60,
    root_z: float | None = None,
    start_pose_id: str | None = None,
    n_samples: int = 350_000,
    soft_factor: float = 0.95,
) -> dict:
    model = T1Model()
    rz = root_z if root_z is not None else model.ground_pose(DEFAULT_Q)["root_z"]
    face_sign = 1 if face == "forehand" else -1

    # Resolve starting pose
    q_start_map = dict(DEFAULT_Q)
    start_label = "DEFAULT_Q (Stage 1 垂手)"
    if start_pose_id and POSES_PATH.exists():
        for p in json.loads(POSES_PATH.read_text(encoding="utf-8")):
            if p["id"] == start_pose_id:
                q_start_map.update(p.get("q", {}))
                start_label = f"{p['id']} ({p['name']})"
                break
    q_start = np.array([q_start_map.get(jn, 0.0) for jn in HIT_CHAIN_JOINTS], dtype=np.float64)

    rng = np.random.default_rng(77)
    qs = {}
    for jn in RIGHT_ARM_JOINTS:
        slo, shi = model.soft_limits(jn, soft_factor)
        qs[jn] = rng.uniform(slo, shi, n_samples)
    wlo, whi = model.soft_limits("Waist", soft_factor)
    qs["Waist"] = rng.uniform(wlo, whi, n_samples)

    fk = model.fk_hit_chain_batch(
        qs["Right_Shoulder_Pitch"],
        qs["Right_Shoulder_Roll"],
        qs["Right_Elbow_Pitch"],
        qs["Right_Elbow_Yaw"],
        qs["Waist"],
        root_z=rz,
    )
    p_tgt = np.array(target_xyz, dtype=np.float64)
    el_rad = math.radians(elev_deg)
    n_tgt = np.array([math.cos(el_rad), 0.0, math.sin(el_rad)], dtype=np.float64)

    dist = np.linalg.norm(fk["sweet"] - p_tgt[None, :], axis=-1)
    n_out = face_sign * fk["nx"]
    align_x = n_out[:, 0]
    elev = np.degrees(np.arcsin(np.clip(n_out[:, 2], -1.0, 1.0)))
    no_ground = fk["tip"][:, 2] > 0.05

    # Check progressive bottleneck filtering to reveal WHY an action fails if infeasible!
    m_col = fk["valid"] & no_ground
    m_pos = m_col & (dist <= tol_pos)
    m_face = m_pos & (align_x >= min_align)
    m_full = m_face & (np.abs(elev - elev_deg) <= tol_elev)

    # Alternative (opposite) face at the exact same target spot!
    n_alt = -face_sign * fk["nx"]
    elev_alt = np.degrees(np.arcsin(np.clip(n_alt[:, 2], -1.0, 1.0)))
    m_alt = m_pos & (n_alt[:, 0] >= min_align) & (np.abs(elev_alt - elev_deg) <= tol_elev)

    q_all = np.stack([qs[jn] for jn in HIT_CHAIN_JOINTS], axis=-1)
    dq_start = np.linalg.norm(q_all - q_start[None, :], axis=-1)

    result: dict = {
        "target_xyz": list(target_xyz),
        "face": face,
        "elev_deg": elev_deg,
        "start_pose": start_label,
        "root_z": round(rz, 3),
        "funnel": {
            "total_samples": n_samples,
            "no_self_col_or_ground": int(m_col.sum()),
            "pos_reachable": int(m_pos.sum()),
            "pos_and_face_forward": int(m_face.sum()),
            "full_feasible": int(m_full.sum()),
            "alt_face_feasible": int(m_alt.sum()),
        },
        "feasible": bool(m_full.any()),
    }

    # Gradient cliff check from start pose
    lo5 = np.array([model.joints[jn]["lower"] for jn in HIT_CHAIN_JOINTS], dtype=np.float64)
    hi5 = np.array([model.joints[jn]["upper"] for jn in HIT_CHAIN_JOINTS], dtype=np.float64)

    def eval_q5(q5: np.ndarray, f_sign: int = face_sign):
        fk1 = model.fk_hit_chain_batch(
            np.array([q5[0]]),
            np.array([q5[1]]),
            np.array([q5[2]]),
            np.array([q5[3]]),
            np.array([q5[4]]),
            root_z=rz,
        )
        return racket_target_score_np(fk1["sweet"][0], fk1["nx"][0], p_tgt, n_tgt, face_sign=f_sign)

    s_req0, _, _, d0, ang0 = eval_q5(q_start, face_sign)
    s_alt0, _, _, _, ang_alt0 = eval_q5(q_start, -face_sign)
    grad = np.zeros(5)
    eps = 1e-4
    for i in range(5):
        qp, qm = q_start.copy(), q_start.copy()
        qp[i] = min(hi5[i], qp[i] + eps)
        qm[i] = max(lo5[i], qm[i] - eps)
        grad[i] = (eval_q5(qp, face_sign)[0] - eval_q5(qm, face_sign)[0]) / max(qp[i] - qm[i], 1e-6)

    q_asc = q_start.copy()
    for _ in range(60):
        g = np.zeros(5)
        for i in range(5):
            qp, qm = q_asc.copy(), q_asc.copy()
            qp[i] = min(hi5[i], qp[i] + eps)
            qm[i] = max(lo5[i], qm[i] - eps)
            g[i] = (eval_q5(qp, face_sign)[0] - eval_q5(qm, face_sign)[0]) / max(qp[i] - qm[i], 1e-6)
        q_asc = np.clip(q_asc + 0.15 * g, lo5, hi5)
    s_asc, _, _, d_asc, ang_asc = eval_q5(q_asc, face_sign)

    result["cliff_check"] = {
        "start_score_req": round(s_req0, 3),
        "start_score_alt": round(s_alt0, 3),
        "alt_shortcut_risk": bool(s_alt0 > s_req0 * 1.15),
        "local_ascent_score": round(s_asc, 3),
        "local_ascent_dist_m": round(d_asc, 3),
        "local_ascent_ang_deg": round(ang_asc, 1),
        "trapped_in_local_opt": bool(d_asc > tol_pos * 1.5 or ang_asc > 25.0),
        "start_grad": {jn: round(float(g), 4) for jn, g in zip(HIT_CHAIN_JOINTS, grad)},
    }

    if m_full.any():
        # Pick best balanced solution (close to start + centered in joint limits + exact pose)
        idxs = np.where(m_full)[0]
        score = dist[idxs] * 2.0 + np.abs(elev[idxs] - elev_deg) * 0.01 + dq_start[idxs] * 0.18
        best_i = int(idxs[np.argmin(score)])
        q_best = q_all[best_i]
        pd_info = sim_pd_time_to_goal(model, q_start, q_best)

        # Check gradient sign conflict between start_grad and (q_best - q_start)
        delta_dir = q_best - q_start
        conflicts = [jn for jn, g, dq in zip(HIT_CHAIN_JOINTS, grad, delta_dir) if abs(dq) > 0.25 and g * dq < -0.005]
        result["cliff_check"]["grad_sign_conflicts"] = conflicts

        result["best_solution"] = {
            "q": {jn: round(float(v), 3) for jn, v in zip(HIT_CHAIN_JOINTS, q_best)},
            "sweet": [round(float(x), 3) for x in fk["sweet"][best_i]],
            "grip_z": round(float(fk["grip"][best_i, 2]), 3),
            "elbow_z": round(float(fk["elbow"][best_i, 2]), 3),
            "tip_z": round(float(fk["tip"][best_i, 2]), 3),
            "align_x": round(float(align_x[best_i]), 3),
            "elev_deg": round(float(elev[best_i]), 1),
            "pd_transition": pd_info,
        }
        result["manifold_summary"] = {
            "dq_p10": round(float(np.percentile(dq_start[m_full], 10)), 2),
            "dq_p50": round(float(np.median(dq_start[m_full])), 2),
            "alt_dq_p10": round(float(np.percentile(dq_start[m_alt], 10)), 2) if m_alt.any() else None,
            "grip_z_band": [
                round(float(np.percentile(fk["grip"][m_full, 2], 10)), 2),
                round(float(np.percentile(fk["grip"][m_full, 2], 90)), 2),
            ],
            "elbow_z_band": [
                round(float(np.percentile(fk["elbow"][m_full, 2], 10)), 2),
                round(float(np.percentile(fk["elbow"][m_full, 2], 90)), 2),
            ],
            "joint_p10_p90": {
                jn: [
                    round(float(np.percentile(qs[jn][m_full], 10)), 2),
                    round(float(np.percentile(qs[jn][m_full], 90)), 2),
                ]
                for jn in HIT_CHAIN_JOINTS
            },
        }
    else:
        # Tell user what the closest achievable point & elevation are!
        if m_face.any():
            el_avail = elev[m_face]
            result["failure_reason"] = (
                f"位置与拍面朝网均可达(n={m_face.sum()})，但仰角达不到 {elev_deg:.0f}°±{tol_elev:.0f}°！"
                f"该位置实际可达仰角区间: [{el_avail.min():.1f}°, {el_avail.max():.1f}°] (中位 {np.median(el_avail):.1f}°)"
            )
        elif m_pos.any():
            ax_avail = align_x[m_pos]
            result["failure_reason"] = (
                f"甜区位置可达(n={m_pos.sum()})，但该拍面({face})无法朝网(要求 align≥{min_align})！"
                f"该位置最大 align_x = {ax_avail.max():.2f}"
            )
        else:
            d_min = float(dist[m_col].min())
            result["failure_reason"] = (
                f"几何不可达！在 root_z={rz:.2f}m 下，最近无碰撞甜区仍差 {d_min:.2f} m（需移动站位或起跳/下蹲）"
            )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--xyz", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="Target sweet spot (m)"
    )
    parser.add_argument("--face", choices=("forehand", "backhand"), default="forehand")
    parser.add_argument("--elev", type=float, default=25.0, help="Desired outward face elevation (deg)")
    parser.add_argument("--tol_pos", type=float, default=0.12, help="Position tolerance radius (m)")
    parser.add_argument("--tol_elev", type=float, default=18.0, help="Elevation tolerance (deg)")
    parser.add_argument("--start_pose", default=None, help="Starting pose ID from poses.json (default: DEFAULT_Q)")
    parser.add_argument("--root_z", type=float, default=None, help="Override standing root_z (m)")
    parser.add_argument("--save_id", default=None, help="Save best feasible pose into poses.json under this ID")
    parser.add_argument("--save_name", default=None, help="Display name when saving into poses.json")
    args = parser.parse_args()

    res = diagnose(
        tuple(args.xyz),
        face=args.face,
        elev_deg=args.elev,
        tol_pos=args.tol_pos,
        tol_elev=args.tol_elev,
        root_z=args.root_z,
        start_pose_id=args.start_pose,
    )

    f = res["funnel"]
    cc = res["cliff_check"]
    print(f"=== T1 ACTION DIAGNOSTIC: {args.face.upper()} @ xyz={args.xyz}, elev={args.elev:+.0f}° ===")
    print(f"  Start pose : {res['start_pose']} (root_z={res['root_z']}m)")
    print(
        f"  Feasibility funnel: valid={f['no_self_col_or_ground']} -> pos_ok={f['pos_reachable']} "
        f"-> face_fwd={f['pos_and_face_forward']} -> FULL_OK={f['full_feasible']} "
        f"(opposite_face_OK={f['alt_face_feasible']})"
    )
    print(
        f"  Cliff check: start_score req={cc['start_score_req']} vs alt={cc['start_score_alt']} "
        f"| local_ascent -> score={cc['local_ascent_score']}, dist={cc['local_ascent_dist_m']}m, "
        f"ang={cc['local_ascent_ang_deg']}°"
    )
    if cc["trapped_in_local_opt"]:
        print("  [WARN] 存在局部梯度悬崖！直接用 racket_target 从该起点出发会卡死在局部极值，需要引拍/挑臂预备引导。")
    if cc["alt_shortcut_risk"]:
        print("  [WARN] 对侧拍面在起点得分更高！若无明确正手绑定或抬臂引导，策略极易退化为替代拍面。")

    if not res["feasible"]:
        print(f"  [FAIL] {res['failure_reason']}")
        return

    b = res["best_solution"]
    ms = res["manifold_summary"]
    print("\n  [OK] Best Feasible Posture:")
    print(f"    q (rad) : {b['q']}")
    print(
        f"    geom    : sweet={b['sweet']}, grip_z={b['grip_z']}m, elbow_z={b['elbow_z']}m, "
        f"tip_z={b['tip_z']}m, align_x={b['align_x']}, elev={b['elev_deg']:+.1f}°"
    )
    print(
        f"    4Hz PD  : ||dq||={b['pd_transition']['init_dq_rad']} rad, "
        f"85% reach time ≈ {b['pd_transition']['t_85pct_ms']} ms"
    )
    if cc.get("grad_sign_conflicts"):
        print(f"    [CLIFF] 起点梯度与目标方向相反的关节: {cc['grad_sign_conflicts']}")
    print("\n  Recommended Feature Bands (P10–P90 across feasible manifold):")
    print(f"    grip_z  : {ms['grip_z_band']} m  |  elbow_z : {ms['elbow_z_band']} m")
    print(f"    ||dq||  : P10={ms['dq_p10']} rad (P50={ms['dq_p50']}) vs alt_face P10={ms['alt_dq_p10']}")
    for jn, rng_pair in ms["joint_p10_p90"].items():
        print(f"    {jn:22s}: [{rng_pair[0]:+.2f}, {rng_pair[1]:+.2f}] rad")

    if args.save_id:
        poses = json.loads(POSES_PATH.read_text(encoding="utf-8")) if POSES_PATH.exists() else []
        poses = [p for p in poses if p["id"] != args.save_id]
        poses.append(
            {
                "id": args.save_id,
                "name": args.save_name or args.save_id,
                "category": args.face,
                "desc": (
                    f"由 diagnose_action 自动求解：{args.face} @ {args.xyz}, elev={b['elev_deg']:+.1f}°, "
                    f"grip_z={b['grip_z']}m, 4Hz PD 耗时≈{b['pd_transition']['t_85pct_ms']}ms。"
                ),
                "q": b["q"],
                "root_rpy": [0.0, 0.0, 0.0],
                "z_lift": 0.0,
            }
        )
        POSES_PATH.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  Saved pose '{args.save_id}' to {POSES_PATH}. Run build_web.py to refresh HTML.")


if __name__ == "__main__":
    main()
