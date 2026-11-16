"""Analyze policy-free Isaac collision sweeps; write CSV, JSON and report figures.

python code/analyze_racket_dynamics.py --data /abs/racket_dynamics_20261116
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def impact_metrics(row):
    """Resolve the measured impulse and local velocity in the incident face frame."""
    v, u, n = (np.asarray(row[k], dtype=float) for k in ("v_before", "racket_v_before", "face_normal"))
    dv = np.asarray(row["v_after"]) - v - np.asarray(row["external_dv"])
    closing = float(np.dot(u - v, n))
    dn = float(np.dot(dv, n))
    tangent = dv - dn * n
    u_after = np.asarray(row["racket_v_contact_after"])
    recoil = float(np.dot(u - u_after, n))
    e_pair = float(np.dot(np.asarray(row["v_contact_after"]) - u_after, n) / closing)
    # A multi-contact sequence does not define a single-impact restitution/mass.
    single = row.get("contact_segments", 1) == 1
    slip = v - u + np.cross(np.asarray(row["omega_ball_before"]), -0.025 * n)
    slip -= np.dot(slip, n) * n
    return {
        "closing": closing,
        "dv_normal": dn,
        "gain": dn / closing,
        "dv_tangent": float(np.linalg.norm(tangent)),
        "dv_tangent_y": float(tangent[1]),
        "slip_speed": float(np.linalg.norm(slip)),
        "direction_deg": float(np.rad2deg(np.arctan2(np.linalg.norm(tangent), dn))),
        "e_pair": e_pair if single else float("nan"),
        "recoil": recoil,
        "effective_mass": 0.00519 * dn / recoil if recoil > 1e-5 and single else float("nan"),
        "dv_x": dv[0],
        "dv_y": dv[1],
        "dv_z": dv[2],
        "normal_x": n[0],
        "normal_y": n[1],
        "normal_z": n[2],
        "collision_impulse_balance": float(abs(np.dot(0.00519 * dv + np.asarray(row["normal_sensor_impulse"]), n))),
    }


def distribution(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"count": 0}
    return dict(
        zip(
            ("count", "min", "median", "p95", "max", "mean"),
            (len(a), *map(float, np.percentile(a, (0, 50, 95, 100))), float(a.mean())),
        )
    )


def load(folder):
    data = json.loads((folder / "trials.json").read_text())
    for row in data:
        if row["contact"] and row["complete"]:
            row.update(impact_metrics(row))
    return data


def valid(rows):
    return [r for r in rows if r["contact"] and r["complete"]]


def describe(rows):
    center = [r for r in valid(rows) if r["group"] == "center" and r["incoming_n"] + r["racket_n"] >= 3.0]
    c = np.array([r["closing"] for r in center])
    dn = np.array([r["dv_normal"] for r in center])
    gain_fit = float(c @ dn / (c @ c)) if len(c) else None
    position = [r for r in rows if r["group"] == "position"]
    groups = {}
    for name in dict.fromkeys(r["group"] for r in rows):
        subset = [r for r in rows if r["group"] == name]
        hit = valid(subset)
        groups[name] = {
            "trials": len(subset),
            "contacts": sum(r["contact"] for r in subset),
            "complete": len(hit),
            **{k: distribution([r[k] for r in hit]) for k in ("gain", "direction_deg", "e_pair", "effective_mass")},
        }
    result = {
        "trials": len(rows),
        "contacts": sum(r["contact"] for r in rows),
        "complete": len(valid(rows)),
        "groups": groups,
        "nonseparating": sum(r["contact"] and not r["complete"] for r in rows),
    }
    if center:
        result["normal_center"] = {
            "count": len(center),
            "gain_fit": gain_fit,
            "gain": distribution([r["gain"] for r in center]),
            "e_pair": distribution([r["e_pair"] for r in center]),
            "effective_mass_kg": distribution([r["effective_mass"] for r in center]),
            "error_ideal_1_75": distribution(abs(dn - 1.75 * c) / (1.75 * c)),
            "error_fitted": distribution(abs(dn - gain_fit * c) / dn),
            "rmse_ideal_m_s": float(np.sqrt(np.mean((dn - 1.75 * c) ** 2))),
            "rmse_fitted_m_s": float(np.sqrt(np.mean((dn - gain_fit * c) ** 2))),
            "normal_impulse_residual_Ns": distribution([r["collision_impulse_balance"] for r in center]),
        }
    if position:
        masks = {
            "safe": lambda r: abs(r["offset_y"]) <= 0.05 and abs(r["offset_z"]) <= 0.075,
            "face": lambda r: abs(r["offset_y"]) <= 0.07 and abs(r["offset_z"]) <= 0.10,
            "edge": lambda r: abs(r["offset_y"]) > 0.07 or abs(r["offset_z"]) > 0.10,
        }
        result["position"] = {}
        for name, mask in masks.items():
            subset = [r for r in position if mask(r)]
            hit = valid(subset)
            result["position"][name] = {
                "count": len(subset),
                "hit": len(hit),
                **{k: distribution([r[k] for r in hit]) for k in ("gain", "direction_deg", "effective_mass")},
            }
        correct = sum(
            r["contact"] == (np.hypot(max(abs(r["offset_y"]) - 0.07, 0), max(abs(r["offset_z"]) - 0.10, 0)) < 0.025)
            for r in position
        )
        result["position"]["sphere_box_hit_prediction_correct"] = int(correct)
    poses = [r for r in valid(rows) if r["group"] == "pose"]
    if poses:
        result["poses"] = {
            str(i): {
                k: distribution([r[k] for r in poses if r["pose_id"] == i])
                for k in ("gain", "effective_mass", "e_pair")
            }
            for i in range(4)
        }
    return result


def save_figure(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_figures(datasets, out):
    driven, robot = datasets["driven_full"], datasets["robot_full_v2"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for rows, label, color in ((driven, "Driven rigid box", "#377eb8"), (robot, "Mounted T1 racket", "#e76f51")):
        a = [r for r in valid(rows) if r["group"] == "center" and r["incoming_n"] + r["racket_n"] >= 3.0]
        axes[0].scatter([r["closing"] for r in a], [r["dv_normal"] for r in a], s=14, alpha=0.5, label=label, c=color)
        axes[1].scatter([r["closing"] for r in a], [r["gain"] for r in a], s=14, alpha=0.5, label=label, c=color)
    x = np.linspace(0, 31, 200)
    axes[0].plot(x, 1.75 * x, "--", c=".35", label="Infinite-mass law: 1.75 c")
    axes[0].plot(x, 1.66 * x, ":", c="#e76f51", label="Mounted approximation: 1.66 c")
    axes[0].set(xlabel="Pre-impact normal closing speed c (m/s)", ylabel="Collision normal delta-v (m/s)")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Pre-impact normal closing speed c (m/s)", ylabel="Normal gain: delta-v / c", ylim=(1.62, 1.77))
    save_figure(fig, out, "01_normal_velocity")

    pos = [r for r in robot if r["group"] == "position" and r["incoming_n"] == 5.0]
    ys, zs = sorted({r["offset_y"] for r in pos}), sorted({r["offset_z"] for r in pos})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(
        axes,
        ("contact", "gain", "direction_deg"),
        ("Contact fraction", "Normal gain", "Impulse angle to face normal (deg)"),
    ):
        grid = np.full((len(zs), len(ys)), np.nan)
        for i, z in enumerate(zs):
            for j, y in enumerate(ys):
                samples = [r for r in pos if r["offset_y"] == y and r["offset_z"] == z and key in r]
                if samples:
                    grid[i, j] = np.mean([r[key] for r in samples])
        mesh = ax.pcolormesh(np.array(ys) * 100, np.array(zs) * 100, grid, shading="nearest", cmap="viridis")
        ax.plot(
            np.array([-0.07, 0.07, 0.07, -0.07, -0.07]) * 100,
            np.array([-0.10, -0.10, 0.10, 0.10, -0.10]) * 100,
            "w--",
            lw=1.5,
        )
        ax.set(xlabel="Nominal local y (cm)", ylabel="Nominal local z (cm)", title=title)
        fig.colorbar(mesh, ax=ax)
    save_figure(fig, out, "02_position_map")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for rows, label, color in ((driven, "Driven box", "#377eb8"), (robot, "Mounted racket", "#e76f51")):
        a = [r for r in valid(rows) if r["group"] == "oblique"]
        axes[0].scatter(
            [r["slip_speed"] / r["dv_normal"] for r in a],
            [r["dv_tangent"] / r["dv_normal"] for r in a],
            s=16,
            alpha=0.4,
            label=label,
            c=color,
        )
        resolved = datasets["driven_extras"] if label == "Driven box" else datasets["robot_extras_v2"]
        s = sorted(
            [r for r in valid(resolved) if r["group"] == "spin_resolved" and r["face"] == 1 and r["repeat"] == 0],
            key=lambda r: r["spin_z"],
        )
        axes[1].plot([r["spin_z"] for r in s], [r["dv_tangent_y"] for r in s], "o-", label=label, c=color)
    x = np.linspace(0, 2.5, 200)
    axes[0].axhline(0.275, c=".3", ls="--", label="Dynamic Coulomb ratio 0.275")
    axes[0].axhline(0.4, c=".6", ls=":", label="Static Coulomb ratio 0.4")
    axes[0].plot(x, 2 / 7 * x, c=".5", ls="-.", label="Ideal solid sphere sticking reference")
    axes[0].set(xlabel="Initial contact slip / normal delta-v", ylabel="Tangential / normal delta-v", ylim=(0, 0.44))
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="Initial ball spin z (rad/s)", ylabel="Tangential delta-v y (m/s)")
    axes[1].legend(fontsize=8)
    save_figure(fig, out, "03_friction_and_spin")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for rows, label, color in ((driven, "Driven box", "#377eb8"), (robot, "Mounted racket", "#e76f51")):
        a = [r for r in valid(rows) if r["group"] == "rotating" and r["face"] == 1 and r["repeat"] == 0]
        for ax, key in zip(axes, ("closing", "dv_normal")):
            for omega in (-10.0, 0.0, 10.0):
                s = sorted([r for r in a if r["angular_z"] == omega], key=lambda r: r["offset_y"])
                ax.plot(
                    [r["offset_y"] * 100 for r in s],
                    [r[key] for r in s],
                    marker="o",
                    ls={-10.0: "--", 0.0: ":", 10.0: "-"}[omega],
                    c=color,
                    label=f"{label}, omega={omega:g}",
                )
    axes[0].set(xlabel="Local y (cm)", ylabel="Measured local closing speed (m/s)")
    axes[1].set(xlabel="Local y (cm)", ylabel="Normal delta-v (m/s)")
    axes[1].legend(fontsize=7)
    save_figure(fig, out, "04_rotating_contact")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, label, marker, color in (
        ("robot_boundary", "Impact nominally at 12.0 ms", "o", "#377eb8"),
        ("robot_boundary_phase", "Impact nominally at 12.5 ms", "x", "#e76f51"),
    ):
        a = valid(datasets[key])
        axes[0].scatter(
            [r["closing"] for r in a], [r["e_pair"] for r in a], label=label, s=18, marker=marker, c=color, alpha=0.5
        )
        a = [r for r in a if r["racket_n"] == 0.0 and r["face"] == 1 and r["repeat"] == 0]
        a.sort(key=lambda r: r["incoming_n"])
        axes[1].plot([r["incoming_n"] for r in a], [r["e_pair"] for r in a], "o-", label=label, c=color)
    axes[0].axvline(0.5, c=".5", ls=":", label="Configured bounce threshold: 0.5 m/s")
    axes[0].set(xlabel="Measured closing speed (m/s)", ylabel="Relative separation restitution", ylim=(-0.04, 0.8))
    axes[1].set(
        xlabel="Incoming normal speed, stationary racket (m/s)",
        ylabel="Relative separation restitution",
        ylim=(-0.04, 0.8),
    )
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    save_figure(fig, out, "05_low_speed_phase")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    pose = [r for r in valid(datasets["robot_extras_v2"]) if r["group"] == "pose"]
    axes[0].boxplot(
        [[r["effective_mass"] * 1000 for r in pose if r["pose_id"] == i] for i in range(4)],
        tick_labels=["Default", "Pose 1", "Pose 2", "Pose 3"],
    )
    axes[0].set(ylabel="Inferred normal effective mass (g)", xlabel="Mounted arm configuration")
    for name, label, color in (
        ("driven_extras", "Driven box", "#377eb8"),
        ("robot_extras_v2", "Mounted racket", "#e76f51"),
    ):
        a = [r for r in valid(datasets[name]) if r["group"] == "tangent_motion" and r["face"] == 1 and r["repeat"] == 0]
        for vt in (0.0, 3.0, 8.0):
            s = sorted([r for r in a if r["incoming_y"] == vt], key=lambda r: r["racket_y"])
            axes[1].plot(
                [r["racket_y"] for r in s],
                [r["dv_tangent_y"] for r in s],
                marker="o",
                color=color,
                ls={0.0: ":", 3.0: "--", 8.0: "-"}[vt],
                label=f"{label}, ball vy={vt:g}",
            )
    axes[1].set(xlabel="Racket tangent speed y (m/s)", ylabel="Collision tangent delta-v y (m/s)")
    axes[1].legend(fontsize=7)
    save_figure(fig, out, "06_pose_and_tangent_speed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    out = args.data / "analysis"
    out.mkdir(exist_ok=True)
    names = (
        "driven_full",
        "robot_full_v2",
        "driven_boundary",
        "robot_boundary",
        "driven_half_dt",
        "robot_boundary_phase",
        "robot_half_dt_v2",
        "driven_extras",
        "robot_extras_v2",
    )
    datasets = {name: load(args.data / name) for name in names}
    summary = {name: describe(rows) for name, rows in datasets.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    rows = []
    for name, data in datasets.items():
        for row in data:
            rows.append({"dataset": name, **{k: v for k, v in row.items() if not isinstance(v, list)}})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "measurements.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    make_figures(datasets, out)
    print(out)
    for name in ("driven_full", "robot_full_v2"):
        print(name, json.dumps(summary[name]["normal_center"], indent=2))


if __name__ == "__main__":
    main()
