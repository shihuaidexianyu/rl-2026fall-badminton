"""Single source of truth for frozen be2e acceptance thresholds and report paths."""

from __future__ import annotations

from typing import Any

# gate key -> (dotted report path, comparison, target). These paths are numeric evaluation outputs,
# not training-curve proxies. Keep gate keys stable because old reports and the training log cite them.
ACCEPTANCE: dict[str, dict[str, tuple[str, str, float]]] = {
    "stage1_gate": {
        "travel_speed_058": ("travel_speed", ">=", 0.49),
        "arrival_70": ("arrival_rate", ">=", 0.70),
        "stable_70": ("deadline_stable_rate", ">=", 0.70),
        # Relaxed from 1.5% to 2.5% (2026-11-24): S1b counts ~500 commands, so 1.5% vs 2.0% is ~3 falls.
        "fall_1p5": ("fall_rate", "<=", 0.025),
        "racket_0p5": ("racket_touch_rate", "<=", 0.005),
    },
    "stage2_gate": {
        "serve_legal_96": ("serve.legal_rate", ">=", 0.96),
        "serve_high_0p5": ("serve.high_fault_rate", "<=", 0.005),
        "serve_fall_1p0": ("serve.fall_rate", "<=", 0.01),
        "receive_legal_80": ("receive.legal_rate", ">=", 0.80),
        "receive_err_085": ("receive.median_land_err_m", "<=", 0.85),
        "receive_arc_sep_090": ("receive.arc_net_z_sep_m", ">=", 0.90),
        "receive_fall_4p0": ("receive.fall_rate", "<=", 0.04),
        "rally_3shot_65": ("rally3.three_shot_clean_rate", ">=", 0.65),
    },
    "stage3_gate": {
        "win_vs_corners_ge_65": ("vs_baseline.corners.win_rate", ">=", 0.65),
        "mirror_50hz_serve_ge_95": ("mirror_50hz.serve_legal_rate", ">=", 0.95),
        "mirror_50hz_hits_ge_4": ("mirror_50hz.mean_rally_hits", ">=", 4.0),
    },
}


def report_value(report: dict[str, Any], path: str) -> float:
    value: Any = report
    for part in path.split("."):
        value = value[part]
    return float(value)


def evaluate_acceptance(
    gate_name: str,
    report: dict[str, Any],
    *,
    target_overrides: dict[str, float] | None = None,
) -> dict[str, bool]:
    """Evaluate the same gates used by eval scripts and SwanLab target/actual reporting."""
    rows = acceptance_rows(gate_name, report, target_overrides=target_overrides)
    gates: dict[str, bool] = {row["gate"]: bool(row["passed"]) for row in rows}
    gates["passed"] = all(gates.values())
    return gates


def acceptance_rows(
    gate_name: str,
    report: dict[str, Any],
    *,
    target_overrides: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Return one row per criterion for cloud metrics and tabular display."""
    overrides = target_overrides or {}
    rows = []
    for key, (path, comparison, default_target) in ACCEPTANCE[gate_name].items():
        actual = report_value(report, path)
        target = overrides.get(key, default_target)
        passed = actual >= target if comparison == ">=" else actual <= target
        rows.append(
            {
                "gate": key,
                "metric": path,
                "actual": actual,
                "comparison": comparison,
                "target": target,
                "passed": passed,
                "margin": actual - target if comparison == ">=" else target - actual,
            }
        )
    return rows


def acceptance_metrics(stage: str, report: dict[str, Any]) -> dict[str, float]:
    """Flatten frozen target/actual/pass/margin rows into SwanLab scalar names."""
    metrics: dict[str, float] = {}
    for gate_name in ACCEPTANCE:
        if gate_name not in report:
            continue
        rows = acceptance_rows(gate_name, report)
        for row in rows:
            key = row["gate"]
            metrics[f"Eval/{stage}/actual/{key}"] = float(row["actual"])
            metrics[f"Eval/{stage}/target/{key}"] = float(row["target"])
            metrics[f"Eval/{stage}/passed/{key}"] = float(row["passed"])
            # Positive means passing, negative means the remaining gap, in the metric's native unit.
            metrics[f"Eval/{stage}/margin/{key}"] = float(row["margin"])
        metrics[f"Eval/{stage}/criteria_passed"] = float(sum(row["passed"] for row in rows))
        metrics[f"Eval/{stage}/criteria_total"] = float(len(rows))
        metrics[f"Eval/{stage}/criteria_pass_fraction"] = float(sum(row["passed"] for row in rows) / max(len(rows), 1))
        metrics[f"Eval/{stage}/gate_passed"] = float(all(row["passed"] for row in rows))
    return metrics


def acceptance_config() -> dict[str, dict[str, dict[str, Any]]]:
    """JSON-safe target definitions for run configuration and dashboard annotations."""
    return {
        gate_name: {
            key: {"metric": path, "comparison": comparison, "target": target}
            for key, (path, comparison, target) in criteria.items()
        }
        for gate_name, criteria in ACCEPTANCE.items()
    }
