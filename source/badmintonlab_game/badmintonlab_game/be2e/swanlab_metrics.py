"""Curated SwanLab labels for finished aggregates. Training keeps its original metric keys."""

from __future__ import annotations

import re
from typing import Any

from .acceptance import ACCEPTANCE, report_value

METRIC_VIEWS = ("simple", "full")


def saved_metric_view(metadata: dict[str, Any]) -> str:
    """Chinese ``simple`` is the default; only an explicitly saved choice overrides it."""
    return metadata.get("metric_view", "simple")


# Source key, display label, conversion. Labels share one section/metric separator.
_TRAIN = (
    ("Progress/iterations_completed", "训练/已完成轮数", 1),
    ("Progress/estimated_eta_s", "训练/本段预计剩余 (分钟)", 1 / 60),
    ("Throughput/learner_samples_per_s", "训练/采样速度 (步每秒)", 1),
    ("Train/mean_reward", "训练/平均回合奖励", 1),
    ("LearningState/actor_active", "优化/策略更新 (0或1)", 1),
    ("LearningState/actor_lr", "优化/策略学习率", 1),
    ("LearningState/critic_ev", "优化/价值预测解释方差", 1),
    ("Loss/mean_kl", "优化/策略更新幅度 (KL)", 1),
    ("Policy/action_std_mean", "优化/探索噪声标准差", 1),
    ("Episode_Termination/fall", "表现/跌倒率 (%)", 100),
    ("Loco/track_kernel", "表现/移动跟踪得分 (0到1)", 1),
    ("Diag/move_speed_mps", "表现/移动速度 (米每秒)", 1),
    ("Hit/contact_rate", "表现/触球率（已喂球） (%)", 100),
    ("Hit/serve_high_fault", "表现/发球过高率（已喂球） (%)", 100),
    ("Hit/land_err_m", "表现/落点误差 (米)", 1),
    ("Diag/chase_speed_mps", "表现/追球速度 (米每秒)", 1),
    ("SP/mean_rally_hits", "表现/每分平均拍数", 1),
    ("SP/rally_samples", "表现/结束回合数", 1),
    ("SP/learner_serve_fault_rate", "表现/本方发球违例率 (%)", 100),
    ("SP/learner_serve_attempts", "表现/本方发球次数", 1),
    ("SP/learner_self_fall_rate", "表现/本方跌倒率 (%)", 100),
    ("PFSP/selfplay_ramp_progress", "对手/自对弈切换进度 (%)", 100),
    ("PFSP/courts_fraction/baseline", "对手/基线场地 (%)", 100),
    ("PFSP/courts_fraction/historical", "对手/历史策略场地 (%)", 100),
    ("PFSP/courts_fraction/latest_self", "对手/当前策略场地 (%)", 100),
    ("PFSP/active_snapshots", "对手/历史策略数", 1),
)
# Separate display panels keep evidence and sample counts next to one another.
_TASKS = {"serve": "发球", "receive": "单拍", "rally": "多拍"}
_SCOPES = {"frontier": "攻关", "replay": "回练"}
_COURSES = (
    ("LocoCurriculum", "LocoCurriculum/current_level_fraction", "LocoCurriculum/active_level_fraction"),
    ("Hit2ABCurriculum", "Hit2ABCurriculum/current_level_fraction", "Hit2ABCurriculum/active_level_fraction"),
    ("Skill", "EnvState/current_level_fraction", "EnvState/active_episode_level_fraction"),
)
_EVIDENCE = re.compile(r"(L\d+)_(frontier|replay)(?:_(serve|receive|rally))?_(samples|pass)")
_EVENT = re.compile(r"L\d+_(promoted|fallback)_count")

STAGE_TITLES = {
    "s1_fast": "1 移动 · 快速代理",
    "s1_polish": "1 移动 · 1ms 精修",
    "s1_gate": "1 移动 · 验收",
    "s1_ready": "1.5 架拍 · 1ms 微调",
    "s1_ready_gate": "1.5 架拍 · 验收",
    "s2a_fast": "2A 发球接发",
    "s2b_polish": "2B 全场接球",
    "s2b_gate": "2B 接球 · 验收",
    "s2c_pool": "2C 球池采集",
    "s2c_fast": "2C 击球 · 快速代理",
    "s2c_polish": "2C 击球 · 1ms 精修",
    "s2c_gate": "2C 击球 · 验收",
    "s3_fast": "3 战术 · 快速代理",
    "s3_physx": "3 战术 · 1ms 自对弈",
    "s3_gate": "3 对打 · 验收",
    "s4_export": "4 导出",
}

# The handful of numbers that decide whether a stage is healthy. Everything else is noise on
# the headline page; the raw per-iteration record still holds the full set.
STAGE_KEY_METRICS: dict[str, tuple[tuple[str, str, float], ...]] = {
    "loco": (
        ("Loco/track_kernel", "移动跟踪 (0-1)", 1),
        ("Diag/move_speed_mps", "移动速度 (米每秒)", 1),
        ("Diag/peak_speed_mps", "峰值速度 (米每秒)", 1),
        ("Loco/right_arm_ready_rms", "右臂架拍误差 (弧度)", 1),
        ("Loco/racket_sweet_z", "球拍甜区高度 (米)", 1),
        ("Episode_Termination/fall", "跌倒率 (%)", 100),
        ("LocoCurriculum/L1_frontier_pass", "L1 攻关通过率 (%)", 100),
        ("Progress/iterations_completed", "已训练轮数", 1),
    ),
    "hit": (
        ("Hit/contact_rate", "触球率 (%)", 100),
        ("Hit/legal_return_rate", "合法回球率 (%)", 100),
        ("Hit/required_fh_legal_rate", "正手球合法回球率 (%)", 100),
        ("Hit/required_bh_legal_rate", "反手球合法回球率 (%)", 100),
        ("Hit/land_err_m", "落点误差 (米)", 1),
        ("Hit/serve_high_fault", "发球过高 (%)", 100),
        ("Diag/chase_speed_mps", "追球速度 (米每秒)", 1),
        ("Hit/chase_arm_guard_rms", "追球时右臂离架拍姿态 (弧度)", 1),
        ("Episode_Termination/fall", "跌倒率 (%)", 100),
        ("Progress/iterations_completed", "已训练轮数", 1),
    ),
    "selfplay": (
        ("PFSP/win_vs_base", "对基线胜率 (%)", 100),
        ("SP/mean_rally_hits", "每分平均拍数", 1),
        ("SP/learner_serve_fault_rate", "本方发球违例 (%)", 100),
        ("SP/learner_self_fall_rate", "本方跌倒率 (%)", 100),
        ("PFSP/selfplay_ramp_progress", "自对弈切换进度 (%)", 100),
        ("Progress/iterations_completed", "已训练轮数", 1),
    ),
}


def stage_family(raw: dict[str, float]) -> str | None:
    """Which skill family a raw metrics block belongs to, inferred from its key namespaces."""
    if any(key.startswith(("SP/", "PFSP/")) for key in raw):
        return "selfplay"
    if any(key.startswith("Hit/") for key in raw):
        return "hit"
    if any(key.startswith("Loco/") for key in raw):
        return "loco"
    return None


# Forehand/backhand binding (struck face vs the stroke required at the feed); logged only when a face struck.
_STROKE = (
    ("Hit/wrong_face_rate", "正反手/用错拍面 (%)", 100),
    ("Stroke/struck_fh_frac", "正反手/正手面击球占比 (%)", 100),
    ("Stroke/req_fh_match_rate", "要求正手/正手拍面命中率 (%)", 100),
    ("Stroke/req_bh_match_rate", "要求反手/反手拍面命中率 (%)", 100),
    ("Stroke/fh_aim_ok_rate", "正反手/正手拍面指向对方场地 (%)", 100),
    ("Stroke/bh_aim_ok_rate", "正反手/反手拍面指向对方场地 (%)", 100),
    ("Stroke/fh_elev_deg", "正反手/正手拍面仰角 (度)", 1),
    ("Stroke/bh_elev_deg", "正反手/反手拍面仰角 (度)", 1),
    ("Stroke/fh_normal_err_deg", "正反手/正手拍面偏离目标法线 (度)", 1),
    ("Stroke/bh_normal_err_deg", "正反手/反手拍面偏离目标法线 (度)", 1),
    ("Stroke/fh_net_cross_rate", "正反手/正手击球过网率 (%)", 100),
    ("Stroke/bh_net_cross_rate", "正反手/反手击球过网率 (%)", 100),
)

# Stage 1.5 scripted right-arm takeover (be2e/arm_sweep.py): footwork while the environment moves the arm.
_ARM_SWEEP = (
    ("ArmSweep/episode_fraction", "手臂接管/接管回合占比 (%)", 100),
    ("ArmSweep/swept_fall_rate", "手臂接管/接管回合跌倒率 (%)", 100),
    ("ArmSweep/own_arm_fall_rate", "手臂接管/自控回合跌倒率 (%)", 100),
    ("ArmSweep/swept_track_kernel", "手臂接管/接管回合移动跟踪 (0到1)", 1),
    ("ArmSweep/own_arm_track_kernel", "手臂接管/自控回合移动跟踪 (0到1)", 1),
)

KEY_GROUP = "① 关键指标"
"""One dashboard section holding only the decisive chart for each stage."""


def key_metrics(raw: dict[str, float]) -> dict[str, float]:
    """Headline numbers for the stage, in display units, missing keys simply skipped."""
    family = stage_family(raw)
    if family is None:
        return {}
    return {f"{KEY_GROUP}/{label}": raw[key] * scale for key, label, scale in STAGE_KEY_METRICS[family] if key in raw}


def training_metrics(raw: dict[str, float]) -> dict[str, float]:
    metrics = key_metrics(raw)
    family = stage_family(raw)
    # A number already in ① 关键指标 gets no second chart.
    headline = {key for key, _, _ in STAGE_KEY_METRICS[family]} if family else set()
    metrics.update({label: raw[key] * scale for key, label, scale in _TRAIN if key in raw and key not in headline})
    metrics.update({label: raw[key] * scale for key, label, scale in _STROKE if key in raw})
    metrics.update({label: raw[key] * scale for key, label, scale in _ARM_SWEEP if key in raw})
    # Different termination and evidence definitions get distinct labels.
    if "Skill/serve_samples" in raw:
        metrics["表现/发球样本数"] = raw["Skill/serve_samples"]
        if raw["Skill/serve_samples"] > 0 and "Skill/serve_pass" in raw:
            metrics["表现/发球通过率 (%)"] = 100 * raw["Skill/serve_pass"]
    if not any(key.startswith(("Hit2ABCurriculum/", "EnvState/current_level_fraction/")) for key in raw):
        for key, label in (("serve_legal_rate", "发球"), ("receive_legal_rate", "接球")):
            if f"Hit/{key}" in raw:
                metrics[f"表现/{label}合法率（已喂球） (%)"] = 100 * raw[f"Hit/{key}"]
    if raw.get("PFSP/completed_rallies", 0) > 0 and "PFSP/win_vs_base" in raw:
        metrics["表现/对基线胜率（平滑） (%)"] = 100 * raw["PFSP/win_vs_base"]
    if "PFSP/win_vs_historical" in raw and any(
        key.startswith("PFSP/snapshot/") and key.endswith("/games") and count > 0 for key, count in raw.items()
    ):
        metrics["表现/对历史策略胜率（平滑） (%)"] = 100 * raw["PFSP/win_vs_historical"]

    for prefix, current, _active in _COURSES:
        reports_events = any(key.startswith(f"{current}/") for key in raw)
        if prefix == "Skill" and not reports_events:
            # Legacy 2C's 'mastered' field stores its current unlocked level.
            current = "EnvState/mastered_level_fraction"
        # Two charts summarise the level distribution (one chart per level was mostly flat zeros: in 2A
        # every env sits on the start level). The raw per-level fractions stay in the jsonl archive.
        levels: dict[int, float] = {}
        promotions = fallbacks = 0.0
        for key, value in raw.items():
            group, _, leaf = key.rpartition("/")
            if group == current and re.fullmatch(r"L\d+", leaf):
                levels[int(leaf[1:])] = value
            if group != prefix:
                continue
            if match := _EVENT.fullmatch(leaf):
                if match[1] == "promoted":
                    promotions += value
                else:
                    fallbacks += value
            if match := _EVIDENCE.fullmatch(leaf):
                level, scope, task, statistic = match.groups()
                if prefix == "Hit2ABCurriculum" and level == "L0":
                    level = "2A"
                suffix = f" {_TASKS[task]}" if task else ""
                if level == "2A" and task == "receive":
                    suffix = " 接发"
                label = f"{_SCOPES[scope]}/{level}{suffix}"
                if statistic == "samples":
                    metrics[f"{label} 样本数"] = value
                elif raw.get(key.removesuffix("_pass") + "_samples", 0) > 0:
                    metrics[f"{label} 通过率 (%)"] = value * 100
        total = sum(levels.values())
        left_start = 0.0
        if total > 0:
            left_start = max(total - levels.get(0, 0.0), 0.0) / total
            metrics["课程/平均档位"] = sum(level * value for level, value in levels.items()) / total
            metrics["课程/已过起始档 (%)"] = 100 * left_start
        # Promotion, fallback and replay charts start once the curriculum moves; until then they are zeros.
        if left_start > 0 or promotions > 0 or fallbacks > 0:
            if reports_events:
                metrics["课程/本轮升档数"] = promotions
                metrics["课程/本轮回退数"] = fallbacks
            replay_key = "EnvState/replay_fraction" if prefix == "Skill" else f"{prefix}/replay_fraction"
            if replay_key in raw:
                metrics["课程/回练占比 (%)"] = raw[replay_key] * 100
    return metrics


_GATE_NAMES = {
    "s1_gate": "1 移动",
    "s1_ready_gate": "1.5 架拍",
    "s2b_gate": "2B 接球",
    "s2c_gate": "2C 击球",
    "s3_gate": "3 对打",
}
_GATE_LABELS = {
    "travel_speed": ("移动速度 (米每秒)", 1),
    "arrival_rate": ("到位率 (%)", 100),
    "deadline_stable_rate": ("限时到位且稳定率 (%)", 100),
    "fall_rate": ("跌倒率 (%)", 100),
    "racket_touch_rate": ("球拍触地率 (%)", 100),
    "right_arm_ready_rms": ("右臂架拍误差 (弧度)", 1),
    "arm_sweep.arrival_rate": ("手臂乱动时到位率 (%)", 100),
    "arm_sweep.deadline_stable_rate": ("手臂乱动时限时到位且稳定率 (%)", 100),
    "arm_sweep.fall_rate": ("手臂乱动时跌倒率 (%)", 100),
    "serve.legal_rate": ("发球合法率 (%)", 100),
    "serve.high_fault_rate": ("发球过高率 (%)", 100),
    "serve.fall_rate": ("发球跌倒率 (%)", 100),
    "receive.legal_rate": ("接球合法率 (%)", 100),
    "receive.median_land_err_m": ("接球落点误差中位数 (米)", 1),
    "receive.arc_net_z_sep_m": ("高低弧过网高度差 (米)", 1),
    "receive.fall_rate": ("接球跌倒率 (%)", 100),
    "rally3.three_shot_clean_rate": ("连续三拍完成率 (%)", 100),
    "vs_baseline.corners.win_rate": ("对四角基线胜率 (%)", 100),
    "mirror_50hz.serve_legal_rate": ("镜像对打发球合法率 (%)", 100),
    "mirror_50hz.mean_rally_hits": ("镜像对打平均拍数", 1),
}


def gate_metrics(stage: str, report: dict[str, Any]) -> dict[str, float]:
    """Show the evaluator's verdict, plus one chart per criterion in its display unit."""
    metrics: dict[str, float] = {}
    section = f"验收 {_GATE_NAMES.get(stage, stage)}"
    for gate, criteria in ACCEPTANCE.items():
        if gate not in report:
            continue
        verdict = report[gate]
        metrics[f"验收/{_GATE_NAMES.get(stage, stage)} 通过 (0或1)"] = float(verdict["passed"])
        metrics[f"{section}/通过项数"] = float(sum(bool(verdict[key]) for key in criteria))
        for path, _, _ in criteria.values():
            label, scale = _GATE_LABELS[path]
            metrics[f"{section}/{label}"] = report_value(report, path) * scale
    return metrics


def gate_targets() -> dict[str, Any]:
    """Readable thresholds in the same units as the charts, derived from the frozen gate spec."""
    return {
        gate: {
            _GATE_LABELS[path][0]: {"方向": comparison, "门槛": target * _GATE_LABELS[path][1]}
            for path, comparison, target in criteria.values()
        }
        for gate, criteria in ACCEPTANCE.items()
    }


def gate_summary(
    stage: str,
    report: dict[str, Any],
    *,
    rounds: int | None,
    iteration_budget: int | None,
    soft_gates: bool = False,
) -> str:
    lines = [_GATE_NAMES.get(stage, stage)]
    if rounds is not None and iteration_budget is not None:
        lines.append(f"已训练 {rounds} 轮，预算上限 {iteration_budget} 轮")
    for gate, criteria in ACCEPTANCE.items():
        if gate not in report:
            continue
        verdict = report[gate]
        if verdict["passed"]:
            lines.append("通过，可以晋级")
        elif rounds is not None and iteration_budget is not None and rounds < iteration_budget:
            lines.append("未达标，继续训练")
        else:
            lines.append("验收未通过，软门禁继续推进" if soft_gates else "验收未通过，流水线暂停")
        for key, (path, comparison, target) in criteria.items():
            if not verdict[key]:
                label, scale = _GATE_LABELS[path]
                actual = report_value(report, path) * scale
                lines.append(f"{label}实测 {actual:.3g}，要求 {comparison} {target * scale:.3g}")
    return "\n".join(lines)
