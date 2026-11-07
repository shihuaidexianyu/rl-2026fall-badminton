"""修订小课及晋级门槛；只读取独立评测，缺失分组/失败试次不能过关。"""

import math

LESSONS = (
    {"name": "S0_default", "stage": 0, "pose": 0., "yaw": 0., "distance": (.25, .5), "cap": 3},
    {"name": "S0_half", "stage": 0, "pose": .5, "yaw": math.pi / 24, "distance": (.25, .5), "cap": 3},
    {"name": "S0_full", "stage": 0, "pose": 1., "yaw": math.pi / 12, "distance": (.25, .5), "cap": 4},
    {"name": "S1_near", "stage": 1, "pose": 1., "yaw": math.pi / 12, "distance": (.25, .5), "cap": 2},
    {"name": "S1_mixed", "stage": 1, "pose": 1., "yaw": math.pi / 12, "distance": (.5, 1.), "cap": 2},
    {"name": "S1_full", "stage": 1, "pose": 1., "yaw": math.pi / 12, "distance": (0., 1.5), "cap": 2},
)
STEPS_PER_BLOCK = 32768 * 24 * 250
MAX_BLOCKS = 16
PRIOR_STEPS = 411305472
SMOKE_STEPS = 256 * 24 * 32


def wilson(successes, count):
    if not count:
        return [0., 1.]
    z = 1.959963984540054
    p, z2 = successes / count, z * z
    center = (p + z2 / (2 * count)) / (1 + z2 / count)
    radius = z * math.sqrt(p * (1 - p) / count + z2 / (4 * count**2)) / (1 + z2 / count)
    return [max(0., center - radius), min(1., center + radius)]


def summarize_rows(rows):
    n = len(rows)
    result = {"trials": n}
    for key in ("success", "fall", "unfinished", "timeout"):
        count = sum(bool(row[key]) for row in rows)
        result[key + "_rate"] = count / n if n else 0.
        result[key + "_wilson95"] = wilson(count, n)
    completed = [row for row in rows if not row["unfinished"]]
    ratios = [row["hold_good_steps"] / max(1, row["hold_total_steps"]) for row in completed]
    result["mean_good_fraction"] = sum(ratios) / len(ratios) if ratios else 0.
    result["bad_condition_trials"] = {
        label: sum(row["bad_condition_steps"][i] > .01 * row["hold_total_steps"] + 1e-5 for row in completed)
        for i, label in enumerate(("position", "speed", "angular", "tilt", "feet", "racket_ground"))}
    return result


def exam_passes(exam, stage=0, strict=True):
    """观测率晋级，不把置信区间表述为真实成功率保证。"""
    m = exam.get("metrics", {})
    if not exam.get("checks", {}).get("function_checks_passed") or exam.get("zero_action_diagnostic", True):
        return False
    if exam.get("exam_config", {}).get("hold_time") == [20., 20.] and stage != 0:
        return False
    minimum = .99 if strict and stage == 0 else .95
    if (m.get("trials", 0) < 1024 or m.get("success_rate", 0) < minimum
            or m.get("fall_rate", 1) > .005 or m.get("unfinished_rate", 1) or m.get("timeout_rate", 1)):
        return False
    cells = exam.get("groups", {}).get("start_cell", {})
    if set(cells) != {str(i) for i in range(36)}:
        return False
    if any(g["trials"] < 8 or g["success_rate"] < .90 for g in cells.values()):
        return False
    if stage:
        groups = exam.get("groups", {})
        for key, expected in (("move_category", 3), ("move_direction", 8)):
            group = groups.get(key, {})
            if len(group) != expected or any(g["trials"] < 16 or g["success_rate"] < .95 for g in group.values()):
                return False
        if m.get("kind_0_trials", 0) < 100 or m.get("kind_0_success_rate", 0) < .99:
            return False
    return True


def next_lesson(index, primary, independent=None, long_hold=None, retention=None):
    """成功才前进；移动课的独立S0回归失败优先回退。"""
    lesson = LESSONS[index]
    if lesson["stage"] and retention is not None and not exam_passes(retention):
        return 2, "S0_retention_failed"
    strict = index == 2
    if not exam_passes(primary, lesson["stage"], strict):
        return index, "continue_learning"
    if index < 2:
        return index + 1, "sublesson_passed"
    if independent is None or not exam_passes(independent, lesson["stage"], strict):
        return index, "independent_exam_required_or_failed"
    if index == 2 and (long_hold is None or long_hold.get("exam_config", {}).get("hold_time") != [20, 20]
                       or not exam_passes(long_hold)):
        return index, "20s_hold_required_or_failed"
    if lesson["stage"] and (retention is None or not exam_passes(retention)):
        return index, "S0_retention_required"
    return index + 1, "stage_gate_passed"
