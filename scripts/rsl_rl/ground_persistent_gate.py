"""从零持续保持课程的有界计划与晋级门槛。"""

LESSONS = (
    {"name": "S0_default", "stage": 0, "pose": 0., "yaw": 0., "weights": (1., 0., 0.), "exam": (2., 6.), "cap": 4},
    {"name": "S0_half", "stage": 0, "pose": .5, "yaw": .1308996938995747, "weights": (1., 0., 0.), "exam": (2., 6.), "cap": 3},
    {"name": "S0_full", "stage": 0, "pose": 1., "yaw": .2617993877991494, "weights": (1., 0., 0.), "exam": (2., 6.), "cap": 3},
    {"name": "S0_medium", "stage": 0, "pose": 1., "yaw": .2617993877991494, "weights": (.4, .6, 0.), "exam": (20., 20.), "cap": 3},
    {"name": "S0_long", "stage": 0, "pose": 1., "yaw": .2617993877991494, "weights": (.4, .4, .2), "exam": (60., 60.), "cap": 3},
    {"name": "S1_near", "stage": 1, "pose": 1., "yaw": .2617993877991494, "weights": (.6, .3, .1), "exam": (2., 6.), "distance": (.25, .5), "cap": 3},
    {"name": "S1_mixed", "stage": 1, "pose": 1., "yaw": .2617993877991494, "weights": (.4, .4, .2), "exam": (2., 6.), "distance": (.5, 1.), "cap": 3},
    {"name": "S1_full", "stage": 1, "pose": 1., "yaw": .2617993877991494, "weights": (.4, .4, .2), "exam": (20., 20.), "distance": (0., 1.5), "cap": 2},
)
UPDATES = 250
STEPS = 32768 * 24 * UPDATES
SMOKE_STEPS = 256 * 24 * 4
MAX_STEPS = sum(lesson["cap"] for lesson in LESSONS) * STEPS + SMOKE_STEPS


def passes(data, stage=0):
    metrics = data.get("metrics", {})
    if (not data.get("checks", {}).get("function_checks_passed")
            or data.get("functional_only", True) or data.get("zero_action_diagnostic", True)
            or metrics.get("trials", 0) < 1024 or metrics.get("unfinished_rate", 1)
            or metrics.get("success_rate", 0) < (.95 if stage else .99)
            or metrics.get("fall_rate", 1) > (.01 if stage else .005)):
        return False
    cells = data.get("groups", {}).get("start_cell", {})
    if (set(cells) != {str(i) for i in range(36)}
            or any(v["trials"] < 8 or v["success_rate"] < .90 for v in cells.values())):
        return False
    if stage:
        if metrics.get("move_success_rate", 0) < .95:
            return False
        for key, count in (("direction", 8), ("category", 3)):
            groups = data.get("groups", {}).get(key, {})
            if len(groups) != count or any(v["trials"] < 16 or v["success_rate"] < .95 for v in groups.values()):
                return False
    return True
