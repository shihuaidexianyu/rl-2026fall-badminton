"""指令击球课程和验收；完整考题不变，方向课增加逐步扩展的小课。"""

import math

STAGES = (
    dict(
        name="指令到位",
        radius=0.5,
        time=(1.8, 2.4),
        yaw=0.05,
        pose=0.02,
        hit=False,
        azimuth=0.0,
        speed=(8.0, 8.0),
        timing=0.15,
        gate=0.95,
    ),
    dict(
        name="定点触球",
        radius=0.08,
        time=(1.5, 2.2),
        yaw=0.05,
        pose=0.03,
        hit=True,
        azimuth=0.0,
        speed=(8.0, 8.0),
        timing=0.20,
        gate=0.70,
    ),
    dict(
        name="按时触球",
        radius=0.20,
        time=(1.2, 2.2),
        yaw=0.10,
        pose=0.04,
        hit=True,
        azimuth=0.0,
        speed=(8.0, 8.0),
        timing=0.08,
        gate=0.65,
    ),
    dict(
        name="击球方向",
        radius=0.35,
        time=(1.5, 2.5),
        yaw=0.15,
        pose=0.06,
        hit=True,
        azimuth=0.65,
        speed=(8.0, 8.0),
        timing=0.08,
        gate=0.60,
    ),
    dict(
        name="击球力度",
        radius=0.5,
        time=(1.5, 2.7),
        yaw=0.20,
        pose=0.08,
        hit=True,
        azimuth=0.85,
        speed=(5.0, 12.0),
        timing=0.06,
        gate=0.60,
    ),
    dict(
        name="位置姿态泛化",
        radius=1.5,
        time=(2.0, 3.5),
        yaw=0.40,
        pose=0.12,
        hit=True,
        azimuth=1.0,
        speed=(5.0, 14.0),
        timing=0.06,
        gate=0.60,
    ),
)


DIRECTION_STEPS = (
    dict(name="3a 固定方向", azimuth=0.0, angle_reward_scale=60.0),
    dict(name="3b 方向±10°", azimuth=math.radians(10), angle_reward_scale=50.0),
    dict(name="3c 方向±20°", azimuth=math.radians(20), angle_reward_scale=40.0),
    dict(name="3d 方向±37°", azimuth=0.65, angle_reward_scale=30.0),
)


def course_spec(stage, direction_step=-1):
    """-1严格保留原完整课程；小课只放开方向，其他随机范围沿用第2级。"""
    spec = dict(STAGES[stage])
    if direction_step != -1:
        if stage != 3 or not 0 <= direction_step < len(DIRECTION_STEPS):
            raise ValueError(f"无效方向小课：stage={stage}, direction_step={direction_step}")
        spec.update({key: STAGES[2][key] for key in ("radius", "time", "yaw", "pose")})
        spec.update(DIRECTION_STEPS[direction_step])
    return spec


def next_course(stage, direction_step=-1):
    """小课结束后仍须训练并通过原第3级，才能解锁力度课。"""
    if stage == 2:
        return 3, 0
    if stage == 3 and direction_step >= 0:
        return 3, direction_step + 1 if direction_step + 1 < len(DIRECTION_STEPS) else -1
    return stage + 1, -1


def passes(stage, metrics, direction_step=-1):
    """失败保留在全部试次分母；任务达标且旧任务不明显退化。"""
    return (
        metrics["task_success_rate"] >= course_spec(stage, direction_step)["gate"]
        and metrics["fall_rate"] <= 0.02
        and metrics["old_success_rate"] >= 0.90
        and metrics["invalid_initial_rate"] <= 0.01
    )
