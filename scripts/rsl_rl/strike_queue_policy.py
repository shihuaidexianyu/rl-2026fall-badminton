"""连续训练与最佳验收存档分开；每次新启动分配新种子，避免确定性重放。"""

import math


def allocate_seed(state):
    seed = state.get("next_training_seed")
    if seed is None:
        seed = max([state.get("seed", 42)] + [row["seed"] for row in state.get("history", [])]) + 1
    state["seed"] = int(seed)
    state["next_training_seed"] = int(seed) + 1
    return int(seed)


def score(metrics):
    """成功率之外保留方向和时间的连续改善信号；分数不参与晋级判定。"""
    contact = metrics.get("contact_rate", 0.0)
    angle = metrics.get("angle_error_median_on_contact")
    timing = metrics.get("time_error_median_on_contact")
    quality = 0.0
    if angle is not None:
        quality += 0.2 / (1.0 + (angle / 30.0) ** 2)
    if timing is not None:
        quality += 0.1 * math.exp(-((timing / 0.08) ** 2))
    return (
        metrics["task_success_rate"]
        + 0.5 * metrics["old_success_rate"]
        - 3.0 * metrics["fall_rate"]
        + contact * quality
    )


def select_checkpoint(state, checkpoint, metrics):
    """平常接最新块；摔倒或旧任务明显退化才回退，最佳模型另存以供验收。"""
    safe = (
        metrics["fall_rate"] <= 0.02 and metrics["old_success_rate"] >= 0.90 and metrics["invalid_initial_rate"] <= 0.01
    )
    value = score(metrics)
    if safe and value > state.get("best_score", -1.0):
        state["best_score"] = value
        state["best_checkpoint"] = str(checkpoint)
    state["checkpoint"] = str(checkpoint) if safe else state["best_checkpoint"]
    return {"score": value, "rolled_back": not safe, "next_checkpoint": state["checkpoint"]}
