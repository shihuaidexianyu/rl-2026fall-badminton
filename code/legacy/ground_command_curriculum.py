"""地面指令课程的时间与阶段规格。不依赖Isaac，可离线验证。"""

from __future__ import annotations

import math

import torch

INTERFACE_VERSION = "ground_command_v2_20261107"
DISTANCE_KNOTS = (.25, .5, 1., 1.5, 2., 3., 4., 5., math.hypot(6., 4.48))
BOOTSTRAP_BUDGETS = (
    (.8, 1., 1.5, 1.8, 2.2, 2.8, 3.5, 4.2, 5.5),
    (1.5, 2., 3., 4., 5., 6., 7., 8., 10.),
    (3., 5., 7., 9., 10., 12., 14., 16., 20.),
)
TASK_MIXTURES = (
    (1., 0., 0., 0.), (.2, .8, 0., 0.), (.1, .9, 0., 0.),
    (.1, .35, .55, 0.), (.05, .25, .7, 0.), (.05, .25, .15, .55),
)


def motion_time(distance, acceleration=6., braking=6., speed=3.):
    """假设下的参考时间，绝非实测物理极限。支持Tensor。"""
    distance = torch.as_tensor(distance)
    if acceleration <= 0 or braking <= 0 or speed <= 0 or bool((distance < 0).any()):
        raise ValueError("距离非负，速度和加减速必须为正")
    threshold = speed**2 / (2 * acceleration) + speed**2 / (2 * braking)
    peak = (2 * distance / (1 / acceleration + 1 / braking)).sqrt()
    return torch.where(distance <= threshold, peak / acceleration + peak / braking,
                       speed / acceleration + speed / braking + (distance - threshold) / speed)


def bootstrap_budget(distance, category, dt=.02):
    """无T95时按共同绝对表插值。category=0/1/2；返回向上量化的秒数。"""
    knots = torch.tensor(DISTANCE_KNOTS, device=distance.device, dtype=distance.dtype)
    values = torch.tensor(BOOTSTRAP_BUDGETS, device=distance.device, dtype=distance.dtype)
    d = distance.clamp(knots[0], knots[-1])
    right = torch.searchsorted(knots, d).clamp(1, len(knots) - 1)
    left = right - 1
    fraction = (d - knots[left]) / (knots[right] - knots[left])
    result = values[category, left] * (1 - fraction) + values[category, right] * fraction
    return torch.ceil((result - 1e-5) / dt) * dt


def calibrated_intervals(t95, overhead=.34, cap=20.):
    """空区间用NaN显式报告；禁止把超上限采样裁成cap堆积。"""
    if t95 <= overhead or t95 > cap:
        raise ValueError("T95必须已验证且位于开销和预算上限之间")
    motion = max(t95 - overhead, .02)
    intervals = [(overhead + motion, min(overhead + 1.2 * motion, cap)),
                 (overhead + 1.2 * motion, min(overhead + 3 * motion, cap)),
                 (overhead + 3 * motion, min(overhead + 8 * motion, cap))]
    if intervals[2][0] >= intervals[2][1]:
        intervals[2] = (max(t95 + .5, .8 * cap), cap)
    return [pair if pair[0] < pair[1] else (math.nan, math.nan) for pair in intervals]
