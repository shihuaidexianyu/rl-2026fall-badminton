"""Evaluation-only fixtures indexed by court and shot, independent of reset order."""

from __future__ import annotations

import torch

from . import ball_feeder as BF


class Stage2FeedPlan:
    def __init__(self, n: int, device: str | torch.device, seed: int, paired: bool):
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.rows = torch.arange(n, device=device)
        self.paired = paired
        if paired:
            if n < 2:
                raise ValueError("Paired Stage 2 receive evaluation requires at least two courts")
            half = n // 2
            self.rows[half : 2 * half] = self.rows[:half].clone()
        self.initial_xy: torch.Tensor | None = None

    def build(self, cfg, *, shots: int, receive: bool, receive_dist: float) -> None:
        xy = self.initial_xy
        assert xy is not None
        n, device = xy.shape[0], xy.device
        shape = (n, shots)
        target, arc = BF.sample_target_command(
            n * shots, device, cfg.target_x_2b, cfg.target_y_2b, cfg.arc_range_2b, generator=self.generator
        )
        self.target = target.reshape(*shape, 2)[self.rows]
        self.arc = arc.reshape(shape)[self.rows]
        if self.paired:
            half = n // 2
            self.arc[:half] = -0.8
            self.arc[half : 2 * half] = 0.8
        if receive:
            feed = BF.sample_incoming_feed(
                robot_xy=xy.repeat_interleave(shots, dim=0),
                dist_range=(0.0, receive_dist),
                flight_time_range=cfg.receive_flight_s_2b,
                hit_height_range=cfg.receive_height_2b,
                target_bounds=cfg.receive_target_bounds,
                max_req_move_speed=cfg.receive_max_req_speed,
                min_time_margin=cfg.receive_min_time_margin,
                high_intercept_prob=cfg.high_intercept_prob,
                high_intercept_height=cfg.high_intercept_height,
                generator=self.generator,
            )
            self.start = feed["start"].reshape(*shape, 3)[self.rows]
            self.velocity = feed["velocity"].reshape(*shape, 3)[self.rows]
        lo, hi = cfg.rally_recover_s
        self.recovery = lo + (hi - lo) * torch.rand(shape, device=device, generator=self.generator)[self.rows]
