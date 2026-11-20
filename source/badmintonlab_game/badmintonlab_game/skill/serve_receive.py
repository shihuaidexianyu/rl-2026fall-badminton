"""Plan physical serves and returns for the same policy and count all attempted targets."""

from dataclasses import replace

import torch

from .ballistics import predict_flight
from .receive_pool import PoolSpec, planner_cfg, sample_inputs
from .shot_planner import plan_shot


def planned_shots(spec: PoolSpec, release: torch.Tensor, stance: torch.Tensor):
    """Use paired landing requests for a fixed official drop and random opponent feeds."""
    robot, start, velocity, landing, residual = sample_inputs(spec, release.device)
    cfg = planner_cfg(spec)
    pools, counts = {}, {}
    for kind in ("receive", "serve"):
        if kind == "serve":
            start = release.expand_as(start)
            velocity = torch.zeros_like(start)
            robot = stance.expand_as(robot)
            residual = torch.zeros_like(residual)
            # A serve starts on its stance. Require that stance, with no approach time.
            cfg = replace(
                cfg, move_lead_s=0.0, max_move_speed=1e-4, hit_height=(cfg.hit_height[0], min(cfg.hit_height[1], 1.15))
            )
        plan = plan_shot(start, velocity, robot, landing, cfg)
        valid_feed = torch.isfinite(velocity).all(-1) & (residual < spec.max_residual)
        if kind == "receive":
            mirror = release.new_tensor((-1, -1, 1))
            incoming = predict_flight(start * mirror, velocity * mirror, dt=0.01)
            y = incoming["net_y"].abs()
            net_z = cfg.net_center_height + (cfg.net_edge_height - cfg.net_center_height) * y / cfg.doubles_half_width
            valid_feed &= (y <= cfg.doubles_half_width) & (incoming["net_z"] >= net_z)
        reachable = valid_feed & plan["intercept_feasible"]
        keep = valid_feed & plan["feasible"]
        counts[kind] = {
            "requests": len(robot),
            "valid_feed": int(valid_feed.sum()),
            "reachable": int(reachable.sum()),
            "planned": int(keep.sum()),
        }
        rows = {
            key: plan[key]
            for key in (
                "hit_time",
                "hit_point",
                "move_target",
                "move_deadline",
                "required_move_speed",
                "racket_position",
                "racket_normal",
                "racket_velocity",
                "outgoing_velocity",
            )
        }
        rows.update(robot_xy=robot, start=start, vel=velocity, landing_target=landing)
        pools[kind] = {key: value[keep].contiguous() for key, value in rows.items()}
    return pools, counts
