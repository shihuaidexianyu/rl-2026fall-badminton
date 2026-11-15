"""Local new-motion features and goal gates, independent of simulator and old policies."""

from __future__ import annotations

import math

import torch

from .motion_reference import JOINT_NAMES

LEG_INDICES = tuple(i for i, name in enumerate(JOINT_NAMES)
                    if any(part in name for part in ("Hip", "Knee", "Ankle")))
GOAL_MOTION_SUMS = (
    "moving_steps", "root_speed_sum", "grounded_foot_speed_sum",
    "grounded_contact_samples", "single_support_steps", "double_support_steps",
)


def goal_motion_step(distance, issued_commands, clock, deadline, holding, scored,
                     root_velocity, foot_velocity, contacts):
    """Movement-only diagnostics, sampled once per control step in world coordinates.

    Stalls still count as movement attempts. Waiting, holding, scored commands and
    the final 0.2 m settling region cannot dilute the grounded-foot speed.
    """
    moving = ((issued_commands > 0) & (distance > .2) & (clock <= deadline)
              & ~holding & ~scored)
    steps = moving.to(root_velocity.dtype)
    grounded = contacts.to(root_velocity.dtype)*steps[:, None]
    support_count = contacts.sum(-1)
    return {
        "moving_steps": steps,
        "root_speed_sum": root_velocity[..., :2].norm(dim=-1)*steps,
        "grounded_foot_speed_sum": (foot_velocity[..., :2].norm(dim=-1)*grounded).sum(-1),
        "grounded_contact_samples": grounded.sum(-1),
        "single_support_steps": (support_count == 1)*steps,
        "double_support_steps": (support_count == 2)*steps,
    }


def summarize_goal_motion(sums, step_dt):
    """Return per-environment metrics; foot speed is averaged per grounded foot."""
    steps = sums["moving_steps"]
    return {
        "moving_duration_s": steps*step_dt,
        "moving_root_speed_m_s": sums["root_speed_sum"]/steps.clamp_min(1),
        "moving_grounded_foot_speed_m_s": (
            sums["grounded_foot_speed_sum"]/sums["grounded_contact_samples"].clamp_min(1)),
        "moving_single_support_fraction": sums["single_support_steps"]/steps.clamp_min(1),
        "moving_double_support_fraction": sums["double_support_steps"]/steps.clamp_min(1),
        "moving_steps": steps,
        "moving_grounded_contact_samples": sums["grounded_contact_samples"],
    }


def local_motion_features(joints, velocities, gravity, height, feet_relative):
    """34D: leg q/dq, projected gravity, root height and root-relative feet.

    There is deliberately no world XY, heading, goal, phase, contact guess or
    source root horizontal velocity. A motion prior must not prescribe destination.
    """
    return torch.cat((joints[:, LEG_INDICES], velocities[:, LEG_INDICES]*.05,
                      gravity, height[:, None], feet_relative.flatten(1)), -1)


def reference_motion_features(reference):
    q = reference["root_quat"]
    w, x, y, z = q.unbind(-1)
    # R(q)^T * (0,0,-1), using the named source's wxyz convention.
    gravity = torch.stack((2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1), -1)
    return local_motion_features(reference["joint_pos"], reference["joint_vel"], gravity,
                                 reference["root_pos"][:, 2], reference["feet_local"])


def prior_gate(distance, moving, fade_start=.25, fade_end=.45):
    """Fade locomotion prior out near the destination; keep stopping task-driven."""
    if not all(math.isfinite(x) for x in (fade_start, fade_end)) or not 0 <= fade_start < fade_end:
        raise ValueError("Locomotion-prior fade distances must be ordered and nonnegative")
    return ((distance-fade_start)/(fade_end-fade_start)).clamp(0, 1)*moving.float()


def sample_goal_offsets(count, lower, upper, device, direction="random"):
    if not all(math.isfinite(x) for x in (lower, upper)) or not 0 < lower <= upper:
        raise ValueError("Goal distances must be finite, positive and ordered")
    angle = torch.rand(count, device=device)*(2*torch.pi)-torch.pi
    if direction != "random":
        if direction not in ("front", "left", "right", "back"):
            raise ValueError("Unknown goal direction")
        angle.fill_({"front": 0., "left": torch.pi/2, "right": -torch.pi/2, "back": torch.pi}[direction])
    distance = lower+torch.rand(count, device=device)*(upper-lower)
    return torch.stack((distance*angle.cos(), distance*angle.sin()), -1)
