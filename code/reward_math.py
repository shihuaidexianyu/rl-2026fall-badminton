"""Tensor-only reward calculations shared by the training environment and CPU checks."""

from __future__ import annotations

import math

import torch


def racket_center_reference(target, normal, speed, time_left, swing_s=0.2):
    """The deterministic 0.20 s reference, taking an actual racket-center target.

    Position and velocity come from the same curve. Before the swing the racket
    waits at ``target - 0.5 * swing_s * u``; after the intercept the curve
    continues at ``u`` until the observable hit command is closed.
    """
    velocity = speed[:, None] * normal
    phase = (1 - time_left / swing_s).clamp(0, 1)
    position = target + 0.5 * swing_s * (phase.square() - 1)[:, None] * velocity
    position = position + (-time_left).clamp_min(0)[:, None] * velocity
    return position, phase[:, None] * velocity


def racket_reference(ball_target, normal, speed, time_left, swing_s=0.2):
    """Compatibility entry whose target is the ball center, not the box center."""
    return racket_center_reference(ball_target - 0.03 * normal, normal, speed, time_left, swing_s)


def command_tracking_scores(
    position,
    velocity,
    face_normal,
    target_position,
    target_velocity,
    target_normal,
    command_speed,
    position_scale=1.0,
):
    """Position/orientation/velocity scores and physical execution errors.

    All position and velocity inputs must use one world/court frame. The target
    tangent is constructed from world up, making its two error tolerances
    repeatable across checkpoints. Plane orientation is two-sided.
    """
    normal = torch.nn.functional.normalize(target_normal, dim=-1)
    helper = torch.zeros_like(normal)
    helper[:, 2] = 1.0
    parallel = (helper * normal).sum(-1).abs() > 0.95
    helper[parallel] = torch.tensor((1.0, 0.0, 0.0), device=normal.device, dtype=normal.dtype)
    tangent_y = torch.nn.functional.normalize(torch.cross(helper, normal, dim=-1), dim=-1)
    tangent_z = torch.nn.functional.normalize(torch.cross(normal, tangent_y, dim=-1), dim=-1)

    error = position - target_position
    normal_position = (error * normal).sum(-1)
    y_position = (error * tangent_y).sum(-1)
    z_position = (error * tangent_z).sum(-1)
    scale = float(position_scale)
    position_energy = (
        (normal_position / (0.025 * scale)).square()
        + (y_position / (0.04 * scale)).square()
        + (z_position / (0.06 * scale)).square()
    )
    position_score = 0.3 / (1 + position_energy) + 0.7 * torch.exp(-position_energy)

    signed_alignment = (face_normal * normal).sum(-1).clamp(-1, 1)
    alignment = signed_alignment.abs().clamp(0, 1)
    orientation_score = alignment.square()
    plane_angle_deg = torch.acos(alignment) * (180.0 / math.pi)
    directed_plane_angle_deg = torch.acos(signed_alignment) * (180.0 / math.pi)

    velocity_error = velocity - target_velocity
    normal_velocity = (velocity_error * normal).sum(-1)
    tangent_velocity = velocity_error - normal_velocity[:, None] * normal
    tangent_velocity_norm = tangent_velocity.norm(dim=-1)
    sigma_normal = torch.maximum(torch.full_like(command_speed, 0.4), 0.2 * command_speed.abs())
    velocity_score = torch.exp(-(normal_velocity / sigma_normal).square() - tangent_velocity_norm.square())
    speed_tolerance = torch.maximum(torch.full_like(command_speed, 0.6), 0.25 * command_speed.abs())
    joint = (
        (normal_position.abs() <= 0.025)
        & (y_position.abs() <= 0.04)
        & (z_position.abs() <= 0.06)
        & (plane_angle_deg <= 15.0)
        & (normal_velocity.abs() <= speed_tolerance)
        & (tangent_velocity_norm <= 1.0)
    )
    errors = {
        "normal_position_m": normal_position.abs(),
        "tangent_y_position_m": y_position.abs(),
        "tangent_z_position_m": z_position.abs(),
        "plane_angle_deg": plane_angle_deg,
        "directed_plane_angle_deg": directed_plane_angle_deg,
        "normal_velocity_mps": normal_velocity.abs(),
        "tangent_velocity_mps": tangent_velocity_norm,
        "joint": joint,
    }
    return (position_score, orientation_score, velocity_score), errors


def command_potential(root_xy, stand_xy, sweet, reference, normal, active):
    """Bounded [-1, 0] potential; inactive commands have no racket-tracking term."""
    walk_error = ((root_xy - stand_xy) / 0.4).square().sum(-1)
    error = sweet - reference
    normal_error = (error * normal).sum(-1)
    tangent_error = (error - normal_error[:, None] * normal).square().sum(-1)
    strike_error = (normal_error / 0.025).square() + tangent_error / 0.05**2
    return -0.3 * walk_error / (1 + walk_error) - 0.7 * active.float() * strike_error / (1 + strike_error)


def potential_progress(before, after, terminated, gamma, weight):
    """A timeout is NOT a terminal here; after must still be its real final state."""
    return weight * (gamma * torch.where(terminated, torch.zeros_like(after), after) - before)


def movement_swing_success(errors, command_speed, stand_error, stand_tolerance_m=0.15):
    """doc/31 practical no-ball swing gate at the one commanded target sample.

    Unlike the historical joint label, this requires the actual stand position,
    directed racket face and a tighter signed-normal-speed error. It is still
    not a legal-shuttle-contact claim.
    """
    speed_tolerance = torch.maximum(torch.full_like(command_speed, 0.15), 0.30 * command_speed.abs())
    return (
        (errors["normal_position_m"] <= 0.025)
        & (errors["tangent_y_position_m"] <= 0.04)
        & (errors["tangent_z_position_m"] <= 0.06)
        & (errors["directed_plane_angle_deg"] <= 15.0)
        & (errors["normal_velocity_mps"] <= speed_tolerance)
        & (errors["tangent_velocity_mps"] <= 1.0)
        & (stand_error <= stand_tolerance_m)
    )


def movement_tracking(previous_distance, current_distance, tracking_scale_m=0.20, wide_tail=False):
    """Signed target-directed progress in metres and a dense target-position score.

    Moving away has the opposite sign of moving toward the visible stand target;
    a closed oscillation therefore has zero accumulated signed progress. The
    optional wide tail is frozen for the next mixed-task configuration; the
    already-running movement300 stage keeps ``wide_tail=False``.
    """
    signed_progress = previous_distance - current_distance
    narrow_score = torch.exp(-(current_distance / tracking_scale_m).square())
    if wide_tail:
        wide_score = 1.0 / (1.0 + (current_distance / 0.6).square())
        target_score = 0.5 * (wide_score + narrow_score)
    else:
        target_score = narrow_score
    return signed_progress, target_score


def movement_root_velocity(
    root_xy,
    target_xy,
    actual_velocity_xy,
    max_speed_mps=0.50,
    slowing_distance_m=0.50,
    velocity_scale_mps=0.25,
):
    """Reference root velocity points at the target and smoothly brakes to zero."""
    delta = target_xy - root_xy
    distance = delta.norm(dim=-1)
    direction = delta / distance.clamp_min(1e-6)[:, None]
    speed = max_speed_mps * (distance / slowing_distance_m).clamp(0.0, 1.0)
    reference = direction * speed[:, None]
    score = torch.exp(-((actual_velocity_xy - reference) / velocity_scale_mps).square().sum(-1))
    return reference, score


def r32_distance_score(distance):
    """doc/32 distance score: broad approach feedback plus precise arrival feedback."""
    return 0.5 / (1.0 + (distance / 0.60).square()) + 0.5 * torch.exp(-(distance / 0.15).square())


def r32_root_velocity_score(root_xy, target_xy, actual_velocity_xy):
    """Target-directed 0.50 m/s reference with a rational, non-saturating score."""
    delta = target_xy - root_xy
    distance = delta.norm(dim=-1)
    direction = delta / distance.clamp_min(1e-6)[:, None]
    reference = direction * (0.50 * (distance / 0.50).clamp(0.0, 1.0))[:, None]
    score = 1.0 / (1.0 + ((actual_velocity_xy - reference) / 0.25).square().sum(-1))
    return reference, score


def r33_common_progress(
    root_xy,
    target_xy,
    initial_root_xy,
    foot_midpoint_xy,
    initial_foot_midpoint_xy,
    previous_max,
    valid,
):
    """doc/33 maximum joint root/foot approach, paid only on a new valid maximum."""
    initial_delta = target_xy - initial_root_xy
    initial_distance = initial_delta.norm(dim=-1).clamp_min(1e-6)
    initial_direction = initial_delta / initial_distance[:, None]
    distance = (target_xy - root_xy).norm(dim=-1)
    root_reduction = initial_distance - distance
    foot_progress = ((foot_midpoint_xy - initial_foot_midpoint_xy) * initial_direction).sum(dim=-1)
    common = torch.minimum(torch.minimum(root_reduction, foot_progress).clamp_min(0.0), initial_distance)
    candidate = torch.maximum(previous_max, common)
    new_max = torch.where(valid, candidate, previous_max)
    increment = new_max - previous_max
    metrics = {
        "initial_distance_m": initial_distance,
        "distance_m": distance,
        "root_reduction_m": root_reduction,
        "foot_progress_m": foot_progress,
        "common_progress_m": common,
    }
    return new_max, increment, metrics


def r33_continuous_rewards(root_xy, target_xy, initial_root_xy, actual_velocity_xy, valid):
    """Baseline-subtracted distance/velocity feedback; an upright motionless start pays zero."""
    initial_distance = (target_xy - initial_root_xy).norm(dim=-1).clamp_min(1e-6)
    distance = (target_xy - root_xy).norm(dim=-1)
    distance_delta = r32_distance_score(distance) - r32_distance_score(initial_distance)
    _, velocity_score = r32_root_velocity_score(root_xy, target_xy, actual_velocity_xy)
    _, stopped_score = r32_root_velocity_score(root_xy, target_xy, torch.zeros_like(actual_velocity_xy))
    gate = valid.to(distance.dtype)
    return (
        gate * distance_delta / 300.0,
        gate * (2.0 / 300.0) * (velocity_score - stopped_score),
    )


def r34_body_quality(projected_gravity, root_height, root_angular_velocity):
    """doc/34 continuous body quality; only roll/pitch angular velocity enters W."""
    lean = torch.acos((-projected_gravity[..., 2]).clamp(-1, 1))
    upright = torch.exp(-((lean - math.radians(15.0)).clamp_min(0.0) / math.radians(25.0)).square())
    height_error = torch.maximum(
        torch.maximum(0.60 - root_height, root_height - 0.74), torch.zeros_like(root_height)
    )
    height_score = torch.exp(-(height_error / 0.12).square())
    roll_pitch_speed = root_angular_velocity[..., :2].norm(dim=-1)
    angular_score = 1.0 / (1.0 + (roll_pitch_speed / 2.0).square())
    body = 0.40 * upright + 0.35 * height_score + 0.25 * angular_score
    return {
        "lean_angle_rad": lean,
        "upright": upright,
        "height": height_score,
        "angular": angular_score,
        "body": body,
    }


def r34_continuous_stability(
    common_progress,
    root_xy,
    target_xy,
    actual_velocity_xy,
    root_angular_velocity,
    projected_gravity,
    root_height,
    not_fallen,
    has_movement_target,
):
    """Bounded moving and at-goal stability payments with a fixed 300-step denominator."""
    quality = r34_body_quality(projected_gravity, root_height, root_angular_velocity)
    delta = target_xy - root_xy
    distance = delta.norm(dim=-1)
    goal_direction = delta / distance.clamp_min(1e-6)[:, None]
    velocity_toward = (actual_velocity_xy * goal_direction).sum(dim=-1)
    move_gate = (common_progress / 0.10).clamp(0.0, 1.0) * (velocity_toward / 0.20).clamp(0.0, 1.0)
    goal_gate = (1.0 - distance / 0.15).clamp(0.0, 1.0) * has_movement_target.to(distance.dtype)
    stop = 1.0 / (
        1.0
        + (actual_velocity_xy.norm(dim=-1) / 0.20).square()
        + (root_angular_velocity.norm(dim=-1) / 0.50).square()
    )
    continuous_valid = (
        not_fallen & (root_height >= 0.45) & (quality["lean_angle_rad"] <= math.radians(60.0))
    ).to(distance.dtype)
    stable_move = continuous_valid * (0.50 / 300.0) * move_gate * quality["body"]
    stable_goal = continuous_valid * (0.50 / 300.0) * goal_gate * quality["body"] * stop
    metrics = {
        **quality,
        "distance_m": distance,
        "root_linear_speed_mps": actual_velocity_xy.norm(dim=-1),
        "root_angular_speed_radps": root_angular_velocity.norm(dim=-1),
        "roll_pitch_angular_speed_radps": root_angular_velocity[..., :2].norm(dim=-1),
        "velocity_toward_mps": velocity_toward,
        "move_gate": move_gate,
        "goal_gate": goal_gate,
        "stop": stop,
        "continuous_valid": continuous_valid,
    }
    return stable_move, stable_goal, metrics


def r32_racket_scores(
    position,
    velocity,
    face_normal,
    reference_position,
    target_normal,
    command_speed,
    reference_normal_speed,
):
    """Independent doc/32 racket position, directed face and signed-speed scores.

    ``reference_position`` follows the common 0.20 s curve during preparation and
    acceleration. At the target event the caller passes the fixed contact center;
    ``reference_normal_speed`` is h*w during acceleration and w at the event.
    No stand-arrival or position gate multiplies the velocity score.
    """
    normal = torch.nn.functional.normalize(target_normal, dim=-1)
    helper = torch.zeros_like(normal)
    helper[:, 2] = 1.0
    parallel = (helper * normal).sum(-1).abs() > 0.95
    helper[parallel] = torch.tensor((1.0, 0.0, 0.0), device=normal.device, dtype=normal.dtype)
    tangent_y = torch.nn.functional.normalize(torch.cross(helper, normal, dim=-1), dim=-1)
    tangent_z = torch.nn.functional.normalize(torch.cross(normal, tangent_y, dim=-1), dim=-1)

    error = position - reference_position
    normal_position = (error * normal).sum(-1)
    y_position = (error * tangent_y).sum(-1)
    z_position = (error * tangent_z).sum(-1)
    position_energy = (normal_position / 0.025).square() + (y_position / 0.040).square() + (z_position / 0.060).square()
    position_score = 0.5 / (1.0 + (error.norm(dim=-1) / 0.30).square()) + 0.5 * torch.exp(-position_energy)

    signed_alignment = (face_normal * normal).sum(-1).clamp(-1, 1)
    face_score = ((1.0 + signed_alignment) / 2.0).square()
    directed_angle = torch.acos(signed_alignment) * (180.0 / math.pi)
    plane_angle = torch.acos(signed_alignment.abs().clamp(0, 1)) * (180.0 / math.pi)

    actual_normal_speed = (velocity * normal).sum(-1)
    tangent_velocity = velocity - actual_normal_speed[:, None] * normal
    tangent_speed = tangent_velocity.norm(dim=-1)
    normal_speed_error = actual_normal_speed - reference_normal_speed
    sigma_normal = torch.maximum(torch.full_like(command_speed, 0.50), 0.35 * command_speed.abs())
    velocity_score = 1.0 / (1.0 + (normal_speed_error / sigma_normal).square() + (tangent_speed / 0.50).square())
    scores = (position_score, face_score, velocity_score)
    errors = {
        "normal_position_m": normal_position.abs(),
        "tangent_y_position_m": y_position.abs(),
        "tangent_z_position_m": z_position.abs(),
        "signed_normal_position_m": normal_position,
        "signed_tangent_y_position_m": y_position,
        "signed_tangent_z_position_m": z_position,
        "plane_angle_deg": plane_angle,
        "directed_plane_angle_deg": directed_angle,
        "normal_velocity_mps": normal_speed_error.abs(),
        "signed_normal_velocity_error_mps": normal_speed_error,
        "actual_normal_speed_mps": actual_normal_speed,
        "reference_normal_speed_mps": reference_normal_speed,
        "tangent_velocity_mps": tangent_speed,
    }
    return scores, errors


def r32_swing_success(errors, command_speed, stand_error=None):
    """Strict target-sample swing, optionally including the destination-stand gate."""
    speed_tolerance = torch.maximum(torch.full_like(command_speed, 0.15), 0.30 * command_speed.abs())
    success = (
        (errors["normal_position_m"] <= 0.025)
        & (errors["tangent_y_position_m"] <= 0.040)
        & (errors["tangent_z_position_m"] <= 0.060)
        & (errors["directed_plane_angle_deg"] <= 15.0)
        & (errors["normal_velocity_mps"] <= speed_tolerance)
        & (errors["tangent_velocity_mps"] <= 0.50)
    )
    if stand_error is not None:
        success = success & (stand_error <= 0.15)
    return success


def r32_recovery_score(distance, root_linear_velocity, root_angular_velocity, projected_gravity):
    """Continuous post-action recovery; it is not gated by the strict final-hold state."""
    linear = 1.0 / (1.0 + (root_linear_velocity[..., :2].norm(dim=-1) / 0.20).square())
    angular = 1.0 / (1.0 + (root_angular_velocity.norm(dim=-1) / 0.50).square())
    lean = torch.acos((-projected_gravity[..., 2]).clamp(-1, 1))
    upright = ((lean.cos() - math.cos(math.radians(40.0))) / (1.0 - math.cos(math.radians(40.0)))).clamp(0, 1)
    return r32_distance_score(distance) * (linear + angular + upright) / 3.0


def r32_action_step_cost(action_delta, planned_steps=300):
    """At most 0.5 over a full episode; uses only the learner's raw joint actions."""
    mean_square = (action_delta / 0.50).square().mean(dim=-1)
    return (0.5 / planned_steps) * mean_square.clamp(0.0, 1.0)


def r32_stability_step_cost(projected_gravity, height, planned_steps=300):
    """At most 1.0 over a full episode, with 20 degrees lean and 0.45 m height free."""
    angle = torch.acos((-projected_gravity[..., 2]).clamp(-1, 1))
    lean = ((angle - math.radians(20.0)) / math.radians(70.0)).clamp(0, 1).square()
    crouch = ((0.45 - height) / 0.10).clamp(0, 1).square()
    return (lean + crouch) / (2.0 * planned_steps)


def r32_window_payment(score, budget, planned_count, in_window):
    """Pay B*S/N_planned; early termination never reduces the planned denominator."""
    planned = torch.as_tensor(planned_count, device=score.device, dtype=score.dtype)
    return budget * score / planned.clamp_min(1.0) * in_window.to(score.dtype)


def stability_cost(projected_gravity, height, angle_tolerance_deg=20.0, min_height=0.45):
    """Allow normal lean/crouch. Return a bounded cost, without an alive bonus."""
    angle = torch.acos((-projected_gravity[..., 2]).clamp(-1, 1))
    tolerance = math.radians(angle_tolerance_deg)
    lean = ((angle - tolerance) / (math.pi / 2 - tolerance)).clamp(0, 1).square()
    crouch = ((min_height - height) / 0.10).clamp(0, 1).square()
    return lean + crouch


def standing_state(
    root_position_xy,
    stand_target_xy,
    root_linear_velocity,
    root_angular_velocity,
    projected_gravity,
    root_height,
    position_tolerance_m=0.15,
    linear_tolerance_mps=0.20,
    angular_tolerance_radps=0.50,
    angle_tolerance_deg=20.0,
    min_height_m=0.45,
):
    """Measure one control step of the visible-target standing definition.

    The returned ``joint`` flag is deliberately strict: being near the target
    while sliding, leaning or crouching does not count as standing. The caller
    owns the consecutive-step streak so a late failure can clear it.
    """
    position_error = (root_position_xy - stand_target_xy).norm(dim=-1)
    linear_speed = root_linear_velocity[..., :2].norm(dim=-1)
    angular_speed = root_angular_velocity.norm(dim=-1)
    lean_angle_deg = torch.acos((-projected_gravity[..., 2]).clamp(-1, 1)) * (180.0 / math.pi)
    joint = (
        (position_error <= position_tolerance_m)
        & (linear_speed <= linear_tolerance_mps)
        & (angular_speed <= angular_tolerance_radps)
        & (lean_angle_deg <= angle_tolerance_deg)
        & (root_height >= min_height_m)
    )
    metrics = {
        "position_error_m": position_error,
        "linear_speed_mps": linear_speed,
        "angular_speed_radps": angular_speed,
        "lean_angle_deg": lean_angle_deg,
        "root_height_m": root_height,
    }
    return joint, metrics


def standing_streak(previous, within_tolerance):
    """Consecutive valid control steps; any violation clears, rather than pauses, the count."""
    return torch.where(within_tolerance, previous + 1, torch.zeros_like(previous))


def complete_episode_outcomes(target_swing, hold_streak, severe_fall, required_hold_steps=50):
    """Settle hold and full success only from the final state of the whole episode."""
    hold = (hold_streak >= required_hold_steps) & ~severe_fall
    full = target_swing & hold & ~severe_fall
    return hold, full


def recovery_braking_cost(
    root_linear_velocity,
    root_angular_velocity,
    stand_error_m,
    command_active,
    linear_tolerance_mps=0.20,
    angular_tolerance_radps=0.50,
    activation_distance_m=0.30,
    full_weight_distance_m=0.15,
):
    """Bounded post-command braking cost, faded in only near the visible stand target."""
    linear = ((root_linear_velocity[..., :2].norm(dim=-1) - linear_tolerance_mps) / linear_tolerance_mps).clamp(0, 1)
    angular = ((root_angular_velocity.norm(dim=-1) - angular_tolerance_radps) / angular_tolerance_radps).clamp(0, 1)
    proximity = ((activation_distance_m - stand_error_m) / (activation_distance_m - full_weight_distance_m)).clamp(0, 1)
    return 0.5 * (linear + angular) * proximity * (~command_active).to(linear.dtype)


def velocity_change_score(measured, target, scale):
    error = (measured - target).norm(dim=-1) / target.norm(dim=-1).clamp_min(1.0)
    return torch.exp(-(error / scale).square()), error


def outgoing_net_crossing(previous, current, net_x, center_height, edge_height, doubles_half_width):
    """Player 0 outgoing crossing; use the same interpolated net profile as the rules."""
    dx = current[:, 0] - previous[:, 0]
    forward = (previous[:, 0] < net_x) & (current[:, 0] >= net_x)
    fraction = ((net_x - previous[:, 0]) / dx.clamp_min(1e-8)).clamp(0, 1)
    point = previous + fraction[:, None] * (current - previous)
    height = center_height + (edge_height - center_height) * (point[:, 1].abs() / doubles_half_width).clamp(0, 1)
    return forward & (point[:, 1].abs() <= doubles_half_width) & (point[:, 2] >= height)
