"""Hard-coded high-level badminton shot planner; pure torch and no learned components.

Given the current shuttle state, robot position and desired opponent-court landing point, this module directly
solves a terminal shot specification.  It predicts incoming flight with the official drag model, searches feasible
control-grid intercepts, computes a fixed-geometry stance target, solves an outgoing ballistic flight, and maps it
through an analytic heavy-racket contact model to the terminal sweet-spot velocity and face normal.

The output is only the terminal command (move target, t*, hit point, sweet-spot position/velocity/normal).  A full
racket trajectory is optional lower-level training scaffolding and is deliberately not generated here.  No PhysX
collision is simulated; the contact model is a planning approximation that requires separate physical verification.

All positions are in the canonical player-0 court frame (robot on x < 0, opponent on x > 0).  Mirror player 1 before
calling.  Invalid plans retain their best numerical candidate for diagnosis but always set ``feasible=False``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import ballistics
from .feeder import solve_launch


@dataclass(frozen=True)
class ShotPlannerCfg:
    """Rules and numerical constraints for the non-learned shot planner."""

    enabled: bool = False
    """Runtime env integration is opt-in; existing training tasks are unchanged."""
    hit_time_s: tuple[float, float] = (0.35, 2.0)
    candidate_dt_s: float = 0.02
    integration_dt_s: float = 0.005
    hit_height: tuple[float, float] = (0.85, 1.15)
    descending_only: bool = True
    # Reachable player-0 singles region, with margins from the net and lines.
    hit_x: tuple[float, float] = (-6.45, -0.45)
    hit_abs_y: float = 2.45
    stance_offset_xy: tuple[float, float] = (-0.2500652898927088, -0.681799409833606)
    """Root XY relative to the ball at the reference contact pose."""
    root_height: float = 0.63
    max_move_speed: float = 1.5
    move_lead_s: float = 0.15
    workspace_radius: tuple[float, float] = (0.35, 0.95)
    workspace_rel_z: tuple[float, float] = (0.0, 0.95)
    preferred_hit_height: float = 0.95
    preferred_workspace_radius: float = 0.72
    move_cost: float = 0.5
    time_cost: float = 0.02
    workspace_cost: float = 2.0
    height_cost: float = 1.0
    intercept_shortlist: int = 6
    """Cheapest reachable contacts re-scored jointly with the outgoing shot (a reachable point can still be unreturnable)."""
    outgoing_flight_times_s: tuple[float, ...] = (0.8, 1.0, 1.2, 1.4)
    landing_tolerance: float = 0.08
    net_clearance: float = 0.05
    restitution: float = 0.75
    """Measured racket/shuttle pair restitution (combine mode ``max``, shuttle is 0.05)."""
    effective_mass_kg: float = 0.098
    """Measured normal effective mass of the racket at the default pose (96-151 g across four poses)."""
    ball_mass_kg: float = 0.00519
    ball_radius_m: float = 0.025
    contact_clearance_m: float = 0.005
    """Racket surface sits at ball radius + this clearance from the ball centre at contact."""
    bounce_threshold_mps: float = 0.5
    """PhysX ``bounce_threshold_velocity``: below this closing speed no restitution is applied."""
    max_racket_speed: float = 15.0
    # Official court/net dimensions, duplicated as pure numerical values to keep this module Isaac-free.
    court_half_length: float = 6.70
    singles_half_width: float = 2.59
    doubles_half_width: float = 3.05
    net_center_height: float = 1.524
    net_edge_height: float = 1.55


def predict_candidate_states(
    pos: torch.Tensor, vel: torch.Tensor, cfg: ShotPlannerCfg
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predict (position, velocity) on a fixed candidate-time grid using official RK4 drag dynamics.

    Returns positions/velocities with shape ``(N, K, 3)`` and times with shape ``(K,)``.  Times are relative to the
    supplied current state, not absolute episode time.
    """
    lo, hi = cfg.hit_time_s
    count = int(math.floor((hi - lo) / cfg.candidate_dt_s + 1e-9)) + 1
    if count < 1:
        raise ValueError("hit_time_s must contain at least one candidate")
    ratio = cfg.candidate_dt_s / cfg.integration_dt_s
    if abs(ratio - round(ratio)) > 1e-6 or abs(lo / cfg.integration_dt_s - round(lo / cfg.integration_dt_s)) > 1e-6:
        raise ValueError("candidate and initial times must be integer multiples of integration_dt_s")
    p, v = pos.clone(), vel.clone()
    for _ in range(int(round(lo / cfg.integration_dt_s))):
        p, v = ballistics.rk4_step(p, v, cfg.integration_dt_s)
    positions, velocities = [p], [v]
    for _ in range(count - 1):
        for _ in range(int(round(ratio))):
            p, v = ballistics.rk4_step(p, v, cfg.integration_dt_s)
        positions.append(p)
        velocities.append(v)
    times = lo + torch.arange(count, device=pos.device) * cfg.candidate_dt_s
    return torch.stack(positions, dim=1), torch.stack(velocities, dim=1), times


def _intercept_table(
    ball_pos: torch.Tensor, ball_vel: torch.Tensor, robot_xy: torch.Tensor, cfg: ShotPlannerCfg
) -> dict[str, torch.Tensor]:
    """Per-candidate reachability tables; shapes are ``(N, K, ...)``."""
    positions, velocities, times = predict_candidate_states(ball_pos, ball_vel, cfg)
    n, k = positions.shape[:2]
    offset = torch.tensor(cfg.stance_offset_xy, device=positions.device, dtype=positions.dtype)
    move = positions[..., :2] + offset
    relative_z = positions[..., 2] - cfg.root_height
    sweet_relative = positions - torch.cat((move, torch.full_like(move[..., :1], cfg.root_height)), dim=-1)
    radius = sweet_relative[..., :2].norm(dim=-1)
    available = (times - cfg.move_lead_s).clamp_min(cfg.candidate_dt_s)
    required_speed = (move - robot_xy.unsqueeze(1)).norm(dim=-1) / available.unsqueeze(0)
    valid = (positions[..., 2] >= cfg.hit_height[0]) & (positions[..., 2] <= cfg.hit_height[1])
    valid &= (positions[..., 0] >= cfg.hit_x[0]) & (positions[..., 0] <= cfg.hit_x[1])
    valid &= positions[..., 1].abs() <= cfg.hit_abs_y
    valid &= (move[..., 0] >= cfg.hit_x[0]) & (move[..., 0] <= cfg.hit_x[1])
    valid &= move[..., 1].abs() <= cfg.hit_abs_y
    valid &= (times.unsqueeze(0) > cfg.move_lead_s) & (required_speed <= cfg.max_move_speed)
    valid &= (radius >= cfg.workspace_radius[0]) & (radius <= cfg.workspace_radius[1])
    valid &= (relative_z >= cfg.workspace_rel_z[0]) & (relative_z <= cfg.workspace_rel_z[1])
    if cfg.descending_only:
        valid &= velocities[..., 2] < 0.0

    cost = cfg.move_cost * required_speed.square()
    cost = cost + cfg.time_cost * times.square().unsqueeze(0)
    cost = cost + cfg.workspace_cost * (radius - cfg.preferred_workspace_radius).square()
    cost = cost + cfg.height_cost * (positions[..., 2] - cfg.preferred_hit_height).square()
    return {
        "positions": positions,
        "velocities": velocities,
        "times": times,
        "move": move,
        "reachable": valid,
        "intercept_cost": cost,
        "required_speed": required_speed,
    }


def select_intercept(
    ball_pos: torch.Tensor, ball_vel: torch.Tensor, robot_xy: torch.Tensor, cfg: ShotPlannerCfg
) -> dict[str, torch.Tensor]:
    """Select a reachable descending contact and its fixed-geometry robot stance target (no shot check)."""
    table = _intercept_table(ball_pos, ball_vel, robot_xy, cfg)
    return _gather(table, table["reachable"], table["intercept_cost"], cfg)


def _gather(
    table: dict[str, torch.Tensor], valid: torch.Tensor, cost: torch.Tensor, cfg: ShotPlannerCfg
) -> dict[str, torch.Tensor]:
    """Pick the minimum-cost candidate per row and expose its state under the public key names."""
    n = valid.shape[0]
    k = valid.shape[1]
    masked = torch.where(valid, cost, torch.full_like(cost, math.inf))
    index = masked.argmin(dim=1)
    rows = torch.arange(n, device=valid.device)
    times = table["times"]

    def pick(x):
        return x[rows, index]

    return {
        "intercept_feasible": valid[rows, index],
        "hit_time": times[index],
        "hit_point": pick(table["positions"]),
        "incoming_velocity": pick(table["velocities"]),
        "move_target": pick(table["move"]),
        "move_deadline": (times[index] - cfg.move_lead_s).clamp_min(0.0),
        "required_move_speed": pick(table["required_speed"]),
        "intercept_cost": masked[rows, index],
        "candidate_index": index,
        "candidate_count": torch.full((n,), k, device=valid.device, dtype=torch.long),
    }


def _legal_flight(
    hit_point: torch.Tensor, velocity: torch.Tensor, target: torch.Tensor, cfg: ShotPlannerCfg
) -> dict[str, torch.Tensor]:
    """Airborne legality of one outgoing velocity: net clearance, landing error and court bounds."""
    flight = ballistics.predict_flight(hit_point, velocity, dt=0.01, horizon=4.0)
    net_y = flight["net_y"]
    net_height = cfg.net_center_height + (cfg.net_edge_height - cfg.net_center_height) * (
        net_y.nan_to_num(0.0).abs() / cfg.doubles_half_width
    ).clamp(max=1.0)
    landing_error = (flight["land"] - target).norm(dim=-1)
    legal = flight["landed"] & torch.isfinite(net_y) & torch.isfinite(flight["net_z"])
    legal &= flight["net_z"] >= net_height + cfg.net_clearance
    legal &= (flight["land"][:, 0] > 0.0) & (flight["land"][:, 0] <= cfg.court_half_length)
    legal &= flight["land"][:, 1].abs() <= cfg.singles_half_width
    legal &= (landing_error <= cfg.landing_tolerance) & torch.isfinite(velocity).all(dim=-1)
    return {
        "legal": legal,
        "net_y": net_y,
        "net_z": flight["net_z"],
        "landing": flight["land"],
        "landing_error": landing_error,
    }


def solve_outgoing(
    hit_point: torch.Tensor,
    landing_target_xy: torch.Tensor,
    incoming_velocity: torch.Tensor,
    cfg: ShotPlannerCfg,
) -> dict[str, torch.Tensor]:
    """Solve a drag-aware outgoing velocity landing at the requested point, minimizing racket speed.

    Several flight times legally reach the same landing point with very different outgoing speed: a fast
    flat drive needs a bigger impulse than a slower arc.  Because the terminal command handed to the
    policy is the racket speed, the planner selects the legal candidate that needs the *least* racket
    speed, not the one with the smallest launch speed.
    """
    n, dev = hit_point.shape[0], hit_point.device
    target = torch.cat(
        (landing_target_xy, torch.full((n, 1), ballistics.LANDING_Z, device=dev, dtype=hit_point.dtype)), dim=-1
    )
    best_cost = torch.full((n,), math.inf, device=dev)
    best = None
    for flight_time in cfg.outgoing_flight_times_s:
        time = torch.full((n,), flight_time, device=dev, dtype=hit_point.dtype)
        velocity, _ = solve_launch(hit_point, target, time)
        flight = _legal_flight(hit_point, velocity, target, cfg)
        # Racket speed dominates; landing error breaks ties so the requested point is still honoured.
        contact = solve_contact_state(hit_point, incoming_velocity, velocity, cfg)
        cost = contact["racket_speed"].square() + 1e3 * flight["landing_error"].square()
        cost = torch.where(flight["legal"], cost, torch.full_like(cost, math.inf))
        choose = cost < best_cost
        best_cost = torch.where(choose, cost, best_cost)
        candidate = {
            "outgoing_velocity": velocity,
            "predicted_landing": flight["landing"],
            "predicted_net_y": flight["net_y"],
            "predicted_net_z": flight["net_z"],
            "landing_error": flight["landing_error"],
            "outgoing_flight_time": time,
            "predicted_racket_speed": contact["racket_speed"],
        }
        if best is None:
            best = candidate
        else:
            for key in best:
                best[key] = torch.where(
                    choose.unsqueeze(-1) if best[key].dim() == 2 else choose, candidate[key], best[key]
                )
    best["outgoing_feasible"] = torch.isfinite(best_cost)
    best["outgoing_cost"] = best_cost
    return best


def normal_gain(closing: torch.Tensor, cfg: ShotPlannerCfg) -> torch.Tensor:
    """Ball normal-velocity change per unit closing speed, from the measured finite-mass racket.

    ``J = (1+e) mu c`` with ``mu = m M / (m + M)`` gives ``dv_ball = (1+e) M/(M+m) c``.  With the
    measured ``M = 0.098 kg`` and ``e = 0.75`` this is 1.662, matching the 1.6588 measured on the real
    robot racket.  An infinite-mass racket would instead give ``1+e = 1.75``, 5.2 % too high.

    PhysX applies no restitution below ``bounce_threshold_velocity``, where the measured gain drops to
    ``M/(M+m)`` (0.954 measured, 0.950 predicted); that branch is reproduced here.
    """
    mass, ball = cfg.effective_mass_kg, cfg.ball_mass_kg
    elastic = (1.0 + cfg.restitution) * mass / (mass + ball)
    inelastic = mass / (mass + ball)
    return torch.where(closing >= cfg.bounce_threshold_mps, elastic, inelastic)


def solve_contact_state(
    hit_point: torch.Tensor,
    incoming_velocity: torch.Tensor,
    outgoing_velocity: torch.Tensor,
    cfg: ShotPlannerCfg,
) -> dict[str, torch.Tensor]:
    """Invert the measured racket/shuttle collision into a terminal racket command.

    ``hit_point`` is the shuttle *centre* at contact.  The returned ``racket_position`` is the sweet-spot
    position, offset from the ball centre along the face normal by ball radius plus clearance, so the face
    plane touches the ball rather than intersecting its centre.  The racket velocity is the pre-impact
    velocity along that normal with zero tangential component (the documented first-version convention).
    """
    impulse = outgoing_velocity - incoming_velocity
    impulse_norm = impulse.norm(dim=-1, keepdim=True)
    normal = impulse / impulse_norm.clamp_min(1e-9)
    # Degenerate shots (no velocity change) get an undefined normal; keep it unitary and mark infeasible.
    degenerate = impulse_norm.squeeze(-1) < 1e-9
    normal = torch.where(degenerate.unsqueeze(-1), torch.zeros_like(normal), normal)

    # Closing speed that produces this impulse under the measured finite-mass gain.  The gain itself
    # depends on the closing speed (restitution only above the PhysX bounce threshold), so solve both
    # branches and keep whichever one is self-consistent.
    mass, ball = cfg.effective_mass_kg, cfg.ball_mass_kg
    elastic_gain = (1.0 + cfg.restitution) * mass / (mass + ball)
    inelastic_gain = mass / (mass + ball)
    closing_elastic = impulse_norm / elastic_gain
    closing_inelastic = impulse_norm / inelastic_gain
    above = closing_elastic.squeeze(-1) >= cfg.bounce_threshold_mps
    closing = torch.where(above.unsqueeze(-1), closing_elastic, closing_inelastic)
    gain = torch.where(above.unsqueeze(-1), elastic_gain, inelastic_gain)
    incoming_normal = (incoming_velocity * normal).sum(dim=-1, keepdim=True)
    racket_normal_speed = incoming_normal + closing
    racket_velocity = racket_normal_speed * normal
    predicted = incoming_velocity + gain * closing * normal

    offset = cfg.ball_radius_m + cfg.contact_clearance_m
    return {
        "racket_position": hit_point - offset * normal,
        "racket_velocity": racket_velocity,
        "racket_normal": normal,
        "racket_speed": racket_normal_speed.squeeze(-1),
        "contact_closing_speed": closing.squeeze(-1),
        "contact_predicted_outgoing": predicted,
        "contact_degenerate": degenerate,
    }


def plan_shot(
    ball_pos: torch.Tensor,
    ball_vel: torch.Tensor,
    robot_xy: torch.Tensor,
    landing_target_xy: torch.Tensor,
    cfg: ShotPlannerCfg | None = None,
) -> dict[str, torch.Tensor]:
    """Directly solve one terminal shot command per row; no learning and no full-trajectory generation.

    Intercept and outgoing shot are solved *jointly* over the cheapest reachable candidates: a contact point
    that is easy to reach can still be impossible to return from, so picking the intercept first and only then
    asking for an outgoing shot would report infeasible plans whenever a slightly less convenient contact
    point would have worked.
    """
    cfg = ShotPlannerCfg() if cfg is None else cfg
    table = _intercept_table(ball_pos, ball_vel, robot_xy, cfg)
    n, k = table["reachable"].shape
    shortlist = min(cfg.intercept_shortlist, k)
    masked = torch.where(
        table["reachable"], table["intercept_cost"], torch.full_like(table["intercept_cost"], math.inf)
    )
    order = masked.argsort(dim=1)[:, :shortlist]
    rows = torch.arange(n, device=ball_pos.device).unsqueeze(1).expand(n, shortlist)

    flat_rows, flat_cols = rows.reshape(-1), order.reshape(-1)
    hit_points = table["positions"][flat_rows, flat_cols]
    incoming = table["velocities"][flat_rows, flat_cols]
    reachable = table["reachable"][flat_rows, flat_cols]
    targets = landing_target_xy.repeat_interleave(shortlist, dim=0)

    outgoing = solve_outgoing(hit_points, targets, incoming, cfg)
    contact = solve_contact_state(hit_points, incoming, outgoing["outgoing_velocity"], cfg)
    racket_valid = torch.isfinite(contact["racket_velocity"]).all(dim=-1)
    racket_valid &= torch.isfinite(contact["racket_normal"]).all(dim=-1)
    racket_valid &= ~contact["contact_degenerate"]
    racket_valid &= contact["racket_speed"] <= cfg.max_racket_speed
    # Lexicographic selection, not a summed cost: the shortlist is already ordered by intercept cost, and
    # racket speed varies by hundreds of m^2/s^2 while intercept costs vary by hundredths, so adding them
    # would let a marginally cheaper swing silently override reachability.  Reachability is enforced by
    # ``required_speed <= max_move_speed`` and the racket cap is a hard limit, so the first candidate in
    # preference order that clears both is the right answer; the rest are only a rescue path.
    feasible_flat = reachable & outgoing["outgoing_feasible"] & racket_valid
    if shortlist:
        grid_feasible = feasible_flat.reshape(n, shortlist)
        first_feasible = grid_feasible.to(torch.int8).argmax(dim=1)
        any_feasible = grid_feasible.any(dim=1)
        choice = torch.where(any_feasible, first_feasible, torch.zeros_like(first_feasible))
        choice = choice.clamp(max=shortlist - 1)
        # If nothing is feasible, fall back to the cheapest *reachable* contact for diagnosis, else row 0.
        reachable_grid = reachable.reshape(n, shortlist)
        any_reachable = reachable_grid.any(dim=1)
        first_reachable = reachable_grid.to(torch.int8).argmax(dim=1)
        choice = torch.where(
            any_feasible, choice, torch.where(any_reachable, first_reachable, torch.zeros_like(choice))
        )
    else:
        choice = torch.zeros(n, dtype=torch.long, device=ball_pos.device)
    rows_idx = torch.arange(n, device=ball_pos.device)
    picked = choice + shortlist * rows_idx
    feasible = feasible_flat[picked]

    times = table["times"]
    index = order[rows_idx, choice]
    # Shortlist space is (n, shortlist); the full candidate tables are (n, k).  Map through the global index.
    global_index = rows_idx * k + index

    def pick(x):
        """Select the chosen candidate from an (n, k, ...) table."""
        return x.reshape((n * k,) + x.shape[2:])[global_index]

    plan = {
        "feasible": feasible,
        "intercept_feasible": reachable[picked],
        "racket_feasible": racket_valid[picked],
        "hit_time": times[index],
        "hit_point": pick(table["positions"]),
        "incoming_velocity": pick(table["velocities"]),
        "move_target": pick(table["move"]),
        "move_deadline": (times[index] - cfg.move_lead_s).clamp_min(0.0),
        "required_move_speed": pick(table["required_speed"]),
        "intercept_cost": pick(masked),
        "candidate_index": index,
        "candidate_count": torch.full((n,), k, device=ball_pos.device, dtype=torch.long),
    }
    for key, value in outgoing.items():
        plan[key] = value[picked]
    for key, value in contact.items():
        plan[key] = value[picked]
    return plan
