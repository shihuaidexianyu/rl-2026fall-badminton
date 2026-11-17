"""Player config whose policy never sees the shuttle: it gets its own body state, the racket state and a command.

The 11-D command, relative to the robot and rotated into its heading frame:

    [stand_delta_xy(2), racket_center_delta_xyz(3), time_left(1), direction(3), magnitude(1), require_hit(1)]

The internal ``strike`` is the desired shuttle center. The policy receives the
racket box center, 3 cm behind it along the target normal (ball radius + half thickness).

A planner inside the command term turns the shuttle's flight into this command when the ball becomes this
player's to hit (the opponent has just hit it, or this player serves). The network only carries the command out.
While nothing is to be hit (before the ball comes, after our own hit) ``require_hit`` is 0, the strike, direction
and magnitude entries are 0 and the stand target is the position where the robot stopped being busy.

``direction`` and ``magnitude`` depend on the command mode:

* ``impulse``: the velocity change dv the contact should give the shuttle. direction = dv / |dv|, magnitude = |dv|
  (m/s); the impulse is mass * dv.
* ``racket``: the racket face at contact. direction = the face normal n, magnitude = the face speed along n (m/s,
  may be negative). The initial finite-mass approximation uses a measured normal gain of 1.66:
  ``n = dv / |dv|`` and ``u . n = v . n + |dv| / 1.66``.

Training and evaluation use this one file, so the planner is the same in both. A submission copies it as
``player_cfg.py``; ``export_policy.py`` does that and fixes the command mode.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import torch
from isaaclab.envs.mdp import reset_joints_by_scale, reset_root_state_uniform
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from badmintonlab_game.assets.court import BadmintonCourtCfg

COMMAND_MODE = "racket"  # "impulse" or "racket"; see the module docstring.

# Why a shuttle got no hit command (``plan_reason``); the training log reports the shares.
PLAN_NONE, PLAN_OK, PLAN_UNREACHABLE, PLAN_LEAVES, PLAN_NO_LEGAL, PLAN_SPEED = -1, 0, 1, 2, 3, 4

_COURT = BadmintonCourtCfg()
_CONTROL_DT = 0.02
_FORECAST_DT = 0.02
_FORECAST_STEPS = 150  # 3 s of free flight
_CANDIDATE_DT = 0.04  # coarse search over the fixed 24 candidates
_CANDIDATE_STEPS = 75
_FINAL_DT = 0.005  # the selected return is checked again on a 5 ms flight grid
_FINAL_STEPS = 600
_STAND_BOUNDS = (-6.55, -1.25, -2.44, 2.44)  # x_min, x_max, y_min, y_max of a stand position
_STRIKE_X = (-6.55, -0.4)  # strike points must be on our half and not at the net
_STRIKE_Z = (0.7, 1.65)
_READY = (-0.5 * _COURT.half_length, 0.0)  # where to wait between shots
_RETURN_MIN_DISTANCE = 0.2  # closer than this to the ready point: no return command
# The serve stand: the planned ball-center strike point (x = -2.55, z = 0.90) is 0.4 m ahead of and 0.4 m to the
# right of it, so spawning here makes the serve an in-place swing. The official ball still starts at its original height.
_SPAWN = (-0.5 * _COURT.half_length + 0.8 - 0.4, 0.4)
_OUT_LIMITS = (_COURT.half_length, _COURT.singles_half_width)  # the evaluation's singles bounds
_OUT_MARGIN = 0.15  # do not plan a shot whose free flight leaves the official court by more than this
_NORMAL_GAIN = 1.66  # finite-mass normal impact approximation; not a constant calibrated for full-body swings
_MIN_RACKET_SPEED = 1.0
_MAX_RACKET_SPEED = 4.0
_PLAN_CHUNK = 1024  # environments planned at once (the candidate rollout is 24 shuttles per environment)
_TARGET_LANDING = (3.5, 0.0)  # prefer returns that land here
_DV_WEIGHT = 0.5  # metres of landing error one m/s of dv is worth: the gentlest legal return wins
_OUT_SPEEDS = (6.0, 8.0, 10.0, 12.0, 16.0, 20.0)  # candidate outgoing speeds (m/s)
_OUT_ELEVATIONS = (0.2, 0.4, 0.65, 0.9)  # candidate outgoing elevations (rad)
_NET_MARGIN = 0.20  # required clearance above the actual net profile
_COURT_MARGIN = (_COURT.half_length - 0.15, _COURT.singles_half_width - 0.15)

OWN_DIM = (
    83  # heading 2, position 3, base lin vel 3, base ang vel 3, gravity 3, joint pos 23, joint vel 23, last action 23
)
RACKET_DIM = 9  # sweet spot position 3, velocity 3, face normal 3
COMMAND_DIM = 11  # stand 2, strike 3, time left 1, direction 3, magnitude 1, require_hit 1
OBS_DIM = OWN_DIM + RACKET_DIM + COMMAND_DIM


def _motion_reference(distance):
    """Time a walk of ``distance`` metres should take, with 0.34 s to settle (the v4 reference)."""
    return torch.where(distance <= 1.5, 2 * torch.sqrt(distance / 6), distance / 3 + 0.5) + 0.34


def _stand_for(strike):
    """Where to stand for a strike point: 0.4 m behind it and 0.4 m to the side of it, inside the bounds."""
    x = (strike[..., 0] - 0.4).clamp(_STAND_BOUNDS[0], _STAND_BOUNDS[1])
    y = torch.where(strike[..., 1] > -2.35, strike[..., 1] + 0.4, strike[..., 1] - 0.4)
    return torch.stack((x, y.clamp(_STAND_BOUNDS[2], _STAND_BOUNDS[3])), -1)


@torch.jit.script
def _rollout(
    position: torch.Tensor,
    velocity: torch.Tensor,
    dt: float,
    steps: int,
    drag_per_mass: float,
    gravity_z: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RK4 free flight with quadratic drag. Returns positions and velocities, shape (steps + 1, n, 3)."""
    gravity = torch.zeros_like(velocity)
    gravity[:, 2] = gravity_z
    positions, velocities = [position], [velocity]
    for _ in range(steps):
        k1 = gravity - drag_per_mass * torch.linalg.norm(velocity, dim=-1, keepdim=True) * velocity
        u = velocity + 0.5 * dt * k1
        k2 = gravity - drag_per_mass * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        u = velocity + 0.5 * dt * k2
        k3 = gravity - drag_per_mass * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        u = velocity + dt * k3
        k4 = gravity - drag_per_mass * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        position = position + dt * velocity + dt * dt / 6 * (k1 + k2 + k3)
        velocity = velocity + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        positions.append(position)
        velocities.append(velocity)
    return torch.stack(positions), torch.stack(velocities)


def _descending_crossing(positions, velocities, level):
    """First time the shuttle comes down through ``level``: point, time and velocity (the last sample if never)."""
    z = positions[..., 2]
    condition = (z <= level) & (velocities[..., 2] <= 0)
    last = z.shape[0] - 1
    steps = torch.arange(last + 1, device=z.device)[:, None].expand_as(condition)
    index = torch.where(condition, steps, torch.full_like(steps, last)).amin(dim=0)
    columns = torch.arange(z.shape[1], device=z.device)
    previous = (index - 1).clamp_min(0)
    z0, z1 = z[previous, columns], z[index, columns]
    inside = condition.any(dim=0) & (index > 0) & (z0 > level) & (z0 - z1 > 1e-6)
    fraction = torch.where(inside, (z0 - level) / (z0 - z1).clamp_min(1e-6), torch.ones_like(z0)).clamp(0, 1)
    weight = fraction[:, None]
    point = positions[previous, columns] + weight * (positions[index, columns] - positions[previous, columns])
    velocity = velocities[previous, columns] + weight * (velocities[index, columns] - velocities[previous, columns])
    time = torch.where(index > 0, (previous + fraction) * _FORECAST_DT, torch.zeros_like(z0))
    return point, time, velocity


def _strike_point(positions, velocities, robot_xy, serve):
    """Where and when to meet the incoming shuttle.

    A serve is struck when the drop reaches 0.90 m (the serve fault is above 1.15 m). A returned shuttle is met while
    it descends through 0.75-1.45 m on our half, at least 0.35 s ahead; among those points the one with the most time
    left after the walk to its stand position wins. Without such a point the 0.90 m crossing is used.

    Also returns the slack of the chosen point: time until the strike minus the reference time of the walk to its
    stand position (negative: the walk is expected to take longer than the shuttle's flight). Diagnostics only.
    """
    z = positions[..., 2]
    last = z.shape[0] - 1
    steps = torch.arange(last + 1, device=z.device)[:, None]
    times = steps * _FORECAST_DT
    columns = torch.arange(z.shape[1], device=z.device)
    fallback = _descending_crossing(positions, velocities, 0.90)
    if serve:
        return (*fallback, fallback[1] - _motion_reference((_stand_for(fallback[0]) - robot_xy).norm(dim=-1)))
    eligible = (
        (z >= 0.75)
        & (z <= 1.45)
        & (velocities[..., 2] <= 0)
        & (positions[..., 0] >= _STRIKE_X[0])
        & (positions[..., 0] <= _STRIKE_X[1])
        & (times >= 0.35)
    )
    walk = (_stand_for(positions) - robot_xy[None]).norm(dim=-1)
    slack = torch.where(eligible, times - _motion_reference(walk), torch.full_like(z, -torch.inf))
    index = slack.argmax(dim=0)
    found = eligible.any(dim=0)
    point = torch.where(found[:, None], positions[index, columns], fallback[0])
    time = torch.where(found, index.float() * _FORECAST_DT, fallback[1])
    velocity = torch.where(found[:, None], velocities[index, columns], fallback[2])
    return point, time, velocity, time - _motion_reference((_stand_for(point) - robot_xy).norm(dim=-1))


def _leaves_court(positions):
    """Whether the shuttle flies out of the singles court before landing; the evaluation then scores it for us."""
    flying = torch.cumprod((positions[..., 2] > 0.03).to(torch.int32), dim=0).bool()
    beyond = (positions[..., 0].abs() > _OUT_LIMITS[0] + _OUT_MARGIN) | (
        positions[..., 1].abs() > _OUT_LIMITS[1] + _OUT_MARGIN
    )
    return (flying & beyond).any(dim=0)


def _return_metrics(strike, outgoing, drag_per_mass, gravity_z, dt, steps):
    """Check actual free-flight events for ``(env, candidate)`` outgoing velocities."""
    n, count = outgoing.shape[:2]
    device = strike.device
    positions, _ = _rollout(
        strike[:, None].expand(-1, count, -1).reshape(-1, 3),
        outgoing.reshape(-1, 3),
        dt,
        steps,
        drag_per_mass,
        gravity_z,
    )
    total = positions.shape[0]
    positions = positions.reshape(total, n, count, 3)
    x, y, z = positions[..., 0], positions[..., 1], positions[..., 2]
    sample = torch.arange(total, device=device)[:, None, None]
    segment = sample[:-1]

    def point_at(index, fraction):
        gather = lambda i: positions.gather(0, i[None, :, :, None].expand(1, -1, -1, 3))[0]  # noqa: E731
        first, second = gather(index), gather((index + 1).clamp_max(total - 1))
        return first + fraction[..., None] * (second - first)

    ground = torch.where(z <= 0.03, sample, total).amin(dim=0)
    landed = ground < total
    before = (ground - 1).clamp(0, total - 2)
    z0, z1 = z.gather(0, before[None])[0], z.gather(0, (before + 1)[None])[0]
    land = point_at(before, ((z0 - 0.03) / (z0 - z1).clamp_min(1e-6)).clamp(0, 1))[..., :2]
    cross = (segment < ground[None]) & (x[:-1] < _COURT.net_x) & (x[1:] >= _COURT.net_x)
    first_cross = torch.where(cross, segment, total).amin(dim=0)
    crossed = first_cross < total - 1
    at_index = first_cross.clamp(0, total - 2)
    x0, x1 = x.gather(0, at_index[None])[0], x.gather(0, (at_index + 1)[None])[0]
    at = point_at(at_index, ((_COURT.net_x - x0) / (x1 - x0).clamp_min(1e-9)).clamp(0, 1))
    net_slope = (_COURT.net_edge_height - _COURT.net_center_height) / _COURT.doubles_half_width
    clears = at[..., 2] >= _COURT.net_center_height + net_slope * at[..., 1].abs() + _NET_MARGIN
    outside = ((x.abs() > _COURT_MARGIN[0]) | (y.abs() > _COURT_MARGIN[1])) & (sample <= ground[None])
    legal = landed & crossed & clears & ~outside.any(dim=0) & (land[..., 0] > _COURT.net_x)
    return legal, land


def _return_velocity(strike, incoming, drag_per_mass, gravity_z):
    """Select from the fixed 24 candidates, then verify only the winner on the 5 ms grid."""
    n, device = strike.shape[0], strike.device
    speed, elevation = torch.meshgrid(
        torch.tensor(_OUT_SPEEDS, device=device), torch.tensor(_OUT_ELEVATIONS, device=device), indexing="ij"
    )
    speed, elevation = speed.flatten(), elevation.flatten()
    azimuth = torch.atan2(_TARGET_LANDING[1] - strike[:, 1], _TARGET_LANDING[0] - strike[:, 0])
    azimuth = azimuth.clamp(-math.radians(35), math.radians(35))
    direction = torch.stack(
        (
            elevation.cos()[None] * azimuth.cos()[:, None],
            elevation.cos()[None] * azimuth.sin()[:, None],
            elevation.sin()[None].expand(n, -1),
        ),
        dim=-1,
    )
    outgoing = speed[None, :, None] * direction
    legal, land = _return_metrics(
        strike, outgoing, drag_per_mass, gravity_z, _CANDIDATE_DT, _CANDIDATE_STEPS
    )
    target = torch.tensor(_TARGET_LANDING, device=device)
    delta_v = outgoing - incoming[:, None]
    normal = delta_v / delta_v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    racket_speed = (incoming[:, None] * normal).sum(-1) + delta_v.norm(dim=-1) / _NORMAL_GAIN
    in_course = (racket_speed >= _MIN_RACKET_SPEED) & (racket_speed <= _MAX_RACKET_SPEED)
    preferred = legal & in_course
    # Prefer an executable candidate before optimizing landing distance. If no
    # such candidate exists, retain the best legal trajectory for diagnostics,
    # but report it as outside the course rather than clipping its speed.
    has_preferred = preferred.any(dim=1)
    selectable = torch.where(has_preferred[:, None], preferred, legal)
    score = (land - target).norm(dim=-1) + _DV_WEIGHT * delta_v.norm(dim=-1)
    chosen = torch.where(selectable, score, torch.full_like(score, torch.inf)).argmin(dim=1)
    rows = torch.arange(n, device=device)
    selected = outgoing[rows, chosen]
    fine_legal, _ = _return_metrics(strike, selected[:, None], drag_per_mass, gravity_z, _FINAL_DT, _FINAL_STEPS)
    trajectory_legal = legal.any(dim=1) & fine_legal[:, 0]
    return selected - incoming, trajectory_legal & in_course[rows, chosen], trajectory_legal


def plan_return(position, velocity, robot_xy, drag_per_mass, gravity_z, serve):
    """Turn a shuttle state (canonical court coordinates) into a strike plan.

    Returns ``ok, strike, flight_time, incoming, dv, slack, reason``. ``ok`` is False where the shuttle cannot be
    reached on our half (or leaves the court by itself) or no legal return exists; the other outputs are meaningless
    there. ``slack`` and ``reason`` are diagnostics: the walking slack of the strike point (see ``_strike_point``) and
    why there is no plan (``PLAN_*``, the first that applies).
    """
    positions, velocities = _rollout(position, velocity, _FORECAST_DT, _FORECAST_STEPS, drag_per_mass, gravity_z)
    strike, flight_time, incoming, slack = _strike_point(positions, velocities, robot_xy, serve)
    reachable = (
        (strike[:, 0] >= _STRIKE_X[0])
        & (strike[:, 0] <= _STRIKE_X[1])
        & (strike[:, 1].abs() <= _COURT_MARGIN[1])
        & (strike[:, 2] >= _STRIKE_Z[0])
        & (strike[:, 2] <= _STRIKE_Z[1])
    )
    leaves = torch.zeros_like(reachable) if serve else _leaves_court(positions)
    dv, executable, trajectory_legal = _return_velocity(strike, incoming, drag_per_mass, gravity_z)
    reason = torch.full(reachable.shape, PLAN_OK, dtype=torch.long, device=reachable.device)
    reason = torch.where(~trajectory_legal, PLAN_NO_LEGAL, reason)
    reason = torch.where(trajectory_legal & ~executable, PLAN_SPEED, reason)
    reason = torch.where(leaves, PLAN_LEAVES, reason)
    reason = torch.where(~reachable, PLAN_UNREACHABLE, reason)
    return reason == PLAN_OK, strike, flight_time.clamp_min(_CONTROL_DT), incoming, dv, slack, reason


def command_vector(dv, incoming, mode):
    """The (direction, magnitude) pair the network receives for a planned dv; see the module docstring."""
    size = dv.norm(dim=-1, keepdim=True)
    direction = dv / size.clamp_min(1e-6)
    if mode == "impulse":
        return direction, size
    if mode == "racket":
        return direction, (incoming * direction).sum(-1, keepdim=True) + size / _NORMAL_GAIN
    raise ValueError(f"unknown command mode {mode!r}")


def _heading_vector(forward, vector):
    """Court-frame vector -> yaw-only body frame (x forward, y left, z up)."""
    x, y = forward.unbind(-1)
    return torch.stack((x * vector[:, 0] + y * vector[:, 1], -y * vector[:, 0] + x * vector[:, 1], vector[:, 2]), -1)


class CommandObservation(ManagerTermBase):
    """Own state + racket state + the planned command, for one side. Holds the command state of every court."""

    def __init__(self, cfg: ObsTerm, env):
        super().__init__(cfg, env)
        n, device = env.num_envs, env.device
        self.side = int(cfg.params["side"])
        self.sign = 1.0 if self.side == 0 else -1.0
        self.mode = getattr(env.cfg, "command_mode", COMMAND_MODE)
        # The training environment reads the plan from here to shape rewards; the evaluation never looks at it.
        if not hasattr(env, "command_terms"):
            env.command_terms = {}
        env.command_terms[self.side] = self
        self.clock_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.clock = torch.zeros(n, device=device)
        self.stand = torch.zeros((n, 2), device=device)
        self.strike = torch.zeros((n, 3), device=device)
        self.direction = torch.zeros((n, 3), device=device)
        self.magnitude = torch.zeros((n, 1), device=device)
        self.delta_v = torch.zeros((n, 3), device=device)  # the planned velocity change, whatever the command mode
        self.incoming = torch.zeros((n, 3), device=device)  # the shuttle velocity the plan expects at the strike point
        self.deadline = torch.zeros(n, device=device)
        self.active = torch.zeros(n, dtype=torch.bool, device=device)  # a hit command is live (require_hit)
        self.plan_made = torch.zeros_like(self.active)  # a hit command was issued in this rally
        # Diagnostics of the (single) planning attempt of the rally: walking slack in s (NaN: none yet) and the reason.
        self.plan_slack = torch.full((n,), float("nan"), device=device)
        self.plan_reason = torch.full((n,), PLAN_NONE, dtype=torch.long, device=device)
        self.attempted = torch.zeros_like(self.active)  # the current incoming shuttle has been planned for once
        self.hit_done = torch.zeros_like(self.active)  # our latest hit has been handled
        self._fresh = torch.ones_like(self.active)
        self._step = -1
        self._sweet_id = None

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(len(self.clock), device=self.clock.device)[
                slice(None) if env_ids is None else env_ids
            ]
        self._fresh[torch.as_tensor(env_ids, dtype=torch.long, device=self.clock.device)] = True

    def _canonical(self, vector):
        result = vector.clone()
        result[:, :2] *= self.sign
        return result

    @property
    def racket_target(self):
        """Desired collision-box center; ``strike`` stays the ball-center flight target."""
        normal = self.delta_v / self.delta_v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.strike - 0.03 * normal

    def _begin_all(self, env, fresh_ids):
        """Fresh courts forget the previous rally and hold where they stand."""
        if not len(fresh_ids):
            return
        robot = env.scene[f"robot_{self.side}"]
        self.clock_steps[fresh_ids] = 0
        self.clock[fresh_ids] = 0
        self.active[fresh_ids] = False
        self.plan_made[fresh_ids] = False
        self.plan_slack[fresh_ids] = float("nan")
        self.plan_reason[fresh_ids] = PLAN_NONE
        self.attempted[fresh_ids] = False
        self.hit_done[fresh_ids] = False
        self.deadline[fresh_ids] = 0
        self.strike[fresh_ids] = 0
        self.direction[fresh_ids] = 0
        self.magnitude[fresh_ids] = 0
        self.delta_v[fresh_ids] = 0
        self.incoming[fresh_ids] = 0
        root = self._canonical(robot.data.root_pos_w[fresh_ids] - env.scene.env_origins[fresh_ids])
        self.stand[fresh_ids] = root[:, :2]

    def _after_hit(self, env, ids):
        """Our own hit is done: no more hit command, walk back to the ready point within a reference time."""
        if not len(ids):
            return
        robot = env.scene[f"robot_{self.side}"]
        root = self._canonical(robot.data.root_pos_w[ids] - env.scene.env_origins[ids])[:, :2]
        ready = torch.tensor(_READY, device=env.device).expand(len(ids), -1)
        distance = (ready - root).norm(dim=-1)
        budget = torch.ceil(_motion_reference(distance) * 1.35 / _CONTROL_DT - 1e-4) * _CONTROL_DT
        self.active[ids] = False
        self.strike[ids] = 0
        self.direction[ids] = 0
        self.magnitude[ids] = 0
        self.delta_v[ids] = 0
        self.stand[ids] = ready
        # Already at the ready point: no time limit (0 means "none" and shows as 0 in the observation).
        self.deadline[ids] = torch.where(distance > _RETURN_MIN_DISTANCE, self.clock[ids] + budget, 0.0)

    def _plan(self, env, ids):
        """Try to plan a hit for the courts in ``ids`` whose turn it is; the others stay as they are."""
        if not len(ids):
            return
        robot = env.scene[f"robot_{self.side}"]
        shuttle = env.scene["shuttle"]
        drag = float(env.cfg.shuttle_drag_k) / float(env.cfg.shuttle_mass)
        gravity = float(env.cfg.gravity_z)
        serve = env.last_hitter[ids] < 0
        for start in range(0, len(ids), _PLAN_CHUNK):
            chunk = ids[start : start + _PLAN_CHUNK]
            origin = env.scene.env_origins[chunk]
            position = self._canonical(shuttle.data.root_pos_w[chunk] - origin)
            velocity = self._canonical(shuttle.data.root_lin_vel_w[chunk])
            robot_xy = self._canonical(robot.data.root_pos_w[chunk] - origin)[:, :2]
            for is_serve in (True, False):
                part = serve[start : start + _PLAN_CHUNK] == is_serve
                if not bool(part.any()):
                    continue
                rows = chunk[part]
                ok, strike, flight, incoming, dv, slack, reason = plan_return(
                    position[part], velocity[part], robot_xy[part], drag, gravity, is_serve
                )
                direction, magnitude = command_vector(dv, incoming, self.mode)
                if self.mode == "racket":
                    executable = (magnitude[:, 0] >= _MIN_RACKET_SPEED) & (
                        magnitude[:, 0] <= _MAX_RACKET_SPEED
                    )
                    reason = torch.where((reason == PLAN_OK) & ~executable, PLAN_SPEED, reason)
                    ok = ok & executable
                self.plan_slack[rows] = slack
                self.plan_reason[rows] = reason
                rows, strike, flight, incoming, dv = rows[ok], strike[ok], flight[ok], incoming[ok], dv[ok]
                direction, magnitude = direction[ok], magnitude[ok]
                if not len(rows):
                    continue
                self.strike[rows] = strike
                self.direction[rows] = direction
                self.magnitude[rows] = magnitude
                self.delta_v[rows] = dv
                self.incoming[rows] = incoming
                self.stand[rows] = _stand_for(strike)
                self.deadline[rows] = self.clock[rows] + flight
                self.active[rows] = True
                self.plan_made[rows] = True

    def _update_command(self, env):
        mine = env.last_hitter == self.side
        # Our hit ends the live command; the walk back starts at once. This also covers a hit nobody planned.
        new_hit = mine & ~self.hit_done
        self._after_hit(env, new_hit.nonzero().flatten())
        self.hit_done = mine
        # A shuttle that is ours to hit (our serve, or just hit by the opponent) is planned once; a failed plan
        # gives no hit command and the robot keeps its stand target.
        ours = (env.next_hitter == self.side) & ~mine
        self._plan(env, (ours & ~self.attempted).nonzero().flatten())
        self.attempted = ours

    def __call__(self, env, asset_cfg: SceneEntityCfg, side: int):
        # The manager probes the term at start-up, before the rally state of the environment exists.
        if not hasattr(env, "next_hitter") or not hasattr(env, "last_hitter"):
            return torch.zeros((env.num_envs, OBS_DIM), device=env.device)
        robot = env.scene[asset_cfg.name]
        step = int(getattr(env, "_sim_step_counter", 0))
        new_step = step != self._step
        self._step = step
        fresh = self._fresh.nonzero().flatten()
        self._begin_all(env, fresh)
        if new_step:
            old = (~self._fresh).nonzero().flatten()
            self.clock_steps[old] += 1
            self.clock[old] = self.clock_steps[old].to(self.clock.dtype) * _CONTROL_DT
        self._fresh[:] = False
        self._update_command(env)

        origins = env.scene.env_origins
        root = self._canonical(robot.data.root_pos_w - origins)
        forward = quat_apply(
            robot.data.root_quat_w, torch.tensor((1.0, 0.0, 0.0), device=env.device).expand(env.num_envs, -1)
        )[:, :2]
        forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6) * self.sign
        if self._sweet_id is None:
            self._sweet_id = robot.find_bodies("racket_sweet_spot")[0][0]
        sweet_position = self._canonical(robot.data.body_pos_w[:, self._sweet_id] - robot.data.root_pos_w)
        sweet_velocity = self._canonical(robot.data.body_lin_vel_w[:, self._sweet_id] - robot.data.root_lin_vel_w)
        normal = self._canonical(
            quat_apply(
                robot.data.body_quat_w[:, self._sweet_id],
                torch.tensor((1.0, 0.0, 0.0), device=env.device).expand(env.num_envs, -1),
            )
        )
        stand = torch.cat((self.stand, root[:, 2:]), -1)
        live = self.active[:, None]
        command = torch.cat(
            (
                _heading_vector(forward, stand - root)[:, :2],
                torch.where(live, _heading_vector(forward, self.racket_target - root), torch.zeros_like(root)),
                ((self.deadline - self.clock).clamp(-1.0, 3.0) * (self.deadline > 0))[:, None],
                torch.where(live, _heading_vector(forward, self.direction), torch.zeros_like(root)),
                self.magnitude * live,
                self.active[:, None].float(),
            ),
            -1,
        )
        action_dim = env.action_manager.get_term(f"player_{self.side}").action_dim
        action = env.action_manager.action[:, self.side * action_dim : (self.side + 1) * action_dim]
        return torch.cat(
            (
                forward,
                root,
                robot.data.root_lin_vel_b,
                robot.data.root_ang_vel_b,
                robot.data.projected_gravity_b,
                robot.data.joint_pos - robot.data.default_joint_pos,
                robot.data.joint_vel - robot.data.default_joint_vel,
                action,
                _heading_vector(forward, sweet_position),
                _heading_vector(forward, sweet_velocity),
                _heading_vector(forward, normal),
                command,
            ),
            -1,
        )


@configclass
class ObsCfg(ObsGroup):
    observation = ObsTerm(
        func=CommandObservation,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def reset_joint_targets(env, env_ids, asset_cfg: SceneEntityCfg):
    """Make the targets the actuators see after a reset equal to the reset pose, so no stale target is applied."""
    asset = env.scene[asset_cfg.name]
    position = asset.data.joint_pos[env_ids][:, asset_cfg.joint_ids]
    zeros = torch.zeros_like(position)
    asset.set_joint_position_target(position, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    asset.set_joint_velocity_target(zeros, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    asset.set_joint_effort_target(zeros, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)


def _event_terms(side: int) -> dict[str, EventTerm]:
    """Spawn at the serve stand with the default pose: the serve is then an in-place swing."""
    x, y = _SPAWN if side == 0 else (-_SPAWN[0], -_SPAWN[1])
    yaw = 0.0 if side == 0 else math.pi
    robot = f"robot_{side}"
    return {
        "root": EventTerm(
            func=reset_root_state_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(robot),
                "pose_range": {
                    "x": (x, x),
                    "y": (y, y),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (yaw, yaw),
                },
                "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
            },
        ),
        "joints": EventTerm(
            func=reset_joints_by_scale,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(robot, joint_names=[".*"]),
                "position_range": (1.0, 1.0),
                "velocity_range": (0.0, 0.0),
            },
        ),
        "joint_targets": EventTerm(
            func=reset_joint_targets,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg(robot, joint_names=[".*"])},
        ),
    }


_SIDE0 = _event_terms(0)


@configclass
class EventsCfg:
    reset_root = _SIDE0["root"]
    reset_joints = _SIDE0["joints"]
    reset_joint_targets = _SIDE0["joint_targets"]


def install(env_cfg, side: int = 0):
    """Replace one side's observation and reset events in an environment cfg, before ``gym.make``."""
    if side not in (0, 1):
        raise ValueError("side must be 0 or 1")
    observation = ObsCfg()
    observation.observation.params["asset_cfg"] = SceneEntityCfg(f"robot_{side}")
    observation.observation.params["side"] = side
    setattr(env_cfg.observations, f"player_{side}", observation)
    for key, term in _event_terms(side).items():
        setattr(env_cfg.events, f"reset_player_{side}_{key}", copy.deepcopy(term))
