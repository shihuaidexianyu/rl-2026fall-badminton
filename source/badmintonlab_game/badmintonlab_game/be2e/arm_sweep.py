"""Scripted arm sweeps: the environment takes over the racket arm in some episodes (and, for evaluation, the
left arm and head).

Stage 1 trained the footwork with the right arm parked in one pose, so every arm-dependent actor input
(arm q_rel / a_sent and their history, racket position and normal) was effectively a constant and the leg
outputs learned an arbitrary dependence on it. In a fraction of Stage 1.5 episodes the environment drives
the four right-arm joints along a smooth random trajectory instead of the policy, so the footwork learns
under arm states and real arm reaction forces it has to tolerate in Stage 2. The policy's own outputs for
the scripted joints are masked out of the PPO ratio (``action_mask`` observation group).

The trajectory alternates between a hub pose (the racket-ready guard plus small noise) and poses drawn from
a fixed library. Library poses are screened with URDF forward kinematics so that every point of the
straight joint-space path hub -> pose keeps the arm and racket clear of the torso, head, left arm, legs and
ground. Routing every move through the hub keeps all executed paths inside the screened set.

``upper_body_sweep`` builds the same hub <-> library trajectories for the left arm and/or the head. The S1b
evaluator uses it to disturb the joints a right-arm sweep never moves: a leg branch that still reads them (the
``right_arm`` split, a plain MLP) can be tripped by them, a leg branch blind to them (``upper_body``) cannot.

Pure torch: no Isaac imports, unit-tested in tests/.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from badmintonlab_game.skill.kinematics import T1Kinematics

RIGHT_ARM_JOINTS: tuple[str, ...] = (
    "Right_Shoulder_Pitch",
    "Right_Shoulder_Roll",
    "Right_Elbow_Pitch",
    "Right_Elbow_Yaw",
)

# Trunk-frame keep-out boxes ((x), (y), (z) ranges in metres) from the URDF link origins at the default pose
# (shoulders z 0.22, hips z -0.12, knees z -0.35, feet z -0.64) plus a few centimetres of margin. The leg box
# spans the whole stride so a low racket in front of or behind the thighs is rejected.
BODY_BOXES: tuple[tuple[tuple[float, float], ...], ...] = (
    ((-0.12, 0.20), (-0.15, 0.15), (-0.22, 0.32)),  # torso
    ((-0.08, 0.20), (-0.11, 0.11), (0.30, 0.52)),  # head
    ((-0.10, 0.18), (0.10, 0.30), (-0.12, 0.28)),  # left arm hanging at its default pose
    ((-0.40, 0.50), (-0.30, 0.30), (-1.00, -0.10)),  # legs over a full stride
)
MIN_POINT_Z: float = -0.42
"""Lowest allowed trunk-frame point height: about 0.22 m above the ground at the 0.64 m walking trunk height."""
RACKET_SAMPLES: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.52, 0.62)
"""Distances (m) along the racket axis from the grip; 0.52 is the sweet spot and 0.62 the tip."""
HEAD_MARGIN: float = 0.06
"""Extra box inflation for points on the racket head (>= 0.40 m), which is about 0.2 m wide."""

LEFT_ARM_JOINTS: tuple[str, ...] = (
    "Left_Shoulder_Pitch",
    "Left_Shoulder_Roll",
    "Left_Elbow_Pitch",
    "Left_Elbow_Yaw",
)
HEAD_JOINTS: tuple[str, ...] = ("AAHead_yaw", "Head_pitch")
UPPER_SWEEP_GROUPS: dict[str, tuple[str, ...]] = {
    "left_arm_head": LEFT_ARM_JOINTS + HEAD_JOINTS,
    "left_arm": LEFT_ARM_JOINTS,
    "head": HEAD_JOINTS,
}
UPPER_SWEEP_BOX: dict[str, tuple[float, float]] = {
    # The right-arm sampling box (Be2eArmSweepCfg.pose_lower/upper) mirrored: roll and elbow yaw change sign.
    "Left_Shoulder_Pitch": (-2.6, 0.9),
    "Left_Shoulder_Roll": (-1.49, -0.10),
    "Left_Elbow_Pitch": (-2.0, 1.0),
    "Left_Elbow_Yaw": (-1.9, 1.4),
    "AAHead_yaw": (-0.9, 0.9),
    "Head_pitch": (-0.3, 0.75),
}
"""Sampling box (rad) for ``upper_body_sweep``; it is intersected with the soft joint limits."""
LEFT_HAND_CENTER: float = 0.12
"""Distance (m) along the left hand link's y axis to the centre of its collision cylinder."""
RIGHT_GUARD_BOX: tuple[tuple[float, float], ...] = ((-0.05, 0.40), (-0.60, -0.10), (-0.10, 0.85))
"""Trunk-frame box around the right arm and racket held at the ready guard (elbow, hand, grip to tip)."""
LEFT_ARM_BOXES: tuple[tuple[tuple[float, float], ...], ...] = (
    BODY_BOXES[0],  # torso
    BODY_BOXES[1],  # head
    RIGHT_GUARD_BOX,
    BODY_BOXES[3],  # legs over a full stride
)


def arm_points(fk: T1Kinematics, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Trunk-frame check points of the right forearm and racket for ``q`` (B, 4) in ``RIGHT_ARM_JOINTS`` order.

    Returns ``(points (B, K, 3), margin (K,))``: elbow, mid-forearm, hand, grip and ``RACKET_SAMPLES``.
    """
    qd = {name: q[:, i].to(torch.float64) for i, name in enumerate(RIGHT_ARM_JOINTS)}
    _, elbow = fk.link_pose("AR3", qd)
    _, hand = fk.link_pose("right_hand_link", qd)
    rot, grip = fk.link_pose("racket_link", qd)
    axis = rot[:, :, 2]
    points = [elbow, 0.5 * (elbow + hand), hand, grip] + [grip + axis * d for d in RACKET_SAMPLES]
    margin = torch.tensor([0.0] * 4 + [HEAD_MARGIN if d >= 0.40 else 0.0 for d in RACKET_SAMPLES], dtype=torch.float64)
    return torch.stack(points, dim=1), margin


def points_clear(
    points: torch.Tensor,
    margin: torch.Tensor,
    boxes: Sequence[tuple[tuple[float, float], ...]] = BODY_BOXES,
) -> torch.Tensor:
    """True where every point (..., K, 3) is above ``MIN_POINT_Z`` and outside every inflated box."""
    ok = (points[..., 2] >= MIN_POINT_Z).all(dim=-1)
    for box in boxes:
        inside = torch.ones(points.shape[:-1], dtype=torch.bool, device=points.device)
        for axis, (low, high) in enumerate(box):
            coord = points[..., axis]
            inside &= (coord > low - margin) & (coord < high + margin)
        ok &= ~inside.any(dim=-1)
    return ok


def poses_clear(fk: T1Kinematics, q: torch.Tensor) -> torch.Tensor:
    points, margin = arm_points(fk, q)
    return points_clear(points, margin)


def left_arm_points(fk: T1Kinematics, q: torch.Tensor) -> torch.Tensor:
    """Trunk-frame elbow, mid-forearm, hand and hand-centre points (B, 4, 3) for ``q`` (B, 4) in
    ``LEFT_ARM_JOINTS`` order."""
    qd = {name: q[:, i].to(torch.float64) for i, name in enumerate(LEFT_ARM_JOINTS)}
    _, elbow = fk.link_pose("AL3", qd)
    rot, hand = fk.link_pose("left_hand_link", qd)
    center = hand + rot[:, :, 1] * LEFT_HAND_CENTER
    return torch.stack([elbow, 0.5 * (elbow + hand), hand, center], dim=1)


def left_arm_poses_clear(fk: T1Kinematics, q: torch.Tensor) -> torch.Tensor:
    """True where the left arm at ``q`` (B, 4) is clear of the torso, head, right guard, legs and ground."""
    points = left_arm_points(fk, q)
    return points_clear(points, torch.zeros(points.shape[1], dtype=torch.float64), LEFT_ARM_BOXES)


def build_pose_library(
    hub: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    num_poses: int,
    num_candidates: int,
    seed: int,
    path_steps: int = 40,
    fk: T1Kinematics | None = None,
    clear_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Deterministic library of ``num_poses`` poses (P, D) whose straight path from ``hub`` (D,) is clear.

    ``clear_fn`` maps poses (B, D) to a clear flag (B,); the default screens right-arm poses (D = 4) with
    ``poses_clear``. Candidates are uniform in ``[lower, upper]`` (D,) from a private generator, so building the
    library never touches the global RNG stream the environment and evaluators rely on.
    """
    fk = fk or T1Kinematics()
    if clear_fn is None:

        def clear_fn(q: torch.Tensor) -> torch.Tensor:
            return poses_clear(fk, q)

    hub = hub.to(torch.float64).cpu()
    lower = lower.to(torch.float64).cpu()
    upper = upper.to(torch.float64).cpu()
    dim = hub.numel()
    if not bool(clear_fn(hub.unsqueeze(0))[0]):
        raise ValueError(f"Hub pose {hub.tolist()} is not clear of the body")
    generator = torch.Generator().manual_seed(int(seed))
    cand = lower + (upper - lower) * torch.rand((num_candidates, dim), generator=generator, dtype=torch.float64)
    fractions = torch.linspace(0.0, 1.0, path_steps + 1, dtype=torch.float64)
    path = hub + fractions.view(-1, 1, 1) * (cand - hub)  # (S, C, D)
    clear = clear_fn(path.reshape(-1, dim)).view(len(fractions), num_candidates).all(dim=0)
    keep = cand[clear]
    if len(keep) < num_poses:
        raise ValueError(f"Only {len(keep)} of {num_candidates} candidates are clear; need {num_poses}")
    return keep[:num_poses].to(torch.float32)


def min_jerk(s: torch.Tensor) -> torch.Tensor:
    """Minimum-jerk position profile on s in [0, 1]; peak speed is 1.875x the mean."""
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


MIN_JERK_PEAK: float = 1.875


class ArmSweep:
    """Per-environment hub <-> library joint target trajectories (min-jerk segments with holds)."""

    def __init__(
        self,
        library: torch.Tensor,
        hub: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        num_envs: int,
        device: torch.device | str,
        *,
        hold_s: Sequence[float] = (0.0, 0.4),
        hub_hold_s: Sequence[float] = (0.1, 0.8),
        move_s: Sequence[float] = (0.3, 0.8),
        swing_s: Sequence[float] = (0.10, 0.20),
        swing_prob: float = 0.4,
        hub_noise: float = 0.15,
        peak_speed: float = 20.0,
    ):
        if library.ndim != 2 or len(library) == 0:
            raise ValueError(f"library must be a non-empty (P, D) tensor, got {tuple(library.shape)}")
        dim = library.shape[1]
        for name, value in (("hub", hub), ("lower", lower), ("upper", upper)):
            if tuple(value.shape) != (dim,):
                raise ValueError(f"{name} must have shape ({dim},), got {tuple(value.shape)}")
        self.device = device
        self.library = library.to(device=device, dtype=torch.float32)
        self.hub = hub.to(device=device, dtype=torch.float32)
        self.lower = lower.to(device=device, dtype=torch.float32)
        self.upper = upper.to(device=device, dtype=torch.float32)
        self.hold_s = tuple(float(v) for v in hold_s)
        self.hub_hold_s = tuple(float(v) for v in hub_hold_s)
        self.move_s = tuple(float(v) for v in move_s)
        self.swing_s = tuple(float(v) for v in swing_s)
        self.swing_prob = float(swing_prob)
        self.hub_noise = float(hub_noise)
        self.peak_speed = float(peak_speed)
        n = num_envs
        self.q_from = self.hub.expand(n, dim).clone()
        self.q_to = self.hub.expand(n, dim).clone()
        self.t0 = torch.zeros(n, device=device)
        self.dur = torch.ones(n, device=device)
        self.seg_end = torch.zeros(n, device=device)
        self.to_hub = torch.ones(n, dtype=torch.bool, device=device)

    def _uniform(self, bounds: tuple[float, float], n: int) -> torch.Tensor:
        return bounds[0] + torch.rand(n, device=self.device) * (bounds[1] - bounds[0])

    def _hub_sample(self, n: int) -> torch.Tensor:
        noise = (torch.rand((n, self.hub.numel()), device=self.device) * 2.0 - 1.0) * self.hub_noise
        return torch.maximum(torch.minimum(self.hub + noise, self.upper), self.lower)

    def _speed_floor(self, q_from: torch.Tensor, q_to: torch.Tensor) -> torch.Tensor:
        return MIN_JERK_PEAK * (q_to - q_from).abs().amax(dim=-1) / self.peak_speed

    def reset(self, env_ids: torch.Tensor, q_now: torch.Tensor) -> None:
        """Start ``env_ids`` (episode clock 0) with a slow move from their current arm pose to the hub."""
        m = len(env_ids)
        if m == 0:
            return
        target = self._hub_sample(m)
        dur = torch.maximum(self._uniform(self.move_s, m), self._speed_floor(q_now, target))
        self.q_from[env_ids] = q_now.to(torch.float32)
        self.q_to[env_ids] = target
        self.t0[env_ids] = 0.0
        self.dur[env_ids] = dur
        self.seg_end[env_ids] = dur + self._uniform(self.hub_hold_s, m)
        self.to_hub[env_ids] = True

    def targets(self, clock: torch.Tensor) -> torch.Tensor:
        """Advance finished segments and return every environment's joint target (n, D) at ``clock``."""
        n = clock.shape[0]
        due = clock >= self.seg_end
        next_to_hub = ~self.to_hub
        library_pose = self.library[torch.randint(0, len(self.library), (n,), device=self.device)]
        new_to = torch.where(next_to_hub.unsqueeze(-1), self._hub_sample(n), library_pose)
        new_from = self.q_to
        swing = torch.rand(n, device=self.device) < self.swing_prob
        dur = torch.where(swing, self._uniform(self.swing_s, n), self._uniform(self.move_s, n))
        dur = torch.maximum(dur, self._speed_floor(new_from, new_to))
        hold = torch.where(next_to_hub, self._uniform(self.hub_hold_s, n), self._uniform(self.hold_s, n))

        due4 = due.unsqueeze(-1)
        self.q_from = torch.where(due4, new_from, self.q_from)
        self.q_to = torch.where(due4, new_to, self.q_to)
        self.t0 = torch.where(due, clock, self.t0)
        self.dur = torch.where(due, dur, self.dur)
        self.seg_end = torch.where(due, clock + dur + hold, self.seg_end)
        self.to_hub = torch.where(due, next_to_hub, self.to_hub)

        s = ((clock - self.t0) / self.dur.clamp_min(1e-6)).clamp(0.0, 1.0)
        return self.q_from + min_jerk(s).unsqueeze(-1) * (self.q_to - self.q_from)


def upper_body_sweep(
    joints: Sequence[str],
    hub: torch.Tensor,
    soft_lower: torch.Tensor,
    soft_upper: torch.Tensor,
    num_envs: int,
    device: torch.device | str,
    *,
    library_size: int = 512,
    num_candidates: int = 30000,
    seed: int = 7,
    fk: T1Kinematics | None = None,
) -> ArmSweep:
    """Left-arm and/or head sweep over ``joints`` (a ``UPPER_SWEEP_GROUPS`` value) around ``hub`` (D,).

    The timing matches the right-arm sweep's defaults. Left-arm paths are screened against the torso, head,
    right guard, legs and ground; the head needs no screening.
    """
    joints = tuple(joints)
    if joints not in UPPER_SWEEP_GROUPS.values():
        raise ValueError(f"joints must be one of {list(UPPER_SWEEP_GROUPS.values())}, got {joints}")
    fk = fk or T1Kinematics()
    box = torch.tensor([UPPER_SWEEP_BOX[name] for name in joints])
    lower = torch.maximum(box[:, 0], soft_lower.detach().float().cpu())
    upper = torch.minimum(box[:, 1], soft_upper.detach().float().cpu())
    hub = hub.detach().float().cpu()
    if torch.any(hub < lower) or torch.any(hub > upper):
        raise ValueError(f"Hub {hub.tolist()} lies outside the sweep box [{lower.tolist()}, {upper.tolist()}]")
    if joints[: len(LEFT_ARM_JOINTS)] == LEFT_ARM_JOINTS:

        def clear_fn(q: torch.Tensor) -> torch.Tensor:
            return left_arm_poses_clear(fk, q[:, : len(LEFT_ARM_JOINTS)])

    else:

        def clear_fn(q: torch.Tensor) -> torch.Tensor:
            return torch.ones(q.shape[0], dtype=torch.bool)

    library = build_pose_library(
        hub,
        lower,
        upper,
        num_poses=library_size,
        num_candidates=num_candidates,
        seed=seed,
        fk=fk,
        clear_fn=clear_fn,
    )
    return ArmSweep(library, hub, lower, upper, num_envs, device)
