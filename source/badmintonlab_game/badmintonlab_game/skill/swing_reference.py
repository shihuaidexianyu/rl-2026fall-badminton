"""Stage 1B analytic swing reference q_ref(t): four FK-checked keyframes, no external data.

TODO Stage 1B Step 1:
  * t_hit from the official 2.2 m static release falling to z_hit (0.90-1.00 m, below the
    1.15 m serve line) under the official drag model;
  * keyframes ready (t=0), backswing (0.5 t_hit), impact (t_hit), follow (t_hit+0.15 s),
    ready again (t_hit+0.55 s), joined by piecewise-cosine interpolation every 20 ms;
  * the impact pose is solved by FK so the sweet spot sits under the falling ball at
    z_hit with the face normal pointing along the desired racket impulse, inside joint
    limits and clear of the body.

q_ref(t) is a reward-side reference only and must never be an actor observation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

from .kinematics import T1Kinematics

RELEASE_HEIGHT = 2.2
SHUTTLE_MASS = 0.00519
SHUTTLE_DRAG_K = 0.00110
GRAVITY = 9.81
POLICY_DT = 0.02
V_TARGET = (6.3687, 0.0, 4.8415)
"""Desired outgoing shuttle velocity in the canonical court frame (TODO Stage 1B)."""

DEFAULT_POSE = {
    ".*_Shoulder_Pitch": 0.2,
    "Left_Shoulder_Roll": -1.3,
    "Right_Shoulder_Roll": 1.3,
    "Left_Elbow_Yaw": -0.5,
    "Right_Elbow_Yaw": 0.5,
    ".*_Hip_Pitch": -0.2,
    ".*_Knee_Pitch": 0.4,
    ".*_Ankle_Pitch": -0.2,
}
SWING_JOINTS = ("Waist", "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw")
BACKSWING_WAIST_TURN = 0.4
"""Waist angle of the backswing relative to the impact (rad, upper body turned back)."""
LIMIT_MARGIN = 0.10
"""Keyframes stay this far (rad) inside the URDF limits."""


def fall_time(z_hit: float, z0: float = RELEASE_HEIGHT, dt: float = 1e-4) -> tuple[float, float]:
    """Time and downward speed when a static release from ``z0`` reaches ``z_hit`` (quadratic drag)."""
    z, v, t = z0, 0.0, 0.0
    k = SHUTTLE_DRAG_K / SHUTTLE_MASS
    while z > z_hit:
        a = -GRAVITY + k * v * v  # v <= 0, drag opposes it
        v += a * dt
        z += v * dt
        t += dt
    return t, -v


def default_q(fk: T1Kinematics) -> dict[str, float]:
    out = {}
    for name in fk.revolute:
        out[name] = 0.0
        for pattern, value in DEFAULT_POSE.items():
            if re.fullmatch(pattern, name):
                out[name] = value
    return out


def _batch(q: dict[str, float], override: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    out = {name: torch.tensor([value], dtype=torch.float64) for name, value in q.items()}
    if override:
        out.update(override)
    return out


WAIST_ORIGIN = (0.0625, 0.0, -0.1155)
"""Waist joint origin in the Trunk frame (z axis).  The root link is Trunk, so with the feet
planted a waist angle w turns the upper body about this axis by -w."""


def upper_body_racket(fk: T1Kinematics, q: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Racket in the leg-fixed (pelvis-aligned) frame: trunk-frame FK turned by -Waist about the waist axis."""
    racket = fk.racket(q)
    w = -q.get("Waist", torch.zeros(1, dtype=torch.float64))
    c, s = torch.cos(w), torch.sin(w)
    centre = torch.tensor(WAIST_ORIGIN, dtype=torch.float64)

    def turn(v, point):
        v = v - centre if point else v
        x, y = v[:, 0], v[:, 1]
        out = torch.stack((c * x - s * y, s * x + c * y, v[:, 2]), dim=-1)
        return out + centre if point else out

    return {key: turn(value, key in ("sweet", "tip", "grip")) for key, value in racket.items()}


def body_clearance(fk: T1Kinematics, q: dict[str, torch.Tensor]) -> torch.Tensor:
    """Min distance from the racket shaft/head to crude spheres on trunk, head, right hip and shank."""
    rot, grip = fk.link_pose("racket_link", q)
    axis = rot[:, :, 2]
    points = torch.stack([grip + axis * s for s in (0.30, 0.42, 0.52, 0.62)], dim=1)
    body = [(torch.tensor([[0.06, 0.0, 0.12]], dtype=torch.float64), 0.16)]
    for link, radius in (("H2", 0.12), ("Hip_Pitch_Right", 0.08), ("Shank_Right", 0.07)):
        body.append((fk.link_pose(link, q)[1], radius))
    dists = [((points - p.unsqueeze(1)).norm(dim=-1) - radius).amin(dim=1) for p, radius in body]
    return torch.stack(dists, dim=-1).amin(dim=-1)


def solve_pose(
    fk: T1Kinematics,
    base: dict[str, float],
    sweet_target: torch.Tensor,
    normal_target: torch.Tensor | None,
    joints: tuple[str, ...] = SWING_JOINTS,
    starts: int = 96,
    iters: int = 400,
    lr: float = 0.05,
    normal_weight: float = 4.0,
    clearance: float = 0.05,
    face_sign: float | None = None,
    seed: int = 0,
    position_axes: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_forward: float | None = None,
    regularize: float = 0.02,
    waist_limit: float = 0.8,
) -> tuple[dict[str, float], float, float]:
    """Batched multi-start FK solve of the swing joints in the leg-fixed frame.

    Returns (pose, position error m, signed normal alignment).  With ``face_sign=None`` either
    racket face may be used and the better one is reported via the alignment sign.
    """
    gen = torch.Generator().manual_seed(seed)
    lo = torch.tensor([fk.joints[j].lower + LIMIT_MARGIN for j in joints], dtype=torch.float64)
    hi = torch.tensor([fk.joints[j].upper - LIMIT_MARGIN for j in joints], dtype=torch.float64)
    if "Waist" in joints:
        w = joints.index("Waist")
        lo[w], hi[w] = max(lo[w], -waist_limit), min(hi[w], waist_limit)
    x0 = torch.tensor([base[j] for j in joints], dtype=torch.float64)
    mask = torch.tensor(position_axes, dtype=torch.float64)
    init = lo + (hi - lo) * torch.rand((starts, len(joints)), generator=gen, dtype=torch.float64)
    init[0] = x0.clamp(lo, hi)
    x = init.clone().requires_grad_(True)
    fixed = {name: torch.full((starts,), value, dtype=torch.float64) for name, value in base.items()}
    opt = torch.optim.Adam([x], lr=lr)

    def evaluate(xv):
        q = dict(fixed)
        q.update({j: xv[:, i] for i, j in enumerate(joints)})
        racket = upper_body_racket(fk, q)
        pos_err = ((racket["sweet"] - sweet_target) * mask).norm(dim=-1)
        if min_forward is not None:
            pos_err = pos_err + (min_forward - racket["sweet"][:, 0]).clamp_min(0)
        if normal_target is None:
            align = torch.ones(starts, dtype=torch.float64)
        else:
            cos = (racket["normal"] * normal_target).sum(-1)
            align = cos.abs() if face_sign is None else cos * face_sign
        return q, pos_err, align, (racket["normal"] * (normal_target if normal_target is not None else 0)).sum(-1)

    for _ in range(iters):
        q, pos_err, align, _ = evaluate(x)
        loss = 100 * pos_err.square() + normal_weight * (1 - align)
        loss = loss + 100 * ((x - hi).clamp_min(0).square().sum(-1) + (lo - x).clamp_min(0).square().sum(-1))
        loss = loss + 50 * (clearance - body_clearance(fk, q)).clamp_min(0).square()
        loss = loss + regularize * (x - x0).square().sum(-1)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    with torch.no_grad():
        x.copy_(torch.minimum(torch.maximum(x, lo), hi))
        q, pos_err, align, signed = evaluate(x)
        score = (
            100 * pos_err.square()
            + normal_weight * (1 - align)
            + 50 * (clearance - body_clearance(fk, q)).clamp_min(0).square()
            + regularize * (x - x0).square().sum(-1)
        )
        best = int(score.argmin())
    out = dict(base)
    out.update({j: float(x[best, i]) for i, j in enumerate(joints)})
    return out, float(pos_err[best]), float(signed[best])


@dataclass
class ImpactSolution:
    q: dict[str, float]
    sweet: tuple[float, float, float]
    """Sweet spot in the leg-fixed frame (origin at Trunk with zero waist), metres."""
    normal: tuple[float, float, float]
    """Face normal (racket x axis times ``face_sign``) in the same frame."""
    face_sign: float
    normal_alignment: float
    position_error: float
    min_body_clearance: float
    trunk_height: float


@dataclass
class SwingReference:
    z_hit: float
    t_hit: float
    v_in: float
    times: tuple[float, ...]
    keyframes: tuple[dict[str, float], ...]
    impact: ImpactSolution
    stance_offset_xy: tuple[float, float]
    """Root position relative to the ball drop point so the impact sweet spot is under the ball."""

    def joint_table(self, joint_names: list[str]) -> torch.Tensor:
        return torch.tensor([[frame[j] for j in joint_names] for frame in self.keyframes], dtype=torch.float32)

    def sample(self, t: torch.Tensor, joint_names: list[str]) -> torch.Tensor:
        """q_ref(t) with piecewise-cosine interpolation; holds the last frame after the end."""
        table = self.joint_table(joint_names).to(t.device)
        times = torch.tensor(self.times, dtype=torch.float32, device=t.device)
        t = t.clamp(0.0, float(times[-1]))
        seg = torch.searchsorted(times, t, right=True).clamp(1, len(times) - 1)
        t0, t1 = times[seg - 1], times[seg]
        s = ((t - t0) / (t1 - t0).clamp_min(1e-6)).clamp(0, 1)
        w = (0.5 - 0.5 * torch.cos(math.pi * s)).unsqueeze(-1)
        return table[seg - 1] * (1 - w) + table[seg] * w


def build_reference(z_hit: float = 0.95, fk: T1Kinematics | None = None) -> SwingReference:
    fk = fk or T1Kinematics()
    if not 0.90 <= z_hit <= 1.00:
        raise ValueError("TODO Stage 1B: z_hit must be 0.90-1.00 m (strictly below the 1.15 m serve line)")
    t_hit, v_in = fall_time(z_hit)
    ready = default_q(fk)
    trunk_h = float(fk.standing_height(_batch(ready)))

    # desired racket impulse: v_out - v_in (canonical frame, +x toward the net)
    dv = torch.tensor(V_TARGET, dtype=torch.float64) - torch.tensor((0.0, 0.0, -v_in), dtype=torch.float64)
    normal = dv / dv.norm()
    # Only the impact height and face matter: the stance offset puts the robot under the ball.
    height = torch.tensor((0.0, 0.0, z_hit - trunk_h), dtype=torch.float64)
    q_impact, err, signed = solve_pose(
        fk, ready, height, normal, position_axes=(0.0, 0.0, 1.0), min_forward=0.25, normal_weight=8.0
    )
    face = 1.0 if signed >= 0 else -1.0
    sweet_impact = upper_body_racket(fk, _batch(q_impact))["sweet"][0].detach()
    # backswing: racket drawn back against the impulse and lowered, face kept toward the ball
    # (waist turned 0.4 rad back from the impact, TODO: turn the waist and draw the shoulder back)
    sweet_back = sweet_impact - 0.35 * normal - torch.tensor((0.0, 0.0, 0.10), dtype=torch.float64)
    back_base = dict(q_impact, Waist=q_impact["Waist"] + BACKSWING_WAIST_TURN)
    arm = tuple(j for j in SWING_JOINTS if j != "Waist")
    q_back, _, _ = solve_pose(fk, back_base, sweet_back, normal, joints=arm, normal_weight=1.0, face_sign=face)
    # follow-through: continue along the impulse
    sweet_follow = sweet_impact + 0.25 * normal
    q_follow, _, _ = solve_pose(fk, q_impact, sweet_follow, None)

    qi = _batch(q_impact)
    racket = upper_body_racket(fk, qi)
    impact = ImpactSolution(
        q=q_impact,
        sweet=tuple(racket["sweet"][0].tolist()),
        normal=tuple((face * racket["normal"][0]).tolist()),
        face_sign=face,
        normal_alignment=abs(signed),
        position_error=err,
        min_body_clearance=float(body_clearance(fk, qi)),
        trunk_height=trunk_h,
    )
    times = (0.0, 0.5 * t_hit, t_hit, t_hit + 0.15, t_hit + 0.55)
    keyframes = (ready, q_back, q_impact, q_follow, ready)
    return SwingReference(z_hit, t_hit, v_in, times, keyframes, impact, (-impact.sweet[0], -impact.sweet[1]))


def check_reference(ref: SwingReference, fk: T1Kinematics | None = None, pos_tol: float = 0.03) -> dict:
    """FK checks required by the TODO: sweet spot at z_hit, face toward +x/up, limits, body clearance."""
    fk = fk or T1Kinematics()
    sweet_z = ref.impact.sweet[2] + ref.impact.trunk_height
    limits_ok = all(
        fk.joints[j].lower - 1e-6 <= frame[j] <= fk.joints[j].upper + 1e-6 for frame in ref.keyframes for j in frame
    )
    clearances = [float(body_clearance(fk, _batch(frame))) for frame in ref.keyframes]
    normal = ref.impact.normal
    return {
        "z_hit": ref.z_hit,
        "t_hit": ref.t_hit,
        "v_in": ref.v_in,
        "sweet_z": sweet_z,
        "sweet_z_ok": abs(sweet_z - ref.z_hit) <= pos_tol,
        "below_serve_line": sweet_z < 1.15,
        "normal_toward_net_and_up": normal[0] > 0.2 and normal[2] > 0.2,
        "normal_alignment": ref.impact.normal_alignment,
        "within_limits": limits_ok,
        "min_clearance_m": min(clearances),
        "clear_of_body": min(clearances) > 0.0,
        "passed": abs(sweet_z - ref.z_hit) <= pos_tol
        and sweet_z < 1.15
        and normal[0] > 0.2
        and normal[2] > 0.2
        and limits_ok
        and min(clearances) > 0.0,
    }


def save_reference(ref: SwingReference, path: str, joint_names: list[str] | None = None) -> dict:
    """Freeze the reference (keyframes, times, stance offset, checks) to JSON."""
    import json

    report = {
        "z_hit": ref.z_hit,
        "t_hit": ref.t_hit,
        "v_in": ref.v_in,
        "times": list(ref.times),
        "keyframes": [dict(frame) for frame in ref.keyframes],
        "stance_offset_xy": list(ref.stance_offset_xy),
        "face_sign": ref.impact.face_sign,
        "impact_sweet": list(ref.impact.sweet),
        "impact_normal": list(ref.impact.normal),
        "check": check_reference(ref),
    }
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    return report


def load_reference(path: str) -> SwingReference:
    import json

    data = json.load(open(path))
    impact = ImpactSolution(
        q=data["keyframes"][2],
        sweet=tuple(data["impact_sweet"]),
        normal=tuple(data["impact_normal"]),
        face_sign=data["face_sign"],
        normal_alignment=data["check"]["normal_alignment"],
        position_error=0.0,
        min_body_clearance=data["check"]["min_clearance_m"],
        trunk_height=data["check"]["sweet_z"] - data["impact_sweet"][2],
    )
    return SwingReference(
        data["z_hit"],
        data["t_hit"],
        data["v_in"],
        tuple(data["times"]),
        tuple(data["keyframes"]),
        impact,
        tuple(data["stance_offset_xy"]),
    )
