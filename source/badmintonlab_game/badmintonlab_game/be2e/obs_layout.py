"""Fixed 217-dim Actor / 241-dim Critic / 76-dim High-Level observation layouts (plan_ac.md §3.2–3.3, §6.1).

Zero running-statistics (EmpiricalNormalization): every field uses a fixed physical
scale constant and clamps to [-OBS_CLIP, +OBS_CLIP], eliminating stage-transfer
distribution shock and normalizer drift.
"""

from __future__ import annotations

from collections import OrderedDict

import torch

from badmintonlab_game.skill.contract import NUM_JOINTS

J = NUM_JOINTS
OBS_CLIP: float = 5.0

ACTOR_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        # current proprioception (79)
        ("root_height", 1),
        ("gravity_b", 3),
        ("lin_vel_h", 3),
        ("ang_vel_b", 3),
        ("q_rel", J),
        ("qd", J),
        ("last_a_sent", J),
        # 2-frame short history at t-20ms, t-40ms (92)
        ("hist1_q_rel", J),
        ("hist1_a_sent", J),
        ("hist2_q_rel", J),
        ("hist2_a_sent", J),
        # measured racket state in H-frame, absolute racket velocity (9)
        ("racket_pos_h", 3),
        ("racket_vel_h", 3),
        ("racket_normal_h", 3),
        # net-wall awareness (3)
        ("net_dist_norm", 1),
        ("net_dir_h", 2),
        # live ball + 3-height 3.0s RK4 preview in H-frame (24, masked by ball_incoming)
        ("ball_pos_h", 3),
        ("ball_vel_h", 3),
        ("preview_p14_h", 3),
        ("preview_t14", 1),
        ("preview_p105_h", 3),
        ("preview_t105", 1),
        ("preview_v105_h", 3),
        ("preview_p075_h", 3),
        ("preview_t075", 1),
        ("preview_land_xy_h", 2),
        ("preview_t_land", 1),
        # minimal tactical command (10)
        ("home_pos_h", 2),
        ("home_heading_sc", 2),
        ("target_landing_h", 2),
        ("shot_arc", 1),
        ("ball_incoming", 1),
        ("is_serve", 1),
        ("req_stroke", 1),  # +1 forehand, -1 backhand, 0 unlatched / serve / no required side
    ]
)

CRITIC_EXTRA_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        ("true_lin_vel_h", 3),
        ("foot_contact", 2),
        ("foot_force", 2),
        ("racket_ang_vel_h", 3),
        ("actuator_delays", 5),  # all 5 groups: arms, waist, legs, feet, head
        ("stage_task_onehot", 4),  # [loco, serve, receive_single, multi_rally]
        ("shot_progress_priv", 5),  # [racket_ball_dist, has_contact, net_crossed, landed_in, recover_rem]
    ]
)

HL_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        ("self_hist", 14),  # 2 frames (20 ms step) x 7
        ("opp_hist", 14),  # 2 frames (20 ms step) x 7
        ("ball_hist", 30),  # 5 frames (20 ms step) x 6
        ("preview_court", 14),  # p105(3)+t105(1)+p075(3)+t075(1)+land_xy(2)+t_land(1)+3 flags
        ("semantics", 4),  # [ball_incoming, is_serve, opp_is_serve, ball_outgoing]
    ]
)

ACTOR_DIM: int = sum(ACTOR_FIELDS.values())
CRITIC_DIM: int = ACTOR_DIM + sum(CRITIC_EXTRA_FIELDS.values())
HL_DIM: int = sum(HL_FIELDS.values())
# 6D high-level tactical action: (target_x, target_y, shot_arc, home_x, home_y, intercept_logit)
HL_ACT_DIM: int = 6

assert ACTOR_DIM == 217, ACTOR_DIM
assert CRITIC_DIM == 241, CRITIC_DIM
assert HL_DIM == 76, HL_DIM


def _slices(fields: OrderedDict[str, int], start: int = 0) -> dict[str, slice]:
    out: dict[str, slice] = {}
    offset = start
    for name, width in fields.items():
        out[name] = slice(offset, offset + width)
        offset += width
    return out


ACTOR_SLICES = _slices(ACTOR_FIELDS)
CRITIC_SLICES = {**ACTOR_SLICES, **_slices(CRITIC_EXTRA_FIELDS, ACTOR_DIM)}
HL_SLICES = _slices(HL_FIELDS)

# Actor input fields that are identically 0 during Stage 1 locomotion; zeroing their
# first-layer weights on Stage 1 -> Stage 2 transfer eliminates untrained-weight shock.
STAGE2_NEW_ACTOR_FIELDS: tuple[str, ...] = (
    "ball_pos_h",
    "ball_vel_h",
    "preview_p14_h",
    "preview_t14",
    "preview_p105_h",
    "preview_t105",
    "preview_v105_h",
    "preview_p075_h",
    "preview_t075",
    "preview_land_xy_h",
    "preview_t_land",
    "target_landing_h",
    "shot_arc",
    "ball_incoming",
    "is_serve",
    "req_stroke",
)


# Live Isaac Lab / PhysX articulation order shared by training and the official action terms. This differs
# from T1Kinematics' URDF traversal order; actor outputs and q/qd/action observations all use this order.
OFFICIAL_T1_JOINT_NAMES: tuple[str, ...] = (
    "AAHead_yaw",
    "Left_Shoulder_Pitch",
    "Right_Shoulder_Pitch",
    "Waist",
    "Head_pitch",
    "Left_Shoulder_Roll",
    "Right_Shoulder_Roll",
    "Left_Hip_Pitch",
    "Right_Hip_Pitch",
    "Left_Elbow_Pitch",
    "Right_Elbow_Pitch",
    "Left_Hip_Roll",
    "Right_Hip_Roll",
    "Left_Elbow_Yaw",
    "Right_Elbow_Yaw",
    "Left_Hip_Yaw",
    "Right_Hip_Yaw",
    "Left_Knee_Pitch",
    "Right_Knee_Pitch",
    "Left_Ankle_Pitch",
    "Right_Ankle_Pitch",
    "Left_Ankle_Roll",
    "Right_Ankle_Roll",
)
assert len(OFFICIAL_T1_JOINT_NAMES) == J

# Actor fields with one column per joint (in OFFICIAL_T1_JOINT_NAMES order), and the measured racket state.
PER_JOINT_ACTOR_FIELDS: tuple[str, ...] = (
    "q_rel",
    "qd",
    "last_a_sent",
    "hist1_q_rel",
    "hist1_a_sent",
    "hist2_q_rel",
    "hist2_a_sent",
)
RACKET_ACTOR_FIELDS: tuple[str, ...] = ("racket_pos_h", "racket_vel_h", "racket_normal_h")

_HEAD = ("AAHead_yaw", "Head_pitch")
_LEFT_ARM = ("Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw")
_RIGHT_ARM = ("Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw")

ACTOR_SPLITS: dict[str, tuple[str, ...]] = {
    # Only the racket arm moves independently of the footwork. The 37 inputs the body branch loses are exactly
    # the ones the Stage 1.5 arm-blind probe pinned (doc/recipes/ready_v2/README.md).
    "right_arm": _RIGHT_ARM,
    # Upper/lower body with the waist on the leg side: in the URDF both hips hang off the Waist link, so the
    # Waist joint turns the whole lower body relative to the IMU trunk.
    "upper_body": _HEAD + _LEFT_ARM + _RIGHT_ARM,
    # Upper/lower body with the waist on the upper side (the V2 plan's original grouping).
    "upper_body_waist": _HEAD + ("Waist",) + _LEFT_ARM + _RIGHT_ARM,
}
"""Joint groups a split actor drives from its ``upper`` branch; every other joint belongs to the ``body`` branch."""


def actor_split_indices(split: str) -> tuple[list[int], list[int], list[int]]:
    """Return ``(body_obs_idx, body_act_idx, upper_act_idx)`` for ``split`` (sorted, in actor / joint order).

    The ``body`` branch drives every joint outside the split group and sees every actor input except the
    split joints' per-joint fields and the racket state. The ``upper`` branch drives the split group and
    sees all ``ACTOR_DIM`` inputs.
    """
    if split not in ACTOR_SPLITS:
        raise ValueError(f"Unknown actor split {split!r}; expected one of {sorted(ACTOR_SPLITS)}")
    upper_act = sorted(OFFICIAL_T1_JOINT_NAMES.index(name) for name in ACTOR_SPLITS[split])
    body_act = [j for j in range(J) if j not in upper_act]
    hidden: set[int] = set()
    for field in PER_JOINT_ACTOR_FIELDS:
        hidden.update(ACTOR_SLICES[field].start + j for j in upper_act)
    for field in RACKET_ACTOR_FIELDS:
        hidden.update(range(ACTOR_SLICES[field].start, ACTOR_SLICES[field].stop))
    body_obs = [c for c in range(ACTOR_DIM) if c not in hidden]
    return body_obs, body_act, upper_act


def pack_clamped(fields: OrderedDict[str, int], parts: dict[str, torch.Tensor]) -> torch.Tensor:
    missing = set(fields) - set(parts)
    extra = set(parts) - set(fields)
    if missing or extra:
        raise KeyError(f"obs parts mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    tensors: list[torch.Tensor] = []
    for name, width in fields.items():
        val = parts[name]
        if val.dim() == 1:
            val = val.unsqueeze(-1)
        if val.shape[-1] != width:
            raise ValueError(f"{name}: expected width {width}, got {tuple(val.shape)}")
        tensors.append(val)
    return torch.cat(tensors, dim=-1).clamp(-5.0, 5.0)


def _rotate2_with_cs(v: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.stack((c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]), dim=-1)


def _rotate3_with_cs(v: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.stack((c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]), dim=-1)


def build_actor_obs(
    root_pos_court: torch.Tensor,
    yaw: torch.Tensor,
    gravity_b: torch.Tensor,
    lin_vel_h: torch.Tensor,
    ang_vel_b: torch.Tensor,
    q_rel: torch.Tensor,
    qd: torch.Tensor,
    last_a_sent: torch.Tensor,
    hist1_q_rel: torch.Tensor,
    hist1_a_sent: torch.Tensor,
    hist2_q_rel: torch.Tensor,
    hist2_a_sent: torch.Tensor,
    racket_pos_h: torch.Tensor,
    racket_vel_h: torch.Tensor,
    racket_normal_h: torch.Tensor,
    ball_pos_court: torch.Tensor,
    ball_vel_court: torch.Tensor,
    preview: dict[str, torch.Tensor],
    home_pos_court: torch.Tensor,
    home_heading_err: torch.Tensor,
    target_landing_court: torch.Tensor,
    shot_arc: torch.Tensor,
    ball_incoming: torch.Tensor,
    is_serve: torch.Tensor,
    req_stroke: torch.Tensor,
) -> torch.Tensor:
    """Assemble and fixed-scale the 217-dim Actor observation (single cos/sin, TorchScript-friendly)."""
    inc = ball_incoming.float().unsqueeze(-1)
    srv = is_serve.float().unsqueeze(-1)

    # Precompute heading rotation once (replaces 8 redundant cos/sin calls in world_to_heading)
    c = torch.cos(yaw)
    s = torch.sin(yaw)

    # Net awareness: distance to x = 0 clipped to 3 m, plus +x court normal in H-frame (cos(-y), sin(-y)) = (c, -s)
    net_dist = (-root_pos_court[:, 0]).clamp(0.0, 3.0) / 3.0
    net_dir_h = torch.stack((c, -s), dim=-1)

    # Ball & preview transformed from court frame to robot-relative H-frame
    ball_pos_h = _rotate3_with_cs(ball_pos_court - root_pos_court, c, s)
    ball_vel_h = _rotate3_with_cs(ball_vel_court, c, s)
    p14_h = _rotate3_with_cs(preview["p14"] - root_pos_court, c, s)
    p105_h = _rotate3_with_cs(preview["p105"] - root_pos_court, c, s)
    v105_h = _rotate3_with_cs(preview["v105"], c, s)
    p075_h = _rotate3_with_cs(preview["p075"] - root_pos_court, c, s)
    land_xy_h = _rotate2_with_cs(preview["land_p"][:, :2] - root_pos_court[:, :2], c, s)

    home_pos_h = _rotate2_with_cs(home_pos_court - root_pos_court[:, :2], c, s)
    home_sc = torch.stack((torch.sin(home_heading_err), torch.cos(home_heading_err)), dim=-1)
    target_land_h = _rotate2_with_cs(target_landing_court - root_pos_court[:, :2], c, s)

    return torch.cat(
        (
            (root_pos_court[:, 2:3] - 0.65) / 0.30,
            gravity_b,
            lin_vel_h / 3.0,
            ang_vel_b / 3.0,
            q_rel,
            qd / 10.0,
            last_a_sent,
            hist1_q_rel,
            hist1_a_sent,
            hist2_q_rel,
            hist2_a_sent,
            racket_pos_h,
            racket_vel_h / 15.0,
            racket_normal_h,
            net_dist.unsqueeze(-1),
            net_dir_h,
            inc * (ball_pos_h / 4.0),
            inc * (ball_vel_h / 15.0),
            inc * (p14_h / 4.0),
            inc * (preview["t14"].unsqueeze(-1) / 3.0),
            inc * (p105_h / 4.0),
            inc * (preview["t105"].unsqueeze(-1) / 3.0),
            inc * (v105_h / 15.0),
            inc * (p075_h / 4.0),
            inc * (preview["t075"].unsqueeze(-1) / 3.0),
            inc * (land_xy_h / 4.0),
            inc * (preview["t_land"].unsqueeze(-1) / 3.0),
            home_pos_h / 3.0,
            home_sc,
            inc * (target_land_h / 6.0),
            inc * shot_arc.unsqueeze(-1),
            inc,
            srv,
            req_stroke.float().unsqueeze(-1),
        ),
        dim=-1,
    ).clamp(-5.0, 5.0)


def build_critic_obs(
    actor_obs: torch.Tensor,
    true_lin_vel_h: torch.Tensor,
    foot_contact: torch.Tensor,
    foot_force_norm: torch.Tensor,
    racket_ang_vel_h: torch.Tensor,
    actuator_delays_norm: torch.Tensor,
    stage_task_onehot: torch.Tensor,
    shot_progress_priv: torch.Tensor,
) -> torch.Tensor:
    extra = torch.cat(
        (
            true_lin_vel_h / 3.0,
            foot_contact,
            foot_force_norm,
            racket_ang_vel_h / 15.0,
            actuator_delays_norm,
            stage_task_onehot,
            shot_progress_priv,
        ),
        dim=-1,
    ).clamp(-5.0, 5.0)
    return torch.cat((actor_obs, extra), dim=-1)


def build_hl_obs(
    self_hist: torch.Tensor,
    opp_hist: torch.Tensor,
    ball_hist: torch.Tensor,
    preview: dict[str, torch.Tensor],
    ball_incoming: torch.Tensor,
    is_serve: torch.Tensor,
    opp_is_serve: torch.Tensor,
    ball_outgoing: torch.Tensor,
) -> torch.Tensor:
    """Assemble and fixed-scale the 76-dim stateless High-Level tactical observation."""
    p105 = preview["p105"]
    p075 = preview["p075"]
    land = preview["land_p"]
    preview_court = torch.cat(
        (
            p105[:, 0:1] / 6.7,
            p105[:, 1:2] / 2.6,
            p105[:, 2:3] / 4.0,
            preview["t105"].unsqueeze(-1) / 3.0,
            p075[:, 0:1] / 6.7,
            p075[:, 1:2] / 2.6,
            p075[:, 2:3] / 4.0,
            preview["t075"].unsqueeze(-1) / 3.0,
            land[:, 0:1] / 6.7,
            land[:, 1:2] / 2.6,
            preview["t_land"].unsqueeze(-1) / 3.0,
            preview["land_in_my"].float().unsqueeze(-1),
            preview["land_in_opp"].float().unsqueeze(-1),
            preview["net_clear"].float().unsqueeze(-1),
        ),
        dim=-1,
    )
    semantics = torch.stack(
        (ball_incoming.float(), is_serve.float(), opp_is_serve.float(), ball_outgoing.float()), dim=-1
    )
    return torch.cat((self_hist, opp_hist, ball_hist, preview_court, semantics), dim=-1).clamp(-5.0, 5.0)


class ProprioHistory:
    """Two-step proprioception ring buffer ``(t-1, t-2)`` of ``(q_rel, a_sent)``.

    On reset, both slots fill with the reset pose and zero action so step 0 has a valid history.
    """

    def __init__(self, num_envs: int, device: torch.device | str):
        self.q = torch.zeros((2, num_envs, J), device=device)
        self.a = torch.zeros((2, num_envs, J), device=device)

    def reset(self, env_ids: torch.Tensor, q_rel: torch.Tensor, a_sent: torch.Tensor) -> None:
        self.q[0, env_ids] = q_rel
        self.q[1, env_ids] = q_rel
        self.a[0, env_ids] = a_sent
        self.a[1, env_ids] = a_sent

    def push(self, q_rel: torch.Tensor, a_sent: torch.Tensor) -> None:
        self.q[1].copy_(self.q[0])
        self.q[0].copy_(q_rel)
        self.a[1].copy_(self.a[0])
        self.a[0].copy_(a_sent)

    def fields(self) -> dict[str, torch.Tensor]:
        return {
            "hist1_q_rel": self.q[0],
            "hist1_a_sent": self.a[0],
            "hist2_q_rel": self.q[1],
            "hist2_a_sent": self.a[1],
        }
