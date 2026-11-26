"""Clean fixed-scale Stage 2A actor/critic observations and dual-condition ready-stance gate."""

from __future__ import annotations

from collections import OrderedDict

import torch

from badmintonlab_game.be2e.obs_layout import pack_clamped
from badmintonlab_game.skill.contract import NUM_JOINTS, world_to_heading, wrap_to_pi

from .ready_anchor import NUM_LEG_JOINTS, NUM_UPPER_JOINTS, READY_ROOT_Z

STAGE2A_ACTOR_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        ("root_height", 1),
        ("gravity_b", 3),
        ("pelvis_lin_vel_p", 3),
        ("ang_vel_b", 3),
        ("q_rel_ready", NUM_JOINTS),
        ("qd", NUM_JOINTS),
        ("last_a_leg", NUM_LEG_JOINTS),
        ("hist1_q_leg", NUM_LEG_JOINTS),
        ("hist1_a_leg", NUM_LEG_JOINTS),
        ("hist2_q_leg", NUM_LEG_JOINTS),
        ("hist2_a_leg", NUM_LEG_JOINTS),
        ("hist3_q_leg", NUM_LEG_JOINTS),
        ("hist3_a_leg", NUM_LEG_JOINTS),
        ("left_foot_pos_p", 3),
        ("right_foot_pos_p", 3),
        ("left_foot_vel_p", 3),
        ("right_foot_vel_p", 3),
        ("cmd_pos_p", 2),
        ("cmd_dist", 1),
        ("cmd_yaw_sc", 2),
        ("cmd_h", 1),
        ("i_non_strike", 1),
        ("g_ready", 1),
    ]
)

STAGE2A_CRITIC_EXTRA_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        ("foot_contact", 2),
        ("foot_force_bw", 2),
        ("foot_slip_speed", 2),
        ("actuator_delays", 5),
        ("upper_cmd_delta", NUM_UPPER_JOINTS),
        ("disturb_state", 4),
    ]
)

STAGE2A_ACTOR_DIM: int = sum(STAGE2A_ACTOR_FIELDS.values())
STAGE2A_CRITIC_DIM: int = STAGE2A_ACTOR_DIM + sum(STAGE2A_CRITIC_EXTRA_FIELDS.values())

assert STAGE2A_ACTOR_DIM == 160, STAGE2A_ACTOR_DIM
assert STAGE2A_CRITIC_DIM == 184, STAGE2A_CRITIC_DIM


def _slices(fields: OrderedDict[str, int], start: int = 0) -> dict[str, slice]:
    out: dict[str, slice] = {}
    offset = start
    for name, width in fields.items():
        out[name] = slice(offset, offset + width)
        offset += width
    return out


STAGE2A_ACTOR_SLICES = _slices(STAGE2A_ACTOR_FIELDS)
STAGE2A_CRITIC_SLICES = {**STAGE2A_ACTOR_SLICES, **_slices(STAGE2A_CRITIC_EXTRA_FIELDS, STAGE2A_ACTOR_DIM)}


def compute_ready_gate(
    i_non_strike: torch.Tensor,
    pos_err: torch.Tensor,
    yaw_err: torch.Tensor,
    *,
    speed: torch.Tensor | None = None,
    sigma_pos: float = 0.25,
    sigma_yaw: float = 0.25,
    sigma_speed: float = 0.55,
) -> torch.Tensor:
    """Smooth ready-stance funnel gated by position, yaw, and (optionally) low horizontal speed."""
    pos_kern = torch.exp(-(pos_err / sigma_pos).square())
    yaw_kern = torch.exp(-(yaw_err / sigma_yaw).square())
    gate = i_non_strike.to(dtype=pos_err.dtype) * pos_kern * yaw_kern
    if speed is not None:
        gate = gate * torch.exp(-(speed / sigma_speed).square())
    return gate


class LegHistoryBuffer:
    """Three-frame 50 Hz ring buffer (``t-20 ms, t-40 ms, t-60 ms``) for 12-DoF leg state and actions."""

    def __init__(self, num_envs: int, device: torch.device | str) -> None:
        self.q = torch.zeros((3, num_envs, NUM_LEG_JOINTS), device=device, dtype=torch.float32)
        self.a = torch.zeros((3, num_envs, NUM_LEG_JOINTS), device=device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor, init_q_leg_rel: torch.Tensor, init_a_leg: torch.Tensor | None = None) -> None:
        if len(env_ids) == 0:
            return
        self.q[:, env_ids] = init_q_leg_rel.unsqueeze(0)
        if init_a_leg is None:
            self.a[:, env_ids] = 0.0
        else:
            self.a[:, env_ids] = init_a_leg.unsqueeze(0)

    def push(self, q_leg_rel: torch.Tensor, a_leg: torch.Tensor) -> None:
        self.q[2].copy_(self.q[1])
        self.q[1].copy_(self.q[0])
        self.q[0].copy_(q_leg_rel)
        self.a[2].copy_(self.a[1])
        self.a[1].copy_(self.a[0])
        self.a[0].copy_(a_leg)


def build_stage2a_actor_obs(
    *,
    root_z_local: torch.Tensor,
    gravity_b: torch.Tensor,
    pelvis_lin_vel_w: torch.Tensor,
    pelvis_yaw: torch.Tensor,
    ang_vel_b: torch.Tensor,
    q_rel_ready: torch.Tensor,
    qd: torch.Tensor,
    last_a_leg: torch.Tensor,
    hist1_q_leg: torch.Tensor,
    hist1_a_leg: torch.Tensor,
    hist2_q_leg: torch.Tensor,
    hist2_a_leg: torch.Tensor,
    hist3_q_leg: torch.Tensor,
    hist3_a_leg: torch.Tensor,
    pelvis_pos_w: torch.Tensor,
    left_foot_pos_w: torch.Tensor,
    right_foot_pos_w: torch.Tensor,
    left_foot_z_local: torch.Tensor,
    right_foot_z_local: torch.Tensor,
    left_foot_vel_w: torch.Tensor,
    right_foot_vel_w: torch.Tensor,
    target_xy_local: torch.Tensor,
    pelvis_xy_local: torch.Tensor,
    target_pelvis_yaw: torch.Tensor,
    target_h: torch.Tensor,
    i_non_strike: torch.Tensor,
    g_ready: torch.Tensor,
) -> torch.Tensor:
    """Assemble the 160-dim Stage 2A actor observation strictly anchored on the pelvis heading frame ``P``."""
    pelvis_vel_p = world_to_heading(pelvis_lin_vel_w, pelvis_yaw)
    l_rel_xy_p = world_to_heading((left_foot_pos_w - pelvis_pos_w)[:, :2], pelvis_yaw)
    r_rel_xy_p = world_to_heading((right_foot_pos_w - pelvis_pos_w)[:, :2], pelvis_yaw)
    l_pos_p = torch.cat((l_rel_xy_p, left_foot_z_local.unsqueeze(-1)), dim=-1)
    r_pos_p = torch.cat((r_rel_xy_p, right_foot_z_local.unsqueeze(-1)), dim=-1)
    l_vel_p = world_to_heading(left_foot_vel_w, pelvis_yaw)
    r_vel_p = world_to_heading(right_foot_vel_w, pelvis_yaw)

    delta_xy = target_xy_local - pelvis_xy_local
    dist = delta_xy.norm(dim=-1)
    cmd_pos_p = world_to_heading(delta_xy, pelvis_yaw).clamp(-4.0, 4.0)
    d_yaw = wrap_to_pi(target_pelvis_yaw - pelvis_yaw)

    return pack_clamped(
        STAGE2A_ACTOR_FIELDS,
        {
            "root_height": (root_z_local - READY_ROOT_Z) / 0.20,
            "gravity_b": gravity_b,
            "pelvis_lin_vel_p": pelvis_vel_p / 3.0,
            "ang_vel_b": ang_vel_b / 4.0,
            "q_rel_ready": q_rel_ready,
            "qd": qd / 10.0,
            "last_a_leg": last_a_leg / 2.0,
            "hist1_q_leg": hist1_q_leg,
            "hist1_a_leg": hist1_a_leg / 2.0,
            "hist2_q_leg": hist2_q_leg,
            "hist2_a_leg": hist2_a_leg / 2.0,
            "hist3_q_leg": hist3_q_leg,
            "hist3_a_leg": hist3_a_leg / 2.0,
            "left_foot_pos_p": l_pos_p / 0.5,
            "right_foot_pos_p": r_pos_p / 0.5,
            "left_foot_vel_p": l_vel_p / 3.0,
            "right_foot_vel_p": r_vel_p / 3.0,
            "cmd_pos_p": cmd_pos_p / 2.0,
            "cmd_dist": dist.clamp(max=5.0) / 2.0,
            "cmd_yaw_sc": torch.stack((torch.cos(d_yaw), torch.sin(d_yaw)), dim=-1),
            "cmd_h": (target_h - READY_ROOT_Z) / 0.15,
            "i_non_strike": i_non_strike.float(),
            "g_ready": g_ready.float(),
        },
    )


def build_stage2a_critic_obs(
    *,
    actor_obs: torch.Tensor,
    foot_contact: torch.Tensor,
    foot_force_bw: torch.Tensor,
    foot_slip_speed: torch.Tensor,
    actuator_delays_norm: torch.Tensor,
    upper_cmd_delta: torch.Tensor,
    disturb_state: torch.Tensor,
) -> torch.Tensor:
    """Assemble the 184-dim asymmetric Critic observation (includes privileged contact & delay state)."""
    extra = pack_clamped(
        STAGE2A_CRITIC_EXTRA_FIELDS,
        {
            "foot_contact": foot_contact,
            "foot_force_bw": foot_force_bw,
            "foot_slip_speed": foot_slip_speed / 2.0,
            "actuator_delays": actuator_delays_norm,
            "upper_cmd_delta": upper_cmd_delta / 2.0,
            "disturb_state": disturb_state,
        },
    )
    return torch.cat((actor_obs, extra), dim=-1)
