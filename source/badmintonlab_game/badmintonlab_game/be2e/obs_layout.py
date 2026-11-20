"""Fixed 216-dim Actor / 240-dim Critic / 76-dim High-Level observation layouts (plan_ac.md §3.2–3.3, §6.1).

Zero running-statistics (EmpiricalNormalization): every field uses a fixed physical
scale constant and clamps to [-OBS_CLIP, +OBS_CLIP], eliminating stage-transfer
distribution shock and normalizer drift.
"""

from __future__ import annotations

from collections import OrderedDict

import torch

from badmintonlab_game.skill.contract import NUM_JOINTS, world_to_heading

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
        # minimal tactical command (9)
        ("home_pos_h", 2),
        ("home_heading_sc", 2),
        ("target_landing_h", 2),
        ("shot_arc", 1),
        ("ball_incoming", 1),
        ("is_serve", 1),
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
HL_ACT_DIM: int = 5

assert ACTOR_DIM == 216, ACTOR_DIM
assert CRITIC_DIM == 240, CRITIC_DIM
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
    return torch.cat(tensors, dim=-1).clamp(-OBS_CLIP, OBS_CLIP)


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
) -> torch.Tensor:
    """Assemble and fixed-scale the 216-dim Actor observation (TorchScript-friendly math)."""
    inc = ball_incoming.float().unsqueeze(-1)
    srv = is_serve.float().unsqueeze(-1)

    # Net awareness: distance to x = 0 clipped to 3 m, plus +x court normal in H-frame
    net_dist = (-root_pos_court[:, 0]).clamp(0.0, 3.0) / 3.0
    net_dir_h = torch.stack((torch.cos(-yaw), torch.sin(-yaw)), dim=-1)

    # Ball & preview transformed from court frame to robot-relative H-frame
    ball_pos_h = world_to_heading(ball_pos_court - root_pos_court, yaw)
    ball_vel_h = world_to_heading(ball_vel_court, yaw)
    p14_h = world_to_heading(preview["p14"] - root_pos_court, yaw)
    p105_h = world_to_heading(preview["p105"] - root_pos_court, yaw)
    v105_h = world_to_heading(preview["v105"], yaw)
    p075_h = world_to_heading(preview["p075"] - root_pos_court, yaw)
    land_xy_h = world_to_heading(preview["land_p"][:, :2] - root_pos_court[:, :2], yaw)

    home_pos_h = world_to_heading(home_pos_court - root_pos_court[:, :2], yaw)
    home_sc = torch.stack((torch.sin(home_heading_err), torch.cos(home_heading_err)), dim=-1)
    target_land_h = world_to_heading(target_landing_court - root_pos_court[:, :2], yaw)

    parts = {
        "root_height": (root_pos_court[:, 2:3] - 0.65) / 0.30,
        "gravity_b": gravity_b,
        "lin_vel_h": lin_vel_h / 3.0,
        "ang_vel_b": ang_vel_b / 3.0,
        "q_rel": q_rel,
        "qd": qd / 10.0,
        "last_a_sent": last_a_sent,
        "hist1_q_rel": hist1_q_rel,
        "hist1_a_sent": hist1_a_sent,
        "hist2_q_rel": hist2_q_rel,
        "hist2_a_sent": hist2_a_sent,
        "racket_pos_h": racket_pos_h,
        "racket_vel_h": racket_vel_h / 15.0,
        "racket_normal_h": racket_normal_h,
        "net_dist_norm": net_dist.unsqueeze(-1),
        "net_dir_h": net_dir_h,
        "ball_pos_h": inc * (ball_pos_h / 4.0),
        "ball_vel_h": inc * (ball_vel_h / 15.0),
        "preview_p14_h": inc * (p14_h / 4.0),
        "preview_t14": inc * (preview["t14"].unsqueeze(-1) / 3.0),
        "preview_p105_h": inc * (p105_h / 4.0),
        "preview_t105": inc * (preview["t105"].unsqueeze(-1) / 3.0),
        "preview_v105_h": inc * (v105_h / 15.0),
        "preview_p075_h": inc * (p075_h / 4.0),
        "preview_t075": inc * (preview["t075"].unsqueeze(-1) / 3.0),
        "preview_land_xy_h": inc * (land_xy_h / 4.0),
        "preview_t_land": inc * (preview["t_land"].unsqueeze(-1) / 3.0),
        "home_pos_h": home_pos_h / 3.0,
        "home_heading_sc": home_sc,
        "target_landing_h": inc * (target_land_h / 6.0),
        "shot_arc": inc * shot_arc.unsqueeze(-1),
        "ball_incoming": inc,
        "is_serve": srv,
    }
    return pack_clamped(ACTOR_FIELDS, parts)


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
    extra = pack_clamped(
        CRITIC_EXTRA_FIELDS,
        {
            "true_lin_vel_h": true_lin_vel_h / 3.0,
            "foot_contact": foot_contact,
            "foot_force": foot_force_norm,
            "racket_ang_vel_h": racket_ang_vel_h / 15.0,
            "actuator_delays": actuator_delays_norm,
            "stage_task_onehot": stage_task_onehot,
            "shot_progress_priv": shot_progress_priv,
        },
    )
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
    return pack_clamped(
        HL_FIELDS,
        {
            "self_hist": self_hist,
            "opp_hist": opp_hist,
            "ball_hist": ball_hist,
            "preview_court": preview_court,
            "semantics": semantics,
        },
    )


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
