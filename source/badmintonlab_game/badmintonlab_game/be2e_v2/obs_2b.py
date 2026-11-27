"""Clean fixed-scale Stage 2B upper-body + 4D lower-offset observations, action decoder, and history buffer.

Zero Isaac Sim imports so all observation shapes, 4D offset decoding, and std profiles are unit-testable on CPU.
"""

from __future__ import annotations

from collections import OrderedDict

import torch

from badmintonlab_game.be2e.obs_layout import pack_clamped
from badmintonlab_game.skill.contract import NUM_JOINTS, world_to_heading

from .ready_anchor import NUM_LEG_JOINTS, NUM_UPPER_JOINTS, READY_ROOT_Z, UPPER_JOINT_NAMES

NUM_OFFSET_DIMS: int = 4  # (delta_x_court, delta_y_court, delta_yaw, h_offset)
STAGE2B_ACTION_DIM: int = NUM_UPPER_JOINTS + NUM_OFFSET_DIMS  # 9 upper + 4 lower-body offsets = 13
STAGE2C_ACTION_DIM: int = STAGE2B_ACTION_DIM + NUM_LEG_JOINTS  # 9 upper + 4 offsets + 12 leg residuals = 25
DEFAULT_UPPER_RESIDUAL_SCALE: float = 0.25  # bounded upper residual (~±12 deg per arm/waist joint over frozen Stage 2B)
DEFAULT_OFFSET_RESIDUAL_SCALE: float = 0.25  # bounded 4D offset residual over frozen Stage 2B
DEFAULT_LEG_RESIDUAL_SCALE: float = 0.25  # bounded leg residual (~±8-17 deg per leg joint over frozen Stage 2A)
INTERCEPT_HEIGHTS_2B: tuple[float, ...] = (0.75, 1.05, 1.40, 1.65)
NUM_INTERCEPT_HEIGHTS: int = len(INTERCEPT_HEIGHTS_2B)

assert STAGE2B_ACTION_DIM == 13, STAGE2B_ACTION_DIM
assert STAGE2C_ACTION_DIM == 25, STAGE2C_ACTION_DIM

STAGE2B_ACTOR_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        ("root_height", 1),
        ("gravity_b", 3),
        ("pelvis_lin_vel_p", 3),
        ("ang_vel_b", 3),
        ("q_rel_ready", NUM_JOINTS),
        ("qd", NUM_JOINTS),
        ("last_a_2b", STAGE2B_ACTION_DIM),
        ("hist1_q_upper", NUM_UPPER_JOINTS),
        ("hist1_a_2b", STAGE2B_ACTION_DIM),
        ("hist2_q_upper", NUM_UPPER_JOINTS),
        ("hist2_a_2b", STAGE2B_ACTION_DIM),
        ("hist3_q_upper", NUM_UPPER_JOINTS),
        ("hist3_a_2b", STAGE2B_ACTION_DIM),
        ("racket_pos_p", 3),
        ("racket_vel_p", 3),
        ("racket_face_x_p", 3),
        ("ball_pos_p", 3),
        ("ball_vel_p", 3),
        ("ball_active", 1),
        ("intercepts_4h", NUM_INTERCEPT_HEIGHTS * 5),  # 4 x (dx_p, dy_p, dz_rel, dt, valid)
        ("ball_land_p", 3),  # (land_dx_p, land_dy_p, t_land)
        ("cmd_target_court", 2),
        ("cmd_arc", 1),
        ("home_xy_p", 2),
        ("is_serve", 1),
        ("i_non_strike", 1),
        ("g_ready", 1),
        ("latched", 1),
        ("has_contact", 1),
        ("required_face", 1),
    ]
)

STAGE2B_CRITIC_EXTRA_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        ("foot_contact", 2),
        ("foot_force_bw", 2),
        ("actuator_delays", 5),
        ("racket_to_ball_p", 3),
        ("min_rb_dist", 1),
        ("target_normal_p", 3),
        ("ball_speed", 1),
        ("subtask_onehot", 3),
    ]
)

STAGE2B_ACTOR_DIM: int = sum(STAGE2B_ACTOR_FIELDS.values())
STAGE2B_CRITIC_DIM: int = STAGE2B_ACTOR_DIM + sum(STAGE2B_CRITIC_EXTRA_FIELDS.values())

assert STAGE2B_ACTOR_DIM == 185, STAGE2B_ACTOR_DIM
assert STAGE2B_CRITIC_DIM == 205, STAGE2B_CRITIC_DIM


def _slices(fields: OrderedDict[str, int], start: int = 0) -> dict[str, slice]:
    out: dict[str, slice] = {}
    offset = start
    for name, width in fields.items():
        out[name] = slice(offset, offset + width)
        offset += width
    return out


STAGE2B_ACTOR_SLICES = _slices(STAGE2B_ACTOR_FIELDS)
STAGE2B_CRITIC_SLICES = {**STAGE2B_ACTOR_SLICES, **_slices(STAGE2B_CRITIC_EXTRA_FIELDS, STAGE2B_ACTOR_DIM)}


def per_stage2b_std_bounds(
    profile: str = "default",
    *,
    include_leg_residual: bool = False,
) -> tuple[list[float], list[float], list[float]]:
    """Return ``(init_std, min_std, max_std)`` lists in Stage 2B (13-D) or Stage 2C (25-D) action order."""
    profiles = {
        "default": {
            "waist": (0.35, 0.03, 0.70),
            "arm": (0.45, 0.03, 0.85),
            "offset": (0.30, 0.02, 0.65),
            "leg_res": (0.18, 0.02, 0.45),
        },
        "polish": {
            "waist": (0.20, 0.03, 0.50),
            "arm": (0.25, 0.03, 0.60),
            "offset": (0.16, 0.02, 0.45),
            "leg_res": (0.14, 0.02, 0.38),
        },
        "explore": {
            "waist": (0.45, 0.04, 0.80),
            "arm": (0.55, 0.04, 0.95),
            "offset": (0.35, 0.03, 0.75),
            "leg_res": (0.22, 0.02, 0.55),
        },
        "residual": {
            "waist": (0.14, 0.02, 0.45),
            "arm": (0.18, 0.02, 0.55),
            "offset": (0.12, 0.02, 0.40),
            "leg_res": (0.18, 0.02, 0.45),
        },
        "residual_polish": {
            "waist": (0.10, 0.02, 0.35),
            "arm": (0.12, 0.02, 0.40),
            "offset": (0.08, 0.02, 0.30),
            "leg_res": (0.10, 0.02, 0.30),
        },
        "dual_residual": {
            "waist": (0.25, 0.02, 0.60),
            "arm": (0.28, 0.02, 0.65),
            "offset": (0.22, 0.02, 0.55),
            "leg_res": (0.28, 0.02, 0.65),
        },
    }
    if profile not in profiles:
        raise ValueError(f"Unknown Stage 2B std profile {profile!r}; expected one of {sorted(profiles)}")
    cfg = profiles[profile]
    init_s: list[float] = []
    min_s: list[float] = []
    max_s: list[float] = []
    for name in UPPER_JOINT_NAMES:
        i_val, lo_val, hi_val = cfg["waist"] if name == "Waist" else cfg["arm"]
        init_s.append(i_val)
        min_s.append(lo_val)
        max_s.append(hi_val)
    for _ in range(NUM_OFFSET_DIMS):
        i_val, lo_val, hi_val = cfg["offset"]
        init_s.append(i_val)
        min_s.append(lo_val)
        max_s.append(hi_val)
    if include_leg_residual:
        for _ in range(NUM_LEG_JOINTS):
            i_val, lo_val, hi_val = cfg["leg_res"]
            init_s.append(i_val)
            min_s.append(lo_val)
            max_s.append(hi_val)
    return init_s, min_s, max_s


def decode_leg_residual(
    a_leg_res: torch.Tensor,
    *,
    max_residual: float = DEFAULT_LEG_RESIDUAL_SCALE,
    non_strike_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode Stage 2C's 12-D bounded ball-aware leg residual over frozen Stage 2A.

    Strictly bounded via ``tanh(a) * max_residual`` and gated to ``0.0`` during ``non_strike_mask``
    (recovery / OOB let-go / standing ready) so frozen Stage 2A preserves exact quiet-ready & sprint stability.
    """
    if max_residual <= 0.0:
        return torch.zeros_like(a_leg_res)
    delta_a_leg = torch.tanh(a_leg_res) * float(max_residual)
    if non_strike_mask is not None:
        active = (~non_strike_mask.bool()).to(dtype=delta_a_leg.dtype)
        delta_a_leg = delta_a_leg * active.unsqueeze(-1)
    return delta_a_leg


def decode_dual_residual(
    raw_residual: torch.Tensor,
    *,
    upper_scale: float = DEFAULT_UPPER_RESIDUAL_SCALE,
    offset_scale: float = DEFAULT_OFFSET_RESIDUAL_SCALE,
    leg_scale: float = DEFAULT_LEG_RESIDUAL_SCALE,
    non_strike_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode a 25-D dual-frozen residual adapter output into ``(delta_a_2b (N, 13), delta_a_leg (N, 12))``.

    Both upper+offset residuals (over frozen Stage 2B) and leg residuals (over frozen Stage 2A) are
    smoothly bounded by ``tanh`` and gated to exact ``0.0`` during ``non_strike_mask`` so ready stance,
    OOB let-go, and recovery sprints stay 100% controlled by the verified frozen policies.
    """
    sq = torch.tanh(raw_residual)
    d_upper = sq[..., 0:NUM_UPPER_JOINTS] * float(max(upper_scale, 0.0))
    d_offset = sq[..., NUM_UPPER_JOINTS:STAGE2B_ACTION_DIM] * float(max(offset_scale, 0.0))
    d_leg = sq[..., STAGE2B_ACTION_DIM:STAGE2C_ACTION_DIM] * float(max(leg_scale, 0.0))
    d_2b = torch.cat((d_upper, d_offset), dim=-1)
    if non_strike_mask is not None:
        active = (~non_strike_mask.bool()).to(dtype=sq.dtype).unsqueeze(-1)
        d_2b = d_2b * active
        d_leg = d_leg * active
    return d_2b, d_leg


def zero_init_actor_output(actor: torch.nn.Module) -> None:
    """Zero-initialize the final linear layer of a residual adapter so Iteration-0 residual is exact 0.0."""
    last_linear: torch.nn.Linear | None = None
    for mod in actor.modules():
        if isinstance(mod, torch.nn.Linear):
            last_linear = mod
    if last_linear is None:
        raise ValueError("Actor module has no nn.Linear layers")
    with torch.no_grad():
        last_linear.weight.zero_()
        if last_linear.bias is not None:
            last_linear.bias.zero_()


def infer_stage2b_actor_out_dim(model_sd: dict[str, torch.Tensor]) -> int:
    """Infer Stage 2B (13-D) vs Stage 2C (25-D) output dimension from a checkpoint ``model_state_dict``."""
    w_keys = [k for k, v in model_sd.items() if k.startswith("actor.") and k.endswith(".weight") and v.ndim == 2]
    if not w_keys:
        raise KeyError("Checkpoint has no 2-D 'actor.*.weight' tensors")
    w_keys.sort(key=lambda s: int(s.split(".")[1]))
    return int(model_sd[w_keys[-1]].shape[0])


def expand_stage2b_actor_to_2c(model_sd: dict[str, torch.Tensor], target_actor: torch.nn.Module) -> None:
    """Load a 13-D Stage 2B (or 25-D Stage 2C) actor into a 25-D Stage 2C actor with zero-init leg residual head.

    Guarantees bit-for-bit identical Iteration-0 deterministic actions (``delta_a_leg == 0``) relative to Stage 2B.
    """
    src_sd = {k[len("actor.") :]: v for k, v in model_sd.items() if k.startswith("actor.")}
    if not src_sd:
        raise KeyError("Checkpoint has no 'actor.*' weights")
    dst_sd = target_actor.state_dict()
    w_keys = [k for k, v in dst_sd.items() if k.endswith(".weight") and v.ndim == 2]
    w_keys.sort(key=lambda s: int(s.split(".")[0]))
    last_w = w_keys[-1]
    last_b = last_w[: -len(".weight")] + ".bias"

    src_out = int(src_sd[last_w].shape[0])
    dst_out = int(dst_sd[last_w].shape[0])
    if src_out == dst_out:
        target_actor.load_state_dict(src_sd, strict=True)
        return
    if src_out != STAGE2B_ACTION_DIM or dst_out != STAGE2C_ACTION_DIM:
        raise ValueError(f"Unsupported actor expansion from {src_out} -> {dst_out}")

    merged: dict[str, torch.Tensor] = {}
    for k, dst_t in dst_sd.items():
        if k == last_w:
            w = torch.zeros_like(dst_t)
            w[:STAGE2B_ACTION_DIM].copy_(src_sd[k].to(device=dst_t.device, dtype=dst_t.dtype))
            merged[k] = w
        elif k == last_b:
            b = torch.zeros_like(dst_t)
            b[:STAGE2B_ACTION_DIM].copy_(src_sd[k].to(device=dst_t.device, dtype=dst_t.dtype))
            merged[k] = b
        else:
            merged[k] = src_sd[k].to(device=dst_t.device, dtype=dst_t.dtype)
    target_actor.load_state_dict(merged, strict=True)


def decode_stage2b_offset(
    a_offset: torch.Tensor,
    *,
    max_xy: float = 0.65,
    max_yaw: float = 1.25,
    h_min: float = 0.54,
    h_max: float = 0.70,
    non_strike_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode Stage 2B's 4D lower-body synergy offsets ``(delta_xy_court, delta_yaw, h_target)``.

    During ``non_strike_mask`` (recovery / OOB let-go / post-hit return), offsets are gated to zero
    and height resets cleanly to ``READY_ROOT_Z`` so Stage 2A returns straight to ``home_xy`` in ready stance.
    """
    squashed = torch.tanh(a_offset)
    delta_xy = squashed[..., 0:2] * float(max_xy)
    delta_yaw = squashed[..., 2] * float(max_yaw)
    h_span_lo = READY_ROOT_Z - float(h_min)
    h_span_hi = float(h_max) - READY_ROOT_Z
    dh_raw = squashed[..., 3]
    dh = torch.where(dh_raw >= 0.0, dh_raw * h_span_hi, dh_raw * h_span_lo)
    h_target = (READY_ROOT_Z + dh).clamp(float(h_min), float(h_max))

    if non_strike_mask is not None:
        active = (~non_strike_mask.bool()).to(dtype=a_offset.dtype)
        delta_xy = delta_xy * active.unsqueeze(-1)
        delta_yaw = delta_yaw * active
        h_target = READY_ROOT_Z + (h_target - READY_ROOT_Z) * active
    return delta_xy, delta_yaw, h_target


class UpperHistoryBuffer:
    """Three-frame 50 Hz ring buffer (``t-20 ms, t-40 ms, t-60 ms``) for 9-DoF upper state and 13-D actions."""

    def __init__(self, num_envs: int, device: torch.device | str) -> None:
        self.q = torch.zeros((3, num_envs, NUM_UPPER_JOINTS), device=device, dtype=torch.float32)
        self.a = torch.zeros((3, num_envs, STAGE2B_ACTION_DIM), device=device, dtype=torch.float32)

    def reset(
        self,
        env_ids: torch.Tensor,
        init_q_upper_rel: torch.Tensor,
        init_a_2b: torch.Tensor | None = None,
    ) -> None:
        if len(env_ids) == 0:
            return
        self.q[:, env_ids] = init_q_upper_rel.unsqueeze(0)
        if init_a_2b is None:
            self.a[:, env_ids] = 0.0
        else:
            self.a[:, env_ids] = init_a_2b.unsqueeze(0)

    def push(self, q_upper_rel: torch.Tensor, a_2b: torch.Tensor) -> None:
        self.q[2].copy_(self.q[1])
        self.q[1].copy_(self.q[0])
        self.q[0].copy_(q_upper_rel)
        self.a[2].copy_(self.a[1])
        self.a[1].copy_(self.a[0])
        self.a[0].copy_(a_2b)


def pack_multi_height_intercepts(
    intercepts: dict[float, dict[str, torch.Tensor]],
    pelvis_pos_local: torch.Tensor,
    pelvis_yaw: torch.Tensor,
    *,
    heights: tuple[float, ...] = INTERCEPT_HEIGHTS_2B,
) -> torch.Tensor:
    """Pack 4-height RK4 intercept predictions into pelvis-heading ``(N, 20)`` feature tensor."""
    chunks: list[torch.Tensor] = []
    for h in heights:
        pred = intercepts[float(h)]
        pos_l = pred["p_imp"]  # (N, 3) court-local
        valid = pred["reached_target"].to(dtype=pelvis_pos_local.dtype)
        rel_p = world_to_heading(pos_l - pelvis_pos_local, pelvis_yaw)
        t_imp = pred["t_imp"].clamp(0.0, 2.5)
        feat = torch.stack(
            (
                (rel_p[:, 0] / 3.0) * valid,
                (rel_p[:, 1] / 3.0) * valid,
                (rel_p[:, 2] / 1.0) * valid,
                (t_imp / 1.5) * valid,
                valid,
            ),
            dim=-1,
        )
        chunks.append(feat)
    return torch.cat(chunks, dim=-1)


def build_stage2b_actor_obs(
    *,
    root_z_local: torch.Tensor,
    gravity_b: torch.Tensor,
    pelvis_lin_vel_w: torch.Tensor,
    pelvis_yaw: torch.Tensor,
    ang_vel_b: torch.Tensor,
    q_rel_ready: torch.Tensor,
    qd: torch.Tensor,
    last_a_2b: torch.Tensor,
    hist1_q_upper: torch.Tensor,
    hist1_a_2b: torch.Tensor,
    hist2_q_upper: torch.Tensor,
    hist2_a_2b: torch.Tensor,
    hist3_q_upper: torch.Tensor,
    hist3_a_2b: torch.Tensor,
    pelvis_pos_local: torch.Tensor,
    racket_pos_local: torch.Tensor,
    racket_vel_w: torch.Tensor,
    racket_face_x_w: torch.Tensor,
    ball_pos_local: torch.Tensor,
    ball_vel_w: torch.Tensor,
    ball_active: torch.Tensor,
    intercepts_4h: torch.Tensor,
    ball_land_xy_local: torch.Tensor,
    ball_t_land: torch.Tensor,
    target_landing_court: torch.Tensor,
    shot_arc: torch.Tensor,
    home_xy_local: torch.Tensor,
    is_serve: torch.Tensor,
    i_non_strike: torch.Tensor,
    g_ready: torch.Tensor,
    latched: torch.Tensor,
    has_contact: torch.Tensor,
    required_face: torch.Tensor,
) -> torch.Tensor:
    """Assemble the fixed-scale 185-dim Stage 2B Actor observation (100% ``eval-play`` compatible)."""
    pelvis_vel_p = world_to_heading(pelvis_lin_vel_w, pelvis_yaw)
    racket_pos_p = world_to_heading(racket_pos_local - pelvis_pos_local, pelvis_yaw)
    racket_vel_p = world_to_heading(racket_vel_w, pelvis_yaw)
    racket_face_x_p = world_to_heading(racket_face_x_w, pelvis_yaw)

    # Unified post-hit / non-strike ball mask: identical in training (early shuttle park) and eval-play (outgoing ball).
    act_f = (ball_active.bool() & (~i_non_strike.bool())).to(dtype=pelvis_pos_local.dtype)
    ball_pos_p = world_to_heading(ball_pos_local - pelvis_pos_local, pelvis_yaw) * act_f.unsqueeze(-1)
    ball_vel_p = world_to_heading(ball_vel_w, pelvis_yaw) * act_f.unsqueeze(-1)
    intercepts_4h_eff = intercepts_4h * act_f.unsqueeze(-1)

    land_rel_xy = world_to_heading(ball_land_xy_local - pelvis_pos_local[:, :2], pelvis_yaw) * act_f.unsqueeze(-1)
    ball_land_p = torch.cat(
        (land_rel_xy / 3.0, (ball_t_land.clamp(0.0, 2.5) / 1.5 * act_f).unsqueeze(-1)),
        dim=-1,
    )
    home_xy_p = world_to_heading(home_xy_local - pelvis_pos_local[:, :2], pelvis_yaw)
    cmd_target_norm = torch.stack(
        ((target_landing_court[:, 0] - 3.5) / 3.5, target_landing_court[:, 1] / 2.6),
        dim=-1,
    )

    return pack_clamped(
        STAGE2B_ACTOR_FIELDS,
        {
            "root_height": (root_z_local - READY_ROOT_Z) / 0.20,
            "gravity_b": gravity_b,
            "pelvis_lin_vel_p": pelvis_vel_p / 3.0,
            "ang_vel_b": ang_vel_b / 4.0,
            "q_rel_ready": q_rel_ready,
            "qd": qd / 10.0,
            "last_a_2b": last_a_2b / 2.0,
            "hist1_q_upper": hist1_q_upper,
            "hist1_a_2b": hist1_a_2b / 2.0,
            "hist2_q_upper": hist2_q_upper,
            "hist2_a_2b": hist2_a_2b / 2.0,
            "hist3_q_upper": hist3_q_upper,
            "hist3_a_2b": hist3_a_2b / 2.0,
            "racket_pos_p": racket_pos_p / 1.0,
            "racket_vel_p": racket_vel_p / 10.0,
            "racket_face_x_p": racket_face_x_p,
            "ball_pos_p": ball_pos_p / 3.0,
            "ball_vel_p": ball_vel_p / 15.0,
            "ball_active": act_f,
            "intercepts_4h": intercepts_4h_eff,
            "ball_land_p": ball_land_p,
            "cmd_target_court": cmd_target_norm,
            "cmd_arc": shot_arc,
            "home_xy_p": home_xy_p / 3.0,
            "is_serve": is_serve.to(dtype=pelvis_pos_local.dtype),
            "i_non_strike": i_non_strike.to(dtype=pelvis_pos_local.dtype),
            "g_ready": g_ready.to(dtype=pelvis_pos_local.dtype),
            "latched": latched.to(dtype=pelvis_pos_local.dtype),
            "has_contact": has_contact.to(dtype=pelvis_pos_local.dtype),
            "required_face": required_face.to(dtype=pelvis_pos_local.dtype),
        },
    )


def build_stage2b_critic_obs(
    *,
    actor_obs: torch.Tensor,
    foot_contact: torch.Tensor,
    foot_force_bw: torch.Tensor,
    actuator_delays_norm: torch.Tensor,
    racket_to_ball_p: torch.Tensor,
    min_rb_dist: torch.Tensor,
    target_normal_p: torch.Tensor,
    ball_speed: torch.Tensor,
    subtask_onehot: torch.Tensor,
) -> torch.Tensor:
    """Assemble the 205-dim asymmetric Critic observation for Stage 2B Multi-Critic PPO."""
    extra = pack_clamped(
        STAGE2B_CRITIC_EXTRA_FIELDS,
        {
            "foot_contact": foot_contact,
            "foot_force_bw": foot_force_bw,
            "actuator_delays": actuator_delays_norm,
            "racket_to_ball_p": racket_to_ball_p / 2.0,
            "min_rb_dist": min_rb_dist.clamp(0.0, 5.0) / 2.0,
            "target_normal_p": target_normal_p,
            "ball_speed": ball_speed / 20.0,
            "subtask_onehot": subtask_onehot,
        },
    )
    return torch.cat((actor_obs, extra), dim=-1)
