"""CPU unit tests for ``be2e_v2`` Phase 3/4 single-file TorchScript policy, parity, symmetry, and OOB gating."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e.network import build_ln_mlp
from badmintonlab_game.be2e_v2.ballistic_solver import (
    predict_multi_height_intercepts,
    solve_shuttle_decision,
    solve_shuttle_decision_fast,
)
from badmintonlab_game.be2e_v2.obs_2b import (
    DEFAULT_LEG_RESIDUAL_SCALE,
    DEFAULT_OFFSET_RESIDUAL_SCALE,
    DEFAULT_UPPER_RESIDUAL_SCALE,
    INTERCEPT_HEIGHTS_2B,
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_DIM,
    STAGE2C_ACTION_DIM,
    build_stage2b_actor_obs,
    decode_dual_residual,
    decode_leg_residual,
    decode_stage2b_offset,
    expand_stage2b_actor_to_2c,
    infer_stage2b_actor_out_dim,
    pack_multi_height_intercepts,
    per_stage2b_std_bounds,
    zero_init_actor_output,
)
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM, build_stage2a_actor_obs, compute_ready_gate
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, READY_ROOT_Z, V2ActionContract
from badmintonlab_game.be2e_v2.stage4_v2_policy import (
    RAW_V2_FIELDS,
    RAW_V2_OBS_DIM,
    RuleTacticalActorV2,
    Stage4V2HierarchicalPolicy,
    _v2_rk4_ball_bundle,
)
from badmintonlab_game.skill.contract import NUM_JOINTS, SOLE_OFFSET, wrap_to_pi


def _make_raw_obs(side: int = 0, *, ball_pos=(1.5, -0.4, 1.9), ball_vel=(-7.0, 0.2, 1.5), reset: bool = True) -> torch.Tensor:
    raw = torch.zeros((1, RAW_V2_OBS_DIM), dtype=torch.float32)
    s = 1.0 if side == 0 else -1.0
    raw[0, 0] = float(side)
    raw[0, 1:4] = torch.tensor((-3.1 * s, -0.3 * s, READY_ROOT_Z))
    raw[0, 4:7] = torch.tensor((0.2 * s, -0.1 * s, 0.0))
    raw[0, 7:11] = torch.tensor((1.0, 0.0, 0.0, 0.0) if side == 0 else (0.0, 0.0, 0.0, 1.0))
    raw[0, 11:14] = torch.tensor((0.0, 0.0, -1.0))
    raw[0, 63:66] = raw[0, 1:4]
    raw[0, 66:69] = raw[0, 4:7]
    raw[0, 69:73] = raw[0, 7:11]
    raw[0, 73:76] = raw[0, 1:4] + torch.tensor((0.0, 0.14 * s, -0.62))
    raw[0, 76:79] = raw[0, 1:4] + torch.tensor((0.0, -0.14 * s, -0.62))
    raw[0, 85:88] = raw[0, 1:4] + torch.tensor((0.35 * s, -0.25 * s, 0.35))
    raw[0, 91:95] = raw[0, 7:11]
    raw[0, 95:98] = torch.tensor((3.3 * s, 0.4 * s, READY_ROOT_Z))
    raw[0, 101:105] = torch.tensor((0.0, 0.0, 0.0, 1.0) if side == 0 else (1.0, 0.0, 0.0, 0.0))
    raw[0, 105:108] = torch.tensor((0.0, 0.0, -1.0))
    raw[0, 108:111] = torch.tensor((ball_pos[0] * s, ball_pos[1] * s, ball_pos[2]))
    raw[0, 111:114] = torch.tensor((ball_vel[0] * s, ball_vel[1] * s, ball_vel[2]))
    raw[0, 114] = 1.0 if reset else 0.0
    return raw


def test_stage4_v2_torchscript_parity_and_symmetry(tmp_path: Path):
    torch.manual_seed(7)
    s2a = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, (64, 64)).eval()
    s2b = build_ln_mlp(STAGE2B_ACTOR_DIM, STAGE2B_ACTION_DIM, (64, 64)).eval()
    hl = build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (64, 64)).eval()
    contract = V2ActionContract()

    eager = Stage4V2HierarchicalPolicy(s2a, s2b, hl, contract=contract, high_level_period=5).eval()
    scripted = torch.jit.script(eager)
    save_path = tmp_path / "stage4_v2.pt"
    scripted.save(str(save_path))
    loaded = torch.jit.load(str(save_path), map_location="cpu").eval()

    with torch.inference_mode():
        # Exact 180-deg rotational symmetry: side 0 and mirrored side 1 produce identical actions!
        r0 = _make_raw_obs(side=0, reset=True)
        r1 = _make_raw_obs(side=1, reset=True)
        pair = torch.cat((r0, r1), dim=0)
        out_eager = eager(pair)
        out_loaded = loaded(pair)
        torch.testing.assert_close(out_loaded, out_eager, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(out_loaded[0], out_loaded[1], atol=1e-5, rtol=1e-5)

        # Multi-step + partial reset + dynamic batch size (1 -> 3 -> 2)
        for step in range(1, 5):
            nxt = torch.cat(
                (
                    _make_raw_obs(side=0, ball_pos=(1.5 - 0.2 * step, -0.4, 1.8 - 0.1 * step), reset=(step == 3)),
                    _make_raw_obs(side=1, ball_pos=(1.5 - 0.2 * step, -0.4, 1.8 - 0.1 * step), reset=False),
                ),
                dim=0,
            )
            torch.testing.assert_close(loaded(nxt), eager(nxt), atol=2e-6, rtol=2e-6)

        batch3 = torch.cat((r0, r1, r0), dim=0)
        out3 = loaded(batch3)
        assert out3.shape == (3, NUM_JOINTS)
        assert torch.isfinite(out3).all()
        q_rec = contract.from_official_action(out3)
        assert (q_rec >= contract.target_lower - 1e-5).all()
        assert (q_rec <= contract.target_upper + 1e-5).all()
        # Head locked at 0.0
        torch.testing.assert_close(q_rec[:, contract.head_idx], torch.zeros(3, 2), atol=1e-6, rtol=1e-6)


def test_rule_tactical_actor_v2_scripts_and_runs():
    torch.manual_seed(11)
    s2a = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, (32, 32)).eval()
    s2b = build_ln_mlp(STAGE2B_ACTOR_DIM, STAGE2B_ACTION_DIM, (32, 32)).eval()
    hl = RuleTacticalActorV2().eval()
    policy = torch.jit.script(Stage4V2HierarchicalPolicy(s2a, s2b, hl, contract=V2ActionContract()).eval())
    out = policy(_make_raw_obs(side=0, reset=True))
    assert out.shape == (1, NUM_JOINTS)
    assert torch.isfinite(out).all()


def test_v2_oob_ball_letgo_and_obs_parity():
    # Ball flying clearly long behind baseline -> should_hit MUST be False (leave OOB ball!)
    oob_pos = torch.tensor([[1.0, 0.0, 2.6]], dtype=torch.float32)
    oob_vel = torch.tensor([[-18.0, 0.0, 4.5]], dtype=torch.float32)
    _, _, _, _, _, land_xy, _, should_hit, is_serve = _v2_rk4_ball_bundle(oob_pos, oob_vel)
    assert float(land_xy[0, 0]) < -6.75
    assert not bool(should_hit[0])
    assert not bool(is_serve[0])

    # Official static-drop serve (-2.55, 0.0, 2.20, v=0) -> is_serve=True and should_hit=True
    srv_pos = torch.tensor([[-2.55, 0.0, 2.20]], dtype=torch.float32)
    srv_vel = torch.zeros((1, 3), dtype=torch.float32)
    _, _, _, _, _, _, _, should_hit_s, is_serve_s = _v2_rk4_ball_bundle(srv_pos, srv_vel)
    assert bool(is_serve_s[0])
    assert bool(should_hit_s[0])

    # Verify Stage4V2HierarchicalPolicy internal 185D / 160D tensors match obs_2b / obs_v2 builders bit-for-bit
    captured: dict[str, torch.Tensor] = {}

    class Capture2B(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            captured["obs_2b"] = x.clone()
            return torch.zeros((x.shape[0], STAGE2B_ACTION_DIM), device=x.device, dtype=x.dtype)

    class Capture2A(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            captured["obs_2a"] = x.clone()
            return torch.zeros((x.shape[0], NUM_LEG_JOINTS), device=x.device, dtype=x.dtype)

    class ZeroHL(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((x.shape[0], 6), device=x.device, dtype=x.dtype)

    contract = V2ActionContract()
    pol = Stage4V2HierarchicalPolicy(Capture2A(), Capture2B(), ZeroHL(), contract=contract).eval()
    raw = _make_raw_obs(side=0, ball_pos=(1.5, -0.4, 1.9), ball_vel=(-7.0, 0.2, 1.5), reset=True)
    pol(raw)

    p_imp_4h, t_imp_4h, reached_4h, anchor_xy, _, land_xy_b, t_land_b, should_hit_b, is_serve_b = _v2_rk4_ball_bundle(
        raw[:, 108:111], raw[:, 111:114]
    )
    preds = {
        float(h): {"p_imp": p_imp_4h[:, i], "t_imp": t_imp_4h[:, i], "reached_target": reached_4h[:, i]}
        for i, h in enumerate(INTERCEPT_HEIGHTS_2B)
    }
    pelvis_pos = raw[:, 63:66]
    pelvis_yaw = torch.zeros(1)
    q_rel_ready = raw[:, 17:40] + contract.default_q - contract.q_ready
    home_xy = torch.tensor([[-3.35, 0.0]])
    i_non_strike = ~should_hit_b
    g_ready = compute_ready_gate(
        i_non_strike.float(),
        (home_xy - pelvis_pos[:, :2]).norm(dim=-1),
        wrap_to_pi(-pelvis_yaw).abs(),
        speed=raw[:, 66:68].norm(dim=-1),
    )
    ref_2b = build_stage2b_actor_obs(
        root_z_local=raw[:, 3],
        gravity_b=raw[:, 11:14],
        pelvis_lin_vel_w=raw[:, 66:69],
        pelvis_yaw=pelvis_yaw,
        ang_vel_b=raw[:, 14:17],
        q_rel_ready=q_rel_ready,
        qd=raw[:, 40:63],
        last_a_2b=torch.zeros(1, STAGE2B_ACTION_DIM),
        hist1_q_upper=q_rel_ready[:, contract.upper_idx],
        hist1_a_2b=torch.zeros(1, STAGE2B_ACTION_DIM),
        hist2_q_upper=q_rel_ready[:, contract.upper_idx],
        hist2_a_2b=torch.zeros(1, STAGE2B_ACTION_DIM),
        hist3_q_upper=q_rel_ready[:, contract.upper_idx],
        hist3_a_2b=torch.zeros(1, STAGE2B_ACTION_DIM),
        pelvis_pos_local=pelvis_pos,
        racket_pos_local=raw[:, 85:88],
        racket_vel_w=raw[:, 88:91],
        racket_face_x_w=torch.tensor([[1.0, 0.0, 0.0]]),
        ball_pos_local=raw[:, 108:111],
        ball_vel_w=raw[:, 111:114],
        ball_active=should_hit_b,
        intercepts_4h=pack_multi_height_intercepts(preds, pelvis_pos, pelvis_yaw),
        ball_land_xy_local=land_xy_b,
        ball_t_land=t_land_b,
        target_landing_court=torch.tensor([[3.5, 0.0]]),
        shot_arc=torch.zeros(1),
        home_xy_local=home_xy,
        is_serve=is_serve_b,
        i_non_strike=i_non_strike,
        g_ready=g_ready,
        latched=torch.zeros(1, dtype=torch.bool),
        has_contact=torch.zeros(1, dtype=torch.bool),
        required_face=torch.ones(1, dtype=torch.int8),  # anchor_y < 0 -> FH (+1)
    )
    torch.testing.assert_close(captured["obs_2b"], ref_2b, atol=1e-5, rtol=1e-5)

    dxy, dyaw, h_t = decode_stage2b_offset(torch.zeros(1, 4), non_strike_mask=i_non_strike)
    ref_2a = build_stage2a_actor_obs(
        root_z_local=raw[:, 3],
        gravity_b=raw[:, 11:14],
        pelvis_lin_vel_w=raw[:, 66:69],
        pelvis_yaw=pelvis_yaw,
        ang_vel_b=raw[:, 14:17],
        q_rel_ready=q_rel_ready,
        qd=raw[:, 40:63],
        last_a_leg=torch.zeros(1, NUM_LEG_JOINTS),
        hist1_q_leg=q_rel_ready[:, contract.leg_idx],
        hist1_a_leg=torch.zeros(1, NUM_LEG_JOINTS),
        hist2_q_leg=q_rel_ready[:, contract.leg_idx],
        hist2_a_leg=torch.zeros(1, NUM_LEG_JOINTS),
        hist3_q_leg=q_rel_ready[:, contract.leg_idx],
        hist3_a_leg=torch.zeros(1, NUM_LEG_JOINTS),
        pelvis_pos_w=pelvis_pos,
        left_foot_pos_w=raw[:, 73:76],
        right_foot_pos_w=raw[:, 76:79],
        left_foot_z_local=raw[:, 75] - SOLE_OFFSET,
        right_foot_z_local=raw[:, 78] - SOLE_OFFSET,
        left_foot_vel_w=raw[:, 79:82],
        right_foot_vel_w=raw[:, 82:85],
        target_xy_local=(anchor_xy + dxy).clamp(-6.5, -0.5) if False else torch.stack(((anchor_xy[:, 0] + dxy[:, 0]).clamp(-6.5, -0.5), (anchor_xy[:, 1] + dxy[:, 1]).clamp(-2.55, 2.55)), dim=-1),
        pelvis_xy_local=pelvis_pos[:, :2],
        target_pelvis_yaw=wrap_to_pi(dyaw),
        target_h=h_t,
        i_non_strike=i_non_strike.float(),
        g_ready=g_ready,
    )
    torch.testing.assert_close(captured["obs_2a"], ref_2a, atol=1e-5, rtol=1e-5)


def test_player_v2_cfg_template_valid_python_and_self_contained():
    tpl = Path("scripts/be2e_v2/player_v2_cfg.py.template").read_text(encoding="utf-8")
    assert "badmintonlab_game.be2e_v2" not in tpl
    assert sum(RAW_V2_FIELDS.values()) == RAW_V2_OBS_DIM == 115
    for side in (0, 1):
        code = tpl.replace("__SIDE__", str(side))
        assert "__SIDE__" not in code
        compile(code, f"player{side}_cfg.py", "exec")
        assert math.isclose(READY_ROOT_Z, 0.654816, abs_tol=1e-6)


def test_stage2c_leg_residual_expansion_bounds_and_torchscript_symmetry(tmp_path: Path):
    torch.manual_seed(23)

    # 1. Decode bounds + non-strike gating
    raw_res = torch.tensor([[100.0] * NUM_LEG_JOINTS, [-100.0] * NUM_LEG_JOINTS])
    ns_mask = torch.tensor([False, True])
    dec = decode_leg_residual(raw_res, max_residual=DEFAULT_LEG_RESIDUAL_SCALE, non_strike_mask=ns_mask)
    torch.testing.assert_close(dec[0], torch.full((NUM_LEG_JOINTS,), DEFAULT_LEG_RESIDUAL_SCALE), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dec[1], torch.zeros(NUM_LEG_JOINTS), atol=1e-6, rtol=1e-6)

    # 2. 25-D std bounds sanity
    init_s, min_s, max_s = per_stage2b_std_bounds("residual", include_leg_residual=True)
    assert len(init_s) == len(min_s) == len(max_s) == STAGE2C_ACTION_DIM == 25
    assert all(lo <= iv <= hi for lo, iv, hi in zip(min_s, init_s, max_s))

    # 3. Exact Iter-0 zero-regression expansion: 13-D Stage 2B -> 25-D Stage 2C
    s2a = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, (64, 64)).eval()
    s2b_13 = build_ln_mlp(STAGE2B_ACTOR_DIM, STAGE2B_ACTION_DIM, (64, 64)).eval()
    s2c_25 = build_ln_mlp(STAGE2B_ACTOR_DIM, STAGE2C_ACTION_DIM, (64, 64)).eval()
    sd_13 = {f"actor.{k}": v for k, v in s2b_13.state_dict().items()}
    assert infer_stage2b_actor_out_dim(sd_13) == STAGE2B_ACTION_DIM
    expand_stage2b_actor_to_2c(sd_13, s2c_25)
    assert infer_stage2b_actor_out_dim({f"actor.{k}": v for k, v in s2c_25.state_dict().items()}) == STAGE2C_ACTION_DIM

    x_probe = torch.randn(4, STAGE2B_ACTOR_DIM)
    with torch.inference_mode():
        y_13 = s2b_13(x_probe)
        y_25 = s2c_25(x_probe)
        torch.testing.assert_close(y_25[:, :STAGE2B_ACTION_DIM], y_13, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(y_25[:, STAGE2B_ACTION_DIM:], torch.zeros(4, NUM_LEG_JOINTS), atol=1e-6, rtol=1e-6)

    contract = V2ActionContract()
    hl = RuleTacticalActorV2().eval()
    pol_2b = Stage4V2HierarchicalPolicy(s2a, s2b_13, hl, contract=contract, leg_residual_scale=0.0).eval()
    pol_2c_iter0 = Stage4V2HierarchicalPolicy(
        s2a, s2c_25, hl, contract=contract, leg_residual_scale=DEFAULT_LEG_RESIDUAL_SCALE
    ).eval()
    with torch.inference_mode():
        raw_in = _make_raw_obs(side=0, reset=True)
        torch.testing.assert_close(pol_2c_iter0(raw_in), pol_2b(raw_in), atol=1e-6, rtol=1e-6)

    # 4. Active non-zero Stage 2C leg residual: TorchScript parity, 180-deg symmetry, and OOB gating
    s2c_active = build_ln_mlp(STAGE2B_ACTOR_DIM, STAGE2C_ACTION_DIM, (64, 64)).eval()
    eager_2c = Stage4V2HierarchicalPolicy(
        s2a, s2c_active, hl, contract=contract, leg_residual_scale=DEFAULT_LEG_RESIDUAL_SCALE
    ).eval()
    eager_2c_nores = Stage4V2HierarchicalPolicy(s2a, s2c_active, hl, contract=contract, leg_residual_scale=0.0).eval()
    scripted_2c = torch.jit.script(eager_2c)
    save_path = tmp_path / "stage4_v2_2c.pt"
    scripted_2c.save(str(save_path))
    loaded_2c = torch.jit.load(str(save_path), map_location="cpu").eval()

    with torch.inference_mode():
        pair = torch.cat((_make_raw_obs(side=0, reset=True), _make_raw_obs(side=1, reset=True)), dim=0)
        out_e = eager_2c(pair)
        out_l = loaded_2c(pair)
        out_nores = eager_2c_nores(pair)
        torch.testing.assert_close(out_l, out_e, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(out_l[0], out_l[1], atol=1e-5, rtol=1e-5)
        # During active strike, leg actions genuinely differ from pure Stage 2A while upper actions stay identical
        assert float((out_e[:, contract.leg_idx] - out_nores[:, contract.leg_idx]).abs().max()) > 1e-3
        torch.testing.assert_close(
            out_e[:, contract.upper_idx], out_nores[:, contract.upper_idx], atol=1e-6, rtol=1e-6
        )

        # During OOB non-strike (should_hit=False), leg residual is gated to exact 0.0 -> matches pure Stage 2A!
        oob_raw = _make_raw_obs(side=0, ball_pos=(1.0, 0.0, 2.6), ball_vel=(-18.0, 0.0, 4.5), reset=True)
        torch.testing.assert_close(loaded_2c(oob_raw), eager_2c_nores(oob_raw), atol=2e-6, rtol=2e-6)


def test_stage2c_dual_frozen_residual_adapter_torchscript_parity_and_gating(tmp_path: Path):
    torch.manual_seed(31)

    # 1. Decode bounds + non-strike gating for dual residual
    raw_25 = torch.cat((torch.full((2, STAGE2B_ACTION_DIM), 50.0), torch.full((2, NUM_LEG_JOINTS), -50.0)), dim=-1)
    d2b, dleg = decode_dual_residual(
        raw_25,
        upper_scale=DEFAULT_UPPER_RESIDUAL_SCALE,
        offset_scale=DEFAULT_OFFSET_RESIDUAL_SCALE,
        leg_scale=DEFAULT_LEG_RESIDUAL_SCALE,
        non_strike_mask=torch.tensor([False, True]),
    )
    torch.testing.assert_close(d2b[0, :9], torch.full((9,), DEFAULT_UPPER_RESIDUAL_SCALE), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(d2b[0, 9:13], torch.full((4,), DEFAULT_OFFSET_RESIDUAL_SCALE), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dleg[0], torch.full((NUM_LEG_JOINTS,), -DEFAULT_LEG_RESIDUAL_SCALE), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(d2b[1], torch.zeros(STAGE2B_ACTION_DIM), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dleg[1], torch.zeros(NUM_LEG_JOINTS), atol=1e-6, rtol=1e-6)

    # 2. Zero-init Iter-0 exact parity with pure frozen Stage 2A + Stage 2B
    s2a = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, (64, 64)).eval()
    s2b = build_ln_mlp(STAGE2B_ACTOR_DIM, STAGE2B_ACTION_DIM, (64, 64)).eval()
    res_zero = build_ln_mlp(STAGE2B_ACTOR_DIM, STAGE2C_ACTION_DIM, (64, 64)).eval()
    zero_init_actor_output(res_zero)
    hl = RuleTacticalActorV2().eval()
    contract = V2ActionContract()

    pol_base = Stage4V2HierarchicalPolicy(s2a, s2b, hl, contract=contract).eval()
    pol_iter0 = Stage4V2HierarchicalPolicy(
        s2a,
        s2b,
        hl,
        contract=contract,
        residual_actor=res_zero,
        upper_residual_scale=DEFAULT_UPPER_RESIDUAL_SCALE,
        offset_residual_scale=DEFAULT_OFFSET_RESIDUAL_SCALE,
        leg_residual_scale=DEFAULT_LEG_RESIDUAL_SCALE,
    ).eval()
    with torch.inference_mode():
        raw_in = _make_raw_obs(side=0, reset=True)
        torch.testing.assert_close(pol_iter0(raw_in), pol_base(raw_in), atol=1e-6, rtol=1e-6)

    # 3. Non-zero dual residual adapter: TorchScript parity, 180-deg symmetry, upper+lower active, OOB exact 0
    res_active = build_ln_mlp(STAGE2B_ACTOR_DIM, STAGE2C_ACTION_DIM, (64, 64)).eval()
    eager_dual = Stage4V2HierarchicalPolicy(
        s2a,
        s2b,
        hl,
        contract=contract,
        residual_actor=res_active,
        upper_residual_scale=DEFAULT_UPPER_RESIDUAL_SCALE,
        offset_residual_scale=DEFAULT_OFFSET_RESIDUAL_SCALE,
        leg_residual_scale=DEFAULT_LEG_RESIDUAL_SCALE,
    ).eval()
    scripted_dual = torch.jit.script(eager_dual)
    save_path = tmp_path / "stage4_v2_dual_res.pt"
    scripted_dual.save(str(save_path))
    loaded_dual = torch.jit.load(str(save_path), map_location="cpu").eval()

    with torch.inference_mode():
        pair = torch.cat((_make_raw_obs(side=0, reset=True), _make_raw_obs(side=1, reset=True)), dim=0)
        out_e = eager_dual(pair)
        out_l = loaded_dual(pair)
        out_b = pol_base(pair)
        torch.testing.assert_close(out_l, out_e, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(out_l[0], out_l[1], atol=1e-5, rtol=1e-5)
        # Both upper and lower joints actively co-adapt during strike
        assert float((out_e[:, contract.upper_idx] - out_b[:, contract.upper_idx]).abs().max()) > 1e-3
        assert float((out_e[:, contract.leg_idx] - out_b[:, contract.leg_idx]).abs().max()) > 1e-3
        # During OOB let-go (should_hit=False), ALL 25 residuals gate to 0 -> matches frozen base bit-for-bit!
        oob_raw = _make_raw_obs(side=0, ball_pos=(1.0, 0.0, 2.6), ball_vel=(-18.0, 0.0, 4.5), reset=True)
        torch.testing.assert_close(loaded_dual(oob_raw), pol_base(oob_raw), atol=2e-6, rtol=2e-6)


def test_v2_rk4_ball_bundle_matches_predict_multi_height_below_heights():
    """Regression: descending balls already below 1.65/1.40/1.05/0.75 m must match predict_multi_height_intercepts."""
    bp = torch.tensor(
        [
            [-2.55, 0.0, 2.20],  # top of serve drop
            [-2.55, 0.0, 1.66],  # just above 1.65 m
            [-2.55, 0.0, 1.55],  # below 1.65 m (already_below for h3)
            [-2.55, 0.0, 1.25],  # below 1.40 m (already_below for h2, h3)
            [-2.55, 0.0, 0.98],  # below 1.05 m (already_below for h1, h2, h3)
            [-2.55, 0.0, 0.70],  # below 0.75 m (already_below for all 4)
            [1.50, -0.4, 1.10],  # rising receive ball that exceeds 1.65 m then descends
            [1.00, 0.3, 1.00],   # low-apex drive that never reaches 1.65 m or 1.40 m
        ],
        dtype=torch.float32,
    )
    bv = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -3.1],
            [0.0, 0.0, -3.4],
            [0.0, 0.0, -4.1],
            [0.0, 0.0, -4.7],
            [0.0, 0.0, -5.2],
            [-7.0, 0.2, 4.0],
            [-9.0, -0.3, 1.5],
        ],
        dtype=torch.float32,
    )
    preds = predict_multi_height_intercepts(bp, bv, heights=INTERCEPT_HEIGHTS_2B, dt=0.02, steps=125)
    p4, t4, r4, anc_xy, anc_t, land_xy, t_land, _, _ = _v2_rk4_ball_bundle(bp, bv)

    for j, h in enumerate(INTERCEPT_HEIGHTS_2B):
        ref = preds[h]
        assert torch.equal(r4[:, j], ref["reached_target"]), f"reached mismatch at h={h}"
        valid = r4[:, j]
        if valid.any():
            torch.testing.assert_close(p4[valid, j], ref["p_imp"][valid], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(t4[valid, j], ref["t_imp"][valid], atol=1e-4, rtol=1e-4)

    # Also confirm packed 20-D intercept feature tensor matches bit-for-bit!
    pelvis_pos = torch.tensor([[-2.8, 0.5, READY_ROOT_Z]], dtype=torch.float32).expand(len(bp), 3)
    pelvis_yaw = torch.zeros(len(bp), dtype=torch.float32)
    packed_ref = pack_multi_height_intercepts(preds, pelvis_pos, pelvis_yaw, heights=INTERCEPT_HEIGHTS_2B)
    preds_s4 = {
        float(h): {"p_imp": p4[:, j], "t_imp": t4[:, j], "reached_target": r4[:, j]}
        for j, h in enumerate(INTERCEPT_HEIGHTS_2B)
    }
    packed_s4 = pack_multi_height_intercepts(preds_s4, pelvis_pos, pelvis_yaw, heights=INTERCEPT_HEIGHTS_2B)
    torch.testing.assert_close(packed_s4, packed_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(land_xy, preds[0.75]["land_p"][:, :2], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(t_land, preds[0.75]["t_land"], atol=1e-4, rtol=1e-4)

    # Also verify solve_shuttle_decision_fast matches solve_shuttle_decision across all trajectories
    ref_dec = solve_shuttle_decision(bp, bv, dt=0.02, max_steps=125)
    fast_dec = solve_shuttle_decision_fast(bp, bv, dt=0.02, max_steps=125)
    assert torch.equal(fast_dec["should_hit"], ref_dec["should_hit"])
    assert torch.equal(fast_dec["is_serve"], ref_dec["is_serve"])
    assert torch.equal(fast_dec["incoming"], ref_dec["incoming"])
    torch.testing.assert_close(fast_dec["land_xy"], ref_dec["land_xy"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fast_dec["t_land"], ref_dec["t_land"], atol=1e-4, rtol=1e-4)
