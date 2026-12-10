"""CPU unit tests for production bit-exact TorchScript ``Stage4V2ProHierarchicalPolicy`` & continuous intercept."""

from __future__ import annotations

import torch

from badmintonlab_game.be2e.network import build_ln_mlp
from badmintonlab_game.be2e_v2.obs_2b import STAGE2B_ACTION_DIM, STAGE2C_ACTION_DIM
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, V2ActionContract
from badmintonlab_game.be2e_v2pro.continuous_intercept import (
    V2ProContinuousIntercept,
    evaluate_continuous_intercept,
)
from badmintonlab_game.be2e_v2pro.networks import V2ProBrainMLP, V2ProStage2BFlatActor
from badmintonlab_game.be2e_v2pro.stage4_v2pro_policy import (
    CoopRallyBrainV2Pro,
    RuleTacticalBrainV2Pro,
    Stage4V2ProHierarchicalPolicy,
)


def _make_symmetric_raw(ball_x: float = 2.0, ball_vx: float = -7.5, reset: float = 1.0) -> torch.Tensor:
    raw = torch.zeros((2, 115), dtype=torch.float32)
    raw[:, 0] = torch.tensor([0.0, 1.0])
    raw[:, 1:4] = torch.tensor([[-3.2, 0.25, 0.655], [3.2, -0.25, 0.655]])
    raw[:, 4:7] = torch.tensor([[0.6, -0.3, 0.0], [-0.6, 0.3, 0.0]])
    raw[:, 7:11] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    raw[:, 11:14] = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    raw[:, 63:66] = raw[:, 1:4]
    raw[:, 66:69] = raw[:, 4:7]
    raw[:, 69:73] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    raw[:, 73:76] = torch.tensor([[-3.2, 0.35, 0.03], [3.2, -0.35, 0.03]])
    raw[:, 76:79] = torch.tensor([[-3.2, 0.15, 0.03], [3.2, -0.15, 0.03]])
    raw[:, 85:88] = torch.tensor([[-2.9, -0.05, 1.02], [2.9, 0.05, 1.02]])
    raw[:, 91:95] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    raw[:, 95:98] = torch.tensor([[3.5, 0.50, 0.655], [-3.5, -0.50, 0.655]])
    raw[:, 98:101] = torch.tensor([[-0.4, 0.2, 0.0], [0.4, -0.2, 0.0]])
    raw[:, 101:105] = torch.tensor([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    raw[:, 105:108] = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    raw[:, 108:111] = torch.tensor([[ball_x, -0.40, 2.15], [-ball_x, 0.40, 2.15]])
    raw[:, 111:114] = torch.tensor([[ball_vx, 0.45, 1.15], [-ball_vx, -0.45, 1.15]])
    raw[:, 114] = reset
    return raw


def test_continuous_intercept_parity_and_steep_clear_classification():
    # Batch: [0]=steep vertical high clear on own court (must be incoming & NOT serve!),
    #        [1]=true stationary serve drop on own court (must be is_serve=True),
    #        [2]=deep OOB long ball (must be should_hit=False)
    bp = torch.tensor(
        [
            [-5.2, 0.4, 3.2],
            [-2.4, 0.1, 1.05],
            [-1.5, 0.0, 2.5],
        ],
        dtype=torch.float32,
    )
    bv = torch.tensor(
        [
            [-0.45, 0.25, -4.8],  # steep slow high clear dropping near baseline!
            [0.0, 0.0, -0.1],     # true serve drop
            [-28.0, 0.0, 6.5],    # sails deep out behind -6.7m despite shuttle drag!
        ],
        dtype=torch.float32,
    )
    pxy = torch.tensor([[-3.4, 0.0], [-2.7, 0.1], [-3.4, 0.0]], dtype=torch.float32)
    pyaw = torch.zeros(3)
    arc = torch.tensor([-0.5, 0.3, 0.0])
    racket = torch.tensor([[-3.1, 0.0, 1.0], [-2.5, 0.1, 1.0], [-3.1, 0.0, 1.0]])

    ref = evaluate_continuous_intercept(bp, bv, pxy, pyaw, arc, v_reach=2.1, t_react=0.08)
    assert bool(ref["incoming"][0]) and (not bool(ref["is_serve"][0])) and bool(ref["should_hit"][0])
    assert bool(ref["is_serve"][1]) and bool(ref["should_hit"][1])
    assert not bool(ref["should_hit"][2])

    mod = V2ProContinuousIntercept(v_reach=2.1, t_react=0.08)
    l0_obj, should_hit, is_serve, land_xy, t_land = mod.step_front(bp, bv, racket, pxy, pyaw, torch.ones(3, dtype=torch.bool))
    p_star, t_star, slack_star, strip_flat, target_h_base, _, _, _ = mod.step_back(
        bp, bv, pxy, pyaw, should_hit, torch.tensor([[4.5, 1.0], [4.5, 0.0], [4.5, 0.0]]), arc
    )
    assert torch.equal(should_hit, ref["should_hit"])
    assert torch.equal(is_serve, ref["is_serve"])
    assert float((p_star - ref["p_star"]).abs().max()) < 1e-5
    assert float((t_star - ref["t_star"]).abs().max()) < 1e-5
    assert float((slack_star - ref["slack_star"]).abs().max()) < 1e-5
    assert float((strip_flat - ref["strip_flat"]).abs().max()) < 1e-5
    assert float((target_h_base - ref["target_h_base"]).abs().max()) < 1e-5
    assert float((l0_obj - ref["l0_obj"]).abs().max()) < 1e-5


def test_stage4_v2pro_torchscript_parity_symmetry_and_all_modes(tmp_path):
    torch.manual_seed(42)
    a2a = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, (256, 128), activation="elu").eval()
    a2b = V2ProStage2BFlatActor(action_dim=STAGE2B_ACTION_DIM).eval()
    a2c = V2ProStage2BFlatActor(action_dim=STAGE2C_ACTION_DIM).eval()
    hl76 = build_ln_mlp(76, 6, (256, 128)).eval()
    contract = V2ActionContract()

    cases = [
        ("rule_2b", RuleTacticalBrainV2Pro().eval(), None, None, (0.0, 0.0, 0.0)),
        ("coop_2b", CoopRallyBrainV2Pro().eval(), None, None, (0.0, 0.0, 0.0)),
        ("brain74_2c", V2ProBrainMLP().eval(), None, a2c, (0.25, 0.25, 0.25)),
        ("hl76_2c", None, hl76, a2c, (0.25, 0.25, 0.25)),
    ]
    for name, brain, hl_actor, res, scales in cases:
        pol = Stage4V2ProHierarchicalPolicy(
            stage2a_actor=a2a,
            stage2b_actor=a2b,
            brain_actor=brain,
            hl76_actor=hl_actor,
            contract=contract,
            residual_actor=res,
            v_reach=2.15,
            t_react=0.08,
            upper_residual_scale=scales[0],
            offset_residual_scale=scales[1],
            leg_residual_scale=scales[2],
        ).eval()
        ts = torch.jit.script(pol)
        pt_file = tmp_path / f"v2pro_{name}.pt"
        ts.save(str(pt_file))
        reloaded = torch.jit.load(str(pt_file), map_location="cpu").eval()

        raw0 = _make_symmetric_raw(reset=1.0)
        raw1 = _make_symmetric_raw(ball_x=1.5, ball_vx=-7.2, reset=0.0)
        with torch.no_grad():
            ye0, yt0 = pol(raw0), reloaded(raw0)
            ye1, yt1 = pol(raw1), reloaded(raw1)
        assert ye0.shape == (2, 23) and torch.isfinite(yt1).all()
        assert float((ye0 - yt0).abs().max()) < 1e-5, f"{name} step0 parity failed"
        assert float((ye1 - yt1).abs().max()) < 1e-5, f"{name} step1 parity failed"
        assert float((yt0[0] - yt0[1]).abs().max()) < 1e-5, f"{name} step0 sym180 failed"
        assert float((yt1[0] - yt1[1]).abs().max()) < 1e-5, f"{name} step1 sym180 failed"
        q_target_head = yt1[:, contract.head_idx] * contract.official_scale[contract.head_idx] + contract.default_q[contract.head_idx]
        assert float(q_target_head.abs().max()) < 1e-5


def test_triton_continuous_intercept_cuda_parity():
    from badmintonlab_game.be2e_v2pro import continuous_intercept_triton as cit

    if not (torch.cuda.is_available() and cit.HAS_TRITON):
        return
    torch.manual_seed(123)
    dev = torch.device("cuda")
    n = 1024
    bp = torch.stack(
        (
            torch.empty(n, device=dev).uniform_(-6.0, 5.5),
            torch.empty(n, device=dev).uniform_(-2.5, 2.5),
            torch.empty(n, device=dev).uniform_(0.2, 2.5),
        ),
        dim=-1,
    )
    bv = torch.stack(
        (
            torch.empty(n, device=dev).uniform_(-18.0, 4.0),
            torch.empty(n, device=dev).uniform_(-5.0, 5.0),
            torch.empty(n, device=dev).uniform_(-5.0, 8.0),
        ),
        dim=-1,
    )
    bv[:256] = torch.empty((256, 3), device=dev).uniform_(-0.2, 0.2)
    bp[:256, 0] = torch.empty(256, device=dev).uniform_(-4.5, -2.0)
    bp[:256, 2] = torch.empty(256, device=dev).uniform_(1.8, 2.6)
    pxy = torch.stack((torch.empty(n, device=dev).uniform_(-6.0, -1.0), torch.empty(n, device=dev).uniform_(-2.3, 2.3)), dim=-1)
    pyaw = torch.empty(n, device=dev).uniform_(-1.5, 1.5)
    arc = torch.empty(n, device=dev).uniform_(-1.0, 1.0)

    saved = cit.HAS_TRITON
    cit.HAS_TRITON = False
    ref = evaluate_continuous_intercept(bp, bv, pxy, pyaw, arc, v_reach=1.70, t_react=0.08)
    cit.HAS_TRITON = saved
    tri = evaluate_continuous_intercept(bp, bv, pxy, pyaw, arc, v_reach=1.70, t_react=0.08)
    for k in ("should_hit", "is_serve", "incoming", "any_valid", "any_reach"):
        assert torch.equal(ref[k], tri[k]), f"Triton bool mismatch on {k}"
    for k in ("l0_obj", "land_xy", "t_land", "p_star", "v_star", "t_star", "slack_star", "strip_flat", "target_h_base"):
        assert float((ref[k] - tri[k]).abs().max()) < 2e-5, f"Triton float mismatch on {k}"
