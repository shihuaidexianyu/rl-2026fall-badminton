"""CPU unit tests for production bit-exact TorchScript ``Stage4V2ProHierarchicalPolicy``."""

from __future__ import annotations

import torch

from badmintonlab_game.be2e.network import build_ln_mlp
from badmintonlab_game.be2e_v2.obs_2b import STAGE2B_ACTION_DIM, STAGE2C_ACTION_DIM
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, V2ActionContract
from badmintonlab_game.be2e_v2pro.networks import V2ProBrainMLP, V2ProStage2BFlatActor
from badmintonlab_game.be2e_v2pro.stage4_v2pro_policy import (
    RuleTacticalBrainV2Pro,
    Stage4V2ProHierarchicalPolicy,
)


def _make_symmetric_raw(ball_x: float = 2.0, ball_vx: float = -7.5, reset: float = 1.0) -> torch.Tensor:
    raw = torch.zeros((2, 115), dtype=torch.float32)
    raw[:, 0] = torch.tensor([0.0, 1.0])
    raw[:, 1:4] = torch.tensor([[-3.2, 0.25, 0.655], [3.2, -0.25, 0.655]])
    raw[:, 11:14] = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    raw[:, 63:66] = raw[:, 1:4]
    raw[:, 69:73] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    raw[:, 73:76] = torch.tensor([[-3.2, 0.35, 0.03], [3.2, -0.35, 0.03]])
    raw[:, 76:79] = torch.tensor([[-3.2, 0.15, 0.03], [3.2, -0.15, 0.03]])
    raw[:, 85:88] = torch.tensor([[-2.9, -0.05, 1.02], [2.9, 0.05, 1.02]])
    raw[:, 91:95] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    raw[:, 95:98] = torch.tensor([[3.5, 0.50, 0.655], [-3.5, -0.50, 0.655]])
    raw[:, 105:108] = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    raw[:, 108:111] = torch.tensor([[ball_x, -0.40, 2.15], [-ball_x, 0.40, 2.15]])
    raw[:, 111:114] = torch.tensor([[ball_vx, 0.45, 1.15], [-ball_vx, -0.45, 1.15]])
    raw[:, 114] = reset
    return raw


def test_stage4_v2pro_torchscript_parity_symmetry_and_dual_residual(tmp_path):
    torch.manual_seed(42)
    a2a = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, (256, 128), activation="elu").eval()
    a2b = V2ProStage2BFlatActor(action_dim=STAGE2B_ACTION_DIM).eval()
    a2c = V2ProStage2BFlatActor(action_dim=STAGE2C_ACTION_DIM).eval()
    contract = V2ActionContract()

    for brain, res, scales in (
        (RuleTacticalBrainV2Pro().eval(), None, (0.0, 0.0, 0.0)),
        (V2ProBrainMLP().eval(), a2c, (0.25, 0.25, 0.25)),
    ):
        pol = Stage4V2ProHierarchicalPolicy(
            stage2a_actor=a2a,
            stage2b_actor=a2b,
            brain_actor=brain,
            contract=contract,
            residual_actor=res,
            upper_residual_scale=scales[0],
            offset_residual_scale=scales[1],
            leg_residual_scale=scales[2],
        ).eval()
        ts = torch.jit.script(pol)
        pt_file = tmp_path / f"v2pro_{'2c' if res is not None else '2b'}.pt"
        ts.save(str(pt_file))
        reloaded = torch.jit.load(str(pt_file), map_location="cpu").eval()

        raw0 = _make_symmetric_raw(reset=1.0)
        raw1 = _make_symmetric_raw(ball_x=1.5, ball_vx=-7.2, reset=0.0)
        with torch.no_grad():
            ye0, yt0 = pol(raw0), reloaded(raw0)
            ye1, yt1 = pol(raw1), reloaded(raw1)
        assert ye0.shape == (2, 23) and torch.isfinite(yt1).all()
        assert float((ye0 - yt0).abs().max()) < 1e-5
        assert float((ye1 - yt1).abs().max()) < 1e-5
        assert float((yt0[0] - yt0[1]).abs().max()) < 1e-5
        assert float((yt1[0] - yt1[1]).abs().max()) < 1e-5
        # Head joint physical targets strictly zeroed (matches HEAD_JOINT_INDICES in official T1 ordering)
        q_target_head = yt1[:, contract.head_idx] * contract.official_scale[contract.head_idx] + contract.default_q[contract.head_idx]
        assert float(q_target_head.abs().max()) < 1e-5
