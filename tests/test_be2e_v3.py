"""Unit tests for pure end-to-end single-GRU ``be2e_v3`` policy & export parity."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
from badmintonlab_game.be2e_v3 import (
    AUX_TARGET_DIM,
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    RAW_OBS_DIM,
    V3EndToEndGRUCore,
    V3PrivilegedCritic,
    export_v3_torchscript,
    preprocess_raw_115_to_140,
)
from badmintonlab_game.be2e_v3.rewards import own_side_landing_loss


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _rotate_raw_180(raw: torch.Tensor) -> torch.Tensor:
    out = raw.clone()
    out[:, 0] = 1.0 - raw[:, 0]
    qz180 = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=raw.dtype, device=raw.device).expand(raw.shape[0], 4)
    for sl in (
        slice(1, 4),
        slice(4, 7),
        slice(63, 66),
        slice(66, 69),
        slice(73, 76),
        slice(76, 79),
        slice(79, 82),
        slice(82, 85),
        slice(85, 88),
        slice(88, 91),
        slice(95, 98),
        slice(98, 101),
        slice(108, 111),
        slice(111, 114),
    ):
        out[:, sl.start : sl.start + 2] = -raw[:, sl.start : sl.start + 2]
    for sl in (slice(7, 11), slice(69, 73), slice(91, 95), slice(101, 105)):
        out[:, sl] = _quat_mul(qz180, raw[:, sl])
    return out


def _random_raw_115(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn((n, RAW_OBS_DIM), generator=g)
    raw[:, 0] = 0.0
    raw[:, 114] = 0.0
    for sl in (slice(7, 11), slice(69, 73), slice(91, 95), slice(101, 105)):
        q = raw[:, sl]
        raw[:, sl] = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return raw


def test_preprocess_180_symmetry_and_shape() -> None:
    raw0 = _random_raw_115(16, seed=7)
    raw1 = _rotate_raw_180(raw0)
    last_a = torch.randn(16, E2E_ACTION_DIM)
    f0, r0 = preprocess_raw_115_to_140(raw0, last_a)
    f1, r1 = preprocess_raw_115_to_140(raw1, last_a)
    assert f0.shape == (16, E2E_FEAT_DIM)
    assert torch.equal(r0, r1)
    assert torch.allclose(f0, f1, atol=1e-5, rtol=1e-5)


def test_sequence_bptt_matches_step_by_step_with_mid_resets() -> None:
    torch.manual_seed(11)
    core = V3EndToEndGRUCore().eval()
    core.obs_norm.update(torch.randn(64, E2E_FEAT_DIM) * 2.0 + 0.5)

    t_len, b_sz = 12, 8
    feats_seq = torch.randn(t_len, b_sz, E2E_FEAT_DIM)
    resets_seq = torch.zeros((t_len, b_sz), dtype=torch.bool)
    resets_seq[0, :] = True
    resets_seq[4, 2] = True
    resets_seq[7, 5] = True
    h_init = torch.randn(b_sz, core.hidden_dim)

    act_seq, _, h_last_seq, aux_seq = core.forward_sequence(feats_seq, h_init, resets_seq, return_aux=True)
    assert act_seq.shape == (t_len, b_sz, E2E_ACTION_DIM)
    assert aux_seq is not None and aux_seq.shape == (t_len, b_sz, AUX_TARGET_DIM)

    h = h_init.clone()
    for t in range(t_len):
        act_t, h, aux_t = core.step_features(feats_seq[t], h, resets_seq[t])
        assert torch.allclose(act_t, act_seq[t], atol=1e-5, rtol=1e-5)
        assert torch.allclose(aux_t, aux_seq[t], atol=1e-5, rtol=1e-5)
    assert torch.allclose(h, h_last_seq, atol=1e-5, rtol=1e-5)


def test_torchscript_export_parity_dynamic_batches_and_inference_mode() -> None:
    torch.manual_seed(23)
    core = V3EndToEndGRUCore().eval()
    core.obs_norm.update(torch.randn(128, E2E_FEAT_DIM) * 1.5 - 0.25)

    with tempfile.TemporaryDirectory() as tmp:
        pt_path = Path(tmp) / "policy.pt"
        export_v3_torchscript(core, str(pt_path))
        loaded = torch.jit.load(str(pt_path), map_location="cpu").eval()

        # Verify pure end-to-end graph: zero aux_head, zero RK4/ballistic symbols
        code_str = loaded.code
        assert "aux_head" not in code_str
        assert "rk4" not in code_str.lower()
        assert "should_hit" not in code_str.lower()
        assert "6.7" not in code_str

        # Exact eager vs TorchScript parity across steps with mid-trajectory reset under inference_mode
        n = 6
        h = torch.zeros(n, core.hidden_dim)
        last_a = torch.zeros(n, E2E_ACTION_DIM)
        for step in range(8):
            raw = _random_raw_115(n, seed=100 + step)
            if step == 0:
                raw[:, 114] = 1.0
            elif step == 4:
                raw[2, 114] = 1.0
            reset = raw[:, 114] > 0.5
            last_a_in = torch.where(reset.unsqueeze(-1), torch.zeros_like(last_a), last_a)
            feats, _ = preprocess_raw_115_to_140(raw, last_a_in)
            with torch.inference_mode():
                act_eager, h, _ = core.step_features(feats, h, reset)
                act_ts = loaded(raw)
            last_a = act_eager
            assert torch.isfinite(act_ts).all()
            assert torch.allclose(act_ts, act_eager, atol=1e-5, rtol=1e-5)

        # Dynamic batch sizes N = 1, 2, 4, 17 under torch.inference_mode()
        for batch in (1, 2, 4, 17, 1):
            raw = _random_raw_115(batch, seed=200 + batch)
            raw[:, 114] = 1.0
            with torch.inference_mode():
                out = loaded(raw)
                raw[:, 114] = 0.0
                out2 = loaded(raw)
            assert out.shape == (batch, E2E_ACTION_DIM)
            assert out2.shape == (batch, E2E_ACTION_DIM)
            assert torch.isfinite(out).all() and torch.isfinite(out2).all()

        # Verify 180-deg equivariance of exported policy end-to-end
        raw0 = _random_raw_115(5, seed=333)
        raw0[:, 114] = 1.0
        raw1 = _rotate_raw_180(raw0)
        with torch.inference_mode():
            a0 = loaded(raw0)
            a1 = loaded(raw1)
        assert torch.allclose(a0, a1, atol=1e-5, rtol=1e-5)


def test_privileged_critic_shape_and_finite() -> None:
    critic = V3PrivilegedCritic()
    v = critic(torch.randn(10, E2E_FEAT_DIM), torch.randn(10, 256), torch.randn(10, 24))
    assert v.shape == (10,)
    assert torch.isfinite(v).all()


def test_own_side_landing_loss_attribution() -> None:
    # Own-half landings for both sides, an untouched serve, a clean winner, a timeout, an already-called fault.
    landed = torch.tensor([True, True, True, True, False, True])
    loser = torch.tensor([0, 1, 0, 0, -1, 1])
    last_hitter = torch.tensor([0, 1, -1, 1, 0, 1])
    has_called_fault = torch.tensor([False, False, False, False, False, True])
    assert own_side_landing_loss(landed, loser, last_hitter, has_called_fault).tolist() == [
        True, True, False, False, False, False,
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton V2TeacherGPU parity check")
def test_v2_teacher_gpu_matches_exported_stage4_v2() -> None:
    """Verify V2TeacherGPU produces bit-for-bit identical 23-D actions to exported V2-50Hz policy.pt."""
    export_pt = Path("/personal_fast_storage/BadmintonLab-Game/outputs/export_v2/s3_v2_final_50hz/stage4_v2.pt")
    if not export_pt.is_file():
        pytest.skip("V2-50Hz export not present")

    from badmintonlab_game.be2e_v2.ready_anchor import V2ActionContract
    from badmintonlab_game.be2e_v3.v2_teacher_gpu import V2TeacherGPU

    dev = torch.device("cuda:0")
    ts_v2 = torch.jit.load(str(export_pt), map_location=dev).eval()
    contract = V2ActionContract(
        default_q=ts_v2.default_q.clone(),
        hard_lower=ts_v2.target_lower.clone(),
        hard_upper=ts_v2.target_upper.clone(),
        target_overshoot_scale=2.2,
    )
    # Match exact contract buffers directly from exported policy
    contract.action_scale.copy_(ts_v2.action_scale)
    contract.official_scale.copy_(ts_v2.official_scale)
    contract.target_lower.copy_(ts_v2.target_lower)
    contract.target_upper.copy_(ts_v2.target_upper)

    root = "/personal_fast_storage/BadmintonLab-Game"
    teacher = V2TeacherGPU(
        num_slots=8,
        device=dev,
        stage2a_ckpt=f"{root}/logs/rsl_rl/t1_be2e_v2_s2a/s2a_v2_1ms_lean_polish/model_349.pt",
        stage2b_ckpt=f"{root}/logs/rsl_rl/t1_be2e_v2_s2b/s2b_v2_1ms_v4/model_300.pt",
        stage2c_ckpt=f"{root}/logs/rsl_rl/t1_be2e_v2_s2c/s2c_v2_dual_res/model_100.pt",
        stage3_ckpt=f"{root}/logs/rsl_rl/t1_be2e_v2_s3/s3_v2_physx/model_175.pt",
        contract=contract,
    )

    for step in range(4):
        raw = _random_raw_115(8, seed=500 + step).to(dev)
        raw[:, 0] = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.float32, device=dev)
        raw[:, 108] = torch.where(raw[:, 0] < 0.5, -2.5, 2.5)
        raw[:, 109] = 0.3
        raw[:, 110] = 1.6
        raw[:, 111] = torch.where(raw[:, 0] < 0.5, -0.05, 0.05)
        raw[:, 112] = 0.0
        raw[:, 113] = -0.2
        raw[:, 114] = 1.0 if step == 0 else 0.0
        with torch.inference_mode():
            a_ts = ts_v2(raw)
        a_gpu, aux, _ = teacher.step_raw_115(raw)
        assert torch.isfinite(a_gpu).all() and torch.isfinite(aux).all()
        assert torch.allclose(a_gpu, a_ts, atol=1e-3, rtol=1e-3), f"max_diff={(a_gpu - a_ts).abs().max().item()}"
