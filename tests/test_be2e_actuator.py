"""Pure-PyTorch unit tests for Stage 0 speedups: FastDelayBuffer parity & GPU grounded_root_height parity."""

from __future__ import annotations

import torch
from badmintonlab_game.skill.kinematics import T1Kinematics, grounded_root_height, grounded_root_height_fast


def test_fast_delay_buffer_matches_reference_semantics():
    # Inline pure-torch reference identical to Isaac Lab's CircularBuffer + DelayBuffer
    # (no Isaac Sim app needed!)
    from badmintonlab_game.be2e.fast_delay_buffer import FastDelayBuffer

    max_delay = 40
    batch = 64
    joints = 6
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    buf = FastDelayBuffer(max_delay, batch, dev)

    gen = torch.Generator(device="cpu").manual_seed(123)
    lags = torch.randint(10, 41, (batch,), generator=gen, dtype=torch.long).to(dev)
    buf.set_time_lag(lags)

    # Maintain naive Python-list history per env as exact oracle
    hist: list[list[torch.Tensor]] = [[] for _ in range(batch)]

    for step in range(200):
        # Random partial reset every 37 steps
        if step in (37, 91, 145):
            rids = torch.arange(0, batch, 3, device=dev)
            new_lags = torch.randint(10, 41, (len(rids),), generator=gen, dtype=torch.long).to(dev)
            buf.set_time_lag(new_lags, rids)
            buf.reset(rids)
            lags[rids] = new_lags
            for i in rids.tolist():
                hist[i].clear()

        x = torch.randn((batch, joints), generator=gen).to(dev)
        out = buf.compute(x)
        for i in range(batch):
            hist[i].append(x[i].clone())
            k = min(int(lags[i].item()), len(hist[i]) - 1)
            expected = hist[i][-1 - k]
            assert torch.allclose(out[i], expected, atol=1e-6), f"mismatch step={step} env={i}"


def test_grounded_root_height_fast_matches_float64_cpu():
    fk = T1Kinematics()
    joint_names = fk.revolute
    n = 256
    gen = torch.Generator().manual_seed(7)
    q = (torch.rand((n, len(joint_names)), generator=gen) * 2.0 - 1.0) * 0.25
    # Small roll/pitch + full yaw rotation matrices
    yaw = (torch.rand(n, generator=gen) * 2.0 - 1.0) * 3.14159
    c, s = yaw.cos(), yaw.sin()
    rot = torch.zeros((n, 3, 3))
    rot[:, 0, 0] = c
    rot[:, 0, 1] = -s
    rot[:, 1, 0] = s
    rot[:, 1, 1] = c
    rot[:, 2, 2] = 1.0

    ref = grounded_root_height(fk, q, joint_names, rot)
    fast_cpu = grounded_root_height_fast(fk, q, joint_names, rot)
    assert (fast_cpu - ref).abs().max().item() < 1e-4

    if torch.cuda.is_available():
        fast_gpu = grounded_root_height(fk, q.cuda(), joint_names, rot.cuda()).cpu()
        assert (fast_gpu - ref).abs().max().item() < 1e-4
