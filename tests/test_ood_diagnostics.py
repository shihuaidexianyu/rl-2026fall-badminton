from __future__ import annotations

import torch
from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUCore
from badmintonlab_game.be2e_v3.ood_diagnostics import (
    donor_action_disagreement,
    feature_ood_stats,
    hidden_initialization_sensitivity,
)


def test_feature_ood_stats_masks_padding_and_ranks_dimensions() -> None:
    features = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 4.0, -2.0],
            [100.0, 100.0, 100.0],
        ]
    )
    mask = torch.tensor([True, True, False])

    stats = feature_ood_stats(
        features,
        torch.zeros(3),
        torch.ones(3),
        mask=mask,
        top_k=2,
    )

    assert stats["steps"] == 2
    assert stats["max_abs_z"] == 4.0
    assert abs(stats["fraction_z_gt3"] - 1.0 / 6.0) < 1e-6
    assert stats["top_dimensions"][0]["index"] == 1
    assert stats["step_rms_max"] > stats["step_rms_mean"]


def test_feature_ood_empty_and_nonfinite_samples_are_explicit() -> None:
    stats = feature_ood_stats(
        torch.tensor([[float("nan"), 0.0], [0.0, 0.0]]),
        torch.zeros(2),
        torch.ones(2),
        mask=torch.tensor([True, False]),
    )
    assert stats["steps"] == 0
    assert stats["nonfinite_steps"] == 1
    assert stats["top_dimensions"] == []


def test_donor_disagreement_uses_identical_states_and_mask() -> None:
    a = torch.tensor([[0.0, 0.0], [1.0, 1.0], [100.0, 100.0]])
    b = torch.tensor([[0.0, 0.0], [-1.0, -1.0], [-100.0, -100.0]])
    c = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])

    stats = donor_action_disagreement(
        {"v2": a, "v7": b, "v8": c},
        mask=torch.tensor([True, True, False]),
    )

    assert stats["pairs"] == 3
    assert stats["rms_mean"] > 0.0
    assert stats["rms_max"] == 2.0
    assert donor_action_disagreement({"v8": a})["pairs"] == 0


def test_hidden_initialization_sensitivity_measures_history_not_new_inputs() -> None:
    torch.manual_seed(3)
    actor = V3EndToEndGRUCore(hidden_dim=8)
    features = torch.randn(6, 2, 140)
    resets = torch.zeros(6, 2, dtype=torch.bool)
    h_zero = torch.zeros(2, 8)
    h_random = torch.randn(2, 8)

    changed = hidden_initialization_sensitivity(actor, features, resets, h_zero, h_random)
    same = hidden_initialization_sensitivity(actor, features, resets, h_zero, h_zero)

    assert changed["steps"] == 12
    assert changed["action_rms"] > 0.0
    assert same["action_rms"] == 0.0
    assert same["action_max"] == 0.0
