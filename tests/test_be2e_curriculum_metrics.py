"""L4 curriculum reporting must preserve separate single-shot and rally denominators."""

from __future__ import annotations

import torch
from badmintonlab_game.be2e.skill_ladder import l4_sample_metrics


def test_l4_metrics_separate_single_and_rally_samples_and_legal_lengths():
    metrics = l4_sample_metrics(
        ep_level=torch.tensor([4, 4, 4, 4, 3]),
        single_mask=torch.tensor([True, False, True, False, True]),
        rally_mask=torch.tensor([False, True, False, True, False]),
        passed=torch.tensor([True, True, False, False, True]),
        rally_legal_shots=torch.tensor([0, 2, 0, 0, 4]),
        max_rally_shots=4,
    )
    assert metrics["Skill/L4_single_samples"].item() == 2.0
    assert metrics["Skill/L4_rally_samples"].item() == 2.0
    assert metrics["Skill/L4_single_pass"].item() == 0.5
    assert metrics["Skill/L4_rally_pass"].item() == 0.5
    assert metrics["Skill/L4_rally_legal_shots"].item() == 1.0
    assert metrics["Skill/L4_rally_len_0_rate"].item() == 0.5
    assert metrics["Skill/L4_rally_len_1_rate"].item() == 0.0
    assert metrics["Skill/L4_rally_len_2_rate"].item() == 0.5
    assert metrics["Skill/L4_rally_len_3_rate"].item() == 0.0
    assert metrics["Skill/L4_rally_len_4_rate"].item() == 0.0


def test_l4_metrics_keep_zero_denominators_explicit_without_nan_rates():
    metrics = l4_sample_metrics(
        ep_level=torch.tensor([2, 3]),
        single_mask=torch.tensor([True, True]),
        rally_mask=torch.tensor([False, False]),
        passed=torch.tensor([True, True]),
        rally_legal_shots=torch.tensor([4, 4]),
    )
    assert metrics["Skill/L4_single_samples"].item() == 0.0
    assert metrics["Skill/L4_rally_samples"].item() == 0.0
    assert "Skill/L4_single_pass" not in metrics
    assert "Skill/L4_rally_legal_shots" not in metrics
