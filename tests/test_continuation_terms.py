"""防止时间奖励和连续成功奖励被失败/瞬时到位钻空子。无需启动仿真器。"""

import importlib.util
import unittest
from pathlib import Path

import torch

PATH = (
    Path(__file__).resolve().parents[1]
    / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/continuation_terms.py"
)
SPEC = importlib.util.spec_from_file_location("continuation_terms", PATH)
TERMS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TERMS)


class RewardsTest(unittest.TestCase):
    def test_failed_arrival_never_receives_early_bonus(self):
        score = TERMS.early_ready_score(
            torch.tensor([False, True, True, True]), torch.tensor([1.5, 0.1, 0.25, 1.0]), torch.full((4,), 2.0), 0.25
        )
        torch.testing.assert_close(score, torch.tensor([0.0, 0.0, 0.0, 0.75 / 1.75]))

    def test_bonus_is_normalized_and_bounded(self):
        score = TERMS.early_ready_score(
            torch.ones(3, dtype=torch.bool), torch.tensor([2.0, 20.0, 0.25]), torch.tensor([2.0, 2.0, 0.25]), 0.25
        )
        torch.testing.assert_close(score, torch.tensor([1.0, 1.0, 0.0]))

    def test_pair_requires_both_successes_and_active_pair(self):
        first = torch.tensor([False, True, True, True])
        second = torch.tensor([True, False, True, True])
        active = torch.tensor([True, True, False, True])
        self.assertEqual(TERMS.paired_success(first, second, active).tolist(), [False, False, False, True])


if __name__ == "__main__":
    unittest.main()
