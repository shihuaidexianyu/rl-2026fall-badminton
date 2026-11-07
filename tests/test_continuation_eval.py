"""连续考题统计必须把同一控制步发生的摔倒计为失败。"""

import unittest

import torch
from badmintonlab_game.tasks.manager_based.badmintonlab_game.continuation_metrics import (
    record_exam_resets,
    summarize_continuation,
)


class ContinuationMetricsTest(unittest.TestCase):
    def test_fall_is_recorded_even_if_trial_was_marked_done(self):
        done = torch.tensor([True, False])
        fell = torch.tensor([False, False])
        record_exam_resets(torch.tensor([0, 1]), torch.tensor([True, False]), done, fell)
        self.assertEqual(fell.tolist(), [True, False])
        self.assertEqual(done.tolist(), [True, True])

    def test_success_rates_count_a_fall_as_failure(self):
        records = {
            "ok": torch.tensor([[True, True]]),
            "fell": torch.tensor([True]),
            "seen": torch.tensor([[True, True]]),
            "valid": torch.tensor([[True, True]]),
            "lead": torch.tensor([[0.5, 0.5]]),
            "budget": torch.tensor([[1.5, 1.5]]),
            "energy": torch.tensor([1.0]),
            "racket_std": torch.tensor([[0.1, 0.1]]),
            "racket_distance": torch.tensor([[0.2, 0.2]]),
        }
        plan = {"rows": torch.tensor([[0, 0, 0, 0, 1, 1.5]]), "conditions": [{"turn": "前"}]}

        overall = summarize_continuation(records, plan)["overall"]

        self.assertEqual(overall["pair_success"], 0.0)
        self.assertEqual(overall["first_success"], 0.0)
        self.assertEqual(overall["second_success"], 0.0)
        self.assertEqual(overall["fall_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
