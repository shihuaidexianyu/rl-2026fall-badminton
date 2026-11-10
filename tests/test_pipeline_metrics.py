"""Pipeline per-episode diagnostics ignore episodes without matching attempts."""

import importlib.util
import unittest
from pathlib import Path

import torch

PATH = (
    Path(__file__).resolve().parents[1]
    / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/pipeline_metrics.py"
)
SPEC = importlib.util.spec_from_file_location("pipeline_metrics", PATH)
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)


class PipelineMetricsTest(unittest.TestCase):
    def test_mean_is_per_episode_and_excludes_empty_denominators(self):
        rate = METRICS.masked_mean_rate(torch.tensor([1, 0, 3]), torch.tensor([2, 0, 4]))
        torch.testing.assert_close(rate, torch.tensor(0.625))

    def test_empty_attempts_produce_zero(self):
        rate = METRICS.masked_mean_rate(torch.zeros(3), torch.zeros(3))
        torch.testing.assert_close(rate, torch.tensor(0.0))

    def test_episode_info_is_published_once_without_mutating_previous_snapshot(self):
        extras = {"log": {"Pipeline/success": torch.tensor(0.0)}}
        first = {"Pipeline/success": torch.tensor(1.0)}

        METRICS.publish_episode_info(extras, first)
        captured = extras["episode"]
        METRICS.publish_episode_info(extras, None)

        self.assertNotIn("episode", extras)
        self.assertNotIn("log", extras)
        self.assertIs(captured, first)
        torch.testing.assert_close(captured["Pipeline/success"], torch.tensor(1.0))

    def test_curriculum_score_keeps_partial_progress_and_excludes_falls(self):
        score = METRICS.curriculum_performance_score(
            torch.tensor([0.6, 0.6, 0.4]),
            torch.tensor([1, 1, 0]),
            torch.tensor([2, 0, 1]),
            torch.tensor([False, False, True]),
        )

        torch.testing.assert_close(score, torch.tensor([0.5, 0.6, 0.0]))

    def test_strict_success_excludes_recovery_commands_from_expected_count(self):
        success = METRICS.strict_episode_success(
            torch.tensor([0.99, 0.99, 0.6]),
            torch.tensor([1, 2, 0]),
            torch.tensor([2, 2, 0]),
            torch.tensor([1, 0, 0]),
            torch.tensor([False, False, False]),
        )

        torch.testing.assert_close(success, torch.tensor([True, True, False]))


if __name__ == "__main__":
    unittest.main()
