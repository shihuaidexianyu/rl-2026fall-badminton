"""The lesson sampler follows measured progress while retaining exploration."""

import importlib.util
import unittest
from pathlib import Path

import torch

PATH = Path(__file__).resolve().parents[1] / "code/curriculum.py"
SPEC = importlib.util.spec_from_file_location("pipeline_curriculum", PATH)
CURRICULUM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CURRICULUM)
METRICS_SPEC = importlib.util.spec_from_file_location("pipeline_metrics", PATH.parent / "metrics.py")
METRICS = importlib.util.module_from_spec(METRICS_SPEC)
METRICS_SPEC.loader.exec_module(METRICS)


class LearningProgressSamplerTest(unittest.TestCase):
    def test_starts_uniform_and_keeps_probability_for_every_lesson(self):
        sampler = CURRICULUM.LearningProgressSampler(4, torch.device("cpu"))

        torch.testing.assert_close(sampler.probabilities, torch.full((4,), 0.25))
        sampler.update(torch.tensor([0, 0]), torch.tensor([0.0, 0.5]))

        torch.testing.assert_close(sampler.probabilities, torch.full((4,), 0.25))
        lesson_ids = torch.zeros(30, dtype=torch.long)
        sampler.update(lesson_ids, torch.ones(30))

        self.assertAlmostEqual(float(sampler.probabilities.sum()), 1.0)
        self.assertTrue(torch.all(sampler.probabilities >= 0.25 / 4))

    def test_increasing_success_shifts_sampling_toward_progressing_lesson(self):
        sampler = CURRICULUM.LearningProgressSampler(2, torch.device("cpu"))
        lesson_ids = torch.tensor([0] * 32 + [1] * 32)

        sampler.update(lesson_ids, torch.zeros(64))
        sampler.update(lesson_ids, torch.tensor([0.75] * 32 + [0.0] * 32))

        self.assertGreater(float(sampler.progress[0]), float(sampler.progress[1]))
        self.assertGreater(float(sampler.probabilities[0]), float(sampler.probabilities[1]))
        self.assertGreater(float(sampler.probabilities[1]), 0.0)

    def test_no_new_observations_leave_distribution_unchanged(self):
        sampler = CURRICULUM.LearningProgressSampler(3, torch.device("cpu"))
        sampler.update(torch.tensor([0] * 32), torch.zeros(32))
        probabilities = sampler.probabilities.clone()

        sampler.update(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.bool))

        torch.testing.assert_close(sampler.probabilities, probabilities)

    def test_focused_curriculum_samples_only_selected_lessons_after_updates(self):
        sampler = CURRICULUM.LearningProgressSampler(16, torch.device("cpu"), lessons=(2, 5))
        expected = torch.zeros(16)
        expected[[2, 5]] = 0.5
        torch.testing.assert_close(sampler.probabilities, expected)
        lesson_ids = torch.tensor([2] * 32 + [5] * 32)

        sampler.update(lesson_ids, torch.zeros(64))
        sampler.update(lesson_ids, torch.tensor([0.0] * 32 + [0.4] * 32))

        self.assertAlmostEqual(float(sampler.probabilities.sum()), 1.0)
        self.assertGreater(float(sampler.probabilities[5]), float(sampler.probabilities[2]))
        self.assertGreaterEqual(float(sampler.probabilities[2]), 0.25 / 2)
        self.assertEqual(int(torch.count_nonzero(sampler.probabilities)), 2)
        samples = sampler.sample(512)
        self.assertTrue(torch.all((samples == 2) | (samples == 5)))

    def test_partial_movement_progress_changes_sampling_without_complete_success(self):
        sampler = CURRICULUM.LearningProgressSampler(2, torch.device("cpu"))
        lesson_ids = torch.tensor([0] * 32 + [1] * 32)
        unsuccessful = torch.zeros(64, dtype=torch.bool)
        sampler.update(lesson_ids, torch.zeros(64))
        movement_quality = METRICS.movement_performance_score(
            torch.tensor([0.5] * 32 + [1.0] * 32), torch.ones(64), torch.zeros(64)
        )
        command_scores = METRICS.command_performance_score(
            movement_quality, torch.zeros(64), torch.zeros(64), unsuccessful, unsuccessful
        )
        episode_scores = METRICS.curriculum_performance_score(
            torch.zeros(64), command_scores, torch.ones(64), unsuccessful
        )

        sampler.update(lesson_ids, episode_scores)

        self.assertGreater(float(sampler.progress[0]), 0.0)
        self.assertGreater(float(sampler.probabilities[0]), float(sampler.probabilities[1]))
        self.assertGreaterEqual(float(sampler.probabilities[1]), 0.25 / 2)
    def test_fixed_base_weights_support_explicit_replay(self):
        sampler = CURRICULUM.LearningProgressSampler(
            4,
            torch.device("cpu"),
            exploration=1.0,
            lessons=(0, 1, 2),
            base_weights=(0.2, 0.2, 0.6, 0.0),
        )

        torch.testing.assert_close(sampler.probabilities, torch.tensor([0.2, 0.2, 0.6, 0.0]))
        sampler.update(torch.tensor([2] * 32), torch.ones(32))
        torch.testing.assert_close(sampler.probabilities, torch.tensor([0.2, 0.2, 0.6, 0.0]))

    def test_base_weights_respect_the_selected_lesson_subset(self):
        sampler = CURRICULUM.LearningProgressSampler(
            4,
            torch.device("cpu"),
            exploration=1.0,
            lessons=(1, 2),
            base_weights=(1.0, 1.0, 3.0, 0.0),
        )

        torch.testing.assert_close(sampler.probabilities, torch.tensor([0.0, 0.25, 0.75, 0.0]))


if __name__ == "__main__":
    unittest.main()
