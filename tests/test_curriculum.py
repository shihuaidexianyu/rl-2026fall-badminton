"""The lesson sampler follows measured progress while retaining exploration."""

import importlib.util
import unittest
from pathlib import Path

import torch

PATH = (
    Path(__file__).resolve().parents[1]
    / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/curriculum.py"
)
SPEC = importlib.util.spec_from_file_location("pipeline_curriculum", PATH)
CURRICULUM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CURRICULUM)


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


if __name__ == "__main__":
    unittest.main()
