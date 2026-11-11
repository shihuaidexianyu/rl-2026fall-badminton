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
    def test_progress_is_independent_of_parallel_batch_size_and_reset_chunks(self):
        probabilities = []
        for count, chunks in ((32, 1), (4096, 1), (4096, 128)):
            sampler = CURRICULUM.LearningProgressSampler(2, "cpu")
            for rate in (0.0, 0.75):
                ids = torch.tensor([0] * (count // chunks) + [1] * (count // chunks))
                scores = torch.tensor([rate] * (count // chunks) + [0.0] * (count // chunks))
                for _ in range(chunks):
                    sampler.update(ids, scores)
                sampler.advance()
            self.assertGreater(float(sampler.progress[0]), 0)
            probabilities.append(sampler.probabilities.clone())
        # 快估计 0.15、慢估计 0.015，进步量 0.135；噪声底 0.02 按基础分布各分一半
        focus = (0.135 + 0.02 * 0.5) / (0.135 + 0.02)
        expected = torch.tensor([0.25 * 0.5 + 0.75 * focus, 0.25 * 0.5 + 0.75 * (1 - focus)])
        for probability in probabilities:
            torch.testing.assert_close(probability, expected)

    def test_noise_level_differences_do_not_take_over_the_distribution(self):
        sampler = CURRICULUM.LearningProgressSampler(4, "cpu")
        ids = torch.arange(4).repeat_interleave(32)
        sampler.update(ids, torch.full((128,), 0.65))
        sampler.advance()
        # 只有第 0 课的分数多了 0.025：快慢估计只差 0.0045，属于采样噪声量级
        sampler.update(ids, torch.cat((torch.full((32,), 0.675), torch.full((96,), 0.65))))
        sampler.advance()

        self.assertLess(float(sampler.probabilities[0]), 0.4)
        self.assertGreater(float(sampler.probabilities[0]), float(sampler.probabilities[1]))
        self.assertAlmostEqual(float(sampler.probabilities.sum()), 1.0, places=6)

    def test_regressing_lesson_is_sampled_more_not_less(self):
        sampler = CURRICULUM.LearningProgressSampler(2, "cpu")
        ids = torch.tensor([0] * 32 + [1] * 32)
        sampler.update(ids, torch.full((64,), 0.8))
        sampler.advance()
        sampler.update(ids, torch.tensor([0.2] * 32 + [0.8] * 32))
        sampler.advance()

        self.assertGreater(float(sampler.progress[0]), 0)
        self.assertGreater(float(sampler.probabilities[0]), float(sampler.probabilities[1]))

    def test_checkpoint_preserves_pending_samples_and_next_update(self):
        sampler = CURRICULUM.LearningProgressSampler(2, "cpu")
        sampler.update(torch.zeros(32, dtype=torch.long), torch.zeros(32))
        sampler.advance()
        sampler.update(torch.zeros(16, dtype=torch.long), torch.ones(16))
        restored = CURRICULUM.LearningProgressSampler(2, "cpu")
        restored.load_state_dict(sampler.state_dict())
        for instance in (sampler, restored):
            instance.update(torch.zeros(16, dtype=torch.long), torch.ones(16))
            instance.advance()
        for key, value in sampler.state_dict().items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, restored.state_dict()[key])

    def test_changed_course_requires_explicit_sampler_reset(self):
        sampler = CURRICULUM.LearningProgressSampler(2, "cpu", lessons=(0,))
        restored = CURRICULUM.LearningProgressSampler(2, "cpu", lessons=(1,))
        with self.assertRaisesRegex(ValueError, "reset_curriculum"):
            restored.load_state_dict(sampler.state_dict())

    def test_base_weights_keep_old_lessons_available(self):
        sampler = CURRICULUM.LearningProgressSampler(3, "cpu", base_weights=(2, 2, 1))
        sampler.update(torch.full((32,), 2, dtype=torch.long), torch.zeros(32))
        sampler.advance()
        sampler.update(torch.full((32,), 2, dtype=torch.long), torch.ones(32))
        sampler.advance()
        self.assertGreaterEqual(float(sampler.probabilities[0]), 0.1 - 1e-6)
        self.assertGreaterEqual(float(sampler.probabilities[1]), 0.1 - 1e-6)

    def test_starts_uniform_and_keeps_probability_for_every_lesson(self):
        sampler = CURRICULUM.LearningProgressSampler(4, torch.device("cpu"))

        torch.testing.assert_close(sampler.probabilities, torch.full((4,), 0.25))
        sampler.update(torch.tensor([0, 0]), torch.tensor([0.0, 0.5]))
        sampler.advance()

        torch.testing.assert_close(sampler.probabilities, torch.full((4,), 0.25))
        lesson_ids = torch.zeros(30, dtype=torch.long)
        sampler.update(lesson_ids, torch.ones(30))
        sampler.advance()

        self.assertAlmostEqual(float(sampler.probabilities.sum()), 1.0)
        self.assertTrue(torch.all(sampler.probabilities >= 0.25 / 4))

    def test_increasing_success_shifts_sampling_toward_progressing_lesson(self):
        sampler = CURRICULUM.LearningProgressSampler(2, torch.device("cpu"))
        lesson_ids = torch.tensor([0] * 32 + [1] * 32)

        sampler.update(lesson_ids, torch.zeros(64))
        sampler.advance()
        sampler.update(lesson_ids, torch.tensor([0.75] * 32 + [0.0] * 32))
        sampler.advance()

        self.assertGreater(float(sampler.progress[0]), float(sampler.progress[1]))
        self.assertGreater(float(sampler.probabilities[0]), float(sampler.probabilities[1]))
        self.assertGreater(float(sampler.probabilities[1]), 0.0)

    def test_no_new_observations_leave_distribution_unchanged(self):
        sampler = CURRICULUM.LearningProgressSampler(3, torch.device("cpu"))
        sampler.update(torch.tensor([0] * 32), torch.zeros(32))
        sampler.advance()
        probabilities = sampler.probabilities.clone()

        sampler.update(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.bool))
        sampler.advance()

        torch.testing.assert_close(sampler.probabilities, probabilities)

    def test_focused_curriculum_samples_only_selected_lessons_after_updates(self):
        sampler = CURRICULUM.LearningProgressSampler(16, torch.device("cpu"), lessons=(2, 5))
        expected = torch.zeros(16)
        expected[[2, 5]] = 0.5
        torch.testing.assert_close(sampler.probabilities, expected)
        lesson_ids = torch.tensor([2] * 32 + [5] * 32)

        sampler.update(lesson_ids, torch.zeros(64))
        sampler.advance()
        sampler.update(lesson_ids, torch.tensor([0.0] * 32 + [0.4] * 32))
        sampler.advance()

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
        sampler.advance()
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
        sampler.advance()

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
