"""Pipeline per-episode diagnostics ignore episodes without matching attempts."""

import importlib.util
import unittest
from pathlib import Path

import torch

PATH = Path(__file__).resolve().parents[1] / "code/metrics.py"
SPEC = importlib.util.spec_from_file_location("pipeline_metrics", PATH)
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)


class PipelineMetricsTest(unittest.TestCase):
    def test_failure_and_recovery_rates_weight_attempts_instead_of_reset_batches(self):
        first = {"Pipeline/count/episodes": torch.tensor(1), "Pipeline/count/hits": torch.tensor(3),
                 "Pipeline/count/faults": torch.tensor(3), "Pipeline/hit_failure/fault": torch.tensor(1.),
                 "Pipeline/count/issued_commands": torch.tensor(3),
                 "Pipeline/count/recovery_commands": torch.tensor(0),
                 "Pipeline/recovery_command_rate": torch.tensor(0.)}
        second = {"Pipeline/count/episodes": torch.tensor(9), "Pipeline/count/hits": torch.tensor(1),
                  "Pipeline/count/faults": torch.tensor(0), "Pipeline/hit_failure/fault": torch.tensor(0.),
                  "Pipeline/count/issued_commands": torch.tensor(1),
                  "Pipeline/count/recovery_commands": torch.tensor(1),
                  "Pipeline/recovery_command_rate": torch.tensor(1.)}
        actual = METRICS.aggregate_episode_info([first, second])
        torch.testing.assert_close(actual["Pipeline/hit_failure/fault"], torch.tensor(.75))
        torch.testing.assert_close(actual["Pipeline/recovery_command_rate"], torch.tensor(.25))

    def test_rollout_aggregation_sums_attempts_and_uses_all_lesson_keys(self):
        first = {"Pipeline/count/episodes": torch.tensor(1), "Pipeline/count/commands": torch.tensor(1),
                 "Pipeline/count/successful_commands": torch.tensor(0), "Pipeline/command_success_rate": torch.tensor(0.),
                 "Pipeline/success": torch.tensor(0.), "Pipeline/count/successful_episodes": torch.tensor(0)}
        second = {"Pipeline/count/episodes": torch.tensor(9), "Pipeline/count/commands": torch.tensor(18),
                  "Pipeline/count/successful_commands": torch.tensor(18), "Pipeline/command_success_rate": torch.tensor(1.),
                  "Pipeline/success": torch.tensor(1.), "Pipeline/count/successful_episodes": torch.tensor(9),
                  "Pipeline/lesson/S0a/count/episodes": torch.tensor(9),
                  "Pipeline/lesson/S0a/count/successes": torch.tensor(9),
                  "Pipeline/lesson/S0a/count/commands": torch.tensor(18),
                  "Pipeline/lesson/S0a/count/successful_commands": torch.tensor(18)}
        combined = METRICS.aggregate_episode_info([first, second])
        self.assertEqual(float(combined["Pipeline/count/episodes"]), 10)
        torch.testing.assert_close(combined["Pipeline/command_success_rate"], torch.tensor(18 / 19))
        torch.testing.assert_close(combined["Pipeline/success"], torch.tensor(.9))
        self.assertEqual(float(combined["Pipeline/lesson/S0a/success"]), 1.)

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
        torch.testing.assert_close(captured["Pipeline/success"], torch.tensor(1.0))

    def test_episode_info_preserves_manager_metrics(self):
        extras = {
            "log": {
                "Episode_Reward/task": torch.tensor(2.0),
                "Pipeline/success": torch.tensor(0.0),
            }
        }

        METRICS.publish_episode_info(extras, {"Pipeline/success": torch.tensor(1.0)})

        self.assertNotIn("log", extras)
        torch.testing.assert_close(extras["episode"]["Episode_Reward/task"], torch.tensor(2.0))
        torch.testing.assert_close(extras["episode"]["Pipeline/success"], torch.tensor(1.0))

    def test_movement_progress_starts_at_zero_even_for_short_commands(self):
        distances = torch.tensor([0.1, 0.5, 2.0])

        score = METRICS.movement_performance_score(distances, distances, torch.zeros(3))

        torch.testing.assert_close(score, torch.zeros(3))

    def test_movement_score_detects_approach_and_stability_before_success(self):
        score = METRICS.movement_performance_score(
            torch.tensor([1.0, 0.5, 0.25, 0.25, 1.5]),
            torch.ones(5),
            torch.tensor([0.0, 0.0, 0.0, 0.8, 0.0]),
        )

        self.assertEqual(float(score[0]), 0.0)
        self.assertGreater(float(score[1]), float(score[0]))
        self.assertGreater(float(score[2]), float(score[1]))
        self.assertGreater(float(score[3]), float(score[2]))
        self.assertEqual(float(score[4]), 0.0)

    def test_contact_quality_requires_contact_and_recognizes_independent_improvements(self):
        score = METRICS.contact_performance_score(
            valid_contact=torch.tensor([False, True, True, True]),
            time_error=torch.tensor([0.0, 0.16, 0.08, 0.08]),
            position_error=torch.full((4,), 0.1),
            angle_error=torch.tensor([0.0, 30.0, 30.0, 10.0]),
            magnitude_error=torch.full((4,), 1.0),
            legal_return=torch.zeros(4, dtype=torch.bool),
            direction_required=torch.ones(4, dtype=torch.bool),
            magnitude_required=torch.ones(4, dtype=torch.bool),
            legal_required=torch.ones(4, dtype=torch.bool),
        )

        self.assertEqual(float(score[0]), 0.0)
        self.assertGreater(float(score[1]), 0.0)
        self.assertGreater(float(score[2]), float(score[1]))
        self.assertGreater(float(score[3]), float(score[2]))

    def test_contact_score_ignores_properties_not_required_by_lesson(self):
        score = METRICS.contact_performance_score(
            valid_contact=torch.ones(2, dtype=torch.bool),
            time_error=torch.zeros(2),
            position_error=torch.zeros(2),
            angle_error=torch.tensor([0.0, 180.0]),
            magnitude_error=torch.tensor([0.0, 2.0]),
            legal_return=torch.tensor([True, False]),
            direction_required=torch.zeros(2, dtype=torch.bool),
            magnitude_required=torch.zeros(2, dtype=torch.bool),
            legal_required=torch.zeros(2, dtype=torch.bool),
        )

        torch.testing.assert_close(score, torch.ones(2))

    def test_racket_approach_and_actual_contact_improve_incomplete_command_scores(self):
        score = METRICS.command_performance_score(
            movement_quality=torch.full((3,), 0.5),
            racket_quality=torch.tensor([0.0, 0.8, 0.8]),
            contact_quality=torch.tensor([0.0, 0.0, 0.7]),
            require_hit=torch.ones(3, dtype=torch.bool),
            successful=torch.zeros(3, dtype=torch.bool),
        )

        self.assertGreater(float(score[1]), float(score[0]))
        self.assertGreater(float(score[2]), float(score[1]))
        self.assertTrue(torch.all(score <= 0.5))

    def test_partial_quality_is_distinct_from_complete_command_success(self):
        score = METRICS.command_performance_score(
            movement_quality=torch.ones(4),
            racket_quality=torch.ones(4),
            contact_quality=torch.ones(4),
            require_hit=torch.tensor([False, True, False, True]),
            successful=torch.tensor([False, False, True, True]),
        )

        torch.testing.assert_close(score, torch.tensor([0.5, 0.5, 1.0, 1.0]))

    def test_curriculum_score_averages_partial_commands_and_excludes_falls(self):
        score = METRICS.curriculum_performance_score(
            torch.tensor([0.6, 0.6, 0.4]),
            torch.tensor([0.7, 0.8, 0.5]),
            torch.tensor([2, 0, 1]),
            torch.tensor([False, False, True]),
        )

        torch.testing.assert_close(score, torch.tensor([0.35, 0.6, 0.0]))

    def test_strict_success_excludes_recovery_commands_from_expected_count(self):
        success = METRICS.strict_episode_success(
            torch.tensor([0.99, 0.99, 0.6]),
            torch.tensor([1, 2, 0]),
            torch.tensor([2, 2, 0]),
            torch.tensor([1, 0, 0]),
            torch.tensor([False, False, False]),
        )

        torch.testing.assert_close(success, torch.tensor([True, True, False]))
    def test_s1b_acceptance_keeps_all_four_hard_thresholds(self):
        passed = METRICS.s1b_acceptance(.55, .60, .60, .02)
        self.assertTrue(passed["passed"])
        cases = [
            (.549, .60, .60, .02, "travel_speed"),
            (.55, .599, .60, .02, "arrival_rate"),
            (.55, .60, .599, .02, "deadline_stable_rate"),
            (.55, .60, .60, .021, "fall_rate"),
        ]
        for speed, arrival, stable, fall, failed in cases:
            with self.subTest(failed=failed):
                result = METRICS.s1b_acceptance(speed, arrival, stable, fall)
                self.assertFalse(result[failed])
                self.assertFalse(result["passed"])

    def test_s1b_acceptance_rejects_non_finite_metrics(self):
        result = METRICS.s1b_acceptance(float("nan"), .8, .8, 0.0)
        self.assertFalse(result["travel_speed"])
        self.assertFalse(result["passed"])

    def test_continuous_success_requires_three_strict_hit_commands_and_episode_success(self):
        success = METRICS.continuous_multi_hit_success(
            torch.tensor([True, True, True, False]),
            torch.tensor([3, 2, 4, 3]),
        )

        torch.testing.assert_close(success, torch.tensor([True, False, True, False]))


if __name__ == "__main__":
    unittest.main()
