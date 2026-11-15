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

    def test_goal_aggregation_uses_matching_samples_and_episode_counts(self):
        first = {
            "issued_episodes": 1, "initial_distance_sum": .5, "final_distance_sum": .1,
            "arrived_before_deadline": 1, "deadline_stable": 0,
            "grounded_speed_sum": 20, "grounded_samples": 100,
            "moving_steps": 100, "root_speed_sum": 20,
            "moving_grounded_speed_sum": 10, "moving_grounded_samples": 100,
            "single_support_steps": 80, "double_support_steps": 10,
            "moving_episodes": 1, "moving_duration_sum": 2,
        }
        second = {
            "issued_episodes": 9, "initial_distance_sum": 9, "final_distance_sum": 1.8,
            "arrived_before_deadline": 3, "deadline_stable": 2,
            "grounded_speed_sum": 18, "grounded_samples": 900,
            "moving_steps": 10, "root_speed_sum": 9,
            "moving_grounded_speed_sum": 2, "moving_grounded_samples": 2,
            "single_support_steps": 2, "double_support_steps": 4,
            "moving_episodes": 9, "moving_duration_sum": .2,
        }
        batches = [{f"Goal/count/{key}": torch.tensor(value) for key, value in batch.items()}
                   for batch in (first, second)]
        # Batch means intentionally differ from the correct raw-sample aggregate.
        for batch in batches:
            batch["Goal/moving_root_speed_m_s"] = torch.tensor(99.)
            batch["Goal/moving_grounded_foot_speed_m_s"] = torch.tensor(99.)
            batch["Goal/final_distance_m"] = torch.tensor(99.)

        combined = METRICS.aggregate_episode_info(batches)

        expected = {
            "initial_distance_m": .95, "final_distance_m": .19, "progress_m": .76,
            "arrived_before_deadline_rate": .4, "deadline_stable_rate": .2,
            "grounded_foot_speed_m_s": 38/1000,
            "moving_root_speed_m_s": 29/110,
            "moving_grounded_foot_speed_m_s": 12/102,
            "moving_single_support_fraction": 82/110,
            "moving_double_support_fraction": 14/110,
            "moving_duration_s": .22, "moving_steps": 11,
            "moving_grounded_contact_samples": 10.2,
        }
        for metric, value in expected.items():
            with self.subTest(metric=metric):
                torch.testing.assert_close(combined[f"Goal/{metric}"], torch.tensor(value, dtype=torch.float32))
        self.assertEqual(float(combined["Goal/count/moving_steps"]), 110)

        # The same raw data must give the same result regardless of reset grouping.
        one_batch = {key: sum(batch[key] for batch in batches) for key in batches[0] if "/count/" in key}
        regrouped = METRICS.aggregate_episode_info([one_batch])
        for metric in expected:
            torch.testing.assert_close(combined[f"Goal/{metric}"], regrouped[f"Goal/{metric}"])

    def test_goal_aggregation_handles_no_issued_commands_or_movement_samples(self):
        counts = {
            "issued_episodes": 0, "initial_distance_sum": 0, "final_distance_sum": 0,
            "arrived_before_deadline": 0, "deadline_stable": 0,
            "grounded_speed_sum": 0, "grounded_samples": 0,
            "moving_steps": 0, "root_speed_sum": 0,
            "moving_grounded_speed_sum": 0, "moving_grounded_samples": 0,
            "single_support_steps": 0, "double_support_steps": 0,
            "moving_episodes": 0, "moving_duration_sum": 0,
        }
        combined = METRICS.aggregate_episode_info([
            {f"Goal/count/{key}": torch.tensor(value) for key, value in counts.items()}
        ])

        for key, value in combined.items():
            with self.subTest(metric=key):
                self.assertTrue(torch.isfinite(value))
                self.assertEqual(float(value), 0.)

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
