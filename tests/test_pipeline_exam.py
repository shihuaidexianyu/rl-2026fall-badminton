"""Pipeline v4正式考试身份、固定窗口和S0b回归门禁。"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pipeline_exam_gate_test', ROOT / 'scripts/rsl_rl/pipeline_exam.py')
exam = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = exam
SPEC.loader.exec_module(exam)


def formal_report(lesson=1, hold=60., seed=71111, checkpoint='/safe/candidate.pt'):
    rows = []
    groups = {}
    for cell in range(36):
        values = []
        for rep in range(20):
            row = dict(id=cell * 20 + rep, success=True, fall=False, unfinished=False,
                       window_complete=True, elapsed=hold, hold_total_steps=round(hold / .02),
                       hold_good_steps=round(hold / .02), max_bad_streak=0, max_hold_error=.01)
            rows.append(row)
            values.append(row)
        groups[str(cell)] = dict(n=20, success_rate=1., wilson95=[1., 1.], mean_hold_quality=1.,
                                max_bad_streak_s=0., max_hold_error_m=.01)
    expected = dict(exam_id=f'exam-{lesson}-{seed}-{hold}', lesson=lesson, seed=seed, hold_s=hold,
                    checkpoint=checkpoint, checkpoint_sha256='c' * 64, source_sha256={'train.py': 'a' * 64},
                    policy_interface='unified_command_206_238_v4', manifest_sha256='m' * 64)
    report = dict(expected, runtime_passed=True, functional_only=False, zero_action=False, rows=rows,
                  metrics=dict(trials=720, success_rate=1., fall_rate=0., unfinished_rate=0.,
                               mean_hold_quality=1., max_bad_streak_s=0., max_hold_error_m=.01),
                  groups={'start_cell': groups})
    return report, expected


class ExamGateTests(unittest.TestCase):
    def test_manifest_window_pending_is_strict_json_and_finite_holds_stay_numeric(self):
        pending = exam.manifest_window(float('inf'))
        self.assertEqual(pending, {'requested_hold_s': None, 'window_pending_commands': True})
        json.dumps(pending, allow_nan=False)
        self.assertEqual(exam.manifest_window(6.),
                         {'requested_hold_s': 6., 'window_pending_commands': False})
        for invalid in (float('nan'), -1., float('-inf')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                exam.manifest_window(invalid)

    def test_valid_s0b_report_passes(self):
        report, expected = formal_report()
        self.assertEqual(exam.passes(report, 1, expected), (True, []))

    def test_missing_preregistration_fails_closed(self):
        report, _ = formal_report()
        self.assertEqual(exam.passes(report, 1), (False, ['缺预注册考试身份']))

    def test_every_identity_field_is_bound(self):
        for field in ('exam_id', 'lesson', 'seed', 'checkpoint', 'checkpoint_sha256', 'source_sha256',
                      'policy_interface', 'manifest_sha256', 'hold_s'):
            with self.subTest(field=field):
                report, expected = formal_report()
                expected[field] = 'wrong'
                ok, reasons = exam.passes(report, 1, expected)
                self.assertFalse(ok)
                self.assertTrue(any(field in reason for reason in reasons), reasons)

    def test_incomplete_duplicate_and_short_reports_fail(self):
        for mutate in (
            lambda r: r.update(rows=r['rows'][:-1]),
            lambda r: r['rows'][1].update(id=r['rows'][0]['id']),
            lambda r: r['rows'][0].update(unfinished=True),
        ):
            report, expected = formal_report()
            mutate(report)
            self.assertFalse(exam.passes(report, 1, expected)[0])

    def test_fake_sixty_seconds_and_2999_steps_fail(self):
        for changes in (
            dict(elapsed=6.),
            dict(hold_total_steps=2999),
            dict(window_complete=False),
            dict(success=True, window_complete=False, elapsed=60.),
        ):
            with self.subTest(changes=changes):
                report, expected = formal_report()
                report['rows'][0].update(changes)
                self.assertFalse(exam.passes(report, 1, expected)[0])

    def test_bad_streak_and_drift_boundaries(self):
        report, expected = formal_report()
        report['metrics']['max_bad_streak_s'] = exam.S0B_MAX_BAD_STREAK_S
        report['metrics']['max_hold_error_m'] = exam.S0B_MAX_HOLD_ERROR_M
        self.assertTrue(exam.passes(report, 1, expected)[0])
        report['metrics']['max_bad_streak_s'] = exam.S0B_MAX_BAD_STREAK_S + 1e-6
        self.assertFalse(exam.passes(report, 1, expected)[0])
        report, expected = formal_report()
        report['metrics']['max_hold_error_m'] = exam.S0B_MAX_HOLD_ERROR_M + 1e-6
        self.assertFalse(exam.passes(report, 1, expected)[0])

    def test_real_120_second_window_is_accepted(self):
        report, expected = formal_report(hold=120.)
        self.assertTrue(all(row['hold_total_steps'] == 6000 for row in report['rows']))
        self.assertTrue(exam.passes(report, 1, expected)[0])

    def test_default_regression_overall_and_per_cell(self):
        candidate, _ = formal_report(lesson=0, hold=6., checkpoint='/safe/candidate.pt')
        baseline, _ = formal_report(lesson=0, hold=6., checkpoint='/safe/s0a.pt')
        self.assertTrue(exam.compare_default_regression(candidate, baseline, '/safe/s0a.pt')['passed'])
        for cell in ('overall', '7'):
            candidate = copy.deepcopy(candidate)
            if cell == 'overall':
                candidate['metrics']['success_rate'] -= .0201
            else:
                candidate['groups']['start_cell'][cell]['success_rate'] -= .0201
            result = exam.compare_default_regression(candidate, baseline, '/safe/s0a.pt')
            self.assertFalse(result['passed'])
            self.assertIn('默认姿态退化:' + cell, result['reasons'])

    def test_default_regression_requires_paired_identity_and_distinct_checkpoint(self):
        candidate, _ = formal_report(lesson=0, hold=6.)
        baseline, _ = formal_report(lesson=0, hold=6., checkpoint='/safe/s0a.pt')
        baseline['seed'] += 1
        self.assertFalse(exam.compare_default_regression(candidate, baseline, '/safe/s0a.pt')['passed'])
        baseline['seed'] = candidate['seed']
        candidate['checkpoint'] = baseline['checkpoint']
        self.assertFalse(exam.compare_default_regression(candidate, baseline, '/safe/s0a.pt')['passed'])

    def test_s0b_regression_uses_frozen_checkpoint_and_all_cells(self):
        candidate, _ = formal_report(lesson=1, hold=60., checkpoint='/safe/s1-candidate.pt')
        baseline, _ = formal_report(lesson=1, hold=60., checkpoint='/safe/model_443.pt')
        result = exam.compare_hold_regression(candidate, baseline, '/safe/model_443.pt', 1)
        self.assertTrue(result['passed'])
        self.assertEqual(result['lesson'], 1)
        candidate['groups']['start_cell']['12']['success_rate'] -= .0201
        result = exam.compare_hold_regression(candidate, baseline, '/safe/model_443.pt', 1)
        self.assertFalse(result['passed'])
        self.assertIn('扰动保持退化:12', result['reasons'])

    def test_hold_regression_rejects_wrong_lesson_or_unfrozen_baseline(self):
        candidate, _ = formal_report(lesson=1, hold=20., checkpoint='/safe/s1-candidate.pt')
        baseline, _ = formal_report(lesson=1, hold=20., checkpoint='/safe/model_443.pt')
        self.assertFalse(exam.compare_hold_regression(candidate, baseline, '/safe/other.pt', 1)['passed'])
        self.assertFalse(exam.compare_hold_regression(candidate, baseline, '/safe/model_443.pt', 0)['passed'])

    def test_missing_regression_cell_fails_instead_of_raising(self):
        candidate, _ = formal_report(lesson=0, hold=6.)
        baseline, _ = formal_report(lesson=0, hold=6., checkpoint='/safe/s0a.pt')
        del candidate['groups']['start_cell']['3']
        self.assertFalse(exam.compare_default_regression(candidate, baseline, '/safe/s0a.pt')['passed'])


if __name__ == '__main__':
    unittest.main()
