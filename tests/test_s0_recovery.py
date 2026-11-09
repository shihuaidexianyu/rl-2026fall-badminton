"""恢复课离线对抗用例：失败分母、时间/潜势边界、固定起点配额。"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = '_recovery_offline'
module = types.ModuleType(PACKAGE)
module.__path__ = [str(ROOT/'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game')]
sys.modules[PACKAGE] = module

def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE+'.'+name, Path(module.__path__[0])/(name+'.py'))
    target = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = target
    spec.loader.exec_module(target)
    return target

spec = load('recovery_spec')
state = load('recovery_state')


class RecoveryStateTests(unittest.TestCase):
    def setUp(self):
        self.s = state.RecoveryState(1, 'cpu')
        self.s.reset(torch.tensor([0]), 25, 1000)

    def advance(self, stable=True, quality=1., fell=False, drift=0., height=0.):
        return self.s.advance(torch.tensor([stable]), torch.tensor([quality]), torch.tensor([fell]),
                              torch.tensor([drift]), torch.tensor([height]))

    def push(self):
        for _ in range(50):
            self.advance()
        self.assertEqual(self.s.phase.item(), state.WAIT)
        for _ in range(25):
            self.advance()
        self.assertTrue(self.s.prepare().item())
        self.advance()
        self.assertEqual(self.s.phase.item(), state.RECOVER)

    def test_continuous_confirmation_and_window_denominator(self):
        self.push()
        for _ in range(49):
            self.advance()
        self.assertFalse(self.s.event_success.item())
        self.advance(False)
        for _ in range(50):
            self.advance()
        self.assertTrue(self.s.event_success.item())
        self.assertEqual(self.s.recovery_steps.item(), 100)
        for _ in range(900):
            self.advance()
        row = self.s.rows(torch.tensor([0]))[0]
        self.assertTrue(row['success'])
        self.assertEqual(row['hold_good_steps'], 900)
        self.assertEqual(row['hold_denominator'], 900)
        self.assertAlmostEqual(row['events'][0]['recovery_time_s'], 2.)

    def test_pre_timeout_fills_whole_unstarted_window(self):
        for _ in range(500):
            self.advance(False, 0.)
        row = self.s.rows(torch.tensor([0]))[0]
        self.assertFalse(row['unfinished'])
        self.assertFalse(row['sent'])
        self.assertEqual(row['reason'], 1)
        self.assertEqual(row['hold_denominator'], 1000)
        self.assertEqual(row['events'][0]['recovery_time_s'], 3.)

    def test_wait_loss_is_failure_not_rescheduled(self):
        for _ in range(50):self.advance()
        self.advance(False)
        self.assertEqual(self.s.reason.item(), 2)
        self.assertFalse(self.s.sent.item())

    def test_recovery_deadline_and_potential_terminal_flush(self):
        self.push()
        total = 0.
        for _ in range(150):
            reward, _, _ = self.advance(False, .8)
            total += reward.item()
        self.assertEqual(self.s.reason.item(), 4)
        self.assertEqual(self.s.potential.item(), 0.)
        self.assertLess(total, 0.)
        self.assertEqual(self.s.max_bad_ticks.item(), 0)
        self.assertEqual(self.s.rows(torch.tensor([0]))[0]['hold_denominator'], 1000)

    def test_simultaneous_restoration_and_boundary_failure_not_success(self):
        self.push()
        for _ in range(49):self.advance()
        self.advance(drift=.51)
        self.assertFalse(self.s.event_success.item())
        self.assertEqual(self.s.recovery_steps.item(), 0)
        self.assertEqual(self.s.reason.item(), 5)

    def test_eleventh_post_hold_bad_step_fails_tail_remains_in_denominator(self):
        self.push()
        for _ in range(50):self.advance()
        for _ in range(10):self.advance(False)
        self.assertEqual(self.s.phase.item(), state.HOLD)
        self.advance(False)
        row = self.s.rows(torch.tensor([0]))[0]
        self.assertEqual(row['reason'], 6)
        self.assertTrue(row['events'][0]['success'])
        self.assertFalse(row['success'])
        self.assertEqual(row['max_nonrecovery_bad_ticks'], 11)
        self.assertEqual(row['hold_denominator'], 950)

    def test_pulse_end_is_in_recovery_drift_boundary(self):
        for _ in range(50):self.advance()
        for _ in range(25):self.advance()
        self.s.prepare()
        self.advance(False, drift=.51)
        self.assertEqual(self.s.reason.item(), 5)
        self.assertAlmostEqual(self.s.max_recovery_drift.item(), .51, places=5)
        self.assertFalse(self.s.success.item())

    def test_fall_only_minus40_and_reset_clears_state(self):
        reward, _, _ = self.advance(False, 0., fell=True)
        self.assertEqual(reward.item(), -40.)
        self.s.reset(torch.tensor([0]), 75, 6000)
        self.assertFalse(self.s.sent.item())
        self.assertFalse(self.s.fall.item())
        self.assertEqual(self.s.push_end.item(), -1)


class RecoveryFixtureTests(unittest.TestCase):
    @staticmethod
    def successful_rows(manifest):
        rows = []
        for item in manifest['rows']:
            denominator = item['window_s']*50-50*manifest['events']
            rows.append(dict(id=item['id'], cell=item['cell'], unfinished=False,
                administrative_truncation=False, success=True, fall=False,
                events=[dict(success=True, recovery_time_s=1.) for _ in item['events']],
                hold_good_steps=denominator, hold_denominator=denominator,
                max_nonrecovery_bad_ticks=0, max_nonrecovery_drift=0., max_recovery_drift=0.))
        return rows

    def test_s0c_all_seeds_windows_and_complete_success(self):
        for seed in spec.SEEDS:
            for window in spec.WINDOWS:
                with self.subTest(seed=seed, window=window):
                    manifest = spec.fixture(seed, window)
                    spec.validate_manifest(manifest)
                    result = spec.summarize(self.successful_rows(manifest), manifest)
                    self.assertTrue(result['curriculum_passed'])
                    self.assertEqual(result['success_count'], 960)
                    self.assertEqual(result['episode_groups'], [[20, 20] for _ in range(48)])

    def test_recovery_success_cannot_hide_post_recovery_group_failures(self):
        manifest = spec.fixture(71311, 20)
        rows = self.successful_rows(manifest)
        failing = [r['id'] for r in manifest['rows'] if r['events'][0]['group'] == 0][:2]
        for i in failing:
            rows[i].update(success=False, fall=True, hold_good_steps=945,
                           max_nonrecovery_bad_ticks=1)
        result = spec.summarize(rows, manifest)
        self.assertEqual(result['success_count'], 958)
        self.assertEqual(result['falls'], 2)
        self.assertEqual(result['groups'][0], [20, 20])
        self.assertEqual(result['event_groups'][0][0], [20, 20])
        self.assertEqual(result['episode_groups'][0], [18, 20])
        self.assertFalse(result['curriculum_passed'])

    def test_fixture_rejects_wait_amplitude_direction_and_slot_tampering(self):
        original = spec.fixture(71311, 20)
        changes = [('wait_ticks', value) for value in (24, 76, True, 25.)]
        changes += [('requested', value) for value in (.0501, float('nan'), True)]
        changes += [('theta', value) for value in (-.1, .01, float('nan'), True)]
        changes += [('direction', value) for value in (-1, 8, True, 1.)]
        changes += [('strength', value) for value in (-1, 3, True)]
        changes += [('kind', value) for value in (-1, 2, True)]
        changes += [('group', value) for value in (-1, 48, True)]
        changes += [('end_tick', value) for value in (-1, 1, True, 0.)]
        for field, value in changes:
            with self.subTest(field=field, value=value):
                manifest = copy.deepcopy(original)
                target = manifest['rows'][0] if field == 'wait_ticks' else manifest['rows'][0]['events'][0]
                target[field] = value
                with self.assertRaises(ValueError):
                    spec.validate_fixture(manifest['rows'])
        manifest = copy.deepcopy(original)
        del manifest['rows'][0]['events'][0]['theta']
        with self.assertRaises(ValueError):spec.validate_fixture(manifest['rows'])

    def test_s0d_rejects_event_time_and_window_mismatch(self):
        for window, events, jitter in ((20, 4, 12), (120, 12, 25)):
            manifest = spec.fixture(71411, window, events)
            for tick in (manifest['rows'][0]['events'][1]['end_tick']+2*jitter+1, -1, True):
                bad = copy.deepcopy(manifest)
                bad['rows'][0]['events'][1]['end_tick'] = tick
                with self.subTest(window=window, tick=tick), self.assertRaises(ValueError):
                    spec.validate_fixture(bad['rows'], events)
            with self.assertRaises(ValueError):spec.validate_fixture(manifest['rows'], 1)

    def test_manifest_requires_matching_hash_and_complete_metadata(self):
        original = spec.fixture(71311, 20)
        for field in ('version', 'seed', 'window_s', 'events', 'columns', 'rows', 'rows_sha256'):
            manifest = copy.deepcopy(original)
            del manifest[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                spec.validate_manifest(manifest)
        changes = [('version', 'unregistered'), ('seed', True), ('seed', -1),
                   ('window_s', 120), ('window_s', 20.), ('events', True),
                   ('columns', list(range(35))+[34]), ('columns', [True]+list(range(1, 36))),
                   ('rows_sha256', '0'*64)]
        for field, value in changes:
            manifest = copy.deepcopy(original)
            manifest[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                spec.validate_manifest(manifest)
        manifest = copy.deepcopy(original)
        manifest['rows'][0]['wait_ticks'] = 26 if manifest['rows'][0]['wait_ticks'] != 26 else 27
        with self.assertRaisesRegex(ValueError, '哈希'):
            spec.validate_manifest(manifest)

    def test_result_requires_complete_fields_and_consistent_counters(self):
        manifest = spec.fixture(71311, 20)
        original = self.successful_rows(manifest)
        for field in original[0]:
            rows = copy.deepcopy(original)
            del rows[0][field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                spec.summarize(rows, manifest)
        changes = [('id', True), ('cell', True), ('success', 1), ('fall', 0),
                   ('unfinished', 0), ('administrative_truncation', 0),
                   ('hold_denominator', 1000), ('hold_denominator', True),
                   ('hold_good_steps', 951), ('hold_good_steps', -1),
                   ('max_nonrecovery_bad_ticks', -1), ('max_nonrecovery_bad_ticks', True),
                   ('max_nonrecovery_drift', float('nan')), ('max_recovery_drift', float('inf')),
                   ('fall', True), ('unfinished', True), ('administrative_truncation', True)]
        for field, value in changes:
            rows = copy.deepcopy(original)
            rows[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                spec.summarize(rows, manifest)
        for event in ({'success': True}, {'recovery_time_s': 1.},
                      {'success': 1, 'recovery_time_s': 1.},
                      {'success': True, 'recovery_time_s': .98},
                      {'success': True, 'recovery_time_s': 3.02},
                      {'success': True, 'recovery_time_s': 1.001},
                      {'success': True, 'recovery_time_s': float('nan')},
                      {'success': False, 'recovery_time_s': 2.}):
            rows = copy.deepcopy(original)
            rows[0]['events'] = [event]
            with self.subTest(event=event), self.assertRaises(ValueError):
                spec.summarize(rows, manifest)

    def test_wilson_interval_reference_values_and_invalid_counts(self):
        for successes, expected in ((0, [0., .1611251580528194]),
                                    (10, [.2992980081982123, .7007019918017877]),
                                    (20, [.8388748419471806, 1.])):
            actual = spec.wilson_interval(successes, 20)
            for value, reference in zip(actual, expected, strict=True):
                self.assertAlmostEqual(value, reference, places=12)
                self.assertGreaterEqual(value, 0.)
                self.assertLessEqual(value, 1.)
        self.assertEqual(spec.wilson_interval(0, 0), [None, None])
        for successes, total in ((-1, 20), (21, 20), (0, -1), (True, 20), (0, True), (1., 20), (1, 20.)):
            with self.subTest(successes=successes, total=total), self.assertRaises(ValueError):
                spec.wilson_interval(successes, total)

    def test_statistics_fields_axes_and_json_are_complete(self):
        manifest = spec.fixture(71311, 20)
        rows = self.successful_rows(manifest)
        rows[0].update(success=False, fall=True, hold_good_steps=945)
        result = spec.summarize(rows, manifest)
        statistics = result['statistics']
        self.assertEqual(statistics['confidence_level'], .95)
        self.assertEqual(statistics['interval_method'], 'Wilson_two_sided')
        self.assertEqual(statistics['episodes']['success_count'], 959)
        self.assertEqual(statistics['falls']['success_count'], 1)
        for field in ('episodes', 'falls'):
            item = statistics[field]
            self.assertEqual(set(item), {'success_count', 'count', 'rate', 'wilson_95'})
            self.assertEqual(item['count'], 960)
            self.assertEqual(item['rate'], item['success_count']/960)
        for field, counts, successes in (
                ('cells', [26]*12+[27]*24, 959), ('episode_groups', [20]*48, 959),
                ('event_axis', [480]*2, 960), ('event_direction_axis', [120]*8, 960),
                ('event_strength_axis', [320]*3, 960), ('episode_axis', [480]*2, 959),
                ('episode_direction_axis', [120]*8, 959), ('episode_strength_axis', [320]*3, 959)):
            items = statistics[field]
            self.assertEqual(sorted(item['count'] for item in items), counts)
            self.assertEqual(sum(item['success_count'] for item in items), successes)
            for item in items:
                self.assertEqual(set(item), {'success_count', 'count', 'rate', 'wilson_95'})
                self.assertEqual(item['rate'], item['success_count']/item['count'])
        self.assertEqual(statistics['event_groups'][0], [
            dict(success_count=20, count=20, rate=1., wilson_95=spec.wilson_interval(20, 20))
            for _ in range(48)])
        json.dumps(result, allow_nan=False)

    def test_s0d_all_seeds_fixed_episode_cells(self):
        for seed in (71411, 72311):
            for window, events in ((20, 4), (120, 12)):
                with self.subTest(seed=seed, window=window):
                    m = spec.fixture(seed, window, events)
                    spec.validate_fixture(m['rows'], events)
                    self.assertEqual(sum(len(r['events']) for r in m['rows']), 960*events)
                    self.assertEqual(spec.digest(m['rows']), m['rows_sha256'])
                    self.assertEqual(m, spec.fixture(seed, window, events))

    def test_p95_failed_slots_boundary(self):
        for n, rank in ((960, 912), (3840, 3648), (11520, 10944)):
            self.assertEqual(spec.nearest_p95([2.] * rank+[3.]*(n-rank)), 2.)
            self.assertEqual(spec.nearest_p95([2.] * (rank-1)+[3.]*(n-rank+1)), 3.)

    def test_s0d_per_event_group_gate_cannot_be_diluted(self):
        manifest = spec.fixture(71411, 20, 4)
        rows = []
        failing = [r['id'] for r in manifest['rows'] if r['events'][0]['group'] == 0][:2]
        for item in manifest['rows']:
            ok = item['id'] not in failing
            rows.append(dict(id=item['id'], cell=item['cell'], unfinished=False,
                administrative_truncation=False, success=ok, fall=False,
                events=[dict(success=ok, recovery_time_s=1. if ok else 3.) for _ in range(4)],
                hold_good_steps=800 if ok else 0, hold_denominator=800 if ok else 1000,
                max_nonrecovery_bad_ticks=0, max_nonrecovery_drift=0., max_recovery_drift=0.))
        result = spec.summarize(rows, manifest)
        self.assertEqual(result['event_groups'][0][0], [18, 20])
        self.assertFalse(result['curriculum_passed'])

    def test_incomplete_evidence_rejected(self):
        manifest = spec.fixture(71311, 20)
        with self.assertRaises(ValueError):spec.summarize([], manifest)


if __name__ == '__main__':
    unittest.main()
