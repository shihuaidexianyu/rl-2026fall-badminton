"""独立构造192条四时窗物理轨迹，检查严格准备课审计；不导入Isaac。"""
import hashlib
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('strict_hold_metrics_offline', ROOT/'scripts/rsl_rl/strict_hold_metrics.py')
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)

SIGNALS = (
    'drift_m', 'height_error_m', 'horizontal_speed_m_s', 'vertical_speed_m_s',
    'angular_speed_rad_s', 'tilt_rad', 'foot0_force_n', 'foot1_force_n',
    'racket_force_n', 'fell', 'old_potential', 'new_potential', 'old_phase',
    'new_phase', 'trial_id', 'window_ticks', 'terminal', 'hold_rate', 'quality',
    'margin_quality', 'enabled', 'reward_active', 'administrative_requested',
    'reason', 'tick', 'clock_s', 'strict_stable', 'hold_steps', 'hold_good_steps',
    'hold_start_tick', 'dt_s', 'gamma',
)
REWARDS = ('hold', 'potential', 'event', 'failure', 'upright', 'power', 'action_rate', 'joint_limits', 'racket_ground')
WINDOWS = (6, 20, 60, 120)


def make_fixture():
    """控制96条完整成功；同初态96条在第86步起真实失稳/跌倒。"""
    length, count = 6075, 192
    signals = np.zeros((length, count, len(SIGNALS)), dtype=np.float32)
    trace = np.zeros((length, count, 6+len(REWARDS)), dtype=np.float32)
    starts = np.arange(1000, 1000+count, dtype=np.int64)
    rows, paired = [], []
    field = {name: index for index, name in enumerate(SIGNALS)}
    for i in range(count):
        window = WINDOWS[(i % 96)//24]
        negative, fall = i >= 96, i >= 96 and i % 2 == 0
        duration = (86 if fall else 96) if negative else 75+window*50
        old_phi, hold_steps, good_steps = 0., 0, 0
        signals[:, i, field['trial_id']] = starts[i]+1
        trace[:, i, 1] = starts[i]+1
        for t in range(duration):
            disturbed = negative and not fall and t >= 85
            drift = .21 if disturbed and i % 3 != 1 else (.01 if i % 3 else 0.)
            height, speed, vertical = (.01 if i % 3 == 2 else 0.), (.02 if i % 3 == 2 else 0.), (.01 if i % 3 == 1 else 0.)
            angular, tilt = (.03 if i % 3 == 2 else 0.), math.radians(.5*(i % 3))
            left = 0. if disturbed and i % 3 == 1 else 10. if i % 3 == 1 else 155.
            right = 157.
            fell = fall and t == duration-1
            # 纯Python标量参考式；不调用被测metrics或训练strict_signals。
            stable = drift <= .2 and left > 3 and not fell
            pieces = [max(0., min(1., 1-v/limit)) for v, limit in
                      ((drift, .2), (height, .1), (speed, .1), (vertical, .1), (angular, .2), (tilt, math.pi/36))]
            quality = (sum(pieces)+(int(left > 3)+int(right > 3))/2+1)/8
            margin = quality*math.exp(-(tilt/(math.pi/60))**2)*min(1., min(left, right)/(.1*31.83*9.81))
            rate = quality+int(stable)-.5*(1-math.exp(-(angular/.5)**2))
            rate = rate if stable else min(rate, 0.)
            terminal = t == duration-1
            new_phi = 0. if terminal else margin
            old_phase = 0 if t < 50 else 1 if t < 75 else 2
            new_phase = (4 if negative else 3) if terminal else 1 if t == 49 else 2 if t == 74 else old_phase
            if old_phase == 2:
                hold_steps += 1
                good_steps += int(stable)
            values = dict(drift_m=drift, height_error_m=height, horizontal_speed_m_s=speed, vertical_speed_m_s=vertical,
                angular_speed_rad_s=angular, tilt_rad=tilt, foot0_force_n=left, foot1_force_n=right, racket_force_n=0.,
                fell=float(fell), old_potential=old_phi, new_potential=new_phi, old_phase=old_phase,
                new_phase=new_phase, trial_id=starts[i], window_ticks=window*50, terminal=float(terminal),
                hold_rate=rate, quality=quality, margin_quality=margin, enabled=1., reward_active=1.,
                administrative_requested=0., reason=(3 if fall else 6) if terminal and negative else 0.,
                tick=t+1, clock_s=(t+1)*.02, strict_stable=float(stable), hold_steps=hold_steps,
                hold_good_steps=good_steps, hold_start_tick=75 if t >= 74 else -1, dt_s=.02, gamma=.999)
            for name, value in values.items():
                signals[t, i, field[name]] = value
            trace[t, i, :6] = [5 if old_phase == 2 else old_phase, starts[i], window*50, (t+1)*.02,
                               75 if t >= 74 else -1, int(stable)]
            trace[t, i, 6] = .02*rate
            trace[t, i, 7] = 4*(.999*new_phi-old_phi)
            trace[t, i, 9] = (-40 if fall else -4) if terminal and negative else 0.
            old_phi = new_phi
        rows.append(dict(id=i, trial_id=int(starts[i]), unfinished=False, administrative_truncation=False,
                         events=[], sent=False, success=not negative, fall=fall, elapsed_s=duration*.02))
        if i < 96:
            paired.append(dict(control_id=i, negative_id=i+96, trace_index=85))
    return dict(trace=trace, names=np.array(REWARDS), starts=starts, signals=signals,
                signal_names=np.array(SIGNALS)), dict(rows=rows, paired_interventions=paired,
                    pair_initial_state_check=dict(delays_equal=True))


class StrictHoldMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.description = make_fixture()
        cls.directory = tempfile.TemporaryDirectory(prefix='strict-hold-metrics-')
        cls.work = Path(cls.directory.name)
        cls.reference = cls.work/'valid.npz'
        np.savez_compressed(cls.reference, **cls.base)
        cls.sha = hashlib.sha256(cls.reference.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def data(self, **changes):
        import copy
        result = copy.deepcopy(self.description)
        result.update(reward_trace=str(self.reference), reward_trace_sha256=self.sha)
        result.update(changes)
        return result

    def changed(self, mutate):
        arrays = {name: value.copy() for name, value in self.base.items()}
        data = self.data()
        mutate(arrays, data)
        path = self.work/'tampered.npz'
        np.savez_compressed(path, **arrays)
        data.update(reward_trace=str(path), reward_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return data

    def reject(self, mutate):
        with self.assertRaises((RuntimeError, AssertionError)):
            metrics.validate_rewards(self.changed(mutate), self.work)

    def test_full_192_four_windows_pass(self):
        result = metrics.validate_rewards(self.data(), self.work)
        self.assertTrue(result['passed'])
        self.assertTrue(result['raw_physics_reward_recomputed'])
        self.assertEqual(result['raw_sha256'], self.sha)
        for window in WINDOWS:
            self.assertEqual(result['windows'][str(window)], dict(successes=24, failures=24))
            self.assertEqual(len(result['paired_local_windows'][str(window)]), 24)

    def test_hold_reward_tamper_rejected(self):
        self.reject(lambda a, _: a['trace'].__setitem__((20, 0, 6), .5))

    def test_new_phi_tamper_rejected(self):
        self.reject(lambda a, _: a['signals'].__setitem__((20, 0, SIGNALS.index('new_potential')), .5))

    def test_old_phi_chain_tamper_with_matching_reward_rejected(self):
        def mutate(a, _):
            a['signals'][20, 0, SIGNALS.index('old_potential')] = .5
            a['trace'][20, 0, 7] = 4*(.999-.5)
        self.reject(mutate)

    def test_physical_signal_tamper_rejected(self):
        self.reject(lambda a, _: a['signals'].__setitem__((20, 0, SIGNALS.index('foot0_force_n')), 0.))

    def test_cached_quality_tamper_rejected(self):
        self.reject(lambda a, _: a['signals'].__setitem__((20, 0, SIGNALS.index('quality')), .5))

    def test_paired_local_reward_ordering_rejected(self):
        def mutate(a, _):
            # 保留全回合正收益，只让控制组对应的12步局部收益变负。
            a['trace'][74:96, :96, 6+REWARDS.index('upright')] = -.2
        self.reject(mutate)

    def test_interior_clock_tamper_rejected(self):
        def mutate(a, _):
            a['trace'][20, 0, 3] += .5
            a['signals'][20, 0, SIGNALS.index('clock_s')] += .5
        self.reject(mutate)

    def test_phase_transition_tamper_rejected(self):
        self.reject(lambda a, _: a['signals'].__setitem__((20, 0, SIGNALS.index('new_phase')), 1.))

    def test_false_terminal_flag_rejected(self):
        def mutate(a, _):
            # 把正常步改为终态，并同步flush奖励，不能靠自报phi蒙混过关。
            a['signals'][20, 0, SIGNALS.index('terminal')] = 1.
            a['signals'][20, 0, SIGNALS.index('new_potential')] = 0.
            a['trace'][20, 0, 7] = -4.
        self.reject(mutate)

    def test_missing_failure_penalty_rejected(self):
        self.reject(lambda a, _: a['trace'].__setitem__((85, 96, 9), 0.))

    def test_twice_failure_penalty_rejected(self):
        self.reject(lambda a, _: a['trace'].__setitem__((84, 96, 9), -40.))

    def test_terminal_failure_cannot_be_claimed_success(self):
        self.reject(lambda _, d: d['rows'][96].__setitem__('success', True))

    def test_fake_failure_without_physical_cause_rejected(self):
        def mutate(a, data):
            i, t = 96, 85
            for name, value in [('fell', 0.), ('strict_stable', 1.), ('hold_rate', 2.),
                                ('hold_good_steps', 11.), ('reason', 6.)]:
                a['signals'][t, i, SIGNALS.index(name)] = value
            a['trace'][t, i, 5] = 1.
            a['trace'][t, i, 6] = .04
            a['trace'][t, i, 9] = -4.
            data['rows'][i]['fall'] = False
        self.reject(mutate)

    def test_event_reward_rejected(self):
        self.reject(lambda a, _: a['trace'].__setitem__((20, 0, 8), .1))

    def test_trial_alignment_rejected(self):
        self.reject(lambda a, _: a['signals'].__setitem__((20, 0, SIGNALS.index('trial_id')), -1.))

    def test_hash_tamper_and_external_path_rejected(self):
        for data in (self.data(reward_trace_sha256='0'*64), self.data(reward_trace='/etc/passwd')):
            with self.subTest(data=data['reward_trace']), self.assertRaises(RuntimeError):
                metrics.validate_rewards(data, self.work)


if __name__ == '__main__':
    unittest.main()
