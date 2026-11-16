"""严格稳态准备离线边界、奖励与旧课隔离；不启动Isaac。"""
import ast
import importlib.util
import json
import math
from pathlib import Path
import sys
import types
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT/'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game'
PACKAGE = '_strict_hold_offline'
module = types.ModuleType(PACKAGE)
module.__path__ = [str(TASK)]
sys.modules[PACKAGE] = module


def load(name):
    definition = importlib.util.spec_from_file_location(PACKAGE+'.'+name, TASK/(name+'.py'))
    target = importlib.util.module_from_spec(definition)
    sys.modules[definition.name] = target
    definition.loader.exec_module(target)
    return target


state = load('strict_hold_state')


class StrictSignalTests(unittest.TestCase):
    def signals(self, **changes):
        values = {name: torch.tensor([0.]) for name in
                  ('drift', 'height', 'speed', 'vertical', 'angular', 'tilt', 'racket_force')}
        values['feet_force'] = torch.tensor([[100., 100.]])
        values['fell'] = torch.tensor([False])
        values.update(changes)
        return state.strict_signals(**values)

    def test_original_strict_limits_and_gate(self):
        for field, boundary in (('drift', .2), ('height', .1), ('speed', .1),
                                ('vertical', .1), ('angular', .2), ('tilt', math.pi/36)):
            self.assertTrue(self.signals(**{field: torch.tensor([boundary])})['stable'].item())
            output = self.signals(**{field: torch.tensor([boundary+1e-4])})
            self.assertFalse(output['stable'].item())
            self.assertLessEqual(output['hold_rate'].item(), 0.)
        for forces in ([0., 300.], [3., 300.], [300., 3.]):
            self.assertFalse(self.signals(feet_force=torch.tensor([forces]))['stable'].item())
        self.assertTrue(self.signals(feet_force=torch.tensor([[3.01, 3.01]]))['stable'].item())
        self.assertFalse(self.signals(racket_force=torch.tensor([3.01]))['stable'].item())
        self.assertFalse(self.signals(fell=torch.tensor([True]))['stable'].item())

    def test_continuous_tilt_margin_rewards_inside_three_degrees(self):
        quality = [self.signals(tilt=torch.tensor([math.radians(deg)]))['margin_quality'].item()
                   for deg in (0., 2., 3., 4.99, 5.01, 6.)]
        self.assertTrue(all(a > b for a, b in zip(quality, quality[1:])))
        self.assertGreater(quality[4], 0.)  # 硬门槛外仍有可改善的连续势函数。
        self.assertTrue(self.signals(tilt=torch.tensor([math.radians(4.99)]))['stable'].item())
        self.assertFalse(self.signals(tilt=torch.tensor([math.radians(5.01)]))['stable'].item())

    def test_double_support_load_margin_below_and_above_saturation(self):
        values = [self.signals(feet_force=torch.tensor([[force, 300.]]))['margin_quality'].item()
                  for force in (0., 3.01, 10., state.FOOT_MARGIN_N, 100.)]
        self.assertEqual(values[0], 0.)
        self.assertLess(values[1], values[2])
        self.assertLess(values[2], values[3])
        self.assertEqual(values[3], values[4])
        self.assertAlmostEqual(state.FOOT_MARGIN_N, 31.83*9.81*.1)

    def test_margin_formula_and_base_per_second_scale(self):
        result = self.signals(tilt=torch.tensor([math.pi/60]), feet_force=torch.tensor([[10., 100.]]))
        expected = result['quality'].item()*math.exp(-1)*10/state.FOOT_MARGIN_N
        self.assertAlmostEqual(result['margin_quality'].item(), expected, places=6)
        self.assertEqual(self.signals()['hold_rate'].item(), 2.)
        self.assertGreaterEqual(result['margin_quality'].item(), 0.)
        self.assertLessEqual(result['margin_quality'].item(), 1.)


class StrictHoldStateTests(unittest.TestCase):
    def setUp(self):
        self.s = state.StrictHoldState(1, 'cpu')
        self.ids = torch.tensor([0])
        self.s.reset(self.ids, 25, 300)

    def advance(self, stable=True, phi=.8, rate=2., fell=False, drift=0., **kwargs):
        return self.s.advance(torch.tensor([stable]), torch.tensor([phi]), torch.tensor([rate]),
                              torch.tensor([fell]), torch.tensor([drift]), **kwargs)

    def enter_hold(self):
        for _ in range(50):self.advance()
        self.assertEqual(self.s.phase.item(), state.WAIT)
        self.assertEqual(self.s.due_tick.item(), 75)
        for _ in range(24):self.advance()
        self.assertEqual(self.s.phase.item(), state.WAIT)
        self.advance()
        self.assertEqual(self.s.phase.item(), state.HOLD)
        self.assertEqual(self.s.hold_steps.item(), 0)

    def test_pre_confirmation_must_be_continuous(self):
        for _ in range(49):self.advance()
        self.advance(False)
        for _ in range(49):self.advance()
        self.assertEqual(self.s.phase.item(), state.PRE)
        self.advance()
        self.assertEqual(self.s.phase.item(), state.WAIT)

    def test_pre_timeout_and_exact_deadline_success(self):
        for _ in range(499):self.advance(False, phi=0., rate=0.)
        self.assertEqual(self.s.phase.item(), state.PRE)
        self.advance(False, phi=0., rate=0.)
        self.assertEqual(self.s.reason.item(), 1)
        self.assertEqual(self.s.last_reward_components['failure'].item(), -4.)
        self.s.reset(self.ids, 25, 300)
        for _ in range(450):self.advance(False)
        for _ in range(50):self.advance()
        self.assertEqual(self.s.tick.item(), 500)
        self.assertEqual(self.s.phase.item(), state.WAIT)

    def test_wait_single_bad_step_fails_without_event(self):
        for _ in range(50):self.advance()
        self.advance(False, rate=0.)
        row = self.s.rows(self.ids)[0]
        self.assertEqual(row['reason'], 2)
        self.assertFalse(row['sent'])
        self.assertEqual(row['events'], [])
        self.assertEqual(row['hold_denominator'], 300)
        self.assertEqual(row['hold_good_steps'], 0)
        self.assertFalse(row['unfinished'])

    def test_wait_boundary_bad_step_is_failure_not_hold_start(self):
        for _ in range(74):self.advance()
        self.advance(False)
        self.assertEqual(self.s.phase.item(), state.FAIL)
        self.assertEqual(self.s.hold_start_tick.item(), -1)

    def test_hold_counts_full_window_and_has_no_recovery_exclusion(self):
        self.enter_hold()
        for _ in range(299):self.advance()
        self.assertFalse(self.s.success.item())
        self.advance()
        row = self.s.rows(self.ids)[0]
        self.assertTrue(row['success'])
        self.assertEqual(row['elapsed_s'], 7.5)
        self.assertEqual(row['hold_good_steps'], 300)
        self.assertEqual(row['hold_steps'], 300)
        self.assertEqual(row['hold_denominator'], 300)
        self.assertEqual(row['events'], [])
        for key in ('physical_ticks', 'perturbation_count', 'recovery_event_count', 'recovery_reward'):
            self.assertEqual(row[key], 0)
        self.assertFalse(row['safe_promotion_allowed'])
        self.assertFalse(row['curriculum_passed'])
        json.dumps(row, allow_nan=False)

    def test_eleventh_bad_hold_step_fails_and_keeps_planned_tail(self):
        self.enter_hold()
        for _ in range(10):self.advance(False, rate=0.)
        self.assertEqual(self.s.phase.item(), state.HOLD)
        self.advance(False, rate=0.)
        row = self.s.rows(self.ids)[0]
        self.assertEqual(row['reason'], 6)
        self.assertEqual(row['max_nonrecovery_bad_ticks'], 11)
        self.assertEqual(row['hold_steps'], 11)
        self.assertEqual(row['hold_denominator'], 300)

    def test_good_hold_step_resets_consecutive_bad_counter(self):
        self.enter_hold()
        for _ in range(10):self.advance(False)
        self.advance()
        for _ in range(10):self.advance(False)
        self.assertEqual(self.s.phase.item(), state.HOLD)
        self.assertEqual(self.s.max_bad_ticks.item(), 10)

    def test_drift_failure_priority_over_window_success(self):
        self.enter_hold()
        for _ in range(299):self.advance()
        self.advance(drift=.3001)
        self.assertFalse(self.s.success.item())
        self.assertEqual(self.s.reason.item(), 6)
        self.assertEqual(self.s.phase.item(), state.FAIL)

    def test_fall_is_single_minus40_not_also_minus4(self):
        reward, _, _ = self.advance(False, phi=0., rate=0., fell=True)
        self.assertEqual(reward.item(), -40.)
        self.assertEqual(self.s.reason.item(), 3)
        self.assertEqual(self.s.last_reward_components['failure'].item(), -40.)
        for _ in range(3):
            reward, _, _ = self.advance(False, fell=True)
            self.assertEqual(reward.item(), 0.)
            self.assertEqual(self.s.tick.item(), 1)

    def test_terminal_flush_for_success_failure_and_administrative(self):
        for mode in ('success', 'failure', 'administrative'):
            self.s.reset(self.ids, 25, 300)
            if mode == 'success':
                self.enter_hold()
                for _ in range(299):self.advance()
                args = {}
            elif mode == 'failure':
                for _ in range(50):self.advance()
                args = dict(stable=False, rate=0.)
            else:
                self.advance()
                args = dict(administrative=torch.tensor([True]))
            _, done, _ = self.advance(**args)
            self.assertTrue(done.item())
            self.assertEqual(self.s.potential.item(), 0.)
            self.assertAlmostEqual(self.s.last_reward_components['potential'].item(), -3.2, places=5)
            reward, _, _ = self.advance()
            self.assertEqual(reward.item(), 0.)
            if mode == 'administrative':
                row = self.s.rows(self.ids)[0]
                self.assertTrue(row['unfinished'])
                self.assertTrue(row['administrative_truncation'])
                self.assertFalse(row['success'])
                self.assertEqual(row['reason'], 0)

    def test_discounted_potential_telescopes_including_terminal_flush(self):
        shaping = []
        for i, phi in enumerate((.2, .5, .8, .4)):
            self.advance(phi=phi, rate=0., administrative=torch.tensor([i == 3]))
            shaping.append(self.s.last_reward_components['potential'].item())
        self.assertAlmostEqual(sum(self.s.gamma**i*r for i, r in enumerate(shaping)), 0., places=6)

    def test_disabled_old_courses_are_inert(self):
        self.advance(fell=True, enabled=torch.tensor([False]))
        self.assertEqual(self.s.tick.item(), 0)
        self.assertFalse(self.s.fall.item())
        self.assertEqual(self.s.phase.item(), state.PRE)
        self.assertEqual(sum(v.item() for v in self.s.last_reward_components.values()), 0.)

    def test_subset_reset_leaves_other_environment_intact(self):
        s = state.StrictHoldState(2, 'cpu')
        s.reset(torch.arange(2), torch.tensor([25, 75]), torch.tensor([300, 6000]))
        s.advance(torch.ones(2, dtype=torch.bool), torch.ones(2), torch.ones(2),
                  torch.zeros(2, dtype=torch.bool), torch.zeros(2))
        s.reset(torch.tensor([0]), 30, 1000)
        self.assertEqual(s.tick.tolist(), [0, 1])
        self.assertEqual(s.potential.tolist(), [0., 1.])
        self.assertEqual(s.window_ticks.tolist(), [1000, 6000])
        self.assertEqual(s.last_reward_components['hold'].tolist()[0], 0.)

    def test_four_windows_require_real_hold_steps_and_fit_132_seconds(self):
        s = state.StrictHoldState(4, 'cpu')
        s.reset(torch.arange(4), 75, torch.tensor(state.WINDOW_TICKS))
        def step(stable):
            s.advance(torch.full((4,), stable), torch.ones(4), torch.full((4,), 2.),
                      torch.zeros(4, dtype=torch.bool), torch.zeros(4))
        for _ in range(450):step(False)
        for _ in range(50+75):step(True)
        self.assertEqual(s.phase.tolist(), [state.HOLD]*4)
        for _ in range(5999):step(True)
        self.assertEqual(s.success.tolist(), [True, True, True, False])
        step(True)
        self.assertEqual(s.success.tolist(), [True]*4)
        self.assertEqual(s.hold_steps.tolist(), list(state.WINDOW_TICKS))
        self.assertEqual(s.good_steps.tolist(), list(state.WINDOW_TICKS))
        self.assertEqual(s.tick.tolist(), [575+w for w in state.WINDOW_TICKS])
        self.assertEqual(s.tick.max().item(), 6575)
        self.assertLess(s.tick.max().item()*.02, 132.)
        self.assertEqual(300*24*.02, 144.)

    def test_reset_rejects_unregistered_windows_and_invalid_wait(self):
        for wait, window in ((24, 300), (76, 300), (True, 300), (25., 300),
                             (25, 301), (25, 1000.), (25, 0), (25, 6001)):
            with self.subTest(wait=wait, window=window), self.assertRaises(ValueError):
                self.s.reset(self.ids, wait, window)


class StrictEnvironmentContractTests(unittest.TestCase):
    @staticmethod
    def environment_class():
        """仅载入环境类AST；父环境以固定奖励替身隔离，不导入Isaac。"""
        class Parent:
            @staticmethod
            def _update_task(env):
                env.task_reward_integral[:] = torch.tensor([17., 19., 23.])
                env.task_done.zero_()
                return torch.tensor([True, False, False]), getattr(env, 'test_fell', torch.zeros(3, dtype=torch.bool)), torch.zeros(3), torch.zeros(3), torch.zeros(3)

            @staticmethod
            def step(env, action):
                env._update_task()
                # 模拟父step在返回extras前原地重置所有终态相关缓存。
                env.strict_hold.reset(torch.arange(3), 25, 300)
                env.trial_id.add_(100)
                env.clock.zero_()
                for value in env._strict_diagnostic['values'].values():
                    value.zero_()
                return None, None, None, None, env.extras
        class Recovery(Parent):
            pass
        tree = ast.parse((TASK/'strict_hold_env.py').read_text())
        definition = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'StrictHoldEnv')
        namespace = dict(vars(state), PipelineEnv=Parent, RecoveryEnv=Recovery, math=math)
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(TASK/'strict_hold_env.py'), 'exec'), namespace)
        return namespace['StrictHoldEnv']

    def test_old_course_reward_and_critic_statistics_are_not_replaced(self):
        cls = self.environment_class()
        env = cls.__new__(cls)
        env.cfg = types.SimpleNamespace(evaluation=False, strict_hold_diagnostics=False, recovery_diagnostics=False)
        env.strict_hold = state.StrictHoldState(3, 'cpu')
        env.strict_hold.reset(torch.arange(3), 25, 300)
        env.strict_hold_lesson = torch.tensor([0, 1, 2])
        env.window_index = torch.tensor([0, 0, 0])
        env.task_reward_integral = torch.zeros(3)
        env.task_done = torch.zeros(3, dtype=torch.bool)
        env.window_end = torch.full((3,), float('inf'))
        env.clock = torch.full((3,), .02)
        env.episode_length_buf = torch.ones(3)
        env.max_episode_length = 6600
        env.environment_counts = torch.zeros(3, dtype=torch.long)
        for name in ('window_steps', 'window_hold_steps', 'window_completed', 'window_failures', 'window_administrative'):
            setattr(env, name, torch.zeros(4, dtype=torch.long))
        env.window_max_age_s = torch.zeros(4)
        signals = dict(stable=torch.ones(3, dtype=torch.bool), margin_quality=torch.ones(3), hold_rate=torch.full((3,), 2.))
        env._strict_values = lambda: (signals, torch.zeros(3), torch.zeros(3), torch.zeros(3), torch.zeros(3))
        success, *_ = env._update_task()
        self.assertEqual(env.task_reward_integral[:2].tolist(), [17., 19.])
        self.assertAlmostEqual(env.task_reward_integral[2].item(), 4*.999+.04, places=6)
        self.assertEqual(success.tolist(), [True, False, False])
        self.assertEqual(env.strict_hold.tick.tolist(), [0, 0, 1])
        self.assertEqual(env.environment_counts.tolist(), [1, 1, 1])
        self.assertEqual(env.window_steps.tolist(), [1, 0, 0, 0])

    def test_raw_reward_audit_survives_autoreset_and_recomputes_each_component(self):
        cls = self.environment_class()
        env = cls.__new__(cls)
        env.cfg = types.SimpleNamespace(evaluation=True, strict_hold_diagnostics=False, recovery_diagnostics=False)
        env.device, env.num_envs, env.step_dt = 'cpu', 3, .02
        env.strict_hold = state.StrictHoldState(3, 'cpu')
        env.strict_hold.reset(torch.arange(3), 25, 300)
        env.strict_hold.phase[:] = torch.tensor([state.PRE, state.HOLD, state.WAIT])
        env.strict_hold.hold_steps[1] = 299
        env.strict_hold.potential[:] = torch.tensor([.2, .4, .6])
        env.strict_hold_lesson = torch.full((3,), 2)
        env.window_index = torch.zeros(3, dtype=torch.long)
        env.task_reward_integral = torch.zeros(3)
        env.task_done = torch.zeros(3, dtype=torch.bool)
        env.window_end = torch.full((3,), float('inf'))
        env.clock = torch.full((3,), .02)
        env.trial_id = torch.tensor([10, 20, 30])
        env.episode_length_buf = torch.ones(3)
        env.max_episode_length = 6600
        env.environment_counts = torch.zeros(3, dtype=torch.long)
        for name in ('window_steps', 'window_hold_steps', 'window_completed', 'window_failures', 'window_administrative'):
            setattr(env, name, torch.zeros(4, dtype=torch.long))
        env.window_max_age_s = torch.zeros(4)
        env._strict_mask_history = torch.zeros((12, 3), dtype=torch.long)
        env._strict_history_count = torch.zeros(3, dtype=torch.long)
        zero = torch.zeros(3)
        feet = torch.tensor([[60., 80.], [60., 80.], [0., 80.]])
        tilt = torch.tensor([.01, .02, .03])
        signals = state.strict_signals(zero, zero, zero, zero, zero, tilt, feet, zero, zero.bool())
        env._strict_diagnostic = dict(values=dict(drift_m=zero.clone(), reset_height_error_m=zero.clone(),
            horizontal_speed_m_s=zero.clone(), vertical_speed_m_s=zero.clone(), angular_speed_rad_s=zero.clone(),
            tilt_rad=tilt.clone(), feet_force_n=feet.clone(), racket_force_n=zero.clone()))
        env._strict_values = lambda: (signals, zero, zero, zero, zero)
        env.reward_manager = types.SimpleNamespace(active_terms=['task'])
        env.extras = {}
        result = env.step(torch.zeros((3, 1)))
        audit = result[-1]['strict_hold_signal_trace']
        names = result[-1]['strict_hold_signal_names']
        trace = result[-1]['recovery_reward_trace']
        self.assertEqual(audit.shape, (3, len(names)))
        self.assertEqual(audit.device.type, 'cpu')
        values = {name: audit[:, i] for i, name in enumerate(names)}
        self.assertEqual(values['old_phase'].tolist(), [state.PRE, state.HOLD, state.WAIT])
        self.assertEqual(values['new_phase'].tolist(), [state.PRE, state.COMPLETE, state.FAIL])
        self.assertEqual(values['terminal'].tolist(), [0., 1., 1.])
        self.assertEqual(values['trial_id'].tolist(), [10., 20., 30.])
        self.assertEqual(values['foot0_force_n'].tolist(), [60., 60., 0.])
        self.assertEqual(env.trial_id.tolist(), [110, 120, 130])
        self.assertEqual(env.strict_hold.phase.tolist(), [state.PRE]*3)
        self.assertEqual(trace[:, 0].tolist(), [0., 5., 1.])
        torch.testing.assert_close(trace[:, 1], values['trial_id'])
        torch.testing.assert_close(trace[:, 2], values['window_ticks'])
        torch.testing.assert_close(trace[:, 3], values['clock_s'])
        for i in range(3):
            r = {name: float(value[i]) for name, value in values.items()}
            quality = (sum(max(0., min(1., 1-r[name]/limit)) for name, limit in
                (('drift_m', .2), ('height_error_m', .1), ('horizontal_speed_m_s', .1),
                 ('vertical_speed_m_s', .1), ('angular_speed_rad_s', .2), ('tilt_rad', math.pi/36)))
                + ((r['foot0_force_n'] > 3)+(r['foot1_force_n'] > 3))/2+(r['racket_force_n'] <= 3))/8
            phi = quality*math.exp(-(r['tilt_rad']/(math.pi/60))**2)*min(1., min(r['foot0_force_n'], r['foot1_force_n'])/(.1*31.83*9.81))
            stable = r['strict_stable']
            rate = quality+stable-.5*(1-math.exp(-(r['angular_speed_rad_s']/.5)**2))-.5*(r['racket_force_n'] > 3)
            rate = rate if stable else min(rate, 0.)
            new_phi = 0. if r['terminal'] else phi
            penalty = (-40. if r['fell'] else -4.) if r['new_phase'] == state.FAIL else 0.
            self.assertAlmostEqual(r['quality'], quality, places=6)
            self.assertAlmostEqual(r['margin_quality'], phi, places=6)
            self.assertAlmostEqual(r['hold_rate'], rate, places=6)
            self.assertAlmostEqual(r['new_potential'], new_phi, places=6)
            self.assertAlmostEqual(float(trace[i, 6]), rate*r['dt_s'], places=6)
            self.assertAlmostEqual(float(trace[i, 7]), 4*(r['gamma']*new_phi-r['old_potential']), places=6)
            self.assertEqual(float(trace[i, 8]), 0.)
            self.assertEqual(float(trace[i, 9]), penalty)

    def test_configuration_keeps_parent_observations_rewards_and_physics(self):
        tree = ast.parse((TASK/'strict_hold_cfg.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'StrictHoldCfg')
        assigned = {target.id for n in cls.body if isinstance(n, ast.Assign) for target in n.targets if isinstance(target, ast.Name)}
        self.assertFalse({'observations', 'rewards', 'sim', 'decimation', 'actions'} & assigned)
        self.assertEqual(state.REPLAY_WEIGHTS, (.1, .2, .7))
        self.assertEqual(state.WINDOW_WEIGHTS, (.4, .3, .2, .1))


if __name__ == '__main__':
    unittest.main()
