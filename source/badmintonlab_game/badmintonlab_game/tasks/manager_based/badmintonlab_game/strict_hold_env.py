"""S0c内部严格稳态准备；原父观测/正则和物理步，无扰动、无safe晋级。"""
import torch

from . import ground_command_terms as base
from .pipeline_env import PipelineEnv
from .pipeline_spec import LESSONS
from .recovery_env import RecoveryEnv
from .strict_hold_state import (
    COMPLETE, FAIL, HOLD, REPLAY_WEIGHTS, TRUNCATED, VERSION,
    WINDOWS, WINDOW_WEIGHTS, StrictHoldState, strict_signals,
)


def reset_standing(env, env_ids):
    lessons = env.strict_hold_lesson[env_ids]
    base.reset_standing(env, env_ids, pose_scale=torch.where(lessons == 0, 0., 1.),
                        yaw_range=torch.where(lessons == 0, 0., torch.pi))
    # 原S0b保持全场随机格内位置，初姿也与原S0b一致。
    from .pipeline_spec import points
    robot = env.scene['robot_0']
    root = robot.data.root_state_w[env_ids].clone()
    position, _ = points(len(env_ids), env.device, env.cfg.evaluation)
    root[:, :2] = position+env.scene.env_origins[env_ids, :2]
    robot.write_root_state_to_sim(root, env_ids=env_ids)


class StrictHoldEnv(RecoveryEnv):
    """继承冻结安装接口；主动使用Pipeline初始化/step，禁止恢复状态机执行。"""

    # 每行与recovery_reward_trace同一控制步、同一环境；state phase用原枚举0..5。
    strict_hold_signal_names = (
        'drift_m', 'height_error_m', 'horizontal_speed_m_s', 'vertical_speed_m_s',
        'angular_speed_rad_s', 'tilt_rad', 'foot0_force_n', 'foot1_force_n',
        'racket_force_n', 'fell', 'old_potential', 'new_potential', 'old_phase',
        'new_phase', 'trial_id', 'window_ticks', 'terminal', 'hold_rate', 'quality',
        'margin_quality', 'enabled', 'reward_active', 'administrative_requested',
        'reason', 'tick', 'clock_s', 'strict_stable', 'hold_steps', 'hold_good_steps',
        'hold_start_tick', 'dt_s', 'gamma',
    )

    def __init__(self, cfg, **kwargs):
        if cfg.pipeline_lesson != 1 or cfg.pipeline_replay or cfg.force_active or cfg.force_hit:
            raise ValueError('严格准备课只允许无球S0b父接口和独立回放')
        if cfg.strict_hold_window_s not in WINDOWS:
            raise ValueError('严格保持窗必须为6/20/60/120秒')
        n, device = cfg.scene.num_envs, cfg.sim.device
        self._strict_hold_ready = False
        self.strict_hold_lesson = torch.full((n,), 2, device=device, dtype=torch.long)
        self.recovery_lesson = self.strict_hold_lesson  # 仅冻结接口兼容，不是恢复课状态。
        self.strict_hold_rows = []
        self.recovery_rows = self.strict_hold_rows
        self.recovery_manifest = None
        self.reset_counts = torch.zeros(3, device=device, dtype=torch.long)
        self.environment_counts = torch.zeros_like(self.reset_counts)
        self._window_weights = torch.tensor(WINDOW_WEIGHTS, device=device)
        self._replay_weights = torch.tensor(REPLAY_WEIGHTS, device=device)
        self.window_index = torch.zeros(n, device=device, dtype=torch.long)
        for name in ('window_resets', 'window_steps', 'window_hold_steps', 'window_completed',
                     'window_failures', 'window_administrative'):
            setattr(self, name, torch.zeros(4, device=device, dtype=torch.long))
        self.window_max_age_s = torch.zeros(4, device=device)
        # 绕过RecoveryEnv.__init__，不创建原恢复状态机、不采样扰动。
        PipelineEnv.__init__(self, cfg, **kwargs)
        self.strict_hold = StrictHoldState(n, self.device)
        self.recovery = self.strict_hold  # 安装器只调用reset；sent恒false。
        self.z_reset = torch.zeros(n, device=self.device)
        self.z_pre_push = torch.zeros_like(self.z_reset)
        self._strict_mask_history = torch.zeros((12, n), device=self.device, dtype=torch.long)
        self._strict_history_count = torch.zeros(n, device=self.device, dtype=torch.long)
        # 仅复用冻结安装器字段，永不应用外力或力矩。
        for name in ('request_kind', 'request_strength', 'applied_ticks'):
            setattr(self, name, torch.zeros(n, device=self.device, dtype=torch.long))
        for name in ('request_theta', 'request_amount'):
            setattr(self, name, torch.zeros(n, device=self.device))
        for name in ('push_force', 'push_torque'):
            setattr(self, name, torch.zeros((n, 3), device=self.device))
        self._strict_hold_ready = True
        self._reset_idx(torch.arange(n, device=self.device))

    def _select_replay(self, ids):
        if self.cfg.strict_hold_replay and not self.cfg.evaluation:
            self.strict_hold_lesson[ids] = torch.multinomial(self._replay_weights, len(ids), True)
        else:
            self.strict_hold_lesson[ids] = 2

    def _duration(self, n, lesson_ids=None):
        return torch.full((n,), float('inf'), device=self.device)

    def _diagnostics_enabled(self):
        return self.cfg.evaluation or self.cfg.strict_hold_diagnostics or self.cfg.recovery_diagnostics

    def _capture_rows(self, ids):
        if not self._diagnostics_enabled():
            return
        ended = (self.strict_hold.phase == COMPLETE) | (self.strict_hold.phase == FAIL) | (self.strict_hold.phase == TRUNCATED)
        selected = ids[(self.strict_hold_lesson[ids] == 2) & ended[ids]]
        for row in self.strict_hold.rows(selected):
            i = row['id']
            row.update(trial_id=int(self.trial_id[i]), cell=int(self.start_cell[i]),
                       strict_hold_warmup=True, force_world=[0., 0., 0.], torque_world=[0., 0., 0.])
            if hasattr(self, '_strict_diagnostic'):
                diagnostic = self._strict_diagnostic
                count = int(self._strict_history_count[i])
                row['terminal_strict_state'] = dict(control_tick=int(self.strict_hold.tick[i]),
                    old_phase=int(self.last_strict_hold_phase[i]), new_phase=int(self.strict_hold.phase[i]),
                    stable=bool(diagnostic['stable'][i]),
                    values={key: value[i].detach().cpu().tolist() for key, value in diagnostic['values'].items()},
                    conditions={key: bool(value[i]) for key, value in diagnostic['conditions'].items()},
                    condition_bit_order=list(diagnostic['conditions']),
                    last_condition_failure_masks=self._strict_mask_history[-count:, i].cpu().tolist() if count else [],
                    first_history_tick=int(self.strict_hold.tick[i])-count+1)
            self.strict_hold_rows.append(row)

    def _reset_idx(self, ids):
        if self._strict_hold_ready:
            self._capture_rows(ids)
            self.robot.instantaneous_wrench_composer.reset(ids)
            self.robot.permanent_wrench_composer.reset(ids)
        PipelineEnv._reset_idx(self, ids)
        if not self._strict_hold_ready:
            return
        root = self.robot.data.root_pos_w[ids]-self.scene.env_origins[ids]
        self.z_reset[ids] = root[:, 2]
        self.z_pre_push[ids] = root[:, 2]
        self._strict_mask_history[:, ids] = 0
        self._strict_history_count[ids] = 0
        choices = torch.multinomial(self._window_weights, len(ids), True)
        if self.cfg.evaluation:
            choices[:] = WINDOWS.index(self.cfg.strict_hold_window_s)
        self.window_index[ids] = choices
        windows = torch.tensor(WINDOWS, device=self.device, dtype=torch.long)[choices]*50
        self.strict_hold.reset(ids, torch.randint(25, 76, (len(ids),), device=self.device), windows)
        self.reset_counts += torch.bincount(self.strict_hold_lesson[ids], minlength=3)
        strict_ids = ids[self.strict_hold_lesson[ids] == 2]
        self.window_resets += torch.bincount(self.window_index[strict_ids], minlength=4)
        for lesson in (0, 1):
            old_ids = ids[self.strict_hold_lesson[ids] == lesson]
            if len(old_ids):
                group = torch.multinomial(torch.tensor(LESSONS[lesson].windows, device=self.device), len(old_ids), True)
                bounds = torch.tensor(((2., 6.), (6., 20.), (20., 60.)), device=self.device)[group]
                self.window_end[old_ids] = torch.ceil((bounds[:, 0]+torch.rand(len(old_ids), device=self.device)
                                                     *(bounds[:, 1]-bounds[:, 0]))/.02)*.02

    def install_recovery_exam(self, manifest):
        """原960题fixture或其192题子集，只复用冻结身体/lag/等待/窗口。"""
        if not self.cfg.evaluation or self.cfg.strict_hold_replay or manifest['window_s'] not in WINDOWS:
            raise ValueError('冻结准备课需evaluation、关闭回放、已登记保持窗')
        RecoveryEnv.install_recovery_exam(self, manifest)
        self.strict_hold_lesson.fill_(2)
        self.window_index.fill_(WINDOWS.index(manifest['window_s']))
        for name in ('request_kind', 'request_strength', 'request_theta', 'request_amount', 'applied_ticks',
                     'push_force', 'push_torque'):
            getattr(self, name).zero_()
        self._strict_mask_history.zero_()
        self._strict_history_count.zero_()
        self.window_end.fill_(float('inf'))
        self.robot.instantaneous_wrench_composer.reset()
        self.robot.permanent_wrench_composer.reset()

    install_strict_hold_exam = install_recovery_exam

    def _strict_values(self):
        root = self.robot.data.root_pos_w-self.scene.env_origins
        drift = (root[:, :2]-self.stand_target).norm(dim=-1)
        height = (root[:, 2]-self.z_reset).abs()
        speed = self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        vertical = self.robot.data.root_lin_vel_w[:, 2].abs()
        angular = self.robot.data.root_ang_vel_w.norm(dim=-1)
        tilt = torch.acos((-self.robot.data.projected_gravity_b[:, 2]).clamp(-1., 1.))
        feet_force = self.scene.sensors['feet_contact'].data.net_forces_w.norm(dim=-1)
        racket_force = self.scene.sensors['racket_ground_contact_0'].data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1)
        signals = strict_signals(drift, height, speed, vertical, angular, tilt, feet_force, racket_force, base.fallen(self))
        if self._diagnostics_enabled():
            self._strict_diagnostic = dict(values=dict(drift_m=drift, reset_height_error_m=height,
                pre_push_height_error_m=height, gated_height_error_m=height, horizontal_speed_m_s=speed,
                vertical_speed_m_s=vertical, angular_speed_rad_s=angular, tilt_rad=tilt,
                feet_force_n=feet_force, racket_force_n=racket_force), conditions=signals['conditions'], stable=signals['stable'])
        return signals, drift, height, angular, racket_force > 3.

    def _strict_state(self):
        signals, drift, height, angular, racket = self._strict_values()
        return signals['stable'], signals['quality'], drift, height, angular, racket

    def _update_task(self):
        # 父观测使用的统计与旧课奖励先按原样更新，不向Critic塞入准备阶段。
        success, fell, drift, speed, tilt = PipelineEnv._update_task(self)
        signals, drift, _, _, _ = self._strict_values()
        active = self.strict_hold_lesson == 2
        old = self.strict_hold.phase.clone()
        if self._diagnostics_enabled():
            old_potential = self.strict_hold.potential.clone()
        self.last_strict_hold_phase = old
        feedback, terminal, complete = self.strict_hold.advance(signals['stable'], signals['margin_quality'],
            signals['hold_rate'], fell, drift, enabled=active,
            administrative=self.episode_length_buf >= self.max_episode_length)
        self.task_reward_integral[active] = feedback[active]
        self.task_done[active] = self.strict_hold.phase[active] == FAIL
        self.window_end[complete] = self.clock[complete]
        self.environment_counts += torch.bincount(self.strict_hold_lesson, minlength=3)
        indices = self.window_index[active]
        self.window_steps += torch.bincount(indices, minlength=4)
        self.window_hold_steps += torch.bincount(self.window_index[active & (old == HOLD)], minlength=4)
        self.window_completed += torch.bincount(self.window_index[complete], minlength=4)
        self.window_failures += torch.bincount(self.window_index[active & (self.strict_hold.phase == FAIL)], minlength=4)
        self.window_administrative += torch.bincount(self.window_index[active & (self.strict_hold.phase == TRUNCATED)], minlength=4)
        self.window_max_age_s.scatter_reduce_(0, self.window_index,
            torch.where(active, self.clock, 0.), reduce='amax', include_self=True)
        if self._diagnostics_enabled():
            raw = self._strict_diagnostic['values']
            # stack在父step的autoreset前复制每列，禁止终态reset修改原始审计信号。
            reward_active = active & (old != COMPLETE) & (old != FAIL) & (old != TRUNCATED)
            audit = (
                raw['drift_m'], raw['reset_height_error_m'], raw['horizontal_speed_m_s'],
                raw['vertical_speed_m_s'], raw['angular_speed_rad_s'], raw['tilt_rad'],
                raw['feet_force_n'][:, 0], raw['feet_force_n'][:, 1], raw['racket_force_n'],
                fell.float(), old_potential, self.strict_hold.potential, old.float(),
                self.strict_hold.phase.float(), self.trial_id.float(), self.strict_hold.window_ticks.float(),
                terminal.float(), signals['hold_rate'], signals['quality'], signals['margin_quality'],
                active.float(), reward_active.float(), (self.episode_length_buf >= self.max_episode_length).float(),
                self.strict_hold.reason.float(), self.strict_hold.tick.float(), self.clock,
                signals['stable'].float(), self.strict_hold.hold_steps.float(), self.strict_hold.good_steps.float(),
                self.strict_hold.hold_start_tick.float(), torch.full_like(self.clock, self.step_dt),
                torch.full_like(self.clock, self.strict_hold.gamma),
            )
            self._strict_hold_signal_trace = torch.stack(audit, -1)
            mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            for bit, condition in enumerate(signals['conditions'].values()):
                mask |= (~condition).long() << bit
            self._strict_mask_history.copy_(torch.cat((self._strict_mask_history[1:], mask[None]), 0))
            self._strict_history_count[active] = (self._strict_history_count[active]+1).clamp_max(12)
            # phase沿用诊断0/1/5；第5列是HOLD起点，不代表真实push。
            phase = torch.where(old == HOLD, 5, old).float()
            self._strict_trace_prefix = torch.stack((phase, self.trial_id.float(), self.strict_hold.window_ticks.float(),
                self.clock.clone(), self.strict_hold.hold_start_tick.float(), signals['stable'].float()), -1)
            components = self.strict_hold.last_reward_components
            self._strict_trace_rewards = torch.stack((components['hold'], components['potential'],
                torch.zeros_like(components['hold']), components['failure']), -1)
        return torch.where(active, self.strict_hold.success, success), fell, drift, speed, tilt

    def step(self, action):
        result = PipelineEnv.step(self, action)
        if self._diagnostics_enabled():
            regular_names = [name for name in self.reward_manager.active_terms if name != 'task']
            regular = [self.reward_manager._step_reward[:, self.reward_manager.active_terms.index(name)]*.02
                       for name in regular_names]
            tail = torch.stack(regular, -1) if regular else self._strict_trace_rewards[:, :0]
            self.extras['recovery_reward_names'] = ['hold', 'potential', 'event', 'failure']+regular_names
            self.extras['recovery_reward_trace'] = torch.cat((self._strict_trace_prefix, self._strict_trace_rewards, tail), -1).detach().cpu()
            self.extras['strict_hold_signal_names'] = list(self.strict_hold_signal_names)
            self.extras['strict_hold_signal_trace'] = self._strict_hold_signal_trace.detach().cpu()
            self.extras['strict_hold_warmup'] = True
            self.extras['recovery_reward_phase_names'] = {0: 'PRE_STABLE', 1: 'WAIT', 5: 'POST_HOLD'}
            self.extras['recovery_reward_observation_origin'] = 'hold_start_not_a_push'
        return result

    def recovery_report(self):
        coverage = {}
        for index, window in enumerate(WINDOWS):
            current = (self.strict_hold_lesson == 2) & (self.window_index == index)
            coverage[f'2:{window}'] = dict(resets=int(self.window_resets[index]),
                environment_steps=int(self.window_steps[index]), observed_window_steps=int(self.window_hold_steps[index]),
                max_episode_age_s=float(self.window_max_age_s[index]), completed_windows=int(self.window_completed[index]),
                physical_failures=int(self.window_failures[index]), administrative_truncations=int(self.window_administrative[index]),
                unfinished_at_block_end=int(current.sum()))
        return dict(version=VERSION, strict_hold_warmup=True, curriculum_passed=False, safe_promotion_allowed=False,
            expected_reset_weights=list(REPLAY_WEIGHTS) if self.cfg.strict_hold_replay else [0., 0., 1.],
            reset_counts=self.reset_counts.cpu().tolist(), environment_steps=self.environment_counts.cpu().tolist(),
            coverage=coverage, physical_pushes=0, recovery_events=0, recovery_reward=0.,
            reward_components=['strict_hold', 'margin_potential', 'failure', 'unchanged_parent_regularization'])

    strict_hold_report = recovery_report
