"""S0c内部严格稳态准备；原父观测/正则和物理步，无扰动、无safe晋级。"""
import torch

from . import ground_command_terms as base
from badmintonlab_game.env import PipelineEnv
from badmintonlab_game.lessons import LESSONS, points
from .strict_hold_state import FAIL, REPLAY_WEIGHTS, WINDOW_WEIGHTS, WINDOWS, StrictHoldState, strict_signals


def reset_standing(env, env_ids):
    lessons = env.strict_hold_lesson[env_ids]
    base.reset_standing(env, env_ids, pose_scale=torch.where(lessons == 0, 0., 1.),
                        yaw_range=torch.where(lessons == 0, 0., torch.pi))
    robot = env.scene['robot_0']
    root = robot.data.root_state_w[env_ids].clone()
    position, _ = points(len(env_ids), env.device, env.cfg.evaluation)
    root[:, :2] = position+env.scene.env_origins[env_ids, :2]
    robot.write_root_state_to_sim(root, env_ids=env_ids)


class StrictHoldEnv(PipelineEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.pipeline_lesson != 1 or cfg.pipeline_replay or cfg.force_active or cfg.force_hit:
            raise ValueError('严格准备课只允许无球S0b父接口和独立回放')
        if cfg.strict_hold_window_s not in WINDOWS:
            raise ValueError('严格保持窗必须为6/20/60/120秒')
        n, device = cfg.scene.num_envs, cfg.sim.device
        self.strict_hold_lesson = torch.full((n,), 2, device=device, dtype=torch.long)
        self._window_weights = torch.tensor(WINDOW_WEIGHTS, device=device)
        self._replay_weights = torch.tensor(REPLAY_WEIGHTS, device=device)
        super().__init__(cfg, **kwargs)
        self.strict_hold = StrictHoldState(n, self.device)
        self.z_reset = torch.zeros(n, device=self.device)
        self._reset_idx(torch.arange(n, device=self.device))

    def _select_replay(self, ids):
        if self.cfg.strict_hold_replay and not self.cfg.evaluation:
            self.strict_hold_lesson[ids] = torch.multinomial(self._replay_weights, len(ids), True)
        else:
            self.strict_hold_lesson[ids] = 2

    def _duration(self, n, lesson_ids=None):
        return torch.full((n,), float('inf'), device=self.device)

    def _reset_idx(self, ids):
        if hasattr(self, 'strict_hold'):
            self.robot.instantaneous_wrench_composer.reset(ids)
            self.robot.permanent_wrench_composer.reset(ids)
        super()._reset_idx(ids)
        if not hasattr(self, 'strict_hold'):
            return
        root = self.robot.data.root_pos_w[ids]-self.scene.env_origins[ids]
        self.z_reset[ids] = root[:, 2]
        choices = torch.multinomial(self._window_weights, len(ids), True)
        if self.cfg.evaluation:
            choices[:] = WINDOWS.index(self.cfg.strict_hold_window_s)
        windows = torch.tensor(WINDOWS, device=self.device, dtype=torch.long)[choices]*50
        self.strict_hold.reset(ids, torch.randint(25, 76, (len(ids),), device=self.device), windows)
        for lesson in (0, 1):
            old_ids = ids[self.strict_hold_lesson[ids] == lesson]
            if len(old_ids):
                group = torch.multinomial(torch.tensor(LESSONS[lesson].windows, device=self.device), len(old_ids), True)
                bounds = torch.tensor(((2., 6.), (6., 20.), (20., 60.)), device=self.device)[group]
                self.window_end[old_ids] = torch.ceil((bounds[:, 0]+torch.rand(len(old_ids), device=self.device)
                                                     *(bounds[:, 1]-bounds[:, 0]))/.02)*.02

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
        return signals, drift

    def _update_task(self):
        # 父观测使用的统计与旧课奖励先按原样更新，不向Critic塞入准备阶段。
        success, fell, drift, speed, tilt = PipelineEnv._update_task(self)
        signals, drift = self._strict_values()
        active = self.strict_hold_lesson == 2
        feedback, complete = self.strict_hold.advance(signals['stable'], signals['margin_quality'],
            signals['hold_rate'], fell, drift, enabled=active)
        self.task_reward_integral[active] = feedback[active]
        self.task_done[active] = self.strict_hold.phase[active] == FAIL
        self.window_end[complete] = self.clock[complete]
        return torch.where(active, self.strict_hold.success, success), fell, drift, speed, tilt
