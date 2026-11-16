"""S0c：真实1ms wrench、独立严格恢复计数、原样父206/238接口。"""
import math
import torch
from isaaclab.utils.math import matrix_from_quat
from .pipeline_env import PipelineEnv
from . import pipeline_terms, ground_command_terms as base, ground_command_persistent_terms as hold
from .pipeline_spec import LESSONS, BOUNDS
from .recovery_spec import TRAIN_RANGES, REPLAY_WEIGHTS, TRAIN_WINDOWS, TRAIN_WINDOW_WEIGHTS, validate_manifest, digest
from .recovery_state import RecoveryState, PRE, WAIT, HOLD, COMPLETE, FAIL


class RecoveryEnv(PipelineEnv):
    def __init__(self, cfg, **kwargs):
        n, device = cfg.scene.num_envs, cfg.sim.device
        self._recovery_ready = False
        self.recovery_lesson = torch.full((n,), 2, device=device, dtype=torch.long)
        self.recovery_rows = []
        self.recovery_manifest = None
        super().__init__(cfg, **kwargs)
        self.recovery = RecoveryState(n, self.device)
        # PhysX质量/惯量属性可存CPU；施扰计算固定在仿真设备，避免CUDA索引CPU。
        self.root_body_mass = self.robot.data.default_mass[:, 0].to(self.device).clone()
        self.root_body_inertia = self.robot.data.default_inertia[:, 0].to(self.device).reshape(n, 3, 3).clone()
        if (not torch.isfinite(self.root_body_mass).all() or not (self.root_body_mass > 0).all()
                or not torch.isfinite(self.root_body_inertia).all()
                or not (torch.linalg.eigvalsh(self.root_body_inertia) > 0).all()):
            raise RuntimeError('根刚体质量/惯量无效')
        self.z_reset = torch.zeros(n, device=self.device)
        self.z_pre_push = torch.zeros_like(self.z_reset)
        self.request_kind = torch.zeros(n, device=self.device, dtype=torch.long)
        self.request_strength = torch.zeros_like(self.request_kind)
        self.request_theta = torch.zeros_like(self.z_reset)
        self.request_amount = torch.zeros_like(self.z_reset)
        self.push_force = torch.zeros(n, 3, device=self.device)
        self.push_torque = torch.zeros_like(self.push_force)
        self.pre_velocity = torch.zeros(n, 6, device=self.device)
        self.post_velocity = torch.zeros_like(self.pre_velocity)
        self.push_quat = torch.zeros(n, 4, device=self.device)
        self.push_inertia = torch.zeros(n, 3, 3, device=self.device)
        self.applied_ticks = torch.zeros(n, device=self.device, dtype=torch.long)
        self.reset_counts = torch.zeros(3, device=self.device, dtype=torch.long)
        self.environment_counts = torch.zeros_like(self.reset_counts)
        self.coverage = {}
        self.reward_records = []
        self.wrench_audit = []
        self.diagnostic_push_scale = None
        self._strict_mask_history = torch.zeros((12, n), device=self.device, dtype=torch.long)
        self._strict_history_count = torch.zeros(n, device=self.device, dtype=torch.long)
        self._recovery_ready = True
        self._reset_idx(torch.arange(n, device=self.device))

    def _select_replay(self, ids):
        if self.cfg.recovery_replay and not self.cfg.evaluation:
            self.recovery_lesson[ids] = torch.multinomial(torch.tensor(REPLAY_WEIGHTS, device=ids.device), len(ids), True)
        else:
            self.recovery_lesson[ids] = 2

    def _duration(self, n, lesson_ids=None):
        # 父reset调用时只需占位；完整reset后逐课恢复原窗口。
        return torch.full((n,), float('inf'), device=self.device)

    def _reset_idx(self, ids):
        if self._recovery_ready:
            self.robot.instantaneous_wrench_composer.reset(ids)
            self.robot.permanent_wrench_composer.reset(ids)
        super()._reset_idx(ids)
        if not self._recovery_ready:
            return
        self._strict_mask_history[:, ids] = 0
        self._strict_history_count[ids] = 0
        root = self.robot.data.root_pos_w[ids]-self.scene.env_origins[ids]
        self.z_reset[ids] = root[:, 2]
        self.z_pre_push[ids] = root[:, 2]
        for name in ('request_kind', 'request_strength', 'applied_ticks'):
            getattr(self, name)[ids] = 0
        for name in ('push_force', 'push_torque', 'pre_velocity', 'post_velocity'):
            getattr(self, name)[ids] = 0
        n = len(ids)
        windows = torch.tensor(TRAIN_WINDOWS, device=self.device)
        choices = torch.multinomial(torch.tensor(TRAIN_WINDOW_WEIGHTS, device=self.device), n, True)
        selected = windows[choices]
        if self.cfg.evaluation:
            selected[:] = self.cfg.recovery_window_s
        wait = torch.randint(25, 76, (n,), device=self.device)
        self.recovery.reset(ids, wait, (selected/.02).long())
        self.request_kind[ids] = torch.randint(0, 2, (n,), device=self.device)
        self.request_strength[ids] = torch.randint(0, 3, (n,), device=self.device)
        self.request_theta[ids] = torch.rand(n, device=self.device)*(2*math.pi)
        ranges = torch.tensor(TRAIN_RANGES, device=self.device)[self.request_kind[ids], self.request_strength[ids]]
        self.request_amount[ids] = ranges[:, 0]+torch.rand(n, device=self.device)*(ranges[:, 1]-ranges[:, 0])
        self.reset_counts += torch.bincount(self.recovery_lesson[ids], minlength=3)
        for lesson in (0, 1):
            old_ids = ids[self.recovery_lesson[ids] == lesson]
            if len(old_ids):
                weights = torch.tensor(LESSONS[lesson].windows, device=self.device)
                group = torch.multinomial(weights, len(old_ids), True)
                bounds = torch.tensor(((2., 6.), (6., 20.), (20., 60.)), device=self.device)[group]
                duration = torch.ceil((bounds[:, 0]+torch.rand(len(old_ids), device=self.device)*(bounds[:, 1]-bounds[:, 0]))/.02)*.02
                self.window_end[old_ids] = duration
        self._record_coverage('resets', ids)

    def _record_coverage(self, key, ids):
        if not self._recovery_ready:
            return
        for lesson in (0, 1, 2):
            selected = ids[self.recovery_lesson[ids] == lesson]
            if not len(selected):
                continue
            window_values = (6, 20, 60, 120) if lesson == 2 else (0,)
            for window in window_values:
                subset = selected if lesson != 2 else selected[self.recovery.window_ticks[selected] == window*50]
                if not len(subset):
                    continue
                item = self.coverage.setdefault(f'{lesson}:{window}', dict(resets=0, environment_steps=0,
                    max_episode_age_s=0., observed_window_steps=0, completed_windows=0, physical_failures=0))
                item[key] = item.get(key, 0)+len(subset)
                item['max_episode_age_s'] = max(item['max_episode_age_s'], float(self.clock[subset].max()))
                if key == 'environment_steps' and lesson == 2:
                    item['observed_window_steps'] += int((self.recovery.push_end[subset] >= 0).sum())

    def install_recovery_exam(self, manifest):
        if self.cfg.recovery_replay or manifest['events'] != 1 or len(manifest['rows']) != self.num_envs:
            raise ValueError('S0c考试需单课、单事件、完整960题manifest')
        if manifest.get('rows_sha256') != digest(manifest['rows']):
            raise ValueError('manifest逐题哈希不符')
        if len(manifest['rows']) == 960:
            validate_manifest(manifest)
        self.recovery_manifest = manifest
        ids = torch.arange(self.num_envs, device=self.device)
        rows = manifest['rows']
        state = self.robot.data.root_state_w.clone()
        cells = torch.tensor([r['cell'] for r in rows], device=self.device)
        x = BOUNDS[0]+(cells//6+.5)*(BOUNDS[1]-BOUNDS[0])/6
        y = BOUNDS[2]+(cells%6+.5)*(BOUNDS[3]-BOUNDS[2])/6
        state[:, :2] = torch.stack((x, y), -1)+self.scene.env_origins[:, :2]
        state[:, 7:] = 0
        if all('initial_state' in row for row in rows):
            initial=[row['initial_state'] for row in rows]
            local=torch.tensor([v['root_local'] for v in initial],device=self.device)
            state.copy_(local);state[:,:3]+=self.scene.env_origins
            q=torch.tensor([v['joint_position'] for v in initial],device=self.device)
            dq=torch.tensor([v['joint_velocity'] for v in initial],device=self.device)
            self.robot.write_joint_state_to_sim(q,dq,env_ids=ids)
            self.q_history[:]=(q-self.robot.data.default_joint_pos)[None]
            self.a_history.zero_()
            for name,actuator in self.robot.actuators.items():
                delays=torch.tensor([v['actuator_delays'][name] for v in initial],device=self.device,dtype=torch.int)
                if (delays<10).any() or (delays>40).any():raise ValueError('冻结延迟越界')
                for field in ('positions_delay_buffer','velocities_delay_buffer','efforts_delay_buffer'):
                    buffer=getattr(actuator,field);buffer.set_time_lag(delays);buffer.reset()
        elif any('initial_state' in row for row in rows):
            raise ValueError('不能部分恢复冻结初始状态')
        self.robot.write_root_state_to_sim(state, env_ids=ids)
        root = state[:, :3]-self.scene.env_origins
        self.stand_target[:] = root[:, :2]
        self.strike_target[:] = root
        self.start_cell[:] = cells
        self.z_reset[:] = root[:, 2]
        self.z_pre_push[:] = root[:, 2]
        self.recovery.reset(ids, torch.tensor([r['wait_ticks'] for r in rows], device=self.device),
                            torch.full((self.num_envs,), manifest['window_s']*50, device=self.device, dtype=torch.long))
        events = [r['events'][0] for r in rows]
        for field, name in [('kind', 'request_kind'), ('strength', 'request_strength'),
                            ('theta', 'request_theta'), ('requested', 'request_amount')]:
            getattr(self, name)[:] = torch.tensor([e[field] for e in events], device=self.device)
        self._send(ids, holding=True)
        self.recovery_rows.clear()

    def _prepare_push(self):
        pulse = self.recovery.prepare() & (self.recovery_lesson == 2)
        ids = pulse.nonzero().flatten()
        if not len(ids):
            return ids
        root = self.robot.data.root_pos_w-self.scene.env_origins
        self.z_pre_push[ids] = root[ids, 2]
        direction = torch.stack((self.request_theta[ids].cos(), self.request_theta[ids].sin(),
                                 torch.zeros(len(ids), device=self.device)), -1)
        rotation = matrix_from_quat(self.robot.data.body_link_quat_w[ids, 0])
        inertia = self.root_body_inertia[ids]
        world = rotation@inertia@rotation.transpose(-1, -2)
        mass = self.root_body_mass[ids]
        lin = self.request_kind[ids] == 0
        omega = torch.stack((-direction[:, 1], direction[:, 0], direction[:, 2]), -1)*self.request_amount[ids, None]
        self.push_force[ids] = direction*(mass*self.request_amount[ids]/.020*lin)[:, None]
        self.push_torque[ids] = (world@omega[..., None]).squeeze(-1)/.020*(~lin)[:, None]
        if self.diagnostic_push_scale is not None:
            self.push_force[ids] *= self.diagnostic_push_scale[ids, None]
            self.push_torque[ids] *= self.diagnostic_push_scale[ids, None]
        if self.cfg.recovery_no_push:
            self.push_force[ids] = 0; self.push_torque[ids] = 0
        self.push_inertia[ids] = world
        self.push_quat[ids] = self.robot.data.body_link_quat_w[ids, 0]
        self.pre_velocity[ids] = torch.cat((self.robot.data.root_lin_vel_w[ids], self.robot.data.root_ang_vel_w[ids]), -1)
        return ids

    def _strict_state(self):
        root = self.robot.data.root_pos_w-self.scene.env_origins
        drift = (root[:, :2]-self.stand_target).norm(dim=-1)
        reset_height = (root[:, 2]-self.z_reset).abs()
        height = torch.where(self.recovery.sent,
            torch.maximum(reset_height, (root[:, 2]-self.z_pre_push).abs()), reset_height)
        speed = self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        vertical = self.robot.data.root_lin_vel_w[:, 2].abs()
        angular = self.robot.data.root_ang_vel_w.norm(dim=-1)
        tilt = torch.acos((-self.robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
        feet_force = self.scene.sensors['feet_contact'].data.net_forces_w.norm(dim=-1)
        racket_force = self.scene.sensors['racket_ground_contact_0'].data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1)
        feet = feet_force > 3
        racket = racket_force > 3
        conditions = dict(drift=drift <= .2, height=height <= .1, horizontal_speed=speed <= .1,
            vertical_speed=vertical <= .1, angular_speed=angular <= .2, tilt=tilt <= math.pi/36,
            both_feet=feet.all(-1), racket_clear=~racket, not_fallen=~base.fallen(self))
        stable = torch.stack(list(conditions.values()), -1).all(-1)
        # 仅诊断缓存；终态行在reset之前读取，与判定共用同一次原值/布尔条件。
        if self.cfg.evaluation or getattr(self.cfg, 'recovery_diagnostics', False):
            self._strict_diagnostic = dict(values=dict(drift_m=drift,
                reset_height_error_m=reset_height,
                pre_push_height_error_m=(root[:, 2]-self.z_pre_push).abs(),
                gated_height_error_m=height, horizontal_speed_m_s=speed, vertical_speed_m_s=vertical,
                angular_speed_rad_s=angular, tilt_rad=tilt, feet_force_n=feet_force,
                racket_force_n=racket_force), conditions=conditions, stable=stable)
        pieces = [(1-v/limit).clamp(0, 1) for v, limit in
                  [(drift, .2), (height, .1), (speed, .1), (vertical, .1), (angular, .2), (tilt, math.pi/36)]]
        quality = (sum(pieces)+feet.float().mean(-1)+(~racket).float())/8
        return stable, quality, drift, height, angular, racket

    def _update_task(self):
        # 父Critic的stable_time/hold_good_steps等仍由父原判据更新。
        success, fell, d, speed, tilt = super()._update_task()
        stable, quality, drift, height, angular, racket = self._strict_state()
        if self.cfg.evaluation or getattr(self.cfg, 'recovery_diagnostics', False):
            masks = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            for bit, condition in enumerate(self._strict_diagnostic['conditions'].values()):
                masks |= (~condition).long() << bit
            self._strict_mask_history.copy_(torch.cat((self._strict_mask_history[1:], masks[None]), 0))
            self._strict_history_count.add_(1).clamp_max_(12)
        old = self.recovery.phase.clone()
        feedback, done, complete = self.recovery.advance(stable, quality, fell, drift, height)
        active = self.recovery_lesson == 2
        parent_quality = torch.exp(-(d/.2).square()-(speed/.25).square()-(angular/.5).square()
            -((tilt-math.pi/36).clamp_min(0)/(math.pi/18)).square())
        parent_quality *= (self.scene.sensors['feet_contact'].data.net_forces_w.norm(dim=-1).amax(-1)>3)*~racket
        h = hold.hold_rate(parent_quality, (d<=.2)&(speed<=.25)&(angular<=.5)&(tilt<=math.pi/12)
                           &(self.scene.sensors['feet_contact'].data.net_forces_w.norm(dim=-1).amax(-1)>3)&~racket, angular, racket)
        h = torch.where(stable, h, h.clamp_max(0))*.02
        h *= (old == PRE) | (old == WAIT) | (old == HOLD)
        self.task_reward_integral[active] = (h+feedback)[active]
        self.environment_counts += torch.bincount(self.recovery_lesson, minlength=3)
        all_ids = torch.arange(self.num_envs, device=self.device)
        self._record_coverage('environment_steps', all_ids)
        self._record_coverage('completed_windows', (active & complete).nonzero().flatten())
        self._record_coverage('physical_failures', (active & done & ~complete).nonzero().flatten())
        self.window_end[active & complete] = self.clock[active & complete]
        self.task_done[active] = done[active] & ~complete[active]
        self.last_hold_reward=h
        self.last_recovery_phase=old
        self.last_strict_stable=stable
        return torch.where(active, self.recovery.success, success), fell, d, speed, tilt

    def recovery_report(self):
        coverage = {k: dict(v, unfinished_at_block_end=0) for k, v in self.coverage.items()}
        for window in TRAIN_WINDOWS:
            key = f'2:{window}'
            ids = (self.recovery_lesson == 2) & (self.recovery.window_ticks == window*50)
            if key in coverage:
                coverage[key]['unfinished_at_block_end'] = int(ids.sum())
        return dict(expected_reset_weights=list(REPLAY_WEIGHTS) if self.cfg.recovery_replay else [0, 0, 1],
                    reset_counts=self.reset_counts.tolist(), environment_steps=self.environment_counts.tolist(),
                    coverage=coverage)

    def close(self):
        if hasattr(self, 'robot'):
            self.robot.instantaneous_wrench_composer.reset()
            self.robot.permanent_wrench_composer.reset()
        super().close()

    def step(self,action):
        pulse_ids = self._prepare_push()
        self.hit_event.zero_(); self.contact_end_event.zero_()
        self.action_manager.process_action(action.to(self.device)); self.recorder_manager.record_pre_step()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter+=1
            if self.cfg.pipeline_lesson<5:
                # 无球课不计算未激活的球阻力/碰撞/判罚，保留同一20次1ms物理。
                if len(pulse_ids):
                    self.robot.instantaneous_wrench_composer.set_forces_and_torques(
                        forces=self.push_force[pulse_ids, None], torques=self.push_torque[pulse_ids, None],
                        body_ids=[0], env_ids=pulse_ids, is_global=True)
                    self.applied_ticks[pulse_ids] += 1
                    if self.cfg.recovery_wrench_audit:
                        composer = self.robot.instantaneous_wrench_composer
                        rotation = matrix_from_quat(self.robot.data.body_link_quat_w[pulse_ids, 0])
                        forces = composer.composed_force_as_torch
                        torques = composer.composed_torque_as_torch
                        actual_f = (rotation@forces[pulse_ids, 0, :, None]).squeeze(-1)
                        actual_t = (rotation@torques[pulse_ids, 0, :, None]).squeeze(-1)
                        other_f = forces.clone(); other_t = torques.clone()
                        other_f[pulse_ids, 0] = 0; other_t[pulse_ids, 0] = 0
                        self.wrench_audit.append(dict(physics_tick=self._sim_step_counter,
                            env_ids=pulse_ids.tolist(), body_id=0,
                            force_error=float((actual_f-self.push_force[pulse_ids]).abs().max()),
                            torque_error=float((actual_t-self.push_torque[pulse_ids]).abs().max()),
                            other_force_max=float(other_f.abs().max()), other_torque_max=float(other_t.abs().max())))
                self.action_manager.apply_action();self.scene.write_data_to_sim();self.sim.step(render=False)
                self.recorder_manager.record_post_physics_decimation_step();self.scene.update(dt=self.physics_dt)
                self.physics_ticks+=1
            else:
                self._physics()
        if len(pulse_ids):
            self.post_velocity[pulse_ids] = torch.cat((self.robot.data.root_lin_vel_w[pulse_ids],
                self.robot.data.root_ang_vel_w[pulse_ids]), -1)
        self.clock.copy_(self.physics_ticks*self.physics_dt)
        self._deliver();self._packet_updates();self._deliver(); self.frontend.advance(self.step_dt)
        self.q_history.copy_(torch.cat(((self.robot.data.joint_pos-self.robot.data.default_joint_pos)[None],self.q_history[:-1]),0))
        self.a_history.copy_(torch.cat((self.action_manager.action[None],self.a_history[:-1]),0))
        self.control_steps_executed+=1; self.episode_length_buf+=1; self.common_step_counter+=1
        if self.cfg.pipeline_replay:
            # 在可能发生reset之前记账，确保环境步归入本步实际执行的课别。
            self.replay_environment_steps+=torch.bincount(self.sampled_lesson,minlength=len(LESSONS))
        success,fell,d,speed,tilt=self._update_task()
        self.reset_buf=self.termination_manager.compute()
        recovery_active = self.recovery_lesson == 2
        recovery_failed = recovery_active & (self.recovery.phase == FAIL)
        self.reset_terminated = self.termination_manager.terminated | recovery_failed
        self.reset_time_outs = self.termination_manager.time_outs & ~recovery_failed
        self.reset_buf = self.reset_terminated | self.reset_time_outs
        administrative = recovery_active & self.reset_time_outs & (self.recovery.phase != COMPLETE)
        self.recovery.administrative |= administrative
        self.reward_buf=self.reward_manager.compute(dt=self.step_dt)
        if getattr(self.cfg,'recovery_diagnostics',False):
            regular_names=[name for name in self.reward_manager.active_terms if name!='task']
            regular=[self.reward_manager._step_reward[:,self.reward_manager.active_terms.index(name)]*.02 for name in regular_names]
            self.extras['recovery_reward_names']=['hold','potential','event','failure']+regular_names
            self.extras['recovery_reward_trace']=torch.stack([self.last_recovery_phase.float(),self.trial_id.float(),
                self.recovery.window_ticks.float(),self.clock,self.recovery.push_end.float(),
                self.last_strict_stable.float(),self.last_hold_reward,
                *[self.recovery.last_reward_components[k] for k in ('potential','event','failure')],*regular],-1).detach().cpu()

        terminal=(self.reset_time_outs&~self.reset_terminated).nonzero().flatten()
        self.extras['ground_terminal_ids']=terminal
        self.extras.pop('ground_terminal_critic',None)
        if len(terminal): self.extras['ground_terminal_critic']=pipeline_terms.critic_observation(self)[terminal].clone()
        ids=self.reset_buf.nonzero().flatten(); log=None
        if len(ids):
            complete=self.clock>=self.window_end-1e-6
            success&=complete&~fell
            self.outcome_counts+=torch.stack((torch.as_tensor(len(ids),device=self.device),success[ids].sum(),fell[ids].sum()))
            log={'Pipeline/success':success[ids].float().mean(),'Pipeline/fall':fell[ids].float().mean(),
                 'Pipeline/hold_quality':(self.hold_good_steps[ids]/self.hold_total_steps[ids].clamp_min(1)).mean()}
            if self.cfg.evaluation:
                fields={'id':torch.arange(self.num_envs,device=self.device),'trial_id':self.trial_id,'success':success,'fall':fell,
                        'window_complete':complete,'elapsed':self.clock,'start_cell':self.start_cell,
                        'planned_commands':self.planned_commands,'successful_commands':self.successful_commands,
                        'hold_good_steps':self.hold_good_steps,'hold_total_steps':self.hold_total_steps,
                        'max_hold_error':self.max_hold_error,'max_bad_streak':self.max_bad_streak,'max_speed':self.max_speed}
                self.completed_rows.append({k:v[ids].detach().cpu().clone() for k,v in fields.items()})
            if self.cfg.evaluation or getattr(self.cfg,'recovery_diagnostics',False):
                recovery_ids = ids[self.recovery_lesson[ids] == 2]
                for row in self.recovery.rows(recovery_ids):
                    i = row['id']
                    row.update(trial_id=int(self.trial_id[i]), cell=int(self.start_cell[i]),
                        force_world=self.push_force[i].tolist(), torque_world=self.push_torque[i].tolist(),
                        physical_ticks=int(self.applied_ticks[i]), push_end_tick=int(self.recovery.push_end[i]),
                        pre_velocity=self.pre_velocity[i].tolist(), post_velocity=self.post_velocity[i].tolist(),
                        mass=float(self.robot.data.default_mass[i, 0]),
                        inertia_body=self.robot.data.default_inertia[i, 0].reshape(3, 3).tolist(),
                        inertia_world=self.push_inertia[i].tolist(), body_link_quat=self.push_quat[i].tolist(),
                        root_body=self.robot.body_names[0], z_reset=float(self.z_reset[i]),
                        z_pre_push=float(self.z_pre_push[i]))
                    diagnostic = self._strict_diagnostic
                    row['terminal_strict_state'] = dict(
                        control_tick=int(self.recovery.tick[i]),
                        old_phase=int(self.last_recovery_phase[i]), new_phase=int(self.recovery.phase[i]),
                        stable=bool(diagnostic['stable'][i]),
                        values={key: value[i].detach().cpu().tolist()
                                for key, value in diagnostic['values'].items()},
                        conditions={key: bool(value[i]) for key, value in diagnostic['conditions'].items()},
                        condition_bit_order=list(diagnostic['conditions']),
                        last_condition_failure_masks=self._strict_mask_history[
                            -int(self._strict_history_count[i]):, i].cpu().tolist(),
                        first_history_tick=int(self.recovery.tick[i]-self._strict_history_count[i]+1))
                    self.recovery_rows.append(row)
            self.recorder_manager.record_pre_reset(ids); self._reset_idx(ids); self.recorder_manager.record_post_reset(ids)
        if log: self.extras.setdefault('log',{}).update(log)
        self._reveal_commands(); self.command_manager.compute(dt=self.step_dt)
        self.obs_buf=pipeline_terms.compute_observations(self,update_history=True)
        return self.obs_buf,self.reward_buf,self.reset_terminated,self.reset_time_outs,self.extras
