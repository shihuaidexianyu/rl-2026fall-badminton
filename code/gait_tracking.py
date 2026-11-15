"""Finite-clip motion imitation in the existing free-body, racket-equipped T1.

This is a reference-conditioned tracking teacher, not the deployable command
student. Both keep the 206/238/23 dimensions, but their observation meanings differ.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_conjugate, quat_mul

from .assets.scene import PipelineSceneCfg
from .config import Actions, NoEvents, PipelinePPORunnerCfg
from .gait_reference import load_reference
from .motion_reference import JOINT_NAMES
from .rewards import normalized_power, racket_ground_support_penalty
from .sampling import StandingKinematics


def policy_observation(env):
    robot, ref, frame = env.robot, env.reference, env.frame
    root = robot.data.root_pos_w
    quat = robot.data.root_quat_w
    future = [(frame+offset).clamp(max=env.last_frame) for offset in (5, 10)]
    relative_rotation = matrix_from_quat(quat_mul(quat_conjugate(quat), ref["root_quat"][frame]))[:, :, :2].flatten(1)
    feet, feet_velocity = env.feet_state()
    def inverse_feet(value):
        return quat_apply_inverse(quat[:, None].expand(-1, 2, -1), value).flatten(1)

    observation = torch.cat((
        robot.data.projected_gravity_b, robot.data.root_ang_vel_b*.5, robot.data.root_lin_vel_b*2,
        robot.data.joint_pos-robot.data.default_joint_pos, robot.data.joint_vel*.05, env.previous_action,
        ref["joint_pos"][frame]-robot.data.default_joint_pos, ref["joint_vel"][frame]*.05,
        quat_apply_inverse(quat, ref["root_pos"][frame]+env.anchor-root), relative_rotation,
        quat_apply_inverse(quat, ref["root_vel"][frame])*2,
        quat_apply_inverse(quat, ref["root_ang_vel"][frame])*.5,
        (frame/env.last_frame)[:, None],
        *(ref["joint_pos"][index]-robot.data.default_joint_pos for index in future),
        inverse_feet(feet-root[:, None]), env.contacts().float(),
        *(quat_apply_inverse(quat, ref["root_pos"][index]+env.anchor-root) for index in future),
        inverse_feet(feet_velocity),
    ), -1)
    if observation.shape[-1] != 206:
        raise RuntimeError(f"Tracking observation must be 206, got {observation.shape}")
    return observation


def critic_observation(env):
    error = env.errors()
    forces = env.feet_sensor.data.force_matrix_w.sum(dim=2)
    privileged = torch.cat((
        env.robot.data.applied_torque/env.robot.data.joint_effort_limits.clamp_min(1),
        forces[:, :, 2]/500,
        (env.robot.data.root_pos_w[:, 2]-env.scene.env_origins[:, 2])[:, None],
        ((env.last_frame-env.frame)*env.step_dt)[:, None],
        torch.stack((error["joint"].sqrt(), error["root"].sqrt(), error["rotation"].sqrt(),
                     error["velocity"].sqrt(), error["feet"].sqrt()), -1),
    ), -1)
    return torch.cat((policy_observation(env), privileged.clamp(-5, 5)), -1)


def tracking_reward(env):
    error = env.errors()
    components = {
        "joint": 3*torch.exp(-error["joint"]/.09),
        "joint_velocity": torch.exp(-error["joint_velocity"]/9),
        "root": 2*torch.exp(-error["root"]/.0625),
        "rotation": torch.exp(-error["rotation"]/.25),
        "velocity": torch.exp(-error["velocity"]/.25),
        "feet": 2*torch.exp(-error["feet"]/.01),
        "contact": .5*(env.contacts() == (env.reference["contacts"][env.frame] > .5)).float().mean(-1),
    }
    for name, value in components.items():
        env.component_sum[name] += value*env.step_dt
    for name, value in error.items():
        env.error_sum[name] += value*env.step_dt
    return sum(components.values())


def foot_slip(env):
    _, velocity = env.feet_state()
    return (velocity[:, :, :2].square().sum(-1)*env.contacts()).sum(-1)


def failed(env):
    root_z = env.robot.data.root_pos_w[:, 2]-env.scene.env_origins[:, 2]
    error = env.errors()
    return ((root_z < .45) | (env.robot.data.projected_gravity_b[:, 2] > -.70710678)
            | (error["root"] > .75**2) | (error["joint"] > .8**2))


def reference_end(env):
    return env.frame >= env.last_frame


@configclass
class TrackingPolicyObs(ObservationGroupCfg):
    state = ObservationTermCfg(func=policy_observation)
    enable_corruption = False
    concatenate_terms = True


@configclass
class TrackingCriticObs(TrackingPolicyObs):
    state = ObservationTermCfg(func=critic_observation)


@configclass
class TrackingObservations:
    policy = TrackingPolicyObs()
    critic = TrackingCriticObs()


@configclass
class TrackingRewards:
    imitation = RewardTermCfg(func=tracking_reward, weight=1.)
    action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-.01)
    power = RewardTermCfg(func=normalized_power, weight=-.1,
                          params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])})
    joint_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-2.,
                                 params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])})
    slip = RewardTermCfg(func=foot_slip, weight=-.2)
    racket_ground = RewardTermCfg(func=racket_ground_support_penalty, weight=-2., params={
        "sensor_cfg": SceneEntityCfg("racket_ground_contact_0", body_names=["racket_link"]),
        "force_threshold": 3., "force_scale": 10., "max_penalty": 1.,
    })
    failure = RewardTermCfg(func=failed, weight=-100.)  # multiplied by dt => -2 per failure


@configclass
class TrackingTerminations:
    failure = TerminationTermCfg(func=failed)
    # The finite reference endpoint is an actual task endpoint, not a time-limit bootstrap.
    reference_end = TerminationTermCfg(func=reference_end)


@configclass
class GaitTrackingCfg(ManagerBasedRLEnvCfg):
    scene = PipelineSceneCfg(num_envs=4096, env_spacing=5.)
    observations = TrackingObservations()
    actions = Actions()
    events = NoEvents()
    rewards = TrackingRewards()
    terminations = TrackingTerminations()
    curriculum = commands = None
    reference_path = ""
    random_start = True
    reset_joint_noise = .015
    reset_velocity_noise = .03

    def __post_init__(self):
        self.decimation = 20
        self.sim.dt = .001
        self.sim.render_interval = 20
        self.sim.physx.gpu_max_rigid_patch_count = 2**20
        self.episode_length_s = 10.
        self.viewer.eye = (2., -3., 1.5)
        self.viewer.lookat = (0., 0., .7)


@configclass
class GaitTrackingRunnerCfg(PipelinePPORunnerCfg):
    experiment_name = "badmintonlab_gait_tracking"
    max_iterations = 3000
    save_interval = 50

    def __post_init__(self):
        self.policy.init_noise_std = .3
        self.algorithm.gamma = .99
        self.algorithm.learning_rate = 3e-4
        self.algorithm.num_mini_batches = 8
        self.algorithm.entropy_coef = .003
        self.algorithm.teacher_learning_rate = 0.
        self.algorithm.critic_warmup_iterations = 0


class GaitTrackingEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        if not cfg.reference_path:
            raise ValueError("GaitTracking requires an explicit new-data reference_path")
        if cfg.reset_joint_noise < 0 or cfg.reset_velocity_noise < 0:
            raise ValueError("Reset noise must be nonnegative")
        self.reference = load_reference(cfg.reference_path, cfg.sim.device)
        self.last_frame = self.reference["metadata"]["frames"]-1
        n, device = cfg.scene.num_envs, cfg.sim.device
        self.frame = torch.zeros(n, dtype=torch.long, device=device)
        self.start_frame = torch.zeros_like(self.frame)
        self.previous_action = torch.zeros(n, 23, device=device)
        self.anchor = torch.zeros(n, 3, device=device)
        self.teacher = self.sampler = None
        self.component_sum = {k: torch.zeros(n, device=device) for k in
                              ("joint", "joint_velocity", "root", "rotation", "velocity", "feet", "contact")}
        self.error_sum = {k: torch.zeros(n, device=device) for k in
                          ("joint", "joint_velocity", "root", "rotation", "velocity", "feet")}
        super().__init__(cfg, **kwargs)
        self._reset_idx(torch.arange(n, device=self.device))
        print("[新数据跟踪] "+json.dumps(self.reference["metadata"], ensure_ascii=False), flush=True)
        if cfg.log_dir:
            path = Path(cfg.log_dir)/"params/reference.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.reference["metadata"], ensure_ascii=False, indent=2)+"\n")
            torch.save(self.reference, path.with_suffix(".pt"))

    def load_managers(self):
        self.robot = self.scene["robot_0"]
        if list(self.robot.joint_names) != list(JOINT_NAMES):
            raise ValueError("Simulation joint names must match the named new reference")
        self.feet_sensor = self.scene.sensors["feet_contact"]
        self.feet_ids = self.robot.find_bodies(["left_foot_link", "right_foot_link"], preserve_order=True)[0]
        kin = StandingKinematics(list(JOINT_NAMES), self.device)
        self.foot_center_offset = torch.stack([vertices.mean(0) for vertices in kin.vertices])
        super().load_managers()

    def contacts(self):
        return self.feet_sensor.data.force_matrix_w.norm(dim=-1).amax(dim=-1) > 3

    def feet_state(self):
        quat = self.robot.data.body_quat_w[:, self.feet_ids]
        offset = quat_apply(quat, self.foot_center_offset.expand(self.num_envs, -1, -1))
        position = self.robot.data.body_pos_w[:, self.feet_ids]+offset
        velocity = (self.robot.data.body_lin_vel_w[:, self.feet_ids]
                    + torch.linalg.cross(self.robot.data.body_ang_vel_w[:, self.feet_ids], offset))
        return position, velocity

    def errors(self):
        ref, frame = self.reference, self.frame
        feet, _ = self.feet_state()
        dot = (self.robot.data.root_quat_w*ref["root_quat"][frame]).sum(-1).abs().clamp(0, 1)
        return {
            "joint": (self.robot.data.joint_pos-ref["joint_pos"][frame]).square().mean(-1),
            "joint_velocity": (self.robot.data.joint_vel-ref["joint_vel"][frame]).square().mean(-1),
            "root": (self.robot.data.root_pos_w-ref["root_pos"][frame]-self.anchor).square().sum(-1),
            "rotation": (2*torch.acos(dot)).square(),
            "velocity": (self.robot.data.root_lin_vel_w-ref["root_vel"][frame]).square().sum(-1),
            "feet": (feet-ref["feet_world"][frame]-self.anchor[:, None]).square().sum(-1).mean(-1),
        }

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        count = len(ids)
        frame = torch.zeros(count, dtype=torch.long, device=self.device)
        if self.cfg.random_start:
            frame = torch.randint(0, max(1, int(self.last_frame*.7)), (count,), device=self.device)
            frame[torch.rand(count, device=self.device) < .25] = 0
        self.frame[ids] = self.start_frame[ids] = frame
        self.anchor[ids] = self.scene.env_origins[ids]
        ref = self.reference
        root = self.robot.data.default_root_state[ids].clone()
        root[:, :3] = ref["root_pos"][frame]+self.anchor[ids]
        root[:, 3:7] = ref["root_quat"][frame]
        root[:, 7:10] = ref["root_vel"][frame]
        root[:, 10:13] = ref["root_ang_vel"][frame]
        q = ref["joint_pos"][frame].clone()
        dq = ref["joint_vel"][frame].clone()
        q += (2*torch.rand_like(q)-1)*self.cfg.reset_joint_noise
        dq += torch.randn_like(dq)*self.cfg.reset_velocity_noise
        limits = self.robot.data.soft_joint_pos_limits[ids]
        q = q.clamp(limits[..., 0], limits[..., 1])
        # Grounding is reset-only. No reference state is written during rollout.
        kin = self.kinematics if hasattr(self, "kinematics") else StandingKinematics(list(JOINT_NAMES), self.device)
        self.kinematics = kin
        root[:, 2] = kin.grounded_height(q, matrix_from_quat(root[:, 3:7]))+self.anchor[ids, 2]+.001
        self.robot.write_root_state_to_sim(root, env_ids=ids)
        self.robot.write_joint_state_to_sim(q, dq, env_ids=ids)
        self.previous_action[ids] = 0
        # Park the unused shuttle away from the robot.
        ball = self.scene["shuttle"].data.default_root_state[ids].clone()
        ball[:, :3] = self.scene.env_origins[ids]+torch.tensor([0., 4., .1], device=self.device)
        self.scene["shuttle"].write_root_state_to_sim(ball, env_ids=ids)
        for buffer in (*self.component_sum.values(), *self.error_sum.values()):
            buffer[ids] = 0

    def step(self, action):
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            self.scene.update(self.physics_dt)
        self.previous_action.copy_(self.action_manager.action)
        self.frame.add_(1).clamp_(max=self.last_frame)
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        # Finite clip endings are true terminal states; no hidden continuation or wrap.
        self.extras["terminal_ids"] = torch.empty(0, dtype=torch.long, device=self.device)
        self.extras.pop("episode", None)
        self.extras.pop("log", None)
        ids = self.reset_buf.nonzero().flatten()
        if len(ids):
            failure = failed(self)[ids]
            duration = self.episode_length_buf[ids]*self.step_dt
            denominator = duration.clamp_min(self.step_dt)
            log = {
                "Tracking/failure_rate": failure.float().mean(),
                "Tracking/clip_end_rate": ((self.frame[ids] >= self.last_frame) & ~failure).float().mean(),
                "Tracking/duration_s": duration.mean(),
                "Tracking/start_frame_mean": self.start_frame[ids].float().mean(),
            }
            for key, total in self.component_sum.items():
                log[f"Tracking/reward/{key}"] = (total[ids]/denominator).mean()
            for key, total in self.error_sum.items():
                log[f"Tracking/rmse/{key}"] = (total[ids]/denominator).sqrt().mean()
            self.recorder_manager.record_pre_reset(ids)
            self._reset_idx(ids)
            self.recorder_manager.record_post_reset(ids)
            self.extras["episode"] = {**self.extras.pop("log", {}), **log}
        self.command_manager.compute(dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras
