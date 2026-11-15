"""Destination-conditioned walking with a local new-data motion prior.

The command student's original 206/238 observations and 23 actions are retained.
No reference phase or future reference enters the policy; no old policy is loaded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse

from .config import PipelineCfg, PipelinePPOCfg, PipelinePPORunnerCfg, Rewards
from .env import PipelineEnv
from .gait_goal_features import (
    GOAL_MOTION_SUMS,
    goal_motion_step,
    local_motion_features,
    prior_gate,
    reference_motion_features,
    sample_goal_offsets,
    summarize_goal_motion,
)
from .gait_reference import load_reference
from .motion_reference import JOINT_NAMES
from .observations import foot_support


def grounded_foot_slip(env):
    _, velocity = env.local_feet_state()
    return (velocity[..., :2].square().sum(-1)*foot_support(env)).sum(-1)


def upper_body_posture(env):
    index = env.upper_body_indices
    return (env.robot.data.joint_pos[:, index]-env.robot.data.default_joint_pos[:, index]).square().mean(-1)


@configclass
class GoalRewards(Rewards):
    feet_slip = RewardTermCfg(func=grounded_foot_slip, weight=-.4)
    upper_body = RewardTermCfg(func=upper_body_posture, weight=-.1)


@configclass
class GaitGoalCfg(PipelineCfg):
    reference_path = ""
    goal_distance = (.4, 1.)
    goal_direction = "random"
    goal_budget_s = 5.
    goal_hold_s = 1.
    rewards = GoalRewards()

    def __post_init__(self):
        super().__post_init__()
        self.lesson = 2
        self.adaptive_curriculum = self.moving_stop = self.contact_warmup = self.official_serve = False
        self.footwork_teacher = self.stability_teacher = ""
        self.gait_clock = False
        self.observation_scale_version = 2
        self.fall_penalty = 5.
        self.survival_reward = .2
        self.only_positive_rewards = False
        self.direction_reward_weight = 1.
        self.stall_penalty = .5
        self.velocity_tracking_weight = 2.
        self.velocity_tracking_speed = .6
        self.velocity_tracking_sigma = .25
        self.settle_weight = 2.
        self.early_arrival_weight = 4.
        self.step_reward_weight = 1.
        self.step_reward_cap = 2.
        self.rewards.power.weight = -.15
        self.rewards.action_rate.weight = -.01
        self.scene.num_envs = 4096


@configclass
class GaitGoalPPOCfg(PipelinePPOCfg):
    class_name = "MotionPriorPPO"
    motion_prior_learning_rate = 1e-4
    motion_prior_reward_weight = .5
    motion_prior_gradient_penalty = 5.
    motion_prior_dt = .02
    motion_prior_epochs = 2
    motion_prior_batch_size = 1024
    motion_prior_mini_batches = 4


@configclass
class GaitGoalRunnerCfg(PipelinePPORunnerCfg):
    experiment_name = "badmintonlab_gait_goal"
    max_iterations = 3000
    save_interval = 50
    algorithm = GaitGoalPPOCfg(
        value_loss_coef=1., use_clipped_value_loss=False, clip_param=.2, entropy_coef=.003,
        num_learning_epochs=5, num_mini_batches=8, learning_rate=3e-4, schedule="adaptive",
        gamma=.99, lam=.95, desired_kl=.01, max_grad_norm=1.,
    )

    def __post_init__(self):
        self.policy.init_noise_std = .3


class GaitGoalEnv(PipelineEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.footwork_teacher or cfg.stability_teacher or cfg.adaptive_curriculum or cfg.lesson != 2:
            raise ValueError("New-data goal task requires fixed no-hit lesson 2 and no old teachers")
        if not .3 <= cfg.goal_distance[0] <= cfg.goal_distance[1] <= 1.5:
            raise ValueError("Initial new-data goal distances must lie in [0.3,1.5] m")
        if (not all(math.isfinite(x) for x in (cfg.goal_budget_s, cfg.goal_hold_s))
                or cfg.goal_budget_s < 2 or cfg.goal_hold_s < .3):
            raise ValueError("Goal budget/hold must allow motion and measurable stopping")
        self.motion_reference = load_reference(cfg.reference_path, cfg.sim.device)
        self.motion_prior_reference_features = reference_motion_features(self.motion_reference)
        self.motion_prior_reference_info = {
            **self.motion_reference["metadata"],
            "task": "destination_and_stop_with_new_data_local_motion_prior",
            "motion_prior_features": "12 leg q, 12 leg dq*0.05, gravity3, root height1, feet relative6",
            "motion_prior_dim": 34,
            "excluded": ["source world XY", "source root horizontal velocity", "world foot trajectories",
                         "reference phase", "inferred reference contact labels", "source upper-body motion"],
            "policy_observation": "original Pipeline 206D command student; no reference input",
            "reference_endpoint_resets_body": False,
        }
        n = cfg.scene.num_envs
        self.motion_prior_next = torch.zeros(n, 34, device=cfg.sim.device)
        self.motion_prior_active = torch.zeros(n, device=cfg.sim.device)
        self.goal_slip_sum = torch.zeros(n, device=cfg.sim.device)
        self.goal_slip_steps = torch.zeros(n, device=cfg.sim.device)
        self.goal_motion_sums = {name: torch.zeros(n, device=cfg.sim.device) for name in GOAL_MOTION_SUMS}
        super().__init__(cfg, **kwargs)
        if cfg.log_dir:
            path = Path(cfg.log_dir)/"params/motion_prior.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.motion_prior_reference_info, ensure_ascii=False, indent=2)+"\n")
            torch.save(self.motion_reference, path.with_suffix(".pt"))
        print("[目标与新数据先验] "+json.dumps(self.motion_prior_reference_info, ensure_ascii=False), flush=True)

    def load_managers(self):
        # Feet/posture reward terms are resolved after Pipeline's handles are initialized.
        self.robot = self.scene["robot_0"]
        if list(self.robot.joint_names) != list(JOINT_NAMES):
            raise ValueError("New-data leg features require the exact named simulation joint order")
        self.goal_feet_ids = self.robot.find_bodies(["left_foot_link", "right_foot_link"], preserve_order=True)[0]
        from .sampling import StandingKinematics

        kin = StandingKinematics(self.robot.joint_names, self.device)
        self.goal_foot_center = torch.stack([vertices.mean(0) for vertices in kin.vertices])
        self.upper_body_indices = [i for i, name in enumerate(self.robot.joint_names)
                                   if "Shoulder" in name or "Elbow" in name]
        super().load_managers()

    def local_feet_state(self):
        quat = self.robot.data.body_quat_w[:, self.goal_feet_ids]
        offset = quat_apply(quat, self.goal_foot_center.expand(self.num_envs, -1, -1))
        position = self.robot.data.body_pos_w[:, self.goal_feet_ids]+offset
        velocity = self.robot.data.body_lin_vel_w[:, self.goal_feet_ids]+torch.linalg.cross(
            self.robot.data.body_ang_vel_w[:, self.goal_feet_ids], offset)
        return position, velocity

    def motion_prior_features(self):
        feet, _ = self.local_feet_state()
        relative = quat_apply_inverse(self.robot.data.root_quat_w[:, None].expand(-1, 2, -1),
                                      feet-self.robot.data.root_pos_w[:, None])
        height = self.robot.data.root_pos_w[:, 2]-self.scene.env_origins[:, 2]
        return local_motion_features(self.robot.data.joint_pos, self.robot.data.joint_vel,
                                     self.robot.data.projected_gravity_b, height, relative)

    def _reset_robot(self, ids):
        joints = self.robot.data.default_joint_pos[ids].clone()
        joints += (2*torch.rand_like(joints)-1)*.015
        limits = self.robot.data.soft_joint_pos_limits[ids]
        joints = joints.clamp(limits[..., 0], limits[..., 1])
        state = self.robot.data.default_root_state[ids].clone()
        state[:, :2] = self.scene.env_origins[ids, :2]+torch.tensor([-3.9, 0.], device=self.device)
        state[:, 3:7] = torch.tensor([1., 0., 0., 0.], device=self.device)
        state[:, 2] = self.scene.env_origins[ids, 2]+self.standing_kinematics.grounded_height(
            joints, matrix_from_quat(state[:, 3:7]))
        state[:, 7:] = 0
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
        self.robot.set_joint_position_target(joints, env_ids=ids)
        self.robot.set_joint_velocity_target(torch.zeros_like(joints), env_ids=ids)
        self.robot.set_joint_effort_target(torch.zeros_like(joints), env_ids=ids)
        self.robot.write_root_state_to_sim(state, env_ids=ids)

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        # Every episode has a destination; no 20% reference/hold-only sampling.
        self.planned_commands[ids] = 1
        self.next_command_time[ids] = .4
        self.window_end[ids] = torch.inf
        self.goal_slip_sum[ids] = self.goal_slip_steps[ids] = 0
        for value in self.goal_motion_sums.values():
            value[ids] = 0

    def _hold_duration(self, ids):
        return torch.full((len(ids),), self.cfg.goal_hold_s, device=self.device)

    def _reveal_commands(self):
        ids = ((self.clock >= self.next_command_time-self.physics_dt*.1)
               & (self.issued_commands < self.planned_commands)).nonzero().flatten()
        super()._reveal_commands()
        if not len(ids):
            return
        root = self.robot.data.root_pos_w[ids]-self.scene.env_origins[ids]
        # Sample in a fixed world heading; front/side/back are genuine task directions.
        offset = sample_goal_offsets(len(ids), *self.cfg.goal_distance, self.device, self.cfg.goal_direction)
        self.stand_target[ids] = root[:, :2]+offset
        self.strike_target[ids, :2] = self.stand_target[ids]
        distance = offset.norm(dim=-1)
        self.initial_distance[ids] = distance
        self.previous_potential[ids] = 1-distance/distance.clamp_min(.5)
        self.command_budget[ids] = self.cfg.goal_budget_s
        # Goal budgets are explicit, not sampled from Pipeline's three time classes.
        # Keep the inherited critic-only category neutral instead of a stale random label.
        self.budget_category[ids] = 0
        self.command_issue[ids] = self.clock[ids]
        self.deadline[ids] = self.clock[ids]+self.cfg.goal_budget_s
        self.window_end[ids] = self.deadline[ids]+.3+self.cfg.goal_hold_s
        self.next_command_time[ids] = torch.inf
        # The parent sampled a provisional target; this task replaces it with a
        # reachable destination and must not retain its recovery-only accounting.
        recovery = self.recovery_command[ids].long()
        self.recovery_commands[ids] -= recovery
        self.recovery_command_slots[ids, self.issued_commands[ids]-1] -= recovery
        self.recovery_command[ids] = False
        self._send(ids)

    def _physics_step(self):
        super()._physics_step()
        if self._sim_step_counter % self.cfg.decimation == 0:
            # Capture transition outcome here, before Pipeline's termination/reset.
            self.motion_prior_next.copy_(self.motion_prior_features())
            root = self.robot.data.root_pos_w-self.scene.env_origins
            distance = (self.stand_target-root[:, :2]).norm(dim=-1)
            moving = (~self.holding & ~self.command_scored & (self.clock <= self.deadline))
            self.motion_prior_active.copy_(prior_gate(distance, moving))
            _, velocity = self.local_feet_state()
            contacts = foot_support(self)
            self.goal_slip_sum += (velocity[..., :2].norm(dim=-1)*contacts).sum(-1)
            self.goal_slip_steps += contacts.sum(-1)
            contributions = goal_motion_step(
                distance, self.issued_commands, self.clock, self.deadline,
                self.holding, self.command_scored, self.robot.data.root_lin_vel_w, velocity, contacts,
            )
            for name, value in contributions.items():
                self.goal_motion_sums[name] += value

    def goal_motion_metrics(self, ids):
        """Per-episode movement diagnostics, readable before an automatic reset."""
        return summarize_goal_motion({name: value[ids] for name, value in self.goal_motion_sums.items()}, self.step_dt)

    def step(self, action):
        result = super().step(action)
        self.extras["motion_prior_next"] = self.motion_prior_next
        self.extras["motion_prior_active"] = self.motion_prior_active
        return result

    def _episode_log(self, ids, success, fell):
        log = super()._episode_log(ids, success, fell)
        root = self.robot.data.root_pos_w[ids]-self.scene.env_origins[ids]
        error = (root[:, :2]-self.stand_target[ids]).norm(dim=-1)
        issued = self.issued_commands[ids] > 0

        def issued_mean(value):
            return (value*issued).sum()/issued.sum().clamp_min(1)

        log.update({
            "Goal/count/issued_episodes": issued.sum(),
            "Goal/count/pre_command_falls": (fell[ids] & ~issued).sum(),
            "Goal/count/initial_distance_sum": (self.initial_distance[ids]*issued).sum(),
            "Goal/count/final_distance_sum": (error*issued).sum(),
            "Goal/count/arrived_before_deadline": (self.ready_seen[ids] & issued).sum(),
            "Goal/count/deadline_stable": (self.deadline_ready[ids] & issued).sum(),
            "Goal/count/grounded_speed_sum": self.goal_slip_sum[ids].sum(),
            "Goal/count/grounded_samples": self.goal_slip_steps[ids].sum(),
            "Goal/final_distance_m": issued_mean(error),
            "Goal/initial_distance_m": issued_mean(self.initial_distance[ids]),
            "Goal/progress_m": issued_mean(self.initial_distance[ids]-error),
            "Goal/grounded_foot_speed_m_s": (self.goal_slip_sum[ids]/self.goal_slip_steps[ids].clamp_min(1)).mean(),
            "Goal/arrived_before_deadline_rate": issued_mean(self.ready_seen[ids].float()),
            "Goal/deadline_stable_rate": issued_mean(self.deadline_ready[ids].float()),
        })
        motion = self.goal_motion_metrics(ids)
        moving = motion["moving_steps"] > 0
        for name, source in {
            "moving_steps": "moving_steps", "root_speed_sum": "root_speed_sum",
            "moving_grounded_speed_sum": "grounded_foot_speed_sum",
            "moving_grounded_samples": "grounded_contact_samples",
            "single_support_steps": "single_support_steps", "double_support_steps": "double_support_steps",
        }.items():
            log[f"Goal/count/{name}"] = self.goal_motion_sums[source][ids].sum()
        log["Goal/count/moving_episodes"] = moving.sum()
        log["Goal/count/moving_duration_sum"] = motion["moving_steps"].sum()*self.step_dt
        for name, value in motion.items():
            log[f"Goal/{name}"] = (value*moving).sum()/moving.sum().clamp_min(1)
        return log
