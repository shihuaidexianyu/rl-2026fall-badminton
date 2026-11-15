"""PPO 扩展：时间截断用 reset 前的真实末观测估值，学习率上限、动作标准差限幅和步法老师的行为克隆。"""

import math
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict


class PipelinePPO(PPO):
    def __init__(
        self, policy, action_std_min, action_std_max, max_learning_rate, teacher_learning_rate=0.0,
        teacher_iterations=1000, teacher_epochs=2, teacher_mini_batches=8, critic_warmup_iterations=0, **kwargs,
    ):
        self.log_std_bounds = (math.log(action_std_min), math.log(action_std_max))
        self.max_learning_rate = max_learning_rate
        super().__init__(policy, **kwargs)
        # 同一训练阶段的前 critic_warmup_iterations 次 PPO 更新只训 critic：续训换了难度或奖励时旧 critic 估值偏差很大
        # （价值损失可达数百），用它算的优势基本是噪声，几十次更新就能把 actor 带坏
        self.critic_warmup_iterations = max(0, int(critic_warmup_iterations))
        self.ppo_updates = 0
        # 行为克隆：teacher 由 PipelineRunner 指向环境里的 FootworkTeacher（没有老师时为 None）
        self.teacher = None
        self.teacher_learning_rate = float(teacher_learning_rate)
        self.teacher_iterations = max(1, int(teacher_iterations))
        self.teacher_epochs = int(teacher_epochs)
        self.teacher_mini_batches = int(teacher_mini_batches)
        self.teacher_updates = 0
        self.teacher_actions = self.teacher_masks = None
        self._reward_diagnostic_sums = {}
        self._reward_diagnostic_count = 0
        self.teacher_optimizer = (
            torch.optim.Adam(self.policy.actor.parameters(), lr=self.teacher_learning_rate)
            if self.teacher_learning_rate > 0 else None
        )

    def training_state_dict(self):
        """返回 PPO 优化器之外的训练进度；它随 checkpoint 的 infos 一起保存。"""
        return {
            "ppo_updates": self.ppo_updates,
            "teacher_updates": self.teacher_updates,
            "teacher_optimizer_state_dict": (
                self.teacher_optimizer.state_dict() if self.teacher_optimizer is not None else None
            ),
        }

    def load_training_state_dict(self, state, load_optimizer=True):
        """恢复同一训练阶段的进度；旧存档没有这些字段时由调用方明确按新阶段处理。"""
        self.ppo_updates = int(state["ppo_updates"])
        self.teacher_updates = int(state["teacher_updates"])
        teacher_state = state.get("teacher_optimizer_state_dict")
        if load_optimizer and self.teacher_optimizer is not None and teacher_state is not None:
            self.teacher_optimizer.load_state_dict(teacher_state)

    def reset_training_state(self):
        """显式开启新阶段：重新预热并重启 BC 日程，但是否重置 PPO Adam 仍由 resume 参数决定。"""
        self.ppo_updates = 0
        self.teacher_updates = 0
        if self.teacher_optimizer is not None:
            self.teacher_optimizer = torch.optim.Adam(self.policy.actor.parameters(), lr=self.teacher_learning_rate)

    @property
    def learning_rate(self):
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        # rsl-rl 的自适应调度在 [1e-5, 1e-2] 之间调学习率，这里把上限收紧到 max_learning_rate
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError("学习率必须为有限正数")
        self._learning_rate = max(1e-5, min(self.max_learning_rate, float(value)))

    def clamp_action_std(self):
        with torch.no_grad():
            self.policy.log_std.clamp_(*self.log_std_bounds)

    def act(self, obs):
        actions = super().act(obs)
        if self.teacher is not None and self.teacher_optimizer is not None:
            # 环境在上一步末尾（或 reset 时）为当前观测算好了老师动作，按 rollout 步序存下
            if self.teacher_actions is None:
                with torch.inference_mode(False):
                    shape = (self.storage.num_transitions_per_env, self.storage.num_envs)
                    self.teacher_actions = torch.zeros(*shape, actions.shape[-1], device=self.device)
                    self.teacher_masks = torch.zeros(shape, dtype=torch.bool, device=self.device)
            self.teacher_actions[self.storage.step] = self.teacher.action
            self.teacher_masks[self.storage.step] = self.teacher.mask
        return actions

    def teacher_update(self):
        """在本轮 rollout 里带老师标签的状态上做几步行为克隆，只改 actor 均值，不动标准差和 critic。

        状态来自学生自己的 rollout，相当于 DAgger；学习率线性退火，到 teacher_iterations 次后为 0。
        """
        rate = self.teacher_learning_rate * max(0.0, 1.0 - self.teacher_updates / self.teacher_iterations)
        self.teacher_updates += 1
        mask = self.teacher_masks.flatten()
        result = {"teacher_fraction": mask.float().mean().item(), "teacher_learning_rate": rate}
        if rate <= 0 or not mask.any():
            return result
        for group in self.teacher_optimizer.param_groups:
            group["lr"] = rate
        observations = self.storage.observations.flatten(0, 1)[mask]
        targets = self.teacher_actions.flatten(0, 1)[mask]
        weight = self.teacher.joint_weight
        total = before = 0.0
        count = 0
        for _ in range(self.teacher_epochs):
            for batch in torch.randperm(len(targets), device=targets.device).chunk(self.teacher_mini_batches):
                mean = self.policy.act_inference(observations[batch])
                loss = ((mean - targets[batch]).square() * weight).sum(-1).mean()
                self.teacher_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
                self.teacher_optimizer.step()
                before = before if count else loss.item()
                total += loss.item()
                count += 1
        result.update(teacher_loss=before, teacher_loss_after=total / count)
        return result

    def update(self):
        warmup = self.ppo_updates < self.critic_warmup_iterations
        if not warmup:
            losses = super().update()
        else:
            # 冻结 actor 均值网络和标准差：没有梯度的参数 Adam 不更新、也不积累动量。actor 不变则 KL 为 0，
            # 自适应调度本不会动学习率，结束后仍显式恢复，保证预热前后学习率一致
            frozen = [p for name, p in self.policy.named_parameters() if not name.startswith("critic.") and p.requires_grad]
            rate = self.learning_rate
            for parameter in frozen:
                parameter.requires_grad_(False)
            try:
                losses = super().update()
            finally:
                for parameter in frozen:
                    parameter.requires_grad_(True)
                self.learning_rate = rate
                for group in self.optimizer.param_groups:
                    group["lr"] = rate
        losses["critic_warmup"] = float(warmup)
        if not warmup and self.teacher is not None and self.teacher_optimizer is not None:
            losses.update(self.teacher_update())
        if self._reward_diagnostic_count:
            for name, total in self._reward_diagnostic_sums.items():
                losses[f"reward/{name}"] = (total / self._reward_diagnostic_count).item()
            self._reward_diagnostic_sums = {}
            self._reward_diagnostic_count = 0
        if not all(math.isfinite(value) for value in losses.values()):
            raise FloatingPointError(f"PPO 损失出现非有限值：{losses}")
        self.ppo_updates += 1
        if not warmup:
            self.clamp_action_std()
        if getattr(self, "sampler", None) is not None:
            self.sampler.advance()
        return losses

    def _record_reward_diagnostics(self, diagnostics, count):
        """逐步只在 GPU 上累加，PPO 更新时才同步为日志标量。"""
        for name, value in diagnostics.items():
            total = value.detach().float().sum()
            self._reward_diagnostic_sums[name] = self._reward_diagnostic_sums.get(name, 0.0) + total
        self._reward_diagnostic_count += count

    def process_env_step(self, obs, rewards, dones, extras):
        # rsl-rl 默认用动作前的 V(s) 补时间截断；这里改用环境在 reset 前算好的末观测。
        extras = dict(extras)
        diagnostics = extras.pop("reward_diagnostics", None)
        if diagnostics is not None:
            self._record_reward_diagnostics(diagnostics, len(rewards))
        timeouts = extras.pop("time_outs", None)
        ids = extras["terminal_ids"]
        rewards = rewards.clone()
        if timeouts is not None and len(ids):
            terminal = TensorDict(extras["terminal_obs"], batch_size=[len(ids)])
            rewards[ids] += self.gamma * self.policy.evaluate(terminal).squeeze(-1)
        super().process_env_step(obs, rewards, dones, extras)


class PipelineRunner(OnPolicyRunner):
    """把选课、warmup/BC 进度和随机流接入现有 checkpoint，续训保持相同的训练语义。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alg.sampler = self.env.unwrapped.sampler
        self.alg.teacher = getattr(self.env.unwrapped, "teacher", None)
        if (self.alg.teacher is None) != (self.alg.teacher_optimizer is None):
            raise ValueError("env.footwork_teacher 与 agent.algorithm.teacher_learning_rate 要同时给出")
        reference_features = getattr(self.env.unwrapped, "motion_prior_reference_features", None)
        if reference_features is not None:
            if not hasattr(self.alg, "attach_motion_prior"):
                raise ValueError("新数据动作先验环境必须配合 MotionPriorPPO")
            self.alg.motion_prior_env = self.env.unwrapped
            self.alg.attach_motion_prior(reference_features)

    def save(self, path, infos=None):
        infos = dict(infos or {})
        if self.alg.sampler is not None:
            infos["curriculum"] = self.alg.sampler.state_dict()
        infos["algorithm_state"] = self.alg.training_state_dict()
        infos["training_state"] = {
            "learning_rate": self.alg.optimizer.param_groups[0]["lr"],
            "total_timesteps": getattr(self, "tot_timesteps", 0),
            "total_time": getattr(self, "tot_time", 0.0),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None},
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the target, flush, then publish with one filesystem rename.
        # An interrupted save cannot replace an already usable checkpoint.
        with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=path.parent) as directory:
            pending = Path(directory) / path.name
            super().save(str(pending), infos)
            with pending.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(pending, path)

    def load(
        self, path, load_optimizer=True, map_location=None, reset_curriculum=False, restore_rng=True,
        reset_training_state=False,
    ):
        infos = super().load(path, load_optimizer=load_optimizer, map_location=map_location)
        if self.alg.sampler is not None and not reset_curriculum:
            state = (infos or {}).get("curriculum")
            if state is not None:
                self.alg.sampler.load_state_dict(state)
            else:
                print("[INFO] 存档没有选课状态，从基础分布开始")
        algorithm_state = (infos or {}).get("algorithm_state")
        if algorithm_state is not None:
            # Auxiliary learned weights (e.g. the motion discriminator) belong to
            # the checkpoint even when a new stage restarts its training schedule.
            self.alg.load_training_state_dict(
                algorithm_state, load_optimizer=load_optimizer and not reset_training_state,
            )
        if reset_training_state:
            self.alg.reset_training_state()
            print("[INFO] 已显式开启新训练阶段：warmup 与 BC 日程从头开始")
        elif algorithm_state is None:
            print("[INFO] 存档没有 warmup/BC 进度，按新训练阶段从第 0 次更新开始")
        training = (infos or {}).get("training_state", {})
        self.tot_timesteps = training.get("total_timesteps", 0)
        self.tot_time = training.get("total_time", 0.0)
        if load_optimizer:
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        if restore_rng and "rng" in training:
            rng = training["rng"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"].cpu())
            if rng["cuda"] is not None and torch.cuda.is_available():
                if len(rng["cuda"]) != torch.cuda.device_count():
                    raise ValueError("存档 CUDA 随机状态的设备数量不同；使用 --seed 显式重设随机流")
                torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
        return infos

    def log(self, locs, *args, **kwargs):
        from .metrics import aggregate_episode_info

        if locs["ep_infos"]:
            locs = {**locs, "ep_infos": [aggregate_episode_info(locs["ep_infos"])]}
        super().log(locs, *args, **kwargs)
