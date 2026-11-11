"""PPO 扩展：时间截断用 reset 前的真实末观测估值，学习率上限和动作标准差限幅。"""

import math

import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict


class PipelinePPO(PPO):
    def __init__(self, policy, action_std_min, action_std_max, max_learning_rate, **kwargs):
        self.log_std_bounds = (math.log(action_std_min), math.log(action_std_max))
        self.max_learning_rate = max_learning_rate
        super().__init__(policy, **kwargs)

    @property
    def learning_rate(self):
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        # rsl-rl 的自适应调度在 [1e-5, 1e-2] 之间调学习率，这里把上限收紧到 max_learning_rate
        self._learning_rate = max(1e-5, min(self.max_learning_rate, float(value)))

    def clamp_action_std(self):
        with torch.no_grad():
            self.policy.log_std.clamp_(*self.log_std_bounds)

    def update(self):
        losses = super().update()
        if not all(math.isfinite(value) for value in losses.values()):
            raise FloatingPointError(f"PPO 损失出现非有限值：{losses}")
        self.clamp_action_std()
        return losses

    def process_env_step(self, obs, rewards, dones, extras):
        # rsl-rl 默认用动作前的 V(s) 补时间截断；这里改用环境在 reset 前算好的末观测。
        extras = dict(extras)
        extras.pop("time_outs")
        ids = extras["terminal_ids"]
        rewards = rewards.clone()
        if len(ids):
            terminal = TensorDict(extras["terminal_obs"], batch_size=[len(ids)])
            rewards[ids] += self.gamma * self.policy.evaluate(terminal).squeeze(-1)
        super().process_env_step(obs, rewards, dones, extras)
