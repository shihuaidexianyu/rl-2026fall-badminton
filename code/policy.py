"""PPO 扩展：时间截断用 reset 前的真实末观测估值，学习率上限和动作标准差限幅。"""

import math

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner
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
        if getattr(self, "sampler", None) is not None:
            self.sampler.advance()
        return losses

    def process_env_step(self, obs, rewards, dones, extras):
        # rsl-rl 默认用动作前的 V(s) 补时间截断；这里改用环境在 reset 前算好的末观测。
        extras = dict(extras)
        timeouts = extras.pop("time_outs", None)
        ids = extras["terminal_ids"]
        rewards = rewards.clone()
        if timeouts is not None and len(ids):
            terminal = TensorDict(extras["terminal_obs"], batch_size=[len(ids)])
            rewards[ids] += self.gamma * self.policy.evaluate(terminal).squeeze(-1)
        super().process_env_step(obs, rewards, dones, extras)


class PipelineRunner(OnPolicyRunner):
    """把选课状态放入现有 checkpoint 的 infos，续训保持相同的选课语义。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alg.sampler = self.env.unwrapped.sampler

    def save(self, path, infos=None):
        infos = dict(infos or {})
        if self.alg.sampler is not None:
            infos["curriculum"] = self.alg.sampler.state_dict()
        super().save(path, infos)

    def load(self, path, load_optimizer=True, map_location=None, reset_curriculum=False):
        infos = super().load(path, load_optimizer=load_optimizer, map_location=map_location)
        if self.alg.sampler is not None and not reset_curriculum:
            state = (infos or {}).get("curriculum")
            if state is not None:
                self.alg.sampler.load_state_dict(state)
            else:
                print("[INFO] 存档没有选课状态，从基础分布开始")
        return infos

    def log(self, locs, *args, **kwargs):
        from .metrics import aggregate_episode_info

        if locs["ep_infos"]:
            locs = {**locs, "ep_infos": [aggregate_episode_info(locs["ep_infos"])]}
        super().log(locs, *args, **kwargs)
