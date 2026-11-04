"""LCP 对照线（doc/12 §4 L2）：在 PPO 的损失上加策略对观测的梯度惩罚（Lipschitz-constrained policy，Chen et al. 2024）。

惩罚 = E_s ||J(z)ᵀ v||²：z 是归一化之后的策略观测（网络真正的输入），J 是动作均值对 z 的雅可比，
v ~ N(0, diag(1/σ²)) 是随机投影。它的期望等于 Σ_i ||∇_z μ_i||² / σ_i²，也就是 LCP 论文里
E_a ||∇_z log π(a|z)||²（噪声与状态无关时）。对 z 而不是原始观测求梯度：原始观测各维量纲差很多
（关节速度的 std 上千，位置的 std 只有零点几），对原始观测求会让少数小方差的维度占满惩罚。

实现上不改 RSL-RL：包一层优化器的 ``step``，在 PPO 损失反向传播、梯度裁剪之后，把惩罚的梯度加进去，
再按 ``max_grad_norm`` 裁剪一次，然后更新参数。价值网络预热期间策略参数被冻结，只记录惩罚值、不反传。
系数按 Hwangbo 的课程爬升，和 L2 奖励线的平滑项一样：实际系数 = lcp_coef × k，k 从 ``ramp_k0`` 起，每轮 k ← k^``ramp_kd``
（0.3、0.997 时约 1000 轮升到 0.94），预热的轮次也计入。
惩罚只影响训练，导出的模型结构不变。导入本模块时会把 ``LCPPPO`` 注册给 RSL-RL 的 runner（它用类名查找算法）。
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.runners import on_policy_runner as _on_policy_runner


class LCPPPO(PPO):
    def __init__(self, policy, lcp_coef: float = 0.001, ramp_k0: float = 0.3, ramp_kd: float = 0.997, **kwargs):
        super().__init__(policy, **kwargs)
        self.lcp_coef = float(lcp_coef)
        self.ramp_k = float(ramp_k0)
        self.ramp_kd = float(ramp_kd)
        self._lcp_obs = None
        self._lcp_values: list[float] = []
        act = self.policy.act

        def act_and_keep(obs, **act_kwargs):
            # 只在更新阶段记下这一批观测；采样阶段在 inference_mode 里，梯度是关的
            if torch.is_grad_enabled():
                self._lcp_obs = obs
            return act(obs, **act_kwargs)

        self.policy.act = act_and_keep
        step = self.optimizer.step

        def step_with_penalty(*args, **kwargs):
            if self.lcp_coef > 0.0 and self._lcp_obs is not None:
                penalty = self._penalty(self._lcp_obs)
                self._lcp_obs = None
                self._lcp_values.append(float(penalty.detach()))
                if any(p.requires_grad for p in self.policy.actor.parameters()):
                    (self.lcp_coef * self.ramp_k * penalty).backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            return step(*args, **kwargs)

        self.optimizer.step = step_with_penalty

    def _sigma(self) -> torch.Tensor:
        if self.policy.noise_std_type == "log":
            return torch.exp(self.policy.log_std).detach()
        return self.policy.std.detach()

    def _penalty(self, obs) -> torch.Tensor:
        policy = self.policy
        z = policy.actor_obs_normalizer(policy.get_actor_obs(obs)).detach().requires_grad_(True)
        mean = policy.actor(z)
        if policy.state_dependent_std:
            mean = mean[..., 0, :]
        v = torch.randn_like(mean) / self._sigma()
        (grad,) = torch.autograd.grad((mean * v).sum(), z, create_graph=True)
        return (grad**2).sum(dim=-1).mean()

    def update(self) -> dict[str, float]:
        losses = super().update()
        if self._lcp_values:
            losses["lcp"] = sum(self._lcp_values) / len(self._lcp_values)
            self._lcp_values.clear()
        losses["lcp_ramp"] = self.ramp_k
        self.ramp_k = self.ramp_k**self.ramp_kd
        return losses


_on_policy_runner.LCPPPO = LCPPPO
