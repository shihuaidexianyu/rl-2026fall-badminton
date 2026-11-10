"""在存档里一并保存 AMP 判别器的 runner。

改编自课程组 BadmintonLab-Motion 的 ``tasks/agents/amp_runner.py``（MIT 许可）。存档的标准字段与 RSL-RL 3.1.2 的
``OnPolicyRunner.save`` 相同，所以导出脚本 ``bl-export`` 和普通 PPO 存档一样能用。
"""

from __future__ import annotations

from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.runners import on_policy_runner as _on_policy_runner

from .amp_ppo import AMPPPO

# runner 用 eval(class_name) 在自己的模块里找算法类，要先放进去
_on_policy_runner.AMPPPO = AMPPPO


class AMPOnPolicyRunner(OnPolicyRunner):
    def save(self, path: str, infos=None):
        checkpoint = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
            **self.alg.discriminator_checkpoint(),
        }
        if self.alg.rnd:
            checkpoint["rnd_state_dict"] = self.alg.rnd.state_dict()
            checkpoint["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        target = Path(path)
        temporary = target.with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(target)
        if self.logger_type in ("neptune", "wandb") and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True, map_location=None):
        infos = super().load(path, load_optimizer=load_optimizer, map_location=map_location)
        checkpoint = torch.load(path, weights_only=False, map_location=self.device)
        if "amp_discriminator_state_dict" in checkpoint:
            self.alg.load_discriminator_checkpoint(checkpoint, load_optimizer=load_optimizer)
            print(f"[INFO] 已恢复 AMP 判别器（第 {self.alg.amp_update_counter} 次更新）")
        else:
            print("[INFO] 存档里没有 AMP 判别器，从头训练判别器")
        return infos

    def train_mode(self):
        super().train_mode()
        self.alg.discriminator.train()

    def eval_mode(self):
        super().eval_mode()
        self.alg.discriminator.eval()
