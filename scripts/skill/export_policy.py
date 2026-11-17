"""Export a deterministic actor as TorchScript and run the TODO §Stage 3 numeric checks.

The exported module maps the 203-dim observation to the official 23-dim action a_sent:
observation normaliser -> actor mean -> soft-limit clip of q_target -> a_sent, so the official
``JointPositionAction`` reproduces the training-time q_target exactly.

Checks: (1) 1000 random inputs, max |exported - training| < 1e-5; (2) batch-size independence
and finite outputs; (3) single-batch latency.

    python scripts/skill/export_policy.py --checkpoint logs/rsl_rl/t1_skill/<run>/model_N.pt
"""

import argparse
import json
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.skill.obs_layout import ACTOR_DIM
from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import T1SkillEnvCfg

install_ppo_classes()


class DeployedActor(torch.nn.Module):
    """Normaliser + MLP mean + soft-limit contract, returning the official a_sent."""

    def __init__(self, normalizer, actor, default_q, scale, soft_lo, soft_hi):
        super().__init__()
        self.register_buffer("obs_mean", normalizer.mean.detach().clone().float())
        self.register_buffer("obs_std", normalizer.std.detach().clone().float())
        self.eps = float(normalizer.eps)
        self.actor = actor
        self.register_buffer("default_q", default_q.float())
        self.register_buffer("scale", scale.float())
        self.register_buffer("soft_lo", soft_lo.float())
        self.register_buffer("soft_hi", soft_hi.float())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs - self.obs_mean) / (self.obs_std + self.eps)
        a_raw = self.actor(x)
        q = torch.maximum(torch.minimum(self.default_q + self.scale * a_raw, self.soft_hi), self.soft_lo)
        return (q - self.default_q) / self.scale


def main():
    cfg = T1SkillEnvCfg()
    cfg.scene.num_envs = 2
    env = SkillVecEnv(gym.make("T1-Skill-Move-v0", cfg=cfg))
    runner = OnPolicyRunner(env, SkillPPORunnerCfg().to_dict(), log_dir=None, device="cpu")
    runner.load(args.checkpoint, load_optimizer=False, map_location="cpu")
    policy = runner.alg.policy.cpu().eval()
    contract = env.unwrapped.contract.to("cpu")
    module = DeployedActor(
        policy.actor_obs_normalizer,
        policy.actor,
        contract.default_q,
        contract.scale,
        contract.soft_lower,
        contract.soft_upper,
    ).eval()
    scripted = torch.jit.script(module)
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        "exported",
        f"policy_{os.path.splitext(os.path.basename(args.checkpoint))[0]}.pt",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.jit.save(scripted, out)
    loaded = torch.jit.load(out)

    # (1) numeric equivalence against the training-time path
    gen = torch.Generator().manual_seed(0)
    obs = torch.randn((1000, ACTOR_DIM), generator=gen)
    with torch.inference_mode():
        mean = policy.actor(policy.actor_obs_normalizer(obs))
        _, a_sent_train = contract(mean)
        a_sent_export = loaded(obs)
    max_diff = float((a_sent_train - a_sent_export).abs().max())
    # (2) batch independence and finiteness
    with torch.inference_mode():
        single = torch.cat([loaded(obs[i : i + 1]) for i in range(16)])
    batch_ok = bool(torch.allclose(single, a_sent_export[:16], atol=1e-6))
    finite = bool(torch.isfinite(a_sent_export).all())
    # (3) latency for one court (2 players)
    with torch.inference_mode():
        for _ in range(20):
            loaded(obs[:2])
        start = time.perf_counter()
        for _ in range(200):
            loaded(obs[:2])
        latency_ms = (time.perf_counter() - start) / 200 * 1e3
    report = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "exported": out,
        "obs_dim": ACTOR_DIM,
        "action_dim": 23,
        "max_abs_diff": max_diff,
        "max_abs_diff_ok": max_diff < 1e-5,
        "batch_independent": batch_ok,
        "finite": finite,
        "latency_ms_cpu": latency_ms,
        "latency_ok": latency_ms < 20.0,
    }
    report["passed"] = report["max_abs_diff_ok"] and batch_ok and finite and report["latency_ok"]
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
