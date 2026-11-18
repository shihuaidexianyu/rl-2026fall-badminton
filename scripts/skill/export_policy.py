"""Export a deterministic actor as TorchScript and run the TODO §Stage 3 numeric checks.

The exported module maps the 203-dim observation to the official 23-dim action a_sent:
observation normaliser -> actor mean -> soft-limit clip of q_target -> a_sent, so the official
``JointPositionAction`` reproduces the training-time q_target exactly.

Offline checks (all must hold for ``export_checks_passed``):
(1) 1000 random inputs, max |exported - training| < 1e-5;
(2) batch-size independence and finite outputs;
(3) closed loop, 5 s in the mixed Stage 2 scene (footwork, S1b, serve, receive): the exported module
    drives the robots while the training path is evaluated on the same observations every step
    (max |a_sent| diff < 1e-5); and same-seed trajectories of the training path vs the exported path
    agree as closely as two training-path runs do (the simulator's own repeatability);
(4) network latency for one court (2 players) on CPU < 20 ms.

Not covered, and therefore ``deployment_verified`` stays false: the official play entry point
(``player_cfg.py`` adapter rebuilding the 203-dim observation) running S1b, the serve and two-sided
receive, and that adapter's preprocessing time.  TODO Stage 3 requires both before deployment.

    python scripts/skill/export_policy.py --checkpoint logs/rsl_rl/t1_skill/<run>/model_N.pt
"""

import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", default=None)
parser.add_argument("--loop_envs", type=int, default=16)
parser.add_argument("--loop_steps", type=int, default=250, help="Closed-loop length (250 x 20 ms = 5 s).")
parser.add_argument("--seed", type=int, default=7)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.skill.obs_layout import ACTOR_DIM
from badmintonlab_game.skill.ppo import OBS_CLIP, SkillVecEnv, install_ppo_classes
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import TASK_NAMES, T1MixedEnvCfg

install_ppo_classes()


class DeployedActor(torch.nn.Module):
    """Normaliser + MLP mean + soft-limit contract, returning the official a_sent."""

    def __init__(self, normalizer, actor, default_q, scale, soft_lo, soft_hi):
        super().__init__()
        self.register_buffer("obs_mean", normalizer.mean.detach().clone().float())
        self.register_buffer("obs_std", normalizer.std.detach().clone().float())
        self.eps = float(normalizer.eps)
        self.obs_clip = float(OBS_CLIP)  # TorchScript cannot close over the module-level constant
        self.actor = actor
        self.register_buffer("default_q", default_q.float())
        self.register_buffer("scale", scale.float())
        self.register_buffer("soft_lo", soft_lo.float())
        self.register_buffer("soft_hi", soft_hi.float())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = ((obs - self.obs_mean) / (self.obs_std + self.eps)).clamp(-self.obs_clip, self.obs_clip)
        a_raw = self.actor(x)
        q = torch.maximum(torch.minimum(self.default_q + self.scale * a_raw, self.soft_hi), self.soft_lo)
        return (q - self.default_q) / self.scale


def main():
    cfg = T1MixedEnvCfg()
    cfg.scene.num_envs = args.loop_envs
    cfg.seed = args.seed
    env = SkillVecEnv(gym.make("T1-Skill-Mixed-v0", cfg=cfg))
    base = env.unwrapped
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
        mean = policy.actor(policy.actor_obs_normalizer(obs).clamp(-OBS_CLIP, OBS_CLIP))
        _, a_sent_train = contract(mean)
        a_sent_export = loaded(obs)
    max_diff = float((a_sent_train - a_sent_export).abs().max())
    # (2) batch independence and finiteness
    with torch.inference_mode():
        single = torch.cat([loaded(obs[i : i + 1]) for i in range(16)])
    batch_ok = bool(torch.allclose(single, a_sent_export[:16], atol=1e-6))
    finite = bool(torch.isfinite(a_sent_export).all())

    # (3) closed loop in the simulator
    def train_path(o):
        return contract(policy.actor(policy.actor_obs_normalizer(o).clamp(-OBS_CLIP, OBS_CLIP)))[1]

    def rollout(drive_exported: bool):
        torch.manual_seed(args.seed)
        joint, gap = [], 0.0
        tasks = torch.zeros(len(TASK_NAMES), dtype=torch.long)
        contacts = 0
        with torch.inference_mode():
            obs, _ = env.reset()
            for _ in range(args.loop_steps):
                o = obs["policy"].to("cpu")
                a_exp, a_train = loaded(o), train_path(o)
                gap = max(gap, float((a_exp - a_train).abs().max()))
                tasks += torch.bincount(base.task.cpu(), minlength=len(TASK_NAMES))
                contacts += int(base.contact_new.sum())
                obs, _, _, _ = env.step((a_exp if drive_exported else a_train).to(base.device))
                joint.append(base.robot.data.joint_pos.cpu().clone())
        return torch.stack(joint), gap, tasks, contacts

    traj_train, gap_train, tasks, contacts = rollout(False)
    traj_repeat, _, _, _ = rollout(False)
    traj_export, gap_export, _, _ = rollout(True)
    loop_gap = max(gap_train, gap_export)
    sim_repeat = float((traj_train - traj_repeat).abs().max())
    export_dev = float((traj_train - traj_export).abs().max())
    trajectory_ok = export_dev <= max(1e-4, 2.0 * sim_repeat)

    # (4) latency for one court (2 players)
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
        "closed_loop_steps": args.loop_steps,
        "closed_loop_envs": args.loop_envs,
        "closed_loop_task_steps": dict(zip(TASK_NAMES, tasks.tolist())),
        "closed_loop_ball_contacts": contacts,
        "closed_loop_max_action_diff": loop_gap,
        "closed_loop_action_ok": loop_gap < 1e-5,
        "trajectory_max_joint_diff_export_vs_train": export_dev,
        "trajectory_max_joint_diff_train_vs_train": sim_repeat,
        "trajectory_consistent": trajectory_ok,
        "latency_ms_cpu_network_only": latency_ms,
        "latency_ok": latency_ms < 20.0,
    }
    report["export_checks_passed"] = (
        report["max_abs_diff_ok"] and batch_ok and finite and report["closed_loop_action_ok"] and trajectory_ok
    ) and report["latency_ok"]
    report["official_play_verified"] = False
    report["deployment_verified"] = False
    report["not_covered"] = [
        "official play entry point (player_cfg.py adapter) running S1b, the serve and two-sided receive",
        "official observation preprocessing time (latency above is the network only)",
    ]
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # SimulationApp.close() can hang after an exception; never leave a zombie run
    app.close()
