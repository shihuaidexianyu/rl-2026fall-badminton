"""Stage 1B Step 2: light behaviour-cloning warm start of a *fresh* 203-dim actor on q_ref(t).

Rolls out the official serve with the reference action a_ref(t) = (q_ref(t+dt) - q_default) / S
plus small exploration noise (slightly perturbed states), then fits the actor mean to a_ref by
MSE for 300-500 steps (Adam, lr 3e-4).  q_ref(t) is used only as the BC label, never as an input.
The result is a normal checkpoint for ``train.py --init_checkpoint``.

    python scripts/skill/bc_serve_init.py --headless --output logs/rsl_rl/t1_skill/bc_serve_init.pt
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--output", default="logs/rsl_rl/t1_skill/bc_serve_init/model_0.pt")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--episodes", type=int, default=4, help="Rollout episodes per env for the dataset.")
parser.add_argument("--noise", type=float, default=0.05, help="Action noise (action units) for state diversity.")
parser.add_argument("--bc_steps", type=int, default=400)
parser.add_argument("--batch", type=int, default=8192)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--seed", type=int, default=11)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.skill.ppo import OBS_CLIP, SkillVecEnv, install_ppo_classes, save_checkpoint
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import T1ServeEnvCfg

install_ppo_classes()


def collect(store: dict, extras: dict):
    for key, value in extras.get("log", {}).items():
        if key.startswith("Serve/"):
            store.setdefault(key, []).append(float(value))


def summary(store: dict) -> dict:
    return {key.removeprefix("Serve/"): round(sum(v) / len(v), 4) for key, v in store.items() if v}


def main():
    torch.manual_seed(args.seed)
    cfg = T1ServeEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    env = SkillVecEnv(gym.make("T1-Skill-Serve-v0", cfg=cfg))
    base = env.unwrapped
    agent_cfg = SkillPPORunnerCfg()
    agent_cfg.seed = args.seed
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
    policy = runner.alg.policy

    # -------- dataset under the reference action (+ noise)
    rollout_logs = {}
    steps = int(base.max_episode_length) * args.episodes
    obs_buf, act_buf, err = [], [], []
    obs = env.get_observations()
    for _ in range(steps):
        q_ref = base.serve_ref.sample(base.clock + base.step_dt, base.joint_names)
        a_ref = base.contract.sent_action(q_ref)
        obs_buf.append(obs["policy"].clone())
        act_buf.append(a_ref.clone())
        policy.update_normalization(obs)
        err.append((base.robot.data.joint_pos - base.serve_ref.sample(base.clock, base.joint_names)).abs().mean())
        with torch.inference_mode():
            obs, _, _, extras = env.step(a_ref + args.noise * torch.randn_like(a_ref))
        collect(rollout_logs, extras)
    X = torch.cat(obs_buf)
    Y = torch.cat(act_buf)
    print(f"[bc] dataset {tuple(X.shape)}; mean |q - q_ref| under the reference: {torch.stack(err).mean():.4f} rad")

    # -------- supervised fit of the actor mean
    opt = torch.optim.Adam(policy.actor.parameters(), lr=args.lr)
    for step in range(args.bc_steps):
        idx = torch.randint(0, X.shape[0], (args.batch,), device=X.device)
        pred = policy.actor(policy.actor_obs_normalizer(X[idx]).clamp(-OBS_CLIP, OBS_CLIP))
        loss = (pred - Y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == args.bc_steps - 1:
            print(f"[bc] step {step:4d} mse {loss.item():.5f}", flush=True)

    save_checkpoint(runner, args.output, infos={"bc_serve_init": True, "bc_steps": args.bc_steps})
    print(f"[bc] saved {args.output}", flush=True)

    # -------- closed-loop check of the cloned actor (deterministic)
    with torch.inference_mode():
        obs, _ = env.reset()
    closed_logs = {}
    for _ in range(int(base.max_episode_length) * 2):
        with torch.inference_mode():
            obs, _, _, extras = env.step(policy.act_inference(TensorDict(dict(obs), batch_size=[env.num_envs])))
        collect(closed_logs, extras)
    print(f"[bc] reference rollout serve stats: {summary(rollout_logs)}")
    print(f"[bc] cloned-actor closed loop:     {summary(closed_logs)}")
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)  # SimulationApp.close() can hang after an exception
    app.close()
