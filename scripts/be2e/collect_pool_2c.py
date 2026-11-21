"""Harvest real 2B outgoing legal shots into a compact Stage 2C StratifiedBallPool (.pt ~4.8 MB).

Runs a trained Stage 2B policy with randomized opponent landing targets and ``shot_arc`` values,
recording the exact post-contact shuttle state ``(pos, vel)`` 40 ms after every hit whose
RK4/actual trajectory lands legally in-bounds. ``StratifiedBallPool`` automatically mirrors
these shots into opponent-to-self incoming trajectories and balances them across 3x3x3 strata.

    python scripts/be2e/collect_pool_2c.py --headless --checkpoint <2b_ckpt.pt> --output logs/pools/pool_2c.pt
"""

from __future__ import annotations

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", default="logs/pools/pool_2c.pt")
parser.add_argument("--target_shots", type=int, default=200000)
parser.add_argument("--num_envs", type=int, default=16384)
parser.add_argument("--max_steps", type=int, default=4000)
parser.add_argument("--seed", type=int, default=77)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e import ball_state as BS  # noqa: E402
from badmintonlab_game.be2e.action_contract import per_joint_std_bounds  # noqa: E402
from badmintonlab_game.be2e.ball_feeder import StratifiedBallPool  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv, install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.agents import Be2eHitPPORunnerCfg  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import T1Be2eHit2BEnvCfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

install_be2e_ppo_classes()


def main():
    torch.manual_seed(args.seed)
    env_cfg = T1Be2eHit2BEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.hit_curriculum.enabled = False
    env_cfg.hit.task_weights = (0.0, 0.15, 0.55, 0.30)
    env_cfg.hit.receive_dist_start = 2.60

    agent_cfg = Be2eHitPPORunnerCfg()
    vec_env = Be2eVecEnv(gym.make("T1-Be2e-Hit2B-v0", cfg=env_cfg))
    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=vec_env.device)
    init_s, min_s, max_s = per_joint_std_bounds(vec_env.unwrapped.joint_names)
    runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
    runner.load(args.checkpoint, load_optimizer=False)
    actor = runner.alg.policy.eval()
    base = vec_env.unwrapped

    pos_chunks: list[torch.Tensor] = []
    vel_chunks: list[torch.Tensor] = []
    collected = 0
    obs = vec_env.get_observations()
    captured_shot = torch.full((base.num_envs,), -1, dtype=torch.long, device=base.device)

    for step in range(args.max_steps):
        with torch.inference_mode():
            action = actor.act_inference(obs)
            obs, _, _, _ = vec_env.step(action)
            # Capture shuttle state 40 ms after each legal non-fault contact
            ready = (
                base.has_contact
                & (~base.fault)
                & (base.episode_length_buf == base.contact_step + 2)
                & (base.shot_id != captured_shot)
            )
            if ready.any():
                ids = ready.nonzero(as_tuple=False).squeeze(-1)
                bp = base.shuttle.data.root_pos_w[ids] - base.scene.env_origins[ids]
                bv = base.shuttle.data.root_lin_vel_w[ids]
                pred = BS.preview_ball_trajectory_fast(bp, bv)
                ok = pred["land_in_opp"] & (bv[:, 0] > 1.0)
                if ok.any():
                    pos_chunks.append(bp[ok].cpu())
                    vel_chunks.append(bv[ok].cpu())
                    collected += int(ok.sum().item())
                captured_shot[ids] = base.shot_id[ids]
        if (step + 1) % 200 == 0 or collected >= args.target_shots:
            print(f"[pool_2c] step={step + 1}/{args.max_steps} collected={collected}/{args.target_shots}", flush=True)
        if collected >= args.target_shots:
            break

    if not pos_chunks:
        raise RuntimeError("Collected 0 valid outgoing shots; verify the 2B checkpoint can clear the net.")

    start_pos = torch.cat(pos_chunks, dim=0)[: args.target_shots]
    start_vel = torch.cat(vel_chunks, dim=0)[: args.target_shots]
    # Validate stratification immediately before saving
    pool = StratifiedBallPool(start_pos, start_vel, device="cpu")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save({"start_pos": pool.start_pos, "start_vel": pool.start_vel}, args.output)
    mb = os.path.getsize(args.output) / (1024 * 1024)
    print(
        f"[pool_2c] Saved {pool.size} valid shots across {pool.num_active_strata}/27 strata -> {args.output} ({mb:.2f} MB)",
        flush=True,
    )
    vec_env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
    os._exit(0)
