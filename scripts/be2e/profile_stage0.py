"""Stage 0 CUDA/wall-clock profiler for T1SkillEnv / T1Be2eEnv.

Measures per-policy-step timing breakdown (actuator compute / write_data_to_sim,
PhysX sim.step, scene.update, and full env.step) across environment counts so we
verify real speedup before and after Stage 0 optimizations.

    python scripts/be2e/profile_stage0.py --headless --num_envs 4096 8192
"""

import argparse
import subprocess
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="T1-Be2e-Loco-v0")
parser.add_argument("--num_envs", type=int, nargs="+", default=[4096])
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--checkpoint", help="Optional frozen Actor for realistic rollout actions.")
parser.add_argument("--pool_path", help="Optional Stage 2C ball pool used by the training run.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if len(args.num_envs) > 1:
    # Use a fresh simulator process for each scene size. Recreating the USD stage in one
    # process can stall after detaching the first scene and retain its GPU allocations.
    for num_envs in args.num_envs:
        subprocess.run([sys.executable, *sys.argv, "--num_envs", str(num_envs)], check=True)
    sys.exit(0)
args.headless = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.tactical import load_frozen_actor_mlp  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True


@torch.inference_mode()
def profile_once(task: str, num_envs: int, warmup: int, steps: int):
    cfg = parse_env_cfg(task, device=args.device or "cuda:0", num_envs=num_envs)
    cfg.seed = args.seed
    if args.pool_path is not None:
        cfg.hit.pool_path = args.pool_path
    rollout_steps = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point").num_steps_per_env
    if num_envs >= 32768:
        cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 2**23)
        cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 2**24)
    elif num_envs >= 16384:
        cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 2**22)
        cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 2**23)
    env = gym.make(task, cfg=cfg).unwrapped
    device = torch.device(env.device)
    torch.cuda.reset_peak_memory_stats(device)
    obs, _ = env.reset()
    act = torch.zeros((num_envs, cfg.action_space), device=device)
    actor = (
        load_frozen_actor_mlp(
            args.checkpoint, env.device, expected_in_dim=cfg.observation_space, expected_out_dim=cfg.action_space
        )
        if args.checkpoint
        else None
    )

    def step():
        nonlocal obs
        action = actor(obs["policy"]) if actor is not None else act
        obs, *_ = env.step(action)

    for _ in range(warmup):
        step()
    torch.cuda.synchronize(device)

    # Serialize substep timing only for the breakdown, outside the throughput measurement.
    t_write = 0.0
    t_sim = 0.0
    t_update = 0.0
    orig_write = env.scene.write_data_to_sim
    orig_sim = env.sim.step
    orig_update = env.scene.update

    def timed_write():
        nonlocal t_write
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = orig_write()
        torch.cuda.synchronize(device)
        t_write += time.perf_counter() - t0
        return out

    def timed_sim(*a, **kw):
        nonlocal t_sim
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = orig_sim(*a, **kw)
        torch.cuda.synchronize(device)
        t_sim += time.perf_counter() - t0
        return out

    def timed_update(*a, **kw):
        nonlocal t_update
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = orig_update(*a, **kw)
        torch.cuda.synchronize(device)
        t_update += time.perf_counter() - t0
        return out

    # First measure uninstrumented wall time (no extra syncs inside loop)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize(device)
    wall_per_step = (time.perf_counter() - t0) / steps
    sps = num_envs / wall_per_step

    # Then measure reset cost (partial 10% reset)
    reset_ids = torch.arange(max(1, num_envs // 10), device=env.device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    env._reset_idx(reset_ids)
    torch.cuda.synchronize(device)
    reset_ms = (time.perf_counter() - t0) * 1000.0
    obs = env._get_observations()

    # Finally measure synchronized breakdown over 5 steps
    env.scene.write_data_to_sim = timed_write
    env.sim.step = timed_sim
    env.scene.update = timed_update
    b_steps = 5
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(b_steps):
        step()
    torch.cuda.synchronize(device)
    b_total = (time.perf_counter() - t0) / b_steps
    w_ms = t_write / b_steps * 1000.0
    s_ms = t_sim / b_steps * 1000.0
    u_ms = t_update / b_steps * 1000.0
    o_ms = max(0.0, b_total * 1000.0 - w_ms - s_ms - u_ms)

    mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
    free_b, total_b = torch.cuda.mem_get_info(device)
    gpu_used_gb = (total_b - free_b) / 1e9
    print(
        f"[profile] task={task} dt={cfg.sim.dt:g}x{cfg.decimation} envs={num_envs:5d}  "
        f"wall={wall_per_step * 1000:6.1f} ms/step  sps={sps:8.0f}  "
        f"{rollout_steps}-step-rollout={wall_per_step * rollout_steps:5.2f}s  "
        f"breakdown(write={w_ms:5.1f}ms sim={s_ms:5.1f}ms update={u_ms:5.1f}ms other={o_ms:4.1f}ms)  "
        f"reset10%={reset_ms:5.1f}ms  torch_vram={mem_gb:.2f}GB  gpu_used={gpu_used_gb:.2f}GB",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    try:
        profile_once(args.task, args.num_envs[0], args.warmup, args.steps)
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        import os

        os._exit(1)
    app.close()
