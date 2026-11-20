"""Stage 0 CUDA/wall-clock profiler for T1SkillEnv / T1Be2eEnv.

Measures per-policy-step timing breakdown (actuator compute / write_data_to_sim,
PhysX sim.step, scene.update, and full env.step) across environment counts so we
verify real speedup before and after Stage 0 optimizations.

    python scripts/be2e/profile_stage0.py --headless --num_envs 4096 8192
"""

import argparse
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="T1-Be2e-Loco-v0")
parser.add_argument("--num_envs", type=int, nargs="+", default=[4096])
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--steps", type=int, default=20)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import (  # noqa: E402
    T1Be2eHit2AEnvCfg,
    T1Be2eHit2BEnvCfg,
    T1Be2eLocoEnvCfg,
    T1Be2eLocoFastEnvCfg,
)


def profile_once(task: str, num_envs: int, warmup: int, steps: int):
    if "Hit2B" in task or "Hit2C" in task:
        cfg = T1Be2eHit2BEnvCfg()
    elif "Hit" in task:
        cfg = T1Be2eHit2AEnvCfg()
    elif "LocoFast" in task:
        cfg = T1Be2eLocoFastEnvCfg()
    else:
        cfg = T1Be2eLocoEnvCfg()
    cfg.scene.num_envs = num_envs
    if num_envs >= 16384:
        cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 2**22)
        cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 2**23)
    env = gym.make(task, cfg=cfg).unwrapped
    env.reset()
    act = torch.zeros((num_envs, 23), device=env.device)

    for _ in range(warmup):
        env.step(act)
    torch.cuda.synchronize()

    # Instrument substep pieces via monkey-patch for exact attribution
    t_write = 0.0
    t_sim = 0.0
    t_update = 0.0
    orig_write = env.scene.write_data_to_sim
    orig_sim = env.sim.step
    orig_update = env.scene.update

    def timed_write():
        nonlocal t_write
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_write()
        torch.cuda.synchronize()
        t_write += time.perf_counter() - t0
        return out

    def timed_sim(*a, **kw):
        nonlocal t_sim
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_sim(*a, **kw)
        torch.cuda.synchronize()
        t_sim += time.perf_counter() - t0
        return out

    def timed_update(*a, **kw):
        nonlocal t_update
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_update(*a, **kw)
        torch.cuda.synchronize()
        t_update += time.perf_counter() - t0
        return out

    # First measure uninstrumented wall time (no extra syncs inside loop)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(act)
    torch.cuda.synchronize()
    wall_per_step = (time.perf_counter() - t0) / steps
    sps = num_envs / wall_per_step

    # Then measure reset cost (partial 10% reset)
    reset_ids = torch.arange(max(1, num_envs // 10), device=env.device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    env._reset_idx(reset_ids)
    torch.cuda.synchronize()
    reset_ms = (time.perf_counter() - t0) * 1000.0

    # Finally measure synchronized breakdown over 5 steps
    env.scene.write_data_to_sim = timed_write
    env.sim.step = timed_sim
    env.scene.update = timed_update
    b_steps = 5
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(b_steps):
        env.step(act)
    torch.cuda.synchronize()
    b_total = (time.perf_counter() - t0) / b_steps
    w_ms = t_write / b_steps * 1000.0
    s_ms = t_sim / b_steps * 1000.0
    u_ms = t_update / b_steps * 1000.0
    o_ms = max(0.0, b_total * 1000.0 - w_ms - s_ms - u_ms)

    mem_gb = torch.cuda.max_memory_allocated() / 1e9
    free_b, total_b = torch.cuda.mem_get_info()
    gpu_used_gb = (total_b - free_b) / 1e9
    print(
        f"[profile] task={task} envs={num_envs:5d}  wall={wall_per_step * 1000:6.1f} ms/step  "
        f"sps={sps:8.0f}  24-step-rollout={wall_per_step * 24:5.2f}s  "
        f"breakdown(write={w_ms:5.1f}ms sim={s_ms:5.1f}ms update={u_ms:5.1f}ms other={o_ms:4.1f}ms)  "
        f"reset10%={reset_ms:5.1f}ms  torch_vram={mem_gb:.2f}GB  gpu_used={gpu_used_gb:.2f}GB",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    try:
        for n in args.num_envs:
            profile_once(args.task, n, args.warmup, args.steps)
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        import os

        os._exit(1)
    app.close()
