"""每块资源配置；保持总采样预算与优化小批量相同，显式记录PPO更新次数变化。"""

import json
from pathlib import Path


def resource_config(work, num_envs=16384, iterations=500):
    path = Path(work) / "resource_profile.json"
    if path.exists():
        config = json.loads(path.read_text())
        n, it = int(config["num_envs"]), int(config["iterations"])
        if n not in (16384, 32768, 65536) or n * it != num_envs * iterations:
            raise ValueError("资源配置必须保留每块环境步预算，且场地数须经过短测")
        threads = int(config["cpu_threads"])
        if threads not in (4, 8, 12):
            raise ValueError("CPU线程数不在已允许短测范围")
    else:
        n, it, threads = num_envs, iterations, 4
    minibatches = n * 24 // 12288
    if minibatches < 1 or n * 24 % 12288:
        raise ValueError("每个优化小批量必须为12288个样本")
    return {
        "num_envs": n,
        "iterations": it,
        "cpu_threads": threads,
        "minibatches": minibatches,
        "warmup": max(1, round(50 * num_envs / n)),
        "environment_steps": n * 24 * it,
        "minibatch_samples": 12288,
    }
