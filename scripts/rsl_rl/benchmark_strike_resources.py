"""原训练继续运行时串行做完整PPO短测；保存共享GPU条件下的吞吐和资源读数。"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--existing_log", type=Path, required=True)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--main_log", type=Path, required=True)
args = parser.parse_args()
PATTERN = r"Computation:\s+(\d+) steps/s \(collection: ([\d.]+)s, learning ([\d.]+)s\)"


def gpu():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
        text=True,
        capture_output=True,
        check=True,
    )
    values = result.stdout.strip().split(",")
    return dict(utilization=float(values[0]), memory_mib=float(values[1]), power_w=float(values[2]))


def wait(log):
    tail = subprocess.Popen(
        ["tail", "-n", "+1", "-F", str(log)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    )
    readings = []
    try:
        for line in tail.stdout:
            if re.search(PATTERN, line):
                readings.append(gpu())
            match = re.search(r"训练进程退出 exit=(\d+)", line)
            if match:
                return int(match.group(1)), readings
        raise RuntimeError("日志等待器意外退出")
    finally:
        tail.terminate()
        tail.wait(timeout=10)


def run_case(n, threads, existing=None):
    name = f"strike_perf_{n}_t{threads}"
    if existing:
        log = existing
    else:
        cmd = [
            "bl-train",
            name,
            "--task",
            "BadmintonLab-Strike-Command",
            "--num_envs",
            str(n),
            "--cpu_threads",
            str(threads),
            "--seed",
            "1729",
            "--max_iterations",
            "12",
            "--critic_warmup",
            "2",
            "--freeze_actor_normalizer",
            "--resume",
            "--checkpoint",
            str(args.checkpoint),
            "env.stage=0",
            f"agent.algorithm.num_mini_batches={n // 512}",
            "agent.save_interval=10000",
        ]
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        print(result.stdout, end="", flush=True)
        log = Path(re.search(r"日志文件：(.+)", result.stdout).group(1).strip())
    code, readings = wait(log)
    if code:
        return {"num_envs": n, "threads": threads, "exit_code": code, "log": str(log)}
    samples = re.findall(PATTERN, log.read_text(errors="replace"))[-8:]
    if len(samples) != 8:
        raise RuntimeError(f"短测采样不足：{log}")
    primary = re.findall(PATTERN, args.main_log.read_text(errors="replace"))[-8:]
    probe_rate = statistics.mean(float(r[0]) for r in samples)
    primary_rate = statistics.mean(float(r[0]) for r in primary)
    return {
        "num_envs": n,
        "threads": threads,
        "exit_code": 0,
        "log": str(log),
        "environment_steps_per_s": probe_rate,
        "collection_s": statistics.mean(float(r[1]) for r in samples),
        "learning_s": statistics.mean(float(r[2]) for r in samples),
        "primary_trailing_steps_per_s": primary_rate,
        "aggregate_approx_steps_per_s": probe_rate + primary_rate,
        "gpu_mean_utilization": statistics.mean(r["utilization"] for r in readings[-8:]),
        "gpu_peak_memory_mib": max(r["memory_mib"] for r in readings),
        "gpu_mean_power_w": statistics.mean(r["power_w"] for r in readings[-8:]),
        "measured_ppo_updates": 8,
    }


def main():
    args.work.mkdir(parents=True, exist_ok=True)
    report = {
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "shared_gpu": True,
        "note": "原训练始终运行；主线尾部8轮与短测末8轮并非完全相同时间窗，总吞吐为近似值。短测不能保证长期学习效果。",
        "cases": [],
    }
    for n, threads, existing in ((32768, 4, args.existing_log), (16384, 4, None), (32768, 8, None), (65536, 4, None)):
        try:
            result = run_case(n, threads, existing)
        except Exception as exc:
            result = {"num_envs": n, "threads": threads, "error": str(exc)}
        report["cases"].append(result)
        temp = args.work / "results.json.tmp"
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        temp.replace(args.work / "results.json")
        print(json.dumps(result, ensure_ascii=False), flush=True)
    report["complete"] = True
    (args.work / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
