"""真实S0功能检查与小型PPO预检通过后，启动有界S0→S1后台队列。"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ground_command_gate import SMOKE_STEPS
from ground_command_run import atomic_json, engine_errors, source_hashes

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "logs/rsl_rl/badmintonlab_ground/2026-11-07_15-13-46_ground_A_S0_diag_b1_ground_v2_recovery_20261107_1447/model_224.pt"


def process_alive(pid, start_ticks):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split()
        return fields[21] == str(start_ticks) and fields[2] != "Z"
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "preflight.json").exists() or (out / "starter_state.json").exists():
        raise RuntimeError("预检目录已有结果；不覆盖或静默恢复")
    if not MODEL.is_file():
        raise FileNotFoundError(f"授权续训存档不存在：{MODEL}")
    if shutil.disk_usage(out).free < 8 * 1024**3:
        raise RuntimeError("可用磁盘不足8GiB")
    initial_hashes = source_hashes()

    def state(phase, **details):
        data = {"phase": phase, "time_cst": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **details}
        atomic_json(out / "starter_state.json", data)
        with (out / "starter_events.jsonl").open("a") as stream:
            stream.write(json.dumps(data, ensure_ascii=False) + "\n")
        print(f"[ground-preflight] {phase}: {details}", flush=True)

    try:
        check_path = out / "s0_function_check.json"
        state("real_S0_function_check")
        with (out / "s0_function_check.log").open("w") as log:
            result = subprocess.run([sys.executable, "-u", "scripts/rsl_rl/check_ground_command.py", "--headless",
                                     "--out", str(check_path), "--checkpoint", str(MODEL), "--stage", "0",
                                     "--pose_scale", "0", "--yaw_range", "0", "--hold_time", "2", "6",
                                     "--distance", ".25", ".5", "--num_envs", "256", "--seed", "3371"],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        check = json.loads(check_path.read_text()) if check_path.exists() else {}
        if (result.returncode or not check.get("checks", {}).get("function_checks_passed")
                or engine_errors(check_path.with_suffix(".log").read_text(errors="replace"))
                or check.get("metrics", {}).get("trials") != 256):
            raise RuntimeError("真实S0接口检查未完整通过；停止，不启动学习")
        if source_hashes() != initial_hashes:
            raise RuntimeError("S0接口检查期间代码发生改变")

        timeout_path = out / "timeout_probe.json"
        state("terminal_observation_timeout_probe")
        with (out / "timeout_probe.log").open("w") as log:
            result = subprocess.run([sys.executable, "-u", "scripts/rsl_rl/check_ground_command.py", "--headless",
                                     "--out", str(timeout_path), "--checkpoint", str(MODEL), "--stage", "0",
                                     "--pose_scale", "0", "--yaw_range", "0", "--num_envs", "64",
                                     "--steps", "10", "--timeout_probe", "--seed", "3372"],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        timeout = json.loads(timeout_path.read_text()) if timeout_path.exists() else {}
        if (result.returncode or not timeout.get("checks", {}).get("administrative_timeout_retains_true_terminal_observation")
                or engine_errors(timeout_path.with_suffix(".log").read_text(errors="replace"))):
            raise RuntimeError("行政截断末观测检查失败；停止，不启动学习")

        name = f"ground_A_revision_preflight_{out.name}"
        completion = out / "smoke_completion.json"
        if completion.exists():
            raise RuntimeError("预检训练结束文件已存在，不重复启动")
        command = ["bl-train", name, "--task", "BadmintonLab-Ground-Command-v2", "--num_envs", "256",
                   "--cpu_threads", "4", "--seed", "2042", "--max_iterations", "32",
                   "--ground_completion_file", str(completion), "--resume", "--checkpoint", str(MODEL),
                   "--critic_warmup", "25", "--ground_revise_hold", "--ground_reset_action_std", ".06",
                   "agent.algorithm.num_mini_batches=4", "agent.save_interval=16", "env.ground_stage=0",
                   "env.initial_pose_scale=0.0", "env.initial_yaw_range=0.0", "env.action_std_max=.10"]
        atomic_json(out / "smoke_command.json", {"argv": command, "environment_steps": SMOKE_STEPS,
                                                 "checkpoint_quarantined": True})
        state("launching_256env_32update_PPO_smoke", expected_environment_steps=SMOKE_STEPS)
        subprocess.run(command, cwd=ROOT, check=True)
        deadline = time.monotonic() + 90 * 60
        while not completion.exists():
            if time.monotonic() > deadline:
                raise RuntimeError("PPO预检未收到训练hook；不启动正式队列")
            time.sleep(3)
        trained = json.loads(completion.read_text())
        if (trained.get("state") != "completed" or trained.get("environment_steps_this_process") != SMOKE_STEPS
                or trained.get("completed_updates_this_process") != 32 or not trained.get("checkpoint")
                or not Path(trained["checkpoint"]).is_file() or trained.get("source_sha256") != initial_hashes):
            raise RuntimeError("PPO预检未完成完整32次PPO更新/存档/代码哈希检查")
        if source_hashes() != initial_hashes:
            raise RuntimeError("预检训练期间代码发生改变")
        if time.monotonic() - start > 3 * 3600:
            raise RuntimeError("真实仿真/端到端预检超过3小时保留窗口；不启动正式队列")
        logs = list((ROOT.parent / "logs").glob(f"train-{name}-*.log"))
        if len(logs) != 1 or engine_errors(logs[0].read_text(errors="replace")):
            raise RuntimeError("PPO预检训练日志缺失或含物理/CUDA错误")
        wait_deadline = time.monotonic() + 120
        while process_alive(trained["training_pid"], trained["process_start_ticks"]):
            if time.monotonic() > wait_deadline:
                raise RuntimeError("预检训练hook已写但PID仍存活；不与其并行启动正式队列")
            time.sleep(2)
        state("PPO_smoke_passed", environment_steps=SMOKE_STEPS,
              completed_updates=trained["completed_updates"], checkpoint=trained["checkpoint"],
              elapsed_seconds=trained["elapsed_seconds"],
              environment_steps_per_second=trained["environment_steps_per_second"])

        preflight = {"passed": True, "time_cst": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     "source_sha256": initial_hashes, "function_check": str(check_path),
                     "function_checks": check["checks"], "function_metrics": check["metrics"],
                     "timeout_probe": timeout["checks"],
                     "smoke_completion": str(completion), "smoke_checkpoint_quarantined": trained["checkpoint"],
                     "smoke_environment_steps": trained["environment_steps_this_process"],
                     "smoke_updates_this_process": trained["completed_updates_this_process"],
                     "smoke_elapsed_seconds": trained["elapsed_seconds"],
                     "smoke_steps_per_second": trained["environment_steps_per_second"],
                     "revised_training_checkpoint": str(MODEL),
                     "old_diagnostic_steps_separate": 411305472}
        atomic_json(out / "preflight.json", preflight)
        state("launching_S0_S1_curriculum_queue", preflight=str(out / "preflight.json"))
        queue_command = [sys.executable, "-u", "scripts/rsl_rl/queue_ground_learning.py", "--out", str(out),
                         "--checkpoint", str(MODEL), "--preflight", str(out / "preflight.json")]
        with (out / "queue.log").open("w") as log:
            result = subprocess.run(queue_command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"S0/S1队列退出，代码{result.returncode}；查看{out / 'queue.log'}")
        state("curriculum_queue_finished", queue_state=str(out / "state.json"))
    except BaseException as error:
        state("failed_stop_without_formal_queue", error=repr(error))
        raise


if __name__ == "__main__":
    main()
