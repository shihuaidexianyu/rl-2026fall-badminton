"""有界S0诊断队列：验证→等样本PPO资源试跑→最多两块学习→考试→文档hook。

当前不实现完整A/B正式队列，不自动晋级至尚未验证的课程。
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from ground_command_run import atomic_json, source_hashes

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "state.json").exists():
        raise RuntimeError("已有队列状态；禁止覆盖或重复启动，请显式检查后使用新目录")
    started = time.monotonic()
    state = {"scope": "S0_diagnostic_only", "formal_training_ready": False, "pid": os.getpid(),
             "completed_blocks": 0, "max_blocks": 2, "budget_seconds": 4 * 3600,
             "source_sha256": source_hashes(), "profile_steps": 2 * 9437184,
             "max_learning_environment_steps": 2 * 196608000}

    def update(phase, **data):
        state.update(phase=phase, time_cst=datetime.now().astimezone().isoformat(), **data)
        atomic_json(out / "state.json", state)
        with (out / "events.jsonl").open("a") as file:
            file.write(json.dumps({"time": state["time_cst"], "phase": phase, **data}, ensure_ascii=False) + "\n")
        summary = (f"**地面v2诊断（{state['time_cst']}）：** `{phase}`，"
                   f"S0学习块 {state['completed_blocks']}/2；只训练全位置站稳，完整A/B尚未开训。"
                   f"状态/考试/资源记录：`{out}`。")
        (out / "progress.md").write_text(summary + "\n")
        for name in ("11-工作交接.md", "17-Codex接手说明.md", "21-地面指令控制完整训练方案.md", "23-项目进度快照.md"):
            path = ROOT / "doc" / name
            text = path.read_text()
            begin, end = "<!-- GROUND_DIAGNOSTIC_START -->", "<!-- GROUND_DIAGNOSTIC_END -->"
            section = begin + "\n" + summary + "\n" + end
            if begin in text:
                text = text[:text.index(begin)] + section + text[text.index(end) + len(end):]
            else:
                text = section + "\n\n" + text
            temp = path.with_suffix(".md.tmp")
            temp.write_text(text)
            temp.replace(path)
        print(summary, flush=True)

    def check(name, *parameters):
        path = out / (name + ".json")
        with (out / (name + ".log")).open("w") as log:
            result = subprocess.run([sys.executable, "-u", "scripts/rsl_rl/check_ground_command.py", "--headless",
                                     "--out", str(path), *map(str, parameters)], cwd=ROOT,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        data = json.loads(path.read_text()) if path.exists() else {}
        if result.returncode or not data.get("checks", {}).get("function_checks_passed"):
            raise RuntimeError(f"检查失败：{name}，见{path.with_suffix('.log')}")
        return data

    def train(name, count, iterations, checkpoint=None):
        if time.monotonic() - started >= state["budget_seconds"]:
            raise RuntimeError("诊断墙钟预算用尽，不发新任务")
        if shutil.disk_usage(out).free < 8 * 1024**3:
            raise RuntimeError("可用磁盘小于8GiB，不发新任务")
        completion = out / (name + "_completion.json")
        command = ["bl-train", name, "--task", "BadmintonLab-Ground-Command-v2", "--num_envs", str(count),
                   "--cpu_threads", "4", "--seed", "2042", "--max_iterations", str(iterations),
                   "--ground_completion_file", str(completion), f"agent.algorithm.num_mini_batches={count // 512}",
                   "agent.save_interval=100", "env.ground_stage=0"]
        if checkpoint:
            command += ["--resume", "--checkpoint", checkpoint]
        subprocess.run(command, cwd=ROOT, check=True)
        # bl-train负责tmux隔离；训练结束hook写标记。这里只等本地标记，不驻留Isaac/GPU。
        deadline = time.monotonic() + 90 * 60
        while not completion.exists():
            if time.monotonic() > deadline:
                raise RuntimeError(f"未收到结束hook：{name}；保留训练进程，禁止重复启动")
            time.sleep(5)
        data = json.loads(completion.read_text())
        if data.get("state") != "completed":
            raise RuntimeError(f"训练失败：{name}，{data.get('error')}")
        expected = count * 24 * iterations
        if data["environment_steps_this_process"] != expected:
            raise RuntimeError(f"实际步数不符：{name}")
        if not Path(data["checkpoint"]).is_file():
            raise RuntimeError(f"缺少末存档：{name}")
        # 等本训练PID实际退出后再发下一任务；不凭tmux窗口名判断存活。
        proc = Path(f"/proc/{data['training_pid']}/stat")
        exit_deadline = time.monotonic() + 120
        while proc.exists():
            try:
                fields = proc.read_text().split()
            except FileNotFoundError:
                break
            if fields[21] != data["process_start_ticks"] or fields[2] == "Z":
                break
            if time.monotonic() > exit_deadline:
                raise RuntimeError(f"结束hook后训练PID仍未退出：{name}，不发重复任务")
            time.sleep(2)
        return data

    try:
        update("validation")
        check("check_256_s0", "--num_envs", 256)
        check("check_1024_s1", "--num_envs", 1024, "--stage", 1)
        check("check_timeout", "--num_envs", 64, "--steps", 10, "--timeout_probe")
        profile = []
        for count, iterations in ((16384, 24), (32768, 12)):
            update("ppo_resource_profile", num_envs=count)
            data = train(f"ground_diag_profile_{count}_{out.name}", count, iterations)
            profile.append(data)
        # 每配置同9437184步，选择完整PPO吞吐；不以GPU busy/显存代替。
        best = max(profile, key=lambda data: data["environment_steps_per_second"])
        count = best["num_envs"]
        atomic_json(out / "resource_profile.json", {"profiles": profile, "selected_num_envs": count,
                                                   "selection_scope": "short_S0_profile_not_full_curriculum_optimum"})
        checkpoint = None
        for block in range(1, 3):
            update("train_S0_diagnostic", block=block, selected_num_envs=count)
            data = train(f"ground_A_S0_diag_b{block}_{out.name}", count, 8192000 // count, checkpoint)
            checkpoint = data["checkpoint"]
            update("exam_S0_diagnostic", completed_blocks=block, latest_checkpoint=checkpoint)
            exam = check(f"exam_b{block}_s3173", "--num_envs", 1024, "--checkpoint", checkpoint)
            passed = exam["metrics"]["success_rate"] >= .99 and exam["metrics"]["fall_rate"] <= .005
            if passed:
                independent = check(f"exam_b{block}_s4173", "--num_envs", 1024, "--seed", 4173,
                                    "--checkpoint", checkpoint)
                passed = independent["metrics"]["success_rate"] >= .99 and independent["metrics"]["fall_rate"] <= .005
            update("exam_recorded", latest_metrics=exam["metrics"], diagnostic_gate_passed=passed)
            if passed:
                update("S0_diagnostic_passed_remaining_implementation_required")
                return
        update("diagnostic_budget_exhausted", diagnostic_gate_passed=False)
    except BaseException as error:
        update("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
