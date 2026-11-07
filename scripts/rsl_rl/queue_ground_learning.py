"""有界修订队列：S0分课→严格双seed/20s验收→S1；结束hook驱动评测与文档。"""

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

from ground_command_gate import (
    LESSONS,
    MAX_BLOCKS,
    PRIOR_STEPS,
    SMOKE_STEPS,
    STEPS_PER_BLOCK,
    exam_passes,
    next_lesson,
)
from ground_command_run import atomic_json, engine_errors, source_hashes

ROOT = Path(__file__).resolve().parents[2]


def process_alive(pid, start_ticks):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split()
        return fields[21] == str(start_ticks) and fields[2] != "Z"
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (ROOT.parent / "tmp/ground_revised_training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "state.json").exists():
        raise RuntimeError("禁止覆盖已有队列状态或恢复已完成队列")
    preflight = json.loads(args.preflight.read_text())
    if (not preflight.get("passed") or preflight.get("source_sha256") != source_hashes()
            or preflight.get("smoke_environment_steps") != SMOKE_STEPS):
        raise RuntimeError("预检不完整或代码已改变；须以当前版本完成预检")
    checkpoint = str(args.checkpoint.resolve())
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    start = time.monotonic()
    state = {"scope": "A_scratch_lineage_S0_S1_only", "formal_training_ready": False,
             "pid": os.getpid(), "completed_blocks": 0, "max_blocks": MAX_BLOCKS,
             "budget_seconds": 21 * 3600, "steps_per_block": STEPS_PER_BLOCK,
             "max_new_environment_steps": MAX_BLOCKS * STEPS_PER_BLOCK + SMOKE_STEPS,
             "prior_diagnostic_environment_steps": PRIOR_STEPS,
             "environment_steps_this_queue": SMOKE_STEPS, "reserved_environment_steps": 0,
             "source_sha256": source_hashes(), "preflight": str(args.preflight.resolve()),
             "source_checkpoint": checkpoint, "lesson_counts": [0] * len(LESSONS), "history": []}
    no_progress_blocks = 0
    s0_safe = None

    def update(phase, **data):
        state.update(phase=phase, time_cst=datetime.now().astimezone().isoformat(), **data)
        state["historical_plus_new_environment_steps"] = PRIOR_STEPS + state["environment_steps_this_queue"]
        atomic_json(out / "state.json", state)
        with (out / "events.jsonl").open("a") as file:
            file.write(json.dumps({"time": state["time_cst"], "phase": phase, **data}, ensure_ascii=False) + "\n")
        latest = state.get("latest_metrics", {})
        score = f"；最近首试次成功率{latest['success_rate']:.2%}" if "success_rate" in latest else ""
        active = f"；运行`{state['active_run']}`" if state.get("active_run") else ""
        summary = (f"**地面修订队列（{state['time_cst']}）：** `{phase}`，小课 `{state.get('lesson', 'preflight')}`，"
                   f"完成{state['completed_blocks']}/{MAX_BLOCKS}块{active}{score}。"
                   f"本队列PPO步数{state['environment_steps_this_queue']:,}（另保留旧诊断{PRIOR_STEPS:,}步）；"
                   f"状态/自动考试：`{out}`。只推进S0/S1，完整A/B尚未开训。")
        (out / "progress.md").write_text(summary + "\n")
        for name in ("11-工作交接.md", "17-Codex接手说明.md", "23-项目进度快照.md", "26-S0修订与持续课程笔记.md"):
            path = ROOT / "doc" / name
            content = path.read_text()
            begin, end = "<!-- GROUND_LEARNING_START -->", "<!-- GROUND_LEARNING_END -->"
            section = begin + "\n" + summary + "\n" + end
            if begin in content:
                content = content[:content.index(begin)] + section + content[content.index(end) + len(end):]
            else:
                content = section + "\n\n" + content
            temp = path.with_suffix(".md.tmp")
            temp.write_text(content)
            temp.replace(path)
        print(summary, flush=True)

    def check(name, checkpoint, lesson, seed=4173, long=False):
        path = out / (name + ".json")
        parameters = ["--stage", str(lesson["stage"]), "--pose_scale", str(lesson["pose"]),
                      "--yaw_range", str(lesson["yaw"]), "--distance", *map(str, lesson["distance"])]
        parameters += ["--short_mix", ".5" if lesson["name"] == "S1_mixed" else "0"]
        if long:
            parameters += ["--hold_time", "20", "20", "--steps", "1010"]
        with path.with_suffix(".log").open("w") as log:
            result = subprocess.run([sys.executable, "-u", "scripts/rsl_rl/check_ground_command.py", "--headless",
                                     "--out", str(path), "--checkpoint", checkpoint, "--num_envs", "2048",
                                     "--seed", str(seed), *parameters], cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=1200)
        data = json.loads(path.read_text()) if path.exists() else {}
        if (result.returncode or not data.get("checks", {}).get("function_checks_passed")
                or engine_errors(path.with_suffix(".log").read_text(errors="replace"))):
            raise RuntimeError(f"独立评测未有效完成：{path}")
        return data

    def train(block, index, changed):
        name = f"ground_A_{LESSONS[index]['name']}_r1_b{block}_{out.name}"
        completion = out / (name + "_completion.json")
        if state["environment_steps_this_queue"] + STEPS_PER_BLOCK > state["max_new_environment_steps"]:
            raise RuntimeError("下一块会超过新增预算")
        if source_hashes() != state["source_sha256"]:
            raise RuntimeError("代码在队列运行中发生改变，保留产物并停止后续调度")
        state["reserved_environment_steps"] = STEPS_PER_BLOCK
        update("training", active_run=name, lesson=LESSONS[index]["name"])
        lesson = LESSONS[index]
        maximum = (.10, .12, .15)[min(index, 2)] if index < 3 else .25
        command = ["bl-train", name, "--task", "BadmintonLab-Ground-Command-v2", "--num_envs", "32768",
                   "--cpu_threads", "4", "--seed", str(2042 + block * 17), "--max_iterations", "250",
                   "--ground_completion_file", str(completion), "--resume", "--checkpoint", checkpoint,
                   "--critic_warmup", "25" if changed else "0", "agent.algorithm.num_mini_batches=64",
                   "agent.save_interval=100", f"env.ground_stage={lesson['stage']}",
                   f"env.initial_pose_scale={lesson['pose']}", f"env.initial_yaw_range={lesson['yaw']}",
                   f"env.ground_distance_range=[{lesson['distance'][0]},{lesson['distance'][1]}]",
                   f"env.ground_distance_short_mix={.5 if lesson['name'] == 'S1_mixed' else 0.}",
                   f"env.action_std_max={maximum}", f"agent.algorithm.entropy_coef={.001 if index >= 3 else 0.}"]
        if block == 1:
            command += ["--ground_revise_hold", "--ground_reset_action_std", ".06"]
        elif changed and index == 3:
            command += ["--ground_reset_action_std", ".10"]
        atomic_json(out / f"block_{block}_command.json", {"argv": command, "expected_environment_steps": STEPS_PER_BLOCK})
        subprocess.run(command, cwd=ROOT, check=True)
        deadline = time.monotonic() + 90 * 60
        while not completion.exists():
            if time.monotonic() > deadline:
                raise RuntimeError("未收到结束hook；保留训练进程，不发重复任务")
            time.sleep(5)
        data = json.loads(completion.read_text())
        actual = data.get("environment_steps_this_process")
        if actual is not None:
            state["environment_steps_this_queue"] += actual
            state["reserved_environment_steps"] = max(0, STEPS_PER_BLOCK - actual)
        if (data.get("state") != "completed" or actual != STEPS_PER_BLOCK
                or data.get("completed_updates_this_process") != 250
                or data.get("source_sha256") != state["source_sha256"]):
            raise RuntimeError(f"训练结束证据不完整/失败：{completion}")
        wait_until = time.monotonic() + 120
        while process_alive(data["training_pid"], data["process_start_ticks"]):
            if time.monotonic() > wait_until:
                raise RuntimeError("训练hook已写但进程未退出，禁止发下一任务")
            time.sleep(2)
        logs = list((ROOT.parent / "logs").glob(f"train-{name}-*.log"))
        if len(logs) != 1 or engine_errors(logs[0].read_text(errors="replace")):
            raise RuntimeError("训练日志缺失/不唯一或含引擎错误")
        if not Path(data["checkpoint"]).is_file():
            raise RuntimeError("训练结束缺少checkpoint")
        state["reserved_environment_steps"] = 0
        state["completed_blocks"] += 1
        return data

    try:
        index, previous_index = 0, None
        for block in range(1, MAX_BLOCKS + 1):
            if (time.monotonic() - start > state["budget_seconds"] - 90 * 60
                    or shutil.disk_usage(out).free < 8 * 1024**3):
                update("resource_or_wall_budget_stop")
                return
            lesson = LESSONS[index]
            if state["lesson_counts"][index] >= lesson["cap"]:
                update("lesson_budget_exhausted", lesson=lesson["name"])
                return
            state["lesson_counts"][index] += 1
            trained = train(block, index, previous_index != index)
            checkpoint = trained["checkpoint"]
            previous_index = index
            update("evaluating", latest_checkpoint=checkpoint)
            retention = independent = long_hold = None
            if lesson["stage"]:
                retention = check(f"b{block}_S0_retention_s4173", checkpoint, LESSONS[2])
                if not exam_passes(retention):
                    if s0_safe is None:
                        raise RuntimeError("S0回归失败但缺少安全存档")
                    update("S0_retention_rollback_stop", retention_metrics=retention["metrics"],
                           rejected_checkpoint=checkpoint, safe_checkpoint=s0_safe)
                    return
            primary = check(f"b{block}_primary_s4173", checkpoint, lesson)
            if index >= 2 and exam_passes(primary, lesson["stage"]):
                independent = check(f"b{block}_independent_s4271", checkpoint, lesson, seed=4271)
                if index == 2 and exam_passes(independent):
                    long_hold = check(f"b{block}_20s_s4373", checkpoint, lesson, seed=4373, long=True)
            new_index, reason = next_lesson(index, primary, independent, long_hold, retention)
            state["history"].append({"block": block, "lesson": lesson["name"], "checkpoint": checkpoint,
                                     "metrics": primary["metrics"], "decision": reason,
                                     "training_seconds": trained["elapsed_seconds"],
                                     "environment_steps_per_second": trained["environment_steps_per_second"]})
            update("exam_recorded", latest_metrics=primary["metrics"], decision=reason)
            atomic_json(out / "summary.json", {"history": state["history"], "state": state["phase"],
                                               "S0_safe_checkpoint": s0_safe})
            if new_index != index and index == 2:
                s0_safe = checkpoint
                update("S0_passed", S0_safe_checkpoint=s0_safe)
            if new_index > index:
                no_progress_blocks = 0
            elif new_index == index:
                no_progress_blocks += 1
            if no_progress_blocks >= 4:
                update("no_curriculum_progress_stop", latest_metrics=primary["metrics"])
                return
            if new_index == len(LESSONS):
                update("S0_S1_complete_S2_implementation_required")
                return
            index = new_index
        update("new_training_budget_exhausted")
    except BaseException as error:
        update("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
