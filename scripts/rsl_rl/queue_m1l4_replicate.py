"""主 L4 对照完成后，自动用 seed 43 复跑对照并评测。"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path("/personal_fast_storage/badminton/results/queues/m1_l4_20261106")
PRIMARY_LOG = WORK / "queue.log"
PRIMARY_STATUS = WORK / "m1l4_queue_status.json"
STATUS = WORK / "m1l4_replicate_status.json"
LOCK = WORK / "m1l4_replicate.lock"
DOC16 = ROOT / "doc/16-M1b连续行动实验.md"
DOC11 = ROOT / "doc/11-工作交接.md"
DOC17 = ROOT / "doc/17-Codex接手说明.md"
CHECKPOINT = (
    ROOT
    / "logs/rsl_rl/badmintonlab_footwork/2026-11-05_21-58-59_fw_m1b_seq/model_11499.pt"
)
TASKS = {
    "control": ("fw_m1b_l4_ctrl_s43", "BadmintonLab-Footwork-M1b-Sequence-L4-Control"),
    "target": ("fw_m1b_l4_target_s43", "BadmintonLab-Footwork-M1b-Sequence-L4-Target"),
}
FINAL_ITERATION = 11998


def cst_now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8), "CST")).isoformat(timespec="seconds")


def write_status(phase, **details):
    temporary = STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"phase": phase, "time": cst_now(), **details}, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(STATUS)
    print(f"[L4 seed43] {phase}: {json.dumps(details, ensure_ascii=False)}", flush=True)


def replace_marker(text, start, end, body):
    block = f"{start}\n{body.rstrip()}\n{end}"
    if start in text and end in text:
        left = text.index(start)
        right = text.index(end, left) + len(end)
        return text[:left] + block + text[right:]
    return text.rstrip() + "\n\n" + block + "\n"


def update_pending_docs():
    note = (
        f"**L4 seed43 复核已排队（{cst_now()}）：** 等 seed42 主训练、考题和汇总完成后，自动训练同起点的 Control/Target 各 500 轮，再跑连续考题与原准备考题并更新文档。状态：`{STATUS}`；队列日志：`{WORK / 'replicate_queue.log'}`。"
    )
    handoff = (
        f"**当前接手状态（{cst_now()}）：** L4 seed42 主队列正在运行；seed43 确认性 Control/Target 训练已排在主队列评测完成之后，避免竞争 GPU。状态见 `{STATUS}`。"
    )
    for path, start, end, body in (
        (DOC16, "<!-- M1L4_REPLICATE_START -->", "<!-- M1L4_REPLICATE_END -->", note),
        (DOC11, "<!-- M1L4_STATUS_START -->", "<!-- M1L4_STATUS_END -->", note),
        (DOC17, "<!-- M1L4_CURRENT_START -->", "<!-- M1L4_CURRENT_END -->", handoff),
    ):
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(replace_marker(path.read_text(), start, end, body).rstrip() + "\n")
        temporary.replace(path)


def wait_primary():
    tail = subprocess.Popen(
        ["tail", "-n", "0", "-F", str(PRIMARY_LOG)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    try:
        write_status("waiting_for_primary_eval", primary_log=str(PRIMARY_LOG))
        current = json.loads(PRIMARY_STATUS.read_text()) if PRIMARY_STATUS.exists() else {}
        if current.get("phase") == "complete":
            return
        for line in tail.stdout:
            if "[L4 queue] complete:" in line:
                return
            if "[L4 queue] failed:" in line:
                raise RuntimeError("L4 seed42 主队列失败，seed43 复核未启动")
    finally:
        if tail.poll() is None:
            tail.terminate()
            tail.wait(timeout=5)
    raise RuntimeError("主 L4 队列日志意外结束")


def start_train(key, env):
    run_name, task = TASKS[key]
    command = [
        "bl-train",
        run_name,
        "--task",
        task,
        "--num_envs",
        "16384",
        "--cpu_threads",
        "4",
        "--seed",
        "43",
        "--max_iterations",
        "500",
        "--critic_warmup",
        "100",
        "--resume",
        "--checkpoint",
        str(CHECKPOINT),
        "agent.algorithm.num_mini_batches=32",
    ]
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"seed43 {run_name} 启动失败：{result.stderr or result.stdout}")
    match = re.search(r"日志文件：(.+)", result.stdout + result.stderr)
    if not match:
        raise RuntimeError(f"无法解析 {run_name} 训练日志")
    return {"run_name": run_name, "task": task, "log": match.group(1).strip()}


def wait_one_training(info):
    tail = subprocess.Popen(
        ["tail", "-n", "+1", "-F", info["log"]],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    try:
        for line in tail.stdout:
            match = re.search(r"训练进程退出 exit=(\d+)", line)
            if match:
                return int(match.group(1))
    finally:
        if tail.poll() is None:
            tail.terminate()
            tail.wait(timeout=5)
    raise RuntimeError(f"训练日志结束但没有退出记录：{info['log']}")


def wait_trainings(infos):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(wait_one_training, info): key for key, info in infos.items()}
        result = {}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            result[key] = future.result()
            write_status("training_line_finished", run=key, exit_code=result[key])
    return result


def run_logged(command, name, env):
    path = WORK / name
    write_status("running_eval", command=command, log=str(path))
    with path.open("w") as output:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{name} 退出码 {result.returncode}")
    return path


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with LOCK.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("seed43 L4 复核队列已在运行") from exc
        env = os.environ.copy()
        env["OMNI_KIT_ACCEPT_EULA"] = "YES"
        env["PYTHONUNBUFFERED"] = "1"
        try:
            write_status("waiting_for_primary_eval", primary_log=str(PRIMARY_LOG))
            update_pending_docs()
            wait_primary()
            if not CHECKPOINT.is_file():
                raise FileNotFoundError(CHECKPOINT)
            infos = {key: start_train(key, env) for key in TASKS}
            write_status("formal_training_started", tasks=infos, seed=43, expected_iteration=FINAL_ITERATION)
            exits = wait_trainings(infos)
            if any(code != 0 for code in exits.values()):
                raise RuntimeError(f"seed43 正式训练异常退出：{exits}")
            run_dirs = {}
            for key, info in infos.items():
                text = Path(info["log"]).read_text(errors="replace")
                matches = re.findall(r"Logging experiment in: (.+)", text)
                if not matches:
                    raise RuntimeError(f"{key} 日志中缺少训练目录")
                run_dir = Path(matches[-1].strip())
                checkpoint = run_dir / f"model_{FINAL_ITERATION}.pt"
                if not checkpoint.is_file():
                    raise RuntimeError(f"seed43 末轮存档缺失：{checkpoint}")
                info["run_dir"] = run_dir.name
                info["checkpoint"] = str(checkpoint)
                run_dirs[key] = run_dir.name
            run_logged(
                [
                    sys.executable,
                    "-u",
                    "scripts/rsl_rl/check_continuation.py",
                    f"{TASKS['control'][0]}@{FINAL_ITERATION}",
                    f"{TASKS['target'][0]}@{FINAL_ITERATION}",
                    "--out",
                    str(WORK / "continuation_l4_seed43.json"),
                    "--repeats",
                    "4",
                    "--seed",
                    "0",
                ],
                "continuation_l4_seed43.log",
                env,
            )
            for key in TASKS:
                run_logged(
                    [
                        sys.executable,
                        "-u",
                        "scripts/rsl_rl/skill_check.py",
                        f"{TASKS[key][0]}@{FINAL_ITERATION}",
                        "--exam",
                        "ready",
                        "--per_cell",
                        "4",
                        "--seed",
                        "0",
                        "--force",
                    ],
                    f"ready_seed43_{key}.log",
                    env,
                )
            run_logged(
                [
                    sys.executable,
                    "-u",
                    "scripts/rsl_rl/summarize_m1l4_replicate.py",
                    "--control-run-dir",
                    run_dirs["control"],
                    "--target-run-dir",
                    run_dirs["target"],
                ],
                "summary_seed43.log",
                env,
            )
            write_status("complete", seed=43, run_dirs=run_dirs)
        except BaseException as exc:
            write_status("failed", error=str(exc), traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
