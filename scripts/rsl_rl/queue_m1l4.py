"""短测、训练、评测并自动汇总 L4 球拍预先到位对照。"""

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
START_CHECKPOINT = (
    ROOT
    / "logs/rsl_rl/badmintonlab_footwork/2026-11-05_21-58-59_fw_m1b_seq/model_11499.pt"
)
TASKS = {
    "control": ("fw_m1b_l4_ctrl", "BadmintonLab-Footwork-M1b-Sequence-L4-Control"),
    "target": ("fw_m1b_l4_target", "BadmintonLab-Footwork-M1b-Sequence-L4-Target"),
}
FORMAL_ITERATIONS = 500
FINAL_ITERATION = 11499 + FORMAL_ITERATIONS - 1
STATUS_PATH = WORK / "m1l4_queue_status.json"
LOCK_PATH = WORK / "m1l4_queue.lock"
DOC16 = ROOT / "doc/16-M1b连续行动实验.md"
DOC11 = ROOT / "doc/11-工作交接.md"
DOC17 = ROOT / "doc/17-Codex接手说明.md"


def now_cst():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8), "CST")).isoformat(timespec="seconds")


def atomic_json(path: Path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def replace_marker(text: str, start: str, end: str, body: str) -> str:
    block = f"{start}\n{body.rstrip()}\n{end}"
    if start not in text or end not in text:
        return text.rstrip() + "\n\n" + block + "\n"
    left = text.index(start)
    right = text.index(end, left) + len(end)
    return text[:left] + block + text[right:]


def set_status(phase: str, **details):
    current = {"phase": phase, "time": now_cst(), **details}
    atomic_json(STATUS_PATH, current)
    print(f"[L4 queue] {phase}: {json.dumps(details, ensure_ascii=False)}", flush=True)


def update_queue_docs():
    state = f"""**L4 队列已挂起（{now_cst()}）：** 从 `fw_m1b_seq@11499` 分支，先跑两条 24 轮短测，再并行正式训练 Sequence 续训对照与 L4 球拍甜区目标线（各 500 轮），随后自动跑 2592 试次连续考题和原准备窗口考题，并汇总更新本文与 doc/11。阶段状态：`{STATUS_PATH}`；完整日志和结果目录：`{WORK}`。"""
    handoff = f"""**当前接手状态（{now_cst()}）：** M1-b 最终评测已经结束，L4 球拍预先到位队列已挂起。两条线共用 Sequence 第 11499 轮存档和训练预算，正式训练前先做短测；训练结束后自动跑连续考题、L3 原准备考题、汇总及文档更新。状态文件：`{STATUS_PATH}`；工作目录：`{WORK}`。GPU 启动时空闲；既有 tmux 会话保留，队列不终止任何原有训练。"""
    handoff_text = DOC11.read_text()
    if "<!-- M1L4_STATUS_START -->" not in handoff_text:
        insertion = handoff_text.find("<!-- M1NEXT_STATUS_START -->")
        if insertion >= 0:
            handoff_text = handoff_text[:insertion] + f"<!-- M1L4_STATUS_START -->\n{state}\n<!-- M1L4_STATUS_END -->\n\n" + handoff_text[insertion:]
        else:
            handoff_text = f"<!-- M1L4_STATUS_START -->\n{state}\n<!-- M1L4_STATUS_END -->\n\n" + handoff_text
    else:
        handoff_text = replace_marker(handoff_text, "<!-- M1L4_STATUS_START -->", "<!-- M1L4_STATUS_END -->", state)
    atomic_text(DOC11, handoff_text)
    atomic_text(DOC16, replace_marker(DOC16.read_text(), "<!-- M1L4_START -->", "<!-- M1L4_END -->", state))
    handoff_text = DOC17.read_text()
    if "<!-- M1L4_CURRENT_START -->" not in handoff_text:
        handoff_text = f"<!-- M1L4_CURRENT_START -->\n{handoff}\n<!-- M1L4_CURRENT_END -->\n\n" + handoff_text
    else:
        handoff_text = replace_marker(handoff_text, "<!-- M1L4_CURRENT_START -->", "<!-- M1L4_CURRENT_END -->", handoff)
    atomic_text(DOC17, handoff_text)


def atomic_text(path: Path, text: str):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text.rstrip() + "\n")
    temporary.replace(path)


def log_path(name: str) -> Path:
    return WORK / name


def run_logged(command: list[str], name: str, env: dict[str, str] | None = None):
    path = log_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    set_status("running", command=command, log=str(path))
    with path.open("w") as output:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{name} 退出码 {result.returncode}，详见 {path}")
    return path


def training_command(run_name: str, task: str, iterations: int, envs: int, warmup: int, minibatches: int):
    return [
        sys.executable,
        "-u",
        "scripts/rsl_rl/train.py",
        "--headless",
        "--run_name",
        run_name,
        "--task",
        task,
        "--num_envs",
        str(envs),
        "--cpu_threads",
        "4",
        "--seed",
        "42",
        "--max_iterations",
        str(iterations),
        "--critic_warmup",
        str(warmup),
        "--resume",
        "--checkpoint",
        str(START_CHECKPOINT),
        f"agent.algorithm.num_mini_batches={minibatches}",
    ]


def smoke_test(env: dict[str, str]):
    if not START_CHECKPOINT.is_file():
        raise FileNotFoundError(f"Sequence 起点存档不存在：{START_CHECKPOINT}")
    for key, (run_name, task) in TASKS.items():
        smoke_name = f"m1l4_smoke_{key}"
        path = run_logged(training_command(smoke_name, task, 24, 256, 2, 8), f"smoke_{key}.log", env)
        text = path.read_text(errors="replace")
        runs = re.findall(r"Logging experiment in: (.+)", text)
        if not runs:
            raise RuntimeError(f"{key} 短测日志中没有训练目录")
        expected = Path(runs[-1].strip()) / "model_11522.pt"
        if not expected.is_file():
            raise RuntimeError(f"{key} 短测未生成末轮存档 {expected}")
        set_status("smoke_passed", task=task, checkpoint=str(expected))


def start_formal(env: dict[str, str]):
    formal = {}
    for key, (run_name, task) in TASKS.items():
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
            "42",
            "--max_iterations",
            str(FORMAL_ITERATIONS),
            "--critic_warmup",
            "100",
            "--resume",
            "--checkpoint",
            str(START_CHECKPOINT),
            "agent.algorithm.num_mini_batches=32",
        ]
        started = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=False)
        print(started.stdout, end="", flush=True)
        if started.returncode:
            raise RuntimeError(f"bl-train {run_name} 启动失败：{started.stderr or started.stdout}")
        output = started.stdout + started.stderr
        match = re.search(r"日志文件：(.+)", output)
        if not match:
            raise RuntimeError(f"无法从 bl-train 输出中取得 {run_name} 的训练日志路径")
        log = Path(match.group(1).strip())
        formal[key] = {"run_name": run_name, "task": task, "log": str(log)}
    set_status("formal_training_started", tasks=formal, expected_iteration=FINAL_ITERATION)
    return formal


def wait_for_training(formal):
    def wait_one(key):
        log = Path(formal[key]["log"])
        tail = subprocess.Popen(
            ["tail", "-n", "+1", "-F", str(log)],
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
            raise RuntimeError(f"训练日志意外关闭：{log}")
        finally:
            if tail.poll() is None:
                tail.terminate()
                tail.wait(timeout=5)

    set_status("waiting_for_training_exit", tasks=formal)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(formal)) as pool:
        futures = {pool.submit(wait_one, key): key for key in formal}
        results = {}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            results[key] = future.result()
            set_status(
                "training_line_finished",
                run=key,
                exit_code=results[key],
                remaining=sorted(set(formal) - set(results)),
            )
    return results


def run_evaluations(formal, env):
    run_dirs = {}
    for key in TASKS:
        if "run_dir" in formal[key]:
            run_dir = ROOT / "logs/rsl_rl/badmintonlab_footwork" / formal[key]["run_dir"]
        else:
            log_text = Path(formal[key]["log"]).read_text(errors="replace")
            match = re.findall(r"Logging experiment in: (.+)", log_text)
            if not match:
                raise RuntimeError(f"{key} 训练日志中找不到新训练目录")
            run_dir = Path(match[-1].strip())
        checkpoint = run_dir / f"model_{FINAL_ITERATION}.pt"
        if not checkpoint.is_file():
            raise RuntimeError(f"{key} 缺少正式末轮存档：{checkpoint}")
        formal[key]["run_dir"] = run_dir.name
        formal[key]["checkpoint"] = str(checkpoint)
        formal[key]["run_dir"] = run_dir.name
        formal[key]["checkpoint"] = str(checkpoint)
        run_dirs[key] = run_dir.name

    set_status("evaluating_l4", run_dirs=run_dirs, iteration=FINAL_ITERATION)
    check = run_logged(
        [
            sys.executable,
            "-u",
            "scripts/rsl_rl/check_continuation.py",
            f"{TASKS['control'][0]}@{FINAL_ITERATION}",
            f"{TASKS['target'][0]}@{FINAL_ITERATION}",
            "--out",
            str(WORK / "continuation_l4.json"),
            "--repeats",
            "4",
            "--seed",
            "0",
        ],
        "continuation_l4.log",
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
            f"ready_{key}.log",
            env,
        )
    run_logged(
        [
            sys.executable,
            "-u",
            "scripts/rsl_rl/summarize_m1l4.py",
            "--control-run-dir",
            run_dirs["control"],
            "--target-run-dir",
            run_dirs["target"],
        ],
        "summary.log",
        env,
    )
    set_status("complete", run_dirs=run_dirs, continuation_log=str(check))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"L4 队列已在运行，状态见 {STATUS_PATH}") from exc
        env = os.environ.copy()
        env["OMNI_KIT_ACCEPT_EULA"] = "YES"
        env["PYTHONUNBUFFERED"] = "1"
        try:
            if "--resume-summary-only" in sys.argv:
                run_dirs = {
                    "control": "2026-11-06_01-29-12_fw_m1b_l4_ctrl",
                    "target": "2026-11-06_01-29-12_fw_m1b_l4_target",
                }
                run_logged(
                    [
                        sys.executable,
                        "-u",
                        "scripts/rsl_rl/summarize_m1l4.py",
                        "--control-run-dir",
                        run_dirs["control"],
                        "--target-run-dir",
                        run_dirs["target"],
                    ],
                    "summary_recovery.log",
                    env,
                )
                set_status("complete", run_dirs=run_dirs, iteration=FINAL_ITERATION)
                with (WORK / "queue.log").open("a") as queue_log:
                    queue_log.write(f"[L4 queue] complete: summary recovery finished {now_cst()}\n")
                return
            if "--resume-eval-only" in sys.argv:
                formal = {}
                for key, (run_name, task) in TASKS.items():
                    matches = sorted((Path("/personal_fast_storage/badminton/logs")).glob(f"train-{run_name}-*.log"))
                    if not matches:
                        raise FileNotFoundError(f"找不到已完成训练日志：{run_name}")
                    formal[key] = {"run_name": run_name, "task": task, "log": str(matches[-1])}
                set_status("resuming_evaluation", tasks=formal, iteration=FINAL_ITERATION)
                run_evaluations(formal, env)
                with (WORK / "queue.log").open("a") as queue_log:
                    queue_log.write(f"[L4 queue] complete: evaluation recovery finished {now_cst()}\n")
                return
            set_status("started", root=str(ROOT), start_checkpoint=str(START_CHECKPOINT))
            set_status("preflight", gpu="checked at launch", existing_training="left untouched")
            update_queue_docs()
            smoke_test(env)
            formal = start_formal(env)
            exits = wait_for_training(formal)
            if any(code != 0 for code in exits.values()):
                raise RuntimeError(f"正式训练异常退出：{exits}；未停止其余训练")
            for key, (run_name, _) in TASKS.items():
                log_text = Path(formal[key]["log"]).read_text(errors="replace")
                match = re.findall(r"Logging experiment in: (.+)", log_text)
                if not match:
                    raise RuntimeError(f"{run_name} 训练日志中找不到新训练目录")
                run_dir = Path(match[-1].strip())
                formal[key]["run_dir"] = run_dir.name
                expected = run_dir / f"model_{FINAL_ITERATION}.pt"
                if not expected.is_file():
                    raise RuntimeError(f"{run_name} 未写出末轮存档：{expected}")
            set_status("training_complete", tasks=formal, iteration=FINAL_ITERATION)
            run_evaluations(formal, env)
        except BaseException as exc:
            set_status("failed", error=str(exc), traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
