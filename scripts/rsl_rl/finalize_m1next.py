"""等待已有评测队列退出，补齐缺失结果，再自动汇总和更新文档。"""

import argparse
import fcntl
import json
import os
import select
import subprocess
import sys
import traceback

import summarize_m1next as summary


def process_start(pid):
    """用启动时钟识别进程，避免 PID 复用后等错任务。"""
    from pathlib import Path

    return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]


def wait_for_exit(pid, expected_start):
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        try:
            if expected_start is not None and process_start(pid) != expected_start:
                return
        except FileNotFoundError:
            return
        # 阻塞在内核退出事件上，不定时查询训练或评测状态。
        select.select([fd], [], [])
    finally:
        os.close(fd)


def write_phase(phase, **extra):
    data = {"time": summary.now_cst(), "phase": phase, "pid": os.getpid(), **extra}
    summary.atomic_write(summary.WORK / "m1next_hook_status.json", json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(data, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, required=True, help="已有队列 wrapper 的 PID")
    parser.add_argument("--wait-start", help="/proc/PID/stat 中的进程启动时钟")
    args = parser.parse_args()
    summary.WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(summary.ROOT)
    with (summary.WORK / "final_m1next_summary.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("自动汇总 hook 已在运行，不重复启动。", flush=True)
            return 0
        exit_code = 1
        try:
            write_phase("waiting", wait_pid=args.wait_pid, wait_start=args.wait_start)
            wait_for_exit(args.wait_pid, args.wait_start)
            exit_file = summary.WORK / "final_m1next.exit"
            original_exit = exit_file.read_text().strip() if exit_file.exists() else "missing"
            write_phase("checking_and_recovering", original_eval_exit=original_exit)
            # 旧队列可能把逐策略写出的中间 JSON 当成完整结果。
            # 仅在旧 wrapper 退出后补跑；已有完整结果直接跳过，不并行重复评测。
            archive = summary.WORK / "final_m1next_jobs.before_hook.done.json"
            if summary.QUEUE_STATUS.exists() and not archive.exists():
                summary.atomic_write(archive, summary.QUEUE_STATUS.read_text())
            with (summary.WORK / "final_m1next_recovery_queue.log").open("a") as log:
                result = subprocess.run(
                    [sys.executable, "-u", "scripts/rsl_rl/eval_queue.py",
                     str(summary.WORK / "final_m1next_jobs.json")],
                    stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            write_phase("summarizing", eval_exit_code=result.returncode)
            # 单独加载汇总脚本，等待期间的修复会在真正汇总时生效。
            exit_code = subprocess.run(
                [sys.executable, "-u", "scripts/rsl_rl/summarize_m1next.py",
                 "--eval-exit-code", str(result.returncode)], check=False,
            ).returncode
            if exit_code not in (0, 2):
                raise RuntimeError(f"汇总脚本异常退出：{exit_code}")
            write_phase("complete" if exit_code == 0 else "failed", summary_exit_code=exit_code)
        except Exception as exc:
            exit_code = 1
            traceback.print_exc()
            status = {"time": summary.now_cst(), "complete": False, "documents_updated": False,
                      "failed": [f"自动汇总异常：{type(exc).__name__}: {exc}"]}
            summary.atomic_write(summary.WORK / "m1next_completion_status.json",
                                 json.dumps(status, ensure_ascii=False, indent=2) + "\n")
            write_phase("failed", error=status["failed"][0])
        finally:
            summary.atomic_write(summary.WORK / "final_m1next_summary.exit", f"{exit_code}\n")
            summary.atomic_write(summary.WORK / "final_m1next_summary.done", summary.now_cst() + "\n")
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
