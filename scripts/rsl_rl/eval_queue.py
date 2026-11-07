"""轻量串行评测队列：等待时不启动 Isaac Sim、不占显存；结果写盘后再跑下一项。"""

import argparse
import datetime
import json
import os
import subprocess
import time
from pathlib import Path


def result_complete(job):
    """多策略结果会逐条写盘，只有必需策略全部出现才算保存完成。"""
    try:
        result = json.loads(Path(job["output"]).read_text())
        return isinstance(result, dict) and bool(result) and all(
            isinstance(result.get(key), dict) and bool(result[key]) for key in job.get("required_keys", [])
        )
    except (ValueError, OSError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--poll", type=float, default=30)
    args = parser.parse_args()
    jobs = json.loads(args.manifest.read_text())
    work = args.manifest.parent
    failed = set()
    while True:
        pending = []
        for job in jobs:
            if result_complete(job):
                continue
            if job["name"] not in failed:
                pending.append(job)
        if not pending:
            now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
            status = {"time": now.isoformat(), "failed": sorted(failed)}
            args.manifest.with_suffix(".done.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
            return bool(failed)
        progressed = False
        for job in pending:
            checkpoint = Path(job["checkpoint"])
            if not checkpoint.exists() or time.time() - checkpoint.stat().st_mtime < 30:
                continue
            tag = job["name"].replace("/", "_").replace("@", "_")
            print(datetime.datetime.now().isoformat(timespec="seconds"), "开始", job["name"], flush=True)
            with (work / (tag + ".log")).open("w") as log:
                try:
                    process = subprocess.Popen(
                        job["command"],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env={
                            **os.environ,
                            "OMNI_KIT_ACCEPT_EULA": "YES",
                            "OMP_NUM_THREADS": "4",
                            "MKL_NUM_THREADS": "4",
                        },
                    )
                    deadline = time.monotonic() + 3600
                    saved_at = None
                    forced_cleanup = False
                    while process.poll() is None:
                        if result_complete(job):
                            if saved_at is None:
                                saved_at = time.monotonic()
                        else:
                            saved_at = None
                        if saved_at is not None and time.monotonic() - saved_at > 30:
                            # 只清理本队列启动、结果已完整保存的评测子进程。
                            print("结果已保存，清理关闭阶段卡住的评测", job["name"], flush=True)
                            process.terminate()
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
                            forced_cleanup = True
                            break
                        if time.monotonic() > deadline:
                            process.kill()
                            process.wait()
                            raise RuntimeError("评测超过 1 小时")
                        time.sleep(2)
                    if not result_complete(job):
                        raise ValueError("结果缺失、不完整或缺少必需策略")
                    if process.returncode and not forced_cleanup:
                        raise RuntimeError(f"exit={process.returncode}")
                except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    failed.add(job["name"])
                    print("失败", job["name"], repr(exc), flush=True)
            print(datetime.datetime.now().isoformat(timespec="seconds"), "结束", job["name"], flush=True)
            progressed = True
            break
        if not progressed:
            time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
