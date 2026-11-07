"""有预算的持续指令训练：每个等样本块考试，复核达标后升级，自动汇总与恢复。

训练用bl-train/tmux，等待退出事件，不需要交互模型轮询。只管理本队列启动的任务。
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import selectors
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from strike_queue_policy import allocate_seed, select_checkpoint
from strike_resources import resource_config

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/strike_curriculum.py"
spec = importlib.util.spec_from_file_location("strike_curriculum", MODULE)
curriculum = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curriculum)
START = ROOT / "logs/rsl_rl/badmintonlab_footwork/2026-11-05_21-58-59_fw_m1b_seq/model_11499.pt"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, default=Path("/personal_fast_storage/badminton/results/queues/strike_20261106"))
parser.add_argument("--max_hours", type=float, default=48)
parser.add_argument("--max_batches", type=int, default=48)
parser.add_argument("--iterations", type=int, default=500)
parser.add_argument("--num_envs", type=int, default=16384)
parser.add_argument("--run_prefix", default="strike")
parser.add_argument("--smoke_checkpoint", type=Path, required=True)
args = parser.parse_args()
CST = dt.timezone(dt.timedelta(hours=8))


def now():
    return dt.datetime.now(CST).isoformat(timespec="seconds")


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def marker(path, name, content):
    text = path.read_text() if path.exists() else ""
    start, end = f"<!-- {name}_START -->", f"<!-- {name}_END -->"
    block = f"{start}\n{content.rstrip()}\n{end}\n"
    if start in text and end in text:
        i, j = text.index(start), text.index(end) + len(end)
        text = text[:i] + block.rstrip() + text[j:]
    else:
        text = block + "\n" + text
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def persist(state, phase, **info):
    state.update(phase=phase, time=now(), **info)
    atomic(args.work / "status.json", state)
    brief = (
        f"**指令击球队列（{now()}）：** 阶段 `{phase}`，课程 {state['stage']}"
        f"（{curriculum.course_spec(state['stage'], state.get('direction_step', -1))['name']}），"
        f"本队列已完成 {len(state['history'])} 个训练块。"
        f"状态与日志：`{args.work}`。本轮最多 {args.max_hours:g} 小时／{args.max_batches} 个训练块；"
        "时间上限从原始开训时刻计算；旧队列记录独立保留。"
        "方向小课通过后仍须通过原第3级完整考题，当前不代表已具备比赛回球能力。"
    )
    for doc in ("11-工作交接.md", "17-Codex接手说明.md"):
        marker(ROOT / "doc" / doc, "STRIKE_QUEUE", brief)
    lines = [
        brief,
        "",
        "|块|课程|种子|环境/轮数|当前成功|独立复核|旧任务成功|摔倒|通过|",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in state["history"]:
        m = row["metrics"]
        confirm = row.get("confirmation")
        confirmation = f"{confirm['task_success_rate']:.1%}" if confirm else "未触发"
        lines.append(
            f"|{row['batch']}|{row.get('course_name', row['stage'])}|{row['seed']}|"
            f"{row.get('resources', {}).get('num_envs', 16384)}×{row.get('resources', {}).get('iterations', 500)}|"
            f"{m['task_success_rate']:.1%}|{confirmation}|"
            f"{m['old_success_rate']:.1%}|{m['fall_rate']:.2%}|{row['promoted']}|"
        )
    lines += [
        "",
        "首触球的时间、方向、力度误差保存在每轮 JSON；原始逐试次记录在相邻 `.pt`。",
        "失败与未完成保留分母；旧任务是本轮指令接口下的站立/到位测试，不能冒充旧189维完整考题。",
    ]
    (args.work / "report.md").write_text("\n".join(lines) + "\n")
    marker(ROOT / "doc/19-指令击球持续训练.md", "STRIKE_RESULTS", "\n".join(lines))
    print(f"[strike queue] {phase}: {info}", flush=True)


def logged(command, log_name):
    path = args.work / log_name
    with path.open("w") as output:
        result = subprocess.run(command, cwd=ROOT, env=os.environ, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"子任务退出{result.returncode}：{path}")
    return path


def evaluate(checkpoint, stage, name, seed=173, validate=False, direction_step=-1):
    output = args.work / f"{name}.json"
    command = [
        sys.executable,
        "-u",
        "scripts/rsl_rl/check_strike.py",
        str(checkpoint),
        "--headless",
        "--stage",
        str(stage),
        "--direction_step",
        str(direction_step),
        "--seed",
        str(seed),
        "--num_envs",
        "768",
        "--out",
        str(output),
    ]
    if validate:
        command += ["--validate"]
    logged(command, name + ".log")
    result = json.loads(output.read_text())
    if result["metrics"]["trials"] != 768 or not all(result["checks"].values()):
        raise RuntimeError(f"考题产物不完整：{output}")
    return result["metrics"]


def wait_log(log_path):
    # tail -F 负责文件追加事件；超时仅检查本训练进程是否仍存在，避免孤儿等待。
    tail = subprocess.Popen(
        ["tail", "-n", "+1", "-F", str(log_path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    selector = selectors.DefaultSelector()
    selector.register(tail.stdout, selectors.EVENT_READ)
    pending = b""
    last_activity = time.monotonic()
    try:
        while True:
            ready = selector.select(timeout=30)
            if not ready:
                if time.monotonic() - last_activity > 1800:
                    raise RuntimeError(f"训练日志30分钟无输出：{log_path}；保留原进程供检查")
                continue
            data = os.read(tail.stdout.fileno(), 65536)
            if not data:
                raise RuntimeError(f"训练日志等待器意外退出：{log_path}")
            last_activity = time.monotonic()
            pending += data
            lines = pending.split(b"\n")
            pending = lines.pop()
            for line in lines:
                match = re.search(r"训练进程退出 exit=(\d+)", line.decode("utf-8", errors="replace"))
                if match:
                    return int(match.group(1))
    finally:
        selector.close()
        tail.terminate()
        tail.wait(timeout=10)


def finish_training(state):
    current = state["active_training"]
    code = wait_log(current["log"])
    if code:
        raise RuntimeError(f"训练异常退出{code}：{current['log']}")
    text = Path(current["log"]).read_text(errors="replace")
    runs = re.findall(r"Logging experiment in: (.+)", text)
    if not runs or "Traceback (most recent call last)" in text:
        raise RuntimeError(f"训练日志核验失败：{current['log']}")
    run = Path(runs[-1].strip())
    checkpoints = sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if not checkpoints:
        raise RuntimeError(f"缺少训练存档：{run}")
    steps = re.findall(r"Total timesteps:\s+(\d+)", text)
    expected = current.get("resources", {}).get("environment_steps", args.num_envs * 24 * args.iterations)
    if not steps or int(steps[-1]) < expected:
        raise RuntimeError(f"实际环境步少于预算：{current['log']}")
    return checkpoints[-1]


def start_training(state, batch, attempt):
    stage = state["stage"]
    direction_step = state.get("direction_step", -1)
    seed = allocate_seed(state)
    suffix = f"d{direction_step}" if direction_step >= 0 else ""
    name = f"{args.run_prefix}_b{batch:02d}_l{stage}{suffix}_s{seed}_a{attempt}"
    resources = resource_config(args.work, args.num_envs, args.iterations)
    command = [
        "bl-train",
        name,
        "--task",
        "BadmintonLab-Strike-Command",
        "--num_envs",
        str(resources["num_envs"]),
        "--cpu_threads",
        str(resources["cpu_threads"]),
        "--seed",
        str(seed),
        "--max_iterations",
        str(resources["iterations"]),
        "--critic_warmup",
        str(resources["warmup"]) if state.get("stage_changed", True) else "0",
        "--freeze_actor_normalizer",
        f"env.stage={stage}",
        f"env.direction_step={direction_step}",
        f"agent.algorithm.num_mini_batches={resources['minibatches']}",
        "agent.save_interval=100",
    ]
    if state["checkpoint"] == str(START):
        command += ["--transfer_policy", str(START)]
    else:
        command += ["--resume", "--checkpoint", state["checkpoint"]]
    state.setdefault("launches", []).append(
        {
            "run_name": name,
            "batch": batch,
            "attempt": attempt,
            "seed": seed,
            "checkpoint": state["checkpoint"],
            "stage": stage,
            "direction_step": direction_step,
            "time": now(),
        }
    )
    persist(state, "launching")
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"bl-train启动失败：{result.stderr or result.stdout}")
    match = re.search(r"日志文件：(.+)", result.stdout)
    if not match:
        raise RuntimeError("bl-train未给出日志路径")
    state["active_training"] = {
        "log": match.group(1).strip(),
        "run_name": name,
        "batch": batch,
        "attempt": attempt,
        "seed": seed,
        "direction_step": direction_step,
        "resources": resources,
    }
    persist(state, "training")


def snapshot():
    dest = args.work / "code_snapshot"
    if dest.exists():
        return
    dest.mkdir()
    paths = list((ROOT / "scripts/rsl_rl").glob("*strike*.py"))
    paths += list(MODULE.parent.glob("strike*.py"))
    paths += [MODULE.parent / "player_cfg.py", ROOT / "scripts/rsl_rl/train.py"]
    manifest = {}
    for path in paths:
        rel = path.relative_to(ROOT)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest[str(rel)] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic(dest / "sha256.json", manifest)


def main():
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    os.environ["PYTHONUNBUFFERED"] = "1"
    with (args.work / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = args.work / "status.json"
        state = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else {
                "stage": 0,
                "direction_step": -1,
                "seed": 42,
                "checkpoint": str(START),
                "history": [],
                "started": now(),
                "stage_changed": True,
                "stage_batches": 0,
                "best_score": -1.0,
                "best_checkpoint": str(START),
            }
        )
        if state.get("phase") in ("complete", "superseded_by_direction_v2", "stopped_by_user"):
            return
        if state.get("phase") == "failed" and state.get("active_training"):
            state.pop("error", None)
            state.pop("traceback", None)
            persist(state, "recovering_active_training", note="恢复已存在训练的等待器；不重启当前训练")
        snapshot()
        try:
            if not state.get("validated"):
                persist(state, "validating")
                metrics = evaluate(
                    args.smoke_checkpoint.resolve(),
                    state["stage"],
                    "validation",
                    validate=True,
                    direction_step=state.get("direction_step", -1),
                )
                # 短测不要求学会；只把真实接口、有限性和重置核验作为正式训练前置条件。
                state["validated"] = True
                state["smoke_metrics"] = metrics
                persist(state, "validation_passed")
            while len(state["history"]) < args.max_batches:
                elapsed = (dt.datetime.now(CST) - dt.datetime.fromisoformat(state["started"])).total_seconds()
                if elapsed >= args.max_hours * 3600:
                    persist(state, "budget_exhausted", reason="到达持续训练时间预算；保留最佳存档")
                    return
                batch = len(state["history"]) + 1
                checkpoint = None
                for attempt in range(1, 3):
                    try:
                        if not state.get("active_training"):
                            start_training(state, batch, attempt)
                        checkpoint = finish_training(state)
                        break
                    except Exception as exc:
                        # 只在明确退出后重试；无输出超时不重复启动仍在运行的任务。
                        if "无输出" in str(exc):
                            raise
                        state.pop("active_training", None)
                        persist(state, "retrying", error=str(exc), attempt=attempt)
                        if attempt == 2:
                            raise
                state["pending_checkpoint"] = str(checkpoint)
                persist(state, "evaluating")
                direction_step = state.get("direction_step", -1)
                metrics = evaluate(checkpoint, state["stage"], f"batch_{batch:02d}", direction_step=direction_step)
                promoted = False
                confirmation = None
                if curriculum.passes(state["stage"], metrics, direction_step):
                    confirmation = evaluate(
                        checkpoint,
                        state["stage"],
                        f"batch_{batch:02d}_confirm",
                        seed=271,
                        direction_step=direction_step,
                    )
                    promoted = curriculum.passes(state["stage"], confirmation, direction_step)
                row = {
                    "batch": batch,
                    "stage": state["stage"],
                    "direction_step": direction_step,
                    "course_name": curriculum.course_spec(state["stage"], direction_step)["name"],
                    "seed": state["seed"],
                    "checkpoint": str(checkpoint),
                    "resources": state.get("active_training", {}).get("resources", {}),
                    "metrics": metrics,
                    "confirmation": confirmation,
                    "promoted": promoted,
                    "time": now(),
                }
                state["history"].append(row)
                row["selection"] = select_checkpoint(state, checkpoint, metrics)
                state["stage_batches"] += 1
                state["stage_changed"] = False
                state.pop("active_training", None)
                state.pop("pending_checkpoint", None)
                if promoted:
                    state["checkpoint"] = str(checkpoint)
                    if direction_step >= 0:
                        state.setdefault("direction_milestones", {})[str(direction_step)] = str(checkpoint)
                    else:
                        state.setdefault("milestones", {})[str(state["stage"])] = str(checkpoint)
                    if state["stage"] == len(curriculum.STAGES) - 1:
                        persist(state, "final_exam")
                        state["final_metrics"] = evaluate(checkpoint, state["stage"], "final_unseen_seed", seed=941)
                        if curriculum.passes(state["stage"], state["final_metrics"]):
                            persist(state, "complete", reason="全部课程和最终独立种子考题通过；仍需比赛验收")
                            return
                        promoted = False
                    else:
                        state["stage"], state["direction_step"] = curriculum.next_course(state["stage"], direction_step)
                        state["stage_changed"] = True
                        state["stage_batches"] = 0
                        state["best_score"] = -1.0
                        state["best_checkpoint"] = str(checkpoint)
                persist(state, "batch_complete")
            persist(state, "budget_exhausted", reason="到达训练块预算；未通过课程不会被强行解锁")
        except BaseException as exc:
            persist(state, "failed", error=str(exc), traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
