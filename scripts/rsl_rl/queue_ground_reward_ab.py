"""S0起步角速度奖励单变量A/B：先预检，再同起点等预算训练、考试与自动记录。"""

import argparse
import fcntl
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from ground_command_gate import exam_passes
from ground_command_run import atomic_json, engine_errors, source_hashes

ROOT = Path(__file__).resolve().parents[2]
PRIOR_STATE = ROOT.parent / "results/queues/ground_revised_20261107_r2/state.json"
UPDATES = 75  # 前25轮等量Critic预热，随后50轮Actor更新。
SMOKE_STEPS = 256 * 24 * 2
STEPS_PER_ARM = 32768 * 24 * UPDATES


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
    args = parser.parse_args()
    out = args.out.resolve()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not PRIOR_STATE.is_file():
        raise FileNotFoundError(PRIOR_STATE)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "state.json").exists():
        raise RuntimeError("对照目录已有状态；禁止覆盖或静默续跑")
    lock = (ROOT.parent / "tmp/ground_revised_training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = json.loads(PRIOR_STATE.read_text())
    if prior.get("phase") != "no_curriculum_progress_stop" or prior.get("completed_blocks") != 8:
        raise RuntimeError("旧队列尚未按预期结束，不启动对照")
    if shutil.disk_usage(out).free < 8 * 1024**3:
        raise RuntimeError("可用磁盘不足8GiB")
    hashes = source_hashes()
    state = {
        "phase": "initialized", "scope": "S0_reward_single_variable_AB_only", "formal_training_ready": False,
        "source_sha256": hashes, "source_checkpoint": str(checkpoint),
        "old_queue_state": str(PRIOR_STATE), "old_queue_environment_steps": prior["environment_steps_this_queue"],
        "old_diagnostic_environment_steps": prior["prior_diagnostic_environment_steps"],
        "max_new_environment_steps": SMOKE_STEPS + 2 * STEPS_PER_ARM,
        "environment_steps_this_queue": 0, "reserved_environment_steps": 0,
        "updates_per_arm": UPDATES, "critic_warmup_per_arm": 25, "results": {},
        "safe_checkpoint": None,
    }

    def update(phase, **details):
        state.update(phase=phase, time_cst=datetime.now().astimezone().isoformat(), **details)
        atomic_json(out / "state.json", state)
        with (out / "events.jsonl").open("a") as file:
            file.write(json.dumps({"time_cst": state["time_cst"], "phase": phase, **details}, ensure_ascii=False) + "\n")
        latest = state.get("latest_metrics") or {}
        score = f"；最近主考试{latest['success_rate']:.2%}" if "success_rate" in latest else ""
        summary = (f"**S0起步奖励对照（{state['time_cst']}）：** {phase}；"
                   f"本轮PPO步数{state['environment_steps_this_queue']:,}/{state['max_new_environment_steps']:,}"
                   f"{score}；状态及考试：{out}。旧队列另计，S0未验收前不启动S1。")
        (out / "progress.md").write_text(summary + "\n")
        start, end = "<!-- GROUND_REWARD_AB_START -->", "<!-- GROUND_REWARD_AB_END -->"
        section = start + "\n" + summary + "\n" + end
        for name in ("11-工作交接.md", "17-Codex接手说明.md", "26-S0修订与持续课程笔记.md"):
            path = ROOT / "doc" / name
            content = path.read_text()
            if start in content:
                content = content[:content.index(start)] + section + content[content.index(end) + len(end):]
            else:
                content = section + "\n\n" + content
            temp = path.with_suffix(".md.tmp")
            temp.write_text(content)
            temp.replace(path)
        print(summary, flush=True)

    def verify_source_and_resources():
        if source_hashes() != hashes:
            raise RuntimeError("对照期间源码发生变化，拒绝接续")
        if shutil.disk_usage(out).free < 8 * 1024**3:
            raise RuntimeError("可用磁盘不足8GiB")

    def train(label, num_envs, updates, warmup, weight):
        verify_source_and_resources()
        expected = num_envs * 24 * updates
        if state["environment_steps_this_queue"] + expected > state["max_new_environment_steps"]:
            raise RuntimeError("下一次训练将超出新增步数预算")
        name = f"ground_s0_reward_{label}_{out.name}"
        completion = out / f"{label}_completion.json"
        if completion.exists():
            raise RuntimeError(f"训练hook已存在：{completion}")
        version = "start_margin_v1" if weight else "dense_v1"
        command = ["bl-train", name, "--task", "BadmintonLab-Ground-Command-v2",
                   "--num_envs", str(num_envs), "--cpu_threads", "4", "--seed", "2391",
                   "--max_iterations", str(updates), "--ground_completion_file", str(completion),
                   "--resume", "--checkpoint", str(checkpoint), "--critic_warmup", str(warmup),
                   f"agent.algorithm.num_mini_batches={64 if num_envs == 32768 else 4}",
                   f"agent.save_interval={25 if num_envs == 32768 else 1}",
                   "env.ground_stage=0", "env.initial_pose_scale=1.0",
                   "env.initial_yaw_range=0.2617993877991494", "env.action_std_max=0.15",
                   f"env.s0_start_angular_weight={weight:.2f}", f"env.hold_reward_version={version}",
                   "agent.algorithm.entropy_coef=0.0"]
        atomic_json(out / f"{label}_command.json", {"argv": command, "expected_environment_steps": expected,
                                                  "source_checkpoint": str(checkpoint)})
        state["reserved_environment_steps"] = expected
        update(f"training_{label}", active_run=name)
        subprocess.run(command, cwd=ROOT, check=True)
        deadline = time.monotonic() + 90 * 60
        while not completion.exists():
            if time.monotonic() > deadline:
                raise RuntimeError(f"等待{label}训练hook超时；保留进程，禁止重发")
            time.sleep(5)
        data = json.loads(completion.read_text())
        actual = data.get("environment_steps_this_process")
        if isinstance(actual, int):
            state["environment_steps_this_queue"] += actual
            state["reserved_environment_steps"] = max(0, expected - actual)
        if (data.get("state") != "completed" or actual != expected
                or data.get("completed_updates_this_process") != updates
                or data.get("source_sha256") != hashes or data.get("hold_reward_version") != version
                or not data.get("checkpoint") or not Path(data["checkpoint"]).is_file()):
            raise RuntimeError(f"{label}训练结束证据不完整：{completion}")
        wait_until = time.monotonic() + 120
        while process_alive(data["training_pid"], data["process_start_ticks"]):
            if time.monotonic() > wait_until:
                raise RuntimeError(f"{label}训练hook已写但PID仍存活")
            time.sleep(2)
        logs = list((ROOT.parent / "logs").glob(f"train-{name}-*.log"))
        if len(logs) != 1 or engine_errors(logs[0].read_text(errors="replace")):
            raise RuntimeError(f"{label}训练日志缺失或含引擎错误")
        state["reserved_environment_steps"] = 0
        verify_source_and_resources()
        update(f"trained_{label}", latest_checkpoint=data["checkpoint"])
        return data

    def exam(label, checkpoint_path, seed, long_hold=False):
        verify_source_and_resources()
        path = out / f"{label}.json"
        command = [sys.executable, "-u", "scripts/rsl_rl/check_ground_command.py", "--headless",
                   "--out", str(path), "--checkpoint", str(checkpoint_path), "--num_envs", "2048",
                   "--seed", str(seed), "--stage", "0", "--pose_scale", "1.0",
                   "--yaw_range", "0.2617993877991494", "--distance", ".25", ".5", "--short_mix", "0"]
        if long_hold:
            command += ["--hold_time", "20", "20", "--steps", "1010"]
        with path.with_suffix(".log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        data = json.loads(path.read_text()) if path.exists() else {}
        if (result.returncode or not data.get("checks", {}).get("function_checks_passed")
                or data.get("source_sha256") != hashes or data.get("metrics", {}).get("trials") != 2048
                or engine_errors(path.with_suffix(".log").read_text(errors="replace"))):
            raise RuntimeError(f"评测无效：{path}")
        return {"path": str(path), "passes": exam_passes(data), "metrics": data["metrics"]}

    try:
        update("preflight")
        smoke = train("smoke", 256, 2, 0, .25)
        state["smoke_checkpoint_quarantined"] = smoke["checkpoint"]
        for label, weight in (("control", 0.), ("start_margin", .25)):
            trained = train(label, 32768, UPDATES, 25, weight)
            candidate = {"checkpoint": trained["checkpoint"], "reward_weight": weight, "exams": {}}
            state["results"][label] = candidate
            for exam_name, seed in (("primary_s4173", 4173), ("independent_s4271", 4271)):
                update(f"evaluating_{label}_{exam_name}", latest_checkpoint=trained["checkpoint"])
                candidate["exams"][exam_name] = exam(f"{label}_{exam_name}", trained["checkpoint"], seed)
                update(f"exam_recorded_{label}_{exam_name}",
                       latest_metrics=candidate["exams"][exam_name]["metrics"])
            if all(candidate["exams"][key]["passes"] for key in ("primary_s4173", "independent_s4271")):
                update(f"evaluating_{label}_hold20s")
                candidate["exams"]["hold20s_s4373"] = exam(f"{label}_hold20s_s4373",
                                                             trained["checkpoint"], 4373, long_hold=True)
                if candidate["exams"]["hold20s_s4373"]["passes"]:
                    state["safe_checkpoint"] = trained["checkpoint"]
                update(f"exam_recorded_{label}_hold20s", latest_metrics=candidate["exams"]["hold20s_s4373"]["metrics"])
        update("ab_complete_S0_safe" if state["safe_checkpoint"] else "ab_complete_no_S0_pass")
    except BaseException as error:
        update("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
