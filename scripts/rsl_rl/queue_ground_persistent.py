"""随机权重开始的持续保持S0→无重置S1后台队列；自动预检、考试、记账和文档hook。"""

import argparse
import fcntl
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from ground_command_physics_transition import budgeted_updates, continuation_state
from ground_command_run import atomic_json, engine_errors, source_hashes
from ground_persistent_gate import LESSONS, MAX_STEPS, SMOKE_STEPS, passes

ROOT = Path(__file__).resolve().parents[2]
INTERFACE = "persistent_hold_203_v1"


def alive(pid, ticks):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split()
        return fields[21] == str(ticks) and fields[2] != "Z"
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--after-queue", type=Path, help="等旧队列正式首块自然完成，再按原预算切换1ms物理续训。")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    directory_lock = (out / "queue.lock").open("a")
    fcntl.flock(directory_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "state.json").exists():
        raise RuntimeError("新队列目录已有状态，禁止覆盖/静默重启")
    hashes = source_hashes()
    inherited = {}
    started_at = datetime.now().astimezone()
    if args.after_queue:
        previous_dir = args.after_queue.resolve()
        started_at = datetime.fromisoformat(json.loads((previous_dir / "events.jsonl").read_text().splitlines()[0])["time"])
        pending = {"phase": "waiting_5ms_block_to_finish", "previous_queue": str(previous_dir),
                   "target_physics_dt_s": .001, "source_sha256": hashes,
                   "time_cst": datetime.now().astimezone().isoformat()}
        atomic_json(out / "transition.json", pending)
        completion_path = previous_dir / "b1_S0_default_completion.json"
        deadline = time.monotonic() + 90 * 60
        close_deadline = None
        while True:
            if source_hashes() != hashes:
                raise RuntimeError("迁移等待期间源码变化，禁止按新哈希静默接续")
            if time.monotonic() > deadline or (datetime.now().astimezone() - started_at).total_seconds() > 36 * 3600:
                raise RuntimeError("等待原首块结束超过时间预算；保留训练进程")
            if completion_path.exists():
                completion = json.loads(completion_path.read_text())
                previous = json.loads((previous_dir / "state.json").read_text())
                command = json.loads((previous_dir / "b1_S0_default_command.json").read_text())
                inherited = continuation_state(previous, completion, command)
                if not Path(inherited["initial_checkpoint"]).is_file():
                    raise RuntimeError("原首块结束存档不存在")
                if engine_errors(Path(completion["engine_log_path"]).read_text(errors="replace")):
                    raise RuntimeError("原首块物理引擎日志有异常")
                if not alive(completion["training_pid"], completion["process_start_ticks"]):
                    break
                if close_deadline is None:
                    close_deadline = time.monotonic() + 120
                if time.monotonic() > close_deadline:
                    raise RuntimeError("原首块已存档但进程未正常退出；保留进程，不重复开训")
            time.sleep(5)
        inherited["physics_transition"]["previous_queue"] = str(previous_dir)
        pending.update(phase="5ms_block_finished", checkpoint=completion["checkpoint"])
        atomic_json(out / "transition.json", pending)
    lock = (ROOT.parent / "tmp/ground_revised_training.lock").open("a")
    lock_deadline = time.monotonic() + 60
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if not args.after_queue or time.monotonic() > lock_deadline:
                raise RuntimeError("训练队列锁未释放，拒绝并发启动") from None
            time.sleep(2)
    start = time.monotonic() - (datetime.now().astimezone() - started_at).total_seconds()
    state = {"phase": "initialized", "scope": "scratch_persistent_S0_S1_only", "formal_training_ready": False,
             "lineage": "random_initialization_no_legacy_weights", "initial_checkpoint": None,
             "policy_interface": INTERFACE, "source_sha256": hashes, "environment_steps_this_queue": 0,
             "reserved_environment_steps": 0, "max_new_environment_steps": MAX_STEPS,
             "wall_seconds_cap": 36 * 3600, "completed_blocks": 0, "lesson_index": 0,
             "lesson_counts": [0] * len(LESSONS), "results": [], "safe_S0_checkpoint": None,
             "prior_steps_separate": {"diagnostic": 411305472, "revised": 1573060608, "reward_AB": 117977088}}
    state.update(inherited, wall_started_at=started_at.isoformat(),
                 physics={"physics_dt_s": .001, "control_dt_s": .02, "decimation": 20,
                          "actuator_delay_s": [.01, .04], "upstream_commit": "a5e0780"})

    def update(phase, **details):
        state.update(phase=phase, time_cst=datetime.now().astimezone().isoformat(), **details)
        atomic_json(out / "state.json", state)
        with (out / "events.jsonl").open("a") as file:
            file.write(json.dumps({"time": state["time_cst"], "phase": phase, **details}, ensure_ascii=False) + "\n")
        latest = state.get("latest_metrics", {})
        score = f"；最近考试{latest['success_rate']:.2%}" if "success_rate" in latest else ""
        line = (f"**持续保持从零重训（{state['time_cst']}）：** {phase}；小课{state.get('lesson', '预检')}；"
                f"已完成{state['completed_blocks']}/24块；新增PPO步数{state['environment_steps_this_queue']:,}/"
                f"{MAX_STEPS:,}{score}。谱系起点为随机权重，当前物理1ms/控制50Hz；迁移继承原预算；"
                f"状态/考试：{out}。仅实现S0/S1。")
        (out / "progress.md").write_text(line + "\n")
        begin, end = "<!-- PERSISTENT_GROUND_START -->", "<!-- PERSISTENT_GROUND_END -->"
        section = begin + "\n" + line + "\n" + end
        for name in ("11-工作交接.md", "17-Codex接手说明.md", "27-默认站稳与持续任务课程修订.md", "28-持续保持从零训练执行记录.md"):
            path = ROOT / "doc" / name
            content = path.read_text()
            if begin in content:
                content = content[:content.index(begin)] + section + content[content.index(end) + len(end):]
            else:
                content = section + "\n\n" + content
            temp = path.with_suffix(".md.tmp")
            temp.write_text(content)
            temp.replace(path)
        print(line, flush=True)

    def verify():
        if source_hashes() != hashes:
            raise RuntimeError("源码变化，不继续发新任务")
        if shutil.disk_usage(out).free < 8 * 1024**3:
            raise RuntimeError("磁盘不足8GiB")
        if time.monotonic() - start > state["wall_seconds_cap"]:
            raise RuntimeError("新队列36小时预算用尽")

    def exam(label, checkpoint, lesson, seed, hold=None, functional=False):
        verify()
        path = out / (label + ".json")
        window = hold or lesson["exam"]
        command = [sys.executable, "-u", "scripts/rsl_rl/check_ground_persistent.py", "--headless",
                   "--out", str(path), "--num_envs", "64" if functional else "1024", "--seed", str(seed),
                   "--stage", str(lesson["stage"]), "--pose", str(lesson["pose"]), "--yaw", str(lesson["yaw"]),
                   "--hold", *map(str, window), "--distance", *map(str, lesson.get("distance", (.25, .5)))]
        if checkpoint:
            command += ["--checkpoint", checkpoint]
        if functional:
            command += ["--functional"]
        update("evaluating_" + label)
        if functional and path.exists():
            # 可在旧块运行时提前做小规模验证；复用必须有真实退出码和相同源码哈希。
            code = int(path.with_suffix(".exit_code").read_text())
        else:
            with path.with_suffix(".log").open("w") as log:
                code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=2400).returncode
        data = json.loads(path.read_text()) if path.exists() else {}
        if (code or not data.get("checks", {}).get("function_checks_passed")
                or data.get("source_sha256") != hashes
                or data.get("physics", {}).get("physics_dt_s") != .001
                or data.get("physics", {}).get("control_dt_s") != .02
                or engine_errors(path.with_suffix(".log").read_text(errors="replace"))):
            raise RuntimeError(f"考试/功能验证无效：{path}")
        if functional:
            if (not data.get("functional_only") or data.get("seed") != seed or data.get("stage") != lesson["stage"]
                    or data.get("metrics", {}).get("trials") != 64
                    or data.get("exam_config") != {"hold": list(window), "pose": lesson["pose"], "yaw": lesson["yaw"]}):
                raise RuntimeError("功能预检考题不匹配，拒绝复用")
            required = ("official_1ms_physics_50hz_control_and_delay",
                        "new_command_no_body_or_history_reset", "missing_packet_continues_active_task",
                        "sampling_timeout_true_terminal_observation", "hold_has_no_horizon_or_age_input",
                        "hold_reward_independent_of_window_length")
            if not all(data["checks"].get(key) for key in required):
                raise RuntimeError("真实功能检查缺少必要证据")
        update("exam_recorded_" + label, latest_metrics=data["metrics"])
        return data, str(path)

    def train(label, lesson, checkpoint=None, smoke=False, entering_move=False, physics_changed=False):
        verify()
        count, iterations = (256, 4) if smoke else (32768, budgeted_updates(state["environment_steps_this_queue"]))
        if not iterations:
            raise RuntimeError("原预算不足一次完整PPO更新")
        expected = count * 24 * iterations
        if state["environment_steps_this_queue"] + expected > MAX_STEPS:
            raise RuntimeError("下一块将超出新增样本预算")
        name = f"persistent_scratch_{label}_{out.name}"
        completion = out / (label + "_completion.json")
        command = ["bl-train", name, "--task", "BadmintonLab-Ground-Persistent-v3", "--num_envs", str(count),
                   "--cpu_threads", "4", "--seed", str(82042 + state["completed_blocks"] * 31 + int(smoke)),
                   "--max_iterations", str(iterations), "--ground_completion_file", str(completion),
                   "--critic_warmup", str(min(25, iterations)) if entering_move or physics_changed else "0",
                   f"agent.algorithm.num_mini_batches={4 if smoke else 64}",
                   f"agent.save_interval={1 if smoke else 50}", "agent.algorithm.entropy_coef=0.001",
                   f"env.ground_stage={lesson['stage']}", f"env.initial_pose_scale={lesson['pose']}",
                   f"env.initial_yaw_range={lesson['yaw']}",
                   "env.hold_window_weights=[" + ",".join(map(str, lesson["weights"])) + "]",
                   "env.ground_distance_range=[" + ",".join(map(str, lesson.get("distance", (.25, .5)))) + "]",
                   f"env.ground_distance_short_mix={.5 if lesson['name'] == 'S1_mixed' else 0.}"]
        if checkpoint:
            command += ["--resume", "--checkpoint", checkpoint]
        if checkpoint is None or entering_move:
            command += ["--ground_reset_action_std", ".08" if entering_move else ".06"]
        atomic_json(out / (label + "_command.json"), {"argv": command, "expected_steps": expected,
                                                     "resume_source": checkpoint})
        state["reserved_environment_steps"] = expected
        update("training_" + label, active_run=name)
        subprocess.run(command, cwd=ROOT, check=True)
        # 物理步数增至5倍，原90分钟等待上限相应放大，仍受原36小时总预算限制。
        deadline = min(time.monotonic() + 90 * 60 * 5, start + state["wall_seconds_cap"])
        while not completion.exists():
            logs = list((ROOT.parent / "logs").glob(f"train-{name}-*.log"))
            if len(logs) == 1 and "训练进程退出 exit=" in logs[0].read_text(errors="replace")[-4096:]:
                raise RuntimeError(f"训练已退出却没有完成hook：{name}")
            if time.monotonic() > deadline:
                raise RuntimeError("等待训练hook超时；保留现有进程，不重复发任务")
            time.sleep(5)
        data = json.loads(completion.read_text())
        actual = data.get("environment_steps_this_process")
        if isinstance(actual, int):
            state["environment_steps_this_queue"] += actual
            state["reserved_environment_steps"] = max(0, expected - actual)
        if (data.get("state") != "completed" or actual != expected
                or data.get("completed_updates_this_process") != iterations or data.get("source_sha256") != hashes
                or data.get("policy_interface") != INTERFACE or data.get("resume_source") != checkpoint
                or data.get("physics", {}).get("physics_dt_s") != .001
                or not data.get("checkpoint") or not Path(data["checkpoint"]).is_file()):
            raise RuntimeError("训练结束证据/步数/来源不匹配")
        exit_deadline = time.monotonic() + 120
        while alive(data["training_pid"], data["process_start_ticks"]):
            if time.monotonic() > exit_deadline:
                raise RuntimeError("训练hook已写但PID未退出")
            time.sleep(2)
        logs = list((ROOT.parent / "logs").glob(f"train-{name}-*.log"))
        if len(logs) != 1 or engine_errors(logs[0].read_text(errors="replace")):
            raise RuntimeError("训练引擎日志缺失/异常")
        state["reserved_environment_steps"] = 0
        update("trained_" + label, latest_checkpoint=data["checkpoint"])
        return data["checkpoint"]

    try:
        update("preflight")
        exam("functional", None, {**LESSONS[0], "stage": 1}, 7311, functional=True)
        smoke = train("smoke", LESSONS[0], smoke=True)
        state["smoke_checkpoint_quarantined"] = smoke
        update("preflight_passed", preflight_PPO_steps=SMOKE_STEPS)
        # 首次开训随机初始化；物理迁移只接已核验的正式首块，预检模型始终隔离。
        checkpoint = state["initial_checkpoint"]
        index = state["lesson_index"]
        for block in range(state["completed_blocks"] + 1, 25):
            verify()
            if not budgeted_updates(state["environment_steps_this_queue"]):
                update("new_budget_exhausted")
                return
            lesson = LESSONS[index]
            if state["lesson_counts"][index] >= lesson["cap"]:
                update("lesson_budget_exhausted", lesson=lesson["name"])
                return
            entering_move = lesson["stage"] == 1 and state["lesson_counts"][index] == 0 and index == 5
            state["lesson_counts"][index] += 1
            update("block_scheduled", lesson=lesson["name"], lesson_index=index)
            physics_changed = block == state.get("physics_transition", {}).get("first_continuation_block")
            checkpoint = train(f"b{block}_{lesson['name']}", lesson, checkpoint,
                               entering_move=entering_move, physics_changed=physics_changed)
            state["completed_blocks"] += 1
            main_exam, path = exam(f"b{block}_primary", checkpoint, lesson, 8173)
            record = {"block": block, "lesson": lesson["name"], "checkpoint": checkpoint,
                      "exams": {"primary": path}, "promoted": False}
            state["results"].append(record)
            if lesson["stage"]:
                retain, retain_path = exam(f"b{block}_S0_retention", checkpoint, LESSONS[4], 8373, hold=(20., 20.))
                record["exams"]["retention20"] = retain_path
                if not passes(retain):
                    update("S0_retention_failed_stop", rejected_checkpoint=checkpoint)
                    return
            candidate = passes(main_exam, lesson["stage"])
            if candidate and index >= 2:
                independent, independent_path = exam(f"b{block}_independent", checkpoint, lesson, 8271)
                record["exams"]["independent"] = independent_path
                candidate &= passes(independent, lesson["stage"])
            if candidate and index >= 4:
                # S0_long主/独立已经覆盖60秒两个seed；补足20秒两个seed与短题回归。
                windows = ((6., 8173), (20., 8173), (20., 8271))
                if lesson["stage"]:
                    windows += ((60., 8173), (60., 8271))
                for duration, seed in windows:
                    retained, retained_path = exam(f"b{block}_hold{int(duration)}_s{seed}", checkpoint,
                                                   LESSONS[4], seed, hold=(duration, duration))
                    record["exams"][f"hold{duration:g}_s{seed}"] = retained_path
                    candidate &= passes(retained)
                    if not candidate:
                        break
            if candidate:
                record["promoted"] = True
                if index == 4:
                    state["safe_S0_checkpoint"] = checkpoint
                index += 1
                update("lesson_passed", lesson_index=index)
                if index == len(LESSONS):
                    update("S0_S1_complete_S2_pending")
                    return
            else:
                update("continue_current_lesson")
        update("new_budget_exhausted")
    except BaseException as error:
        update("failed_stop", error=repr(error))
        raise


if __name__ == "__main__":
    main()
