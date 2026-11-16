"""S0c内部严格保持准备队列：零恢复事件，单候选，同账本，不能晋级safe。"""

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

import torch

from ground_command_run import atomic_json
from queue_s0c_recovery import (
    COST_MARGIN, NUM_ENVS, SPEC, WINDOWS, BudgetEnd, OperationPending, RecoveryQueue,
    ROOT, WORKSPACE, LAUNCHER, candidate_step_budget, check_reserve, fixed_exam_reserve, positive_seconds, resource_cost, sha256,
)

TARGET = "strict_hold_warmup_v1"
TASK = "BadmintonLab-Pipeline-v4-StrictHold"
UPDATES = 300
SEED = 45997
VIDEO_COUNT = 2
CHECKPOINT_WRITES = 15  # 5里程碑+最多10个父save_interval例行写盘，重复也保守预留。
SEEDS = SPEC.SEEDS
FORMAL_LABEL = "strict_hold_warmup_candidate"
TERMINAL_PHASES = ("strict_warmup_failed", "awaiting_s0c_launch_review", "budget_exhausted")


def strict_reserve(mode, count, window=20):
    if mode == "functional":
        return count * 800
    if mode in ("contact", "rewards"):
        return count * 132 * 50
    return count * (window + 12) * 50


def warmup_step_budget():
    parts = dict(training=NUM_ENVS * UPDATES * 24,
        strict_exams=sum(strict_reserve("exam", 192, window) for _ in SEEDS for window in SPEC.WINDOWS),
        old_exams=2*sum(fixed_exam_reserve(w) for w in (6., 6., 20., 60.)),
        videos=VIDEO_COUNT*strict_reserve("video", 1, 20),
        failure_fixture_replay=strict_reserve("exam", 1, 120))
    warmup_total = sum(parts.values())
    parts["subsequent_s0c_block"] = candidate_step_budget()["total"]
    return dict(parts, warmup_total=warmup_total, total=sum(parts.values()))


def validate_strict_exam(data, *, count=192, require_pass=False, fixture_ids=None):
    """原阈值重算；零事件，失败尾段保留，runtime成功不等于能力通过。"""
    rows = data.get("rows", [])
    window = data.get("window_s")
    if (data.get("runtime_passed") is not True or data.get("strict_hold_warmup") is not True
        or window not in SPEC.WINDOWS or len(rows) != count
        or {r.get("id") for r in rows} != set(range(count) if fixture_ids is None else fixture_ids)
        or data.get("curriculum_passed") is not False or data.get("safe_promotion_allowed") is not False):
        raise RuntimeError("严格保持考试缺少唯一首试次或准备课身份")
    for row in rows:
        if (row.get("unfinished") is not False or row.get("administrative_truncation") is not False
            or type(row.get("success")) is not bool or type(row.get("fall")) is not bool):
            raise RuntimeError("严格保持考试存在未完成/行政截断/无效终态")
        if (row.get("events") != [] or row.get("sent") is not False
            or any(row.get(name) != 0 for name in ("physical_ticks", "perturbation_count",
                "recovery_event_count", "recovery_reward"))):
            raise RuntimeError("准备课禁止伪造施扰或恢复事件")
        if row.get("hold_denominator") != window*50:
            raise RuntimeError("严格保持分母必须包含失败尾段，不得排除恢复区间")
        for name in ("hold_good_steps", "hold_steps", "max_nonrecovery_bad_ticks"):
            if type(row.get(name)) is not int or row[name] < 0:
                raise RuntimeError("严格保持缺少实际整数步计数")
        if not 0 <= row["hold_good_steps"] <= row["hold_steps"] <= window*50:
            raise RuntimeError("严格保持步数超出真实执行窗口")
        drift = row.get("max_nonrecovery_drift")
        if type(drift) not in (int, float) or not math.isfinite(drift) or drift < 0:
            raise RuntimeError("严格保持漂移无效")
        if row["success"]:
            start, elapsed = row.get("hold_start_tick"), row.get("elapsed_s")
            if (row.get("reason") != 0 or row["fall"] or row["hold_steps"] != window*50
                or type(start) is not int or start < 0 or type(elapsed) not in (int, float)
                or not math.isfinite(elapsed) or elapsed*50-start < window*50-1e-5):
                raise RuntimeError("严格保持成功未执行完整观察窗")
        elif row.get("reason") not in (1, 2, 3, 6):
            raise RuntimeError("严格保持失败缺少预注册确定原因")
    successes = sum(r["success"] for r in rows)
    rate = sum(r["hold_good_steps"] for r in rows)/(count*window*50)
    passed = (successes >= math.ceil(.99*count) and not any(r["fall"] for r in rows)
              and rate >= .99 and max(r["max_nonrecovery_bad_ticks"] for r in rows) <= 10
              and max(r["max_nonrecovery_drift"] for r in rows) <= .30)
    result = dict(trials=count, successes=successes, hold_good_rate=rate, passed=passed)
    if count == 192 and data.get("warmup_passed") is not passed:
        raise RuntimeError("严格保持报告通过标志与原始行重算不一致")
    if require_pass and not passed:
        raise RuntimeError("严格保持候选未通过原191/192及稳定质量门禁")
    return result


def strict_reward_gate(data, work):
    """奖励门禁使用独立物理信号和同初态同窗口配对的原始轨迹重算。"""
    from strict_hold_metrics import validate_rewards

    resource_cost(data)
    if data.get("mode") != "rewards" or data.get("strict_hold_warmup") is not True:
        raise RuntimeError("严格保持奖励诊断身份不符")
    return validate_rewards(data, work)


def warmup_cost(measurements):
    strict_keys = {f"strict_{seed}_{window}" for seed in SEEDS for window in SPEC.WINDOWS}
    old_keys = {"old_0_6", "old_1_6", "old_1_20", "old_1_60"}
    if set(measurements) != strict_keys | old_keys | {"rewards", "video", "smoke", "profile", "checkpoint_io"}:
        raise RuntimeError("准备课完整成本实测项目不全")
    for key, item in measurements.items():
        positive_seconds(item.get("wall_s"), key)
    strict_times = []
    for key in strict_keys:
        item = measurements[key]
        report = item["report"]
        resource_cost(report)
        validate_strict_exam(report)
        used = report.get("environment_steps")
        if type(used) is not int or used <= 0:
            raise RuntimeError("准备课192题成本缺少真实步数")
        strict_times.append(item["wall_s"]*max(1., strict_reserve("exam", 192, report["window_s"])/used))
    old_times = []
    for key in old_keys:
        _, lesson, window = key.split("_")
        item = measurements[key]
        report = item["report"]
        if report.get("lesson") != int(lesson) or len(report.get("rows", [])) != 720:
            raise RuntimeError("准备课旧回归成本必须同规模720题")
        used = positive_seconds(report.get("environment_steps"), "旧课步数")
        old_times.append(item["wall_s"]*max(1., fixed_exam_reserve(float(window))/used))
    smoke, profile = measurements["smoke"]["report"], measurements["profile"]["report"]
    for report, count, updates in ((smoke, 512, 32), (profile, NUM_ENVS, 8)):
        if (report.get("state") != "completed" or report.get("completed_updates_this_process") != updates
            or report.get("environment_steps_this_process") != count*24*updates
            or report.get("recovery_report", {}).get("strict_hold_warmup") is not True):
            raise RuntimeError("准备课真实smoke/profile身份或更新不符")
    memory = measurements["profile"].get("resources", {})
    for key in ("peak_gpu_process_memory_bytes", "peak_rss_bytes", "sample_count"):
        positive_seconds(memory.get(key), key)
    if memory.get("training_pid") != profile.get("training_pid") or memory.get("errors"):
        raise RuntimeError("准备课profile资源不是实际训练PID")
    resource_cost(measurements["rewards"]["report"])
    resource_cost(measurements["video"]["report"], video=True)
    if not measurements["video"]["report"].get("video_sha256"):
        raise RuntimeError("准备课录像成本缺少实际产物")
    training = positive_seconds(profile.get("elapsed_seconds"), "16k训练")
    io = measurements["checkpoint_io"]["report"]
    positive_seconds(io.get("write_fsync_s"), "checkpoint写盘")
    positive_seconds(io.get("read_hash_s"), "checkpoint回读")
    size = io.get("checkpoint_bytes")
    if type(size) is not int or size <= 0:
        raise RuntimeError("准备课checkpoint大小缺失")
    parts = dict(training_seconds=max(0., measurements["profile"]["wall_s"]-training)+training*UPDATES/8,
        strict_exam_seconds=sum(strict_times), old_exam_seconds=2*sum(old_times),
        video_seconds=VIDEO_COUNT*measurements["video"]["wall_s"],
        failure_fixture_replay_seconds=max(strict_times),
        checkpoint_io_seconds=CHECKPOINT_WRITES*measurements["checkpoint_io"]["wall_s"])
    subtotal = sum(parts.values())
    return dict(parts, measured_subtotal_s=subtotal, margin=COST_MARGIN,
        block_wall_reserve_s=math.ceil(subtotal*COST_MARGIN),
        video_disk_reserve_bytes=128*1024**2, checkpoint_disk_reserve_bytes=CHECKPOINT_WRITES*size,
        training_projection="measured_16384x8_times_300_over_8_plus_one_startup",
        training_profile_environment_steps_per_second=NUM_ENVS*8*24/training,
        training_profile_resources=memory, video_count=VIDEO_COUNT,
        checkpoint_writes=CHECKPOINT_WRITES, failure_replay_count=1)


def future_s0c_cost(measurements):
    """后续完整S0c块必须有同源四场960、八场720、十一视频的实测。"""
    exam_keys = {f"recovery_{seed}_{window}" for seed in SEEDS for window in SPEC.WINDOWS}
    old_keys = {f"old_{seed}_{lesson}_{window}" for seed in (71111, 72011)
                for lesson, window in ((0, 6), (1, 6), (1, 20), (1, 60))}
    video_keys = {f"video_{i}" for i in range(11)}
    required = exam_keys | old_keys | video_keys | {"smoke", "profile", "checkpoint_io"}
    if set(measurements) != required:
        raise RuntimeError("后续S0c完整块缺同源四场960/八场720/十一视频实际成本")
    for key, item in measurements.items():
        positive_seconds(item.get("wall_s"), key)
    exams, old = [], []
    for key in sorted(exam_keys):
        _, seed, window = key.split("_")
        item, window = measurements[key], int(window)
        data = item["report"]
        resource_cost(data)
        if (data.get("mode") != "exam" or len(data.get("rows", [])) != 960
            or data.get("window_s") != window or data.get("seed") != int(seed)
            or data.get("strict_hold_warmup") is True or data.get("no_push") is True):
            raise RuntimeError("后续S0c成本必须是真实受扰960题，不能用192/无扰动准备课代替")
        used = positive_seconds(data.get("environment_steps"), "后续S0c实际步数")
        exams.append(item["wall_s"]*max(1., check_reserve("exam", 960, window)/used))
    for key in sorted(old_keys):
        _, seed, lesson, window = key.split("_")
        item, lesson, window = measurements[key], int(lesson), int(window)
        data = item["report"]
        if (len(data.get("rows", [])) != 720 or data.get("lesson") != lesson
            or data.get("seed") != int(seed) or data.get("window_s", data.get("hold_s")) != window):
            raise RuntimeError("后续S0c旧课成本身份不符或不是实际720题")
        used = positive_seconds(data.get("environment_steps"), "后续旧课实际步数")
        old.append(item["wall_s"]*max(1., fixed_exam_reserve(float(window))/used))
    for key in video_keys:
        report = measurements[key]["report"]
        resource_cost(report, video=True)
        if not report.get("video_sha256") or report.get("strict_hold_warmup") is True:
            raise RuntimeError("后续S0c十一视频缺实际编码/产物或任务不符")
    for key, count, updates in (("smoke", 512, 32), ("profile", NUM_ENVS, 8)):
        data = measurements[key]["report"]
        if (data.get("state") != "completed" or data.get("completed_updates_this_process") != updates
            or data.get("environment_steps_this_process") != count*24*updates
            or data.get("recovery_report", {}).get("strict_hold_warmup") is True
            or not data.get("actor_changed_since_start")):
            raise RuntimeError("后续S0c训练成本缺实际恢复任务smoke/profile")
    profile = measurements["profile"]
    memory = profile.get("resources", {})
    for key in ("peak_gpu_process_memory_bytes", "peak_rss_bytes", "sample_count"):
        positive_seconds(memory.get(key), key)
    if memory.get("training_pid") != profile["report"].get("training_pid") or memory.get("errors"):
        raise RuntimeError("后续S0c profile实际PID资源证据缺失")
    elapsed = positive_seconds(profile["report"].get("elapsed_seconds"), "后续S0c训练")
    io = measurements["checkpoint_io"]["report"]
    positive_seconds(io.get("write_fsync_s"), "后续checkpoint写盘")
    positive_seconds(io.get("read_hash_s"), "后续checkpoint回读")
    size = io.get("checkpoint_bytes")
    if type(size) is not int or size <= 0:
        raise RuntimeError("后续checkpoint大小无效")
    parts = dict(training_seconds=max(0., profile["wall_s"]-elapsed)+elapsed*95/8,
        recovery_exam_seconds=sum(exams), old_exam_seconds=sum(old),
        video_seconds=sum(measurements[key]["wall_s"] for key in video_keys),
        failure_fixture_replay_seconds=max(exams),
        checkpoint_io_seconds=7*measurements["checkpoint_io"]["wall_s"])
    return dict(parts, measured_subtotal_s=sum(parts.values()), margin=COST_MARGIN,
        block_wall_reserve_s=math.ceil(sum(parts.values())*COST_MARGIN),
        video_disk_reserve_bytes=512*1024**2, checkpoint_disk_reserve_bytes=7*size,
        environment_step_reserve=candidate_step_budget()["total"],
        executed=False, evidence="same_source_actual_4x960_8x720_11videos_recovery_smoke_profile_io")


class StrictHoldWarmupQueue(RecoveryQueue):
    review_scopes = ("preflight_only", "strict_warmup_only")
    training_task = TASK
    summary_title = "S0c严格保持准备课（safe未晋级）"

    @property
    def plan_path(self):
        path = Path(self.review.get("plan_path", ""))
        if not path.is_absolute() or path.parent != ROOT/"doc" or not path.name.startswith("35-") or not path.is_file():
            raise RuntimeError("准备课review须绑定doc/35的实际绝对路径")
        return path

    def _validate_review_and_parent(self):
        if self.review.get("target") != TARGET:
            raise RuntimeError("准备课review未显式绑定strict_hold_warmup_v1")
        super()._validate_review_and_parent()

    def _verify(self, reserve=0, wall_reserve=0):
        if sha256(self.plan_path) != self.review.get("plan_sha256"):
            raise RuntimeError("准备课方案在批准后发生变化")
        super()._verify(reserve, wall_reserve)

    def _validate_existing_state(self):
        super()._validate_existing_state()
        if self.state.get("warmup_target") not in (None, TARGET):
            raise RuntimeError("当前准备课身份不符")
        checkpoint = self.state["parent"]["checkpoint"]
        if any(self.state.get(name) != checkpoint for name in ("safe_checkpoint", "best_checkpoint")):
            raise RuntimeError("准备课不能修改safe/best")
        if self.state.get("block") != self.parent_state.get("block"):
            raise RuntimeError("准备课不能占用正式S0c全局block")

    def _event(self, phase, **data):
        if getattr(self, "_measuring_future_s0c", False):
            for field in ("checkpoint", "profile_checkpoint"):
                if field in data:
                    data["future_s0c_technical_"+field] = data.pop(field)
        super()._event(phase, warmup_target=TARGET, **data)

    def _begin(self, *args, **kwargs):
        argv = args[2] if len(args) > 2 else kwargs.get("argv", [])
        if any(str(value).endswith("/check_pipeline.py") for value in argv):
            # 720题保持考试不应沿用父通用4小时timeout，致使4小时内预检必阻断。
            kwargs.setdefault("timeout", 1200)
        return super()._begin(*args, **kwargs)

    def _preflight_path(self):
        return self.work/self._preflight_label("strict_warmup_preflight.json")

    def _strict_check(self, label, mode, *, count=192, window=20, seed=71311, checkpoint=None,
                      video=None, index=None):
        checkpoint = checkpoint or self.state["parent"]["checkpoint"]
        out = self.work/(label+".json")
        argv = [sys.executable, "-u", str(ROOT/"scripts/rsl_rl/check_strict_hold.py"), "--headless",
            "--out", str(out), "--mode", mode, "--num_envs", str(count), "--window", str(window),
            "--seed", str(seed), "--checkpoint", str(checkpoint), "--operation_id", self._operation_id(label)]
        if mode in ("exam", "video", "contact"):
            path = self._fixture_manifest(seed, window)
            if not path.is_file():
                raise RuntimeError("准备课必须先冻结完整960题再选择参考marker")
            argv += ["--manifest", str(path)]
        if video:
            argv += ["--video", str(video)]
        if index is not None:
            argv += ["--fixture_indices", str(index)]
        kind = "video" if mode == "video" else ("exam" if mode == "exam" else "functional")
        op = self._begin(label, kind, argv, strict_reserve(mode, count, window), out,
                         timeout=2400 if window == 120 else 1200)
        data = self._execute(op)
        if (data.get("mode") != mode or data.get("checkpoint_sha256") != sha256(checkpoint)
            or data.get("strict_hold_warmup") is not True):
            raise RuntimeError("准备课checker报告模式/模型/身份错误")
        self._validate_strict_report(data, mode, count, checkpoint, out, seed, window, index, video)
        return data

    def _validate_strict_report(self, data, mode, count, checkpoint, out, seed, window, index=None, video=None):
        if (data.get("mode") != mode or data.get("checkpoint_sha256") != sha256(checkpoint)
            or data.get("strict_hold_warmup") is not True or data.get("curriculum_passed") is not False
            or data.get("safe_promotion_allowed") is not False):
            raise RuntimeError("准备课checker身份或晋级标志不符")
        resource_cost(data, video=mode == "video")
        if mode in ("exam", "video", "contact"):
            input_path = self._fixture_manifest(seed, window)
            source = json.loads(input_path.read_text())
            SPEC.validate_manifest(source)
            if any("initial_state" not in row for row in source["rows"]):
                raise RuntimeError("准备课完整源题缺冻结身体/关节/执行器延迟初态")
            expected = SPEC.frozen_reference_indices(source, count) if index is None else [index]
            actual_path = Path(out).with_suffix(".manifest.json")
            if (data.get("input_manifest_sha256") != sha256(input_path)
                or not actual_path.is_file() or data.get("manifest_sha256") != sha256(actual_path)):
                raise RuntimeError("准备课运行manifest缺失/未绑定完整冻结题")
            actual = json.loads(actual_path.read_text())
            planned = actual.get("rows", [])
            if (actual.get("checkpoint_sha256") != sha256(checkpoint) or actual.get("source_sha256") != self.hashes
                or [row.get("source_fixture_id", row.get("id")) for row in planned] != expected
                or actual.get("seed") != seed or actual.get("window_s") != window):
                raise RuntimeError("准备课实际reset题号/源码/模型/窗口与冻结选择不符")
            selection = actual.get("selection", {})
            if (selection.get("source_rows_sha256") != source["rows_sha256"]
                or selection.get("source_reference_sha256") != source["reference_subset"]["sha256"]
                or selection.get("source_fixture_ids") != expected):
                raise RuntimeError("准备课参考marker的源题/配额hash绑定不符")
            # 保持实际身体、关节及延迟样本不变；task的无事件执行语义单独检查。
            for item, source_id in zip(planned, expected, strict=True):
                if item.get("initial_state") != source["rows"][source_id].get("initial_state"):
                    raise RuntimeError("准备课重放身体/关节/延迟初态改变")
            rows = data.get("rows", [])
            if mode != "video" and (len(rows) != count or sorted(row.get("source_fixture_id", -1) for row in rows) != sorted(expected)):
                raise RuntimeError("准备课结果没有逐题绑定完整冻结源题")
        if mode == "exam":
            validate_strict_exam(data, count=count)
        if mode == "contact":
            audit = data.get("contact_audit", {})
            raw = Path(audit.get("path", ""))
            if (not data.get("contact_environment", "").startswith("RecoveryEnv")
                or audit.get("diagnostic_only") is not True or not raw.is_file()
                or not raw.resolve().is_relative_to(self.work.resolve()) or audit.get("sha256") != sha256(raw)
                or audit.get("post_terminal_samples_used") is not False):
                raise RuntimeError("接触父诊断原始数据/来源/时序证据缺失")
        if mode == "video" and (video is None or not Path(video).is_file() or data.get("video_sha256") != sha256(video)):
            raise RuntimeError("准备课录像缺失或hash错误")
        if mode == "functional":
            required = {"interface", "future_not_in_actor_or_critic", "natural_50_control_step_pre_gate",
                "mixed_reset_distribution", "no_push_or_recovery_event", "real_velocity_and_drift_negative_strict",
                "real_timeout_wait_drift_paths", "reset_clears_real_pending_wrench_and_event", "finite_engine_clean"}
            if not all(data.get("checks", {}).get(key) is True for key in required):
                raise RuntimeError("准备课真实functional路径缺失")

    def _training(self, label, checkpoint, smoke=False):
        if not smoke and label != FORMAL_LABEL:
            raise RuntimeError("准备课只允许一个固定候选")
        count, updates, seed = (512, 32, 45999) if smoke else (NUM_ENVS, UPDATES, SEED)
        if str(checkpoint) != self.state["parent"]["checkpoint"]:
            raise RuntimeError("准备课只能从父443起训，禁止失败候选续训")
        existing = self.journal["operations"].get(self._operation_id(label))
        serial = existing["training_serial"] if existing else self.state["serial"]+1
        run_name = f"v4_{self.work.name}_{label}"
        hook = self.work/(label+".train.json")
        argv = [str(LAUNCHER), run_name, "--task", TASK, "--num_envs", str(count),
            "--max_iterations", str(updates), "--seed", str(seed), "--cpu_threads", "4",
            "--log_root", str(WORKSPACE/"runs"), "--ground_completion_file", str(hook),
            "--ground_operation_id", self._operation_id(label), "agent.num_steps_per_env=24",
            "agent.save_interval=32", "agent.algorithm.num_mini_batches=32", "--resume", "--checkpoint", str(checkpoint)]
        timeout = 2400 if smoke else max(60, math.ceil(
            positive_seconds(self._formal_preflight_cost["training_seconds"], "准备训练实测时间")*COST_MARGIN))
        op = self._begin(label, "ppo_smoke" if smoke else "training", argv, count*updates*24,
            hook, timeout=timeout, run_name=run_name, training_serial=serial)
        if op.get("global_block") is not None:
            raise RuntimeError("准备课不分配正式全局block")
        op.update(training_seed=seed, warmup_target=TARGET)
        self._save_journal()
        data = self._execute(op)
        self._validate_training(data, op, count, updates, checkpoint, smoke)
        candidate = data["checkpoint"]
        self.state["checkpoint_actor_hashes"][candidate] = data["tensor_hashes"]["actor"]
        self._event("strict_warmup_smoke_completed" if smoke else "strict_warmup_candidate_trained",
                    **({"warmup_smoke_checkpoint": candidate} if smoke else {"warmup_candidate": candidate,
                       "warmup_candidate_sha256": sha256(candidate)}))
        return data

    def _validate_training(self, data, op, count, updates, checkpoint, smoke):
        report = data.get("recovery_report", {})
        counts, resets = report.get("environment_steps", []), report.get("reset_counts", [])
        if (data.get("state") != "completed" or data.get("completed_updates_this_process") != updates
            or data.get("environment_steps_this_process") != count*updates*24
            or data.get("resume_source") != str(checkpoint)
            or data.get("initial_tensor_hashes", {}).get("actor") != self.state["checkpoint_actor_hashes"][str(checkpoint)]
            or not data.get("actor_changed_since_start") or report.get("strict_hold_warmup") is not True
            or report.get("physical_pushes") != 0 or report.get("recovery_events") != 0
            or report.get("recovery_reward") != 0 or len(counts) != 3 or not all(v > 0 for v in counts)
            or sum(counts) != count*updates*24 or len(resets) != 3 or not all(v > 0 for v in resets)
            or not data.get("learning_rate_restore")
            or data["learning_rate_restore"]["optimizer"] != data["learning_rate_restore"]["algorithm"]):
            raise RuntimeError("准备课训练更新/父Actor/零事件/混合/LR证据不符")
        local = data.get("local_checkpoints", {})
        required = {"0", "24"} if smoke else {"0", "24", "48", "72", "95", "300"}
        if not required.issubset(local) or local["0"] != str(checkpoint):
            raise RuntimeError("准备课缺少固定里程碑")
        candidate = Path(data.get("checkpoint", ""))
        if (not candidate.is_file() or not candidate.resolve().is_relative_to((WORKSPACE/"runs").resolve())
            or (not smoke and local.get(str(updates)) != str(candidate))):
            raise RuntimeError("准备课最终候选必须是实际末次更新存档")
        parent_iteration = int(torch.load(checkpoint, map_location="cpu", weights_only=False)["iter"])
        milestones = {update: local[update] for update in required-{"0"}}
        milestones[str(updates)] = str(candidate)
        final_saved = None
        for update, value in milestones.items():
            path = Path(value)
            if not path.is_file() or not path.is_relative_to(WORKSPACE/"runs"):
                raise RuntimeError("准备课里程碑存档缺失/越界")
            saved = torch.load(path, map_location="cpu", weights_only=False)
            info = (saved.get("infos") or {}).get("ground_progress", {})
            if (info.get("operation_id") != op["id"] or info.get("completed_updates_this_process") != int(update)
                or saved.get("iter") != parent_iteration+int(update)):
                raise RuntimeError("准备课里程碑实际update/iter不符")
            if int(update) == updates:
                final_saved = saved
        digest = hashlib.sha256()
        for name, value in sorted(final_saved["model_state_dict"].items()):
            if name.startswith("actor"):
                digest.update(name.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        if data.get("tensor_hashes", {}).get("actor") != digest.hexdigest():
            raise RuntimeError("准备课最终Actor与实际checkpoint不符")
        if not smoke:
            coverage = report.get("coverage", {})
            for window in WINDOWS:
                item = coverage.get(f"2:{window}", {})
                if item.get("completed_windows", 0) < 1 or item.get("max_episode_age_s", 0) < window:
                    raise RuntimeError("准备课训练没有完整覆盖四个保持窗口")

    def _profile(self):
        data = super()._profile()
        report = data.get("recovery_report", {})
        if (report.get("strict_hold_warmup") is not True or report.get("physical_pushes") != 0
            or report.get("recovery_events") != 0 or report.get("recovery_reward") != 0):
            raise RuntimeError("准备课profile不可使用恢复任务")
        return data

    def _preflight(self):
        reports, costs = {}, {}
        for seed in SEEDS:
            for window in SPEC.WINDOWS:
                label = self._preflight_label(f"freeze_{seed}_{window}")
                reports[label] = RecoveryQueue._check(self, label, "freeze", count=960, seed=seed, window=window)
        for mode, count in (("functional", 256), ("rewards", 192), ("contact", 192)):
            key = "preflight_strict_"+mode
            reports[key] = self._strict_check(self._preflight_label(key), mode, count=count)
        strict_reward_gate(reports["preflight_strict_rewards"], self.work)
        costs["rewards"] = reports["preflight_strict_rewards"]
        for seed in SEEDS:
            for window in SPEC.WINDOWS:
                key = f"strict_{seed}_{window}"
                reports[key] = self._strict_check(self._preflight_label("preflight_cost_"+key), "exam", seed=seed, window=window)
                costs[key] = reports[key]
        for lesson, window in ((0, 6), (1, 6), (1, 20), (1, 60)):
            key = f"old_{lesson}_{window}"
            reports[key] = self._exam(self._preflight_label("preflight_cost_"+key), self.state["parent"]["checkpoint"],
                lesson, 71111, float(window), category="functional")
            costs[key] = reports[key]
        path = WORKSPACE/"videos"/self.work.name/self._preflight_label("strict_cost.mp4")
        reports["video"] = self._strict_check(self._preflight_label("preflight_strict_video_cost"), "video", count=1, video=path, index=0)
        costs["video"] = reports["video"]
        reports["smoke"] = self._training(self._preflight_label("preflight_strict_smoke"), self.state["parent"]["checkpoint"], smoke=True)
        costs["smoke"] = reports["smoke"]
        reports["profile"] = self._profile()
        costs["profile"] = reports["profile"]
        reports["checkpoint_io"] = self._checkpoint_cost(reports["smoke"]["checkpoint"])
        costs["checkpoint_io"] = reports["checkpoint_io"]
        cost = warmup_cost(self._cost_measurements(costs))
        future = dict(ready=False, reason="measuring_future_s0c_cost")
        artifacts = {}
        for key, data in reports.items():
            op = self.journal["operations"][data.get("operation_id") or data.get("exam_id")]
            artifacts[key] = dict(operation_id=op["id"], path=op["output"], sha256=sha256(op["output"]))
        payload = dict(status="warmup_preflight", target=TARGET,
            preflight_revision=self.state.get("preflight_revision", 0), preflight_prefix=self.state.get("preflight_prefix", ""),
            source_sha256=self.hashes, plan_path=str(self.plan_path), plan_sha256=sha256(self.plan_path),
            parent=self.state["parent"], reports=artifacts, cost=cost, step_budget=warmup_step_budget(),
            future_s0c=future, training_ready=future["ready"],
            cost_report_keys={key: data.get("operation_id") or data.get("exam_id") for key, data in costs.items()},
            s0c_passed=False, safe_promotion_allowed=False)
        atomic_json(self._preflight_path(), payload)
        try:
            future = self._future_s0c_preflight()
            self._verify(warmup_step_budget()["total"], cost["block_wall_reserve_s"]+future["cost"]["block_wall_reserve_s"])
        except BaseException as error:
            payload.update(future_s0c=future, training_ready=False, block_reason=str(error),
                block_kind="budget" if isinstance(error, BudgetEnd) else "incomplete_or_failed_cost_evidence")
            atomic_json(self._preflight_path(), payload)
            raise
        payload.update(future_s0c=future, training_ready=True)
        atomic_json(self._preflight_path(), payload)
        self._event("strict_warmup_preflight_completed", strict_warmup_preflight=str(self._preflight_path()))

    def _future_cost_path(self):
        return self.work/self._preflight_label("future_s0c_cost.json")

    def _future_s0c_preflight(self):
        """自动测量后续块技术成本；不产生候选或课程晋级。"""
        if self._future_cost_path().is_file():
            return self._validated_future_cost()
        checkpoint = self.state["parent"]["checkpoint"]
        reports, video_plan = {}, []
        progress = self.work/self._preflight_label("future_s0c_cost.progress.json")
        total_steps = (sum(check_reserve("exam", 960, window) for _ in SEEDS for window in SPEC.WINDOWS)
            +2*sum(fixed_exam_reserve(float(w)) for w in (6, 6, 20, 60))
            +11*check_reserve("video", 1, 20)+512*32*24+NUM_ENVS*8*24)
        remaining_steps = total_steps

        def record(key, result, reserve):
            nonlocal remaining_steps
            reports[key] = result
            remaining_steps -= reserve
            atomic_json(progress, dict(status="measuring", source_sha256=self.hashes,
                technical_cost_only=True, training_ready=False, reports=list(reports),
                measurement_step_budget=total_steps, remaining_reserved_steps=remaining_steps))

        def reserve():
            recorded = {report.get("operation_id") or report.get("exam_id") for report in reports.values()}
            reusable = sum(op.get("reserve_steps", 0) for op in self.journal["operations"].values()
                if op.get("label", "").startswith(self._preflight_label("preflight_future_s0c_"))
                and op.get("status") == "settled" and op.get("id") not in recorded)
            self._verify(warmup_step_budget()["total"]+max(0, remaining_steps-reusable))

        task, measuring = self.training_task, getattr(self, "_measuring_future_s0c", False)
        protected = ("checkpoint", "safe_checkpoint", "best_checkpoint", "block", "warmup_candidate",
            "warmup_checkpoint", "warmup_candidate_sha256", "warmup_checkpoint_sha256", "profile_checkpoint")
        before = {name: copy.deepcopy(self.state.get(name)) for name in protected}
        self.training_task, self._measuring_future_s0c = SPEC.TASK, True
        try:
            for seed in SEEDS:
                for window in SPEC.WINDOWS:
                    reserve(); key = f"recovery_{seed}_{window}"
                    result = RecoveryQueue._check(self, self._preflight_label("preflight_future_s0c_"+key),
                        "exam", count=960, window=window, seed=seed, checkpoint=checkpoint)
                    record(key, result, check_reserve("exam", 960, window))
            for seed in (71111, 72011):
                for lesson, window in ((0, 6), (1, 6), (1, 20), (1, 60)):
                    reserve(); key = f"old_{seed}_{lesson}_{window}"
                    result = RecoveryQueue._exam(self, self._preflight_label("preflight_future_s0c_"+key),
                        checkpoint, lesson, seed, float(window), category="functional")
                    record(key, result, fixed_exam_reserve(float(window)))
            # 与doc34/正式队列相同四题和11个槽位；成本录像全部用父模型，绝不冒称训练里程碑。
            fixture = SPEC.fixture(71311, 20)["rows"]
            indices = [next(row["id"] for row in fixture if row["events"][0]["group"] == g) for g in (0, 23, 24, 47)]
            schedule = [(0, indices), (24, indices[1:2]), (48, indices[2:3]), (72, indices[3:4]), (95, indices)]
            for local, selected in schedule:
                for index in selected:
                    reserve(); key = f"video_{len(video_plan)}"
                    label = self._preflight_label(f"preflight_future_s0c_{key}_slot{local}_fixture{index}")
                    path = WORKSPACE/"videos"/self.work.name/(label+".mp4")
                    result = RecoveryQueue._check(self, label, "video", count=1, checkpoint=checkpoint,
                        video=path, index=index)
                    video_plan.append(dict(planned_local_update=local, source_fixture_id=index,
                        checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint), technical_cost_only=True))
                    record(key, result, check_reserve("video", 1, 20))
            reserve()
            result = RecoveryQueue._training(self, self._preflight_label("preflight_future_s0c_smoke"), checkpoint, smoke=True)
            record("smoke", result, 512*32*24)
            reserve()
            result = RecoveryQueue._profile(self, label=self._preflight_label("preflight_future_s0c_profile_16384"))
            record("profile", result, NUM_ENVS*8*24)
            # 独立IO操作，避免同名严格任务smoke checkpoint命令冲突。
            label = self._preflight_label("preflight_future_s0c_checkpoint_io")
            out = self.work/(label+".json")
            argv = [sys.executable, "-u", str(ROOT/"scripts/rsl_rl/queue_s0c_recovery.py"),
                "--measure-checkpoint", reports["smoke"]["checkpoint"], "--out", str(out),
                "--operation_id", self._operation_id(label)]
            reserve(); record("checkpoint_io", self._execute(self._begin(label, "functional", argv, 0, out, timeout=300)), 0)
            cost = future_s0c_cost(self._cost_measurements(reports))
            artifacts = {}
            for key, report in reports.items():
                op = self.journal["operations"][report.get("operation_id") or report.get("exam_id")]
                artifacts[key] = dict(operation_id=op["id"], path=op["output"], sha256=sha256(op["output"]))
            bundle = dict(status="s0c_future_block_cost_v1", source_sha256=self.hashes,
                parent=self.state["parent"], preflight_revision=self.state.get("preflight_revision", 0),
                preflight_prefix=self.state.get("preflight_prefix", ""), reports=artifacts, cost=cost,
                video_plan=video_plan, technical_cost_only=True, curriculum_passed=False, safe_promotion_allowed=False)
            self._immutable_write(self._future_cost_path(), (json.dumps(bundle, ensure_ascii=False,
                indent=2, allow_nan=False)+"\n").encode())
            atomic_json(progress, dict(status="completed", bundle=str(self._future_cost_path()),
                bundle_sha256=sha256(self._future_cost_path()), training_ready=False, reports=list(reports)))
            return self._validated_future_cost()
        except BaseException as error:
            atomic_json(progress, dict(status="budget_blocked" if isinstance(error, BudgetEnd) else "failed",
                reason=str(error), training_ready=False, source_sha256=self.hashes, reports=list(reports),
                measurement_step_budget=total_steps, remaining_reserved_steps=remaining_steps))
            raise
        finally:
            self.training_task, self._measuring_future_s0c = task, measuring
            if any(self.state.get(name) != value for name, value in before.items()):
                raise RuntimeError("后续成本测量非法改变warmup/父safe/block状态")

    def _validated_future_cost(self, required=True):
        path_value = self.review.get("future_s0c_cost_path")
        path = Path(path_value) if path_value else self._future_cost_path()
        if not path.is_file():
            if required:
                raise RuntimeError("缺少同源后续S0c完整块成本，禁止启动准备候选")
            return dict(ready=False, reason="missing_same_source_complete_s0c_cost_evidence")
        if (not path.is_absolute() or not path.resolve().is_relative_to(self.work.resolve())
            or (path_value and sha256(path) != self.review.get("future_s0c_cost_sha256"))):
            raise RuntimeError("后续S0c成本证据越界/未被review绑定")
        data = json.loads(path.read_text())
        if data.get("status") != "s0c_future_block_cost_v1" or data.get("source_sha256") != self.hashes:
            raise RuntimeError("后续S0c成本不是当前同源实测")
        if (not path_value and (data.get("parent") != self.state["parent"]
            or data.get("preflight_revision") != self.state.get("preflight_revision", 0)
            or data.get("preflight_prefix") != self.state.get("preflight_prefix", "")
            or data.get("technical_cost_only") is not True or data.get("curriculum_passed") is not False
            or data.get("safe_promotion_allowed") is not False)):
            raise RuntimeError("自动后续成本bundle父链/revision/技术范围不符")
        measurements, identities = {}, set()
        for key, item in data.get("reports", {}).items():
            op = self.journal["operations"].get(item.get("operation_id"))
            if (op is None or op.get("output") != item.get("path")
                or not Path(item["path"]).is_file() or sha256(item["path"]) != item.get("sha256")):
                raise RuntimeError("后续S0c完整成本operation证据缺失/变动")
            if op["id"] in identities:
                raise RuntimeError("后续完整成本不得重复引用同一operation代替独立场次")
            identities.add(op["id"])
            report = self._execute(op)
            if report.get("source_sha256") != self.hashes:
                raise RuntimeError("后续S0c成本报告源码与当前源码不同")
            measurements[key] = report
        measured = self._cost_measurements(measurements)
        cost = future_s0c_cost(measured)
        if data.get("cost") != cost:
            raise RuntimeError("后续S0c成本不能从同账本操作独立重算")
        return dict(ready=True, path=str(path), sha256=sha256(path), cost=cost)

    def _validated_preflight(self, path):
        data = json.loads(Path(path).read_text())
        if (data.get("status") != "warmup_preflight" or data.get("target") != TARGET
            or data.get("source_sha256") != self.hashes or data.get("plan_sha256") != sha256(self.plan_path)
            or data.get("parent") != self.state["parent"]
            or data.get("preflight_revision") != self.state.get("preflight_revision", 0)
            or data.get("preflight_prefix") != self.state.get("preflight_prefix", "")
            or data.get("safe_promotion_allowed") is not False or data.get("s0c_passed") is not False):
            raise RuntimeError("准备课预检身份过期或冒充S0c通过")
        reports = {}
        for key, item in data.get("reports", {}).items():
            op = self.journal["operations"].get(item.get("operation_id"))
            if op is None or op["output"] != item.get("path") or sha256(item["path"]) != item.get("sha256"):
                raise RuntimeError("准备课预检证据缺失/变动")
            reports[key] = self._execute(op)
            report = reports[key]
            if report.get("strict_hold_warmup") is True:
                argv = op["argv"]
                def arg(flag, default=None):
                    return argv[argv.index(flag)+1] if flag in argv else default
                self._validate_strict_report(report, arg("--mode"), int(arg("--num_envs")),
                    arg("--checkpoint"), op["output"], int(arg("--seed")), int(arg("--window")),
                    int(arg("--fixture_indices")) if "--fixture_indices" in argv else None, arg("--video"))
        if not {"preflight_strict_functional", "preflight_strict_rewards", "preflight_strict_contact"}.issubset(reports):
            raise RuntimeError("准备课预检缺功能/奖励/contact父诊断")
        strict_reward_gate(reports["preflight_strict_rewards"], self.work)
        identities = {r.get("operation_id") or r.get("exam_id"): r for r in reports.values()}
        costs = {key: identities[identity] for key, identity in data.get("cost_report_keys", {}).items()}
        if warmup_cost(self._cost_measurements(costs)) != data.get("cost") or data.get("step_budget") != warmup_step_budget():
            raise RuntimeError("准备课成本或步数预算无法原始重算")
        if data.get("future_s0c") != self._validated_future_cost(required=False):
            raise RuntimeError("预检绑定的自动后续成本bundle发生变化")
        return data

    def run(self):
        try:
            if self.state.get("phase") in TERMINAL_PHASES:
                return
            if self.review["approval_scope"] == "preflight_only":
                self._preflight()
                return
            if self.review["approval_scope"] != "strict_warmup_only":
                raise RuntimeError("准备课不接受其他训练范围")
            if self.review.get("preflight_sha256") != sha256(self._preflight_path()):
                raise RuntimeError("准备课独立发布未绑定真实预检")
            preflight = self._validated_preflight(self._preflight_path())
            future = self._validated_future_cost()
            if preflight.get("training_ready") is not True:
                raise BudgetEnd("技术预检未取得完整成本/预算可开训资格")
            self._verify(warmup_step_budget()["total"],
                preflight["cost"]["block_wall_reserve_s"]+future["cost"]["block_wall_reserve_s"])
            free = os.statvfs(WORKSPACE).f_bavail*os.statvfs(WORKSPACE).f_frsize
            disk_reserve = sum(cost[name] for cost in (preflight["cost"], future["cost"])
                for name in ("video_disk_reserve_bytes", "checkpoint_disk_reserve_bytes"))
            if free < 8*1024**3+disk_reserve:
                raise RuntimeError("准备课整套录像/存档磁盘预留不足")
            self._formal_preflight_cost = preflight["cost"]
            data = self._training(FORMAL_LABEL, self.state["parent"]["checkpoint"])
            candidate = data["checkpoint"]
            exams, passed = [], True
            for seed in SEEDS:
                for window in SPEC.WINDOWS:
                    label = f"{FORMAL_LABEL}_seed{seed}_window{window}"
                    exam = self._strict_check(label, "exam", seed=seed, window=window, checkpoint=candidate)
                    exams.append(exam)
                    passed &= validate_strict_exam(exam)["passed"]
                    self._event("strict_warmup_examined", latest_exam=str(self.work/(label+".json")))
            for seed, role in zip((71111, 72011), ("main", "independent"), strict=True):
                for lesson, window in ((0, 6), (1, 6), (1, 20), (1, 60)):
                    label = f"{FORMAL_LABEL}_old{lesson}_seed{seed}_window{window}"
                    exam = self._exam(label, candidate, lesson, seed, float(window))
                    baseline = f"S0a_baseline_seed{seed}_hold6" if lesson == 0 else f"L1_b0_{role}_seed{seed}_hold{window}"
                    comparison = self._regression(label, exam, baseline)
                    passed &= exam["curriculum_passed"] and comparison["passed"]
            videos = []
            for local in (0, 300):
                checkpoint = self.state["parent"]["checkpoint"] if local == 0 else candidate
                path = WORKSPACE/"videos"/self.work.name/f"{FORMAL_LABEL}_local{local}.mp4"
                report = self._strict_check(f"{FORMAL_LABEL}_video_local{local}", "video", count=1,
                    checkpoint=checkpoint, video=path, index=0)
                videos.append(dict(path=str(path), sha256=sha256(path), checkpoint_sha256=report["checkpoint_sha256"]))
            failed = next(((exam, row) for exam in exams for row in exam["rows"] if not row["success"]), None)
            if failed is not None:
                exam, row = failed
                self._strict_check(FORMAL_LABEL+"_failure_fixture", "exam", count=1, seed=exam["seed"],
                    window=exam["window_s"], checkpoint=candidate, index=row["source_fixture_id"])
            payload = dict(target=TARGET, candidate=candidate, candidate_sha256=sha256(candidate),
                passed=bool(passed), videos=videos, s0c_passed=False, safe_promotion_allowed=False)
            atomic_json(self.work/(FORMAL_LABEL+".acceptance.json"), payload)
            if passed:
                self._event("awaiting_s0c_launch_review", warmup_checkpoint=candidate,
                    warmup_checkpoint_sha256=sha256(candidate), warmup_actor_sha256=data["tensor_hashes"]["actor"],
                    warmup_acceptance=str(self.work/(FORMAL_LABEL+".acceptance.json")),
                    warmup_accepted=True, blocked_stage="S0c/S0d/S1a")
            else:
                self._event("strict_warmup_failed", warmup_accepted=False, rejected_warmup_candidate=candidate)
        except BudgetEnd as error:
            self._event("budget_exhausted", reason=str(error))
        except OperationPending as error:
            self._event("operation_pending", reason=str(error))
            raise
        except Exception as error:
            self._event("failed_stop", error=repr(error), traceback=traceback.format_exc())
            raise
