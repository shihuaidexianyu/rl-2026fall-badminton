"""S0c专用续接：继承S1失败总账与S0b safe，逐项结算，首轮只开放S0c。"""

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
from ground_command_run import atomic_json, source_hashes
from queue_s0b_continuation import (
    LAUNCHER,
    REGISTRY,
    BudgetEnd,
    ContinuationQueue,
    OperationPending,
    fixed_exam_reserve,
    process_alive,
    sha256,
)
from queue_s1_continuation import HOLDS, ROOT, SEEDS, WORKSPACE, S1ContinuationQueue

_spec_path = ROOT / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/recovery_spec.py"
_spec = importlib.util.spec_from_file_location("_recovery_queue_spec", _spec_path)
SPEC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SPEC)
PLAN = ROOT / "doc/34-Pipeline-v4-S0主动稳态恢复课程方案.md"
NUM_ENVS = 16384
UPDATES = 95
WINDOWS = (6, 20, 60, 120)
VIDEO_COUNT = 11
CHECKPOINT_WRITES = 7
COST_MARGIN = 1.30


def positive_seconds(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"{name}缺少有限正实测耗时")
    return float(value)


def check_reserve(mode, count, window):
    if mode in ("compat", "freeze"):
        return 0
    if mode == "functional":
        return count * 800
    if mode == "rewards":
        return 192 * 132 * 50
    return count * (window + 12) * 50


def candidate_step_budget():
    parts = dict(
        training=NUM_ENVS * 24 * UPDATES,
        recovery_exams=sum(2 * check_reserve("exam", 960, w) for w in SPEC.WINDOWS),
        old_exams=2 * sum(fixed_exam_reserve(w) for w in (6.0, *HOLDS)),
        videos=VIDEO_COUNT * check_reserve("video", 1, 20),
        failure_fixture_replay=check_reserve("baseline", 1, 20),
    )
    return dict(parts, total=sum(parts.values()))


def validate_no_push_baseline(data):
    rows = data.get("rows", [])
    if (
        data.get("runtime_passed") is not True
        or data.get("no_push") is not True
        or len(rows) != 192
        or {r.get("id") for r in rows} != set(range(192))
    ):
        raise RuntimeError("父safe无扰动基线缺少192个唯一完整首试次")
    window = data.get("window_s")
    if window not in SPEC.WINDOWS:
        raise RuntimeError("无扰动基线时窗不在冻结20/120秒范围")
    for row in rows:
        if (
            row.get("unfinished") is not False
            or row.get("administrative_truncation") is not False
            or row.get("fall") is not False
            or not isinstance(row.get("success"), bool)
            or not isinstance(row.get("sent"), bool)
            or len(row.get("events", [])) != 1
        ):
            raise RuntimeError("父safe无扰动基线有未完成、行政截断、摔倒或缺失终态")
        event = row["events"][0]
        if row["success"] and (not row["sent"] or row.get("reason") != 0 or event.get("success") is not True):
            raise RuntimeError("父safe无扰动成功标志与恢复/保持终态冲突")
        if not row["success"] and row.get("reason") not in (1, 2, 3, 4, 5, 6):
            raise RuntimeError("父safe无扰动失败缺少确定终止原因")
        for name, limit in (
            ("max_nonrecovery_bad_ticks", 10),
            ("max_nonrecovery_drift", 0.30),
            ("max_recovery_drift", 0.50),
        ):
            value = row.get(name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or value > limit:
                raise RuntimeError("父safe无扰动稳定质量不合格或缺失")
        event_time = event.get("recovery_time_s")
        if not isinstance(event_time, (int, float)) or not math.isfinite(event_time) or not 1.0 <= event_time <= 3.0:
            raise RuntimeError("无扰动基线事件缺少真实恢复时间")
        if event.get("success") is not True and event_time != 3.0:
            raise RuntimeError("无扰动基线失败事件未按3秒填值")
        excluded = round(event_time * 50) if event.get("success") is True else 0
        if row["success"]:
            elapsed = row.get("elapsed_s")
            push = row.get("push_end_tick")
            if (
                not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed)
                or not isinstance(push, int)
                or push < 0
                or elapsed * 50 - push < window * 50 - 1e-5
            ):
                raise RuntimeError("无扰动基线成功行没有执行完整观察窗")
        total = row.get("hold_denominator")
        if total != window * 50 - excluded:
            raise RuntimeError("无扰动基线失败尾段/恢复排除与完整分母不符")
        good = row.get("hold_good_steps")
        if not isinstance(total, int) or total <= 0 or not isinstance(good, int) or not 0 <= good <= total:
            raise RuntimeError("父safe无扰动缺少真实保持步数")
    successes = sum(r["success"] for r in rows)
    if successes < math.ceil(0.99 * 192):
        raise RuntimeError("父safe无扰动完整成功不足191/192")
    quality = sum(r["hold_good_steps"] for r in rows) / sum(r["hold_denominator"] for r in rows)
    if quality < 0.99:
        raise RuntimeError("父safe无扰动保持好步率不足99%")
    return dict(trials=192, successes=successes, unsent=sum(not r["sent"] for r in rows), hold_good_rate=quality)


def measured_operation_wall(operation, data):
    if operation.get("status") != "settled" or operation.get("uncertain"):
        raise RuntimeError("成本证据必须来自确定完成且已结算的operation")
    try:
        wall = datetime.fromisoformat(operation["settled_cst"]).timestamp() - operation["launched_at"]
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("成本缺少包含进程启动和退出的实测墙钟") from error
    measured = positive_seconds(data.get("elapsed_s", data.get("elapsed_seconds")), "运行")
    return max(positive_seconds(wall, "operation墙钟"), measured)


def resource_cost(data, *, video=False):
    r = data.get("resource_cost") or {}
    if (
        r.get("resources_valid") is not True
        or r.get("sample_count", 0) <= 0
        or r.get("sampling_errors")
        or r.get("gpu_sample_count", 0) <= 0
        or not r.get("peak_gpu_process_memory_bytes")
        or not r.get("peak_rss_bytes")
        or r.get("minimum_free_disk_bytes") is None
    ):
        raise RuntimeError("缺少完整GPU/CPU/磁盘资源实测，不能把缺失记作通过")
    for name in ("elapsed_s", "peak_gpu_process_memory_bytes", "peak_rss_bytes", "minimum_free_disk_bytes"):
        positive_seconds(r.get(name), name)
    cpu = r.get("sampled_peak_process_cpu_percent")
    if not isinstance(cpu, (int, float)) or not math.isfinite(cpu) or cpu < 0:
        raise RuntimeError("CPU资源实测缺失或非有限")
    phases = r.get("phase_seconds") or {}
    for name in ("startup", "construction", "simulation") + (
        ("encoding", "video_validation_and_write") if video else ()
    ):
        positive_seconds(phases.get(name), name)
    return r


def block_cost(measurements):
    """完整同规模考试实测；训练由真实smoke按工作量保守投影并明示来源。"""
    required = {
        "recovery_20",
        "recovery_120",
        "old_0_6",
        "old_1_6",
        "old_1_20",
        "old_1_60",
        "video",
        "smoke",
        "profile",
        "checkpoint_io",
        "rewards",
    }
    if set(measurements) != required:
        raise RuntimeError("完整候选块成本实测项目缺失或未知")
    for key, item in measurements.items():
        positive_seconds(item.get("wall_s"), key)
    rewards = measurements["rewards"]["report"]
    resource_cost(rewards)
    positive_seconds(rewards["resource_cost"]["phase_seconds"].get("reward_analysis_and_write"), "奖励分析写盘")
    if rewards.get("paired_recovery", {}).get("passed") is not True:
        raise RuntimeError("奖励成对门禁缺失或失败")
    for window in WINDOWS:
        summary = rewards.get("reward_summary", {}).get(str(window), {})
        paired = rewards.get("paired_recovery", {}).get("windows", {}).get(str(window), {})
        if summary.get("_coverage", {}).get("sampled_environments", 0) <= 0 or paired.get("eligible_pairs", 0) <= 0:
            raise RuntimeError("四种时窗缺少真实奖励/成败配对证据")
    recovery = []
    for window in SPEC.WINDOWS:
        item = measurements[f"recovery_{window}"]
        data = item["report"]
        resource_cost(data)
        if data.get("mode") != "exam" or len(data.get("rows", [])) != 960 or data.get("window_s") != window:
            raise RuntimeError("新课成本必须实际运行960题的20/120秒场，不能用192题冒充")
        used = data.get("environment_steps", 0)
        if not isinstance(used, int) or used <= 0:
            raise RuntimeError("新课成本缺少实际步数")
        # 早期物理失败可能缩短场次；按完整回合上限保守投影，不能低估后续成功候选。
        recovery.append(item["wall_s"] * max(1.0, check_reserve("exam", 960, window) / used))
    old = []
    for lesson, window in ((0, 6), (1, 6), (1, 20), (1, 60)):
        item = measurements[f"old_{lesson}_{window}"]
        data = item["report"]
        if len(data.get("rows", [])) != 720 or data.get("lesson") != lesson:
            raise RuntimeError("旧课成本必须实跑同规模720题")
        used = data.get("environment_steps", 0)
        if not isinstance(used, int) or used <= 0:
            raise RuntimeError("旧课成本缺少实际步数")
        old.append(item["wall_s"] * max(1.0, fixed_exam_reserve(float(window)) / used))
    video = measurements["video"]
    resource_cost(video["report"], video=True)
    if not video["report"].get("video_sha256"):
        raise RuntimeError("录像成本缺少实际产物")
    smoke = measurements["smoke"]
    data = smoke["report"]
    used = data.get("environment_steps_this_process")
    if used != 512 * 32 * 24 or data.get("completed_updates_this_process") != 32 or data.get("state") != "completed":
        raise RuntimeError("训练成本缺少512环境32更新真实smoke")
    profile = measurements["profile"]
    profile_data = profile["report"]
    if (
        profile_data.get("environment_steps_this_process") != NUM_ENVS * 8 * 24
        or profile_data.get("completed_updates_this_process") != 8
        or profile_data.get("state") != "completed"
    ):
        raise RuntimeError("成本缺少真实16384环境8更新吞吐profile")
    training = positive_seconds(profile_data.get("elapsed_seconds"), "16k PPO训练时间")
    memory = profile.get("resources") or {}
    for name in ("peak_gpu_process_memory_bytes", "peak_rss_bytes", "sample_count"):
        positive_seconds(memory.get(name), "16k " + name)
    if memory.get("training_pid") != profile_data.get("training_pid") or memory.get("errors"):
        raise RuntimeError("16k实测资源与实际训练PID不符")
    io = measurements["checkpoint_io"]["report"]
    positive_seconds(io.get("write_fsync_s"), "checkpoint写盘")
    positive_seconds(io.get("read_hash_s"), "checkpoint回读")
    size = io.get("checkpoint_bytes")
    if not isinstance(size, int) or size <= 0:
        raise RuntimeError("checkpoint实测大小缺失")
    costs = dict(
        training_seconds=max(0.0, profile["wall_s"] - training) + training * (UPDATES / 8),
        recovery_exam_seconds=4 * max(recovery),
        old_exam_seconds=2 * sum(old),
        video_seconds=VIDEO_COUNT * video["wall_s"],
        checkpoint_io_seconds=CHECKPOINT_WRITES * measurements["checkpoint_io"]["wall_s"],
        failure_fixture_replay_seconds=max(recovery),
        checkpoint_disk_reserve_bytes=CHECKPOINT_WRITES * size,
        video_disk_reserve_bytes=512 * 1024**2,
    )
    names = (
        "training_seconds",
        "recovery_exam_seconds",
        "old_exam_seconds",
        "video_seconds",
        "checkpoint_io_seconds",
        "failure_fixture_replay_seconds",
    )
    costs.update(
        measured_subtotal_s=sum(costs[k] for k in names),
        margin=COST_MARGIN,
        block_wall_reserve_s=math.ceil(COST_MARGIN * sum(costs[k] for k in names)),
        training_projection="measured_16384x8_profile_training_times_95_over_8_plus_one_startup",
        training_profile_resources=memory,
        training_profile_environment_steps_per_second=NUM_ENVS * 8 * 24 / training,
        recovery_projection="measured_960_fields; reserve_full_admin_window_for_early_failures",
        failure_replay_count=1,
        video_count=VIDEO_COUNT,
        checkpoint_writes=CHECKPOINT_WRITES,
    )
    return costs


class RecoveryQueue(S1ContinuationQueue):
    plan_path = PLAN
    review_scopes = ("preflight_only", "s0c_training")
    training_task = SPEC.TASK
    summary_title = "S0c恢复课"

    def _validate_review_and_parent(self):
        r = self.review
        expected = dict(
            path=str(self.parent),
            state_sha256=sha256(self.parent / "state.json"),
            events_sha256=sha256(self.parent / "events.jsonl"),
            checkpoint=self.parent_state["safe_checkpoint"],
            checkpoint_sha256=sha256(self.parent_state["safe_checkpoint"]),
        )
        if (
            r.get("status") != "approved"
            or r.get("approved_stages") != ["S0c"]
            or r.get("child_queue") != str(self.work)
            or r.get("source_sha256") != self.hashes
            or r.get("launcher_sha256") != self.launcher_hash
            or r.get("parent") != expected
            or r.get("plan_sha256") != sha256(self.plan_path)
            or r.get("approval_scope") not in self.review_scopes
        ):
            raise RuntimeError("独立审查未绑定S0c范围、当前源码/方案/父账本/子队列")
        p = self.parent_state
        if p.get("phase") != "lesson_budget_exhausted" or p.get("failed_lesson") != 2:
            raise RuntimeError("S0c只继承S1a三块失败终态")
        if process_alive(p.get("pid", -1), p.get("start_ticks")):
            raise RuntimeError("父队列仍存活")
        journal = json.loads((self.parent / "operations.json").read_text())
        if any(op["status"] != "settled" for op in journal["operations"].values()):
            raise RuntimeError("父账本存在未结算操作")
        for op in journal["operations"].values():
            if op.get("uncertain") and op.get("actual_steps") != op.get("reserve_steps"):
                raise RuntimeError("父不确定操作未按全预留保守结算")
        for item in p["baseline_evidence"].values():
            for name, hash_name in [
                ("path", "sha256"),
                ("spec_path", "spec_sha256"),
                ("manifest_path", "manifest_sha256"),
            ]:
                if sha256(item[name]) != item[hash_name]:
                    raise RuntimeError("父冻结回归证据被改写")

    def _preflight_label(self, label):
        prefix = self.state.get("preflight_prefix", "")
        return prefix + label

    def _preflight_path(self):
        return self.work / self._preflight_label("preflight.json")

    def _fixture_manifest(self, seed, window):
        return self.work / (self._preflight_label(f"freeze_{seed}_{window}") + ".manifest.json")

    @staticmethod
    def _immutable_write(path, content):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_bytes() != content:
                raise RuntimeError("修订归档/快照已存在且内容不同，禁止覆盖")
            return
        with path.open("xb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())

    def _snapshot(self):
        if not self.state.get("preflight_revision", 0):
            return super()._snapshot()
        prefix = self.state["preflight_prefix"]
        for name, expected in self.hashes.items():
            origin = ROOT / name
            if sha256(origin) != expected:
                raise RuntimeError("保存修订snapshot时源码已变化")
            self._immutable_write(self.work / (prefix + "source_snapshot") / name, origin.read_bytes())
        self._immutable_write(self.work / (prefix + "bl-train.snapshot"), LAUNCHER.read_bytes())
        self._immutable_write(self.work / (prefix + "review.snapshot.json"), self.review_path.read_bytes())
        self._immutable_write(
            self.work / (prefix + "git.diff"), subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)
        )
        if source_hashes() != self.hashes:
            raise RuntimeError("保存修订snapshot期间源码发生变化")

    def _apply_source_migration(self, migration):
        """仅修订S0c预检；父预算和旧operation不变，全部新预检使用新命名空间。"""
        if (
            not self.recover
            or migration.get("kind") != "s0c_preflight_revision_v1"
            or self.review.get("approval_scope") != "preflight_only"
        ):
            raise RuntimeError("S0c源码修订要求显式recover和独立preflight_only批准")
        if (
            json.loads(self.state_path.read_text()) != self.state
            or json.loads(self.journal_path.read_text()) != self.journal
        ):
            raise RuntimeError("内存中的失败state/journal与被review绑定的原始文件不符")
        if self.state.get("phase") not in ("failed_stop", "operation_pending"):
            raise RuntimeError("S0c仅可修订已停止的失败/挂起预检")
        if self.state.get("version") != "s0c_recovery_queue_v1" or self.state.get("lesson") != "S0c":
            raise RuntimeError("预检修订不能改变队列身份或课程")
        if migration.get("child_queue") != str(self.work):
            raise RuntimeError("预检修订不能换子队列")
        for key, path in (
            ("failed_state_sha256", self.state_path),
            ("failed_journal_sha256", self.journal_path),
            ("failed_events_sha256", self.work / "events.jsonl"),
        ):
            if migration.get(key) != sha256(path):
                raise RuntimeError("预检修订未绑定真实失败state/journal/events")
        if process_alive(self.state.get("pid", -1), self.state.get("start_ticks")):
            raise RuntimeError("旧S0c协调器仍存活，禁止迁移")
        old = self.state.get("source_sha256")
        new = self.hashes
        if (
            not isinstance(old, dict)
            or migration.get("old_source_sha256") != old
            or migration.get("new_source_sha256") != new
        ):
            raise RuntimeError("预检修订旧/新source映射不符")
        changed = sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))
        if not changed or migration.get("allowed_changed_files") != changed:
            raise RuntimeError("预检修订实际改动文件未被逐项精确批准")
        if any(name not in new for name in old):
            raise RuntimeError("预检修订不允许删除受控源码")
        previous_path = Path(migration.get("previous_review_path", ""))
        if not previous_path.is_file() or sha256(previous_path) != migration.get("previous_review_sha256"):
            raise RuntimeError("预检修订旧review路径或hash不符")
        previous = json.loads(previous_path.read_text())
        if (
            self.state.get("review_sha256") != migration.get("previous_review_sha256")
            or previous.get("status") != "approved"
            or previous.get("approval_scope") != "preflight_only"
            or previous.get("source_sha256") != old
            or previous.get("child_queue") != str(self.work)
            or previous.get("parent") != self.state["parent"]
            or self.review.get("parent") != self.state["parent"]
        ):
            raise RuntimeError("预检修订旧批准/父链/方案身份不符")
        if (
            migration.get("old_launcher_sha256") != self.state.get("launcher_sha256")
            or migration.get("old_launcher_sha256") != previous.get("launcher_sha256")
            or migration.get("new_launcher_sha256") != self.launcher_hash
            or migration.get("old_launcher_sha256") != migration.get("new_launcher_sha256")
        ):
            raise RuntimeError("预检修订不得改变launcher")
        revision = self.state.get("preflight_revision", 0)
        if (
            migration.get("from_revision") != revision
            or migration.get("to_revision") != revision + 1
            or migration.get("new_prefix") != f"r{revision + 1}__"
            or migration.get("previous_source_migration") != self.state.get("source_migration")
        ):
            raise RuntimeError("预检修订序号、前缀或迁移链不连续")
        operations = self.journal["operations"]
        if migration.get("legacy_operation_ids") != sorted(operations):
            raise RuntimeError("预检修订未完整绑定旧operation集合")
        for operation in operations.values():
            label = operation.get("label", "")
            logical = label.split("__", 1)[-1] if "__" in label else label
            if operation.get("status") != "settled" or not logical.startswith(
                ("preflight_", "freeze_", "parent_reference_")
            ):
                raise RuntimeError("预检修订要求全部旧操作已结算且尚无正式候选")
            if operation.get("uncertain") and operation.get("actual_steps") != operation.get("reserve_steps"):
                raise RuntimeError("旧失败预检未全额保守结算")
            if process_alive(operation.get("pid", -1), operation.get("process_start_ticks")):
                raise RuntimeError("旧预检进程仍存活")
        registry = json.loads(REGISTRY.read_text())
        registration = registry.get("continuations", {}).get(self.state["parent"]["state_sha256"], {})
        if registration.get("child") != str(self.work) or registration.get("parent") != str(self.parent):
            raise RuntimeError("父预算registry未唯一绑定当前同一子队列")
        invariant_names = (
            "parent",
            "checkpoint",
            "last_actor_hash",
            "operations_settled",
            "started",
            "max_hours",
            "max_steps",
            "base_ledger",
            "environment_steps",
            "preflight_steps",
            "training_steps",
            "evaluation_steps",
            "video_steps",
            "failed_reservation_steps",
            "safe_checkpoint",
            "best_checkpoint",
            "checkpoint_actor_hashes",
            "baseline_evidence",
            "serial",
            "block",
        )
        invariants = {name: json.loads(json.dumps(self.state.get(name))) for name in invariant_names}
        journal_bytes = self.journal_path.read_bytes()
        archive = self.work / "preflight_revisions" / f"r{revision}"
        for name, path in (
            ("state.before.json", self.state_path),
            ("operations.before.json", self.journal_path),
            ("events.before.json", self.work / "events.jsonl"),
            ("review.before.json", previous_path),
        ):
            self._immutable_write(archive / name, path.read_bytes())
        old_prefix = self.state.get("preflight_prefix", "")
        for name in ("source_snapshot", "bl-train.snapshot", "review.snapshot.json", "git.diff"):
            origin = self.work / (old_prefix + name)
            destination = archive / name
            if origin.exists():
                if destination.exists():
                    raise RuntimeError("旧snapshot归档目标已存在，禁止覆盖")
                origin.rename(destination)
            elif not destination.exists():
                raise RuntimeError("旧snapshot缺失，禁止迁移")
        for name, expected in old.items():
            if sha256(archive / "source_snapshot" / name) != expected:
                raise RuntimeError("旧snapshot不匹配失败源码")
        if (
            sha256(archive / "bl-train.snapshot") != self.state["launcher_sha256"]
            or sha256(archive / "review.snapshot.json") != self.state["review_sha256"]
        ):
            raise RuntimeError("旧launcher/review snapshot hash不符")
        self.state.update(
            source_sha256=self.hashes,
            launcher_sha256=self.launcher_hash,
            source_migration=migration,
            preflight_revision=revision + 1,
            preflight_prefix=migration["new_prefix"],
            invalidated_preflight_operation_ids=sorted(operations),
            preflight_revision_archive=str(archive),
            review_sha256=sha256(self.review_path),
        )
        self._snapshot()
        if self.journal_path.read_bytes() != journal_bytes or any(
            self.state.get(k) != v for k, v in invariants.items()
        ):
            raise RuntimeError("预检迁移意外改变旧操作/预算/safe/截止")
        self._event(
            "preflight_revision_ready",
            previous_failed_state_sha256=migration["failed_state_sha256"],
            preflight_revision=revision + 1,
            preflight_prefix=migration["new_prefix"],
        )

    def _validate_existing_state(self):
        ContinuationQueue._validate_existing_state(self)
        if self.state.get("version") != "s0c_recovery_queue_v1" or self.state.get("lesson") != "S0c":
            raise RuntimeError("现有状态不是S0c专用队列")
        if self.state.get("baseline_evidence") != self.parent_state["baseline_evidence"]:
            raise RuntimeError("S0c回归基线与父账本不一致")

    def _execute(self, operation):
        if operation.get("id") in self.state.get("invalidated_preflight_operation_ids", []):
            raise RuntimeError("旧修订预检operation已归档，不能复用作新预检成功证据")
        from ground_command_run import engine_errors

        data = super()._execute(operation)
        if operation.get("actual_steps", 0) > operation.get("reserve_steps", 0):
            raise BudgetEnd("已结算操作实际步数超过预留，不得在恢复时绕过")
        if operation.get("uncertain"):
            raise RuntimeError("保守结算的失败操作不得复用作有效证据")
        if engine_errors(Path(operation["log"]).read_text(errors="replace")):
            raise RuntimeError("已结算操作仍存在引擎错误")
        if operation["kind"] not in ("training", "ppo_smoke") and data.get("runtime_passed") is not True:
            raise RuntimeError("已结算运行失败不能在恢复时当作预检通过")
        if operation["kind"] in ("training", "ppo_smoke") and data.get("state") != "completed":
            raise RuntimeError("已结算训练失败不得复用")
        return data

    def _initialize_state(self):
        p = self.parent_state
        base = {
            name: int(p.get(name, 0))
            for name in ("preflight_steps", "evaluation_steps", "video_steps", "failed_reservation_steps")
        }
        base["training_steps"] = p["environment_steps"] - sum(base.values())
        if base["training_steps"] < 0:
            raise RuntimeError("父分类账为负")
        checkpoint = p["safe_checkpoint"]
        actor = p["checkpoint_actor_hashes"][checkpoint]
        self.state = dict(
            version="s0c_recovery_queue_v1",
            phase="starting",
            started=p["started"],
            max_steps=p["max_steps"],
            max_hours=p["max_hours"],
            base_ledger=base,
            environment_steps=p["environment_steps"],
            parent=self.review["parent"],
            lesson="S0c",
            checkpoint=checkpoint,
            safe_checkpoint=checkpoint,
            best_checkpoint=checkpoint,
            last_actor_hash=actor,
            parent_actor_hash=actor,
            checkpoint_actor_hashes={checkpoint: actor},
            serial=p["serial"],
            block=p["block"],
            source_sha256=self.hashes,
            launcher_sha256=self.launcher_hash,
            baseline_evidence=p["baseline_evidence"],
            exam_history=[],
            latest_exam=None,
            latest_video=None,
        )
        registry = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {"continuations": {}}
        key = self.state["parent"]["state_sha256"]
        old = registry["continuations"].get(key)
        if old and Path(old["child"]) != self.work:
            raise RuntimeError("父预算已经由其他子队列继承")
        registry["continuations"][key] = dict(
            parent=str(self.parent),
            child=str(self.work),
            source_sha256=self.hashes,
            registered_cst=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        atomic_json(REGISTRY, registry)
        self._snapshot()
        self._event("continuation_initialized")

    def _event(self, phase, **data):
        self.state.update(phase=phase, updated_cst=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **data)
        atomic_json(self.state_path, self.state)
        with (self.work / "events.jsonl").open("a") as f:
            f.write(json.dumps(dict(time=self.state["updated_cst"], phase=phase, **data), ensure_ascii=False) + "\n")
        summary = (
            f"{self.summary_title}：{phase}；累计环境步{self.state['environment_steps']:,}/{self.state['max_steps']:,}；"
            f"safe={self.state['safe_checkpoint']}；最新考试={self.state.get('latest_exam')}。\n"
            f"父账本只读：{self.parent}；绝对截止{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.state['started'] + self.state['max_hours'] * 3600))} CST。"
        )
        (self.work / "summary.md").write_text("# S0c自动队列进度\n\n" + summary + "\n")
        # 独立自动区：仅在已有S0c标记处更新，保留用户其他文档修改。
        marker = "<!-- PIPELINE_V4_S0C_START -->"
        end = "<!-- PIPELINE_V4_S0C_END -->"
        entry = marker + "\n" + summary + "\n" + end
        path = ROOT / "doc/11-工作交接.md"
        text = path.read_text()
        if marker in text:
            start = text.index(marker)
            stop = text.index(end, start) + len(end)
            text = text[:start] + entry + text[stop:]
        else:
            text = entry + "\n\n" + text
        path.write_text(text)

    def _begin(self, *args, **kwargs):
        label = args[0] if args else kwargs.get("label", "")
        prefix = self.state.get("preflight_prefix", "")
        logical = label.split("__", 1)[-1] if "__" in label else label
        if (
            prefix
            and logical.startswith(("preflight_", "freeze_", "parent_reference_"))
            and not label.startswith(prefix)
        ):
            raise RuntimeError("当前revision的预检label缺少新前缀，禁止复用旧operation")
        # 沿用父安全链；默认4小时是旧课上限，按S0c已计划操作收紧。
        if kwargs.get("timeout", 14400) == 14400:
            kwargs["timeout"] = 1800
        return super()._begin(*args, **kwargs)

    def _check(
        self, label, mode, count=192, window=20, seed=71311, checkpoint=None, no_push=False, video=None, index=0
    ):
        checkpoint = checkpoint or self.state["parent"]["checkpoint"]
        out = self.work / (label + ".json")
        argv = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/rsl_rl/check_recovery.py"),
            "--headless",
            "--out",
            str(out),
            "--mode",
            mode,
            "--num_envs",
            str(count),
            "--window",
            str(window),
            "--seed",
            str(seed),
            "--checkpoint",
            str(checkpoint),
            "--operation_id",
            self._operation_id(label),
        ]
        if no_push:
            argv += ["--no_push"]
        if mode in ("exam", "baseline", "video"):
            manifest = self._fixture_manifest(seed, window)
            if not manifest.is_file():
                raise RuntimeError("必须先冻结完整960题身体/延迟样本")
            argv += ["--manifest", str(manifest)]
        if video:
            argv += ["--video", str(video), "--fixture_indices", str(index)]
        if mode == "rewards" and count != 192:
            raise RuntimeError("奖励诊断固定192环境")
        reserve = check_reserve(mode, count, window)
        kind = "video" if mode == "video" else ("exam" if mode == "exam" else "functional")
        op = self._begin(label, kind, argv, reserve, out, timeout=2400 if window == 120 else 1200)
        data = self._execute(op)
        if data.get("checkpoint_sha256") != sha256(checkpoint) or data.get("mode") != mode:
            raise RuntimeError("恢复检查身份不符")
        if mode in ("exam", "baseline"):
            manifest_path = out.with_suffix(".manifest.json")
            actual = json.loads(manifest_path.read_text())
            if actual["checkpoint_sha256"] != sha256(checkpoint) or actual["source_sha256"] != self.hashes:
                raise RuntimeError("实际reset manifest未绑定源码/模型")
            if mode == "exam":
                result = SPEC.summarize(data["rows"], actual)
                if result != data["metrics"] or result["curriculum_passed"] != data["curriculum_passed"]:
                    raise RuntimeError("恢复考试原始行与门禁重算不符")
        if mode == "rewards":
            self._validate_rewards(data)
        if mode == "video":
            if not Path(video).is_file() or data.get("video_sha256") != sha256(video):
                raise RuntimeError("录像产物不符")
        return data

    def _training(self, label, checkpoint, smoke=False):
        count, updates = (512, 32) if smoke else (NUM_ENVS, UPDATES)
        serial = self.state["serial"] + 1
        existing = self.journal["operations"].get(self._operation_id(label))
        if existing:
            serial = existing["training_serial"]
        run_name = f"v4_{self.work.name}_{label}"
        hook = self.work / (label + ".train.json")
        block_index = 0 if smoke else int(label.rsplit("b", 1)[1])
        training_seed = 45999 if smoke else 44013 + block_index
        global_block = None if smoke else 8 + block_index
        argv = [
            str(LAUNCHER),
            run_name,
            "--task",
            self.training_task,
            "--num_envs",
            str(count),
            "--max_iterations",
            str(updates),
            "--seed",
            str(training_seed),
            "--cpu_threads",
            "4",
            "--log_root",
            str(WORKSPACE / "runs"),
            "--ground_completion_file",
            str(hook),
            "--ground_operation_id",
            self._operation_id(label),
            "agent.num_steps_per_env=24",
            "agent.save_interval=32",
            "agent.algorithm.num_mini_batches=32",
            "--resume",
            "--checkpoint",
            str(checkpoint),
        ]
        op = self._begin(
            label,
            "ppo_smoke" if smoke else "training",
            argv,
            count * updates * 24,
            hook,
            timeout=2400,
            run_name=run_name,
            training_serial=serial,
        )
        if op.get("global_block") not in (None, global_block):
            raise RuntimeError("候选全局block身份变化")
        op["global_block"] = global_block
        op["training_seed"] = training_seed
        self._save_journal()
        data = self._execute(op)
        report = data.get("recovery_report") or {}
        counts = report.get("environment_steps", [])
        expected = self.state["checkpoint_actor_hashes"][str(checkpoint)]
        if (
            data.get("completed_updates_this_process") != updates
            or data.get("resume_source") != str(checkpoint)
            or data.get("initial_tensor_hashes", {}).get("actor") != expected
            or not data.get("actor_changed_since_start")
            or len(counts) != 3
            or not all(v > 0 for v in counts)
            or sum(counts) != count * updates * 24
            or len(report.get("reset_counts", [])) != 3
            or not all(v > 0 for v in report.get("reset_counts", []))
            or "24" not in data.get("local_checkpoints", {})
            or not data.get("learning_rate_restore")
            or data["learning_rate_restore"]["optimizer"] != data["learning_rate_restore"]["algorithm"]
        ):
            raise RuntimeError("恢复训练更新/混合/局部保存/LR恢复证据失败")
        candidate = Path(data["checkpoint"])
        if not candidate.is_file() or not candidate.is_relative_to(WORKSPACE / "runs"):
            raise RuntimeError("存档路径无效")
        parent_iteration = int(torch.load(checkpoint, map_location="cpu", weights_only=False)["iter"])
        for local, value in data["local_checkpoints"].items():
            if not Path(value).is_file():
                raise RuntimeError("里程碑存档缺失")
            if local == "0":
                if str(value) != str(checkpoint):
                    raise RuntimeError("0%里程碑不是父safe")
                continue
            saved = torch.load(value, map_location="cpu", weights_only=False)
            info = (saved.get("infos") or {}).get("ground_progress", {})
            if (
                info.get("completed_updates_this_process") != int(local)
                or info.get("operation_id") != op["id"]
                or saved.get("iter") != parent_iteration + int(local)
            ):
                raise RuntimeError("局部里程碑update数/全局iter/操作ID不符")
        self.state["checkpoint_actor_hashes"][str(candidate)] = data["tensor_hashes"]["actor"]
        self._event("smoke_completed" if smoke else "training_completed", checkpoint=str(candidate))
        return data

    def _validate_rewards(self, data):
        import numpy as np
        from recovery_metrics import assert_paired_recovery, reward_summary

        if data.get("mode") != "rewards" or data.get("runtime_passed") is not True or len(data.get("rows", [])) != 192:
            raise RuntimeError("奖励诊断缺少192题真实终态")
        resource_cost(data)
        pair = data.get("pair_initial_state_check") or {}
        error = pair.get("root_max_error")
        if (
            pair.get("joint_equal") is not True
            or pair.get("delays_equal") is not True
            or not isinstance(error, (int, float))
            or not math.isfinite(error)
            or error < 0
            or error > 2e-5
        ):
            raise RuntimeError("奖励正负对照初态/执行器延迟未真实配对")
        raw = Path(data.get("reward_trace", ""))
        if (
            not raw.is_file()
            or not raw.resolve().is_relative_to(self.work.resolve())
            or sha256(raw) != data.get("reward_trace_sha256")
        ):
            raise RuntimeError("奖励原始轨迹缺失、路径越界或哈希不符")
        with np.load(raw, allow_pickle=False) as values:
            trace, names, starts = values["trace"], values["names"].tolist(), values["starts"]
        if not {
            "hold",
            "potential",
            "event",
            "failure",
            "upright",
            "power",
            "action_rate",
            "joint_limits",
            "racket_ground",
        }.issubset(names):
            raise RuntimeError("奖励原始轨迹遗漏旧正则分量")
        summary = reward_summary(trace, names, starts, require_windows=True)
        paired = assert_paired_recovery(trace, names, starts, data["rows"], require_windows=True, require_pairs=True)
        if (
            summary != data.get("reward_summary")
            or paired != data.get("paired_recovery")
            or paired.get("passed") is not True
        ):
            raise RuntimeError("奖励门禁未通过原始轨迹独立重算")

    def _cost_measurements(self, reports):
        entries = {}
        for key, data in reports.items():
            identity = data.get("operation_id") or data.get("exam_id")
            op = self.journal["operations"].get(identity)
            if op is None:
                raise RuntimeError("成本报告没有对应operation")
            # 恢复时重新核对输出hash、运行成功、来源和实际步数，不相信preflight passed标签。
            actual = self._execute(op)
            canonical = dict(data)
            if "queue_gate_reasons" in canonical:
                # _exam只增加队列独立重算的门禁理由；它不是原始文件字段。
                # 两边必须完全一致，其余任何原始报告差异仍拒绝。
                reasons = canonical.pop("queue_gate_reasons")
                if reasons != actual.get("gate_reasons"):
                    raise RuntimeError("队列独立门禁理由与实际考试报告不符")
            if actual != canonical:
                raise RuntimeError("成本报告与已结算产物不符")
            entries[key] = dict(wall_s=measured_operation_wall(op, data), report=data)
            if key == "profile":
                entries[key]["resources"] = self._profile_resources(op)
        return entries

    def _profile_resources(self, op):
        item = op.get("resource_evidence") or {}
        path = Path(item.get("path", ""))
        if (
            not path.is_file()
            or not path.resolve().is_relative_to(self.work.resolve())
            or sha256(path) != item.get("sha256")
        ):
            raise RuntimeError("16k吞吐profile资源实测缺失或hash不符")
        resources = json.loads(path.read_text())
        if resources.get("operation_id") != op["id"]:
            raise RuntimeError("16k资源实测operation不符")
        return resources

    def _profile(self, label=None):
        label = self._preflight_label("preflight_profile_16384") if label is None else label
        checkpoint = self.state["parent"]["checkpoint"]
        out = self.work / (label + ".train.json")
        run_name = f"v4_{self.work.name}_{label}"
        existing = self.journal["operations"].get(self._operation_id(label))
        serial = existing["training_serial"] if existing else self.state["serial"] + 1
        argv = [
            str(LAUNCHER),
            run_name,
            "--task",
            self.training_task,
            "--num_envs",
            str(NUM_ENVS),
            "--max_iterations",
            "8",
            "--seed",
            "45998",
            "--cpu_threads",
            "4",
            "--log_root",
            str(WORKSPACE / "runs"),
            "--ground_completion_file",
            str(out),
            "--ground_operation_id",
            self._operation_id(label),
            "agent.num_steps_per_env=24",
            "agent.save_interval=32",
            "agent.algorithm.num_mini_batches=32",
            "--resume",
            "--checkpoint",
            str(checkpoint),
        ]
        op = self._begin(
            label, "ppo_smoke", argv, NUM_ENVS * 8 * 24, out, timeout=1200, run_name=run_name, training_serial=serial
        )
        if op["status"] == "settled":
            data = self._execute(op)
            self._profile_resources(op)
        else:
            probe = TrainingMemoryProbe(self, op)
            try:
                data = self._execute(op)
            finally:
                resources = probe.finish()
                path = self.work / (label + ".resources.json")
                atomic_json(path, resources)
                op["resource_evidence"] = dict(path=str(path), sha256=sha256(path))
                self._save_journal()
        report = data.get("recovery_report") or {}
        counts = report.get("environment_steps", [])
        if (
            data.get("completed_updates_this_process") != 8
            or data.get("resume_source") != str(checkpoint)
            or data.get("initial_tensor_hashes", {}).get("actor")
            != self.state["checkpoint_actor_hashes"][str(checkpoint)]
            or not data.get("actor_changed_since_start")
            or len(counts) != 3
            or not all(x > 0 for x in counts)
            or sum(counts) != NUM_ENVS * 8 * 24
            or len(report.get("reset_counts", [])) != 3
            or not all(x > 0 for x in report.get("reset_counts", []))
        ):
            raise RuntimeError("16k吞吐profile未完成8更新/父safe/真实Actor变化/三课混合验证")
        resources = self._profile_resources(op)
        if resources.get("training_pid") != data.get("training_pid") or resources.get("errors"):
            raise RuntimeError("16k吞吐profile资源采样失败")
        for name in ("peak_gpu_process_memory_bytes", "peak_rss_bytes", "sample_count"):
            positive_seconds(resources.get(name), "16k " + name)
        self._event("throughput_profile_completed", profile_checkpoint=data["checkpoint"])
        return data

    def _checkpoint_cost(self, checkpoint):
        label = self._preflight_label("preflight_checkpoint_io")
        out = self.work / (label + ".json")
        argv = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--measure-checkpoint",
            str(checkpoint),
            "--out",
            str(out),
            "--operation_id",
            self._operation_id(label),
        ]
        return self._execute(self._begin(label, "functional", argv, 0, out, timeout=300))

    def _preflight(self):
        reports = {}
        cost_reports = {}
        for mode, count in [("compat", 64), ("functional", 256)]:
            reports["preflight_" + mode] = self._check(self._preflight_label("preflight_" + mode), mode, count=count)
        for seed in SPEC.SEEDS:
            for window in SPEC.WINDOWS:
                label = self._preflight_label(f"freeze_{seed}_{window}")
                reports[label] = self._check(label, "freeze", count=960, window=window, seed=seed)
        baseline = self._check(self._preflight_label("preflight_no_push"), "baseline", no_push=True)
        reports["preflight_no_push"] = baseline
        validate_no_push_baseline(baseline)
        for seed in SPEC.SEEDS:
            for window in SPEC.WINDOWS:
                label = self._preflight_label(f"parent_reference_{seed}_{window}")
                reports[label] = self._check(label, "baseline", window=window, seed=seed)
        rewards = self._check(self._preflight_label("preflight_rewards"), "rewards", count=192, window=120)
        reports["preflight_rewards"] = rewards
        cost_reports["rewards"] = rewards
        # 实跑同规模960场，不把192题父参考线性放大伪装成实测。
        for window in SPEC.WINDOWS:
            key = f"recovery_{window}"
            label = self._preflight_label("preflight_cost_" + key)
            data = self._check(label, "exam", count=960, window=window, seed=SPEC.SEEDS[0])
            reports[label] = data
            cost_reports[key] = data
        # 四种旧课条件各实测720题；两seed采用每个条件相同的保守上界。
        for lesson, window in ((0, 6), (1, 6), (1, 20), (1, 60)):
            key = f"old_{lesson}_{window}"
            label = self._preflight_label("preflight_cost_" + key)
            data = self._exam(
                label, self.state["parent"]["checkpoint"], lesson, SEEDS[0], float(window), category="functional"
            )
            reports[label] = data
            cost_reports[key] = data
        video = WORKSPACE / "videos" / f"{self.work.name}_preflight" / self._preflight_label("cost.mp4")
        reports["preflight_video_cost"] = self._check(
            self._preflight_label("preflight_video_cost"), "video", count=1, video=video
        )
        cost_reports["video"] = reports["preflight_video_cost"]
        smoke = self._training(self._preflight_label("preflight_smoke"), self.state["parent"]["checkpoint"], smoke=True)
        reports["preflight_smoke"] = smoke
        cost_reports["smoke"] = smoke
        profile = self._profile()
        reports["preflight_profile_16384"] = profile
        cost_reports["profile"] = profile
        io = self._checkpoint_cost(smoke["checkpoint"])
        reports["preflight_checkpoint_io"] = io
        cost_reports["checkpoint_io"] = io
        measured = self._cost_measurements(cost_reports)
        cost = block_cost(measured)
        # 首块的全套样本与墙钟不够时，预检也不能写成可开训状态。
        self._verify(candidate_step_budget()["total"], cost["block_wall_reserve_s"])
        artifacts = {}
        for key, data in reports.items():
            op = self.journal["operations"][data.get("operation_id") or data.get("exam_id")]
            artifacts[key] = dict(operation_id=op["id"], path=op["output"], sha256=sha256(op["output"]))
        payload = dict(
            status="passed",
            preflight_revision=self.state.get("preflight_revision", 0),
            preflight_prefix=self.state.get("preflight_prefix", ""),
            source_sha256=self.hashes,
            parent=self.state["parent"],
            cost=cost,
            cost_report_keys={k: (v.get("operation_id") or v.get("exam_id")) for k, v in cost_reports.items()},
            step_budget=candidate_step_budget(),
            reports=artifacts,
        )
        atomic_json(self._preflight_path(), payload)
        self._event(
            "awaiting_s0c_launch_review",
            preflight=str(self._preflight_path()),
            preflight_sha256=sha256(self._preflight_path()),
        )

    def _validated_preflight(self, path):
        preflight = json.loads(path.read_text())
        if preflight.get("source_sha256") != self.hashes or preflight.get("status") != "passed":
            raise RuntimeError("预检已过期或未通过")
        if preflight.get("preflight_revision") != self.state.get("preflight_revision", 0) or preflight.get(
            "preflight_prefix"
        ) != self.state.get("preflight_prefix", ""):
            raise RuntimeError("发布预检不属于当前revision/prefix")
        reports = {}
        for item in preflight.get("reports", {}).values():
            op = self.journal["operations"].get(item.get("operation_id"))
            if op is None or op["output"] != item.get("path") or sha256(item["path"]) != item.get("sha256"):
                raise RuntimeError("预检产物缺失或哈希不符")
            reports[op["id"]] = self._execute(op)
        if "preflight_no_push" not in preflight.get("reports", {}):
            raise RuntimeError("预检缺少无扰动基线")
        baseline_id = preflight["reports"]["preflight_no_push"]["operation_id"]
        validate_no_push_baseline(reports[baseline_id])
        costs = {key: reports[identity] for key, identity in preflight.get("cost_report_keys", {}).items()}
        if "rewards" not in costs:
            raise RuntimeError("预检缺少奖励门禁")
        self._validate_rewards(costs["rewards"])
        actual = block_cost(self._cost_measurements(costs))
        if actual != preflight.get("cost") or preflight.get("step_budget") != candidate_step_budget():
            raise RuntimeError("完整块实测成本或样本预留不能重算")
        return preflight

    def _milestone_videos(self, label, data):
        fixture = SPEC.fixture(71311, 20)["rows"]
        indices = [next(r["id"] for r in fixture if r["events"][0]["group"] == g) for g in (0, 23, 24, 47)]
        manifest = []
        for local, selected in [
            (0, indices),
            (24, [indices[1]]),
            (48, [indices[2]]),
            (72, [indices[3]]),
            (95, indices),
        ]:
            checkpoint = data["local_checkpoints"][str(local)]
            for index in selected:
                path = WORKSPACE / "videos" / self.work.name / f"{label}_local{local}_fixture{index}.mp4"
                report = self._check(
                    f"{label}_video_local{local}_fixture{index}",
                    "video",
                    count=1,
                    checkpoint=checkpoint,
                    video=path,
                    index=index,
                )
                manifest.append(
                    dict(
                        local_update=local,
                        fixture_index=index,
                        video=str(path),
                        sha256=sha256(path),
                        checkpoint_sha256=report["checkpoint_sha256"],
                    )
                )
        atomic_json(WORKSPACE / "videos" / self.work.name / f"{label}_video_manifest.json", manifest)
        self._event(
            "videos_completed", latest_video=str(WORKSPACE / "videos" / self.work.name / f"{label}_video_manifest.json")
        )

    def run(self):
        try:
            if self.state.get("phase") in ("s0c_passed_awaiting_stage_review", "lesson_budget_exhausted"):
                return
            if self.review["approval_scope"] == "preflight_only":
                self._preflight()
                return
            path = self._preflight_path()
            if self.review.get("preflight_sha256") != sha256(path):
                raise RuntimeError("发布审查未绑定真实预检")
            preflight = self._validated_preflight(path)
            reserve = candidate_step_budget()["total"]
            for block in range(3):
                self._verify(reserve, preflight["cost"]["block_wall_reserve_s"])
                if (
                    os.statvfs(WORKSPACE).f_bavail * os.statvfs(WORKSPACE).f_frsize
                    < 8 * 1024**3
                    + preflight["cost"]["video_disk_reserve_bytes"]
                    + preflight["cost"]["checkpoint_disk_reserve_bytes"]
                ):
                    raise RuntimeError("录像/存档磁盘预留不足")
                label = f"S0c_b{block}"
                data = self._training(label, self.state["safe_checkpoint"])
                candidate = data["checkpoint"]
                self._milestone_videos(label, data)
                okay = True
                for seed in SPEC.SEEDS:
                    for window in SPEC.WINDOWS:
                        name = f"{label}_seed{seed}_window{window}"
                        report = self._check(name, "exam", 960, window, seed, candidate)
                        okay &= report["curriculum_passed"]
                        self._event("examined", latest_exam=str(self.work / (name + ".json")))
                for seed, role in zip(SEEDS, ("main", "independent")):
                    name = f"{label}_S0a_seed{seed}"
                    report = self._exam(name, candidate, 0, seed, 6.0)
                    comparison = self._regression(name, report, f"S0a_baseline_seed{seed}_hold6")
                    okay &= report["curriculum_passed"] and comparison["passed"]
                    for window in HOLDS:
                        name = f"{label}_S0b_seed{seed}_window{int(window)}"
                        report = self._exam(name, candidate, 1, seed, window)
                        comparison = self._regression(name, report, f"L1_b0_{role}_seed{seed}_hold{int(window)}")
                        okay &= report["curriculum_passed"] and comparison["passed"]
                self._event("block_examined", block_okay=bool(okay))
                if okay:
                    self._event(
                        "s0c_passed_awaiting_stage_review",
                        safe_checkpoint=candidate,
                        best_checkpoint=candidate,
                        blocked_stage="S0d/S1a",
                    )
                    return
                self._event(
                    "block_failed", rejected_candidate=candidate, next_resume_source=self.state["safe_checkpoint"]
                )
            self._event("lesson_budget_exhausted", failed_stage="S0c")
        except BudgetEnd as error:
            self._event("budget_exhausted", reason=str(error))
        except OperationPending as error:
            self._event("operation_pending", reason=str(error))
            raise
        except BaseException as error:
            self._event("failed_stop", error=repr(error), traceback=traceback.format_exc())
            raise


def training_gpu_memory(pid):
    """服务器未安装pynvml；nvidia-smi返回该训练PID在各设备的总显存。"""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    samples = []
    for line in result.stdout.splitlines():
        cells = [value.strip() for value in line.split(",")]
        if len(cells) != 2:
            continue
        try:
            actual = int(cells[0])
            mib = float(cells[1])
        except ValueError:
            continue
        if actual == pid and math.isfinite(mib) and mib >= 0:
            samples.append(int(mib * 1024**2))
    return sum(samples) if samples else None


class TrainingMemoryProbe:
    """从本次progress hook定位真实训练PID，采样其实际GPU与RSS峰值。"""

    def __init__(self, queue, op):
        self.queue = queue
        self.op = op
        self.stop = threading.Event()
        self.report = dict(
            operation_id=op["id"],
            training_pid=None,
            peak_gpu_process_memory_bytes=0,
            peak_rss_bytes=0,
            sample_count=0,
            errors=[],
            gpu_memory_source="nvidia-smi_training_PID_used_gpu_memory",
        )
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            import psutil

            while not self.stop.is_set():
                for path in self.queue._training_progress(self.op):
                    try:
                        progress = json.loads(path.read_text())
                    except (OSError, ValueError):
                        continue
                    if progress.get("operation_id") != self.op["id"]:
                        continue
                    pid = progress.get("training_pid")
                    if not isinstance(pid, int):
                        continue
                    try:
                        rss = psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                    total = training_gpu_memory(pid)
                    if total is not None:
                        self.report.update(
                            training_pid=pid,
                            sample_count=self.report["sample_count"] + 1,
                            peak_gpu_process_memory_bytes=max(total, self.report["peak_gpu_process_memory_bytes"]),
                            peak_rss_bytes=max(rss, self.report["peak_rss_bytes"]),
                        )
                self.stop.wait(0.5)
        except Exception as error:
            self.report["errors"].append(repr(error))

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=6)
        if self.thread.is_alive():
            self.report["errors"].append("训练资源采样线程未退出")
        return self.report


def measure_checkpoint(checkpoint, out, operation_id):
    """同目录真实写盘、fsync、回读hash；无模型执行，无训练环境步。"""
    started = time.monotonic()
    checkpoint = Path(checkpoint)
    out = Path(out)
    temp = out.with_suffix(".checkpoint_probe.pt")
    expected = sha256(checkpoint)
    try:
        begin = time.monotonic()
        with checkpoint.open("rb") as src, temp.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        write = time.monotonic() - begin
        begin = time.monotonic()
        actual = sha256(temp)
        read = time.monotonic() - begin
        if actual != expected:
            raise RuntimeError("checkpoint成本回读hash失败")
        atomic_json(
            out,
            dict(
                runtime_passed=True,
                operation_id=operation_id,
                source_sha256=source_hashes(),
                environment_steps=0,
                checkpoint=str(checkpoint),
                checkpoint_sha256=expected,
                checkpoint_bytes=checkpoint.stat().st_size,
                write_fsync_s=write,
                read_hash_s=read,
                elapsed_s=time.monotonic() - started,
            ),
        )
    finally:
        if temp.exists():
            temp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--measure-checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--operation_id")
    args = parser.parse_args()
    if args.measure_checkpoint:
        if not args.out or not args.operation_id:
            parser.error("checkpoint成本测量要求out和operation_id")
        measure_checkpoint(args.measure_checkpoint, args.out, args.operation_id)
    else:
        if not all((args.work, args.parent, args.review)):
            parser.error("队列要求work、parent和review")
        review = json.loads(args.review.read_text())
        if review.get("target") == "strict_hold_warmup_v1":
            from queue_strict_hold_warmup import StrictHoldWarmupQueue

            StrictHoldWarmupQueue(args).run()
        else:
            RecoveryQueue(args).run()


if __name__ == "__main__":
    main()
