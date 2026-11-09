"""S0c队列预算、失败恢复和奖励门禁；仅离线，不启动Isaac或训练。"""

import copy
import json
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
import queue_s0c_recovery as q  # noqa: E402


def resource(video=False):
    phases = dict(startup=1.0, construction=1.0, simulation=1.0, reward_analysis_and_write=1.0)
    if video:
        phases.update(encoding=1.0, video_validation_and_write=1.0)
    return dict(
        resources_valid=True,
        sample_count=5,
        sampling_errors=[],
        gpu_sample_count=5,
        peak_gpu_process_memory_bytes=123,
        peak_rss_bytes=456,
        minimum_free_disk_bytes=10**12,
        sampled_peak_process_cpu_percent=100.0,
        elapsed_s=5.0,
        phase_seconds=phases,
    )


def measurements():
    result = {}

    def item(key, wall, **data):
        result[key] = dict(wall_s=wall, report=data)

    for window, wall in ((20, 40.0), (120, 90.0)):
        item(
            f"recovery_{window}",
            wall,
            mode="exam",
            rows=[{}] * 960,
            window_s=window,
            environment_steps=q.check_reserve("exam", 960, window),
            resource_cost=resource(),
        )
    for lesson, window, wall in ((0, 6, 10.0), (1, 6, 10.0), (1, 20, 20.0), (1, 60, 30.0)):
        item(
            f"old_{lesson}_{window}",
            wall,
            lesson=lesson,
            rows=[{}] * 720,
            environment_steps=q.fixed_exam_reserve(float(window)),
        )
    item("video", 5.0, resource_cost=resource(True), video_sha256="actual-video")
    item("smoke", 10.0, environment_steps_this_process=393216, completed_updates_this_process=32, state="completed")
    item(
        "profile",
        30.0,
        environment_steps_this_process=3_145_728,
        completed_updates_this_process=8,
        state="completed",
        elapsed_seconds=16.0,
        training_pid=1234,
    )
    result["profile"]["resources"] = dict(
        training_pid=1234, peak_gpu_process_memory_bytes=12345, peak_rss_bytes=54321, sample_count=4, errors=[]
    )
    item("checkpoint_io", 2.0, write_fsync_s=0.5, read_hash_s=0.5, checkpoint_bytes=1024)
    item(
        "rewards",
        5.0,
        resource_cost=resource(),
        paired_recovery=dict(passed=True, windows={str(w): dict(eligible_pairs=1) for w in q.WINDOWS}),
        reward_summary={str(w): {"_coverage": dict(sampled_environments=48)} for w in q.WINDOWS},
    )
    return result


def no_push():
    row = dict(
        success=True,
        sent=True,
        unfinished=False,
        administrative_truncation=False,
        fall=False,
        reason=0,
        elapsed_s=21.0,
        push_end_tick=50,
        events=[dict(success=True, recovery_time_s=1.0)],
        hold_good_steps=950,
        hold_denominator=950,
        max_nonrecovery_bad_ticks=0,
        max_nonrecovery_drift=0.1,
        max_recovery_drift=0.1,
    )
    return dict(runtime_passed=True, no_push=True, window_s=20, rows=[dict(row, id=i) for i in range(192)])


class CostTests(unittest.TestCase):
    def test_complete_block_has_all_evidence_and_thirty_percent_margin(self):
        cost = q.block_cost(measurements())
        self.assertEqual(cost["measured_subtotal_s"], 863.0)
        self.assertEqual(cost["block_wall_reserve_s"], 1122)
        self.assertEqual(cost["checkpoint_disk_reserve_bytes"], 7 * 1024)
        self.assertEqual(cost["video_count"], 11)
        self.assertEqual(cost["failure_replay_count"], 1)
        self.assertEqual(cost["training_seconds"], 204.0)
        self.assertIn("16384x8", cost["training_projection"])
        self.assertEqual(cost["training_profile_environment_steps_per_second"], 196608.0)
        self.assertEqual(q.candidate_step_budget()["total"], 59_771_520)
        self.assertEqual(q.candidate_step_budget()["failure_fixture_replay"], 1600)
        self.assertEqual(q.candidate_step_budget()["videos"], 17_600)
        self.assertEqual(q.check_reserve("rewards", 192, 120), 1_267_200)
        self.assertEqual(q.check_reserve("video", 1, 20), 1600)

    def test_missing_or_nonfinite_measurements_never_pass(self):
        for key in measurements():
            data = measurements()
            del data[key]
            with self.subTest(missing=key), self.assertRaises(RuntimeError):
                q.block_cost(data)
        for value in (None, 0.0, -1.0, float("nan"), float("inf"), True):
            data = measurements()
            data["video"]["wall_s"] = value
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                q.block_cost(data)

    def test_192_reference_cannot_stand_for_actual_960_cost(self):
        data = measurements()
        data["recovery_120"]["report"]["rows"] = [{}] * 192
        with self.assertRaisesRegex(RuntimeError, "960"):
            q.block_cost(data)

    def test_early_failures_reserve_full_remaining_simulation(self):
        data = measurements()
        data["recovery_120"]["report"]["environment_steps"] //= 10
        cost = q.block_cost(data)
        self.assertEqual(cost["recovery_exam_seconds"], 3600.0)
        self.assertGreater(cost["block_wall_reserve_s"], q.block_cost(measurements())["block_wall_reserve_s"])

    def test_resources_and_each_reward_window_are_mandatory(self):
        for field in ("resource_cost", "mode"):
            data = measurements()
            data["recovery_20"]["report"].pop(field)
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                q.block_cost(data)
        for field in (
            "gpu_sample_count",
            "minimum_free_disk_bytes",
            "peak_rss_bytes",
            "sampled_peak_process_cpu_percent",
        ):
            data = measurements()
            data["video"]["report"]["resource_cost"].pop(field)
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                q.block_cost(data)
        for window in q.WINDOWS:
            data = measurements()
            data["rewards"]["report"]["paired_recovery"]["windows"][str(window)]["eligible_pairs"] = 0
            with self.subTest(window=window), self.assertRaises(RuntimeError):
                q.block_cost(data)
        data = measurements()
        data["rewards"]["report"]["paired_recovery"]["passed"] = False
        with self.assertRaises(RuntimeError):
            q.block_cost(data)

    def test_measurement_wall_includes_process_startup_and_requires_settlement(self):
        op = dict(
            status="settled", launched_at=100.0, settled_cst=datetime.fromtimestamp(120.0, timezone.utc).isoformat()
        )
        self.assertEqual(q.measured_operation_wall(op, dict(elapsed_s=5.0)), 20.0)
        for field, value in (("status", "launched"), ("uncertain", True), ("launched_at", None)):
            bad = dict(op)
            bad[field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                q.measured_operation_wall(bad, dict(elapsed_s=5.0))

    def test_checkpoint_probe_reads_written_bytes_and_removes_temporary_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"actual-checkpoint" * 4096)
            out = root / "cost.json"
            with mock.patch.object(q, "source_hashes", return_value={"test": "hash"}):
                q.measure_checkpoint(checkpoint, out, "io-op")
            data = json.loads(out.read_text())
            self.assertEqual(data["checkpoint_sha256"], q.sha256(checkpoint))
            self.assertEqual(data["environment_steps"], 0)
            self.assertEqual(data["checkpoint_bytes"], checkpoint.stat().st_size)
            self.assertGreater(data["write_fsync_s"], 0)
            self.assertFalse(out.with_suffix(".checkpoint_probe.pt").exists())


class BaselineTests(unittest.TestCase):
    def test_full_no_push_trial_is_required_beyond_sent(self):
        self.assertEqual(q.validate_no_push_baseline(no_push())["successes"], 192)
        for field, value in (
            ("success", False),
            ("unfinished", True),
            ("administrative_truncation", True),
            ("fall", True),
            ("hold_good_steps", 0),
            ("max_nonrecovery_bad_ticks", 11),
            ("max_nonrecovery_drift", 0.31),
        ):
            data = no_push()
            data["rows"][0] = dict(data["rows"][0])
            data["rows"][0][field] = value
            # 单题hold偏差必须令全场低于99%，否则合法地允许1%坏步。
            if field == "hold_good_steps":
                for row in data["rows"]:
                    row["hold_good_steps"] = 0
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                q.validate_no_push_baseline(data)

    def test_one_known_failure_is_allowed_but_two_are_not(self):
        data = no_push()
        for count in (1, 2):
            row = data["rows"][count - 1]
            row.update(
                success=False,
                sent=False,
                reason=1,
                events=[dict(success=False, recovery_time_s=3.0)],
                hold_good_steps=0,
                hold_denominator=1000,
                elapsed_s=10.0,
                push_end_tick=-1,
            )
            if count == 1:
                self.assertEqual(q.validate_no_push_baseline(data)["successes"], 191)
            else:
                with self.assertRaisesRegex(RuntimeError, "191/192"):
                    q.validate_no_push_baseline(data)


class ProfileTests(unittest.TestCase):
    def test_nvidia_smi_samples_only_actual_training_pid_without_pynvml(self):
        result = mock.Mock(stdout="1234, 25\n99, 500\n1234, 30\n1234, N/A\n")
        with mock.patch.object(q.subprocess, "run", return_value=result) as run:
            self.assertEqual(q.training_gpu_memory(1234), 55 * 1024**2)
            self.assertIsNone(q.training_gpu_memory(1235))
            self.assertIn("--query-compute-apps=pid,used_gpu_memory", run.call_args.args[0])

    def test_profile_real_env_count_and_memory_are_mandatory(self):
        data = measurements()
        data["profile"]["report"]["environment_steps_this_process"] = 512 * 8 * 24
        with self.assertRaisesRegex(RuntimeError, "16384"):
            q.block_cost(data)
        data = measurements()
        data["profile"].pop("resources")
        with self.assertRaisesRegex(RuntimeError, "16k"):
            q.block_cost(data)
        data = measurements()
        data["profile"]["resources"]["training_pid"] = 999
        with self.assertRaisesRegex(RuntimeError, "PID"):
            q.block_cost(data)


class QueueTests(unittest.TestCase):
    def make_queue(self, directory):
        queue = q.RecoveryQueue.__new__(q.RecoveryQueue)
        queue.work = Path(directory)
        queue.state_path = queue.work / "state.json"
        queue.journal_path = queue.work / "operations.json"
        queue.hashes = {"test": "hash"}
        queue.launcher_hash = "launcher"
        queue._children = {}
        queue.state = dict(
            version="s0c_recovery_queue_v1",
            lesson="S0c",
            phase="awaiting_s0c_launch_review",
            serial=12,
            block=7,
            parent=dict(state_sha256="parent-hash", checkpoint="/safe/model_443.pt"),
            safe_checkpoint="/safe/model_443.pt",
            checkpoint_actor_hashes={"/safe/model_443.pt": "actor"},
            environment_steps=412650992,
            max_steps=1500000000,
            started=time.time(),
            max_hours=36.0,
            baseline_evidence={},
            base_ledger=dict(
                preflight_steps=0,
                training_steps=412650992,
                evaluation_steps=0,
                video_steps=0,
                failed_reservation_steps=0,
            ),
        )
        queue.parent_state = dict(serial=12, block=7, last_actor_hash="actor")
        queue.journal = {"version": 1, "operations": {}}
        queue._verify = mock.Mock()
        queue._event = mock.Mock()
        return queue

    def test_settled_runtime_engine_and_uncertain_failures_remain_failures_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            log = Path(directory) / "run.log"
            log.write_text("")
            good = dict(kind="functional", log=str(log), actual_steps=1, reserve_steps=2)
            for change, report in (
                (dict(uncertain=True), dict(runtime_passed=True)),
                ({}, dict(runtime_passed=False)),
                (dict(kind="training"), dict(state="failed")),
                (dict(actual_steps=3), dict(runtime_passed=True)),
            ):
                operation = dict(good, **change)
                with (
                    self.subTest(operation=operation),
                    mock.patch.object(q.S1ContinuationQueue, "_execute", return_value=report),
                    self.assertRaises(RuntimeError),
                ):
                    queue._execute(operation)
            log.write_text("PhysX error: buffer overflow")
            with (
                mock.patch.object(q.S1ContinuationQueue, "_execute", return_value=dict(runtime_passed=True)),
                self.assertRaises(RuntimeError),
            ):
                queue._execute(good)

    def test_s0c_restart_does_not_call_s1_specific_state_validator(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.parent_state = {"baseline_evidence": {}}
            with (
                mock.patch.object(q.ContinuationQueue, "_validate_existing_state") as base,
                mock.patch.object(
                    q.S1ContinuationQueue, "_validate_existing_state", side_effect=AssertionError("wrong S1 validator")
                ),
            ):
                queue._validate_existing_state()
                base.assert_called_once()
            queue.state["lesson"] = 2
            with mock.patch.object(q.ContinuationQueue, "_validate_existing_state"), self.assertRaises(RuntimeError):
                queue._validate_existing_state()

    def test_terminal_queue_never_starts_another_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.review = {"approval_scope": "s0c_training"}
            queue._training = mock.Mock(side_effect=AssertionError("unexpected training"))
            for phase in ("s0c_passed_awaiting_stage_review", "lesson_budget_exhausted"):
                queue.state["phase"] = phase
                queue.run()
            queue._training.assert_not_called()

    def test_remaining_absolute_deadline_prevents_training(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            path = queue.work / "preflight.json"
            path.write_text("{}")
            queue.review = dict(approval_scope="s0c_training", preflight_sha256=q.sha256(path))
            queue._validated_preflight = mock.Mock(return_value={"cost": {"block_wall_reserve_s": 1000.0}})
            queue._verify = mock.Mock(side_effect=q.BudgetEnd("inherited deadline"))
            queue._training = mock.Mock()
            queue.run()
            queue._verify.assert_called_once_with(59_771_520, 1000.0)
            queue._training.assert_not_called()
            self.assertEqual(queue._event.call_args.args[0], "budget_exhausted")

    def test_rewards_gate_cannot_pass_without_actual_raw_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            report = dict(
                mode="rewards",
                runtime_passed=True,
                rows=[{}] * 192,
                resource_cost=resource(),
                pair_initial_state_check=dict(root_max_error=0.0, joint_equal=True, delays_equal=True),
                paired_recovery={"passed": True},
            )
            with self.assertRaisesRegex(RuntimeError, "轨迹"):
                queue._validate_rewards(report)

    def test_parent_conservatively_settled_uncertainty_does_not_block_inheritance(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.parent = queue.work / "parent"
            queue.parent.mkdir()
            queue.parent_state = dict(
                phase="lesson_budget_exhausted",
                failed_lesson=2,
                pid=-1,
                safe_checkpoint="/safe/model_443.pt",
                baseline_evidence={},
            )
            queue.review = dict(
                status="approved",
                approved_stages=["S0c"],
                child_queue=str(queue.work),
                source_sha256=queue.hashes,
                launcher_sha256=queue.launcher_hash,
                plan_sha256="hash",
                approval_scope="preflight_only",
                parent=dict(
                    path=str(queue.parent),
                    state_sha256="hash",
                    events_sha256="hash",
                    checkpoint="/safe/model_443.pt",
                    checkpoint_sha256="hash",
                ),
            )
            path = queue.parent / "operations.json"
            for actual, accepted in ((10, True), (9, False)):
                path.write_text(
                    json.dumps(
                        {
                            "operations": {
                                "old": dict(status="settled", uncertain=True, reserve_steps=10, actual_steps=actual)
                            }
                        }
                    )
                )
                with (
                    mock.patch.object(q, "sha256", return_value="hash"),
                    mock.patch.object(q, "process_alive", return_value=False),
                ):
                    if accepted:
                        queue._validate_review_and_parent()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "全预留"):
                            queue._validate_review_and_parent()

    def test_real_state_validator_rejects_deadline_or_budget_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.parent = queue.work / "parent"
            queue.parent.mkdir()
            queue.parent_state = {k: queue.state[k] for k in ("started", "max_hours", "max_steps", "baseline_evidence")}
            queue.state.update(source_sha256=queue.hashes, launcher_sha256=queue.launcher_hash)
            queue.state["parent"]["state_sha256"] = "hash"
            queue.review = {}
            with mock.patch("queue_s0b_continuation.sha256", return_value="hash"):
                queue._validate_existing_state()
                for field in ("started", "max_hours", "max_steps"):
                    queue.state[field] += 1
                    with self.subTest(field=field), self.assertRaises(RuntimeError):
                        queue._validate_existing_state()
                    queue.state[field] -= 1

    def test_settled_success_is_reused_without_launch_or_second_charge(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            out = queue.work / "done.json"
            log = queue.work / "done.log"
            log.write_text("")
            data = dict(operation_id="op", environment_steps=10, source_sha256=queue.hashes, runtime_passed=True)
            out.write_text(json.dumps(data))
            operation = dict(
                id="op",
                kind="functional",
                status="settled",
                uncertain=False,
                output=str(out),
                log=str(log),
                actual_steps=10,
                reserve_steps=10,
                evidence_sha256=q.sha256(out),
            )
            queue._launch = mock.Mock(side_effect=AssertionError("must not launch"))
            before = copy.deepcopy(queue.state)
            self.assertEqual(queue._execute(operation), data)
            self.assertEqual(queue._execute(operation), data)
            self.assertEqual(before, queue.state)
            queue._launch.assert_not_called()

    def test_fixed_seeds_blocks_and_replay_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queue = self.make_queue(root)
            runs = root / "runs"
            runs.mkdir()
            parent = runs / "model_443.pt"
            torch.save({"iter": 443}, parent)
            queue.state["safe_checkpoint"] = str(parent)
            queue.state["parent"]["checkpoint"] = str(parent)
            queue.state["checkpoint_actor_hashes"] = {str(parent): "actor"}
            for block in range(3):
                label = f"S0c_b{block}"
                operation_id = queue._operation_id(label)
                paths = {"0": str(parent)}
                for local in (24, 48, 72, 95):
                    saved = runs / f"b{block}_model_{443 + local}.pt"
                    torch.save(
                        {
                            "iter": 443 + local,
                            "infos": {
                                "ground_progress": {
                                    "completed_updates_this_process": local,
                                    "operation_id": operation_id,
                                }
                            },
                        },
                        saved,
                    )
                    paths[str(local)] = str(saved)
                report = dict(
                    completed_updates_this_process=95,
                    resume_source=str(parent),
                    initial_tensor_hashes={"actor": "actor"},
                    actor_changed_since_start=True,
                    recovery_report=dict(environment_steps=[1, 1, 37_355_518], reset_counts=[1, 1, 1]),
                    local_checkpoints=paths,
                    learning_rate_restore=dict(optimizer=0.001, algorithm=0.001),
                    checkpoint=paths["95"],
                    tensor_hashes={"actor": "new-actor"},
                )
                queue._execute = mock.Mock(return_value=report)
                with mock.patch.object(q, "WORKSPACE", root):
                    queue._training(label, str(parent))
                    before = copy.deepcopy(queue.journal)
                    queue._training(label, str(parent))
                operation = queue.journal["operations"][operation_id]
                self.assertEqual(operation["argv"][operation["argv"].index("--seed") + 1], str(44013 + block))
                self.assertEqual(operation["global_block"], 8 + block)
                self.assertEqual(before, queue.journal)


class PreflightRevisionTests(unittest.TestCase):
    make_queue = QueueTests.make_queue

    def revision_fixture(self, directory):
        root = Path(directory)
        queue = self.make_queue(root / "child")
        queue.work.mkdir()
        queue.parent = root / "parent"
        queue.parent.mkdir()
        repo = root / "repo"
        repo.mkdir()
        relative = "scripts/rsl_rl/check_recovery.py"
        live = repo / relative
        live.parent.mkdir(parents=True)
        live.write_bytes(b"new corrected checker")
        snapshot = queue.work / "source_snapshot" / relative
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(b"old checker")
        old = {relative: q.sha256(snapshot)}
        new = {relative: q.sha256(live)}
        launcher = root / "bl-train"
        launcher.write_bytes(b"fixed launcher")
        launcher_hash = q.sha256(launcher)
        queue.hashes = new
        queue.launcher_hash = launcher_hash
        queue.parent_state = {k: queue.state[k] for k in ("started", "max_hours", "max_steps", "baseline_evidence")}
        (queue.parent / "state.json").write_text(json.dumps(queue.parent_state))
        queue.state["parent"]["state_sha256"] = q.sha256(queue.parent / "state.json")
        old_review_path = root / "old_review.json"
        old_review = dict(
            status="approved",
            approval_scope="preflight_only",
            source_sha256=old,
            launcher_sha256=launcher_hash,
            child_queue=str(queue.work),
            parent=queue.state["parent"],
            plan_sha256="fixed-plan",
        )
        old_review_path.write_text(json.dumps(old_review))
        (queue.work / "review.snapshot.json").write_bytes(old_review_path.read_bytes())
        (queue.work / "bl-train.snapshot").write_bytes(launcher.read_bytes())
        (queue.work / "git.diff").write_bytes(b"old diff")
        queue.state.update(
            phase="failed_stop",
            source_sha256=old,
            launcher_sha256=launcher_hash,
            review_sha256=q.sha256(old_review_path),
            pid=-1,
            best_checkpoint=queue.state["safe_checkpoint"],
        )
        identity = queue._operation_id("preflight_compat")
        operation = dict(
            id=identity,
            label="preflight_compat",
            kind="functional",
            status="settled",
            uncertain=True,
            actual_steps=0,
            reserve_steps=0,
            source_sha256=old,
            pid=-1,
        )
        queue.journal["operations"][identity] = operation
        queue.state_path.write_text(json.dumps(queue.state))
        queue.journal_path.write_text(json.dumps(queue.journal))
        (queue.work / "events.jsonl").write_bytes(b'{"phase":"failed_stop"}\n')
        registry = root / "registry.json"
        registry.write_text(
            json.dumps(
                {
                    "continuations": {
                        queue.state["parent"]["state_sha256"]: dict(parent=str(queue.parent), child=str(queue.work))
                    }
                }
            )
        )
        migration = dict(
            kind="s0c_preflight_revision_v1",
            child_queue=str(queue.work),
            from_revision=0,
            to_revision=1,
            new_prefix="r1__",
            failed_state_sha256=q.sha256(queue.state_path),
            failed_journal_sha256=q.sha256(queue.journal_path),
            failed_events_sha256=q.sha256(queue.work / "events.jsonl"),
            previous_review_path=str(old_review_path),
            previous_review_sha256=q.sha256(old_review_path),
            old_source_sha256=old,
            new_source_sha256=new,
            old_launcher_sha256=launcher_hash,
            new_launcher_sha256=launcher_hash,
            allowed_changed_files=[relative],
            legacy_operation_ids=[identity],
            previous_source_migration=None,
        )
        queue.review = dict(old_review, source_sha256=new, source_migration=migration)
        queue.review_path = root / "new_review.json"
        queue.review_path.write_text(json.dumps(queue.review))
        queue.recover = True

        def event(phase, **data):
            queue.state.update(phase=phase, **data)
            queue.state_path.write_text(json.dumps(queue.state))
            with (queue.work / "events.jsonl").open("a") as out:
                out.write(json.dumps(dict(phase=phase, **data)) + "\n")

        queue._event = mock.Mock(side_effect=event)
        stack = ExitStack()
        for name, value in (("ROOT", repo), ("LAUNCHER", launcher), ("REGISTRY", registry)):
            stack.enter_context(mock.patch.object(q, name, value))
        stack.enter_context(mock.patch.object(q, "source_hashes", return_value=new))
        stack.enter_context(mock.patch.object(q, "process_alive", return_value=False))
        stack.enter_context(mock.patch.object(q.subprocess, "check_output", return_value=b"new diff"))
        return queue, migration, stack

    def test_bound_revision_archives_snapshot_and_preserves_every_budget_and_operation(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, migration, patches = self.revision_fixture(directory)
            before = copy.deepcopy(queue.state)
            journal = queue.journal_path.read_bytes()
            with patches:
                queue._validate_existing_state()
                self.assertEqual(queue.state["phase"], "preflight_revision_ready")
                self.assertEqual(queue.state["preflight_prefix"], "r1__")
                self.assertEqual(queue.journal_path.read_bytes(), journal)
                for name in (
                    "parent",
                    "started",
                    "max_steps",
                    "max_hours",
                    "base_ledger",
                    "environment_steps",
                    "safe_checkpoint",
                    "best_checkpoint",
                    "serial",
                    "block",
                ):
                    self.assertEqual(queue.state[name], before[name])
                archive = queue.work / "preflight_revisions/r0"
                self.assertEqual(q.sha256(archive / "state.before.json"), migration["failed_state_sha256"])
                self.assertFalse((queue.work / "source_snapshot").exists())
                self.assertEqual(
                    (archive / "source_snapshot/scripts/rsl_rl/check_recovery.py").read_bytes(), b"old checker"
                )
                self.assertEqual(
                    (queue.work / "r1__source_snapshot/scripts/rsl_rl/check_recovery.py").read_bytes(),
                    b"new corrected checker",
                )
                queue._validate_existing_state()  # 同review恢复不得再迁移/再归档/再计费。
                self.assertEqual(queue._event.call_count, 1)
                self.assertEqual(queue._preflight_path(), queue.work / "r1__preflight.json")
                self.assertEqual(queue._fixture_manifest(71311, 20), queue.work / "r1__freeze_71311_20.manifest.json")
                with self.assertRaisesRegex(RuntimeError, "旧修订"):
                    queue._execute(next(iter(queue.journal["operations"].values())))
                with self.assertRaisesRegex(RuntimeError, "缺少新前缀"):
                    queue._begin("preflight_functional", "functional", [], 0, queue.work / "wrong.json")

    def test_bad_hash_revision_or_unreviewed_files_are_rejected_before_archiving(self):
        cases = (
            ("failed_state_sha256", "wrong"),
            ("failed_journal_sha256", "wrong"),
            ("failed_events_sha256", "wrong"),
            ("previous_review_sha256", "wrong"),
            ("new_prefix", "r2__"),
            ("to_revision", 2),
            ("allowed_changed_files", []),
            ("legacy_operation_ids", []),
        )
        for field, value in cases:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                queue, migration, patches = self.revision_fixture(directory)
                migration[field] = value
                with patches, self.assertRaises(RuntimeError):
                    queue._apply_source_migration(migration)
                self.assertTrue((queue.work / "source_snapshot").exists())
                self.assertNotIn("preflight_revision", queue.state)

    def test_pending_operation_or_formal_candidate_cannot_be_migrated(self):
        for field, value in (("status", "launched"), ("label", "S0c_b0")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                queue, migration, patches = self.revision_fixture(directory)
                next(iter(queue.journal["operations"].values()))[field] = value
                queue.journal_path.write_text(json.dumps(queue.journal))
                migration["failed_journal_sha256"] = q.sha256(queue.journal_path)
                with patches, self.assertRaises(RuntimeError):
                    queue._apply_source_migration(migration)
                self.assertTrue((queue.work / "source_snapshot").exists())

    def test_revision_namespace_covers_all_preflight_calls_and_release_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queue = self.make_queue(root)
            queue.state.update(preflight_revision=1, preflight_prefix="r1__")
            calls = []

            def register(label, data):
                identity = queue._operation_id(label)
                output = root / (label + ".json")
                data = dict(data, operation_id=identity)
                output.write_text(json.dumps(data))
                queue.journal["operations"][identity] = dict(id=identity, output=str(output))
                return data

            def check(label, mode, *args, **kwargs):
                calls.append(label)
                return register(label, no_push() if label.endswith("preflight_no_push") else {})

            def exam(label, *args, **kwargs):
                calls.append(label)
                return register(label, {})

            def training(label, *args, **kwargs):
                calls.append(label)
                return register(label, dict(checkpoint="/profile.pt"))

            queue._check = check
            queue._exam = exam
            queue._training = training
            queue._profile = lambda: training(queue._preflight_label("preflight_profile_16384"))
            queue._checkpoint_cost = lambda _: register(queue._preflight_label("preflight_checkpoint_io"), {})
            queue._cost_measurements = mock.Mock(return_value=measurements())
            with mock.patch.object(q, "WORKSPACE", root):
                queue._preflight()
            self.assertTrue(calls)
            self.assertTrue(all(label.startswith("r1__") for label in calls))
            self.assertTrue((root / "r1__preflight.json").is_file())
            self.assertFalse((root / "preflight.json").exists())
            payload = json.loads((root / "r1__preflight.json").read_text())
            self.assertEqual(payload["preflight_revision"], 1)
            self.assertEqual(payload["preflight_prefix"], "r1__")
            self.assertTrue(all(Path(item["path"]).name.startswith("r1__") for item in payload["reports"].values()))


if __name__ == "__main__":
    unittest.main()
