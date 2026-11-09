"""S0b续接operation journal的离线故障注入；不启动Isaac。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/rsl_rl'))
import queue_s0b_continuation as continuation


class JournalTests(unittest.TestCase):
    def make_queue(self, directory):
        queue = continuation.ContinuationQueue.__new__(continuation.ContinuationQueue)
        queue.work = Path(directory)
        queue.state_path = queue.work / 'state.json'
        queue.journal_path = queue.work / 'operations.json'
        queue.state = {
            'base_ledger': dict(preflight_steps=2, training_steps=5, evaluation_steps=3,
                                video_steps=1, failed_reservation_steps=0),
            'parent': {'state_sha256': 'parent-hash'}, 'environment_steps': 11,
            'started': time.time(), 'max_hours': 36.,
        }
        queue.journal = {'version': 1, 'operations': {}}
        queue._children = {}
        queue.hashes = {'test': 'source'}
        queue.launcher_hash = 'launcher'
        queue._verify = lambda reserve=0, wall_reserve=0: None
        queue._event = lambda phase, **data: None
        queue._reconcile()
        return queue

    def operation(self, queue, label, code, reserve=20):
        output = queue.work / f'{label}.json'
        operation_id = queue._operation_id(label)
        argv = [sys.executable, '-c', code]
        return queue._begin(label, 'exam', argv, reserve, output), output, operation_id

    def test_success_and_duplicate_settlement_execute_exactly_once(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            code = (
                "import json,pathlib;"
                f"p=pathlib.Path({str(queue.work / 'marker')!r});"
                "p.write_text(str(int(p.read_text())+1) if p.exists() else '1');"
                f" pathlib.Path({str(queue.work / 'once.json')!r}).write_text(json.dumps(dict("
                f"operation_id={queue._operation_id('once')!r},source_sha256={queue.hashes!r},"
                "environment_steps=7,runtime_passed=True)))"
            )
            operation, output, _ = self.operation(queue, 'once', code)
            queue._execute(operation)
            queue._execute(operation)
            self.assertEqual((queue.work / 'marker').read_text(), '1')
            self.assertEqual(queue.state['environment_steps'], 18)
            self.assertEqual(queue.state['evaluation_steps'], 10)
            restored = self.make_queue(directory)
            restored.journal = json.loads((queue.work / 'operations.json').read_text())
            restored.state = json.loads((queue.work / 'state.json').read_text())
            restored._reconcile()
            self.assertEqual(restored.state['environment_steps'], 18)

    def test_prepared_operation_adopts_process_record_after_coordinator_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            code = (
                "import json,pathlib,time;time.sleep(.2);"
                f" pathlib.Path({str(queue.work / 'adopt.json')!r}).write_text(json.dumps(dict("
                f"operation_id={queue._operation_id('adopt')!r},source_sha256={queue.hashes!r},"
                "environment_steps=9,runtime_passed=True)))"
            )
            operation, _, _ = self.operation(queue, 'adopt', code)
            wrapper = [sys.executable, '-u', str(ROOT / 'scripts/rsl_rl/operation_exec.py'),
                       '--record', operation['process_record'], '--operation_id', operation['id'],
                       '--log', operation['log'], '--'] + operation['argv']
            process = subprocess.Popen(wrapper, cwd=ROOT, env=queue._environment(),
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.time() + 5
            while not Path(operation['process_record']).exists() and time.time() < deadline:
                time.sleep(.01)
            self.assertTrue(Path(operation['process_record']).exists())
            # 故意不把prepared改为launched，模拟父进程在Popen之后崩溃。
            restored = self.make_queue(directory)
            restored.journal = json.loads((queue.work / 'operations.json').read_text())
            restored._execute(restored.journal['operations'][operation['id']])
            self.assertEqual(process.wait(timeout=5), 0)
            self.assertEqual(restored.state['environment_steps'], 20)
            self.assertEqual(restored.journal['operations'][operation['id']]['status'], 'settled')

    def test_missing_evidence_charges_reservation_once(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            operation, _, _ = self.operation(queue, 'missing', 'pass', reserve=20)
            with self.assertRaises(RuntimeError):
                queue._execute(operation)
            self.assertEqual(queue.state['environment_steps'], 31)
            self.assertEqual(queue.state['failed_reservation_steps'], 20)
            queue._settle(operation, 20, uncertain=True)
            self.assertEqual(queue.state['environment_steps'], 31)
            with self.assertRaises(RuntimeError):
                queue._settle(operation, 19, uncertain=True)

    def test_changed_command_cannot_reuse_operation(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            operation, output, _ = self.operation(queue, 'bound', 'pass')
            with self.assertRaises(RuntimeError):
                queue._begin('bound', 'exam', [sys.executable, '-c', 'print(1)'], 20, output)
            self.assertEqual(operation['status'], 'prepared')

    def test_training_replay_keeps_seed_serial_and_global_block(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.state.update(serial=8, block=3, safe_checkpoint='/safe/model.pt')
            queue._execute = lambda operation: {'checkpoint': '/runs/candidate.pt'}
            queue._validate_training = lambda *args: None
            queue._training('L1_b0', '/safe/model.pt')
            first = queue.journal['operations'][queue._operation_id('L1_b0')]['argv']
            queue._training('L1_b0', '/safe/model.pt')
            second = queue.journal['operations'][queue._operation_id('L1_b0')]['argv']
            self.assertEqual(first, second)
            self.assertEqual(first[first.index('--seed') + 1], '44009')
            self.assertEqual(queue.state['serial'], 9)
            self.assertEqual(queue.state['block'], 4)

    def test_crash_after_block_scheduled_does_not_skip_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            # state已推进，但journal尚无任何L1_b0操作。
            queue.state.update(serial=9, block=4, safe_checkpoint='/safe/model.pt')
            queue._execute = lambda operation: {'checkpoint': '/runs/candidate.pt'}
            queue._validate_training = lambda *args: None
            queue._training('L1_b0', '/safe/model.pt')
            operation = queue.journal['operations'][queue._operation_id('L1_b0')]
            self.assertEqual(operation['training_serial'], 9)
            self.assertEqual(operation['argv'][operation['argv'].index('--seed') + 1], '44009')
            self.assertEqual(queue.state['block'], 4)

    def test_launching_intent_without_record_never_restarts(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            operation, _, _ = self.operation(queue, 'launch-window', 'pass')
            operation.update(status='launching', launched_at=time.time())
            queue._save_journal()
            with mock.patch.object(continuation.subprocess, 'Popen') as popen:
                with self.assertRaises(continuation.OperationPending):
                    queue._launch(operation)
                popen.assert_not_called()

    def test_launching_intent_is_durable_before_popen(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            operation, _, _ = self.operation(queue, 'intent-order', 'pass')
            observed = []
            child = mock.Mock(pid=123456)
            def start(*args, **kwargs):
                observed.append(json.loads(queue.journal_path.read_text())['operations'][operation['id']]['status'])
                return child
            with mock.patch.object(continuation.subprocess, 'Popen', side_effect=start), \
                 mock.patch.object(continuation, 'process_ticks', return_value='1'):
                queue._launch(operation)
            self.assertEqual(observed, ['launching'])
            self.assertEqual(operation['status'], 'launched')

    def test_hard_training_crash_charges_full_reserve_not_stale_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.state.update(started=time.time(), max_hours=36.)
            output = queue.work / 'crash.completion.json'
            operation = queue._begin('crash', 'training', [sys.executable, '-c', 'pass'], 1000,
                                     output, run_name='crash-run')
            operation.update(status='launched', launched_at=time.time())
            queue._save_journal()
            progress = Path(directory) / 'runs/badmintonlab_pipeline_v4/x_crash-run/ground_progress.json'
            progress.parent.mkdir(parents=True)
            progress.write_text(json.dumps(dict(operation_id=operation['id'], training_pid=99999999,
                                                process_start_ticks='1', state='checkpoint',
                                                environment_steps_this_process=123)))
            with mock.patch.object(continuation, 'WORKSPACE', Path(directory)):
                with self.assertRaisesRegex(RuntimeError, '全预留'):
                    queue._wait_training(operation)
            self.assertEqual(operation['actual_steps'], 1000)
            self.assertTrue(operation['uncertain'])
            self.assertEqual(operation['diagnostic_progress_steps'], 123)
            self.assertEqual(queue.state['environment_steps'], 1011)

    def test_corrupt_or_nonfinal_hook_cannot_use_stale_progress(self):
        for mode in ('corrupt', 'nonfinal'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                queue = self.make_queue(directory)
                queue.state.update(started=time.time(), max_hours=36.)
                output = queue.work / 'bad-hook.completion.json'
                operation = queue._begin('bad-hook', 'training', [sys.executable, '-c', 'pass'], 1000,
                                         output, run_name='bad-hook-run')
                operation.update(status='launched', launched_at=time.time())
                queue._save_journal()
                Path(operation['log']).write_text('')
                if mode == 'corrupt':
                    output.write_text('{not-json')
                else:
                    output.write_text(json.dumps(dict(operation_id=operation['id'], state='checkpoint',
                                                      training_pid=99999999, process_start_ticks='1',
                                                      environment_steps_this_process=900)))
                progress = Path(directory) / 'runs/badmintonlab_pipeline_v4/x_bad-hook-run/ground_progress.json'
                progress.parent.mkdir(parents=True)
                progress.write_text(json.dumps(dict(operation_id=operation['id'], training_pid=99999999,
                                                    process_start_ticks='1', state='checkpoint',
                                                    environment_steps_this_process=123)))
                with mock.patch.object(continuation, 'WORKSPACE', Path(directory)):
                    with self.assertRaisesRegex(RuntimeError, '全预留'):
                        queue._wait_training(operation)
                self.assertEqual(operation['actual_steps'], 1000)
                self.assertTrue(operation['uncertain'])
                self.assertEqual(queue.state['environment_steps'], 1011)

    def test_valid_final_hook_after_deadline_settles_before_budget_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.state.update(started=time.time() - 37 * 3600, max_hours=36.)
            output = queue.work / 'deadline.completion.json'
            operation = queue._begin('deadline', 'training', [sys.executable, '-c', 'pass'], 1000,
                                     output, run_name='deadline-run')
            operation.update(status='launched', launched_at=time.time() - 100)
            queue._save_journal()
            Path(operation['log']).write_text('')
            output.write_text(json.dumps(dict(operation_id=operation['id'], state='completed',
                                              training_pid=99999999, process_start_ticks='1',
                                              environment_steps_this_process=800)))
            with self.assertRaisesRegex(continuation.BudgetEnd, '已.*结账'):
                queue._wait_training(operation)
            self.assertEqual(operation['status'], 'settled')
            self.assertEqual(operation['actual_steps'], 800)
            self.assertFalse(operation['uncertain'])
            self.assertEqual(queue.state['environment_steps'], 811)

    def test_wall_clock_requires_full_operation_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            parent = Path(directory) / 'parent'
            parent.mkdir()
            (parent / 'state.json').write_text('{}')
            (parent / 'events.jsonl').write_text('')
            queue.parent = parent
            queue.state['parent'] = {'state_sha256': continuation.sha256(parent / 'state.json'),
                                     'events_sha256': continuation.sha256(parent / 'events.jsonl')}
            queue.state.update(started=time.time() - 35 * 3600, max_hours=36., max_steps=10000)
            queue.hashes = {}
            queue.launcher_hash = continuation.sha256(continuation.LAUNCHER)
            with mock.patch.object(continuation, 'source_hashes', return_value={}):
                with self.assertRaises(continuation.BudgetEnd):
                    continuation.ContinuationQueue._verify(queue, 0, 7200)
                continuation.ContinuationQueue._verify(queue, 0, 3000)

    def test_video_after_training_uses_distinct_operation_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            training = queue._begin('L1_b0', 'training', ['training-command'], 20,
                                    queue.work / 'L1_b0.completion.json', run_name='trained')
            training.update(status='settled', actual_steps=20, uncertain=False,
                            evidence_sha256='frozen-training-evidence')
            queue._save_journal()
            training_before = json.loads(json.dumps(training))
            steps_before = queue.state['environment_steps']

            def execute(operation):
                self.assertEqual(operation['kind'], 'video')
                video = Path(operation['argv'][operation['argv'].index('--video') + 1])
                video.parent.mkdir(parents=True, exist_ok=True)
                video.write_bytes(b'video')
                data = dict(operation_id=operation['id'], environment_steps=7,
                            runtime_passed=True, video_frames=8, source_sha256=queue.hashes)
                Path(operation['output']).write_text(json.dumps(data))
                queue._settle(operation, 7, evidence=data)
                return data

            queue._execute = execute
            with mock.patch.object(continuation, 'WORKSPACE', Path(directory)):
                queue._video('L1_b0', '/runs/model_443.pt', 1)
            video = queue.journal['operations'][queue._operation_id('L1_b0_video')]
            self.assertNotEqual(video['id'], training['id'])
            self.assertEqual(video['label'], 'L1_b0_video')
            self.assertNotEqual(video['log'], training['log'])
            self.assertNotEqual(video['process_record'], training['process_record'])
            self.assertTrue(video['output'].endswith('L1_b0_lesson1.json'))
            self.assertTrue(queue.state['latest_video'].endswith('L1_b0_lesson1.mp4'))
            self.assertEqual(queue.journal['operations'][training['id']], training_before)
            self.assertEqual(queue.state['environment_steps'], steps_before + 7)

    def test_operation_source_inheritance_is_limited_to_reviewed_legacy_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            old = {'old': 'source'}
            queue.state['source_migration'] = dict(
                legacy_operation_ids=['legacy'], old_source_sha256=old,
                old_launcher_sha256='old-launcher')
            legacy = {'id': 'legacy'}
            self.assertEqual(queue._operation_source(legacy), old)
            self.assertEqual(queue._operation_launcher(legacy), 'old-launcher')
            with self.assertRaises(RuntimeError):
                queue._operation_source(dict(legacy, source_sha256=queue.hashes))
            operation, _, _ = self.operation(queue, 'new', 'pass')
            self.assertEqual(queue._operation_source(operation), queue.hashes)
            self.assertEqual(queue._operation_launcher(operation), queue.launcher_hash)
            with self.assertRaises(RuntimeError):
                queue._operation_source({'id': 'unknown'})
            without_source = dict(operation)
            del without_source['source_sha256']
            with self.assertRaises(RuntimeError):
                queue._operation_source(without_source)

    def test_settled_evidence_replacement_is_rejected_without_double_charge(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            operation, output, operation_id = self.operation(queue, 'sealed', 'pass', reserve=20)
            data = dict(operation_id=operation_id, environment_steps=20,
                        runtime_passed=True, source_sha256=queue.hashes)
            output.write_text(json.dumps(data))
            queue._settle(operation, 20, evidence=data)
            steps = queue.state['environment_steps']
            self.assertEqual(queue._execute(operation), data)
            self.assertEqual(queue.state['environment_steps'], steps)
            output.write_text(json.dumps(dict(data, replaced=True)))
            with self.assertRaisesRegex(RuntimeError, '哈希'):
                queue._execute(operation)
            self.assertEqual(queue.state['environment_steps'], steps)

    def test_replayed_preflight_preserves_original_bytes_and_legacy_source(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            old = {'old': 'source'}
            queue.hashes = {'new': 'source'}
            queue.launcher_hash = 'new-launcher'
            queue.state.update(safe_checkpoint='/safe/model.pt', last_actor_hash='candidate')
            labels = ('preflight_functional', 'preflight_spawn', 'preflight_ppo_smoke',
                      'preflight_cost64_hold60')
            kinds = ('functional', 'spawn', 'ppo_smoke', 'functional')
            evidence = {}
            for label, kind, used in zip(labels, kinds, (10, 20, 30, 40)):
                output = queue.work / f'{label}.json'
                operation = queue._begin(label, kind, ['old-command'], 100, output)
                operation.pop('source_sha256')
                operation.pop('launcher_sha256')
                data = dict(operation_id=operation['id'], environment_steps=used,
                            runtime_passed=True, source_sha256=old)
                output.write_text(json.dumps(data))
                queue._settle(operation, used, evidence=data)
                evidence[label] = dict(path=operation['output'], sha256=continuation.sha256(output),
                                       environment_steps=used)
            queue.state['source_migration'] = dict(
                legacy_operation_ids=sorted(queue.journal['operations']),
                old_source_sha256=old, old_launcher_sha256='old-launcher')
            preflight_path = queue.work / 'preflight.json'
            preflight = dict(
                passed=True, source_sha256=old, launcher_sha256='old-launcher',
                parent_state_sha256=queue.state['parent']['state_sha256'], evidence=evidence,
                environment_steps=100, cost64_hold60_elapsed_s=12.5,
                scope='功能/出生净空/真实PPO更新/64环境60秒成本；均非课程通过')
            continuation.atomic_json(preflight_path, preflight)
            digest = continuation.sha256(preflight_path)
            queue.state['preflight_sha256'] = digest
            queue.review = dict(approval_scope='s0b_training', preflight_sha256=digest)
            queue._functional = mock.Mock()
            queue._training = mock.Mock(return_value={'tensor_hashes': {'actor': 'smoke'}})
            queue._exam = mock.Mock(return_value={'report': {'elapsed_s': 12.5}})
            original = preflight_path.read_bytes()
            with mock.patch.object(continuation, 'atomic_json', wraps=continuation.atomic_json) as atomic:
                queue._preflight()
                self.assertFalse(any(call.args[0] == preflight_path for call in atomic.call_args_list))
            self.assertEqual(preflight_path.read_bytes(), original)
            preflight_path.unlink()
            with self.assertRaisesRegex(RuntimeError, '禁止重建'):
                queue._preflight()
            self.assertFalse(preflight_path.exists())

    def test_validation_reserve_covers_two_seeds_and_long_diagnostics(self):
        self.assertEqual(continuation.FULL_EXAM_RESERVE, 6_213_600)
        self.assertEqual(continuation.DEFAULT_RESERVE, 439_200)
        self.assertEqual(continuation.DIAGNOSTIC_RESERVE, 15_127_200)
        self.assertEqual(continuation.TRAINING_RESERVE, 37_355_520)


class ParentContinuationTests(unittest.TestCase):
    def fixture(self, directory, scope='preflight_only'):
        workspace = Path(directory) / 'workspace'
        root = workspace / 'worktree'
        parent = workspace / 'results/queues/parent'
        work = workspace / 'results/queues/child'
        for path in (root, parent, workspace / 'tmp', workspace / 'bin'):
            path.mkdir(parents=True, exist_ok=True)
        (root / 'source.py').write_text('# frozen\n')
        launcher = workspace / 'bin/bl-train'
        launcher.write_text('#!/bin/sh\n')
        checkpoint = workspace / 'runs/model_348.pt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'frozen-checkpoint')
        parent_state = dict(phase='awaiting_independent_stage_review', blocked_lesson=1,
                            pid=99999999, start_ticks='1', started=1000., max_steps=1000000,
                            max_hours=36., environment_steps=100, preflight_steps=10,
                            evaluation_steps=20, video_steps=3, safe_checkpoint=str(checkpoint),
                            last_actor_hash='actor-hash')
        (parent / 'state.json').write_text(json.dumps(parent_state))
        (parent / 'events.jsonl').write_text('{}\n')
        parent_review = dict(path=str(parent), state_sha256=continuation.sha256(parent / 'state.json'),
                             events_sha256=continuation.sha256(parent / 'events.jsonl'),
                             checkpoint=str(checkpoint), checkpoint_sha256=continuation.sha256(checkpoint))
        review = dict(status='approved', approved_lessons=[1], approval_scope=scope,
                      source_sha256={'source.py': continuation.sha256(root / 'source.py')},
                      launcher_sha256=continuation.sha256(launcher), parent=parent_review,
                      gate=dict(max_bad_streak_s=.2, max_hold_error_m=.3, regression_max_drop=.02,
                                seeds=[71111, 72011], holds=[6., 20., 60.], default_hold_s=6.,
                                diagnostic_holds_s=[120., 300.]))
        review_path = Path(directory) / 'review.json'
        review_path.write_text(json.dumps(review))
        return workspace, root, parent, work, launcher, review_path

    def test_inherits_absolute_budget_and_registers_only_one_child(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace, root, parent, work, launcher, review_path = self.fixture(directory)
            args = argparse_namespace(parent, work, review_path)
            patches = dict(ROOT=root, WORKSPACE=workspace, LAUNCHER=launcher,
                           REGISTRY=workspace / 'results/queues/registry.json')
            with mock.patch.multiple(continuation, **patches), \
                 mock.patch.object(continuation, 'source_hashes', return_value={'source.py': continuation.sha256(root / 'source.py')}), \
                 mock.patch.object(continuation.subprocess, 'check_output', return_value=''):
                queue = continuation.ContinuationQueue(args)
                self.assertEqual(queue.state['started'], 1000.)
                self.assertEqual(queue.state['max_steps'], 1000000)
                self.assertEqual(queue.state['serial'], 8)
                self.assertEqual(queue.state['block'], 3)
                self.assertEqual(queue.state['base_ledger']['training_steps'], 67)
                queue.lock.close()
                with self.assertRaises(RuntimeError):
                    continuation.ContinuationQueue(argparse_namespace(parent, work.with_name('child2'), review_path))

    def test_first_training_launch_without_preflight_stage_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace, root, parent, work, launcher, review_path = self.fixture(directory, scope='s0b_training')
            patches = dict(ROOT=root, WORKSPACE=workspace, LAUNCHER=launcher,
                           REGISTRY=workspace / 'results/queues/registry.json')
            with mock.patch.multiple(continuation, **patches), \
                 mock.patch.object(continuation, 'source_hashes', return_value={'source.py': continuation.sha256(root / 'source.py')}):
                with self.assertRaisesRegex(RuntimeError, '预检'):
                    continuation.ContinuationQueue(argparse_namespace(parent, work, review_path))


def argparse_namespace(parent, work, review):
    from argparse import Namespace
    return Namespace(parent=parent, work=work, review=review, recover=False)


if __name__ == '__main__':
    unittest.main()
