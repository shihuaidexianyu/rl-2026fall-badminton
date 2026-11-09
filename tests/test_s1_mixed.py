"""S1混合分布、训练证据和续接门禁的离线测试；不启动Isaac。"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/rsl_rl'))
import pipeline_exam
import queue_s1_continuation as continuation

SPEC_PATH = (ROOT / 'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/'
             'badmintonlab_game/pipeline_spec.py')
SPEC = importlib.util.spec_from_file_location('s1_mixed_spec_test', SPEC_PATH)
spec = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = spec
SPEC.loader.exec_module(spec)


class ReplayDistributionTests(unittest.TestCase):
    def test_frozen_s1a_mixture_is_80_5_15(self):
        self.assertEqual(spec.replay_weight_dict(2), {'0': .05, '1': .15, '2': .8})
        for lesson in (2, 3, 4):
            self.assertAlmostEqual(sum(spec.replay_weight_dict(lesson).values()), 1.)
            self.assertEqual(spec.replay_weight_dict(lesson)['0'], .05)
            self.assertEqual(spec.replay_weight_dict(lesson)['1'], .15)
        for lesson in (0, 1, 5):
            with self.subTest(lesson=lesson), self.assertRaises(ValueError):
                spec.replay_weight_dict(lesson)

    def test_actual_sampler_covers_only_approved_lessons(self):
        torch.manual_seed(991)
        sampled = spec.sample_replay_lessons(2, 20000, 'cpu')
        counts = torch.bincount(sampled, minlength=len(spec.LESSONS))
        self.assertTrue(all(counts[index] > 0 for index in (0, 1, 2)))
        self.assertTrue(all(counts[index] == 0 for index in range(3, len(spec.LESSONS))))
        frequencies = counts[:3].float() / len(sampled)
        self.assertTrue(torch.allclose(frequencies, torch.tensor([.05, .15, .8]), atol=.015))

    def test_time_response_fixture_rewrites_all_derived_fields(self):
        rows = pipeline_exam.time_response_fixture(.5)
        self.assertEqual(len(rows), 720)
        self.assertTrue(all(row['command_count'] == 2 and not row['pure_hold'] for row in rows))
        self.assertTrue(all(row['direction'] == 4 and row['band'] == 0 for row in rows))
        self.assertTrue(all(row['category'] == index % 3 for index, row in enumerate(rows)))
        self.assertTrue(all(row['target'] == [-2.95, 0.] for row in rows))

    def test_replay_is_exact_functional_only_mode(self):
        pipeline_exam.validate_replay_mode(True, True, None, False, False, None)
        for args in (
            (False, True, None, False, False, None),
            (True, True, 'video.mp4', False, False, None),
            (True, True, None, True, False, None),
            (True, True, None, False, True, None),
            (True, True, None, False, False, 'exam.spec.json'),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                pipeline_exam.validate_replay_mode(*args)

    def test_mobile_exam_reservation_uses_real_process_limit(self):
        self.assertEqual(continuation.mobile_exam_reserve(), 10_803_600)
        self.assertEqual(continuation.fixed_exam_reserve(60.), 2_163_600)


class QueueFixture:
    def make_queue(self, directory):
        queue = continuation.S1ContinuationQueue.__new__(continuation.S1ContinuationQueue)
        queue.work = Path(directory)
        queue.state_path = queue.work / 'state.json'
        queue.journal_path = queue.work / 'operations.json'
        queue.parent_state = {'serial': 9, 'block': 4, 'last_actor_hash': 'parent-actor'}
        queue.state = {
            'version': 'pipeline_v4_s1_mixed_continuation_v1', 'lesson': 2,
            'base_ledger': dict(preflight_steps=2, training_steps=5, evaluation_steps=3,
                                video_steps=1, failed_reservation_steps=0),
            'parent': {'state_sha256': 'parent-hash'}, 'environment_steps': 11,
            'started': time.time(), 'max_hours': 36., 'max_steps': 10**10,
            'serial': 9, 'block': 4, 'safe_checkpoint': '/safe/model_443.pt',
            'checkpoint_actor_hashes': {'/safe/model_443.pt': 'parent-actor'},
            'exam_history': [],
        }
        queue.journal = {'version': 1, 'operations': {}}
        queue._children = {}
        queue.hashes = {'test': 'source'}
        queue.launcher_hash = 'launcher'
        queue._verify = lambda reserve=0, wall_reserve=0: None
        queue._event = lambda phase, **data: None
        queue._reconcile()
        return queue

    def training_data(self, queue, candidate, final_actor='candidate-actor'):
        replay = {
            'enabled': True, 'current_lesson': 2,
            'expected_reset_weights': {'0': .05, '1': .15, '2': .8},
            'reset_counts': {str(i): 0 for i in range(len(spec.LESSONS))},
            'environment_steps': {str(i): 0 for i in range(len(spec.LESSONS))},
        }
        replay['reset_counts'].update({'0': 5, '1': 15, '2': 80})
        replay['environment_steps'].update({'0': 50, '1': 150, '2': 800})
        return {
            'operation_id': 'training-op', 'pipeline_lesson': 2, 'pipeline_replay': True,
            'pipeline_replay_report': replay, 'source_sha256': queue.hashes,
            'resume_source': '/safe/model_443.pt', 'initial_tensor_hashes': {'actor': 'parent-actor'},
            'tensor_hashes': {'actor': final_actor}, 'actor_changed_since_start': True,
            'completed_updates_this_process': 95, 'hold_revision': {},
            'runtime_provenance': {'root': str(continuation.ROOT)},
            'environment_steps_this_process': 1000, 'checkpoint': str(candidate), 'state': 'completed',
        }


class TrainingEvidenceTests(QueueFixture, unittest.TestCase):
    def test_training_seed_and_block_are_derived_and_replayable(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue._execute = lambda operation: {'checkpoint': '/runs/candidate.pt'}
            queue._validate_training = lambda *args: None
            queue._training('L2_b0', '/safe/model_443.pt')
            operation = queue.journal['operations'][queue._operation_id('L2_b0')]
            first = list(operation['argv'])
            queue._training('L2_b0', '/safe/model_443.pt')
            self.assertEqual(operation['argv'], first)
            self.assertEqual(first[first.index('--seed') + 1], '44010')
            self.assertIn('env.pipeline_lesson=2', first)
            self.assertIn('env.pipeline_replay=true', first)
            self.assertEqual(operation['global_block'], 5)
            self.assertEqual(queue.state['serial'], 10)
            self.assertEqual(queue.state['block'], 5)

    def test_real_training_validation_requires_mixed_samples_and_actor_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = workspace / 'worktree'
            candidate = workspace / 'runs/run/model_95.pt'
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b'candidate')
            with mock.patch.multiple(continuation, ROOT=root, WORKSPACE=workspace):
                queue = self.make_queue(workspace)
                operation = {'id': 'training-op', 'kind': 'training', 'source_sha256': queue.hashes}
                data = self.training_data(queue, candidate)
                queue._save_journal = lambda: None
                queue._validate_training(data, operation, '/safe/model_443.pt', 95)
                self.assertTrue(operation['training_validated'])
                self.assertEqual(queue.state['last_actor_hash'], 'candidate-actor')

                for mutate in (
                    lambda d: d['pipeline_replay_report']['reset_counts'].update({'0': 0}),
                    lambda d: d['pipeline_replay_report']['environment_steps'].update({'1': 0}),
                    lambda d: d['pipeline_replay_report'].update(expected_reset_weights={'0': .1, '1': .1, '2': .8}),
                    lambda d: d.update(pipeline_replay=False),
                    lambda d: d.update(initial_tensor_hashes={'actor': 'wrong-parent'}),
                    lambda d: d['pipeline_replay_report']['environment_steps'].update({'2': 799}),
                ):
                    with self.subTest(mutate=mutate):
                        fresh = self.make_queue(workspace)
                        fresh._save_journal = lambda: None
                        altered = self.training_data(fresh, candidate)
                        mutate(altered)
                        op = {'id': 'training-op', 'kind': 'training', 'source_sha256': fresh.hashes}
                        with self.assertRaises(RuntimeError):
                            fresh._validate_training(altered, op, '/safe/model_443.pt', 95)

    def test_duplicate_actor_and_validated_replay_have_distinct_behaviour(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = workspace / 'worktree'
            candidate = workspace / 'runs/run/model_95.pt'
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b'candidate')
            with mock.patch.multiple(continuation, ROOT=root, WORKSPACE=workspace):
                queue = self.make_queue(workspace)
                queue._save_journal = lambda: None
                operation = {'id': 'training-op', 'kind': 'training', 'source_sha256': queue.hashes}
                data = self.training_data(queue, candidate)
                queue._validate_training(data, operation, '/safe/model_443.pt', 95)
                queue._validate_training(data, operation, '/safe/model_443.pt', 95)

                other = workspace / 'runs/other/model_95.pt'
                other.parent.mkdir(parents=True)
                other.write_bytes(b'other')
                duplicate = self.training_data(queue, other)
                new_operation = {'id': 'other-op', 'kind': 'training', 'source_sha256': queue.hashes}
                with self.assertRaisesRegex(RuntimeError, '完全重复'):
                    queue._validate_training(duplicate, new_operation, '/safe/model_443.pt', 95)


class ExamValidationTests(QueueFixture, unittest.TestCase):
    def make_report(self, directory, time_pairs=True):
        queue = self.make_queue(directory)
        label = 'time_response' if time_pairs else 'movement'
        tasks = pipeline_exam.time_response_fixture(.5) if time_pairs else pipeline_exam.fixture(.5)
        kind = 'time_response' if time_pairs else 'movement'
        pose, yaw = (0., 0.) if time_pairs else (1., 3.141592653589793)
        manifest_rows = []
        result_rows = []
        for index, task in enumerate(tasks):
            pending = not task['pure_hold']
            manifest_rows.append(dict(id=index, start=task['start'], stand_target=task['start'],
                                      initial_pose_scale=pose, initial_yaw_range=yaw,
                                      requested_hold_s=None if pending else 6.,
                                      window_pending_commands=pending,
                                      preregistered_task=task))
            result_rows.append(dict(id=index, planned_commands=0 if task['pure_hold'] else 2,
                                    success=False, fall=False, unfinished=True, window_complete=False,
                                    elapsed=0., hold_total_steps=0))
        spec = dict(exam_id='exam-op', lesson=2, seed=73091, hold_s=0., checkpoint='/runs/candidate.pt',
                    checkpoint_sha256='c' * 64, source_sha256=queue.hashes,
                    policy_interface='unified_command_206_238_v4', exam_kind=kind, time_pairs=time_pairs,
                    manifest_path=str(queue.work / f'{label}.manifest.json'))
        (queue.work / f'{label}.spec.json').write_text(json.dumps(spec))
        manifest = dict(exam_id='exam-op', rows=manifest_rows)
        Path(spec['manifest_path']).write_text(json.dumps(manifest))
        manifest_hash = continuation.sha256(spec['manifest_path'])
        report = dict(spec, manifest_path=None, manifest_sha256=manifest_hash, manifest=tasks,
                      runtime_passed=True, functional_only=False, zero_action=False, diagnostic_only=False,
                      rows=result_rows, commands=[], groups={},
                      metrics=dict(trials=720, success_rate=0., fall_rate=0., unfinished_rate=1.),
                      curriculum_passed=False)
        report.pop('manifest_path')
        return queue, label, report, manifest

    def test_time_response_zero_pose_is_explicitly_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, label, report, _ = self.make_report(directory, time_pairs=True)
            budget = float(spec.time_budget(torch.tensor([.4]), torch.tensor([0]), torch.tensor([.5]))[0])
            report['commands'] = [dict(id=0, command_index=1, target=[-2.95, 0.], category=0,
                                       direction=4, planned_direction=4, distance=.4,
                                       budget=budget, budget_fraction=.5)]
            validated = queue._validate_exam(label, report, False)
            self.assertEqual(validated['exam_kind'], 'time_response')

    def test_normal_movement_requires_full_pose_and_time_response_requires_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            for time_pairs, wrong_pose in ((False, 0.), (True, 1.)):
                with self.subTest(time_pairs=time_pairs):
                    queue, label, report, manifest = self.make_report(directory, time_pairs)
                    manifest['rows'][0]['initial_pose_scale'] = wrong_pose
                    Path(queue.work / f'{label}.manifest.json').write_text(json.dumps(manifest))
                    report['manifest_sha256'] = continuation.sha256(queue.work / f'{label}.manifest.json')
                    with self.assertRaisesRegex(RuntimeError, '出生姿态'):
                        queue._validate_exam(label, report, False)

    def test_manifest_pending_window_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, label, report, manifest = self.make_report(directory, time_pairs=True)
            manifest['rows'][0]['requested_hold_s'] = 6.
            Path(queue.work / f'{label}.manifest.json').write_text(json.dumps(manifest))
            report['manifest_sha256'] = continuation.sha256(queue.work / f'{label}.manifest.json')
            with self.assertRaisesRegex(RuntimeError, '必须使用null'):
                queue._validate_exam(label, report, False)
        with tempfile.TemporaryDirectory() as directory:
            queue, label, report, manifest = self.make_report(directory, time_pairs=False)
            pure = next(row for row, task in zip(manifest['rows'], report['manifest']) if task['pure_hold'])
            pure['requested_hold_s'] = None
            Path(queue.work / f'{label}.manifest.json').write_text(json.dumps(manifest))
            report['manifest_sha256'] = continuation.sha256(queue.work / f'{label}.manifest.json')
            with self.assertRaisesRegex(RuntimeError, '有限正数'):
                queue._validate_exam(label, report, False)

    def test_second_command_actual_direction_may_follow_real_root(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, label, report, _ = self.make_report(directory, True)
            budget = float(spec.time_budget(torch.tensor([.4]), torch.tensor([0]), torch.tensor([.5]))[0])
            report['commands'] = [dict(id=0, command_index=2, target=[-3.35, 0.], category=0,
                                       direction=5, planned_direction=0, distance=.4,
                                       budget=budget, budget_fraction=.5)]
            queue._validate_exam(label, report, False)
            report['commands'][0]['planned_direction'] = 5
            with self.assertRaisesRegex(RuntimeError, '计划移动方向'):
                queue._validate_exam(label, report, False)

    def test_manifest_command_count_and_actual_target_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, label, report, manifest = self.make_report(directory, True)
            manifest['rows'][719]['preregistered_task']['command_count'] = 0
            report['manifest'][719]['command_count'] = 0
            Path(queue.work / f'{label}.manifest.json').write_text(json.dumps(manifest))
            report['manifest_sha256'] = continuation.sha256(queue.work / f'{label}.manifest.json')
            with self.assertRaisesRegex(RuntimeError, '计划指令数'):
                queue._validate_exam(label, report, False)

        with tempfile.TemporaryDirectory() as directory:
            queue, label, report, _ = self.make_report(directory, True)
            report['commands'] = [dict(id=0, command_index=1, target=[-3.35, 0.], category=0,
                                       direction=4, distance=.4, budget=1.)]
            with self.assertRaisesRegex(RuntimeError, '实际发行目标'):
                queue._validate_exam(label, report, False)


class RecoveryRegressionTests(QueueFixture, unittest.TestCase):
    def test_preflight_replay_stays_on_parent_safe_after_promotion(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.state['parent']['checkpoint'] = '/safe/model_443.pt'
            queue.state['safe_checkpoint'] = '/safe/model_443.pt'
            queue.review = {}
            seen = []

            def settle(label, kind, argv, data):
                output = queue.work / f'{label}.json'
                operation = queue._begin(label, kind, argv, 100, output)
                data.update(operation_id=operation['id'], environment_steps=7,
                            runtime_passed=True, source_sha256=queue.hashes)
                output.write_text(json.dumps(data))
                queue._settle(operation, 7, evidence=data)
                return data

            queue._functional = lambda label, spawn=False: settle(label, 'spawn' if spawn else 'functional',
                                                                  [label], {})
            def training(label, checkpoint, smoke=False):
                seen.append(checkpoint)
                return settle(label, 'ppo_smoke', ['--checkpoint', checkpoint], {})
            queue._training = training
            def exam(label, checkpoint, *args, **kwargs):
                seen.append(checkpoint)
                data = settle(label, 'functional', ['--checkpoint', checkpoint], {'elapsed_s': 12.})
                return {'report': data}
            queue._exam = exam
            queue._preflight()
            original = (queue.work / 'preflight.json').read_bytes()
            queue.state['safe_checkpoint'] = '/runs/promoted/model_95.pt'
            queue._preflight()
            self.assertEqual(seen, ['/safe/model_443.pt'] * 4)
            self.assertEqual((queue.work / 'preflight.json').read_bytes(), original)

    def test_promoted_crash_recovery_only_finishes_video_and_stage_review(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.state.update(phase='promoted', safe_checkpoint='/runs/promoted/model_95.pt',
                               pending_stage_review=dict(lesson=2, blocked_lesson=3, label='L2_b0',
                                                         checkpoint='/runs/promoted/model_95.pt'))
            queue._preflight = lambda: None
            queue._require_launch_approval = lambda: True
            queue._training = mock.Mock(side_effect=AssertionError('不得重放训练'))
            videos = []
            queue._video = lambda label, checkpoint, lesson: videos.append((label, checkpoint, lesson))
            queue._event = lambda phase, **data: queue.state.update(phase=phase, **data)
            queue.run()
            self.assertEqual(videos, [('L2_b0_passed', '/runs/promoted/model_95.pt', 2)])
            queue._training.assert_not_called()
            self.assertEqual(queue.state['phase'], 'awaiting_independent_stage_review')
            self.assertEqual(queue.state['blocked_lesson'], 3)


class InterfaceRecoveryTests(QueueFixture, unittest.TestCase):
    def test_interface_reexport_contract_is_explicit(self):
        terms = (ROOT / 'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/'
                 'badmintonlab_game/pipeline_terms.py').read_text()
        cfg = (ROOT / 'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/'
               'badmintonlab_game/pipeline_cfg.py').read_text()
        self.assertIn('INTERFACE as INTERFACE', terms)
        self.assertIn('critic_interface_version=terms.INTERFACE', cfg)

    def test_interface_fault_migration_preserves_failed_operation_and_uses_v2(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue.recover = True
            queue.review_path = queue.work / 'recovery_review.json'
            queue.review_path.write_text('{"review": true}')
            root = queue.work / 'root'
            names = [
                'scripts/rsl_rl/queue_s1_continuation.py',
                'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/pipeline_terms.py',
            ]
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            old = {name: 'old-' + name for name in names}
            new = {name: 'new-' + name for name in names}
            queue.hashes = new
            queue.state.update(
                phase='failed_stop', source_sha256=old, launcher_sha256='launcher',
                error=repr(RuntimeError(
                    '操作退出但没有可审计输出；日志:check_pipeline.py", line 38\n'
                    "AttributeError: module 'badmintonlab_game.tasks.manager_based.badmintonlab_game."
                    "pipeline_terms' has no attribute 'INTERFACE'")),
                checkpoint='/safe/model_443.pt', best_checkpoint='/safe/model_443.pt',
                last_actor_hash='parent-actor', exam_history=[], latest_exam=None, latest_video=None,
                active_label='preflight_s1_mixed_functional', active_operation='failed-op',
                preflight_steps=2, training_steps=5, evaluation_steps=3, video_steps=1,
                failed_reservation_steps=52480, operations_settled=1,
            )
            queue.state['environment_steps'] = 52502
            self.assertIn("\\'INTERFACE\\'", queue.state['error'])
            previous = queue.work / 'preflight_review.json'
            previous.write_text('{"old": true}')
            queue.state['review_sha256'] = continuation.sha256(previous)
            output = queue.work / 'preflight_s1_mixed_functional.exam.json'
            log = queue.work / 'preflight_s1_mixed_functional.log'
            log.write_text("AttributeError: module 'badmintonlab_game.tasks.manager_based.badmintonlab_game.pipeline_terms' has no attribute 'INTERFACE'")
            operation = dict(id='failed-op', label='preflight_s1_mixed_functional', kind='functional',
                             status='settled', uncertain=True, actual_steps=52480, reserve_steps=52480,
                             source_sha256=old, output=str(output), log=str(log))
            queue.journal = {'version': 1, 'operations': {'failed-op': operation}}
            queue.journal_path.write_text(json.dumps(queue.journal))
            queue.state_path.write_text(json.dumps(queue.state))
            (queue.work / 'events.jsonl').write_text('{}\n')
            invariant_names = {
                'started', 'max_steps', 'max_hours', 'base_ledger', 'environment_steps',
                'preflight_steps', 'training_steps', 'evaluation_steps', 'video_steps',
                'failed_reservation_steps', 'operations_settled', 'serial', 'block', 'checkpoint',
                'safe_checkpoint', 'best_checkpoint', 'last_actor_hash', 'checkpoint_actor_hashes',
                'exam_history', 'latest_exam', 'latest_video', 'active_label', 'active_operation',
            }
            invariants = {name: queue.state.get(name) for name in invariant_names}
            new_label = 'preflight_s1_mixed_functional_v2'
            migration = dict(
                kind='s1_preflight_missing_interface_reexport_v1', child_queue=str(queue.work),
                failed_state_sha256=continuation.sha256(queue.state_path),
                failed_journal_sha256=continuation.sha256(queue.journal_path),
                failed_events_sha256=continuation.sha256(queue.work / 'events.jsonl'),
                previous_review_path=str(previous), previous_review_sha256=continuation.sha256(previous),
                old_source_sha256=old, new_source_sha256=new,
                old_launcher_sha256='launcher', new_launcher_sha256='launcher',
                state_invariants=invariants, legacy_operation_ids=['failed-op'],
                expected_new_functional=dict(label=new_label, operation_id=queue._operation_id(new_label),
                                             output=str(queue.work / f'{new_label}.exam.json')),
            )
            journal_before = queue.journal_path.read_bytes()
            with mock.patch.object(continuation, 'ROOT', root):
                queue._apply_source_migration(migration)
            self.assertEqual(queue.state['source_sha256'], new)
            self.assertEqual(queue.state['source_migration'], migration)
            self.assertEqual(queue.journal_path.read_bytes(), journal_before)
            self.assertTrue(queue.journal['operations']['failed-op']['uncertain'])
            self.assertFalse(output.exists())
            queue._functional = mock.Mock(side_effect=RuntimeError('stop-after-label'))
            with self.assertRaisesRegex(RuntimeError, 'stop-after-label'):
                queue._preflight()
            self.assertEqual(queue._functional.call_args.args[0], new_label)


class ReviewAndGateTests(QueueFixture, unittest.TestCase):
    def test_review_is_limited_to_s1a_and_s0b_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / 'parent'
            parent.mkdir()
            checkpoint = Path(directory) / 'model_443.pt'
            checkpoint.write_bytes(b'safe')
            (parent / 'events.jsonl').write_text('{}\n')
            parent_state = dict(phase='awaiting_independent_stage_review', blocked_lesson=2,
                                pid=99999999, start_ticks='1', safe_checkpoint=str(checkpoint))
            (parent / 'state.json').write_text(json.dumps(parent_state))
            queue = continuation.S1ContinuationQueue.__new__(continuation.S1ContinuationQueue)
            queue.parent = parent
            queue.work = Path(directory) / 'child'
            queue.parent_state = parent_state
            queue.hashes = {'source': 'hash'}
            queue.launcher_hash = 'launcher'
            queue._baseline_evidence = lambda: {}
            queue.review = dict(
                status='approved', approved_lessons=[2], child_queue=str(queue.work),
                approval_scope='preflight_only', source_sha256=queue.hashes,
                launcher_sha256=queue.launcher_hash, gate=continuation.s1_gate(),
                baseline_evidence={},
                parent=dict(path=str(parent), state_sha256=continuation.sha256(parent / 'state.json'),
                            events_sha256=continuation.sha256(parent / 'events.jsonl'),
                            checkpoint=str(checkpoint), checkpoint_sha256=continuation.sha256(checkpoint)),
            )
            queue._validate_review_and_parent()
            for mutate in (
                lambda r: r.update(approved_lessons=[1]),
                lambda r: r.update(approved_lessons=[2, 3]),
                lambda r: r['gate']['replay_weights'].update({'0': .1}),
                lambda r: r.update(child_queue='/another/child'),
            ):
                with self.subTest(mutate=mutate):
                    altered = copy.deepcopy(queue.review)
                    mutate(altered)
                    queue.review = altered
                    with self.assertRaises(RuntimeError):
                        queue._validate_review_and_parent()

    def make_gate_queue(self, directory, regression_passed):
        queue = self.make_queue(directory)
        queue.state.update(safe_checkpoint='/safe/model_443.pt', best_checkpoint='/safe/model_443.pt',
                           checkpoint='/safe/model_443.pt', max_hours=36., started=time.time())
        queue._preflight = lambda: None
        queue._require_launch_approval = lambda: True
        queue._verify = lambda reserve=0, wall_reserve=0: None
        queue._video = lambda *args: None
        queue._exam = lambda label, checkpoint, lesson, seed, hold, **kwargs: {
            'curriculum_passed': True,
            'time_response': {'pass': True},
        }
        queue._regression = lambda *args: {'passed': regression_passed}
        events = []
        def event(phase, **data):
            events.append(phase)
            queue.state.update(phase=phase, **data)
        queue._event = event
        def train(label, checkpoint):
            candidate = f'/runs/{label}.pt'
            queue.state['checkpoint_actor_hashes'][candidate] = label + '-actor'
            return {'checkpoint': candidate, 'pipeline_replay_report': {'enabled': True}}
        queue._training = train
        return queue, events

    def test_any_regression_failure_never_promotes_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, events = self.make_gate_queue(directory, regression_passed=False)
            queue.run()
            self.assertEqual(queue.state['safe_checkpoint'], '/safe/model_443.pt')
            self.assertEqual(queue.state['phase'], 'lesson_budget_exhausted')
            self.assertNotIn('promoted', events)
            self.assertEqual(events.count('block_failed'), 3)

    def test_all_gates_pass_promotes_only_s1a_and_stops_at_s1b(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, events = self.make_gate_queue(directory, regression_passed=True)
            queue.run()
            self.assertEqual(queue.state['safe_checkpoint'], '/runs/L2_b0.pt')
            self.assertEqual(queue.state['phase'], 'awaiting_independent_stage_review')
            self.assertEqual(queue.state['blocked_lesson'], 3)
            self.assertIn('promoted', events)
            self.assertEqual(events.count('trained'), 1)


if __name__ == '__main__':
    unittest.main()
