"""严格准备队列边界：原账本、零事件、单候选、完整后续成本；不启动仿真。"""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl'))
import queue_s0c_recovery as old
import queue_strict_hold_warmup as q


def resource(video=False):
    phases = dict(startup=1., construction=1., simulation=1., reward_analysis_and_write=1.)
    if video:
        phases.update(encoding=1., video_validation_and_write=1.)
    return dict(resources_valid=True, sample_count=3, sampling_errors=[], gpu_sample_count=3,
        peak_gpu_process_memory_bytes=123, peak_rss_bytes=456, minimum_free_disk_bytes=10**12,
        sampled_peak_process_cpu_percent=100., elapsed_s=5., phase_seconds=phases)


def strict_exam(window=20, count=192, seed=71311):
    row = dict(success=True, fall=False, unfinished=False, administrative_truncation=False,
        reason=0, elapsed_s=window+1., hold_start_tick=50, hold_steps=window*50,
        hold_good_steps=window*50, hold_denominator=window*50, max_nonrecovery_bad_ticks=0,
        max_nonrecovery_drift=.1, events=[], sent=False, physical_ticks=0,
        perturbation_count=0, recovery_event_count=0, recovery_reward=0.)
    return dict(runtime_passed=True, strict_hold_warmup=True, curriculum_passed=False,
        safe_promotion_allowed=False, warmup_passed=True, window_s=window, seed=seed,
        rows=[dict(row, id=i, source_fixture_id=i) for i in range(count)], mode='exam',
        environment_steps=q.strict_reserve('exam', count, window), resource_cost=resource())


def profile_report(count=16384, updates=8, strict=True):
    return dict(state='completed', completed_updates_this_process=updates,
        environment_steps_this_process=count*24*updates, actor_changed_since_start=True,
        recovery_report=dict(strict_hold_warmup=strict), elapsed_seconds=16., training_pid=42)


def memory():
    return dict(training_pid=42, peak_gpu_process_memory_bytes=10, peak_rss_bytes=20,
        sample_count=3, errors=[])


def warmup_measurements():
    data = {}
    for seed in q.SEEDS:
        for window in q.SPEC.WINDOWS:
            data[f'strict_{seed}_{window}'] = dict(wall_s=20., report=strict_exam(window, seed=seed))
    for lesson, window in ((0, 6), (1, 6), (1, 20), (1, 60)):
        data[f'old_{lesson}_{window}'] = dict(wall_s=10., report=dict(lesson=lesson,
            rows=[{}]*720, environment_steps=q.fixed_exam_reserve(float(window))))
    data['rewards'] = dict(wall_s=5., report=dict(resource_cost=resource()))
    data['video'] = dict(wall_s=5., report=dict(resource_cost=resource(True), video_sha256='actual'))
    data['smoke'] = dict(wall_s=20., report=profile_report(512, 32))
    data['profile'] = dict(wall_s=30., report=profile_report(), resources=memory())
    data['checkpoint_io'] = dict(wall_s=2., report=dict(write_fsync_s=.5, read_hash_s=.5, checkpoint_bytes=1024))
    return data


def future_measurements():
    data = {}
    for seed in q.SEEDS:
        for window in q.SPEC.WINDOWS:
            data[f'recovery_{seed}_{window}'] = dict(wall_s=20., report=dict(mode='exam',
                seed=seed, window_s=window, rows=[{}]*960, resource_cost=resource(),
                environment_steps=q.check_reserve('exam', 960, window)))
    for seed in (71111, 72011):
        for lesson, window in ((0, 6), (1, 6), (1, 20), (1, 60)):
            data[f'old_{seed}_{lesson}_{window}'] = dict(wall_s=10., report=dict(lesson=lesson,
                seed=seed, hold_s=window, rows=[{}]*720, environment_steps=q.fixed_exam_reserve(float(window))))
    for i in range(11):
        data[f'video_{i}'] = dict(wall_s=5., report=dict(resource_cost=resource(True), video_sha256='actual'))
    data['smoke'] = dict(wall_s=20., report=profile_report(512, 32, False))
    data['profile'] = dict(wall_s=30., report=profile_report(strict=False), resources=memory())
    data['checkpoint_io'] = dict(wall_s=2., report=dict(write_fsync_s=.5, read_hash_s=.5, checkpoint_bytes=1024))
    return data


class ExamTests(unittest.TestCase):
    def test_runtime_is_distinct_from_warmup_and_formal_curriculum(self):
        data = strict_exam()
        self.assertTrue(q.validate_strict_exam(data)['passed'])
        data['curriculum_passed'] = True
        with self.assertRaises(RuntimeError):
            q.validate_strict_exam(data)

    def test_191_of_192_threshold_preserves_failure_tail_denominator(self):
        data = strict_exam()
        data['rows'][0].update(success=False, reason=2, elapsed_s=1., hold_start_tick=-1,
            hold_steps=0, hold_good_steps=0)
        self.assertTrue(q.validate_strict_exam(data)['passed'])
        data['rows'][1].update(success=False, reason=2, elapsed_s=1., hold_start_tick=-1,
            hold_steps=0, hold_good_steps=0)
        data['warmup_passed'] = False
        self.assertFalse(q.validate_strict_exam(data)['passed'])
        data['rows'][1]['hold_denominator'] -= 1
        with self.assertRaisesRegex(RuntimeError, '分母'):
            q.validate_strict_exam(data)

    def test_no_recovery_events_or_pretend_no_push_are_accepted(self):
        for changes in ({'events': [{'success': True}]}, {'sent': True}, {'physical_ticks': 1},
                        {'perturbation_count': 1}, {'recovery_event_count': 1}, {'recovery_reward': 1.}):
            data = strict_exam(); data['rows'][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                q.validate_strict_exam(data)

    def test_actual_full_success_window_and_unique_first_trials_required(self):
        for changes in ({'elapsed_s': 20.}, {'hold_steps': 999}, {'fall': True},
                        {'unfinished': True}, {'administrative_truncation': True}, {'id': 1}):
            data = strict_exam(); data['rows'][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                q.validate_strict_exam(data)

    def test_false_pass_flag_cannot_override_raw_rows(self):
        data = strict_exam(); data['warmup_passed'] = False
        with self.assertRaises(RuntimeError):
            q.validate_strict_exam(data)


class CostTests(unittest.TestCase):
    def test_prepare_budget_includes_one_complete_subsequent_s0c_without_executing_it(self):
        cost = q.warmup_step_budget()
        self.assertEqual(cost['training'], 117_964_800)
        self.assertEqual(cost['failure_fixture_replay'], 6600)
        self.assertEqual(cost['warmup_total'], 127_776_200)
        self.assertEqual(cost['subsequent_s0c_block'], 59_771_520)
        self.assertEqual(cost['total'], 187_547_720)

    def test_same_source_complete_future_evidence_is_mandatory(self):
        data = future_measurements()
        cost = q.future_s0c_cost(data)
        self.assertFalse(cost['executed'])
        self.assertEqual(cost['environment_step_reserve'], 59_771_520)
        self.assertEqual(cost['recovery_exam_seconds'], 80.)
        self.assertEqual(cost['old_exam_seconds'], 80.)
        self.assertEqual(cost['video_seconds'], 55.)
        for key in data:
            modified = dict(data); del modified[key]
            with self.subTest(missing=key), self.assertRaisesRegex(RuntimeError, '同源'):
                q.future_s0c_cost(modified)

    def test_192_or_strict_or_zero_force_cannot_replace_real_future_960(self):
        for change in ({'rows': [{}]*192}, {'strict_hold_warmup': True}, {'no_push': True}, {'seed': 999}):
            data = future_measurements(); data['recovery_71311_20']['report'].update(change)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                q.future_s0c_cost(data)

    def test_warmup_runtime_failed_capability_is_still_valid_cost_evidence(self):
        data = warmup_measurements()
        report = data['strict_71311_20']['report']
        for row in report['rows'][:4]:
            row.update(success=False, reason=2, elapsed_s=1., hold_start_tick=-1, hold_steps=0, hold_good_steps=0)
        report['warmup_passed'] = False
        cost = q.warmup_cost(data)
        self.assertEqual(cost['training_seconds'], 614.)
        self.assertEqual(cost['video_count'], 2)
        self.assertEqual(cost['failure_replay_count'], 1)
        self.assertEqual(cost['block_wall_reserve_s'], 1085)

    def test_real_profile_pid_and_strict_task_are_required(self):
        for path, value in (('training_pid', 77), ('sample_count', 0), ('errors', ['missing'])):
            data = warmup_measurements(); data['profile']['resources'][path] = value
            with self.subTest(path=path), self.assertRaises(RuntimeError):
                q.warmup_cost(data)
        data = warmup_measurements(); data['profile']['report']['recovery_report']['strict_hold_warmup'] = False
        with self.assertRaises(RuntimeError):
            q.warmup_cost(data)


class QueueTests(unittest.TestCase):
    def make_queue(self, directory):
        queue = q.StrictHoldWarmupQueue.__new__(q.StrictHoldWarmupQueue)
        queue.work = Path(directory); queue.hashes = {'source': 'hash'}
        parent = str(Path(directory)/'model_443.pt'); Path(parent).write_bytes(b'parent')
        queue.state = dict(phase='preflight', parent=dict(checkpoint=parent, state_sha256='state'),
            safe_checkpoint=parent, best_checkpoint=parent, serial=12, block=7,
            checkpoint_actor_hashes={parent: 'actor'}, preflight_revision=3, preflight_prefix='r3__')
        queue.parent_state = dict(block=7, baseline_evidence={})
        queue.review = dict(approval_scope='strict_warmup_only')
        queue.journal = dict(operations={})
        queue._verify = mock.Mock(); queue._save_journal = mock.Mock(); queue._event = mock.Mock()
        return queue

    def ready_queue(self, directory):
        queue = self.make_queue(directory)
        queue._preflight_path().write_text('{}')
        queue.review['preflight_sha256'] = q.sha256(queue._preflight_path())
        queue._validated_preflight = mock.Mock(return_value=dict(training_ready=True, cost=dict(block_wall_reserve_s=1000,
            training_seconds=700, video_disk_reserve_bytes=1, checkpoint_disk_reserve_bytes=1)))
        queue._validated_future_cost = mock.Mock(return_value=dict(ready=True, cost=dict(block_wall_reserve_s=900,
            video_disk_reserve_bytes=1, checkpoint_disk_reserve_bytes=1)))
        return queue

    def test_preflight_scope_never_starts_training(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory); queue.review['approval_scope'] = 'preflight_only'
            queue._preflight = mock.Mock(); queue._training = mock.Mock()
            queue.run(); queue._preflight.assert_called_once(); queue._training.assert_not_called()

    def test_terminal_result_never_adds_candidate_or_s0c(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory); queue._training = mock.Mock()
            for phase in q.TERMINAL_PHASES:
                queue.state['phase'] = phase; queue.run()
            queue._training.assert_not_called()

    def test_missing_future_actual_cost_blocks_training(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.ready_queue(directory)
            queue._validated_future_cost.side_effect = RuntimeError('缺同源完整S0c实际成本')
            queue._training = mock.Mock()
            with self.assertRaisesRegex(RuntimeError, '同源'):
                queue.run()
            queue._training.assert_not_called()
            self.assertEqual(queue._event.call_args.args[0], 'failed_stop')

    def test_absolute_deadline_gate_adds_prepare_and_future_times(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.ready_queue(directory)
            queue._verify.side_effect = q.BudgetEnd('inherited absolute deadline')
            queue._training = mock.Mock()
            queue.run()
            queue._verify.assert_called_once_with(187_547_720, 1900)
            queue._training.assert_not_called()
            self.assertEqual(queue._event.call_args.args[0], 'budget_exhausted')

    def test_future_cost_absence_is_visible_in_preflight_and_fails_closed_at_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            self.assertFalse(queue._validated_future_cost(required=False)['ready'])
            with self.assertRaises(RuntimeError):
                queue._validated_future_cost()

    def test_fixed_candidate_stops_after_acceptance_without_formal_block_or_safe_promotion(self):
        for accepted in (True, False):
            with self.subTest(accepted=accepted), tempfile.TemporaryDirectory() as directory:
                queue = self.ready_queue(directory)
                candidate = Path(directory)/'candidate.pt'; candidate.write_bytes(b'candidate')
                queue._training = mock.Mock(return_value=dict(checkpoint=str(candidate), tensor_hashes=dict(actor='trained')))
                def check(label, mode, **kwargs):
                    if mode == 'video':
                        Path(kwargs['video']).parent.mkdir(parents=True, exist_ok=True)
                        Path(kwargs['video']).write_bytes(b'video')
                        return dict(checkpoint_sha256=q.sha256(kwargs['checkpoint']))
                    report = strict_exam(kwargs['window'], kwargs.get('count', 192), kwargs['seed'])
                    if not accepted and kwargs.get('count', 192) == 192:
                        for row in report['rows'][:2]:
                            row.update(success=False, reason=2, elapsed_s=1., hold_start_tick=-1,
                                hold_steps=0, hold_good_steps=0)
                        report['warmup_passed'] = False
                    return report
                queue._strict_check = mock.Mock(side_effect=check)
                queue._exam = mock.Mock(return_value=dict(curriculum_passed=True))
                queue._regression = mock.Mock(return_value=dict(passed=True))
                with mock.patch.object(q, 'WORKSPACE', Path(directory)):
                    queue.run()
                queue._training.assert_called_once_with(q.FORMAL_LABEL, queue.state['parent']['checkpoint'])
                self.assertEqual(queue._exam.call_count, 8)
                self.assertEqual(queue._strict_check.call_count, 6 if accepted else 7)
                self.assertEqual(queue._event.call_args.args[0], 'awaiting_s0c_launch_review' if accepted else 'strict_warmup_failed')
                self.assertEqual(queue.state['safe_checkpoint'], queue.state['parent']['checkpoint'])
                self.assertEqual(queue.state['best_checkpoint'], queue.state['parent']['checkpoint'])
                self.assertEqual(queue.state['block'], 7)
                receipt = json.loads((Path(directory)/(q.FORMAL_LABEL+'.acceptance.json')).read_text())
                self.assertFalse(receipt['s0c_passed']); self.assertFalse(receipt['safe_promotion_allowed'])

    def test_smoke_and_formal_tasks_seeds_and_final_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            queue._formal_preflight_cost = dict(training_seconds=700)
            recorded = []
            def begin(label, kind, argv, reserve, output, **kwargs):
                op = dict(id='operation', argv=argv, global_block=None, **kwargs); recorded.append((label, kind, reserve, op))
                return op
            queue._begin = begin
            queue._execute = mock.Mock(return_value=dict(checkpoint=queue.state['parent']['checkpoint'], tensor_hashes=dict(actor='actor')))
            queue._validate_training = mock.Mock()
            queue._training(q.FORMAL_LABEL, queue.state['parent']['checkpoint'])
            label, kind, reserve, op = recorded[0]
            argv = op['argv']
            self.assertEqual(kind, 'training'); self.assertEqual(reserve, 117_964_800)
            self.assertEqual(argv[argv.index('--seed')+1], '45997')
            self.assertEqual(argv[argv.index('--task')+1], q.TASK)
            self.assertEqual(argv[argv.index('--max_iterations')+1], '300')
            self.assertEqual(op['timeout'], 910)
            self.assertIsNone(op['global_block'])
            with self.assertRaises(RuntimeError):
                queue._training('second_candidate', queue.state['parent']['checkpoint'])
            with self.assertRaises(RuntimeError):
                queue._training(q.FORMAL_LABEL, '/failed/candidate.pt')

    def test_actual_final_checkpoint_actor_and_complete_120_window_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            parent = Path(directory)/'runs'/'parent.pt'; parent.parent.mkdir(); torch.save({'iter': 443}, parent)
            queue.state['checkpoint_actor_hashes'][str(parent)] = 'parentactor'
            actor = torch.tensor([1., 2.])
            h = hashlib.sha256(); h.update(b'actor.weight'); h.update(actor.numpy().tobytes())
            local = {'0': str(parent)}
            for update in (24, 48, 72, 95, 300):
                path = parent.parent/f'model_{443+update}.pt'; local[str(update)] = str(path)
                torch.save(dict(iter=443+update, model_state_dict={'actor.weight': actor}, infos=dict(ground_progress=dict(
                    operation_id='op', completed_updates_this_process=update))), path)
            steps = 16384*300*24
            report = dict(strict_hold_warmup=True, physical_pushes=0, recovery_events=0, recovery_reward=0.,
                environment_steps=[1, 1, steps-2], reset_counts=[1, 1, 1],
                coverage={f'2:{window}': dict(completed_windows=1, max_episode_age_s=window) for window in q.WINDOWS})
            data = dict(state='completed', completed_updates_this_process=300, environment_steps_this_process=steps,
                resume_source=str(parent), initial_tensor_hashes=dict(actor='parentactor'), actor_changed_since_start=True,
                recovery_report=report, learning_rate_restore=dict(optimizer=1e-4, algorithm=1e-4),
                local_checkpoints=local, checkpoint=local['300'], tensor_hashes=dict(actor=h.hexdigest()))
            with mock.patch.object(q, 'WORKSPACE', Path(directory)):
                queue._validate_training(data, dict(id='op'), 16384, 300, str(parent), False)
                for mutate in ('actor', 'window'):
                    bad = copy.deepcopy(data)
                    if mutate == 'actor': bad['tensor_hashes']['actor'] = 'fake'
                    else: bad['recovery_report']['coverage']['2:120']['completed_windows'] = 0
                    with self.subTest(mutate=mutate), self.assertRaises(RuntimeError):
                        queue._validate_training(bad, dict(id='op'), 16384, 300, str(parent), False)

    def future_fixture(self, directory):
        queue = self.make_queue(directory)
        queue.state['checkpoint'] = queue.state['parent']['checkpoint']
        queue.state['profile_checkpoint'] = '/warmup/profile.pt'
        queue._event = q.StrictHoldWarmupQueue._event.__get__(queue)
        measurements = future_measurements()
        reports = {}
        def save(label, key):
            report = dict(measurements[key]['report'], operation_id=label, source_sha256=queue.hashes)
            report['checkpoint'] = queue.state['parent']['checkpoint']
            out = queue.work/(label+'.json'); out.write_text(json.dumps(report))
            queue.journal['operations'][label] = dict(id=label, label=label, output=str(out),
                reserve_steps=1, status='settled')
            reports[label] = report
            return report
        def check(this, label, mode, **kwargs):
            self.assertIs(this, queue); self.assertEqual(this.training_task, q.SPEC.TASK)
            if mode == 'exam': key = f"recovery_{kwargs['seed']}_{kwargs['window']}"
            else: key = label.split('preflight_future_s0c_', 1)[1].split('_slot', 1)[0]
            return save(label, key)
        def exam(this, label, checkpoint, lesson, seed, hold, **kwargs):
            self.assertEqual(kwargs, dict(category='functional'))
            return save(label, f'old_{seed}_{lesson}_{int(hold)}')
        def train(this, label, checkpoint, smoke=False):
            self.assertTrue(smoke); self.assertEqual(this.training_task, q.SPEC.TASK)
            this._event('smoke_completed', checkpoint='/future/smoke.pt')
            return save(label, 'smoke')
        def profile(this, label=None):
            self.assertEqual(this.training_task, q.SPEC.TASK)
            this._event('throughput_profile_completed', profile_checkpoint='/future/profile.pt')
            return save(label, 'profile')
        def begin(label, kind, argv, reserve, out, **kwargs):
            save(label, 'checkpoint_io')
            return queue.journal['operations'][label]
        queue._begin = mock.Mock(side_effect=begin)
        queue._execute = mock.Mock(side_effect=lambda op: reports[op['id']])
        queue._cost_measurements = mock.Mock(return_value=measurements)
        stack = __import__('contextlib').ExitStack()
        stack.enter_context(mock.patch.object(old.RecoveryQueue, '_check', autospec=True, side_effect=check))
        stack.enter_context(mock.patch.object(old.RecoveryQueue, '_exam', autospec=True, side_effect=exam))
        stack.enter_context(mock.patch.object(old.RecoveryQueue, '_training', autospec=True, side_effect=train))
        stack.enter_context(mock.patch.object(old.RecoveryQueue, '_profile', autospec=True, side_effect=profile))
        def event(this, phase, **changes):
            this.state.update(phase=phase, **changes)
        stack.enter_context(mock.patch.object(old.RecoveryQueue, '_event', autospec=True, side_effect=event))
        return queue, stack

    def test_automatic_future_bundle_runs_all_cost_conditions_and_preserves_safe_and_warmup(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, stack = self.future_fixture(directory)
            with stack:
                result = queue._future_s0c_preflight()
            self.assertTrue(result['ready']); self.assertEqual(queue.training_task, q.TASK)
            self.assertFalse(queue._measuring_future_s0c)
            self.assertEqual(queue.state['checkpoint'], queue.state['parent']['checkpoint'])
            self.assertEqual(queue.state['safe_checkpoint'], queue.state['parent']['checkpoint'])
            self.assertEqual(queue.state['best_checkpoint'], queue.state['parent']['checkpoint'])
            self.assertEqual(queue.state['profile_checkpoint'], '/warmup/profile.pt')
            self.assertEqual(queue.state['block'], 7)
            self.assertNotIn('warmup_candidate', queue.state)
            bundle = json.loads(queue._future_cost_path().read_text())
            self.assertEqual(len(bundle['reports']), 26)
            self.assertTrue(bundle['technical_cost_only']); self.assertFalse(bundle['curriculum_passed'])
            self.assertFalse(bundle['safe_promotion_allowed'])
            plan = bundle['video_plan']
            self.assertEqual([item['planned_local_update'] for item in plan], [0]*4+[24,48,72]+[95]*4)
            self.assertEqual([item['source_fixture_id'] for item in plan[:4]],
                             [item['source_fixture_id'] for item in plan[-4:]])
            self.assertEqual(len({item['source_fixture_id'] for item in plan[4:7]}), 3)
            self.assertTrue(all(item['checkpoint'] == queue.state['parent']['checkpoint'] for item in plan))

    def test_automatic_bundle_resume_revalidates_without_measuring_or_recharging(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, stack = self.future_fixture(directory)
            with stack:
                first = queue._future_s0c_preflight()
                journal = copy.deepcopy(queue.journal)
                old.RecoveryQueue._check.reset_mock()
                old.RecoveryQueue._training.reset_mock()
                self.assertEqual(queue._future_s0c_preflight(), first)
                old.RecoveryQueue._check.assert_not_called()
                old.RecoveryQueue._training.assert_not_called()
                self.assertEqual(queue.journal, journal)

    def test_failed_cost_restores_task_and_records_incomplete_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, stack = self.future_fixture(directory)
            with stack:
                old.RecoveryQueue._training.side_effect = RuntimeError('recovery smoke failed')
                with self.assertRaisesRegex(RuntimeError, 'smoke failed'):
                    queue._future_s0c_preflight()
            self.assertEqual(queue.training_task, q.TASK)
            self.assertFalse(queue._future_cost_path().exists())
            progress = json.loads((queue.work/'r3__future_s0c_cost.progress.json').read_text())
            self.assertFalse(progress['training_ready']); self.assertEqual(progress['status'], 'failed')
            self.assertEqual(len(progress['reports']), 23)
            self.assertEqual(queue.state['safe_checkpoint'], queue.state['parent']['checkpoint'])

    def test_deadline_blocks_cost_operations_and_restores_task_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, stack = self.future_fixture(directory)
            queue._verify.side_effect = q.BudgetEnd('absolute deadline insufficient')
            with stack:
                with self.assertRaises(q.BudgetEnd): queue._future_s0c_preflight()
                old.RecoveryQueue._check.assert_not_called()
                old.RecoveryQueue._training.assert_not_called()
            self.assertEqual(queue.training_task, q.TASK)
            progress = json.loads((queue.work/'r3__future_s0c_cost.progress.json').read_text())
            self.assertEqual(progress['status'], 'budget_blocked'); self.assertFalse(progress['training_ready'])

    def test_settled_costs_not_reserved_twice_during_partial_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, stack = self.future_fixture(directory)
            queue.journal['operations']['existing'] = dict(id='existing', status='settled', reserve_steps=10_000,
                label='r3__preflight_future_s0c_recovery_71311_20')
            queue._verify.side_effect = q.BudgetEnd('stop after first reserve')
            with stack, self.assertRaises(q.BudgetEnd): queue._future_s0c_preflight()
            measurement_total = (sum(q.check_reserve('exam',960,w) for _ in q.SEEDS for w in q.SPEC.WINDOWS)
                +2*sum(q.fixed_exam_reserve(float(w)) for w in (6,6,20,60))
                +11*q.check_reserve('video',1,20)+512*32*24+16384*8*24)
            queue._verify.assert_called_once_with(q.warmup_step_budget()['total']+measurement_total-10_000)

    def test_duplicate_future_operations_cannot_fake_complete_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, stack = self.future_fixture(directory)
            with stack:
                queue._future_s0c_preflight()
                bundle = json.loads(queue._future_cost_path().read_text())
                bundle['reports']['video_1'] = bundle['reports']['video_0']
                queue._future_cost_path().write_text(json.dumps(bundle))
                with self.assertRaisesRegex(RuntimeError, '同一operation'):
                    queue._validated_future_cost()

    def test_future_bundle_cannot_be_reused_after_source_or_revision_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            queue, stack = self.future_fixture(directory)
            with stack:
                queue._future_s0c_preflight()
                original = queue._future_cost_path().read_text()
                for change in ({'source_sha256': {}}, {'preflight_revision': 2}, {'curriculum_passed': True}):
                    bundle = json.loads(original); bundle.update(change)
                    queue._future_cost_path().write_text(json.dumps(bundle))
                    with self.subTest(change=change), self.assertRaises(RuntimeError): queue._validated_future_cost()

    def test_old_hold_timeout_is_bounded_without_changing_other_operations(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            with mock.patch.object(old.RecoveryQueue, '_begin', return_value={}) as begin:
                queue._begin('old_exam','exam',['python','/repo/scripts/rsl_rl/check_pipeline.py'],0,'out')
                self.assertEqual(begin.call_args.kwargs['timeout'], 1200)
                queue._begin('other','functional',['python','other.py'],0,'out')
                self.assertNotIn('timeout', begin.call_args.kwargs)

    def test_derived_old_exam_gate_reasons_do_not_break_raw_cost_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            report = dict(operation_id='old-exam', gate_reasons=[], elapsed_s=10.)
            queue.journal['operations']['old-exam'] = dict(id='old-exam', status='settled',
                launched_at=100., settled_cst='1970-01-01T00:02:00+00:00')
            queue._execute = mock.Mock(return_value=report)
            self.assertEqual(queue._cost_measurements({'old': dict(report, queue_gate_reasons=[])})['old']['report'],
                dict(report, queue_gate_reasons=[]))
            with self.assertRaises(RuntimeError):
                queue._cost_measurements({'old': dict(report, queue_gate_reasons=['fake'])})
            with self.assertRaises(RuntimeError):
                queue._cost_measurements({'old': dict(report, elapsed_s=1., queue_gate_reasons=[])})

    def test_new_target_plan_and_profile_task_preserve_parent_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = self.make_queue(directory)
            root = Path(directory)/'repo'; (root/'doc').mkdir(parents=True)
            plan = root/'doc'/'35-strict.md'; plan.write_text('strict plan')
            queue.review.update(target=q.TARGET, plan_path=str(plan))
            with mock.patch.object(q, 'ROOT', root), mock.patch.object(old.RecoveryQueue, '_validate_review_and_parent') as validate:
                queue._validate_review_and_parent(); validate.assert_called_once()
                self.assertEqual(queue.plan_path, plan)
                queue.review['target'] = 'S0c'
                with self.assertRaises(RuntimeError): queue._validate_review_and_parent()
            report = dict(strict_hold_warmup=True, physical_pushes=0, recovery_events=0, recovery_reward=0.)
            with mock.patch.object(old.RecoveryQueue, '_profile', return_value=dict(recovery_report=report)):
                self.assertEqual(queue._profile()['recovery_report'], report)
                self.assertEqual(queue.training_task, q.TASK)
                self.assertEqual(queue.state['safe_checkpoint'], queue.state['parent']['checkpoint'])

    def test_r3_migration_keeps_old_total_and_deadline_with_new_target(self):
        from test_s0c_recovery_queue import PreflightRevisionTests
        with tempfile.TemporaryDirectory() as directory:
            queue, migration, stack = PreflightRevisionTests().revision_fixture(directory)
            queue.__class__ = q.StrictHoldWarmupQueue
            queue.parent_state['block'] = queue.state['block']
            queue.review.update(target=q.TARGET)
            # 在同一账本上从r2失败继续到r3；旧operation和预算逐字保留。
            queue.state['preflight_revision'] = 2
            migration.update(from_revision=2, to_revision=3, new_prefix='r3__')
            queue.state_path.write_text(json.dumps(queue.state))
            migration['failed_state_sha256'] = old.sha256(queue.state_path)
            queue.review_path.write_text(json.dumps(queue.review))
            before = {name: copy.deepcopy(queue.state.get(name)) for name in
                ('started', 'max_hours', 'max_steps', 'environment_steps', 'safe_checkpoint', 'best_checkpoint', 'block')}
            journal = queue.journal_path.read_bytes()
            with stack:
                queue._apply_source_migration(migration)
                self.assertEqual(queue.state['preflight_prefix'], 'r3__')
                self.assertEqual(queue._preflight_path(), queue.work/'r3__strict_warmup_preflight.json')
                self.assertEqual(queue.journal_path.read_bytes(), journal)
                self.assertEqual({name: queue.state[name] for name in before}, before)
                queue._validate_existing_state()

    def test_source_snapshot_automatically_covers_new_checkers_and_environment(self):
        hashes = old.source_hashes()
        for filename in ('strict_hold_checks.py', 'strict_hold_metrics.py', 'check_strict_hold.py',
                         'strict_contact_audit.py', 'queue_strict_hold_warmup.py'):
            self.assertIn('scripts/rsl_rl/'+filename, hashes)
        for filename in ('strict_hold_cfg.py', 'strict_hold_env.py', 'strict_hold_state.py'):
            suffix = '/badmintonlab_game/'+filename
            self.assertTrue(any(name.endswith(suffix) for name in hashes))

    def test_reward_gate_uses_independent_raw_physics_and_local_pairs_validator(self):
        with mock.patch('strict_hold_metrics.validate_rewards', return_value={'passed': True}) as validator:
            data = dict(mode='rewards', strict_hold_warmup=True, resource_cost=resource())
            self.assertTrue(q.strict_reward_gate(data, '/work')['passed'])
            validator.assert_called_once_with(data, '/work')
        data['strict_hold_warmup'] = False
        with self.assertRaises(RuntimeError):
            q.strict_reward_gate(data, '/work')


if __name__ == '__main__':
    unittest.main()
