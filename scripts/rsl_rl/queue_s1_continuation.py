"""Pipeline v4 S0b->S1a混合续训；训练内回放S0a/S0b，块后完整防遗忘回归。"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import traceback

import torch

from ground_command_run import atomic_json
from pipeline_exam import (
    REGRESSION_MAX_DROP,
    S0B_MAX_BAD_STREAK_S,
    S0B_MAX_HOLD_ERROR_M,
    compare_hold_regression,
    passes,
)
from queue_s0b_continuation import (
    DEFAULT_RESERVE,
    FULL_EXAM_RESERVE,
    HOLDS,
    LAUNCHER,
    NUM_ENVS,
    SEEDS,
    TRAINING_RESERVE,
    UPDATES,
    BudgetEnd,
    ContinuationQueue,
    OperationPending,
    fixed_exam_reserve,
    process_alive,
    sha256,
)

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent.parent if ROOT.parent.name == 'worktrees' else ROOT.parent
REGISTRY = WORKSPACE / 'results/queues/pipeline_v4_continuations.json'
TASK = 'BadmintonLab-Pipeline-v4'
LESSON = 2
MAIN_SEED = 71211
INDEPENDENT_SEED = 72111
TIME_RESPONSE_SEED = 73091
SMOKE_ENVS = 512
FUNCTIONAL_ENVS = 256
MOBILE_EXAM_RESERVE = 720 * (round(300 / .02) + 5)

SPEC_PATH = (ROOT / 'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/'
             'badmintonlab_game/pipeline_spec.py')
SPEC_LOADER = importlib.util.spec_from_file_location('queue_s1_pipeline_spec', SPEC_PATH)
PIPELINE_SPEC = importlib.util.module_from_spec(SPEC_LOADER)
sys.modules[SPEC_LOADER.name] = PIPELINE_SPEC
SPEC_LOADER.loader.exec_module(PIPELINE_SPEC)


def mobile_exam_reserve(count=720):
    """移动考试进程硬上限为300秒模拟窗；实际完成通常更早，按真实步数结账。"""
    return count * (round(300 / .02) + 5)


def s1_gate():
    return {
        'max_bad_streak_s': S0B_MAX_BAD_STREAK_S,
        'max_hold_error_m': S0B_MAX_HOLD_ERROR_M,
        'regression_max_drop': REGRESSION_MAX_DROP,
        'seeds': list(SEEDS),
        'holds': list(HOLDS),
        'default_hold_s': 6.,
        'lesson': LESSON,
        'main_seed': MAIN_SEED,
        'independent_seed': INDEPENDENT_SEED,
        'time_response_seed': TIME_RESPONSE_SEED,
        'replay_weights': PIPELINE_SPEC.replay_weight_dict(LESSON),
        'updates': UPDATES,
        'num_envs': NUM_ENVS,
    }


class S1ContinuationQueue(ContinuationQueue):
    """只开放S1a；所有操作沿用父类的持久化启动、收养和恰好一次结算。"""

    def _validate_review_and_parent(self):
        review = self.review
        expected_parent = {
            'path': str(self.parent),
            'state_sha256': sha256(self.parent / 'state.json'),
            'events_sha256': sha256(self.parent / 'events.jsonl'),
            'checkpoint': self.parent_state.get('safe_checkpoint'),
            'checkpoint_sha256': sha256(self.parent_state['safe_checkpoint']),
        }
        if review.get('status') != 'approved' or review.get('approved_lessons') != [LESSON]:
            raise RuntimeError('独立审查必须只批准S1a lesson2')
        if review.get('child_queue') != str(self.work):
            raise RuntimeError('审查未绑定当前S1子队列')
        if review.get('source_sha256') != self.hashes or review.get('launcher_sha256') != self.launcher_hash:
            raise RuntimeError('审查未绑定当前worktree源码和真实启动器')
        if review.get('parent') != expected_parent:
            raise RuntimeError('审查中的S0b父队列/存档哈希与当前证据不符')
        if self.parent_state.get('phase') != 'awaiting_independent_stage_review' or \
                self.parent_state.get('blocked_lesson') != LESSON:
            raise RuntimeError('父队列不是已完成独立审查的S0b终态')
        if process_alive(self.parent_state.get('pid', -1), self.parent_state.get('start_ticks')):
            raise RuntimeError('父队列进程仍存活，禁止派生第二份预算')
        if review.get('gate') != s1_gate():
            raise RuntimeError('S1混合比例/双种子/回归/预算参数未获同值批准')
        if review.get('approval_scope') not in ('preflight_only', 's1_training'):
            raise RuntimeError('未知S1审查批准范围')
        if review.get('source_migration') is not None and \
                review['source_migration'].get('kind') not in (
                    's1_preflight_missing_interface_reexport_v1',
                    's1_movement_manifest_pending_window_v1'):
            raise RuntimeError('未知S1源码迁移')
        if review.get('baseline_evidence') != self._baseline_evidence():
            raise RuntimeError('审查未绑定冻结S0a/S0b基线的全部原始证据')

    def _validate_existing_state(self):
        super()._validate_existing_state()
        if self.state.get('version') != 'pipeline_v4_s1_mixed_continuation_v1' or \
                self.state.get('lesson') != LESSON:
            raise RuntimeError('现有状态不是本队列的S1a混合续训')
        if self.state.get('baseline_evidence') != self.review.get('baseline_evidence'):
            raise RuntimeError('续接中的冻结回归基线发生变化')

    def _apply_source_migration(self, migration):
        """只恢复INTERFACE误删导致的首次功能预检导入失败；旧失败账目不可改写。"""
        if migration.get('kind') == 's1_movement_manifest_pending_window_v1':
            self._apply_movement_manifest_migration(migration)
            return
        if not self.recover or migration.get('kind') != 's1_preflight_missing_interface_reexport_v1':
            raise RuntimeError('S1源码迁移仅限显式恢复的INTERFACE预检故障')
        if migration.get('child_queue') != str(self.work):
            raise RuntimeError('S1迁移绑定了另一子队列')
        for key, path in (
                ('failed_state_sha256', self.state_path),
                ('failed_journal_sha256', self.journal_path),
                ('failed_events_sha256', self.work / 'events.jsonl')):
            if migration.get(key) != sha256(path):
                raise RuntimeError(f'S1迁移故障证据哈希不符: {key}')
        previous_path = Path(migration.get('previous_review_path', ''))
        if not previous_path.is_file() or migration.get('previous_review_sha256') != sha256(previous_path) or \
                self.state.get('review_sha256') != migration['previous_review_sha256']:
            raise RuntimeError('S1迁移的旧preflight审查链不符')
        old = migration.get('old_source_sha256')
        new = migration.get('new_source_sha256')
        if old != self.state.get('source_sha256') or new != self.hashes or \
                not isinstance(old, dict) or old.keys() != new.keys():
            raise RuntimeError('S1迁移旧/新源码身份不符')
        changed = [name for name in old if old[name] != new[name]]
        if sorted(changed) != sorted([
                'scripts/rsl_rl/queue_s1_continuation.py',
                'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/pipeline_terms.py']):
            raise RuntimeError('S1迁移只允许INTERFACE导出和本队列恢复代码变化')
        if migration.get('old_launcher_sha256') != self.state.get('launcher_sha256') or \
                migration.get('new_launcher_sha256') != self.launcher_hash or \
                migration.get('old_launcher_sha256') != migration.get('new_launcher_sha256'):
            raise RuntimeError('S1迁移不得改变launcher')
        # state.error保存的是RuntimeError repr；日志同时含单双引号时INTERFACE两侧会被转义。
        error = self.state.get('error', '')
        if self.state.get('phase') != 'failed_stop' or not all(token in error for token in (
                'pipeline_terms', 'has no attribute', 'INTERFACE')):
            raise RuntimeError('当前不是已批准的S1 INTERFACE导入故障现场')
        invariant_names = {
            'started', 'max_steps', 'max_hours', 'base_ledger', 'environment_steps',
            'preflight_steps', 'training_steps', 'evaluation_steps', 'video_steps',
            'failed_reservation_steps', 'operations_settled', 'serial', 'block', 'checkpoint',
            'safe_checkpoint', 'best_checkpoint', 'last_actor_hash', 'checkpoint_actor_hashes',
            'exam_history', 'latest_exam', 'latest_video', 'active_label', 'active_operation',
        }
        invariants = migration.get('state_invariants')
        if not isinstance(invariants, dict) or set(invariants) != invariant_names or \
                any(self.state.get(key) != value for key, value in invariants.items()):
            raise RuntimeError('S1迁移不得改变预算、账本、checkpoint或历史')
        operations = self.journal.get('operations', {})
        if len(operations) != 1 or migration.get('legacy_operation_ids') != sorted(operations):
            raise RuntimeError('S1迁移只允许一个已结算的失败功能预检')
        operation = next(iter(operations.values()))
        if operation.get('label') != 'preflight_s1_mixed_functional' or \
                operation.get('kind') != 'functional' or operation.get('status') != 'settled' or \
                operation.get('uncertain') is not True or operation.get('actual_steps') != 52480 or \
                operation.get('reserve_steps') != 52480 or operation.get('evidence_sha256') is not None or \
                operation.get('source_sha256') != old:
            raise RuntimeError('S1失败operation的状态/预留/provenance不符')
        if Path(operation['output']).exists() or 'has no attribute \'INTERFACE\'' not in \
                Path(operation['log']).read_text(errors='replace'):
            raise RuntimeError('S1失败operation缺少预期导入错误或有意外输出')
        expected_new = {
            'label': 'preflight_s1_mixed_functional_v2',
            'operation_id': self._operation_id('preflight_s1_mixed_functional_v2'),
            'output': str(self.work / 'preflight_s1_mixed_functional_v2.exam.json'),
        }
        if migration.get('expected_new_functional') != expected_new:
            raise RuntimeError('S1迁移的新功能预检身份未获批准')
        new_label = expected_new['label']
        if any(path.exists() for path in (self.work / f'{new_label}.log',
                                          self.work / f'{new_label}.process.json',
                                          Path(expected_new['output']))):
            raise RuntimeError('S1恢复前已有意外的新预检启动痕迹')
        self.state['source_sha256'] = self.hashes
        self.state['source_migration'] = migration
        # 原source_snapshot保留；修复后的源码与审查另存，不覆盖故障时快照。
        for name in self.hashes:
            destination = self.work / 'recovery_source_snapshot' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / name).read_bytes())
        (self.work / 'recovery_review.snapshot.json').write_bytes(self.review_path.read_bytes())

    def _apply_movement_manifest_migration(self, migration):
        """只恢复S1移动初始窗inf无法写严格JSON的故障；已完成训练/录像不得重跑。"""
        kind = 's1_movement_manifest_pending_window_v1'
        if not self.recover or migration.get('kind') != kind or migration.get('child_queue') != str(self.work):
            raise RuntimeError('S1移动manifest迁移仅限显式恢复的指定子队列故障')
        recorded = self.state.get('source_migration')
        if recorded is None or migration.get('previous_source_migration') != recorded or \
                self.state.get('source_migration_history') not in (None, []):
            raise RuntimeError('S1移动manifest迁移未绑定唯一上一次迁移历史')
        for key, path in (
                ('failed_state_sha256', self.state_path),
                ('failed_journal_sha256', self.journal_path),
                ('failed_events_sha256', self.work / 'events.jsonl')):
            if migration.get(key) != sha256(path):
                raise RuntimeError(f'S1移动manifest故障证据哈希不符: {key}')
        old = migration.get('old_source_sha256')
        new = migration.get('new_source_sha256')
        if not isinstance(old, dict) or old.keys() != new.keys() or \
                old != self.state.get('source_sha256') or new != self.hashes:
            raise RuntimeError('S1移动manifest迁移旧/新源码身份不符')
        changed = sorted(name for name in old if old[name] != new[name])
        if changed != sorted([
                'scripts/rsl_rl/check_pipeline.py',
                'scripts/rsl_rl/pipeline_exam.py',
                'scripts/rsl_rl/queue_s0b_continuation.py',
                'scripts/rsl_rl/queue_s1_continuation.py']):
            raise RuntimeError('S1移动manifest迁移只允许严格JSON表示和本恢复链变化')
        if migration.get('old_launcher_sha256') != self.state.get('launcher_sha256') or \
                migration.get('new_launcher_sha256') != self.launcher_hash or \
                migration.get('old_launcher_sha256') != migration.get('new_launcher_sha256'):
            raise RuntimeError('S1移动manifest迁移不得改变launcher')
        previous_path = Path(migration.get('previous_launch_review_path', ''))
        if not previous_path.is_file() or \
                migration.get('previous_launch_review_sha256') != sha256(previous_path) or \
                self.state.get('review_sha256') != migration['previous_launch_review_sha256']:
            raise RuntimeError('S1移动manifest迁移的旧训练批准链不符')
        previous = json.loads(previous_path.read_text())
        if previous.get('approval_scope') != 's1_training' or previous.get('approved_lessons') != [LESSON] or \
                previous.get('child_queue') != str(self.work) or previous.get('source_sha256') != old or \
                previous.get('source_migration') != recorded:
            raise RuntimeError('旧训练批准未绑定迁移前源码/课程/迁移')
        preflight_path = self.work / 'preflight.json'
        if not preflight_path.is_file() or migration.get('preflight_sha256') != sha256(preflight_path) or \
                previous.get('preflight_sha256') != migration['preflight_sha256'] or \
                self.state.get('preflight_sha256') != migration['preflight_sha256']:
            raise RuntimeError('S1移动manifest恢复不得重建或替换原预检')
        if self.state.get('phase') != 'failed_stop' or \
                self.state.get('active_label') != 'L2_b0_main_seed71211' or \
                self.state.get('error') != "RuntimeError('输出身份或步数无效，按预留保守结算')":
            raise RuntimeError('当前不是已批准的S1移动manifest严格JSON故障现场')
        invariant_names = {
            'started', 'max_steps', 'max_hours', 'base_ledger', 'environment_steps',
            'preflight_steps', 'training_steps', 'evaluation_steps', 'video_steps',
            'failed_reservation_steps', 'operations_settled', 'serial', 'block', 'checkpoint',
            'safe_checkpoint', 'best_checkpoint', 'last_actor_hash', 'checkpoint_actor_hashes',
            'exam_history', 'latest_exam', 'latest_video', 'active_label', 'active_operation',
            'pending_stage_review', 'next_training_seed', 'next_global_block', 'preflight_sha256',
        }
        invariants = migration.get('state_invariants')
        if not isinstance(invariants, dict) or set(invariants) != invariant_names or \
                any(self.state.get(key) != value for key, value in invariants.items()):
            raise RuntimeError('S1移动manifest迁移不得改变预算、账本、checkpoint或历史')
        operations = self.journal.get('operations', {})
        expected_labels = {
            'preflight_s1_mixed_functional', 'preflight_s1_mixed_functional_v2',
            'preflight_spawn', 'preflight_s1_mixed_ppo_smoke', 'preflight_cost64_hold60',
            'L2_b0', 'L2_b0_video', 'L2_b0_main_seed71211',
        }
        if len(operations) != 8 or {op.get('label') for op in operations.values()} != expected_labels or \
                migration.get('legacy_operation_ids') != sorted(operations) or \
                any(op.get('status') != 'settled' for op in operations.values()):
            raise RuntimeError('S1移动manifest现场必须是已结算的八项固定operation')
        for label, operation in ((op.get('label'), op) for op in operations.values()):
            failed = label in ('preflight_s1_mixed_functional', 'L2_b0_main_seed71211')
            if operation.get('uncertain') is not failed:
                raise RuntimeError('S1移动manifest现场的保守失败标记不符')
            if failed:
                if operation.get('evidence_sha256') is not None or \
                        operation.get('actual_steps') != operation.get('reserve_steps'):
                    raise RuntimeError('失败operation不得伪造证据或缩短保守预留')
            elif operation.get('evidence_sha256') != sha256(operation['output']):
                raise RuntimeError('已完成训练/预检/录像证据缺失或被替换')
        failed = operations.get(self._operation_id('L2_b0_main_seed71211'))
        if not failed or failed.get('kind') != 'exam' or failed.get('reserve_steps') != 10_803_600 or \
                failed.get('actual_steps') != 10_803_600 or failed.get('source_sha256') != old:
            raise RuntimeError('主考试失败operation的预算/provenance不符')
        failed_output = Path(failed['output'])
        failed_data = json.loads(failed_output.read_text())
        if failed_data != {
                'error': "ValueError('Out of range float values are not JSON compliant: inf')",
                'functional_only': False, 'runtime_passed': False,
                'curriculum_passed': False, 'checks': {}}:
            raise RuntimeError('主考试失败输出不是指定的严格JSON inf错误')
        old_spec_path = self.work / 'L2_b0_main_seed71211.spec.json'
        old_spec = json.loads(old_spec_path.read_text())
        old_manifest = Path(old_spec['manifest_path'])
        if old_manifest.exists() or old_spec.get('exam_id') != failed['id'] or \
                old_spec.get('source_sha256') != old or old_spec.get('exam_kind') != 'movement':
            raise RuntimeError('旧主考试必须停在manifest写出前，且身份不得变化')
        expected_failed = {
            'operation_id': failed['id'], 'argv_sha256': failed['argv_sha256'],
            'output': str(failed_output), 'output_sha256': sha256(failed_output),
            'log_sha256': sha256(failed['log']), 'spec_path': str(old_spec_path),
            'spec_sha256': sha256(old_spec_path), 'actual_steps': failed['actual_steps'],
        }
        if migration.get('failed_exam') != expected_failed:
            raise RuntimeError('失败主考试输出/spec/日志未纳入恢复批准')
        training = operations.get(self._operation_id('L2_b0'))
        if not training or training.get('kind') != 'training' or \
                training.get('training_validated') is not True or training.get('actual_steps') != 37_355_520:
            raise RuntimeError('首块训练不是已验证的完整95更新operation')
        completion = json.loads(Path(training['output']).read_text())
        candidate = Path(completion.get('checkpoint', ''))
        resume = Path(completion.get('resume_source', ''))
        if completion.get('state') != 'completed' or completion.get('completed_updates_this_process') != 95 or \
                completion.get('environment_steps_this_process') != 37_355_520 or \
                completion.get('actor_changed_since_start') is not True or not candidate.is_file() or \
                resume != Path(self.state['parent']['checkpoint']) or completion.get('source_sha256') != old:
            raise RuntimeError('首块completion/候选/父safe链不符')
        if self.state.get('checkpoint') != str(candidate) or self.state.get('safe_checkpoint') != str(resume) or \
                self.state.get('best_checkpoint') != str(resume) or \
                self.state.get('last_actor_hash') != completion.get('tensor_hashes', {}).get('actor'):
            raise RuntimeError('故障后候选被错误晋级或Actor链发生变化')
        expected_training = {
            'operation_id': training['id'], 'argv_sha256': training['argv_sha256'],
            'evidence_sha256': training['evidence_sha256'], 'actual_steps': training['actual_steps'],
            'updates': 95, 'candidate_path': str(candidate), 'candidate_sha256': sha256(candidate),
            'resume_source_path': str(resume), 'resume_source_sha256': sha256(resume),
            'initial_actor_hash': completion['initial_tensor_hashes']['actor'],
            'final_actor_hash': completion['tensor_hashes']['actor'],
        }
        if migration.get('completed_training') != expected_training:
            raise RuntimeError('已完成首块训练未逐字段绑定，禁止借恢复重训')
        video = operations.get(self._operation_id('L2_b0_video'))
        if not video or video.get('kind') != 'video' or video.get('actual_steps') != 400:
            raise RuntimeError('首块录像operation不完整')
        video_data = json.loads(Path(video['output']).read_text())
        media = Path(video_data.get('video', ''))
        if video_data.get('operation_id') != video['id'] or video_data.get('checkpoint') != str(candidate) or \
                video_data.get('source_sha256') != old or not media.is_file() or \
                self.state.get('latest_video') != str(media):
            raise RuntimeError('首块录像身份/候选/媒体证据不符')
        expected_video = {
            'operation_id': video['id'], 'argv_sha256': video['argv_sha256'],
            'evidence_sha256': video['evidence_sha256'], 'actual_steps': 400,
            'video': str(media), 'video_sha256': sha256(media), 'checkpoint': str(candidate),
        }
        if migration.get('completed_video') != expected_video:
            raise RuntimeError('已完成首块录像未绑定，禁止借恢复重录')
        new_label = 'L2_b0_main_seed71211_manifest_v2'
        output = self.work / f'{new_label}.exam.json'
        expected_new = {
            'label': new_label, 'operation_id': self._operation_id(new_label),
            'lesson': LESSON, 'seed': MAIN_SEED, 'checkpoint': str(candidate),
            'checkpoint_sha256': sha256(candidate), 'output': str(output),
            'spec_path': str(self.work / f'{new_label}.spec.json'),
            'manifest_path': str(output.with_suffix('.manifest.json')),
        }
        if migration.get('expected_new_exam') != expected_new:
            raise RuntimeError('新主考试身份/候选/路径未获批准')
        traces = [Path(expected_new[key]) for key in ('output', 'spec_path', 'manifest_path')]
        traces += [self.work / f'{new_label}.log', self.work / f'{new_label}.process.json']
        if any(path.exists() for path in traces):
            raise RuntimeError('恢复前已有意外的新主考试启动痕迹')
        snapshot = self.work / 'manifest_recovery_source_snapshot'
        review_snapshot = self.work / 'manifest_recovery_review.snapshot.json'
        if snapshot.exists() or review_snapshot.exists():
            raise RuntimeError('移动manifest恢复快照已存在，禁止覆盖')
        self.state['source_migration_history'] = [recorded]
        self.state['source_migration'] = migration
        self.state['source_sha256'] = self.hashes
        for name in self.hashes:
            destination = snapshot / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / name).read_bytes())
        review_snapshot.write_bytes(self.review_path.read_bytes())

    def _baseline_specs(self):
        result = []
        default_checkpoint = self.parent_state.get('parent', {}).get('checkpoint')
        if not default_checkpoint:
            raise RuntimeError('S0b父state缺少冻结S0a checkpoint链')
        for seed in SEEDS:
            label = f'S0a_baseline_seed{seed}_hold6'
            result.append((label, 0, seed, 6., default_checkpoint))
        for seed, role in zip(SEEDS, ('main', 'independent')):
            for hold in HOLDS:
                label = f'L1_b0_{role}_seed{seed}_hold{int(hold)}'
                result.append((label, 1, seed, hold, self.parent_state['safe_checkpoint']))
        return result

    def _baseline_evidence(self):
        """只读重算父队列八场基线；legacy源码身份按已批准迁移边界解释。"""
        journal_path = self.parent / 'operations.json'
        journal = json.loads(journal_path.read_text())
        by_label = {operation.get('label'): operation for operation in journal.get('operations', {}).values()}
        migration = self.parent_state.get('source_migration') or {}
        legacy = set(migration.get('legacy_operation_ids', []))
        result = {}
        for label, lesson, seed, hold, checkpoint in self._baseline_specs():
            operation = by_label.get(label)
            if not operation or operation.get('status') != 'settled' or operation.get('uncertain'):
                raise RuntimeError('冻结基线不是确定的settled操作: ' + label)
            output = Path(operation['output'])
            if not output.is_file() or operation.get('evidence_sha256') != sha256(output):
                raise RuntimeError('冻结基线证据缺失或哈希不符: ' + label)
            report = json.loads(output.read_text())
            source = operation.get('source_sha256')
            if source is None and operation['id'] in legacy:
                source = migration.get('old_source_sha256')
            if source is None or report.get('source_sha256') != source:
                raise RuntimeError('冻结基线源码身份不符: ' + label)
            identity = report.get('operation_id') or report.get('exam_id')
            used = report.get('environment_steps', report.get('environment_steps_this_process'))
            if identity != operation['id'] or used != operation['actual_steps']:
                raise RuntimeError('冻结基线operation身份/步数不符: ' + label)
            if report.get('checkpoint') != checkpoint or report.get('checkpoint_sha256') != sha256(checkpoint):
                raise RuntimeError('冻结基线checkpoint身份不符: ' + label)
            spec_path = self.parent / f'{label}.spec.json'
            spec = json.loads(spec_path.read_text())
            expected_identity = dict(lesson=lesson, seed=seed, hold_s=hold, checkpoint=checkpoint,
                                     exam_id=operation['id'], source_sha256=source)
            if any(spec.get(key) != value for key, value in expected_identity.items()):
                raise RuntimeError('冻结基线预注册spec不符: ' + label)
            manifest_path = Path(spec['manifest_path'])
            manifest_hash = sha256(manifest_path)
            if not passes(report, lesson, dict(spec, manifest_sha256=manifest_hash))[0] or \
                    not report.get('curriculum_passed'):
                raise RuntimeError('冻结基线自身未通过原绝对门禁: ' + label)
            result[label] = {
                'path': str(output), 'sha256': sha256(output), 'operation_id': operation['id'],
                'spec_path': str(spec_path), 'spec_sha256': sha256(spec_path),
                'manifest_path': str(manifest_path), 'manifest_sha256': manifest_hash,
                'lesson': lesson, 'seed': seed, 'hold_s': hold,
                'checkpoint': checkpoint, 'checkpoint_sha256': sha256(checkpoint),
            }
        return result

    def _initialize_state(self):
        parent = self.parent_state
        base = {
            'preflight_steps': int(parent.get('preflight_steps', 0)),
            'evaluation_steps': int(parent.get('evaluation_steps', 0)),
            'video_steps': int(parent.get('video_steps', 0)),
            'failed_reservation_steps': int(parent.get('failed_reservation_steps', 0)),
        }
        base['training_steps'] = int(parent['environment_steps']) - sum(base.values())
        if base['training_steps'] < 0:
            raise RuntimeError('父队列分类账为负，拒绝续接')
        checkpoint = parent['safe_checkpoint']
        self.state = {
            'version': 'pipeline_v4_s1_mixed_continuation_v1', 'phase': 'starting',
            'started': parent['started'], 'max_steps': parent['max_steps'], 'max_hours': parent['max_hours'],
            'base_ledger': base, 'environment_steps': parent['environment_steps'],
            'parent': {
                'path': str(self.parent), 'state_sha256': sha256(self.parent / 'state.json'),
                'events_sha256': sha256(self.parent / 'events.jsonl'),
                'checkpoint': checkpoint, 'checkpoint_sha256': sha256(checkpoint),
            },
            'lesson': LESSON, 'checkpoint': checkpoint, 'safe_checkpoint': checkpoint,
            'best_checkpoint': checkpoint, 'last_actor_hash': parent['last_actor_hash'],
            'checkpoint_actor_hashes': {checkpoint: parent['last_actor_hash']},
            'serial': int(parent.get('serial', 9)), 'block': int(parent.get('block', 4)),
            'source_sha256': self.hashes, 'launcher_sha256': self.launcher_hash,
            'baseline_evidence': self.review['baseline_evidence'],
            'exam_history': [], 'latest_exam': None, 'latest_video': None,
        }
        registry = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {'continuations': {}}
        key = self.state['parent']['state_sha256']
        previous = registry['continuations'].get(key)
        if previous and Path(previous['child']) != self.work:
            raise RuntimeError(f'父预算已经由另一子队列继承: {previous["child"]}')
        registry['continuations'][key] = {
            'parent': str(self.parent), 'child': str(self.work),
            'registered_cst': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'source_sha256': self.hashes,
        }
        atomic_json(REGISTRY, registry)
        self._snapshot()
        self._event('continuation_initialized', next_training_seed=44000 + self.state['serial'] + 1,
                    next_global_block=self.state['block'] + 1,
                    replay_weights=PIPELINE_SPEC.replay_weight_dict(LESSON))

    def _reconcile(self):
        super()._reconcile()
        operations = self.journal.get('operations', {}).values()
        self.state['serial'] = max([int(self.parent_state.get('serial', 9)), int(self.state.get('serial', 9))] +
                                   [int(op.get('training_serial') or 0) for op in operations])
        self.state['block'] = max([int(self.parent_state.get('block', 4)), int(self.state.get('block', 4))] +
                                  [int(op.get('global_block') or 0) for op in operations])
        atomic_json(self.state_path, self.state)

    def _event(self, phase, **data):
        self.state.update(phase=phase, updated_cst=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **data)
        atomic_json(self.state_path, self.state)
        with (self.work / 'events.jsonl').open('a') as output:
            output.write(json.dumps(dict(time=self.state['updated_cst'], phase=phase, **data), ensure_ascii=False) + '\n')
        summary = (
            f"S1a混合续训：{phase}；课程2；累计预算{self.state['environment_steps']:,}/{self.state['max_steps']:,}；"
            f"安全存档{self.state.get('safe_checkpoint')}；最新考试{self.state.get('latest_exam')}。\n"
            f"训练回放比例{PIPELINE_SPEC.replay_weight_dict(LESSON)}；父队列`{self.parent}`只读。状态：`{self.work}`。"
        )
        (self.work / 'summary.md').write_text('# S1a混合续训进度\n\n' + summary + '\n')

    def _exam(self, label, checkpoint, lesson, seed, hold, diagnostic=False, count=720,
              category=None, time_pairs=False):
        output = self.work / f'{label}.exam.json'
        operation_id = self._operation_id(label)
        existing = self.journal['operations'].get(operation_id)
        if existing and existing['status'] == 'settled':
            return self._validate_exam(label, self._execute(existing), diagnostic)
        spec = {
            'exam_id': operation_id, 'lesson': lesson, 'seed': seed, 'hold_s': hold,
            'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
            'source_sha256': self.hashes, 'policy_interface': 'unified_command_206_238_v4',
            'manifest_path': str(output.with_suffix('.manifest.json')),
            'exam_kind': 'time_response' if time_pairs else ('fixed_hold' if lesson < 2 else 'movement'),
            'time_pairs': bool(time_pairs),
        }
        spec_path = self.work / f'{label}.spec.json'
        if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
            raise RuntimeError('预注册考试spec发生变化')
        atomic_json(spec_path, spec)
        argv = [sys.executable, '-u', str(ROOT / 'scripts/rsl_rl/check_pipeline.py'),
                '--out', str(output), '--lesson', str(lesson), '--seed', str(seed),
                '--num_envs', str(count), '--checkpoint', str(checkpoint), '--hold', str(hold),
                '--exam_spec', str(spec_path), '--operation_id', operation_id]
        if diagnostic:
            argv += ['--diagnostic']
        if time_pairs:
            argv += ['--time_pairs']
        reserve = fixed_exam_reserve(hold, count) if lesson < 2 else mobile_exam_reserve(count)
        operation = self._begin(label, category or ('diagnostic' if diagnostic else 'exam'), argv,
                                reserve, output)
        data = self._execute(operation)
        return self._validate_exam(label, data, diagnostic)

    def _validate_exam(self, label, data, diagnostic):
        spec = json.loads((self.work / f'{label}.spec.json').read_text())
        if spec['lesson'] < 2:
            return super()._validate_exam(label, data, diagnostic)
        if diagnostic:
            raise RuntimeError('S1移动考试没有获准使用保持诊断路径')
        manifest_path = Path(spec['manifest_path'])
        manifest_hash = sha256(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        rows = manifest.get('rows', [])
        if data.get('manifest_sha256') != manifest_hash or manifest.get('exam_id') != spec['exam_id']:
            raise RuntimeError('S1考试manifest哈希/身份不符')
        if len(rows) != 720 or len({row.get('id') for row in rows}) != 720 or \
                data['metrics'].get('trials') != 720:
            raise RuntimeError('S1考试必须有720个唯一首试次')
        if data.get('exam_kind') != spec.get('exam_kind') or \
                data.get('time_pairs') is not spec.get('time_pairs'):
            raise RuntimeError('S1报告与预注册考试类型不符')
        time_response = spec['exam_kind'] == 'time_response'
        expected_pose = 0. if time_response else 1.
        expected_yaw = 0. if time_response else math.pi
        if any(row.get('initial_pose_scale') != expected_pose or
               not math.isclose(row.get('initial_yaw_range', -1), expected_yaw, abs_tol=1e-9) for row in rows):
            raise RuntimeError('S1考试出生姿态/yaw与该考试类型的冻结分布不符')
        preregistered = [row.get('preregistered_task') for row in rows]
        if any(item is None for item in preregistered) or data.get('manifest') != preregistered:
            raise RuntimeError('S1报告考题与实际出生manifest不一致')
        result_rows = {row.get('id'): row for row in data.get('rows', [])}
        for row, task in zip(rows, preregistered):
            pending = not task['pure_hold']
            requested_hold = row.get('requested_hold_s')
            if row.get('window_pending_commands') is not pending:
                raise RuntimeError('S1初始窗口pending标记与预注册指令数不符')
            if pending:
                if requested_hold is not None:
                    raise RuntimeError('S1移动初始窗尚未确定时必须使用null，不得伪造固定保持窗')
            elif isinstance(requested_hold, bool) or not isinstance(requested_hold, (int, float)) or \
                    not math.isfinite(requested_hold) or requested_hold <= 0:
                raise RuntimeError('S1纯保持初始窗必须为有限正数')
            expected_commands = 0 if task['pure_hold'] else 2
            result = result_rows.get(row['id'])
            if result is None or result.get('planned_commands') != expected_commands or \
                    task.get('command_count') != expected_commands:
                raise RuntimeError('S1逐题计划指令数与manifest不符')
            if not all(math.isclose(float(actual), float(expected), abs_tol=1e-5)
                       for actual, expected in zip(row['start'], task['start'])) or \
                    not all(math.isclose(float(actual), float(expected), abs_tol=1e-5)
                            for actual, expected in zip(row['stand_target'], task['start'])):
                raise RuntimeError('S1实际出生位置与预注册起点不符')
        for command in data.get('commands', []):
            if command.get('unissued'):
                continue
            task = preregistered[command['id']]
            index = command.get('command_index')
            if index not in (1, 2):
                raise RuntimeError('S1实际指令缺少合法序号')
            expected_target = task['target'] if index == 1 else task['start']
            if not all(math.isclose(float(actual), float(expected), abs_tol=1e-5)
                       for actual, expected in zip(command.get('target', []), expected_target)) or \
                    len(command.get('target', [])) != 2:
                raise RuntimeError('S1实际发行目标与预注册任务不符')
            if command.get('category') != task['category'] or \
                    not math.isclose(command.get('budget_fraction', -1), task['budget_fraction'], abs_tol=1e-6):
                raise RuntimeError('S1实际时限类别/比例与预注册任务不符')
            expected_direction = task['direction'] if index == 1 else (task['direction'] + 4) % 8
            if task['direction'] >= 0 and command.get('planned_direction') != expected_direction:
                raise RuntimeError('S1计划移动方向与预注册任务不符')
            if command.get('direction') not in range(8):
                raise RuntimeError('S1实际移动方向记录无效')
            # direction来自真实root到目标，允许连续第二题因正常位置偏差改变扇区；
            # 它参与行为分组，不再被误当作预注册题目的身份字段。
            expected_budget = float(PIPELINE_SPEC.time_budget(
                torch.tensor([command['distance']]), torch.tensor([task['category']]),
                torch.tensor([task['budget_fraction']]))[0])
            if not math.isclose(command.get('budget', -1), expected_budget, abs_tol=.0201):
                raise RuntimeError('S1实际时间预算与距离/类别/比例不符')
        ok, reasons = passes(data, spec['lesson'], dict(spec, manifest_sha256=manifest_hash))
        if data.get('curriculum_passed') != ok:
            raise RuntimeError('S1考试入口与队列重算门禁不一致')
        data['queue_gate_reasons'] = reasons
        return data

    def _training(self, label, checkpoint, smoke=False):
        hook = self.work / f'{label}.completion.json'
        run_name = f'v4_{self.work.name}_{label}'
        if smoke:
            count, updates, seed, serial, kind, global_block = SMOKE_ENVS, 2, 43997, None, 'ppo_smoke', None
        else:
            block_index = int(label.rsplit('b', 1)[1])
            serial = int(self.parent_state.get('serial', 9)) + 1 + block_index
            global_block = int(self.parent_state.get('block', 4)) + 1 + block_index
            self.state['serial'] = max(self.state['serial'], serial)
            self.state['block'] = max(self.state['block'], global_block)
            if self._operation_id(label) not in self.journal['operations']:
                self._event('block_scheduled', lesson_name='S1a_near_mixed', training_seed=44000 + serial,
                            global_block=global_block,
                            replay_weights=PIPELINE_SPEC.replay_weight_dict(LESSON))
            count, updates, seed, kind = NUM_ENVS, UPDATES, 44000 + serial, 'training'
        argv = [str(LAUNCHER), run_name, '--task', TASK, '--num_envs', str(count),
                '--max_iterations', str(updates), '--seed', str(seed), '--cpu_threads', '4',
                '--log_root', str(WORKSPACE / 'runs'), '--ground_completion_file', str(hook),
                '--ground_operation_id', self._operation_id(label),
                'env.pipeline_lesson=2', 'env.pipeline_replay=true',
                'agent.num_steps_per_env=24', 'agent.save_interval=32',
                'agent.algorithm.num_mini_batches=32', '--resume', '--checkpoint', str(checkpoint)]
        operation = self._begin(label, kind, argv, count * 24 * updates, hook,
                                timeout=14400, run_name=run_name, training_serial=serial)
        if operation.get('global_block') != global_block:
            if operation.get('global_block') is not None:
                raise RuntimeError('训练operation的全局块号发生变化')
            operation['global_block'] = global_block
            self._save_journal()
        data = self._execute(operation)
        self._validate_training(data, operation, checkpoint, updates)
        return data

    def _validate_training(self, data, operation, checkpoint, updates):
        replay = data.get('pipeline_replay_report') or {}
        expected_weights = PIPELINE_SPEC.replay_weight_dict(LESSON)
        reset_counts = replay.get('reset_counts', {})
        environment_steps = replay.get('environment_steps', {})
        expected_keys = set(expected_weights)
        checks = (
            data.get('pipeline_lesson') == LESSON,
            data.get('pipeline_replay') is True,
            data.get('source_sha256') == self._operation_source(operation),
            data.get('resume_source') == str(checkpoint),
            data.get('actor_changed_since_start') is True,
            data.get('completed_updates_this_process') == updates,
            data.get('hold_revision', {}).get('explicit_std_reset') is None,
            data.get('runtime_provenance', {}).get('root') == str(ROOT),
            replay.get('enabled') is True and replay.get('current_lesson') == LESSON,
            replay.get('expected_reset_weights') == expected_weights,
            all(reset_counts.get(key, 0) > 0 for key in expected_keys),
            all(environment_steps.get(key, 0) > 0 for key in expected_keys),
            all(reset_counts.get(str(key), 0) == 0 and environment_steps.get(str(key), 0) == 0
                for key in range(len(PIPELINE_SPEC.LESSONS)) if str(key) not in expected_keys),
            sum(environment_steps.values()) == data.get('environment_steps_this_process'),
        )
        if not all(checks):
            raise RuntimeError('S1训练身份/真实混合计数/Actor更新/优化器与std保持/provenance检查失败')
        initial_actor = self.state.get('checkpoint_actor_hashes', {}).get(str(checkpoint))
        if not initial_actor or data.get('initial_tensor_hashes', {}).get('actor') != initial_actor:
            raise RuntimeError('训练初始Actor与指定resume checkpoint不一致')
        checkpoint_path = Path(data.get('checkpoint', ''))
        if not checkpoint_path.is_file() or not checkpoint_path.is_relative_to(WORKSPACE / 'runs'):
            raise RuntimeError('训练存档不存在或写错输出根')
        final_actor = data.get('tensor_hashes', {}).get('actor')
        if operation.get('training_validated'):
            if self.state['checkpoint_actor_hashes'].get(str(checkpoint_path)) != final_actor:
                raise RuntimeError('已验证训练的checkpoint/Actor映射发生变化')
            return
        if final_actor in self.state['checkpoint_actor_hashes'].values():
            raise RuntimeError('候选Actor与既有checkpoint完全重复')
        self.state['checkpoint_actor_hashes'][str(checkpoint_path)] = final_actor
        if operation['kind'] == 'training':
            self.state['last_actor_hash'] = final_actor
        operation['training_validated'] = True
        self._save_journal()

    def _functional(self, label, spawn=False):
        output = self.work / f'{label}.exam.json'
        replay = not spawn
        count = FUNCTIONAL_ENVS if replay else 64
        argv = [sys.executable, '-u', str(ROOT / 'scripts/rsl_rl/check_pipeline.py'),
                '--out', str(output), '--lesson', '2' if replay else '1', '--seed', '7311',
                '--num_envs', str(count), '--functional', '--operation_id', self._operation_id(label)]
        if replay:
            argv += ['--replay']
        else:
            argv += ['--spawn_clearance']
        reserve = count * (221 if spawn else 205)
        operation = self._begin(label, 'spawn' if spawn else 'functional', argv, reserve, output, timeout=3600)
        data = self._execute(operation)
        required = ['shared_206_238_interface', 'hold_no_horizon_or_age',
                    'causal_packet_updates_and_drop_preserves_task', 'true_terminal_bootstrap', 'finite_and_engine_clean']
        if spawn:
            required += ['spawn_urdf_collision_bounds', 'spawn_all_at_nearest_net_boundary',
                         'spawn_positive_control_detected', 'spawn_advance_0p3s_all_1ms_clearance_5cm']
        else:
            required += ['s1_mixed_reset_and_command_distribution', 's1_replay_environment_step_accounting']
        if not data.get('functional_only') or not all(data.get('checks', {}).get(key) for key in required):
            raise RuntimeError('S1混合功能/出生净空预检证据不完整')

    def _preflight(self):
        self._event('preflight')
        preflight_path = self.work / 'preflight.json'
        had_preflight = preflight_path.exists() or self.state.get('preflight_sha256') is not None
        self._functional('preflight_s1_mixed_functional_v2' if self.state.get('source_migration')
                         else 'preflight_s1_mixed_functional')
        self._functional('preflight_spawn', spawn=True)
        # 预检永久锚定父safe；晋级后的恢复不得用新safe重建旧operation argv。
        parent_checkpoint = self.state['parent']['checkpoint']
        self._training('preflight_s1_mixed_ppo_smoke', parent_checkpoint, smoke=True)
        cost = self._exam('preflight_cost64_hold60', parent_checkpoint, 1, 73111, 60.,
                          diagnostic=True, count=64, category='functional')
        labels = ('preflight_s1_mixed_functional_v2' if self.state.get('source_migration')
                  else 'preflight_s1_mixed_functional', 'preflight_spawn',
                  'preflight_s1_mixed_ppo_smoke', 'preflight_cost64_hold60')
        evidence = {}
        operations = []
        for label in labels:
            operation = self.journal['operations'][self._operation_id(label)]
            operations.append(operation)
            if operation.get('status') != 'settled' or operation.get('uncertain') or \
                    operation.get('evidence_sha256') != sha256(operation['output']):
                raise RuntimeError('预检汇总只能引用确定且未篡改的settled操作')
            evidence[label] = {'path': operation['output'], 'sha256': sha256(operation['output']),
                               'environment_steps': operation['actual_steps']}
        sources = [self._operation_source(operation) for operation in operations]
        launchers = {self._operation_launcher(operation) for operation in operations}
        if any(source != sources[0] for source in sources[1:]) or len(launchers) != 1:
            raise RuntimeError('四项S1预检的启动源码/launcher不一致')
        expected = {
            'passed': True, 'source_sha256': sources[0], 'launcher_sha256': next(iter(launchers)),
            'parent_state_sha256': self.state['parent']['state_sha256'], 'evidence': evidence,
            'environment_steps': sum(item['environment_steps'] for item in evidence.values()),
            'cost64_hold60_elapsed_s': cost['report']['elapsed_s'],
            'replay_weights': PIPELINE_SPEC.replay_weight_dict(LESSON),
            'scope': 'S1真实混合reset/指令/账本、出生净空、真实PPO更新及60秒成本；均非课程通过',
        }
        if had_preflight:
            if not preflight_path.is_file():
                raise RuntimeError('原S1 preflight已登记但文件缺失，禁止重建')
            if json.loads(preflight_path.read_text()) != expected:
                raise RuntimeError('原S1 preflight与已结算证据不符，禁止改写')
            digest = sha256(preflight_path)
            if self.state.get('preflight_sha256') not in (None, digest):
                raise RuntimeError('原S1 preflight哈希与state不符')
            if self.review.get('approval_scope') == 's1_training' and self.review.get('preflight_sha256') != digest:
                raise RuntimeError('S1训练批准未绑定原preflight')
            self._event('preflight_replayed', preflight=str(preflight_path), preflight_sha256=digest)
            return
        atomic_json(preflight_path, expected)
        self._event('awaiting_independent_launch_review', preflight=str(preflight_path),
                    preflight_sha256=sha256(preflight_path))

    def _require_launch_approval(self):
        preflight = self.work / 'preflight.json'
        if not preflight.is_file():
            raise RuntimeError('缺完整S1预检汇总')
        if self.review.get('approval_scope') != 's1_training':
            return False
        if self.review.get('preflight_sha256') != sha256(preflight):
            raise RuntimeError('最终S1训练批准未绑定当前预检证据')
        return True

    def _baseline_report(self, label):
        evidence = self.state['baseline_evidence'][label]
        path = Path(evidence['path'])
        if not path.is_file() or sha256(path) != evidence['sha256']:
            raise RuntimeError('冻结回归基线在训练期间缺失或被替换: ' + label)
        return json.loads(path.read_text())

    def _regression(self, label, candidate, baseline_label):
        baseline_evidence = self.state['baseline_evidence'][baseline_label]
        baseline = self._baseline_report(baseline_label)
        comparison = compare_hold_regression(candidate, baseline, baseline_evidence['checkpoint'],
                                            baseline_evidence['lesson'])
        output = self.work / f'{label}.regression.json'
        if output.exists():
            if json.loads(output.read_text()) != comparison:
                raise RuntimeError('既有回归比较与冻结输入不一致，禁止改写')
        else:
            atomic_json(output, comparison)
        return comparison

    def _record_exam(self, label):
        path = str(self.work / f'{label}.exam.json')
        if path not in self.state['exam_history']:
            self.state['exam_history'].append(path)
        self.state['latest_exam'] = path

    def run(self):
        if self.state.get('phase') in ('awaiting_independent_stage_review', 'lesson_budget_exhausted',
                                      'budget_exhausted'):
            return
        try:
            self._preflight()
            if not self._require_launch_approval():
                return
            self._event('s1_launch_approved', approved_lesson=LESSON,
                        replay_weights=PIPELINE_SPEC.replay_weight_dict(LESSON))
            pending = self.state.get('pending_stage_review')
            if pending is not None:
                # safe已在全部门禁后原子持久化；恢复只续完通过录像，不重放旧训练argv。
                if pending.get('lesson') != LESSON or pending.get('blocked_lesson') != 3 or \
                        pending.get('checkpoint') != self.state.get('safe_checkpoint') or \
                        pending.get('label') not in ('L2_b0', 'L2_b1', 'L2_b2'):
                    raise RuntimeError('持久化的S1晋级收尾身份与safe不符')
                self._video(pending['label'] + '_passed', pending['checkpoint'], LESSON)
                self._event('awaiting_independent_stage_review', blocked_lesson=3,
                            safe_checkpoint=pending['checkpoint'])
                return
            for block in range(3):
                checkpoint = self.state['safe_checkpoint']
                validation_reserve = 3 * MOBILE_EXAM_RESERVE + FULL_EXAM_RESERVE + DEFAULT_RESERVE + 800
                self._verify(TRAINING_RESERVE + validation_reserve)
                remaining = self.state['max_hours'] * 3600 - (time.time() - self.state['started'])
                if remaining < 10 * 3600:
                    raise BudgetEnd('不足一个S1混合训练块及整套回归的10小时保守墙钟预留')
                trained = self._training(f'L2_b{block}', checkpoint)
                candidate = trained['checkpoint']
                self.state['checkpoint'] = candidate
                self._event('trained', checkpoint=candidate, safe_checkpoint=self.state['safe_checkpoint'],
                            replay=trained['pipeline_replay_report'])
                self._video(f'L2_b{block}', candidate, LESSON)
                okay = True

                for seed, role in ((MAIN_SEED, 'main'), (INDEPENDENT_SEED, 'independent')):
                    label = f'L2_b{block}_{role}_seed{seed}'
                    if block == 0 and seed == MAIN_SEED and self.state.get('source_migration', {}).get(
                            'kind') == 's1_movement_manifest_pending_window_v1':
                        label += '_manifest_v2'
                    report = self._exam(label, candidate, LESSON, seed, 0.)
                    self._record_exam(label)
                    okay = okay and report['curriculum_passed']
                label = f'L2_b{block}_time_response'
                response = self._exam(label, candidate, LESSON, TIME_RESPONSE_SEED, 0., time_pairs=True)
                self._record_exam(label)
                okay = okay and response.get('time_response', {}).get('pass', False)

                for seed in SEEDS:
                    label = f'L2_b{block}_default_seed{seed}_hold6'
                    report = self._exam(label, candidate, 0, seed, 6.)
                    self._record_exam(label)
                    baseline_label = f'S0a_baseline_seed{seed}_hold6'
                    comparison = self._regression(label, report, baseline_label)
                    okay = okay and report['curriculum_passed'] and comparison['passed']
                for seed, role in zip(SEEDS, ('main', 'independent')):
                    for hold in HOLDS:
                        label = f'L2_b{block}_persistent_{role}_seed{seed}_hold{int(hold)}'
                        report = self._exam(label, candidate, 1, seed, hold)
                        self._record_exam(label)
                        baseline_label = f'L1_b0_{role}_seed{seed}_hold{int(hold)}'
                        comparison = self._regression(label, report, baseline_label)
                        okay = okay and report['curriculum_passed'] and comparison['passed']

                self._event('examined', latest_exam=self.state['latest_exam'], block_okay=okay)
                if not okay:
                    self._event('block_failed', rejected_candidate=candidate,
                                next_resume_source=self.state['safe_checkpoint'])
                    continue
                self.state['safe_checkpoint'] = candidate
                self.state['best_checkpoint'] = candidate
                pending = {'lesson': LESSON, 'blocked_lesson': 3,
                           'label': f'L2_b{block}', 'checkpoint': candidate}
                self._event('promoted', safe_checkpoint=candidate, scope='S1a_only_not_S1b',
                            pending_stage_review=pending)
                self._video(f'L2_b{block}_passed', candidate, LESSON)
                self._event('awaiting_independent_stage_review', blocked_lesson=3,
                            safe_checkpoint=candidate)
                return
            self._event('lesson_budget_exhausted', failed_lesson=LESSON)
        except BudgetEnd as error:
            self._event('budget_exhausted', reason=str(error))
        except OperationPending as error:
            self._event('operation_pending', reason=str(error))
            raise
        except BaseException as error:
            self._event('failed_stop', error=repr(error), traceback=traceback.format_exc())
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--recover', action='store_true')
    args = parser.parse_args()
    queue = S1ContinuationQueue(args)
    queue.run()


if __name__ == '__main__':
    main()
