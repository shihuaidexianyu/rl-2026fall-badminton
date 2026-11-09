"""Pipeline v4 S0a->S0b专用续接队列；保留父预算、可收养进程、恰好一次结算。"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from ground_command_run import atomic_json, engine_errors, source_hashes
from pipeline_exam import (
    REGRESSION_MAX_DROP,
    S0B_MAX_BAD_STREAK_S,
    S0B_MAX_HOLD_ERROR_M,
    compare_default_regression,
    passes,
)

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent.parent if ROOT.parent.name == 'worktrees' else ROOT.parent
LAUNCHER = WORKSPACE / 'bin/bl-train'
REGISTRY = WORKSPACE / 'results/queues/pipeline_v4_continuations.json'
TASK = 'BadmintonLab-Pipeline-v4'
NUM_ENVS = 16384
UPDATES = 95
SEEDS = (71111, 72011)
HOLDS = (6., 20., 60.)
DIAGNOSTIC_HOLDS = (120., 300.)
CATEGORY = {
    'training': 'training_steps', 'exam': 'evaluation_steps', 'diagnostic': 'evaluation_steps',
    'video': 'video_steps', 'functional': 'preflight_steps', 'spawn': 'preflight_steps',
    'ppo_smoke': 'preflight_steps',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command_sha256(argv):
    return hashlib.sha256(json.dumps(argv, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def process_ticks(pid):
    return Path(f'/proc/{int(pid)}/stat').read_text().split()[21]


def process_alive(pid, ticks):
    try:
        stat = Path(f'/proc/{int(pid)}/stat').read_text().split()
        return stat[21] == str(ticks) and stat[2] != 'Z'
    except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError):
        return False


def fixed_exam_reserve(hold, count=720):
    return count * (round(hold / .02) + 5)


FULL_EXAM_RESERVE = 2 * sum(fixed_exam_reserve(hold) for hold in HOLDS)
DEFAULT_RESERVE = 2 * fixed_exam_reserve(6.)
BASELINE_RESERVE = DEFAULT_RESERVE
DIAGNOSTIC_RESERVE = sum(fixed_exam_reserve(hold) for hold in DIAGNOSTIC_HOLDS)
TRAINING_RESERVE = NUM_ENVS * 24 * UPDATES


class BudgetEnd(RuntimeError):
    pass


class OperationPending(RuntimeError):
    pass


class ContinuationQueue:
    def __init__(self, args):
        self.work = args.work.resolve()
        self.parent = args.parent.resolve()
        self.review_path = args.review.resolve()
        self.recover = args.recover
        self._children = {}
        if self.work == self.parent or self.work.parent != (WORKSPACE / 'results/queues'):
            raise RuntimeError('子队列必须位于工作区results/queues，且不能覆盖父队列')
        self.work.mkdir(parents=True, exist_ok=True)
        self.lock = open(WORKSPACE / 'tmp/ground_revised_training.lock', 'a+')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('已有训练/续接队列持有全局锁，禁止重复继承预算') from error
        self.hashes = source_hashes()
        self.launcher_hash = sha256(LAUNCHER)
        self.review = json.loads(self.review_path.read_text())
        self.parent_state = json.loads((self.parent / 'state.json').read_text())
        self._validate_review_and_parent()
        self.state_path = self.work / 'state.json'
        self.journal_path = self.work / 'operations.json'
        self.journal = (json.loads(self.journal_path.read_text())
                        if self.journal_path.exists() else {'version': 1, 'operations': {}})
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            self._validate_existing_state()
        else:
            if self.review.get('approval_scope') != 'preflight_only':
                raise RuntimeError('首次续接只能跑预检；真实S0b训练需要预检后的独立发布批准')
            self._initialize_state()
        self.state.update(pid=os.getpid(), start_ticks=process_ticks(os.getpid()),
                          review_sha256=sha256(self.review_path))
        self._reconcile()
        if self.state.get('phase') == 'failed_stop' and not self.recover:
            raise RuntimeError('队列处于failed_stop；必须审计后用--recover显式恢复，不会自动重试')

    def _validate_review_and_parent(self):
        review = self.review
        parent_review = review.get('parent', {})
        expected_parent = {
            'path': str(self.parent),
            'state_sha256': sha256(self.parent / 'state.json'),
            'events_sha256': sha256(self.parent / 'events.jsonl'),
            'checkpoint': self.parent_state.get('safe_checkpoint'),
            'checkpoint_sha256': sha256(self.parent_state['safe_checkpoint']),
        }
        if review.get('status') != 'approved' or review.get('approved_lessons') != [1]:
            raise RuntimeError('独立审查必须只批准lesson1，不能借续接自动批准S1')
        if review.get('source_sha256') != self.hashes or review.get('launcher_sha256') != self.launcher_hash:
            raise RuntimeError('审查未绑定当前worktree源码和真实启动器')
        if parent_review != expected_parent:
            raise RuntimeError('审查中的父队列/存档哈希与当前证据不符')
        if self.parent_state.get('phase') != 'awaiting_independent_stage_review' or self.parent_state.get('blocked_lesson') != 1:
            raise RuntimeError('父队列不是可续接的S0a已审查终态')
        if process_alive(self.parent_state.get('pid', -1), self.parent_state.get('start_ticks')):
            raise RuntimeError('父队列进程仍存活，禁止派生第二份预算')
        gate = review.get('gate', {})
        expected_gate = dict(max_bad_streak_s=S0B_MAX_BAD_STREAK_S,
                             max_hold_error_m=S0B_MAX_HOLD_ERROR_M,
                             regression_max_drop=REGRESSION_MAX_DROP,
                             seeds=list(SEEDS), holds=list(HOLDS), default_hold_s=6.,
                             diagnostic_holds_s=list(DIAGNOSTIC_HOLDS))
        if gate != expected_gate:
            raise RuntimeError('S0b双种子/固定窗/失稳/漂移/回归考规未获同值批准')
        if review.get('approval_scope') not in ('preflight_only', 's0b_training'):
            raise RuntimeError('未知审查批准范围')

    def _validate_existing_state(self):
        state = self.state
        if state.get('parent', {}).get('state_sha256') != sha256(self.parent / 'state.json'):
            raise RuntimeError('父state在续接后发生变化')
        if state.get('started') != self.parent_state['started']:
            raise RuntimeError('子队列重置了绝对墙钟起点')
        if state.get('max_steps') != self.parent_state['max_steps'] or state.get('max_hours') != self.parent_state['max_hours']:
            raise RuntimeError('子队列预算必须逐值继承，CLI不能提高')
        migration = self.review.get('source_migration')
        recorded = state.get('source_migration')
        if recorded is not None:
            if migration != recorded:
                # 二次迁移必须显式恢复并绑定完整上一次迁移；具体故障仍由子类严格白名单校验。
                if not self.recover or not isinstance(migration, dict) or \
                        migration.get('previous_source_migration') != recorded:
                    raise RuntimeError('持久化源码迁移与本次独立审查不符')
                self._apply_source_migration(migration)
        elif migration is not None:
            self._apply_source_migration(migration)
        if state.get('source_sha256') != self.hashes or state.get('launcher_sha256') != self.launcher_hash:
            raise RuntimeError('续接中的源码或启动器变化，禁止沿用旧批准')

    def _apply_source_migration(self, migration):
        """只允许审查绑定的L1_b0训练/录像ID冲突修复；不修改旧journal或报告。"""
        if not self.recover or migration.get('kind') != 's0b_video_operation_id_collision_v1':
            raise RuntimeError('源码迁移仅限于显式恢复的已审查录像ID冲突')
        if migration.get('child_queue') != str(self.work):
            raise RuntimeError('源码迁移绑定了另一子队列')
        for key, path in (
                ('failed_state_sha256', self.state_path),
                ('failed_journal_sha256', self.journal_path),
                ('failed_events_sha256', self.work / 'events.jsonl')):
            if migration.get(key) != sha256(path):
                raise RuntimeError(f'源码迁移的故障证据哈希不符: {key}')
        previous_path = Path(migration.get('previous_launch_review_path', ''))
        if not previous_path.is_file() or migration.get('previous_launch_review_sha256') != sha256(previous_path):
            raise RuntimeError('源码迁移的旧launch review链不符')
        previous = json.loads(previous_path.read_text())
        old = migration.get('old_source_sha256')
        new = migration.get('new_source_sha256')
        if self.state.get('review_sha256') != migration['previous_launch_review_sha256']:
            raise RuntimeError('failed state未绑定旧launch review')
        if old != self.state.get('source_sha256') or new != self.hashes:
            raise RuntimeError('源码迁移旧/新源码身份不符')
        if previous.get('source_sha256') != old or previous.get('child_queue') != str(self.work):
            raise RuntimeError('旧launch review未批准迁移前源码/子队列')
        if not isinstance(old, dict) or old.keys() != new.keys():
            raise RuntimeError('源码迁移前后受控文件集合不同')
        changed = [name for name in old if old[name] != new[name]]
        if changed != ['scripts/rsl_rl/queue_s0b_continuation.py']:
            raise RuntimeError('源码迁移只允许修改队列编排脚本')
        if migration.get('old_launcher_sha256') != previous.get('launcher_sha256') or \
                migration.get('new_launcher_sha256') != self.launcher_hash or \
                migration.get('old_launcher_sha256') != migration.get('new_launcher_sha256'):
            raise RuntimeError('源码迁移不得改变launcher')
        preflight_path = self.work / 'preflight.json'
        if not preflight_path.is_file() or migration.get('original_preflight_sha256') != sha256(preflight_path):
            raise RuntimeError('原preflight缺失或哈希不符，禁止重建')
        preflight = json.loads(preflight_path.read_text())
        if preflight.get('source_sha256') != old or previous.get('preflight_sha256') != sha256(preflight_path):
            raise RuntimeError('原preflight未绑定旧源码/旧批准')
        if self.state.get('phase') != 'failed_stop' or self.state.get('active_label') != 'L1_b0' or \
                self.state.get('error') != "RuntimeError('恢复操作命令或标签发生变化，拒绝接续')":
            raise RuntimeError('当前不是已批准的L1_b0录像ID冲突现场')
        invariant_names = {
            'started', 'max_steps', 'max_hours', 'base_ledger', 'environment_steps',
            'preflight_steps', 'training_steps', 'evaluation_steps', 'video_steps',
            'failed_reservation_steps', 'operations_settled', 'serial', 'block', 'checkpoint',
            'safe_checkpoint', 'best_checkpoint', 'last_actor_hash', 'parent_actor_hash',
            'exam_history', 'diagnostics', 'latest_exam', 'latest_video',
        }
        invariants = migration.get('state_invariants')
        if not isinstance(invariants, dict) or set(invariants) != invariant_names or \
                any(self.state.get(key) != value for key, value in invariants.items()):
            raise RuntimeError('源码迁移不得改变预算、账本、checkpoint链或历史')
        operations = self.journal.get('operations', {})
        expected_labels = {
            'preflight_functional', 'preflight_spawn', 'preflight_ppo_smoke',
            'preflight_cost64_hold60', 'S0a_baseline_seed71111_hold6',
            'S0a_baseline_seed72011_hold6', 'L1_b0',
        }
        if len(operations) != 7 or {op.get('label') for op in operations.values()} != expected_labels or \
                migration.get('legacy_operation_ids') != sorted(operations):
            raise RuntimeError('legacy操作集合不是已批准的七项 settled 操作')
        for operation_id, operation in operations.items():
            if operation.get('status') != 'settled' or operation.get('uncertain') or \
                    'source_sha256' in operation or 'launcher_sha256' in operation:
                raise RuntimeError('legacy操作状态或provenance不符合迁移边界')
            output = Path(operation['output'])
            if not output.is_file() or operation.get('evidence_sha256') != sha256(output):
                raise RuntimeError('legacy操作证据缺失或已被替换')
            data = json.loads(output.read_text())
            identity = data.get('operation_id') or data.get('exam_id')
            used = data.get('environment_steps_this_process', data.get('environment_steps'))
            if identity != operation_id or used != operation.get('actual_steps') or data.get('source_sha256') != old:
                raise RuntimeError('legacy操作输出身份、步数或源码不符')
        training_id = self._operation_id('L1_b0')
        operation = operations.get(training_id)
        if not operation or operation.get('kind') != 'training' or self.state.get('active_operation') != training_id:
            raise RuntimeError('故障active operation不是已结算的L1_b0训练')
        completion = json.loads(Path(operation['output']).read_text())
        candidate = Path(completion.get('checkpoint', ''))
        resume = Path(completion.get('resume_source', ''))
        if completion.get('state') != 'completed' or completion.get('completed_updates_this_process') != 95 or \
                completion.get('environment_steps_this_process') != 37_355_520 or \
                completion.get('actor_changed_since_start') is not True or \
                not candidate.is_file() or not candidate.is_relative_to(WORKSPACE / 'runs') or \
                resume != Path(self.state['parent']['checkpoint']):
            raise RuntimeError('L1_b0 final hook不满足已批准的完成/恢复身份')
        if self.state.get('checkpoint') != str(candidate) or \
                self.state.get('safe_checkpoint') != str(resume) or self.state.get('best_checkpoint') != str(resume) or \
                self.state.get('last_actor_hash') != completion.get('tensor_hashes', {}).get('actor'):
            raise RuntimeError('候选或safe链在故障后发生变化')
        expected_training = {
            'operation_id': training_id,
            'argv_sha256': operation['argv_sha256'],
            'evidence_sha256': operation['evidence_sha256'],
            'actual_steps': operation['actual_steps'],
            'updates': 95,
            'candidate_path': str(candidate),
            'candidate_sha256': sha256(candidate),
            'resume_source_path': str(resume),
            'resume_source_sha256': sha256(resume),
            'initial_actor_hash': completion['initial_tensor_hashes']['actor'],
            'final_actor_hash': completion['tensor_hashes']['actor'],
        }
        if migration.get('L1_b0') != expected_training:
            raise RuntimeError('L1_b0 completion/candidate/Actor证据与恢复审查不符')
        video = WORKSPACE / 'videos' / self.work.name / 'L1_b0_lesson1.mp4'
        expected_video = {
            'label': 'L1_b0_video', 'operation_id': self._operation_id('L1_b0_video'),
            'media_label': 'L1_b0', 'lesson': 1, 'video': str(video),
            'output': str(video.with_suffix('.json')), 'checkpoint': str(candidate), 'reserve_steps': 400,
        }
        if migration.get('expected_new_video') != expected_video:
            raise RuntimeError('新录像操作身份/路径/候选与恢复审查不符')
        collision_paths = [video, video.with_suffix('.json'), self.work / 'L1_b0_video.process.json',
                           self.work / 'L1_b0_video.log']
        if any(path.exists() for path in collision_paths):
            raise RuntimeError('故障现场已有意外录像/启动痕迹，拒绝迁移')
        self.state['source_sha256'] = self.hashes
        self.state['source_migration'] = migration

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
            'version': 'pipeline_v4_s0b_continuation_v1', 'phase': 'starting',
            'started': parent['started'], 'max_steps': parent['max_steps'], 'max_hours': parent['max_hours'],
            'base_ledger': base, 'environment_steps': parent['environment_steps'],
            'parent': {
                'path': str(self.parent), 'state_sha256': sha256(self.parent / 'state.json'),
                'events_sha256': sha256(self.parent / 'events.jsonl'),
                'checkpoint': checkpoint, 'checkpoint_sha256': sha256(checkpoint),
            },
            'lesson': 1, 'checkpoint': checkpoint, 'safe_checkpoint': checkpoint, 'best_checkpoint': checkpoint,
            'last_actor_hash': parent['last_actor_hash'], 'parent_actor_hash': parent['last_actor_hash'],
            'serial': 8, 'block': 3,
            'source_sha256': self.hashes, 'launcher_sha256': self.launcher_hash,
            'exam_history': [], 'diagnostics': [], 'latest_exam': None, 'latest_video': None,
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
        self._event('continuation_initialized', next_training_seed=44009, next_global_block=4)

    def _snapshot(self):
        for name in self.hashes:
            destination = self.work / 'source_snapshot' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / name).read_bytes())
        (self.work / 'bl-train.snapshot').write_bytes(LAUNCHER.read_bytes())
        (self.work / 'review.snapshot.json').write_bytes(self.review_path.read_bytes())
        (self.work / 'git.diff').write_text(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT, text=True))

    def _reconcile(self):
        totals = dict(self.state['base_ledger'])
        totals.setdefault('failed_reservation_steps', 0)
        settled = 0
        for operation in self.journal.get('operations', {}).values():
            if operation.get('status') != 'settled':
                continue
            settled += 1
            category = 'failed_reservation_steps' if operation.get('uncertain') else CATEGORY[operation['kind']]
            totals[category] = totals.get(category, 0) + int(operation['actual_steps'])
        self.state.update(totals)
        self.state['environment_steps'] = sum(totals.values())
        self.state['operations_settled'] = settled
        self.state['serial'] = max(
            [8] + [op.get('training_serial') or 8 for op in self.journal.get('operations', {}).values()])
        atomic_json(self.state_path, self.state)

    def _event(self, phase, **data):
        self.state.update(phase=phase, updated_cst=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **data)
        atomic_json(self.state_path, self.state)
        with (self.work / 'events.jsonl').open('a') as output:
            output.write(json.dumps(dict(time=self.state['updated_cst'], phase=phase, **data), ensure_ascii=False) + '\n')
        summary = (
            f"S0b续接：{phase}；课程1；累计预算{self.state['environment_steps']:,}/{self.state['max_steps']:,}；"
            f"安全存档{self.state.get('safe_checkpoint')}；最新考试{self.state.get('latest_exam')}。\n"
            f"父队列`{self.parent}`只读；绝对开始时间未重置。状态：`{self.work}`。"
        )
        (self.work / 'summary.md').write_text('# S0b安全续接进度\n\n' + summary + '\n')

    def _save_journal(self):
        atomic_json(self.journal_path, self.journal)
        self._reconcile()

    def _verify(self, reserve=0, wall_reserve=0):
        if source_hashes() != self.hashes or sha256(LAUNCHER) != self.launcher_hash:
            raise RuntimeError('源码/启动器变化，停止新增操作')
        if sha256(self.parent / 'state.json') != self.state['parent']['state_sha256'] or \
                sha256(self.parent / 'events.jsonl') != self.state['parent']['events_sha256']:
            raise RuntimeError('父state/events发生变化')
        if self.state['environment_steps'] + reserve > self.state['max_steps']:
            raise BudgetEnd('样本预算不足，含整套验证预留')
        remaining = self.state['max_hours'] * 3600 - (time.time() - self.state['started'])
        if remaining < wall_reserve:
            raise BudgetEnd(f'原36小时墙钟剩余{remaining:.1f}s，小于本操作保守预留{wall_reserve:.1f}s')
        if os.statvfs(WORKSPACE).f_bavail * os.statvfs(WORKSPACE).f_frsize < 8 * 1024 ** 3:
            raise RuntimeError('磁盘不足8GB')

    def _operation_id(self, label):
        nonce = hashlib.sha256((self.state['parent']['state_sha256'] + ':' + self.work.name + ':' + label).encode()).hexdigest()[:20]
        return f'{self.work.name}:{label}:{nonce}'

    def _operation_source(self, operation):
        migration = self.state.get('source_migration')
        legacy = migration and operation['id'] in migration['legacy_operation_ids']
        source = operation.get('source_sha256')
        if legacy:
            if source not in (None, migration['old_source_sha256']):
                raise RuntimeError('legacy operation的源码provenance被改变')
            return migration['old_source_sha256']
        if source is None:
            if migration:
                raise RuntimeError('迁移后的新operation缺少显式源码provenance')
            return self.hashes
        if source != self.hashes:
            raise RuntimeError('新operation不得继承旧源码身份')
        return source

    def _operation_launcher(self, operation):
        migration = self.state.get('source_migration')
        legacy = migration and operation['id'] in migration['legacy_operation_ids']
        launcher = operation.get('launcher_sha256')
        if legacy:
            if launcher not in (None, migration['old_launcher_sha256']):
                raise RuntimeError('legacy operation的launcher provenance被改变')
            return migration['old_launcher_sha256']
        if launcher is None:
            if migration:
                raise RuntimeError('迁移后的新operation缺少显式launcher provenance')
            return self.launcher_hash
        if launcher != self.launcher_hash:
            raise RuntimeError('新operation不得继承旧launcher身份')
        return launcher

    def _begin(self, label, kind, argv, reserve, output, timeout=14400, run_name=None, training_serial=None):
        operation_id = self._operation_id(label)
        existing = self.journal['operations'].get(operation_id)
        if existing:
            if existing['argv_sha256'] != command_sha256(argv) or existing['label'] != label:
                raise RuntimeError('恢复操作命令或标签发生变化，拒绝接续')
            return existing
        self._verify(reserve)
        operation = {
            'id': operation_id, 'nonce': operation_id.rsplit(':', 1)[1], 'label': label, 'kind': kind,
            'argv': argv, 'argv_sha256': command_sha256(argv), 'reserve_steps': int(reserve),
            'output': str(output), 'timeout_s': int(timeout), 'status': 'prepared',
            'created_cst': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'process_record': str(self.work / f'{label}.process.json'), 'log': str(self.work / f'{label}.log'),
            'run_name': run_name, 'training_serial': training_serial,
            'source_sha256': self.hashes, 'launcher_sha256': self.launcher_hash,
        }
        self.journal['operations'][operation_id] = operation
        self._save_journal()
        self._event('operation_prepared', active_label=label, active_operation=operation_id,
                    reserve_steps=reserve, active_command=argv)
        return operation

    def _environment(self):
        environment = dict(os.environ)
        environment['BADMINTON_HOME'] = str(WORKSPACE)
        environment['BADMINTON_PROJECT'] = str(ROOT)
        environment['PYTHONPATH'] = str(ROOT / 'source/badmintonlab_game') + (
            ':' + environment['PYTHONPATH'] if environment.get('PYTHONPATH') else '')
        return environment

    def _launch(self, operation):
        if operation['status'] in ('settled', 'launched'):
            return
        if operation['status'] not in ('prepared', 'launching'):
            raise RuntimeError('未知操作状态: ' + operation['status'])
        output = Path(operation['output'])
        record = Path(operation['process_record'])
        is_training = operation['kind'] in ('training', 'ppo_smoke')
        matches = self._training_progress(operation) if is_training else []
        # launching是Popen前已持久化的启动意图；恢复时缺record只能等待/人工核查，不能重开。
        if operation['status'] == 'launching':
            if is_training:
                tmux = subprocess.run(['tmux', 'has-session', '-t', 'train-' + operation['run_name']],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
                if output.exists() or matches or tmux:
                    operation['status'] = 'launched'
                    self._save_journal()
                    return
            elif record.is_file():
                data = json.loads(record.read_text())
                if data.get('operation_id') != operation['id'] or data.get('argv') != operation['argv']:
                    raise RuntimeError('进程收养记录身份不符')
                operation.update(status='launched', pid=data['pid'], process_start_ticks=data['process_start_ticks'],
                                 launched_at=record.stat().st_mtime)
                self._save_journal()
                return
            raise OperationPending(f'{operation["label"]}已有启动意图但暂无可收养记录；禁止重复Popen')
        # prepared状态也可能位于上次Popen之后，先检查所有可收养证据。
        if is_training:
            tmux = subprocess.run(['tmux', 'has-session', '-t', 'train-' + operation['run_name']],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
            if output.exists() or matches or tmux:
                operation.update(status='launched', launched_at=time.time())
                self._save_journal()
                return
        elif record.is_file():
            data = json.loads(record.read_text())
            if data.get('operation_id') != operation['id'] or data.get('argv') != operation['argv']:
                raise RuntimeError('进程收养记录身份不符')
            operation.update(status='launched', pid=data['pid'], process_start_ticks=data['process_start_ticks'],
                             launched_at=record.stat().st_mtime)
            self._save_journal()
            return
        if output.exists() or Path(operation['log']).exists():
            self._settle(operation, operation['reserve_steps'], uncertain=True)
            raise RuntimeError('预启动路径已有冲突证据，保守结算并停止')
        self._verify(operation['reserve_steps'], operation['timeout_s'])
        operation.update(status='launching', launched_at=time.time())
        self._save_journal()
        self._event('operation_launching', active_label=operation['label'], active_operation=operation['id'])
        if is_training:
            with Path(operation['log']).open('w') as log:
                result = subprocess.run(operation['argv'], cwd=ROOT, env=self._environment(),
                                        stdout=log, stderr=subprocess.STDOUT, timeout=60)
            if result.returncode:
                self._settle(operation, operation['reserve_steps'], uncertain=True)
                raise RuntimeError(f'训练启动器返回{result.returncode}，无法证明未启动，保守结算')
        else:
            wrapper = [sys.executable, '-u', str(ROOT / 'scripts/rsl_rl/operation_exec.py'),
                       '--record', operation['process_record'], '--operation_id', operation['id'],
                       '--log', operation['log'], '--'] + operation['argv']
            process = subprocess.Popen(wrapper, cwd=ROOT, env=self._environment(),
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._children[operation['id']] = process
            operation.update(pid=process.pid, process_start_ticks=process_ticks(process.pid))
        operation['status'] = 'launched'
        self._save_journal()
        self._event('operation_launched', active_label=operation['label'], active_operation=operation['id'])

    def _training_progress(self, operation):
        if not operation.get('run_name'):
            return []
        return sorted((WORKSPACE / 'runs/badmintonlab_pipeline_v4').glob(
            '*_' + operation['run_name'] + '/ground_progress.json'))

    def _wait(self, operation):
        if operation['status'] == 'settled':
            return
        self._launch(operation)
        if operation['kind'] in ('training', 'ppo_smoke'):
            self._wait_training(operation)
        else:
            self._wait_direct(operation)

    def _wait_direct(self, operation):
        record_path = Path(operation['process_record'])
        if record_path.is_file():
            record = json.loads(record_path.read_text())
            if record.get('operation_id') != operation['id']:
                raise RuntimeError('直接操作进程记录ID不符')
            operation.update(pid=record['pid'], process_start_ticks=record['process_start_ticks'])
        pid, ticks = operation.get('pid'), operation.get('process_start_ticks')
        while pid and process_alive(pid, ticks):
            if time.time() >= self.state['started'] + self.state['max_hours'] * 3600:
                raise OperationPending(f'{operation["label"]}已到原墙钟截止但仍在运行；不擅杀，禁止后续操作')
            if time.time() - operation['launched_at'] > operation['timeout_s']:
                raise OperationPending(f'{operation["label"]}仍在运行且超时；不杀进程，保留供恢复')
            time.sleep(5)
        child = self._children.get(operation['id'])
        if child is not None:
            child.wait(timeout=5)
        self._finalize(operation)

    def _wait_training(self, operation):
        while True:
            hook = Path(operation['output'])
            progress = self._training_progress(operation)
            if len(progress) > 1:
                raise RuntimeError('同一run_name出现多个训练目录，拒绝猜测接续')
            hook_data = None
            if hook.is_file():
                try:
                    hook_data = json.loads(hook.read_text())
                except ValueError:
                    hook_data = None
            if hook_data is not None and hook_data.get('operation_id') != operation['id']:
                raise RuntimeError('训练hook的operation_id不符')
            used = hook_data.get('environment_steps_this_process') if hook_data else None
            trusted_final = bool(hook_data and hook_data.get('state') in ('completed', 'failed')
                                 and isinstance(used, int) and used >= 0
                                 and hook_data.get('training_pid') is not None
                                 and hook_data.get('process_start_ticks') is not None)
            progress_data = None
            if not trusted_final and progress:
                try:
                    progress_data = json.loads(progress[0].read_text())
                except ValueError:
                    progress_data = None
                if progress_data is not None and progress_data.get('operation_id') != operation['id']:
                    raise RuntimeError('训练progress的operation_id不符')
            liveness_data = hook_data if trusted_final else (progress_data or hook_data)
            alive = bool(liveness_data and process_alive(liveness_data.get('training_pid', -1),
                                                         liveness_data.get('process_start_ticks')))
            # 先验收已经存在的可信final证据，再检查墙钟；真实步数必须能够结账。
            if trusted_final and not alive:
                self._finalize(operation, hook_data)
                if time.time() >= self.state['started'] + self.state['max_hours'] * 3600:
                    raise BudgetEnd('可信训练完成hook已在截止后结账；禁止后续操作')
                return
            if not trusted_final and liveness_data is not None and not alive:
                # progress、损坏hook和非final hook都不是最终实际步数证明。
                operation['diagnostic_progress_steps'] = (progress_data or hook_data).get('environment_steps_this_process')
                if progress:
                    operation['progress_path'] = str(progress[0])
                    operation['progress_sha256'] = sha256(progress[0])
                self._settle(operation, operation['reserve_steps'], uncertain=True)
                raise RuntimeError('训练进程已退出但无可信final hook，按全预留结算')
            if time.time() >= self.state['started'] + self.state['max_hours'] * 3600:
                raise OperationPending(f'{operation["label"]}已到原墙钟截止；等待既有final证据，禁止新操作')
            if time.time() - operation['launched_at'] > max(600, operation['timeout_s']):
                raise OperationPending(f'{operation["label"]}尚无完成证据；不重复启动、不停止训练')
            time.sleep(10)

    def _finalize(self, operation, data=None):
        if operation['status'] == 'settled':
            return
        if data is None:
            try:
                data = json.loads(Path(operation['output']).read_text())
            except (OSError, ValueError):
                detail = Path(operation['log']).read_text(errors='replace')[-1000:]
                self._settle(operation, operation['reserve_steps'], uncertain=True)
                raise RuntimeError('操作退出但没有可审计输出，按预留保守结算；日志:' + detail)
        identity = data.get('operation_id') or data.get('exam_id')
        used = data.get('environment_steps_this_process', data.get('environment_steps'))
        if identity != operation['id'] or not isinstance(used, int) or used < 0:
            self._settle(operation, operation['reserve_steps'], uncertain=True)
            raise RuntimeError('输出身份或步数无效，按预留保守结算')
        self._settle(operation, used, evidence=data)
        errors = engine_errors(Path(operation['log']).read_text(errors='replace'))
        if errors:
            raise RuntimeError(f'物理引擎日志存在错误: {errors[:2]}')
        if used > operation['reserve_steps']:
            raise BudgetEnd('实际操作超过预留，已按真实步数入账并停止')
        if operation['kind'] not in ('training', 'ppo_smoke') and not data.get('runtime_passed'):
            raise RuntimeError(f'仿真运行检查失败: {data.get("error", data.get("checks"))}')
        if operation['kind'] in ('training', 'ppo_smoke') and data.get('state') != 'completed':
            raise RuntimeError(f'训练未完成: {data.get("error")}')

    def _settle(self, operation, used, evidence=None, uncertain=False):
        if operation.get('status') == 'settled':
            if int(operation['actual_steps']) != int(used):
                raise RuntimeError('同一操作重复结算且数值不同')
            return
        operation.update(status='settled', actual_steps=int(used), uncertain=bool(uncertain),
                         settled_cst=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        if evidence is not None:
            output = Path(operation['output'])
            if output.is_file():
                operation['evidence_sha256'] = sha256(output)
        self._save_journal()
        self._event('operation_settled', active_label=operation['label'], active_operation=operation['id'],
                    actual_steps=int(used), uncertain=bool(uncertain))

    def _execute(self, operation):
        self._wait(operation)
        output = Path(operation['output'])
        if not output.is_file() or operation.get('evidence_sha256') != sha256(output):
            raise RuntimeError('已结算operation的证据缺失或哈希不符')
        data = json.loads(output.read_text())
        identity = data.get('operation_id') or data.get('exam_id')
        used = data.get('environment_steps_this_process', data.get('environment_steps'))
        if identity != operation['id'] or used != operation['actual_steps']:
            raise RuntimeError('已结算operation的输出身份或步数与journal不符')
        if data.get('source_sha256') != self._operation_source(operation):
            raise RuntimeError('operation输出源码与其启动时provenance不符')
        return data

    def _exam(self, label, checkpoint, lesson, seed, hold, diagnostic=False, count=720, category=None):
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
        operation = self._begin(label, category or ('diagnostic' if diagnostic else 'exam'), argv,
                                fixed_exam_reserve(hold, count), output)
        data = self._execute(operation)
        return self._validate_exam(label, data, diagnostic)

    def _validate_exam(self, label, data, diagnostic):
        spec = json.loads((self.work / f'{label}.spec.json').read_text())
        manifest_path = Path(spec['manifest_path'])
        manifest_hash = sha256(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        if data.get('manifest_sha256') != manifest_hash or manifest.get('exam_id') != spec['exam_id']:
            raise RuntimeError('考试manifest哈希/身份不符')
        rows = manifest.get('rows', [])
        if len(rows) != data['metrics'].get('trials') or len({row.get('id') for row in rows}) != len(rows):
            raise RuntimeError('考试manifest试次数量或ID无效')
        if any(not math.isfinite(float(row.get('requested_hold_s', -1))) or
               abs(float(row['requested_hold_s']) - spec['hold_s']) > .011 for row in rows):
            raise RuntimeError('manifest固定窗与请求不符')
        expected_pose = 0. if spec['lesson'] == 0 else 1.
        expected_yaw = 0. if spec['lesson'] == 0 else math.pi
        if any(row.get('initial_pose_scale') != expected_pose or
               not math.isclose(row.get('initial_yaw_range', -1), expected_yaw, abs_tol=1e-9) for row in rows):
            raise RuntimeError('manifest姿态/yaw分布不符')
        if diagnostic:
            if not data.get('diagnostic_only') or data.get('curriculum_passed'):
                raise RuntimeError('外推诊断被错误标记为课程通过')
            if any(row.get('unfinished', True) for row in data.get('rows', [])):
                raise RuntimeError('诊断存在未完成首试次')
            expected_steps = round(spec['hold_s'] / .02)
            if any(not row.get('fall') and (not row.get('window_complete') or
                   abs(row.get('elapsed', 0) - spec['hold_s']) > .011 or
                   row.get('hold_total_steps') != expected_steps) for row in data['rows']):
                raise RuntimeError('诊断非摔倒窗未真实执行完整时长')
            return {'diagnostic_valid': True, 'report': data}
        ok, reasons = passes(data, spec['lesson'], dict(spec, manifest_sha256=manifest_hash))
        if data.get('curriculum_passed') != ok:
            raise RuntimeError('考试入口与队列重算门禁不一致')
        data['queue_gate_reasons'] = reasons
        return data

    def _training(self, label, checkpoint, smoke=False):
        hook = self.work / f'{label}.completion.json'
        run_name = f'v4_{self.work.name}_{label}'
        if smoke:
            count, updates, seed, serial, kind = 64, 2, 43999, None, 'ppo_smoke'
        else:
            block_index = int(label.rsplit('b', 1)[1])
            serial = 9 + block_index
            global_block = 4 + block_index
            self.state['serial'] = max(8, serial)
            self.state['block'] = max(3, global_block)
            if self._operation_id(label) not in self.journal['operations']:
                self._event('block_scheduled', lesson_name='S0b_persistent', training_seed=44000 + serial,
                            global_block=global_block)
            count, updates, seed, kind = NUM_ENVS, UPDATES, 44000 + serial, 'training'
        argv = [str(LAUNCHER), run_name, '--task', TASK, '--num_envs', str(count),
                '--max_iterations', str(updates), '--seed', str(seed), '--cpu_threads', '4',
                '--log_root', str(WORKSPACE / 'runs'), '--ground_completion_file', str(hook),
                '--ground_operation_id', self._operation_id(label),
                'env.pipeline_lesson=1', 'agent.num_steps_per_env=24', 'agent.save_interval=32',
                'agent.algorithm.num_mini_batches=32', '--resume', '--checkpoint', str(checkpoint)]
        operation = self._begin(label, kind, argv, count * 24 * updates, hook,
                                timeout=14400, run_name=run_name, training_serial=serial)
        data = self._execute(operation)
        self._validate_training(data, operation, checkpoint, updates)
        return data

    def _validate_training(self, data, operation, checkpoint, updates):
        checks = (
            data.get('pipeline_lesson') == 1,
            data.get('source_sha256') == self._operation_source(operation),
            data.get('resume_source') == str(checkpoint),
            data.get('initial_tensor_hashes', {}).get('actor') == self.state.get('parent_actor_hash', self.parent_state['last_actor_hash']),
            data.get('actor_changed_since_start') is True,
            data.get('completed_updates_this_process') == updates,
            data.get('hold_revision', {}).get('explicit_std_reset') is None,
            data.get('runtime_provenance', {}).get('root') == str(ROOT),
        )
        if not all(checks):
            raise RuntimeError('训练身份/真实Actor更新/优化器与std保持/provenance检查失败')
        checkpoint_path = Path(data.get('checkpoint', ''))
        if not checkpoint_path.is_file() or not checkpoint_path.is_relative_to(WORKSPACE / 'runs'):
            raise RuntimeError('训练存档不存在或写错输出根')
        if operation['kind'] == 'training':
            self.state['last_actor_hash'] = data['tensor_hashes']['actor']

    def _video(self, label, checkpoint, lesson):
        operation_label = f'{label}_video'
        video = WORKSPACE / 'videos' / self.work.name / f'{label}_lesson{lesson}.mp4'
        output = video.with_suffix('.json')
        argv = [sys.executable, '-u', str(ROOT / 'scripts/rsl_rl/check_pipeline.py'),
                '--out', str(output), '--video', str(video), '--checkpoint', str(checkpoint),
                '--num_envs', '1', '--lesson', str(lesson), '--seed', '82001',
                '--operation_id', self._operation_id(operation_label)]
        operation = self._begin(operation_label, 'video', argv, 400, output, timeout=1800)
        data = self._execute(operation)
        if not video.is_file() or video.stat().st_size == 0 or data.get('video_frames', 0) <= 0:
            raise RuntimeError('录像证据不存在或为空')
        self.state['latest_video'] = str(video)
        self._event('recorded', latest_video=str(video))

    def _functional(self, label, spawn=False):
        output = self.work / f'{label}.exam.json'
        argv = [sys.executable, '-u', str(ROOT / 'scripts/rsl_rl/check_pipeline.py'),
                '--out', str(output), '--lesson', '1', '--seed', '7311', '--num_envs', '64',
                '--functional', '--operation_id', self._operation_id(label)]
        if spawn:
            argv += ['--spawn_clearance']
        reserve = 64 * (221 if spawn else 205)
        operation = self._begin(label, 'spawn' if spawn else 'functional', argv, reserve, output, timeout=3600)
        data = self._execute(operation)
        required = ['shared_206_238_interface', 'hold_no_horizon_or_age',
                    'causal_packet_updates_and_drop_preserves_task', 'true_terminal_bootstrap', 'finite_and_engine_clean']
        if spawn:
            required += ['spawn_urdf_collision_bounds', 'spawn_all_at_nearest_net_boundary',
                         'spawn_positive_control_detected', 'spawn_advance_0p3s_all_1ms_clearance_5cm']
        if not data.get('functional_only') or not all(data.get('checks', {}).get(key) for key in required):
            raise RuntimeError('功能/出生净空预检证据不完整')

    def _preflight(self):
        self._event('preflight')
        preflight_path = self.work / 'preflight.json'
        had_preflight = preflight_path.exists() or self.state.get('preflight_sha256') is not None
        self._functional('preflight_functional')
        self._functional('preflight_spawn', spawn=True)
        smoke = self._training('preflight_ppo_smoke', self.state['safe_checkpoint'], smoke=True)
        if smoke['tensor_hashes']['actor'] == self.state['last_actor_hash']:
            raise RuntimeError('PPO烟测没有改变Actor')
        cost = self._exam('preflight_cost64_hold60', self.state['safe_checkpoint'], 1, 73111, 60.,
                          diagnostic=True, count=64, category='functional')
        evidence = {}
        operations = []
        for label in ('preflight_functional', 'preflight_spawn', 'preflight_ppo_smoke', 'preflight_cost64_hold60'):
            operation = self.journal['operations'][self._operation_id(label)]
            operations.append(operation)
            if operation.get('status') != 'settled' or operation.get('uncertain'):
                raise RuntimeError('预检汇总只能引用确定的settled操作')
            if operation.get('evidence_sha256') != sha256(operation['output']):
                raise RuntimeError('预检证据哈希与journal不符')
            evidence[label] = {'path': operation['output'], 'sha256': sha256(operation['output']),
                               'environment_steps': operation['actual_steps']}
        sources = [self._operation_source(operation) for operation in operations]
        launchers = {self._operation_launcher(operation) for operation in operations}
        if any(source != sources[0] for source in sources[1:]) or len(launchers) != 1:
            raise RuntimeError('四项预检的启动源码/launcher不一致')
        expected = {
            'passed': True, 'source_sha256': sources[0], 'launcher_sha256': next(iter(launchers)),
            'parent_state_sha256': self.state['parent']['state_sha256'], 'evidence': evidence,
            'environment_steps': sum(item['environment_steps'] for item in evidence.values()),
            'cost64_hold60_elapsed_s': cost['report']['elapsed_s'],
            'scope': '功能/出生净空/真实PPO更新/64环境60秒成本；均非课程通过',
        }
        if had_preflight:
            if not preflight_path.is_file():
                raise RuntimeError('原preflight已登记但文件缺失，禁止重建')
            if json.loads(preflight_path.read_text()) != expected:
                raise RuntimeError('原preflight内容与四项已结算证据不符，禁止改写')
            digest = sha256(preflight_path)
            if self.state.get('preflight_sha256') not in (None, digest):
                raise RuntimeError('原preflight哈希与state不符')
            if self.review.get('approval_scope') == 's0b_training' and self.review.get('preflight_sha256') != digest:
                raise RuntimeError('训练批准未绑定原preflight')
            self._event('preflight_replayed', preflight=str(preflight_path), preflight_sha256=digest)
            return
        atomic_json(preflight_path, expected)
        self._event('awaiting_independent_launch_review', preflight=str(preflight_path),
                    preflight_sha256=sha256(preflight_path))

    def _require_launch_approval(self):
        preflight = self.work / 'preflight.json'
        if not preflight.is_file():
            raise RuntimeError('缺完整预检汇总')
        if self.review.get('approval_scope') != 's0b_training':
            return False
        if self.review.get('preflight_sha256') != sha256(preflight):
            raise RuntimeError('最终训练批准未绑定当前预检证据')
        return True

    def run(self):
        if self.state.get('phase') in ('awaiting_independent_stage_review', 'lesson_budget_exhausted', 'budget_exhausted'):
            return
        try:
            self._preflight()
            if not self._require_launch_approval():
                return
            self._event('s0b_launch_approved', approved_lesson=1)
            baseline = {}
            for seed in SEEDS:
                label = f'S0a_baseline_seed{seed}_hold6'
                report = self._exam(label, self.state['parent']['checkpoint'], 0, seed, 6.)
                if not report['curriculum_passed']:
                    raise RuntimeError('冻结S0a基线未通过自身默认姿态门禁，禁止训练')
                baseline[seed] = report
            for block in range(3):
                checkpoint = self.state['safe_checkpoint']
                validation_reserve = FULL_EXAM_RESERVE + DEFAULT_RESERVE + DIAGNOSTIC_RESERVE + 800
                if block == 0:
                    validation_reserve += BASELINE_RESERVE
                self._verify(TRAINING_RESERVE + validation_reserve)
                remaining = self.state['max_hours'] * 3600 - (time.time() - self.state['started'])
                if remaining < 8 * 3600:
                    raise BudgetEnd('不足一个训练块及整套验证的8小时保守墙钟预留')
                trained = self._training(f'L1_b{block}', checkpoint)
                candidate = trained['checkpoint']
                self.state['checkpoint'] = candidate
                self._event('trained', checkpoint=candidate, safe_checkpoint=self.state['safe_checkpoint'])
                self._video(f'L1_b{block}', candidate, 1)
                okay = True
                exams = []
                for seed, role in zip(SEEDS, ('main', 'independent')):
                    for hold in HOLDS:
                        label = f'L1_b{block}_{role}_seed{seed}_hold{int(hold)}'
                        report = self._exam(label, candidate, 1, seed, hold)
                        exams.append(str(self.work / f'{label}.exam.json'))
                        okay = okay and report['curriculum_passed']
                for seed in SEEDS:
                    label = f'L1_b{block}_default_seed{seed}_hold6'
                    report = self._exam(label, candidate, 0, seed, 6.)
                    comparison = compare_default_regression(report, baseline[seed], self.state['parent']['checkpoint'])
                    atomic_json(self.work / f'{label}.regression.json', comparison)
                    okay = okay and report['curriculum_passed'] and comparison['passed']
                self.state['latest_exam'] = exams[-1]
                self.state['exam_history'].extend(exams)
                self._event('examined', latest_exam=self.state['latest_exam'], block_okay=okay)
                if not okay:
                    self._event('block_failed', rejected_candidate=candidate,
                                next_resume_source=self.state['safe_checkpoint'])
                    continue
                self.state['safe_checkpoint'] = candidate
                self.state['best_checkpoint'] = candidate
                self._event('promoted', safe_checkpoint=candidate, scope='S0b_only_not_S1')
                diagnostics = []
                for hold in DIAGNOSTIC_HOLDS:
                    label = f'L1_b{block}_diagnostic_hold{int(hold)}'
                    result = self._exam(label, candidate, 1, 73111, hold, diagnostic=True)
                    path = self.work / f'{label}.exam.json'
                    diagnostics.append(str(path))
                    atomic_json(path.with_suffix('.diagnostic.json'), {
                        'curriculum_gate': False,
                        'scope': '有限窗外推诊断，不证明无限期稳定',
                        'metrics': result['report']['metrics'],
                    })
                self.state['diagnostics'] = diagnostics
                self._video(f'L1_b{block}_passed', candidate, 1)
                self._event('awaiting_independent_stage_review', blocked_lesson=2,
                            safe_checkpoint=candidate, diagnostics=diagnostics)
                return
            self._event('lesson_budget_exhausted', failed_lesson=1)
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
    queue = ContinuationQueue(args)
    queue.run()


if __name__ == '__main__':
    main()
