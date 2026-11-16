"""严格准备课的独立离线奖励审计；仅使用保存的物理原值和实际奖励。"""
import hashlib
import math
from pathlib import Path

import numpy as np

WINDOWS = (6, 20, 60, 120)


def validate_rewards(data, work):
    raw = Path(data.get('reward_trace', ''))
    if (not raw.is_file() or not raw.resolve().is_relative_to(Path(work).resolve())
        or hashlib.sha256(raw.read_bytes()).hexdigest() != data.get('reward_trace_sha256')):
        raise RuntimeError('严格奖励raw路径或hash无效')
    with np.load(raw, allow_pickle=False) as stored:
        trace, names, starts = stored['trace'], stored['names'].tolist(), stored['starts']
        signals, signal_names = stored['signals'], stored['signal_names'].tolist()
    if (trace.ndim != 3 or trace.shape[1] != 192 or trace.shape[2] != 6+len(names)
        or signals.ndim != 3 or signals.shape[:2] != trace.shape[:2] or signals.shape[2] != len(signal_names)
        or starts.shape != (192,) or not np.isfinite(starts).all() or len(set(names)) != len(names)
        or len(set(signal_names)) != len(signal_names)
        or not np.isfinite(trace).all() or not np.isfinite(signals).all()):
        raise RuntimeError('严格奖励轨迹形状/有限值无效')
    required = {'hold', 'potential', 'event', 'failure', 'upright', 'power', 'action_rate', 'joint_limits', 'racket_ground'}
    if not required.issubset(names):
        raise RuntimeError('缺失任务奖励或原父正则')
    x = {name: signals[:, :, i] for i, name in enumerate(signal_names)}
    aliases = dict(drift='drift_m', height='height_error_m', speed='horizontal_speed_m_s',
        vertical='vertical_speed_m_s', angular='angular_speed_rad_s', tilt='tilt_rad',
        left_force='foot0_force_n', right_force='foot1_force_n', racket_force='racket_force_n')
    required_signals = set(aliases.values()) | {
        'fell', 'old_potential', 'new_potential', 'old_phase', 'new_phase', 'trial_id',
        'window_ticks', 'terminal', 'hold_rate', 'quality', 'margin_quality', 'enabled',
        'reward_active', 'administrative_requested', 'reason', 'tick', 'clock_s',
        'strict_stable', 'hold_steps', 'hold_good_steps', 'hold_start_tick', 'dt_s', 'gamma',
    }
    if not required_signals.issubset(x):
        raise RuntimeError('缺少独立奖励审计原值:'+','.join(sorted(required_signals-set(x))))
    x.update({name: x[source] for name, source in aliases.items()})
    # 信号名称由实际环境写出，缺失直接失败，不采用推测值。
    pieces = [(1-x[name]/limit).clip(0, 1) for name, limit in
        [('drift', .2), ('height', .1), ('speed', .1), ('vertical', .1), ('angular', .2), ('tilt', math.pi/36)]]
    feet = np.stack([x['left_force'], x['right_force']], -1) > 3
    racket = x['racket_force'] > 3
    stable = np.logical_and.reduce([x['drift'] <= .2, x['height'] <= .1, x['speed'] <= .1,
        x['vertical'] <= .1, x['angular'] <= .2, x['tilt'] <= math.pi/36,
        feet.all(-1), ~racket, x['fell'] < .5])
    quality = (sum(pieces)+feet.mean(-1)+(~racket))/8
    margin = quality*np.exp(-(x['tilt']/(math.pi/60))**2)*(
        np.minimum(x['left_force'], x['right_force'])/(.1*31.83*9.81)).clip(0, 1)
    rate = quality+stable-.5*(1-np.exp(-(x['angular']/.5)**2))-.5*racket
    rate = np.where(stable, rate, rate.clip(max=0))
    enabled = x['reward_active'] > .5
    terminal = x['terminal'] > .5
    expected_phi = np.where(enabled & ~terminal, margin, np.where(enabled, 0, x['old_potential']))
    expected_hold = np.where(enabled, .02*rate, 0)
    expected_potential = np.where(enabled, 4*(.999*expected_phi-x['old_potential']), 0)
    failed = enabled & (x['new_phase'] == 4)
    expected_failure = np.where(failed, np.where(x['fell'] > .5, -40, -4), 0)
    first = trace[:, :, 1] == starts[None, :]
    np.testing.assert_allclose(signals[:, :, signal_names.index('trial_id')], trace[:, :, 1], atol=0, rtol=0)
    for name in ('enabled', 'reward_active', 'terminal', 'fell', 'strict_stable', 'administrative_requested'):
        if not np.isin(x[name][first], [0, 1]).all():
            raise RuntimeError('审计布尔字段不是0/1:'+name)
    for name in ('drift', 'height', 'speed', 'vertical', 'angular', 'tilt', 'left_force', 'right_force', 'racket_force'):
        if np.any(x[name][first] < 0):
            raise RuntimeError('物理范数原值为负:'+name)
    phase_old, phase_new = x['old_phase'], x['new_phase']
    if not np.isin(phase_old[first], [0, 1, 2]).all() or not np.isin(phase_new[first], [0, 1, 2, 3, 4, 5]).all():
        raise RuntimeError('首试次阶段枚举无效')
    np.testing.assert_array_equal(x['enabled'][first], np.ones_like(x['enabled'][first]))
    np.testing.assert_array_equal(enabled[first], ((x['enabled'] > .5) & ~np.isin(phase_old, [3, 4, 5]))[first])
    np.testing.assert_array_equal(terminal[first], np.isin(phase_new[first], [3, 4, 5]))
    np.testing.assert_allclose(x['dt_s'][first], .02, atol=1e-8, rtol=0)
    np.testing.assert_allclose(x['gamma'][first], .999, atol=1e-7, rtol=0)
    for name, expected in [('quality', quality), ('margin_quality', margin), ('hold_rate', rate)]:
        np.testing.assert_allclose(x[name][first], expected[first], atol=8e-5, rtol=1e-5,
                                   err_msg='物理原值与缓存信号不符:'+name)
    np.testing.assert_array_equal(x['strict_stable'][first] > .5, stable[first])
    np.testing.assert_allclose(trace[:, :, 0][first], np.where(phase_old == 2, 5, phase_old)[first], atol=0, rtol=0)
    np.testing.assert_allclose(trace[:, :, 2][first], x['window_ticks'][first], atol=0, rtol=0)
    np.testing.assert_allclose(trace[:, :, 3][first], x['clock_s'][first], atol=0, rtol=0)
    np.testing.assert_allclose(trace[:, :, 4][first], x['hold_start_tick'][first], atol=0, rtol=0)
    np.testing.assert_allclose(x['new_potential'][first], expected_phi[first], atol=8e-5, rtol=1e-5)
    for name, expected in [('hold', expected_hold), ('potential', expected_potential), ('failure', expected_failure)]:
        np.testing.assert_allclose(trace[:, :, 6+names.index(name)][first], expected[first], atol=8e-5, rtol=1e-5,
                                   err_msg='物理原值独立重算不符:'+name)
    np.testing.assert_array_equal(stable[first], trace[:, :, 5][first] > .5)
    if np.any(trace[:, :, 6+names.index('event')][first] != 0):
        raise RuntimeError('准备课出现恢复事件奖励')
    rows = data.get('rows', [])
    if len(rows) != 192 or {r['id'] for r in rows} != set(range(192)):
        raise RuntimeError('奖励诊断缺少唯一首试次')
    counts = {str(w): {'successes': 0, 'failures': 0} for w in WINDOWS}
    parts = {}
    for row in rows:
        i = row['id']; part = trace[:, i][first[:, i]]; parts[i] = part
        if (row.get('trial_id') != int(starts[i]) or row.get('unfinished') is not False
            or row.get('administrative_truncation') is not False or row.get('events') != []
            or row.get('sent') is not False or not len(part)):
            raise RuntimeError('奖励首试次混入reset/截断/事件')
        window = np.unique(part[:, 2])*.02
        if len(window) != 1 or int(window[0]) not in WINDOWS:
            raise RuntimeError('奖励时窗身份不符')
        if not math.isclose(float(part[-1, 3]), row['elapsed_s'], abs_tol=2e-4):
            raise RuntimeError('奖励trace没有覆盖终态')
        raw_part = {name: value[:, i][first[:, i]] for name, value in x.items()}
        # 首试次必须从PRE第一步连续覆盖到唯一终态；局部篡改不能依靠奖励同步改写通过。
        indices = np.flatnonzero(first[:, i])
        if not np.array_equal(indices, np.arange(len(indices))):
            raise RuntimeError('首试次trace不连续或没有从第一步开始')
        np.testing.assert_allclose(raw_part['tick'], np.arange(1, len(part)+1), atol=0, rtol=0)
        np.testing.assert_allclose(part[:, 3], .02*np.arange(1, len(part)+1), atol=2e-4, rtol=0)
        if raw_part['old_phase'][0] != 0 or raw_part['old_potential'][0] != 0:
            raise RuntimeError('首试次初始阶段或势函数无效')
        np.testing.assert_array_equal(raw_part['old_phase'][1:], raw_part['new_phase'][:-1])
        np.testing.assert_allclose(raw_part['old_potential'][1:], raw_part['new_potential'][:-1], atol=8e-5, rtol=1e-5)
        expected_terminal = np.zeros(len(part), dtype=bool); expected_terminal[-1] = True
        np.testing.assert_array_equal(raw_part['terminal'] > .5, expected_terminal)
        if (type(row.get('success')) is not bool or type(row.get('fall')) is not bool
            or raw_part['new_phase'][-1] != (3 if row['success'] else 4)
            or bool(raw_part['fell'][-1]) != row['fall'] or np.any(raw_part['administrative_requested'])):
            raise RuntimeError('首试次终态与成功/失败记录不符')
        legal = ((raw_part['new_phase'] == raw_part['old_phase'])
                 | ((raw_part['old_phase'] == 0) & (raw_part['new_phase'] == 1))
                 | ((raw_part['old_phase'] == 1) & (raw_part['new_phase'] == 2))
                 | ((raw_part['old_phase'] == 2) & (raw_part['new_phase'] == 3))
                 | (raw_part['new_phase'] == 4))
        if not legal.all():
            raise RuntimeError('首试次阶段转移无效')
        holding = raw_part['old_phase'] == 2
        np.testing.assert_allclose(raw_part['hold_steps'], np.cumsum(holding), atol=0, rtol=0)
        np.testing.assert_allclose(raw_part['hold_good_steps'], np.cumsum(holding & (raw_part['strict_stable'] > .5)), atol=0, rtol=0)
        if row['success'] and int(holding.sum()) != int(part[0, 2]):
            raise RuntimeError('成功试次没有完整覆盖计划HOLD窗')
        bad = holding & ~(raw_part['strict_stable'] > .5)
        last_good = np.maximum.accumulate(np.where(~bad, np.arange(len(part)), -1))
        bad_run = np.arange(len(part))-last_good
        physical_reason = np.zeros(len(part), dtype=np.int64)
        physical_reason[(raw_part['old_phase'] == 0) & (raw_part['tick'] >= 500) & (raw_part['new_phase'] != 1)] = 1
        physical_reason[(raw_part['old_phase'] == 1) & ~(raw_part['strict_stable'] > .5)] = 2
        physical_reason[holding & ((bad_run > 10) | (raw_part['drift'] > .30))] = 6
        physical_reason[raw_part['fell'] > .5] = 3
        np.testing.assert_array_equal(raw_part['new_phase'] == 4, physical_reason > 0,
                                      err_msg='失败终态缺少对应物理触发条件')
        np.testing.assert_allclose(raw_part['reason'], physical_reason, atol=0, rtol=0)
        values = part[:, 6:]; failure = values[:, names.index('failure')]
        if row['success']:
            if np.any(failure != 0) or values.sum() <= 0 or (values.sum(-1)*.999**np.arange(len(values))).sum() <= 0:
                raise RuntimeError('成功奖励净信号错误')
            counts[str(int(window[0]))]['successes'] += 1
        else:
            if np.count_nonzero(failure) != 1 or not np.isclose(failure[-1], -40 if row['fall'] else -4):
                raise RuntimeError('失败奖励没有且仅有一次终态结算')
            tail = values[-12:].sum(-1)
            if tail.sum() >= 0 or (tail*.999**np.arange(len(tail))).sum() >= 0:
                raise RuntimeError('失败局部信号没有约束效果')
            counts[str(int(window[0]))]['failures'] += 1
    paired = {str(w): [] for w in WINDOWS}
    for intervention in data.get('paired_interventions', []):
        good, bad, tick = intervention['control_id'], intervention['negative_id'], intervention['trace_index']
        if bad != good+96 or not 0 <= good < 96 or tick < 0:
            raise RuntimeError('非法配对关系')
        stop = len(parts[bad])
        if not tick < stop or len(parts[good]) < stop:
            continue
        left, right = parts[good][max(tick-11, 0):stop], parts[bad][max(tick-11, 0):stop]
        if len(left) != len(right) or not np.all(left[:, 5] > .5):
            continue
        np.testing.assert_allclose(left[:, 3], right[:, 3], atol=2e-4, rtol=0)
        signals_good, signals_bad = left[:, 6:].sum(-1), right[:, 6:].sum(-1)
        for weights in (np.ones(len(left)), .999**np.arange(len(left))):
            g, b = float((signals_good*weights).sum()), float((signals_bad*weights).sum())
            if not g > 0 > b or not g > b:
                raise RuntimeError('同初态同局部区间稳定/失稳净奖励排序错误')
        paired[str(int(left[0, 2]*.02))].append(good)
    if any(not all(c.values()) for c in counts.values()) or any(not ids for ids in paired.values()):
        raise RuntimeError('四时窗缺少真实成功/失败及有效局部成对对照')
    if data.get('pair_initial_state_check', {}).get('delays_equal') is not True:
        raise RuntimeError('配对初态与延迟未核验')
    return dict(passed=True, windows=counts, paired_local_windows=paired,
        raw_physics_reward_recomputed=True, no_recovery_events=True,
        raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
