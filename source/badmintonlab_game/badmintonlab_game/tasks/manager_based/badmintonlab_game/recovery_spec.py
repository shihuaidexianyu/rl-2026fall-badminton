"""S0恢复课的不可变考规、预注册分层；不依赖Isaac。"""
from collections import deque
import hashlib
import json
import math
import numpy as np

VERSION = 's0_recovery_v1'
TASK = 'BadmintonLab-Pipeline-v4-S0c-Recovery'
SEEDS = (71311, 72211)
WINDOWS = (20, 120)
DT = .02
PRE_TICKS = 500
CONFIRM_TICKS = 50
RECOVERY_TICKS = 150
STRENGTHS = ((.05, .10, .15), (.10, .20, .30))
TRAIN_RANGES = (((.03, .07), (.07, .12), (.12, .18)),
                ((.06, .14), (.14, .24), (.24, .36)))
REPLAY_WEIGHTS = (.10, .20, .70)
TRAIN_WINDOWS = (6, 20, 60, 120)
TRAIN_WINDOW_WEIGHTS = (.4, .3, .2, .1)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()



REFERENCE_VERSION = 's0c_reference_flow_v1'
REFERENCE_COUNT = 192
REFERENCE_GROUP_QUOTAS = (4,)*48
REFERENCE_CELL_QUOTAS = (6,)*12+(5,)*24


def _quota_flow(group_cells, group_quotas, cell_quotas):
    """确定性整数最大流；有反向残量边，不使用贪心或随机重抽。"""
    group_count, cell_count = len(group_quotas), len(cell_quotas)
    if (len(group_cells) != group_count
        or any(type(v) is not int or v < 0 for v in (*group_quotas, *cell_quotas))
        or sum(group_quotas) != sum(cell_quotas)):
        raise ValueError('参考子集流配额非法或总量不一致')
    source, sink = group_count+cell_count, group_count+cell_count+1
    graph = [[] for _ in range(sink+1)]

    def add_edge(u, v, capacity):
        edge_index = len(graph[u])
        graph[u].append([v, capacity, len(graph[v])])
        graph[v].append([u, 0, edge_index])
        return edge_index

    for group, quota in enumerate(group_quotas):
        add_edge(source, group, quota)
    row_edges = {}
    for group, cells in enumerate(group_cells):
        if (any(type(cell) is not int or not 0 <= cell < cell_count for cell in cells)
            or len(set(cells)) != len(cells)):
            raise ValueError('参考子集二分图含非法或重复边')
        for cell in sorted(cells):
            row_edges[group, cell] = add_edge(group, group_count+cell, 1)
    for cell, quota in enumerate(cell_quotas):
        add_edge(group_count+cell, sink, quota)
    total = sum(group_quotas)
    flow = 0
    while flow < total:
        parent = [None]*len(graph)
        parent[source] = (source, -1)
        pending = deque([source])
        while pending and parent[sink] is None:
            u = pending.popleft()
            for edge_index, (v, capacity, _) in enumerate(graph[u]):
                if capacity > 0 and parent[v] is None:
                    parent[v] = (u, edge_index)
                    pending.append(v)
                    if v == sink:
                        break
        if parent[sink] is None:
            raise ValueError(f'参考子集二分图配额不可满足：flow={flow}/{total}')
        amount = total-flow
        v = sink
        while v != source:
            u, edge_index = parent[v]
            amount = min(amount, graph[u][edge_index][1])
            v = u
        v = sink
        while v != source:
            u, edge_index = parent[v]
            edge = graph[u][edge_index]
            edge[1] -= amount
            graph[v][edge[2]][1] += amount
            v = u
        flow += amount
    return [(group, cell) for (group, cell), edge_index in row_edges.items()
            if graph[group][edge_index][1] == 0]


def _balanced_reference_ids(rows):
    """每个有效group×cell交点恰好一题；从960题中确定性选择192题。"""
    validate_fixture(rows, 1)
    group_cells = [[] for _ in range(48)]
    row_by_edge = {}
    for row in rows:
        edge = (row['events'][0]['group'], row['cell'])
        group_cells[edge[0]].append(edge[1])
        row_by_edge[edge] = row['id']
    selected = _quota_flow(group_cells, REFERENCE_GROUP_QUOTAS, REFERENCE_CELL_QUOTAS)
    return sorted(row_by_edge[edge] for edge in selected)


def _reference_payload(member_ids):
    return dict(version=REFERENCE_VERSION, count=REFERENCE_COUNT,
                group_quotas=list(REFERENCE_GROUP_QUOTAS),
                cell_quotas=list(REFERENCE_CELL_QUOTAS), member_ids=list(member_ids))


def validate_reference_subset(manifest):
    """拒绝缺marker、配额/哈希篡改及非规范成员；不兼容旧的前N题回退。"""
    if manifest.get('events') != 1:
        raise ValueError('冻结192参考子集仅适用于S0c单事件')
    rows = manifest.get('rows')
    validate_fixture(rows, 1)
    _fields(manifest, ('reference_subset',), 'S0c manifest')
    reference = manifest['reference_subset']
    expected_fields = {'version', 'count', 'group_quotas', 'cell_quotas', 'member_ids', 'sha256'}
    if not isinstance(reference, dict) or set(reference) != expected_fields:
        raise ValueError('参考子集元数据字段缺失或不符')
    if reference['version'] != REFERENCE_VERSION:
        raise ValueError('参考子集版本不符')
    _integer(reference['count'], REFERENCE_COUNT, REFERENCE_COUNT, '参考题数')
    for name, expected in (('group_quotas', REFERENCE_GROUP_QUOTAS),
                           ('cell_quotas', REFERENCE_CELL_QUOTAS)):
        values = reference[name]
        if (not isinstance(values, list) or any(type(v) is not int for v in values)
            or values != list(expected)):
            raise ValueError('参考子集冻结配额不符')
    members = reference['member_ids']
    if (not isinstance(members, list) or len(members) != REFERENCE_COUNT
        or any(type(v) is not int or not 0 <= v < 960 for v in members)
        or members != sorted(set(members))):
        raise ValueError('参考子集必须192个有序唯一原始row id')
    if any(type(row.get('reference_member')) is not bool for row in rows):
        raise ValueError('参考子集缺少逐题bool marker')
    marked = [row['id'] for row in rows if row['reference_member']]
    if marked != members:
        raise ValueError('参考子集marker与冻结成员不符')
    group_counts, cell_counts = [0]*48, [0]*36
    for i in members:
        row = rows[i]
        group_counts[row['events'][0]['group']] += 1
        cell_counts[row['cell']] += 1
    if group_counts != list(REFERENCE_GROUP_QUOTAS) or cell_counts != list(REFERENCE_CELL_QUOTAS):
        raise ValueError('参考子集group/cell实际配额不符')
    if reference['sha256'] != digest(_reference_payload(members)):
        raise ValueError('参考子集成员哈希不符')
    if members != _balanced_reference_ids(rows):
        raise ValueError('参考子集不是冻结确定性最大流成员')
    return members


def frozen_reference_indices(manifest, count):
    """只读已冻结marker；完整960题和192参考都先严格验证manifest。"""
    validate_manifest(manifest)
    if manifest['events'] != 1:
        raise ValueError('参考选择仅开放S0c单事件')
    if type(count) is not int or count not in (192, 960):
        raise ValueError('父参考固定192题；正式考试960题')
    if count == 960:
        return [row['id'] for row in manifest['rows']]
    return [row['id'] for row in manifest['rows'] if row['reference_member']]


def fixture(seed, window_s, events=1):
    """同场共用列置换，每事件独立行/同格episode配对；固定960个起点。"""
    if window_s not in WINDOWS or events not in (1, 4, 12):
        raise ValueError('未冻结的考试窗/事件数')
    if events > 1 and events != {20: 4, 120: 12}[window_s]:
        raise ValueError('S0d事件数与窗口不符')
    rng = np.random.Generator(np.random.PCG64(seed))
    base = np.zeros((48, 36), dtype=np.int64)
    for g in range(48):
        for slot in range(20):
            base[g, (20*g+slot) % 36] = 1
    columns = rng.permutation(36)
    capacities = base[:, columns].sum(0)
    rows = []
    for cell, capacity in enumerate(capacities):
        for _ in range(int(capacity)):
            rows.append(dict(id=len(rows), cell=cell, window_s=window_s,
                             wait_ticks=int(rng.integers(25, 76)), events=[]))
    for e in range(events):
        matrix = base[rng.permutation(48)][:, columns]
        for cell in range(36):
            episode_ids = [r['id'] for r in rows if r['cell'] == cell]
            groups = rng.permutation(np.flatnonzero(matrix[:, cell])).tolist()
            for i, group in zip(rng.permutation(episode_ids).tolist(), groups, strict=True):
                kind, rem = divmod(group, 24)
                direction, strength = divmod(rem, 3)
                end_tick = 0 if e == 0 else (e*(250 if window_s == 20 else 500)
                           + int(rng.integers(-12, 13) if window_s == 20 else rng.integers(-25, 26)))
                rows[i]['events'].append(dict(group=group, kind=kind, direction=direction,
                    strength=strength, theta=direction*math.pi/4,
                    requested=STRENGTHS[kind][strength], end_tick=end_tick))
    validate_fixture(rows, events)
    manifest = dict(version=VERSION, seed=seed, window_s=window_s, events=events,
                    columns=columns.tolist(), rows=rows)
    if events == 1:
        member_ids = _balanced_reference_ids(rows)
        members = set(member_ids)
        for row in rows:
            row['reference_member'] = row['id'] in members
        payload = _reference_payload(member_ids)
        manifest['reference_subset'] = dict(payload, sha256=digest(payload))
    manifest['rows_sha256'] = digest(rows)
    return manifest


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{label}必须为[{low},{high}]内整数')


def _number(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{label}必须为[{low},{high}]内有限数')


def _fields(value, names, label):
    if not isinstance(value, dict) or not set(names) <= value.keys():
        raise ValueError(f'{label}缺少必需字段')


def validate_fixture(rows, events=1):
    _integer(events, 1, 12, '事件数')
    if events not in (1, 4, 12):
        raise ValueError('未冻结的事件数')
    if not isinstance(rows, list) or len(rows) != 960:
        raise ValueError('必须为960个唯一首试次')
    for i, row in enumerate(rows):
        _fields(row, ('id', 'cell', 'window_s', 'wait_ticks', 'events'), 'manifest试次')
        _integer(row['id'], i, i, '试次ID')
        _integer(row['cell'], 0, 35, '起点格')
        _integer(row['wait_ticks'], 25, 75, '等待tick')
        if type(row['window_s']) is not int or row['window_s'] not in WINDOWS:
            raise ValueError('观察窗不符')
        if row['window_s'] != rows[0]['window_s']:
            raise ValueError('同场观察窗必须一致')
        if events > 1 and events != {20: 4, 120: 12}[row['window_s']]:
            raise ValueError('S0d事件数与观察窗不符')
        if not isinstance(row['events'], list) or len(row['events']) != events:
            raise ValueError('预注册事件槽缺失')
    counts = np.bincount([r['cell'] for r in rows], minlength=36)
    if sorted(counts.tolist()) != [26]*12+[27]*24:
        raise ValueError('起点容量不符')
    for e in range(events):
        cells = [[] for _ in range(48)]
        for r in rows:
            event = r['events'][e]
            _fields(event, ('group', 'kind', 'direction', 'strength', 'requested', 'theta', 'end_tick'), '扰动事件')
            for field, upper in (('kind', 1), ('direction', 7), ('strength', 2), ('group', 47)):
                _integer(event[field], 0, upper, field)
            _number(event['requested'], 0., 1., '扰动幅值')
            _number(event['theta'], 0., 2*math.pi, '扰动方向')
            if (event['requested'] != STRENGTHS[event['kind']][event['strength']]
                or event['theta'] != event['direction']*math.pi/4):
                raise ValueError('扰动幅值/方向不符冻结值')
            if event['group'] != event['kind']*24+event['direction']*3+event['strength']:
                raise ValueError('事件组编码不符')
            nominal = e*(250 if r['window_s'] == 20 else 500)
            jitter = 0 if e == 0 else (12 if r['window_s'] == 20 else 25)
            _integer(event['end_tick'], nominal-jitter, nominal+jitter, '事件时点')
            cells[event['group']].append(r['cell'])
        if any(len(c) != 20 or len(set(c)) != 20 for c in cells):
            raise ValueError('每组必须20槽、不同起点格')


def validate_manifest(manifest):
    _fields(manifest, ('version', 'seed', 'window_s', 'events', 'columns', 'rows', 'rows_sha256'), 'manifest')
    if manifest['version'] != VERSION:
        raise ValueError('manifest版本不符')
    _integer(manifest['seed'], 0, 2**64-1, 'manifest seed')
    validate_fixture(manifest['rows'], manifest['events'])
    if manifest['window_s'] != manifest['rows'][0]['window_s'] or type(manifest['window_s']) is not int:
        raise ValueError('manifest观察窗与逐题不符')
    columns = manifest['columns']
    if (not isinstance(columns, list) or len(columns) != 36
        or any(type(v) is not int for v in columns) or sorted(columns) != list(range(36))):
        raise ValueError('manifest列置换不符')
    if manifest['rows_sha256'] != digest(manifest['rows']):
        raise ValueError('manifest逐题哈希不符')
    if manifest['events'] == 1:
        validate_reference_subset(manifest)
    elif ('reference_subset' in manifest
          or any('reference_member' in row for row in manifest['rows'])):
        raise ValueError('S0d尚未开放192参考子集')


def wilson_interval(successes, total):
    """双侧95% Wilson区间；无样本以null报告，不虚构比例。"""
    _integer(total, 0, 2**63-1, '样本数')
    _integer(successes, 0, total, '成功数')
    if not total:
        return [None, None]
    z = 1.959963984540054
    p = successes/total
    denominator = 1+z*z/total
    center = (p+z*z/(2*total))/denominator
    half = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return [max(0., center-half), min(1., center+half)]


def _stat(pair):
    successes, total = pair
    return dict(success_count=successes, count=total, rate=successes/total if total else None,
                wilson_95=wilson_interval(successes, total))


def _validate_result(row, planned, events):
    fields = ('id', 'cell', 'success', 'fall', 'unfinished', 'administrative_truncation', 'events',
              'hold_good_steps', 'hold_denominator', 'max_nonrecovery_bad_ticks',
              'max_nonrecovery_drift', 'max_recovery_drift')
    _fields(row, fields, '考试结果')
    _integer(row['id'], 0, 959, '结果ID')
    _integer(row['cell'], 0, 35, '结果起点格')
    for name in ('success', 'fall', 'unfinished', 'administrative_truncation'):
        if type(row[name]) is not bool:
            raise ValueError(f'结果{name}必须为bool')
    if row['cell'] != planned['cell'] or not isinstance(row['events'], list) or len(row['events']) != events:
        raise ValueError('试次归属/事件数不匹配')
    excluded = 0
    for result in row['events']:
        _fields(result, ('success', 'recovery_time_s'), '事件结果')
        if type(result['success']) is not bool:
            raise ValueError('事件成功字段必须为bool')
        time = result['recovery_time_s']
        _number(time, CONFIRM_TICKS*DT if result['success'] else 3., 3., '恢复时间')
        if result['success']:
            ticks = round(time/DT)
            if not math.isclose(time, ticks*DT, rel_tol=0, abs_tol=1e-7):
                raise ValueError('恢复时间必须落在50Hz控制步边界')
            excluded += ticks
    full_window = planned['window_s']*50
    _integer(row['hold_denominator'], 1, full_window, '保持分母')
    if row['hold_denominator'] != full_window-excluded:
        raise ValueError('保持分母未按全部计划窗口和成功恢复区间计算')
    _integer(row['hold_good_steps'], 0, row['hold_denominator'], '保持好步数')
    _integer(row['max_nonrecovery_bad_ticks'], 0, full_window, '连续坏步数')
    for name in ('max_nonrecovery_drift', 'max_recovery_drift'):
        _number(row[name], 0., 1e6, name)
    if row['success'] and (row['fall'] or row['unfinished'] or row['administrative_truncation']
                           or not all(e['success'] for e in row['events'])):
        raise ValueError('完整成功与失败/未完成/事件失败字段矛盾')


def nearest_p95(values):
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError('P95需有限非空全槽')
    return sorted(values)[math.ceil(.95*len(values))-1]


def summarize(rows, manifest):
    """只接受完整首试次证据；行政截断不能被当作物理失败。"""
    validate_manifest(manifest)
    planned = manifest['rows']
    if not isinstance(rows, list):
        raise ValueError('考试结果必须为逐题列表')
    for row in rows:
        _fields(row, ('id',), '考试结果')
        _integer(row['id'], 0, len(planned)-1, '结果ID')
    if len(rows) != len(planned) or {r['id'] for r in rows} != set(range(len(planned))):
        raise ValueError('首试次缺失/重复')
    by_id = {r['id']: r for r in rows}
    for item in planned:
        _validate_result(by_id[item['id']], item, manifest['events'])
    valid = all(not r['unfinished'] and not r['administrative_truncation'] for r in rows)
    success = sum(r['success'] for r in rows)
    groups = [[0, 0] for _ in range(48)]
    event_groups = [[[0, 0] for _ in range(48)] for _ in range(manifest["events"])]
    cells = [[0, 0] for _ in range(36)]
    episode_groups = [[0, 0] for _ in range(48)]
    times = []
    for item in planned:
        r = by_id[item['id']]
        if r['cell'] != item['cell'] or len(r['events']) != manifest['events']:
            raise ValueError('试次归属/事件数不匹配')
        cells[item['cell']][0] += int(r['success']); cells[item['cell']][1] += 1
        if manifest['events']==1:
            group=item['events'][0]['group']
            episode_groups[group][0]+=int(r['success']);episode_groups[group][1]+=1
        for e, (event, result) in enumerate(zip(item['events'], r['events'], strict=True)):
            groups[event['group']][0] += int(result['success'])
            groups[event['group']][1] += 1
            event_groups[e][event['group']][0] += int(result['success'])
            event_groups[e][event['group']][1] += 1
            times.append(float(result['recovery_time_s']) if result['success'] else 3.)
    rate = sum(r['hold_good_steps'] for r in rows)/max(1, sum(r['hold_denominator'] for r in rows))
    p95 = nearest_p95(times)
    passed = (valid and success >= 951 and sum(r['fall'] for r in rows) <= 4
        and all(a >= (24 if b == 26 else 25) for a, b in cells)
        and all(a >= 19 and b == 20 for per_event in event_groups for a, b in per_event)
        and (manifest['events']!=1 or all(a>=19 and b==20 for a,b in episode_groups))
        and p95 <= 2.5 and rate >= .99
        and max(r['max_nonrecovery_bad_ticks'] for r in rows) <= 10
        and max(r['max_nonrecovery_drift'] for r in rows) <= .30
        and max(r['max_recovery_drift'] for r in rows) <= .50)
    statistics = dict(confidence_level=.95, interval_method='Wilson_two_sided',
        episodes=_stat([success, len(rows)]), falls=_stat([sum(r['fall'] for r in rows), len(rows)]),
        cells=[_stat(pair) for pair in cells],
        episode_groups=[_stat(pair) for pair in episode_groups],
        event_groups=[[_stat(pair) for pair in per_event] for per_event in event_groups])
    for label, size, divisor, pairs in (
            ('event', 2, 24, groups), ('event_direction', 8, 3, groups), ('event_strength', 3, 1, groups),
            ('episode', 2, 24, episode_groups), ('episode_direction', 8, 3, episode_groups),
            ('episode_strength', 3, 1, episode_groups)):
        aggregate = [[0, 0] for _ in range(size)]
        for group, pair in enumerate(pairs):
            index = group//divisor % size
            for i in (0, 1):
                aggregate[index][i] += pair[i]
        statistics[label+'_axis'] = [_stat(pair) for pair in aggregate]
    return dict(valid=valid, curriculum_passed=bool(passed), success_count=success,
                count=len(rows), falls=sum(r['fall'] for r in rows), event_groups=event_groups, groups=groups,
                cells=cells, episode_groups=episode_groups, recovery_p95_s=p95, hold_good_rate=rate,
                statistics=statistics)
