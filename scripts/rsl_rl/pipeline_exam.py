"""离线可审计的v4分组/考试覆盖/晋级判定；不依赖仿真。"""
import math
from collections import defaultdict


def manifest_window(duration):
    """严格JSON中用null记录等待最后指令的移动窗，不写入inf或伪装成固定保持窗。"""
    duration = float(duration)
    if math.isnan(duration) or duration < 0:
        raise ValueError('初始考试窗口必须是非负有限值或正向pending无穷标记')
    if math.isinf(duration):
        return {'requested_hold_s': None, 'window_pending_commands': True}
    return {'requested_hold_s': duration, 'window_pending_commands': False}


def fixture(upper, count=720, heights=(1.,1.), azimuth=0., speeds=(8.,8.)):
    """576个方向×距离×预算交叉题(每格8)；72边角压力题；72纯保持。"""
    if count!=720: raise ValueError('正式考试固定720题，不能以缩样本冒充覆盖完整')
    result=[]
    center=(-3.9,0.)
    for direction in range(8):
        a=-math.pi+(direction+.5)*math.pi/4
        ux,uy=math.cos(a),math.sin(a)
        feasible=min(5.25/max(abs(ux),1e-9),4.83/max(abs(uy),1e-9),upper)
        for band in range(3):
            for category in range(3):
                for rep in range(8):
                    f=(rep+.5)/8
                    if band==0: d=.1+(min(.5,feasible)-.1)*f
                    elif band==1: d=min(.5,feasible)+(min(2.,feasible)-min(.5,feasible))*f
                    else: d=min(2.,feasible)+(feasible-min(2.,feasible))*(.7+.25*f)
                    dx,dy=ux*d,uy*d
                    start=[center[0]-dx/2,center[1]-dy/2]
                    target=[center[0]+dx/2,center[1]+dy/2]
                    result.append(dict(start=start,target=target,category=category,direction=direction,band=band,pure_hold=False))
    corners=[(-6.53,-2.42),(-6.53,2.42),(-1.27,-2.42),(-1.27,2.42)]
    for rep in range(72):
        c=corners[rep%4]; other=corners[3-rep%4]
        distance=math.dist(c,other)
        scale=min(.997,upper/distance)
        target=[c[k]+scale*(other[k]-c[k]) for k in range(2)]
        result.append(dict(start=list(c),target=target,category=rep%3,direction=-1,band=3,pure_hold=False))
    for rep in range(72):
        cell=rep%36
        start=[-6.55+(cell//6+.5)*5.3/6,-2.44+(cell%6+.5)*4.88/6]
        result.append(dict(start=start,target=start,category=rep%3,direction=-1,band=-1,pure_hold=True))
    for index,row in enumerate(result):
        row.update(serve=index%4==0,height=heights[0]+(heights[1]-heights[0])*((index%3+.5)/3),
                   azimuth_deg=(-azimuth,0.,azimuth)[index%3],speed=speeds[index%3%2],
                   budget_fraction=(index%8+.5)/8,command_count=0 if row['pure_hold'] else 2)
        if row['serve']:row['height']=min(row['height'],1.12)
        el=.7;az=math.radians(row['azimuth_deg']);speed=row['speed']
        row['delta_v']=[speed*math.cos(el)*math.cos(az),speed*math.cos(el)*math.sin(az),speed*math.sin(el)]
    return result


def time_response_fixture(upper, count=720):
    """固定默认出生、同距双向连续移动、三档时限；所有派生字段同步重写。"""
    result = fixture(upper, count)
    distance = min(.4, upper)
    for index, row in enumerate(result):
        row.update(start=[-3.35, 0.], target=[-3.35 + distance, 0.],
                   category=index % 3, direction=4, band=0, pure_hold=False,
                   command_count=2, serve=False, budget_fraction=.5)
        row['second_delta_v'] = row['delta_v']
    return result


def validate_replay_mode(functional, replay, video, diagnostic, spawn_clearance, exam_spec):
    """混合分布只允许精确的功能预检模式；在启动App之前调用。"""
    if replay and (not functional or video or diagnostic or spawn_clearance or exam_spec):
        raise ValueError('--replay只允许单独的S1功能预检，不得与考试/诊断/录像/出生净空组合')


def wilson(k,n):
    if not n: return [0.,1.]
    z=1.96;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [mid-radius,mid+radius]


# S0b开训前冻结：防止60秒窗口把约0.6秒连续失稳也计入99%好步率。
S0B_MAX_BAD_STREAK_S = .20
S0B_MAX_HOLD_ERROR_M = .30
REGRESSION_MAX_DROP = .02


def summarize(rows,commands):
    n=len(rows)
    result={'trials':n,'success_rate':sum(r.get('success',False) for r in rows)/max(n,1),
            'fall_rate':sum(r.get('fall',False) for r in rows)/max(n,1),
            'unfinished_rate':sum(r.get('unfinished',False) for r in rows)/max(n,1)}
    planned=sum(r.get('planned_commands',0) for r in rows)
    result['planned_commands']=planned
    result['command_success_rate']=sum(r.get('successful_commands',0) for r in rows)/max(planned,1)
    result['success_wilson95']=wilson(sum(r.get('success',False) for r in rows),n)
    result['mean_hold_quality']=sum(r.get('hold_good_steps',0)/max(1,r.get('hold_total_steps',0)) for r in rows)/max(1,n)
    result['max_bad_streak_s']=max((r.get('max_bad_streak',0)*.02 for r in rows),default=0.)
    result['max_hold_error_m']=max((r.get('max_hold_error',0) for r in rows),default=0.)
    result['survival_by_second']={str(t):{'observed_at_least_t':sum(r.get('elapsed',0)>=t for r in rows),'fell_before_t':sum(r.get('fall',False) and r.get('elapsed',0)<t for r in rows),'censored_before_t':sum(not r.get('fall',False) and r.get('elapsed',0)<t for r in rows)} for t in (1,2,6,20,60,120,300)}
    fall_times=sorted(r['elapsed'] for r in rows if r.get('fall'))
    result['median_fall_s']=fall_times[len(fall_times)//2] if fall_times else None
    groups={}
    for field,data in [('start_cell',rows),('category',commands),('direction',commands),('band',commands),('height_band',commands),('impulse_band',commands),('cross',commands)]:
        accum=defaultdict(list)
        for r in data:
            if field in r: accum[str(r[field])].append(r)
        groups[field]={k:{'n':len(v),'success_rate':sum(x.get('success',False) for x in v)/len(v),
                           'wilson95':wilson(sum(x.get('success',False) for x in v),len(v)),
                           'mean_hold_quality':sum(x.get('hold_good_steps',0)/max(1,x.get('hold_total_steps',0)) for x in v)/len(v),
                           'max_bad_streak_s':max(x.get('max_bad_streak',0)*.02 for x in v),
                           'max_hold_error_m':max(x.get('max_hold_error',0) for x in v)} for k,v in accum.items()}
    return result,groups


def validate_report(report,expected):
    """把报告绑定到预注册身份；运行检查通过不等于课程通过。"""
    reasons=[]
    if report.get('functional_only') or report.get('zero_action') or report.get('diagnostic_only') or report.get('video_only'): reasons.append('不是模型正式考试')
    if not report.get('runtime_passed',False): reasons.append('运行检查未通过')
    for field in ('exam_id','lesson','seed','checkpoint','checkpoint_sha256','source_sha256','policy_interface','manifest_sha256'):
        if field not in expected: reasons.append('缺预注册字段:'+field)
        elif report.get(field)!=expected[field]: reasons.append('考试身份不符:'+field)
    if 'hold_s' not in expected: reasons.append('缺预注册字段:hold_s')
    else:
        try: hold_error=abs(float(report.get('hold_s',-1))-float(expected['hold_s']))
        except (TypeError,ValueError): hold_error=float('inf')
        if not math.isfinite(hold_error) or hold_error>1e-9: reasons.append('考试身份不符:hold_s')
    rows=report.get('rows',[])
    if len(rows)!=720: reasons.append('正式考试必须720题')
    if len({r.get('id') for r in rows})!=len(rows): reasons.append('考试ID重复')
    if any(r.get('unfinished',True) for r in rows): reasons.append('存在未完成首试次')
    if any(r.get('success',False) and not r.get('window_complete',False) for r in rows): reasons.append('未完成窗口被记为成功')
    try: hold=float(expected.get('hold_s',0))
    except (TypeError,ValueError): hold=0.
    if hold>0:
        expected_steps=round(hold/.02)
        for row in rows:
            if row.get('fall',False): continue
            if not row.get('window_complete',False) or abs(row.get('elapsed',0)-hold)>.011:
                reasons.append('固定窗实际时长不符');break
        if any(not r.get('fall',False) and abs(r.get('hold_total_steps',0)-expected_steps)>.5 for r in rows):
            reasons.append('固定窗控制步数不符')
    return reasons


def passes(report,lesson,expected=None):
    if expected is None: return False,['缺预注册考试身份']
    reasons=validate_report(report,expected)
    if lesson!=expected.get('lesson'): reasons.append('调用课程与预注册课程不符')
    m,g=report.get('metrics',{}),report.get('groups',{})
    threshold=.99 if lesson<2 else (.95 if lesson<8 else .9)
    if m.get('success_rate',0)<threshold: reasons.append('完整窗口成功率')
    if m.get('fall_rate',1)>(.005 if lesson<2 else .01): reasons.append('摔倒率')
    if m.get('unfinished_rate',1)>0: reasons.append('存在未完成题')
    if lesson<2:
        for cell in range(36):
            item=g.get('start_cell',{}).get(str(cell),{})
            if item.get('n',0)<8 or item.get('success_rate',0)<.9: reasons.append(f'起点格{cell}')
        if lesson==1:
            if m.get('mean_hold_quality',0)<.99: reasons.append('平均保持好步率')
            if m.get('max_bad_streak_s',float('inf'))>S0B_MAX_BAD_STREAK_S+1e-9: reasons.append('最长连续失稳')
            if m.get('max_hold_error_m',float('inf'))>S0B_MAX_HOLD_ERROR_M+1e-9: reasons.append('最大保持漂移')
    else:
        # 上游未执行的命令必须显式补失败后再分组，不能只统计幸存者。
        for direction in range(8):
            for band in range(3):
                for category in range(3):
                    key=f'{direction}:{band}:{category}'
                    item=g.get('cross',{}).get(key,{})
                    if item.get('n',0)<8 or item.get('success_rate',0)<(.95 if lesson<5 else .9): reasons.append('覆盖/成功:'+key)
        if lesson>=5:
            for field in ('height_band','impulse_band'):
                if not g.get(field): reasons.append('缺少'+field)
                for key,item in g.get(field,{}).items():
                    if item['n']<8 or item['success_rate']<.9: reasons.append(field+key)
    return not reasons,reasons


def compare_hold_regression(candidate,baseline,baseline_checkpoint,lesson):
    """同seed/时长的保持课配对；整体及每个起点格退化均不得超过2个百分点。"""
    reasons=[]
    label='默认姿态' if lesson==0 else '扰动保持'
    for field in ('lesson','seed','hold_s'):
        if candidate.get(field)!=baseline.get(field): reasons.append('回归配对不符:'+field)
    if lesson not in (0,1): reasons.append('保持回归只允许S0a/S0b')
    if candidate.get('lesson')!=lesson or baseline.get('lesson')!=lesson:
        reasons.append(f'回归必须使用lesson{lesson}')
    if baseline.get('checkpoint')!=str(baseline_checkpoint): reasons.append('基线不是冻结的保持存档')
    if candidate.get('checkpoint')==baseline.get('checkpoint'): reasons.append('候选与基线存档未区分')
    drops={}
    for cell in [None]+[str(i) for i in range(36)]:
        try:
            if cell is None:
                b=baseline['metrics']['success_rate'];c=candidate['metrics']['success_rate'];key='overall'
            else:
                b=baseline['groups']['start_cell'][cell]['success_rate'];c=candidate['groups']['start_cell'][cell]['success_rate'];key=cell
        except (KeyError,TypeError):
            reasons.append('保持回归缺分组:'+str(cell));continue
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (b,c)):
            reasons.append('保持回归分组无效:'+key);continue
        drops[key]=b-c
        if b-c>REGRESSION_MAX_DROP+1e-12: reasons.append(label+'退化:'+key)
    return {'passed':not reasons,'reasons':reasons,'success_rate_drops':drops,
            'lesson':lesson,'candidate_checkpoint':candidate.get('checkpoint'),
            'baseline_checkpoint':baseline.get('checkpoint')}


def compare_default_regression(candidate,baseline,baseline_checkpoint):
    """保留S0a/S0b既有调用与默认姿态错误文本。"""
    return compare_hold_regression(candidate,baseline,baseline_checkpoint,0)
