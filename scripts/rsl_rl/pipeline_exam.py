"""离线可审计的v4分组/考试覆盖/晋级判定；不依赖仿真。"""
import math
from collections import defaultdict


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


def wilson(k,n):
    if not n: return [0.,1.]
    z=1.96;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [mid-radius,mid+radius]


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
    result['survival_by_second']={str(t):{'observed_at_least_t':sum(r.get('elapsed',0)>=t for r in rows),'fell_before_t':sum(r.get('fall',False) and r.get('elapsed',0)<t for r in rows),'censored_before_t':sum(not r.get('fall',False) and r.get('elapsed',0)<t for r in rows)} for t in (1,2,6,20,60)}
    fall_times=sorted(r['elapsed'] for r in rows if r.get('fall'))
    result['median_fall_s']=fall_times[len(fall_times)//2] if fall_times else None
    groups={}
    for field,data in [('start_cell',rows),('category',commands),('direction',commands),('band',commands),('height_band',commands),('impulse_band',commands),('cross',commands)]:
        accum=defaultdict(list)
        for r in data:
            if field in r: accum[str(r[field])].append(r)
        groups[field]={k:{'n':len(v),'success_rate':sum(x.get('success',False) for x in v)/len(v),
                           'wilson95':wilson(sum(x.get('success',False) for x in v),len(v))} for k,v in accum.items()}
    return result,groups


def passes(report,lesson):
    if report.get('functional_only') or report.get('zero_action'): return False,['不是模型正式考试']
    m,g=report['metrics'],report['groups']; reasons=[]
    threshold=.99 if lesson<2 else (.95 if lesson<8 else .9)
    if m['success_rate']<threshold: reasons.append('完整窗口成功率')
    if m['fall_rate']>(.005 if lesson<2 else .01): reasons.append('摔倒率')
    if m['unfinished_rate']>0: reasons.append('存在未完成题')
    if lesson<2:
        for cell in range(36):
            item=g['start_cell'].get(str(cell),{})
            if item.get('n',0)<8 or item.get('success_rate',0)<.9: reasons.append(f'起点格{cell}')
    else:
        # 上游未执行的命令必须显式补失败后再分组，不能只统计幸存者。
        for direction in range(8):
            for band in range(3):
                for category in range(3):
                    key=f'{direction}:{band}:{category}'
                    item=g['cross'].get(key,{})
                    if item.get('n',0)<8 or item.get('success_rate',0)<(.95 if lesson<5 else .9): reasons.append('覆盖/成功:'+key)
        if lesson>=5:
            for field in ('height_band','impulse_band'):
                if not g[field]: reasons.append('缺少'+field)
                for key,item in g[field].items():
                    if item['n']<8 or item['success_rate']<.9: reasons.append(field+key)
    return not reasons,reasons
