"""v4有限预算后台协调器：hook接续、独立考试/回归、录像、报告，不依赖聊天轮询。"""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time,traceback
from datetime import datetime
from pathlib import Path
from ground_command_run import atomic_json,source_hashes,engine_errors
from pipeline_exam import passes

ROOT=Path(__file__).resolve().parents[2]
WORKSPACE=ROOT.parent
P=argparse.ArgumentParser(description=__doc__)
P.add_argument('--work',type=Path,required=True)
P.add_argument('--hours',type=float,default=36.)
P.add_argument('--max_steps',type=int,default=1_500_000_000)
P.add_argument('--review',type=Path,required=True)
P.add_argument('--dry_run',action='store_true')
P.add_argument('--preflight',type=Path,required=True)
A=P.parse_args()


def main():
    A.work.mkdir(parents=True,exist_ok=True)
    lock=open(ROOT/'tmp/ground_revised_training.lock','a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (A.work/'state.json').exists(): raise RuntimeError('同名队列已有状态；禁止重复从头开训，先审计后续接')
    hashes=source_hashes()
    launcher_hash=hashlib.sha256((WORKSPACE/'bin/bl-train').read_bytes()).hexdigest()
    review=json.loads(A.review.read_text())
    if review.get('status')!='approved' or review.get('source_sha256')!=hashes or review.get('launcher_sha256')!=launcher_hash or 0 not in review.get('approved_lessons',[]): raise RuntimeError('缺当前源码S0独立审查通过，禁止启动任何训练')
    from importlib.util import spec_from_file_location,module_from_spec
    file=ROOT/'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/pipeline_spec.py'
    sp=spec_from_file_location('queue_lesson_spec',file);module=module_from_spec(sp);sys.modules[sp.name]=module;sp.loader.exec_module(module)
    lessons=module.LESSONS
    snapshot=A.work/'source_snapshot'
    for name in hashes:
        dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    (A.work/'bl-train.snapshot').write_bytes((WORKSPACE/'bin/bl-train').read_bytes())
    (A.work/'git.diff').write_text(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT,text=True))
    history={'previous_training_steps':196_608_000+19_660_800,'previous_preflight_steps':2*24_576,'old_queue':'persistent_ground_1ms_20261108_0055'}
    state=dict(phase='starting',pid=os.getpid(),start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().split()[21],
               started=time.time(),environment_steps=0,preflight_steps=0,max_steps=A.max_steps,max_hours=A.hours,
               historical_separate=history,lesson=0,checkpoint=None,best_checkpoint=None,safe_checkpoint=None,
               latest_exam=None,functional_preflight=None,training_statistics=None,source_sha256=hashes,
               last_video=0,exam_history=[],block=0,wall_exhausted=False)
    preflight=json.loads(A.preflight.read_text())
    if not preflight.get('passed') or preflight.get('source_sha256')!=hashes:raise RuntimeError('当前源码缺真实预检证据')
    evidence_steps=0
    for kind in ('functional','spawn_clearance','ppo_smoke'):
        evidence=preflight.get('evidence',{}).get(kind,{})
        path=Path(evidence.get('path',''))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=evidence.get('sha256'):
            raise RuntimeError(f'预检证据文件缺失或篡改: {kind}')
        data=json.loads(path.read_text())
        if data.get('source_sha256')!=hashes:raise RuntimeError(f'预检源码不一致: {kind}')
        if kind in ('functional','spawn_clearance') and (not data.get('passed') or not data.get('functional_only') or not all(data.get('checks',{}).get(k) for k in ('shared_206_238_interface','hold_no_horizon_or_age','causal_packet_updates_and_drop_preserves_task','true_terminal_bootstrap','finite_and_engine_clean'))):raise RuntimeError(f'功能预检未通过: {kind}')
        evidence_steps+=data.get('environment_steps',data.get('environment_steps_this_process',0))
        if kind=='spawn_clearance' and (data.get('lesson')!=1 or data.get('metrics',{}).get('trials',0)<72 or not all(data.get('checks',{}).get(k) for k in ('spawn_urdf_collision_bounds','spawn_all_at_nearest_net_boundary','spawn_positive_control_detected','spawn_advance_0p3s_all_1ms_clearance_5cm'))):
            raise RuntimeError('缺完整出生网边净空证据')
        if kind=='ppo_smoke' and (data.get('state')!='completed' or data.get('completed_updates_this_process',0)<2 or not data.get('actor_changed_since_start')):
            raise RuntimeError('缺真实PPO Actor更新证据')
    if preflight.get('environment_steps')<evidence_steps:raise RuntimeError('预检账本小于证据步数')
    state['preflight_steps']=preflight['environment_steps']
    state['evaluation_steps']=0;state['video_steps']=0
    state['environment_steps']+=state['preflight_steps']
    serial=0

    def event(phase,**data):
        state.update(phase=phase,updated_cst=datetime.now().astimezone().isoformat(),**data)
        atomic_json(A.work/'state.json',state)
        with (A.work/'events.jsonl').open('a') as f:f.write(json.dumps(dict(time=state['updated_cst'],phase=phase,**data),ensure_ascii=False)+'\n')
        summary=f"新版v4队列：{phase}；课程{state['lesson']}；本轮采样{state['environment_steps']:,}/{A.max_steps:,}；存档{state.get('checkpoint')}。独立考试：{state.get('latest_exam')}；功能预检单独记录。状态：`{A.work}`。"
        (A.work/'summary.md').write_text('# 自动训练进度\n\n'+summary+'\n')
        doc=ROOT/'doc/32-新版全流程训练方案与执行.md'
        text=doc.read_text();start='<!-- PIPELINE_V4_STATUS_START -->';end='<!-- PIPELINE_V4_STATUS_END -->'
        if start in text:doc.write_text(text.split(start)[0]+start+'\n'+summary+'\n'+end+text.split(end,1)[1])
        memory=ROOT/'doc/30-Codex项目工作记忆.md'
        text=memory.read_text();start='<!-- PIPELINE_V4_CURRENT_START -->';end='<!-- PIPELINE_V4_CURRENT_END -->'
        note='\n'+start+'\n'+summary+'\n旧停训记录是历史，不适用于本次Goal授权的新队列。\n'+end+'\n'
        if start in text: text=text.split(start)[0]+note+text.split(end,1)[1]
        else:text+=note
        memory.write_text(text)

    def verify(reserve_steps=0):
        if state['environment_steps']+reserve_steps>A.max_steps:raise BudgetEnd('insufficient_remaining_sample_budget')
        if source_hashes()!=hashes or hashlib.sha256((WORKSPACE/'bin/bl-train').read_bytes()).hexdigest()!=launcher_hash:raise RuntimeError('源码或启动器发生变化：保留当前训练，不新增块')
        if time.time()-state['started']>=A.hours*3600:raise BudgetEnd('wall_clock_budget')
        if state['environment_steps']>=A.max_steps:raise BudgetEnd('sample_budget')
        if os.statvfs(WORKSPACE).f_bavail*os.statvfs(WORKSPACE).f_frsize<8*1024**3:raise RuntimeError('剩余磁盘不足8GB')

    def execute(command,label,timeout,reserve_steps=0):
        verify(reserve_steps)
        remaining=A.hours*3600-(time.time()-state['started'])
        if remaining<=0:raise BudgetEnd('wall_clock_budget')
        timeout=min(timeout,remaining)
        atomic_json(A.work/f'{label}.command.json',{'argv':command,'timeout':timeout})
        if A.dry_run:return
        try:
            with (A.work/f'{label}.log').open('w') as log:
                result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
            errors=engine_errors((A.work/f'{label}.log').read_text(errors='replace'))
            if result.returncode or errors:raise RuntimeError(f'{label}执行失败：{result.returncode} {errors[:2]}')
        except BaseException:
            # 异常进程未留下可核实步数时，保守按预留上界记账。
            state['environment_steps']+=reserve_steps
            state.setdefault('failed_reservation_steps',0);state['failed_reservation_steps']+=reserve_steps
            raise

    def training(label,num_envs,updates,std=None,checkpoint=None):
        nonlocal serial
        verify();serial+=1
        updates=min(updates,(A.max_steps-state['environment_steps'])//(num_envs*24))
        if updates<1:raise BudgetEnd('sample_budget')
        remaining=A.hours*3600-(time.time()-state['started'])
        if remaining<4*3600:raise BudgetEnd('less_than_one_training_block_wall_reservation')
        hook=A.work/f'{label}.completion.json';name=f'v4_{A.work.name}_{label}'
        cmd=['bl-train',name,'--task','BadmintonLab-Pipeline-v4','--num_envs',str(num_envs),'--max_iterations',str(updates),
             '--seed',str(44000+serial),'--cpu_threads','4','--ground_completion_file',str(hook),
             f'env.pipeline_lesson={state["lesson"]}','agent.num_steps_per_env=24','agent.save_interval=32',
             'agent.algorithm.num_mini_batches=32']
        if label.startswith('explore_'): # 单变量实验：网络/环境/seed/预算相同。
            cmd[cmd.index('--seed')+1]='44101'
        if checkpoint:cmd+=['--resume','--checkpoint',str(checkpoint)]
        if std is not None:cmd+=['--ground_reset_action_std',str(std)]
        atomic_json(A.work/f'{label}.command.json',{'argv':cmd,'environment_steps_reserved':updates*num_envs*24})
        event('training',active_label=label,active_hook=str(hook),active_command=cmd)
        if A.dry_run:return dict(checkpoint='dry-run',environment_steps_per_second=1,environment_steps_this_process=updates*num_envs*24)
        subprocess.run(cmd,cwd=ROOT,check=True,stdout=subprocess.PIPE,text=True)
        # 训练自己写completion hook；本进程只是轻量等待，不消耗模型token。
        start=time.time();run_path=None
        while not hook.exists():
            matches=list((WORKSPACE/'runs/badmintonlab_pipeline_v4').glob('*_'+name+'/ground_progress.json'))
            if matches:
                run_path=matches[-1];data=json.loads(run_path.read_text())
                pid=data['training_pid'];ticks=data['process_start_ticks']
                proc=Path(f'/proc/{pid}/stat')
                alive=proc.exists() and proc.read_text().split()[21]==ticks
                if not alive:
                    state['environment_steps']+=data.get('environment_steps_this_process',0)
                    state['incomplete_block_progress']=data
                    raise RuntimeError(f'{label}训练进程退出但缺完成hook')
            elif time.time()-start>600:raise RuntimeError(f'{label}启动600s仍无进度')
            if time.time()-start>4*3600:
                raise RuntimeError(f'{label}超过4小时等待预算；不杀训练，人工核查该进程，禁止重复启动')
            time.sleep(15)
        data=json.loads(hook.read_text())
        state['environment_steps']+=data['environment_steps_this_process']
        state['training_statistics']=data
        if data['state']!='completed':raise RuntimeError(f'{label}失败：{data.get("error")}')
        checkpoint_path=Path(data['checkpoint'])
        if not checkpoint_path.is_file():raise RuntimeError('hook存档不存在')
        actor_hash=data.get('tensor_hashes',{}).get('actor')
        if not actor_hash or not data.get('actor_changed_since_start'):raise RuntimeError('Actor张量无真实更新')
        if state.get('last_actor_hash')==actor_hash:raise RuntimeError('Actor完全重复，没有累计学习')
        state['last_actor_hash']=actor_hash
        event('trained',checkpoint=str(checkpoint_path))
        return data

    def exam(label,checkpoint,lesson,seed,hold=0.,functional=False,paired=False,time_pairs=False):
        out=A.work/f'{label}.exam.json'
        cmd=[sys.executable,'-u','scripts/rsl_rl/check_pipeline.py','--out',str(out),'--lesson',str(lesson),
             '--seed',str(seed),'--num_envs','64' if functional else '720']
        if functional:cmd+=['--functional']
        if paired:cmd+=['--paired']
        if time_pairs:cmd+=['--time_pairs']
        if checkpoint:cmd+=['--checkpoint',str(checkpoint)]
        if hold:cmd+=['--hold',str(hold)]
        execute(cmd,label,timeout=14400,reserve_steps=(64*205 if functional else 720*(int((hold or 300)/.02)+5)))
        if A.dry_run:return {}
        data=json.loads(out.read_text())
        used=data.get('environment_steps',0)
        state['evaluation_steps']+=used;state['environment_steps']+=used
        if functional:state['functional_preflight']=str(out)
        else:state['latest_exam']=str(out);state['exam_history'].append(str(out))
        event('examined',functional_preflight=state['functional_preflight'],latest_exam=state['latest_exam'])
        return data

    def video(label,checkpoint,lesson,mandatory=False):
        if not mandatory and time.time()-state['last_video']<7200:return
        out=WORKSPACE/'videos'/A.work.name/f'{label}_lesson{lesson}.mp4'
        cmd=[sys.executable,'-u','scripts/rsl_rl/check_pipeline.py','--out',str(out.with_suffix('.json')),
             '--video',str(out),'--checkpoint',str(checkpoint),'--num_envs','1','--lesson',str(lesson),'--seed','82001']
        execute(cmd,label+'_video',timeout=1800,reserve_steps=400)
        overdue=max(0,time.time()-state['last_video']-7200) if state['last_video'] else 0
        data=json.loads(out.with_suffix('.json').read_text())
        state['video_steps']+=data.get('environment_steps',0);state['environment_steps']+=data.get('environment_steps',0)
        event('recorded',last_video=time.time(),latest_video=str(out),video_overdue_seconds=overdue)

    try:
        event('preflight')
        exam('functional',None,0,7311,functional=True)
        # 包含策略更新的烟测与完整PPO资源扫描，不把critic-only吞吐当训练吞吐。
        speeds=[]
        for n in (4096,8192,16384):
            if n==16384 and speeds[-1][1]<speeds[0][1]*1.1:break
            if n==16384:
                free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                if free<32000:break
            d=training(f'profile_{n}',n,8,std=.4)
            speeds.append((n,d['environment_steps_per_second']))
        best=max(speeds,key=lambda pair:pair[1]);n=best[0]
        atomic_json(A.work/'resource_profile.json',{'profiles':speeds,'selected_envs':n,'cpu_threads':4,'criterion':'full_PPO_environment_steps_per_second'})
        candidates=[]
        for std in (.06,.4):
            d=training('explore_'+str(std).replace('.','p'),n,64,std=std)
            r=exam('explore_'+str(std),d['checkpoint'],0,73111,hold=6.)
            candidates.append((r['metrics']['success_rate'],r['metrics']['mean_hold_quality'],d['checkpoint'],std))
        best=max(candidates,key=lambda row:(row[0],row[1]));checkpoint=best[2]
        atomic_json(A.work/'exploration_comparison.json',{'same_seed':44101,'candidates':candidates,'selected':best,'scope':'initial_std_only_not_proof_of_single_root_cause'})
        state['checkpoint']=checkpoint
        for lesson,spec in enumerate(lessons):
            state['lesson']=lesson
            if lesson not in review.get('approved_lessons',[]):
                event('awaiting_independent_stage_review',blocked_lesson=lesson)
                return
            passed=False
            for block in range(3):
                verify();state['block']+=1
                event('block_scheduled',lesson_name=spec.name)
                # 用实测速度把块控制在约45分钟，不超过128更新。
                updates=max(16,min(128,int(best_speed(speeds,n)*2700/(n*24))))
                d=training(f'L{lesson}_b{block}',n,updates,checkpoint=checkpoint)
                checkpoint=d['checkpoint'];state['checkpoint']=checkpoint
                # 录像优先，长考试前先录；两小时是目标间隔，逾时明确记账。
                video(f'L{lesson}_b{block}',checkpoint,lesson,mandatory=block==0)
                main_report=exam(f'L{lesson}_b{block}_main',checkpoint,lesson,71011+lesson*100)
                ok,reasons=passes(main_report,lesson)
                atomic_json(A.work/f'L{lesson}_b{block}.gate.json',{'passed':ok,'reasons':reasons})
                if not ok:continue
                video(f'L{lesson}_b{block}_preverify',checkpoint,lesson)
                verify_report=exam(f'L{lesson}_b{block}_independent',checkpoint,lesson,71911+lesson*100)
                ok,_=passes(verify_report,lesson)
                if not ok:continue
                if lesson>=2:
                    response=exam(f'L{lesson}_b{block}_time_response',checkpoint,2,73091,time_pairs=True)
                    ok=ok and response.get('time_response',{}).get('pass',False)
                if lesson>=8:
                    response=exam(f'L{lesson}_b{block}_impulse_response',checkpoint,lesson,73191,paired=True)
                    ok=ok and response.get('command_response',{}).get('pass',False)
                # 所有阶段均回归6/20/60秒；晚期再回归最近移动/冲量课。
                for duration in ((6.,) if lesson==0 else (6.,20.,60.)):
                    regression=exam(f'L{lesson}_b{block}_hold{int(duration)}',checkpoint,0 if lesson==0 else 1,72021+int(duration),hold=duration)
                    ok=ok and passes(regression,0 if lesson==0 else 1)[0]
                prior=[x for x in (4,11) if x<lesson]
                for previous in prior:
                    video(f'L{lesson}_b{block}_regression',checkpoint,lesson)
                    regression=exam(f'L{lesson}_b{block}_reg{previous}',checkpoint,previous,72511+previous)
                    ok=ok and passes(regression,previous)[0]
                if ok:
                    state['safe_checkpoint']=checkpoint;state['best_checkpoint']=checkpoint
                    event('promoted');video(f'L{lesson}_passed',checkpoint,lesson,mandatory=True);passed=True
                    break
                event('regression_failed',candidate=checkpoint)
                # 安全回退明确另起优化轨迹；样本不倒扣，种子不重复。
                if state['safe_checkpoint']:checkpoint=state['safe_checkpoint']
            subprocess.run([sys.executable,'scripts/tools/build_index.py'],cwd=ROOT,stdout=subprocess.DEVNULL,check=True)
            if not passed:
                event('lesson_budget_exhausted',failed_lesson=lesson)
                return
        event('all_lessons_passed')
    except BudgetEnd as e:event('budget_exhausted',reason=str(e))
    except BaseException as e:
        event('failed_stop',error=repr(e),traceback=traceback.format_exc())
        raise

class BudgetEnd(Exception):pass

def best_speed(profiles,n):return next(speed for count,speed in profiles if count==n)

if __name__=='__main__':
    raise RuntimeError('旧v4通用队列没有continuation journal，已冻结；S0b仅允许queue_s0b_continuation.py的显式父子续接入口')
