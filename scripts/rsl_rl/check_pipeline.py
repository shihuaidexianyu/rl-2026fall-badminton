"""v4真实预检/固定manifest独立考试/真实渲染；结果类型严格分开。"""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--lesson',type=int,default=0)
p.add_argument('--num_envs',type=int,default=720)
p.add_argument('--seed',type=int,default=71011)
p.add_argument('--checkpoint',type=Path)
p.add_argument('--functional',action='store_true')
p.add_argument('--spawn_clearance',action='store_true')
p.add_argument('--hold',type=float,default=0.)
p.add_argument('--noise',type=float,default=-1.)
p.add_argument('--video',type=Path)
p.add_argument('--paired',action='store_true')
p.add_argument('--time_pairs',action='store_true')
p.add_argument('--video_seconds',type=float,default=8.)
AppLauncher.add_app_launcher_args(p)
a=p.parse_args();a.headless=True
if a.video:a.enable_cameras=True
aunch=AppLauncher(a);app=aunch.app
import time,json,hashlib
import carb.settings
import torch
from tensordict import TensorDict
from isaaclab.managers import ObservationManager
from badmintonlab_game.tasks.manager_based.badmintonlab_game.pipeline_env import PipelineEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.pipeline_cfg import PipelineCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.pipeline_spec import INTERFACE
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_policy import PipelineActorCritic
from badmintonlab_game.tasks.manager_based.badmintonlab_game import pipeline_terms,player_cfg
from ground_command_run import atomic_json,physics_signature,source_hashes,EngineLogGuard
from pipeline_exam import fixture,summarize


def main():
    torch.set_num_threads(4);cfg=PipelineCfg()
    cfg.scene.num_envs=a.num_envs;cfg.seed=a.seed;cfg.pipeline_lesson=a.lesson;cfg.evaluation=True
    cfg.fixed_hold_s=a.hold;cfg.noise_override=a.noise
    if a.spawn_clearance:
        if a.lesson!=1:raise ValueError('出生净空必须用lesson1验证完整扰动')
        pass
    cfg.viewer.resolution=(960,640)
    if a.video:cfg.viewer.eye=(-6.,-7.,3.5);cfg.viewer.lookat=(-3.3,0.,1.)
    guard=EngineLogGuard(carb.settings.get_settings().get('/log/file'))
    started=time.monotonic();env=PipelineEnv(cfg,render_mode='rgb_array' if a.video else None)
    checks={};frames=[];rows=[];commands=[]
    try:
        physics=physics_signature(env);obs,_=env.reset()
        assert obs['policy'].shape==(a.num_envs,206) and obs['critic'].shape==(a.num_envs,238)
        torch.testing.assert_close(ObservationManager({'policy':player_cfg.PipelineObsCfg()},env).compute()['policy'],obs['policy'])
        checks['shared_206_238_interface']=True
        orig=pipeline_terms.actor_observation(env).clone(); env.clock+=47;env.window_end+=83;env.deadline+=91
        torch.testing.assert_close(pipeline_terms.actor_observation(env),orig,rtol=0,atol=0)
        checks['hold_no_horizon_or_age']=True
        obs,_=env.reset()
        specs=None
        if not a.functional and a.lesson>=2 and not a.hold and not a.video:
            spec=env.pipeline_spec
            specs=fixture(spec.distance[1] or .1,a.num_envs,spec.heights,spec.azimuth,spec.speeds)
            if a.paired:
                for i,item in enumerate(specs):
                    item.update(start=[-3.35,.45],target=[-3.35,.45],pure_hold=False,serve=False,
                                height=1.,azimuth_deg=(-spec.azimuth,0.,spec.azimuth)[i%3],speed=(14.,24.)[(i//3)%2] if spec.legal_required else spec.speeds[(i//3)%2])
                cfg.initial_pose_scale=0.;cfg.initial_yaw_range=0.
                env._reset_idx(torch.arange(env.num_envs,device=env.device))
            if a.time_pairs:
                for i,item in enumerate(specs):
                    d=min(.4,spec.distance[1])
                    item.update(start=[-3.35,0.],target=[-3.35+d,0.],pure_hold=False,category=i%3,budget_fraction=.5)
                cfg.initial_pose_scale=0.;cfg.initial_yaw_range=0.
                env._reset_idx(torch.arange(env.num_envs,device=env.device))
            if spec.hit_fraction>0:prepare_ball_manifest(env,specs)
            else:
                for item in specs:item['second_delta_v']=item['delta_v']
            env.install_exam(specs)
            obs=env.observation_manager.compute()
        starts=env.trial_id.cpu().tolist()
        rows=[dict(id=i,trial_id=starts[i],start_cell=int(env.start_cell[i]),planned_commands=int(env.planned_commands[i]),success=False,fall=False,unfinished=True) for i in range(a.num_envs)]
        policy=None
        if a.checkpoint:
            saved=torch.load(a.checkpoint,map_location=env.device,weights_only=False)
            assert (saved.get('infos') or {}).get('ground_progress',{}).get('policy_interface')==INTERFACE,'接口版本不匹配'
            policy=PipelineActorCritic(TensorDict(obs,[env.num_envs]),{'policy':['policy'],'critic':['critic']},23,
                actor_hidden_dims=[512,512,256,128],critic_hidden_dims=[1024,512,256],
                actor_obs_normalization=True,critic_obs_normalization=True,noise_std_type='log').to(env.device).eval()
            policy.load_state_dict(saved['model_state_dict'])
        if a.spawn_clearance:
            assert env.cfg.initial_pose_scale==1. and abs(env.cfg.initial_yaw_range-3.141592653589793)<1e-6
            checks.update(spawn_clearance_check(env))
        if a.functional:
            # 真正模拟接收更新、丢包(未调用receive)、乱序/旧任务/延迟交付；不改身体。
            ids=torch.arange(env.num_envs,device=env.device)
            root=env.robot.data.root_state_w.clone();q=env.robot.data.joint_pos.clone();hist=env.a_history.clone()
            env.planned_commands[:]=2;env.next_command_time[:]=0;env._reveal_commands()
            torch.testing.assert_close(root,env.robot.data.root_state_w);torch.testing.assert_close(q,env.robot.data.joint_pos);torch.testing.assert_close(hist,env.a_history)
            packet=env.frontend.packet.clone();uid=env.frontend.task_id.clone();stamp=env.frontend.packet_time.clone()
            assert not env.frontend.receive(ids,packet+1,uid-1,stamp+1).any()
            assert not env.frontend.receive(ids,packet+1,uid,stamp-1).any()
            env.frontend.advance(.02)
            torch.testing.assert_close(env.frontend.packet,packet)
            checks['causal_packet_updates_and_drop_preserves_task']=True
            # 真实1ms推进到行政截断，校验不是重置后的观测。
            env.window_end[:]=env.clock+.02
            _,_,_,trunc,extras=env.step(torch.zeros(env.num_envs,23,device=env.device))
            terminal=extras['ground_terminal_critic'];ids=extras['ground_terminal_ids']
            assert len(ids)==env.num_envs and trunc.all() and terminal.shape[-1]==238
            assert (terminal-pipeline_terms.critic_observation(env)[ids]).abs().max()>0
            checks['true_terminal_bootstrap']=True
            obs,_=env.reset();env.completed_rows.clear();env.command_rows.clear()
            starts=env.trial_id.cpu().tolist()
            rows=[dict(id=i,trial_id=starts[i],start_cell=int(env.start_cell[i]),planned_commands=int(env.planned_commands[i]),success=False,fall=False,unfinished=True) for i in range(a.num_envs)]
        limit=200 if a.functional else int((a.hold or 300)/.02)+5
        if a.video:limit=int(a.video_seconds/.02)
        with torch.inference_mode():
            for step in range(limit):
                action=policy.act_inference(TensorDict(obs,[env.num_envs])) if policy else torch.zeros(env.num_envs,23,device=env.device)
                obs,reward,*_=env.step(action)
                assert all(torch.isfinite(v).all() for v in (*obs.values(),reward))
                if a.video and step%2==0:
                    import numpy as np
                    from PIL import Image,ImageDraw
                    frame=env.render()
                    if frame is not None:
                        im=Image.fromarray(frame);draw=ImageDraw.Draw(im)
                        draw.rectangle((0,0,960,60),fill=(12,20,30))
                        draw.text((12,7),f'v4 lesson {a.lesson} | seed {a.seed} | t={step*.02:.2f}s | 1ms physics',fill='white')
                        draw.text((12,30),f'hold={bool(env.holding[0])} hit={bool(env.hit_seen[0])} contacts={int(env.contact_count[0])} target={env.stand_target[0].tolist()}',fill='white')
                        frames.append(np.asarray(im))
                for batch in env.completed_rows:
                    for k,i in enumerate(batch['id'].tolist()):
                        if rows[i].get('unfinished') and int(batch['trial_id'][k])==starts[i]:
                            rows[i]={key:value[k].tolist() for key,value in batch.items()};rows[i]['unfinished']=False
                env.completed_rows.clear()
                if not a.video and all(not r.get('unfinished') for r in rows):break
        for batch in env.command_rows:
            for k,i in enumerate(batch['id'].tolist()):
                if int(batch['trial_id'][k])==starts[i]:
                    r={key:value[k].tolist() for key,value in batch.items()}
                    if specs:
                        spec=specs[i];r['band']=spec['band']
                        r['planned_direction']=spec['direction']
                        r['azimuth_deg']=spec['azimuth_deg'];r['requested_speed']=spec['speed']
                    r['height_band']=int((r['height']-.7)/.4)
                    norm=math_norm(r['target_impulse'])/.00519;r['impulse_band']=int((norm-5)/3)
                    r['cross']=f"{r['direction']}:{r.get('band',0)}:{r['category']}"
                    commands.append(r)
        if specs:
            # 摔倒后未执行命令也保留每组失败标签；两条计划均在分母。
            counts={i:sum(r['id']==i for r in commands) for i in range(a.num_envs)}
            for i,spec in enumerate(specs):
                for _ in range(max(0,rows[i]['planned_commands']-counts[i])):
                    direction=spec['direction'] if counts[i]==0 else ((spec['direction']+4)%8 if spec['direction']>=0 else -1)
                    commands.append(dict(id=i,success=False,category=spec['category'],direction=direction,band=spec['band'],cross=f"{direction}:{spec['band']}:{spec['category']}",height_band=int((spec['height']-.7)/.4),impulse_band=int((spec['speed']-5)/3),azimuth_deg=spec['azimuth_deg'],requested_speed=spec['speed'],unissued=True))
                    counts[i]+=1
        guard.check();checks['finite_and_engine_clean']=True
        metrics,groups=summarize(rows,commands)
        report=dict(passed=all(checks.values()),checks=checks,metrics=metrics,groups=groups,rows=rows,commands=commands,manifest=specs,
            functional_only=a.functional,zero_action=policy is None,checkpoint=str(a.checkpoint) if a.checkpoint else None,
            checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() if a.checkpoint else None,
            seed=a.seed,lesson=a.lesson,hold_s=a.hold,noise=a.noise,physics=physics,policy_interface=INTERFACE,
            elapsed_s=time.monotonic()-started,source_sha256=source_hashes(),paired=a.paired,environment_steps=(env.control_steps_executed+(16 if a.spawn_clearance else 0))*env.num_envs,
            packet_updates=env.packet_updates,packet_drops=env.packet_drops,
            parameter_count_actor=sum(p.numel() for p in policy.actor.parameters()) if policy else 0)
        if a.paired:report['command_response']=response_slopes(commands,require_magnitude=env.pipeline_spec.magnitude_required)
        if a.time_pairs:report['time_response']=time_response(commands)
        if a.video:
            import imageio.v2 as imageio
            a.video.parent.mkdir(parents=True,exist_ok=True)
            if not frames:raise RuntimeError('渲染没有生成帧')
            imageio.mimwrite(str(a.video),frames,fps=25,macro_block_size=None)
            report['video']=str(a.video);report['video_frames']=len(frames)
        atomic_json(a.out,report);print(metrics,flush=True)
    finally:env.close()

def spawn_clearance_check(env):
    """实时GPU身体位姿 + URDF原始碰撞几何保守包围盒，逐步计算与网的净空。"""
    import itertools,xml.etree.ElementTree as ET
    from isaaclab.utils.math import matrix_from_quat
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_sampling import _rpy
    urdf=Path(__file__).resolve().parents[2]/'robots/T1/T1_23dof.urdf'
    tree=ET.parse(urdf).getroot();shapes=[]
    for link in tree.findall('link'):
        collisions=link.findall('collision')
        if not collisions:continue
        body=env.robot.find_bodies(link.get('name'),preserve_order=True)[0]
        if len(body)!=1:raise RuntimeError('碰撞体无法映射身体: '+link.get('name'))
        for collision in collisions:
            origin=collision.find('origin')
            xyz=[float(x) for x in (origin.get('xyz','0 0 0') if origin is not None else '0 0 0').split()]
            rpy=[float(x) for x in (origin.get('rpy','0 0 0') if origin is not None else '0 0 0').split()]
            geometry=collision.find('geometry')[0]
            if geometry.tag=='box':half=torch.tensor([float(x)/2 for x in geometry.get('size').split()],device=env.device)
            elif geometry.tag=='cylinder':half=torch.tensor([float(geometry.get('radius'))]*2+[float(geometry.get('length'))/2],device=env.device)
            elif geometry.tag=='sphere':half=torch.full((3,),float(geometry.get('radius')),device=env.device)
            else:raise RuntimeError('不支持的URDF碰撞几何')
            corners=torch.tensor(list(itertools.product((-1.,1.),repeat=3)),device=env.device)*half
            corners=corners@_rpy(rpy,env.device).T+torch.tensor(xyz,device=env.device)
            shapes.append((link.get('name'),body[0],corners))
    if len(shapes)<20:raise RuntimeError(f'机器人碰撞体数不足: {len(shapes)}')
    def clearance(shift=None):
        result=torch.full((env.num_envs,),float('inf'),device=env.device)
        for _,body,corners in shapes:
            rot=matrix_from_quat(env.robot.data.body_quat_w[:,body])
            points=torch.einsum('nij,kj->nki',rot,corners)+env.robot.data.body_pos_w[:,body,None,:]-env.scene.env_origins[:,None,:]
            if shift is not None:points+=shift[:,None,:]
            # 实体网x[-.04,.04], y[-3.05,3.05], z[.79,1.55]。
            active=(points[:,:,2].amax(1)>=.79)&(points[:,:,2].amin(1)<=1.55)&(points[:,:,1].amax(1)>=-3.05)&(points[:,:,1].amin(1)<=3.05)
            near=-.04-points[:,:,0].amax(1)
            result=torch.minimum(result,torch.where(active,near,torch.inf))
        return result
    # 每个姿态都放在采样域最靠网边界，覆盖最难出生x而非随机漏掉。
    ids=torch.arange(env.num_envs,device=env.device)
    root=env.robot.data.root_state_w.clone()
    root[:,0]=env.scene.env_origins[:,0]-1.25
    env.robot.write_root_state_to_sim(root,env_ids=ids)
    initial=clearance()
    env.scene.write_data_to_sim();env.sim.step(render=False);env.scene.update(dt=env.physics_dt)
    initial=torch.minimum(initial,clearance())
    if not torch.isfinite(initial).all() or float(initial.min())<.05:raise RuntimeError(f'出生网净空不足{float(initial.min())}')
    # 把躯干包围盒中心按三轴移到网中心，确保三维盒体相交的几何阳性对照。
    _,trunk,corners=next(s for s in shapes if s[0]=='Trunk')
    rot=matrix_from_quat(env.robot.data.body_quat_w[:,trunk])
    points=torch.einsum('nij,kj->nki',rot,corners)+env.robot.data.body_pos_w[:,trunk,None,:]-env.scene.env_origins[:,None,:]
    low=points.amin(1);high=points.amax(1)
    center=(low+high)/2
    shift=torch.tensor((0.,0.,1.17),device=env.device)-center
    low+=shift;high+=shift
    overlap=(low[:,0]<=.04)&(high[:,0]>=-.04)&(low[:,1]<=3.05)&(high[:,1]>=-3.05)&(low[:,2]<=1.55)&(high[:,2]>=.79)
    if not overlap.all():raise RuntimeError('出生几何三轴阳性对照失败')
    positive=clearance(shift)
    if not (positive<0).all():raise RuntimeError('被测净空函数未检测出穿网阳性')
    minimum=initial.clone()
    env.action_manager.process_action(torch.zeros(env.num_envs,23,device=env.device))
    for step in range(300):
        env.action_manager.apply_action();env.scene.write_data_to_sim();env.sim.step(render=False);env.scene.update(dt=env.physics_dt)
        current=clearance();minimum=torch.minimum(minimum,current)
    if not torch.isfinite(minimum).all() or float(minimum.min())<.05:raise RuntimeError(f'0.3s物理推进中网净空不足: min={float(minimum.min())}')
    print(f'SPAWN_CLEARANCE samples={env.num_envs} shapes={len(shapes)} min_m={float(minimum.min()):.4f}',flush=True)
    return {'spawn_urdf_collision_bounds':True,'spawn_all_at_nearest_net_boundary':True,'spawn_positive_control_detected':True,
            'spawn_advance_0p3s_all_1ms_clearance_5cm':True}


def prepare_ball_manifest(env,specs):
    import math
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.pipeline_spec import ballistic_valid
    for which,key in (('target','delta_v'),('start','second_delta_v')):
        locations=[];candidates=[]
        for item in specs:
            x,y=item[which]
            locations.append([x+(.4 if x<-.6 else -.4),y+(-.4 if y>-1.95 else .4),item['height']])
            angle=math.radians(item['azimuth_deg']);speed=item['speed']
            el=.7
            candidates.append([speed*math.cos(el)*math.cos(angle),speed*math.cos(el)*math.sin(angle),speed*math.sin(el)])
        if env.pipeline_spec.legal_required:
            # 可行性对位置/高度/方位/大小联合条件化；只选仰角，不改预注册大小方位。
            positions=torch.tensor(locations,device=env.device)
            found=torch.zeros(len(specs),device=env.device,dtype=torch.bool)
            choices=torch.tensor(candidates,device=env.device)
            for el in [x/40 for x in range(-8,47)]:
                az=torch.tensor([math.radians(s['azimuth_deg']) for s in specs],device=env.device)
                speed=torch.tensor([s['speed'] for s in specs],device=env.device)
                dv=speed[:,None]*torch.stack((torch.cos(az)*math.cos(el),torch.sin(az)*math.cos(el),torch.full_like(az,math.sin(el))),-1)
                good=ballistic_valid(positions,dv)&~found
                choices[good]=dv[good];found|=good
            if not found.all():
                # 先确定可行联合支持，再冻结考试请求；未发行的空支持请求不处罚策略。
                # 同物理配对要求固定两端共同可行，不允许此处改成不同物理状态。
                original_missing=(~found).clone()
                for attempt in range(72):
                    missing=(~found).nonzero().flatten()
                    if not len(missing):break
                    el=.25+(attempt%12)*.08
                    speed_value=10.+(attempt//12)*4.
                    angle=torch.tensor([math.radians(specs[i]['azimuth_deg']) for i in missing.tolist()],device=env.device)
                    dv=speed_value*torch.stack((angle.cos()*math.cos(el),angle.sin()*math.cos(el),torch.full_like(angle,math.sin(el))),-1)
                    good=ballistic_valid(positions[missing],dv)
                    chosen=missing[good];choices[chosen]=dv[good];found[chosen]=True
                if not found.all():
                    bad=(~found).nonzero().flatten().tolist()
                    raise RuntimeError(f'该方位/位置无可行联合支持{which} {len(bad)}，保留空支持报告并阻断该课')
                for i in original_missing.nonzero().flatten().tolist():specs[i]['conditional_speed_support']=True
            candidates=choices.tolist()
        for item,dv in zip(specs,candidates):
            item[key]=dv
            item[key+'_speed']=math_norm(dv)


def response_slopes(commands,require_magnitude=True):
    import numpy as np
    valid=[r for r in commands if r.get('hit') and 'measured_impulse' in r]
    result={'attempts':len(commands),'hits':len(valid),'pass':False}
    if len(valid)<.95*len(commands):return result
    target=np.array([r['target_impulse'] for r in valid]);actual=np.array([r['measured_impulse'] for r in valid])
    ta=np.arctan2(target[:,1],target[:,0]);ma=np.arctan2(actual[:,1],actual[:,0])
    tm=np.linalg.norm(target,axis=-1);mm=np.linalg.norm(actual,axis=-1)
    def slope(x,y):return float(np.cov(x,y,bias=True)[0,1]/max(np.var(x),1e-10))
    result.update(direction_slope=slope(ta,ma),magnitude_slope=slope(tm,mm))
    result['pass']=.5<=result['direction_slope']<=1.5 and (not require_magnitude or .5<=result['magnitude_slope']<=1.5)
    return result


def time_response(commands):
    import numpy as np
    groups={str(k):[r for r in commands if r.get('category')==k and r.get('success')] for k in range(3)}
    result={k:{'n':len(v),'arrival_median_s':float(np.median([r['arrival_time'] for r in v])) if v else None,
               'peak_speed_mean':float(np.mean([r['max_speed'] for r in v])) if v else None} for k,v in groups.items()}
    result['pass']=bool(all(result[str(k)]['n']>=.95*len(commands)/3 for k in range(3)) and
        result['2']['arrival_median_s']>=1.5*result['0']['arrival_median_s'] and
        result['2']['peak_speed_mean']<=.85*result['0']['peak_speed_mean'])
    return result


def math_norm(v): return sum(x*x for x in v)**.5

if __name__=='__main__':
    try:main()
    except BaseException as e:
        atomic_json(a.out,dict(error=repr(e),functional_only=a.functional,checks={'passed':False}))
        raise
    finally:app.close()
