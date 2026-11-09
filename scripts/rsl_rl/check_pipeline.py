"""v4真实预检/固定manifest独立考试/真实渲染；结果类型严格分开。"""
import argparse
from pathlib import Path
from pipeline_exam import validate_replay_mode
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
p.add_argument('--exam_spec',type=Path,help='正式考试的预注册身份JSON；功能预检/录像/诊断不得冒充课程考试')
p.add_argument('--diagnostic',action='store_true',help='只做长窗外推诊断，不参与课程晋级')
p.add_argument('--operation_id',help='队列唯一操作身份；功能预检和录像也必须绑定')
p.add_argument('--replay',action='store_true',help='仅用于S1混合功能预检；正式考试/录像禁止开启')
AppLauncher.add_app_launcher_args(p)
a=p.parse_args()
validate_replay_mode(a.functional,a.replay,a.video,a.diagnostic,a.spawn_clearance,a.exam_spec)
if a.time_pairs and (a.paired or a.lesson!=2):
    raise ValueError('时间响应考试只批准lesson2，且不能与冲量配对模式混用')
a.headless=True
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
from ground_command_run import atomic_json,physics_signature,source_hashes,EngineLogGuard,runtime_provenance
from pipeline_exam import fixture,summarize,passes,time_response_fixture,manifest_window


def main():
    torch.set_num_threads(4);cfg=PipelineCfg()
    formal=not (a.functional or a.video or a.diagnostic or a.spawn_clearance)
    bound_exam=formal or a.diagnostic
    runtime=runtime_provenance(Path(__file__).resolve().parents[2])
    exam_spec=None
    exam_kind='time_response' if a.time_pairs else ('fixed_hold' if a.lesson<2 else 'movement')
    if bound_exam:
        if not a.exam_spec or not a.checkpoint:raise ValueError('正式考试/诊断必须提供--exam_spec和--checkpoint')
        if formal and a.num_envs!=720:raise ValueError('正式模型考试固定720环境')
        if a.lesson<2 and a.hold<=0:raise ValueError('S0a/S0b正式考试必须显式固定窗口')
        exam_spec=json.loads(a.exam_spec.read_text())
        for field in ('exam_id','lesson','seed','hold_s','checkpoint','checkpoint_sha256','source_sha256','policy_interface','manifest_path','exam_kind','time_pairs'):
            if field not in exam_spec:raise ValueError('预注册考试缺字段:'+field)
        expected_values=dict(lesson=a.lesson,seed=a.seed,hold_s=a.hold,checkpoint=str(a.checkpoint),policy_interface=INTERFACE,
                             exam_kind=exam_kind,time_pairs=a.time_pairs)
        for field,value in expected_values.items():
            if exam_spec[field]!=value:raise ValueError('预注册考试与命令不符:'+field)
        if a.operation_id!=exam_spec['exam_id']:raise ValueError('操作ID与预注册考试ID不符')
        if Path(exam_spec['manifest_path'])!=a.out.with_suffix('.manifest.json'):raise ValueError('manifest路径必须绑定考试输出')
        if exam_spec['source_sha256']!=source_hashes():raise ValueError('预注册源码已变化')
        if hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()!=exam_spec['checkpoint_sha256']:raise ValueError('预注册存档哈希不符')
    cfg.scene.num_envs=a.num_envs;cfg.seed=a.seed;cfg.pipeline_lesson=a.lesson;cfg.evaluation=not a.replay
    cfg.pipeline_replay=a.replay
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
            if a.time_pairs:
                specs=time_response_fixture(spec.distance[1] or .1,a.num_envs)
                cfg.initial_pose_scale=0.;cfg.initial_yaw_range=0.
                env._reset_idx(torch.arange(env.num_envs,device=env.device))
            else:
                specs=fixture(spec.distance[1] or .1,a.num_envs,spec.heights,spec.azimuth,spec.speeds)
                if a.paired:
                    for i,item in enumerate(specs):
                        item.update(start=[-3.35,.45],target=[-3.35,.45],pure_hold=False,serve=False,
                                    height=1.,azimuth_deg=(-spec.azimuth,0.,spec.azimuth)[i%3],speed=(14.,24.)[(i//3)%2] if spec.legal_required else spec.speeds[(i//3)%2])
                    cfg.initial_pose_scale=0.;cfg.initial_yaw_range=0.
                    env._reset_idx(torch.arange(env.num_envs,device=env.device))
            if spec.hit_fraction>0:prepare_ball_manifest(env,specs)
            else:
                for item in specs:item['second_delta_v']=item['delta_v']
            env.install_exam(specs)
            obs=env.observation_manager.compute()
        manifest_sha256=None
        if bound_exam:
            manifest=freeze_initial_manifest(env,specs,exam_spec)
            manifest_path=Path(exam_spec['manifest_path'])
            atomic_json(manifest_path,manifest)
            manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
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
            if a.replay:
                checks['s1_mixed_reset_and_command_distribution']=mixed_replay_check(env)
                replay=env.pipeline_replay_report()
                assert sum(replay['environment_steps'].values())==env.control_steps_executed*env.num_envs
                checks['s1_replay_environment_step_accounting']=True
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
                        planned=spec['direction']
                        if int(r['command_index'])==2 and planned>=0:planned=(planned+4)%8
                        r['planned_direction']=planned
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
                    commands.append(dict(id=i,success=False,category=spec['category'],direction=direction,planned_direction=direction,band=spec['band'],cross=f"{direction}:{spec['band']}:{spec['category']}",height_band=int((spec['height']-.7)/.4),impulse_band=int((spec['speed']-5)/3),azimuth_deg=spec['azimuth_deg'],requested_speed=spec['speed'],unissued=True))
                    counts[i]+=1
        guard.check();checks['finite_and_engine_clean']=True
        metrics,groups=summarize(rows,commands)
        report=dict(runtime_passed=all(checks.values()),checks=checks,metrics=metrics,groups=groups,rows=rows,commands=commands,manifest=specs,
            functional_only=a.functional or a.spawn_clearance,diagnostic_only=a.diagnostic,video_only=bool(a.video),zero_action=policy is None,
            exam_id=exam_spec.get('exam_id') if exam_spec else None,operation_id=a.operation_id,manifest_sha256=manifest_sha256,
            checkpoint=str(a.checkpoint) if a.checkpoint else None,
            checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() if a.checkpoint else None,
            seed=a.seed,lesson=a.lesson,hold_s=a.hold,noise=a.noise,physics=physics,policy_interface=INTERFACE,
            exam_kind=exam_kind,time_pairs=a.time_pairs,
            elapsed_s=time.monotonic()-started,source_sha256=source_hashes(),runtime_provenance=runtime,paired=a.paired,environment_steps=(env.control_steps_executed+(16 if a.spawn_clearance else 0))*env.num_envs,
            packet_updates=env.packet_updates,packet_drops=env.packet_drops,
            parameter_count_actor=sum(p.numel() for p in policy.actor.parameters()) if policy else 0)
        if a.paired:report['command_response']=response_slopes(commands,require_magnitude=env.pipeline_spec.magnitude_required)
        if a.time_pairs:report['time_response']=time_response(commands)
        if not formal:
            report['curriculum_passed']=False;report['gate_reasons']=['功能预检、录像或外推诊断不参与课程晋级']
        else:
            expected=dict(exam_spec,manifest_sha256=manifest_sha256)
            report['curriculum_passed'],report['gate_reasons']=passes(report,a.lesson,expected)
        if a.video:
            import imageio.v2 as imageio
            a.video.parent.mkdir(parents=True,exist_ok=True)
            if not frames:raise RuntimeError('渲染没有生成帧')
            imageio.mimwrite(str(a.video),frames,fps=25,macro_block_size=None)
            report['video']=str(a.video);report['video_frames']=len(frames)
        atomic_json(a.out,report);print(metrics,flush=True)
    finally:env.close()

def mixed_replay_check(env):
    """真实reset中观察S0a/S0b/S1a，并检查各自初始化与指令语义。"""
    if env.cfg.pipeline_lesson!=2 or not env.cfg.pipeline_replay:
        raise RuntimeError('S1混合预检必须显式使用lesson2+replay')
    ids=torch.arange(env.num_envs,device=env.device)
    observed=set()
    for _ in range(64):
        before=sum(env.pipeline_replay_report()['reset_counts'].values())
        env._reset_idx(ids)
        after=sum(env.pipeline_replay_report()['reset_counts'].values())
        assert after-before==env.num_envs
        sampled=env.sampled_lesson
        observed.update(sampled.detach().cpu().tolist())
        for lesson in (0,1):
            selected=(sampled==lesson).nonzero().flatten()
            if len(selected):
                assert (env.planned_commands[selected]==0).all()
                assert torch.isinf(env.next_command_time[selected]).all()
        moving=(sampled==2).nonzero().flatten()
        if len(moving):
            assert (env.planned_commands[moving]==2).all()
            assert torch.isfinite(env.next_command_time[moving]).all()
        default=(sampled==0).nonzero().flatten()
        if len(default):
            torch.testing.assert_close(env.robot.data.joint_pos[default],
                                       env.robot.data.default_joint_pos[default],rtol=0,atol=0)
            expected=torch.zeros((len(default),4),device=env.device);expected[:,0]=1
            torch.testing.assert_close(env.robot.data.root_quat_w[default],expected,rtol=0,atol=0)
        if observed=={0,1,2}:break
    if observed!={0,1,2}:
        raise RuntimeError(f'64轮真实reset未覆盖全部S1混合课别: {sorted(observed)}')
    moving=(env.sampled_lesson==2).nonzero().flatten()
    if not len(moving):
        env._reset_idx(ids);moving=(env.sampled_lesson==2).nonzero().flatten()
    if not len(moving):raise RuntimeError('混合预检缺少S1a移动样本')
    env.next_command_time[moving]=env.clock[moving]
    env._reveal_commands()
    distance=env.initial_distance[moving]
    assert (distance>=.1-1e-5).all() and (distance<=.5+1e-5).all()
    holding=(env.sampled_lesson<2).nonzero().flatten()
    if len(holding):assert (env.issued_commands[holding]==0).all()
    return True


def freeze_initial_manifest(env,specs,exam_spec):
    """在任何策略动作前冻结实际出生状态；S0a/S0b也不能只记录一个seed。"""
    positions=(env.robot.data.root_pos_w-env.scene.env_origins).detach().cpu()
    quaternions=env.robot.data.root_quat_w.detach().cpu()
    joints=env.robot.data.joint_pos.detach().cpu()
    durations=(env.window_end-env.clock).detach().cpu()
    targets=env.stand_target.detach().cpu()
    cells=env.start_cell.detach().cpu()
    rows=[]
    for i in range(env.num_envs):
        row=dict(id=i,start=positions[i,:2].tolist(),root_quat_wxyz=quaternions[i].tolist(),
                 joint_pos=joints[i].tolist(),stand_target=targets[i].tolist(),start_cell=int(cells[i]),
                 initial_pose_scale=float(env.cfg.initial_pose_scale),initial_yaw_range=float(env.cfg.initial_yaw_range))
        row.update(manifest_window(durations[i]))
        if specs is not None:row['preregistered_task']=specs[i]
        rows.append(row)
    return dict(exam_id=exam_spec['exam_id'],lesson=exam_spec['lesson'],seed=exam_spec['seed'],
                hold_s=exam_spec['hold_s'],checkpoint=exam_spec['checkpoint'],
                checkpoint_sha256=exam_spec['checkpoint_sha256'],rows=rows)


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
        atomic_json(a.out,dict(error=repr(e),functional_only=a.functional,runtime_passed=False,curriculum_passed=False,checks={}))
        raise
    finally:app.close()
