"""S0c真实功能预检、冻结试次考试、成本与录像；不以诊断替代课程通过。"""
import time
PROCESS_STARTED = time.monotonic()
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--mode', choices=('functional', 'compat', 'compat_parent', 'freeze', 'baseline', 'exam', 'video', 'rewards', 'contact'), required=True)
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--num_envs', type=int, default=192)
p.add_argument('--window', type=int, choices=(20, 120), default=20)
p.add_argument('--seed', type=int, default=71311)
p.add_argument('--operation_id', required=True)
p.add_argument('--manifest', type=Path)
p.add_argument('--parent_snapshot', type=Path)
p.add_argument('--no_push', action='store_true')
p.add_argument('--strict_hold', action='store_true')
p.add_argument('--video', type=Path)
p.add_argument('--fixture_indices', default='0')
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
if a.mode == 'video':a.enable_cameras = True
from recovery_metrics import ResourceProbe, reward_summary, assert_paired_recovery, RewardValidationError
probe = ResourceProbe([a.out, a.video] if a.video else [a.out], started_at=PROCESS_STARTED)
if a.mode == 'compat':
    # AppLauncher必须在父子进程间串行创建；同一App关闭/重建SimulationContext会卡住。
    import subprocess
    import sys
    parent_out=a.out.with_suffix('.parent.json')
    a.parent_snapshot=a.out.with_suffix('.parent.pt')
    subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--headless',
        '--mode','compat_parent','--out',str(parent_out),'--parent_snapshot',str(a.parent_snapshot),
        '--checkpoint',str(a.checkpoint),'--num_envs',str(a.num_envs),'--seed',str(a.seed),
        '--window',str(a.window),'--operation_id',a.operation_id+':parent'],check=True)
app = AppLauncher(a)

import copy
import hashlib
import json
import time
import numpy as np
import torch
import carb.settings
from tensordict import TensorDict
from isaaclab.managers import ObservationManager
from badmintonlab_game.tasks.manager_based.badmintonlab_game.recovery_cfg import RecoveryCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.recovery_env import RecoveryEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.recovery_spec import (
    fixture, digest, summarize, validate_manifest, frozen_reference_indices,
)
from badmintonlab_game.tasks.manager_based.badmintonlab_game.recovery_state import WAIT, RECOVER
from badmintonlab_game.tasks.manager_based.badmintonlab_game.pipeline_cfg import PipelineCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.pipeline_env import PipelineEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game import pipeline_terms, player_cfg, ground_command_terms
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_policy import PipelineActorCritic
from ground_command_run import atomic_json, physics_signature, source_hashes, runtime_provenance, EngineLogGuard

ROOT = Path(__file__).resolve().parents[2]


def tensor_digest(tensors):
    h = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def policy_for(obs, env):
    saved = torch.load(a.checkpoint, map_location=env.device, weights_only=False)
    policy = PipelineActorCritic(TensorDict(obs, [env.num_envs]), {'policy': ['policy'], 'critic': ['critic']}, 23,
        actor_hidden_dims=[512, 512, 256, 128], critic_hidden_dims=[1024, 512, 256],
        actor_obs_normalization=True, critic_obs_normalization=True, noise_std_type='log').to(env.device).eval()
    policy.load_state_dict(saved['model_state_dict'])
    return policy


def schema(env, policy):
    groups = [
        (0,2,'forward','unit','court'),(2,5,'root_position','m','court'),(5,8,'ball_relative','m','body'),
        (8,11,'ball_relative_velocity','m/s','body'),(11,14,'root_linear_velocity','m/s','body'),
        (14,17,'root_angular_velocity','rad/s','body'),(17,20,'projected_gravity','unit','body'),
        (20,89,'joint_position_history_0_1_5','rad','joint'),(89,112,'joint_velocity','rad/s','joint'),
        (112,181,'action_history_0_1_5','action','joint'),(181,183,'contact_flags','bool','none'),
        (183,186,'sweet_position','m','heading'),(186,189,'sweet_velocity','m/s','heading'),
        (189,192,'racket_normal','unit','heading'),(192,194,'stand_direction','unit','heading'),
        (194,197,'preview_direction','unit','heading'),(197,198,'remaining_time','s','none'),
        (198,201,'impulse_direction','unit','heading'),(201,202,'require_hit','bool','none'),
        (202,203,'holding','bool','none'),(203,204,'serve_active','bool','none'),
        (204,205,'packet_age','s','none'),(205,206,'task_valid','bool','none')]
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_interface import observation_affine
    scale,bias = observation_affine(env.device)
    masked = set(range(5,11))|set(range(181,183))|set(range(194,202))
    channels = []
    for start,end,name,unit,frame in groups:
        for i in range(start,end):
            channels.append(dict(index=i,name=f'{name}[{i-start}]',unit=unit,frame=frame,
                scale=float(scale[i]) if i<202 else 1.,bias=float(bias[i]) if i<202 else 0.,
                mask='S0b_no_hit_hold_zero_raw' if i in masked else 'none',
                normalization_mean=float(policy.actor_obs_normalizer._mean[0,i]),
                normalization_std=float(policy.actor_obs_normalizer._std[0,i]),eps=.01))
    critic_fields = ['stand_dx','stand_dy','strike_dx','strike_dy','strike_dz',
        'target_delta_vx','target_delta_vy','target_delta_vz','remaining_time','left_foot','right_foot',
        'root_height','released','hit_seen','stable_time','contact_count','hold_good_fraction',
        'ready','command_scored','serve','rule_resolved','legal_return','initial_distance','budget_category',
        'angle_error','magnitude_error','time_error','hit_position_error','noise_x','noise_y','noise_t','double_fault']
    units=['m']*5+['m/s']*3+['s']+['bool']*2+['m','bool','bool','s','count','ratio',
        'bool','bool','bool','bool','bool','m','category','deg','ratio','s','m','m','m','s','bool']
    transforms=['/8.5']*5+['/20']*3+['hold_zero_else_/120']+['identity']*2+[
        '/2','identity','identity','clip_0_.3_div_.3','clip_0_2_div_2','good_steps/max(total_steps,1)',
        'identity','identity','identity','identity','identity','/8.5','/2','/180',
        'clip_0_2_div_2','clip_0_2_div_2','clip_0_2_div_2','/.05','/.04','/.1','identity']
    assert len(units)==len(transforms)==32
    critic_prefix=copy.deepcopy(channels)
    for i,channel in enumerate(critic_prefix):
        channel['normalization_mean']=float(policy.critic_obs_normalizer._mean[0,i])
        channel['normalization_std']=float(policy.critic_obs_normalizer._std[0,i])
    extra=[dict(index=i+206,name=name,unit=units[i],frame='court' if i<8 else 'none',
        source='pipeline_terms.critic_observation:'+name,transform=transforms[i]+';final_clip_-2_2',
        mask='zero_when_holding' if i==8 else 'parent_S0b_no_hit_value',
        normalization_mean=float(policy.critic_obs_normalizer._mean[0,i+206]),
        normalization_std=float(policy.critic_obs_normalizer._std[0,i+206]),eps=.01)
        for i,name in enumerate(critic_fields)]
    result=dict(actor=channels,critic=critic_prefix+extra,critic_extra=extra,
        joint_order=env.robot.joint_names,history_indices=[0,1,5],
        source_functions=dict(actor='pipeline_terms.actor_observation',critic='pipeline_terms.critic_observation'),
        normalization_sha256=tensor_digest({k:v for k,v in policy.state_dict().items() if 'obs_normalizer' in k}))
    result['sha256']=digest(result)
    return result


def export_parent_compatibility():
    from recovery_parent_contract import parent_functions
    parent_functions_map,parent_hashes=parent_functions()
    cfg=PipelineCfg();cfg.scene.num_envs=a.num_envs;cfg.pipeline_lesson=1;cfg.evaluation=True;cfg.seed=a.seed
    cfg.events.reset_standing.func=parent_functions_map['reset_standing']
    cfg.observations.policy.observation.func=parent_functions_map['actor_observation']
    cfg.observations.critic.observation.func=parent_functions_map['critic_observation']
    parent=PipelineEnv(cfg)
    try:
        parent.reset();parent.sim.forward();parent.scene.update(dt=.001)
        obs=parent.observation_manager.compute()
        policy=policy_for(obs,parent)
        expected={k:v.clone().cpu() for k,v in obs.items()}
        tensors={k:v.clone().cpu() for k,v in vars(parent).items() if isinstance(v,torch.Tensor) and not k.startswith('_')}
        front={k:v.clone().cpu() for k,v in vars(parent.frontend).items() if isinstance(v,torch.Tensor)}
        state=parent.robot.data.root_state_w.clone().cpu()
        # 保存场地相对根状态，两个SimulationContext可能采用不同场地原点。
        state[:,:3]-=parent.scene.env_origins.cpu()
        q=parent.robot.data.joint_pos.clone().cpu();dq=parent.robot.data.joint_vel.clone().cpu()
        expected_raw=parent_functions_map['base'].actor_raw(parent).clone().cpu()
        expected_normalized=policy.actor_obs_normalizer(obs['policy']).clone().cpu()
        parent_schema=schema(parent,policy)
        EngineLogGuard(carb.settings.get_settings().get('/log/file')).check()
        snapshot=dict(expected=expected,tensors=tensors,front=front,state=state,q=q,dq=dq,
            expected_raw=expected_raw,expected_normalized=expected_normalized,parent_schema=parent_schema,
            checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
            parent_source_sha256=parent_hashes,seed=a.seed,num_envs=a.num_envs)
        if not a.parent_snapshot:raise ValueError('父兼容诊断必须提供独立快照路径')
        a.parent_snapshot.parent.mkdir(parents=True,exist_ok=True)
        torch.save(snapshot,a.parent_snapshot)
        return dict(runtime_passed=True,checks={'parent_snapshot_exported':True},schema=parent_schema,
            parent_snapshot=str(a.parent_snapshot),parent_snapshot_sha256=hashlib.sha256(a.parent_snapshot.read_bytes()).hexdigest(),
            parent_source_sha256=parent_hashes,environment_steps=0,physics=physics_signature(parent),curriculum_passed=False)
    finally:parent.close()


def compatibility():
    from recovery_parent_contract import parent_functions
    _,parent_hashes=parent_functions()
    parent_out=a.out.with_suffix('.parent.json')
    parent_report=json.loads(parent_out.read_text())
    if (parent_report.get('operation_id')!=a.operation_id+':parent' or not parent_report.get('runtime_passed')
        or parent_report.get('source_sha256')!=source_hashes()
        or parent_report.get('parent_snapshot_sha256')!=hashlib.sha256(a.parent_snapshot.read_bytes()).hexdigest()):
        raise RuntimeError('独立父兼容证据身份/源码/快照哈希不符')
    snapshot=torch.load(a.parent_snapshot,map_location='cpu',weights_only=False)
    if (snapshot['checkpoint_sha256']!=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
        or snapshot['parent_source_sha256']!=parent_hashes or snapshot['seed']!=a.seed or snapshot['num_envs']!=a.num_envs):
        raise RuntimeError('独立父兼容快照不匹配')
    expected,tensors,front=(snapshot[name] for name in ('expected','tensors','front'))
    state,q,dq=(snapshot[name] for name in ('state','q','dq'))
    expected_raw,expected_normalized,parent_schema=(snapshot[name] for name in ('expected_raw','expected_normalized','parent_schema'))
    cfg=RecoveryCfg();cfg.scene.num_envs=a.num_envs;cfg.seed=a.seed;cfg.recovery_replay=False;cfg.evaluation=True
    env=RecoveryEnv(cfg)
    try:
        env.reset()
        ids=torch.arange(env.num_envs,device=env.device)
        state=state.to(env.device);state[:,:3]+=env.scene.env_origins
        env.robot.write_joint_state_to_sim(q.to(env.device),dq.to(env.device),env_ids=ids)
        env.robot.write_root_state_to_sim(state,env_ids=ids)
        for name,value in tensors.items():
            target=getattr(env,name,None)
            if isinstance(target,torch.Tensor) and target.shape==value.shape:target.copy_(value.to(env.device))
        for name,value in front.items():getattr(env.frontend,name).copy_(value.to(env.device))
        env.sim.forward();env.scene.update(dt=.001)
        obs=env.observation_manager.compute()
        policy=policy_for(obs,env)
        checks={}
        for name,value in expected.items():
            torch.testing.assert_close(obs[name].cpu(),value,atol=2e-5,rtol=1e-5)
            checks[f'{name}_channels']=True
        torch.testing.assert_close(ground_command_terms.actor_raw(env).cpu(),expected_raw,atol=2e-5,rtol=1e-5)
        torch.testing.assert_close(policy.actor_obs_normalizer(obs['policy']).cpu(),expected_normalized,atol=2e-5,rtol=1e-5)
        torch.testing.assert_close(ObservationManager({'policy':player_cfg.PipelineObsCfg()},env).compute()['policy'],obs['policy'])
        new_schema=schema(env,policy);assert new_schema==parent_schema
        guard=EngineLogGuard(carb.settings.get_settings().get('/log/file'));guard.check()
        return dict(runtime_passed=True,checks=checks,schema=new_schema,parent_source_sha256=parent_hashes,
                    parent_report_sha256=hashlib.sha256(parent_out.read_bytes()).hexdigest(),
                    parent_snapshot_sha256=hashlib.sha256(a.parent_snapshot.read_bytes()).hexdigest(),environment_steps=0,
                    physics=physics_signature(env),curriculum_passed=False)
    finally:env.close()


def clone_initial(env, sources, targets):
    """物理成对诊断：场地相对状态、历史及执行器延迟均相同。"""
    sources=torch.as_tensor(sources,device=env.device);targets=torch.as_tensor(targets,device=env.device)
    local=env.robot.data.root_state_w[sources].clone();local[:,:3]-=env.scene.env_origins[sources]
    state=local.clone();state[:,:3]+=env.scene.env_origins[targets]
    env.robot.reset(targets)
    env.robot.write_root_state_to_sim(state,env_ids=targets)
    env.robot.write_joint_state_to_sim(env.robot.data.joint_pos[sources].clone(),env.robot.data.joint_vel[sources].clone(),env_ids=targets)
    for name in ('stand_target','z_reset','z_pre_push','clock','physics_ticks'):
        getattr(env,name)[targets]=getattr(env,name)[sources].clone()
    for name in ('q_history','a_history'):
        getattr(env,name)[:,targets]=getattr(env,name)[:,sources].clone()
    for actuator in env.robot.actuators.values():
        lag=actuator.positions_delay_buffer.time_lags[sources].clone()
        for attr in ('positions_delay_buffer','velocities_delay_buffer','efforts_delay_buffer'):
            buffer=getattr(actuator,attr);buffer.set_time_lag(lag,targets);buffer.reset(targets)
    env._send(targets,holding=True)
    env.sim.forward();env.scene.update(dt=.001)
    actual=env.robot.data.root_state_w[targets].clone();actual[:,:3]-=env.scene.env_origins[targets]
    torch.testing.assert_close(actual,local,atol=2e-5,rtol=0)
    torch.testing.assert_close(env.robot.data.joint_pos[targets],env.robot.data.joint_pos[sources],atol=1e-6,rtol=0)
    for act in env.robot.actuators.values():
        assert torch.equal(act.positions_delay_buffer.time_lags[targets],act.positions_delay_buffer.time_lags[sources])
    return dict(root_max_error=float((actual-local).abs().max()),joint_equal=True,delays_equal=True)


def functional(env, policy, obs, guard):
    checks={};api={};env.cfg.recovery_no_push=True
    # 先自然执行父策略：PRE连续稳定1秒才进入WAIT，绝不强设稳定计数。
    for step in range(500):
        obs,reward,*_=env.step(policy.act_inference(TensorDict(obs,[env.num_envs])))
        assert torch.isfinite(reward).all() and all(torch.isfinite(v).all() for v in obs.values())
        stable=env._strict_state()[0]
        eligible=((env.recovery_lesson==2)&(env.recovery.phase==WAIT)&stable).nonzero().flatten()
        if len(eligible):break
        if step%50==0:guard.check()
    if not len(eligible):raise RuntimeError('父safe在10秒内没有自然满足严格PRE稳定门槛；不能直接开恢复训练')
    checks['natural_pre_stable_gate']=True
    checks['mixed_reset_distribution']=bool((env.reset_counts>0).all())
    source=int(eligible[0]);api['natural_gate_control_step']=step+1
    api['clone']=clone_initial(env,[source]*4,[0,1,2,3])
    ids=torch.arange(4,device=env.device)
    env.recovery_lesson[ids]=2
    for value in vars(env.recovery).values():
        if isinstance(value,torch.Tensor):value[ids]=value[source].clone()
    # 此处仅为API成对诊断缩短WAIT，已经单独证明自然门控；不作正式考题。
    env.recovery.phase[ids]=WAIT;env.recovery.due_tick[ids]=env.recovery.tick[ids]+1
    env.request_kind[ids]=torch.tensor([0,0,1,1],device=env.device)
    env.request_amount[ids]=torch.tensor([.15,.15,.3,.3],device=env.device)
    env.request_theta[ids]=0
    env.diagnostic_push_scale=torch.zeros(env.num_envs,device=env.device)
    env.diagnostic_push_scale[[0,2]]=1
    env.cfg.recovery_no_push=False;env.cfg.recovery_wrench_audit=True
    env.wrench_audit.clear();before=env.applied_ticks.clone()
    obs=env.observation_manager.compute()
    for _ in range(2):
        actions=policy.act_inference(TensorDict(obs,[env.num_envs]));actions[1]=actions[0];actions[3]=actions[2]
        obs,*_=env.step(actions)
    delta=(env.post_velocity-env.pre_velocity)
    linear=float(delta[0,0]-delta[1,0]);angular=float(delta[2,4]-delta[3,4])
    if linear<=.001 or angular<=.001:raise RuntimeError(f'同状态无扰动对照未确认方向响应: linear={linear}, angular={angular}')
    assert (env.applied_ticks[ids]-before[ids]).tolist()==[20]*4
    assert len(env.wrench_audit)>=20
    for tick in env.wrench_audit:
        assert tick['body_id']==0 and tick['force_error']<.002 and tick['torque_error']<.002
        assert tick['other_force_max']==0 and tick['other_torque_max']==0
    api.update(extra_linear_velocity=linear,extra_angular_velocity=angular,wrench_ticks=env.wrench_audit.copy(),
        pre=env.pre_velocity[ids].tolist(),post=env.post_velocity[ids].tolist())
    checks['paired_linear_and_torque_response']=True;checks['actual_composer_20_tick_body_env_isolation']=True
    c=env.robot.instantaneous_wrench_composer
    assert not c.active and not c.composed_force_as_torch.any() and not c.composed_torque_as_torch.any()
    checks['pulse_cleared']=True
    # reset带有待施加外力的环境，确认真实composer以及事件/奖励状态清零。
    c.set_forces_and_torques(forces=torch.ones((1,1,3),device=env.device),body_ids=[0],env_ids=ids[:1],is_global=True)
    env._reset_idx(ids)
    assert not c.composed_force_as_torch[ids].any() and not c.composed_torque_as_torch[ids].any()
    assert not env.recovery.sent[ids].any() and not env.applied_ticks[ids].any()
    checks['reset_clears_real_wrench_and_event']=True
    env.cfg.recovery_wrench_audit=False;env.cfg.recovery_no_push=True;env.diagnostic_push_scale=None
    # 真状态阴性：施加水平根速度，使严格稳定判据转为false；不冒充恢复课程证据。
    state=env.robot.data.root_state_w[ids[:1]].clone();state[:,7]=1.
    env.robot.write_root_state_to_sim(state,env_ids=ids[:1]);env.sim.forward();env.scene.update(dt=.001)
    assert not bool(env._strict_state()[0][0]);checks['strict_state_negative_real_velocity']=True
    # 时间边界缩短仅用于诊断；失败判据读取实际物理状态，不伪造stable/fell输入。
    env.cfg.recovery_diagnostics=True
    env.recovery_rows.clear()
    env._reset_idx(ids[:2]);env.recovery_lesson[ids[:2]]=2
    env.recovery.phase[ids[:2]]=RECOVER;env.recovery.sent[ids[:2]]=True
    env.recovery.push_end[ids[:2]]=0;env.recovery.tick[ids[:2]]=149
    state=env.robot.data.root_state_w[ids[:2]].clone()
    state[0,7]=.3;state[1,0]+=.6
    env.robot.write_root_state_to_sim(state,env_ids=ids[:2]);env.sim.forward();env.scene.update(dt=.001)
    obs=env.observation_manager.compute()
    env.step(policy.act_inference(TensorDict(obs,[env.num_envs])))
    reasons={r['id']:r['reason'] for r in env.recovery_rows}
    if reasons.get(0)!=4 or reasons.get(1)!=5:raise RuntimeError(f'真实状态超时/漂移阴性路径未触发:{reasons}')
    checks['real_state_timeout_and_drift_paths']=True
    api['negative_control_reasons']=reasons
    guard.check()
    return checks,api



def select_fixture_manifest(manifest, mode, count, video_indices=None):
    """纯选择逻辑：192只读冻结成员，video保留完整考题row id。"""
    validate_manifest(manifest)
    if manifest['events'] != 1:
        raise ValueError('运行选择仅开放S0c单事件')
    if type(count) is not int or not 1 <= count <= 960:
        raise ValueError('运行环境数非法')
    if mode in ('exam', 'freeze'):
        if count != 960:
            raise ValueError('完整考试/冻结必须960题')
        return copy.deepcopy(manifest)
    if mode == 'video':
        indices = video_indices
        if (not isinstance(indices, list) or len(indices) != count
            or any(type(i) is not int or not 0 <= i < 960 for i in indices)
            or len(set(indices)) != len(indices)):
            raise ValueError('video必须指定唯一有效的完整考题row id')
    elif mode == 'baseline':
        indices = reference_indices(manifest, count)
    else:
        raise ValueError('未开放的fixture选择模式')
    selected = copy.deepcopy(manifest)
    if indices == list(range(960)):
        return selected
    selected['rows'] = [dict(selected['rows'][i], source_fixture_id=i, env_id=j,
                            id=i if mode == 'video' else j)
                        for j, i in enumerate(indices)]
    selected['rows_sha256'] = digest(selected['rows'])
    selected['selection'] = dict(mode=mode, source_rows_sha256=manifest['rows_sha256'],
        source_reference_sha256=manifest['reference_subset']['sha256'],
        source_fixture_ids=list(indices))
    return selected


def bind_fixture_result_ids(captured, manifest, mode):
    """PhysX使用紧凑env id；报告另保留原始row id，video的id就是原始id。"""
    if manifest is None:
        return
    for env_id, row in captured.items():
        if type(env_id) is not int or not 0 <= env_id < len(manifest['rows']):
            raise ValueError('结果环境id越界')
        planned = manifest['rows'][env_id]
        source_id = planned.get('source_fixture_id', planned['id'])
        row['env_id'] = env_id
        row['source_fixture_id'] = source_id
        if mode == 'video':
            row['id'] = source_id


def frozen_manifest(env, policy):
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.recovery_spec import validate_manifest
    if a.mode=='exam' and (a.num_envs!=960 or not a.manifest or a.no_push):
        raise ValueError('正式考试必须960题、冻结manifest和真实扰动')
    manifest=json.loads(a.manifest.read_text()) if a.manifest else fixture(a.seed,a.window)
    validate_manifest(manifest)
    if manifest.get('rows_sha256')!=digest(manifest['rows']):raise ValueError('fixture哈希不符')
    if a.mode in ('exam','baseline','video') and (not a.manifest or any('initial_state' not in r for r in manifest['rows'])):
        raise ValueError('参考/考试/录像必须重放冻结的身体与延迟样本')
    video_indices = [int(v) for v in a.fixture_indices.split(',')] if a.mode == 'video' else None
    manifest = select_fixture_manifest(manifest, a.mode, a.num_envs, video_indices)
    if manifest['seed']!=a.seed or manifest['window_s']!=a.window:raise ValueError('manifest与运行命令不符')
    env.install_recovery_exam(manifest);manifest=copy.deepcopy(manifest)
    # 写入冻结初态后先刷新运动学；不执行physics step，不推进历史/指令/时钟。
    # 保存刷新前后原始观测以审计首动作是否曾可能读到旧的子连杆位姿。
    before_obs={key:value.clone() for key,value in env.observation_manager.compute().items()}
    before_racket=env.robot.data.body_state_w[:,env.sweet_id,:7].clone()
    unchanged={key:getattr(env,key).clone() for key in ('clock','physics_ticks','q_history','a_history')}
    control_steps=env.control_steps_executed
    physics_counter=env._sim_step_counter
    env.scene.write_data_to_sim();env.sim.forward();env.scene.update(dt=env.physics_dt)
    after_obs=env.observation_manager.compute()
    after_racket=env.robot.data.body_state_w[:,env.sweet_id,:7].clone()
    for key,value in unchanged.items():torch.testing.assert_close(getattr(env,key),value,atol=0,rtol=0)
    assert env.control_steps_executed==control_steps and env._sim_step_counter==physics_counter
    raw=a.out.with_suffix('.initialization.npz')
    arrays={**{f'before_{key}':value.cpu().numpy() for key,value in before_obs.items()},
        **{f'after_{key}':value.cpu().numpy() for key,value in after_obs.items()},
        'before_racket':before_racket.cpu().numpy(),'after_racket':after_racket.cpu().numpy()}
    assert all(np.isfinite(value).all() for value in arrays.values())
    np.savez_compressed(raw,**arrays)
    observation_changes={}
    for key,before in before_obs.items():
        difference=(after_obs[key]-before).abs()
        observation_changes[key]=dict(max_abs=float(difference.max()),
            changed_channels=(difference.amax(0)>1e-7).nonzero().flatten().cpu().tolist(),
            per_environment_max=difference.amax(-1).cpu().tolist())
    manifest['initialization_refresh']=dict(applied=True,physics_steps=0,
        clocks_counters_histories_unchanged=True,observation_changes=observation_changes,
        racket_pose_max_abs=float((after_racket-before_racket).abs().max()),
        raw_path=str(raw),raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
    local=env.robot.data.root_state_w.clone();local[:,:3]-=env.scene.env_origins
    delays={name:act.positions_delay_buffer.time_lags.cpu().tolist() for name,act in env.robot.actuators.items()}
    for i,row in enumerate(manifest['rows']):
        actual=dict(root_local=local[i].cpu().tolist(),joint_position=env.robot.data.joint_pos[i].cpu().tolist(),
            joint_velocity=env.robot.data.joint_vel[i].cpu().tolist(),actuator_delays={name:values[i] for name,values in delays.items()})
        if 'initial_state' in row:
            for key in ('root_local','joint_position','joint_velocity'):np.testing.assert_allclose(actual[key],row['initial_state'][key],atol=2e-5,rtol=0)
            if actual['actuator_delays']!=row['initial_state']['actuator_delays']:raise ValueError('实际延迟与冻结manifest不一致')
        else:row['initial_state']=actual
    manifest['rows_sha256']=digest(manifest['rows'])
    manifest.update(physics=physics_signature(env),schema=schema(env,policy),source_sha256=source_hashes(),
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest())
    manifest['sha256']=digest(manifest)
    atomic_json(a.out.with_suffix('.manifest.json'),manifest)
    return manifest


def reward_fixture(env):
    if env.num_envs!=192:raise ValueError('奖励诊断固定192环境：4时窗×24配对')
    sources=list(range(96));targets=list(range(96,192))
    pair_check=clone_initial(env,sources,targets)
    env.recovery_lesson[:]=2
    for field in ('wait_ticks','window_ticks','due_tick','phase','tick'):
        value=getattr(env.recovery,field);value[96:]=value[:96].clone()
    windows=torch.tensor([w*50 for w in (6,20,60,120) for _ in range(24)],device=env.device)
    env.recovery.window_ticks[:96]=windows;env.recovery.window_ticks[96:]=windows
    for name in ('request_kind','request_strength','request_theta','request_amount'):
        value=getattr(env,name);value[96:]=value[:96].clone()
    env.diagnostic_push_scale=torch.ones(192,device=env.device)
    env.diagnostic_push_scale[96:]=30. # 明确超课程的真实物理失败对照，不能进入正式分布。
    return pair_check


CAMERA=dict(resolution=[1280,720],eye=[-6.,-7.,3.5],lookat=[-3.3,0.,1.],env_index=0,
    fps=30,codec='h264',pixel_format='yuv420p',max_bitrate=8000000,max_duration_s=15.)


def main():
    torch.set_num_threads(4);probe.mark('startup')
    if a.strict_hold:
        from strict_hold_checks import run
        report=run(a, probe, ROOT, dict(policy_for=policy_for, schema=schema, frozen_manifest=frozen_manifest,
            clone_initial=clone_initial, CAMERA=CAMERA))
    elif a.mode=='compat':report=compatibility()
    elif a.mode=='compat_parent':report=export_parent_compatibility()
    else:
        cfg=RecoveryCfg();cfg.scene.num_envs=a.num_envs;cfg.seed=a.seed
        cfg.evaluation=a.mode not in ('functional','rewards');cfg.recovery_replay=a.mode=='functional'
        cfg.recovery_diagnostics=a.mode=='rewards'
        cfg.recovery_window_s=a.window;cfg.recovery_no_push=a.no_push
        cfg.episode_length_s=132. if a.mode in ('rewards','functional') else float(a.window+12)
        if a.mode=='video':cfg.viewer.resolution=tuple(CAMERA['resolution']);cfg.viewer.eye=tuple(CAMERA['eye']);cfg.viewer.lookat=tuple(CAMERA['lookat'])
        env=RecoveryEnv(cfg,render_mode='rgb_array' if a.mode=='video' else None)
        try:
            guard=EngineLogGuard(carb.settings.get_settings().get('/log/file'))
            obs,_=env.reset();policy=policy_for(obs,env)
            checks=dict(interface=obs['policy'].shape==(a.num_envs,206) and obs['critic'].shape==(a.num_envs,238))
            torch.testing.assert_close(ObservationManager({'policy':player_cfg.PipelineObsCfg()},env).compute()['policy'],obs['policy'])
            original=pipeline_terms.actor_observation(env).clone();original_critic=pipeline_terms.critic_observation(env).clone()
            env.recovery.due_tick+=1000;env.request_theta+=.3
            torch.testing.assert_close(pipeline_terms.actor_observation(env),original,rtol=0,atol=0)
            torch.testing.assert_close(pipeline_terms.critic_observation(env),original_critic,rtol=0,atol=0)
            env.recovery.due_tick-=1000;env.request_theta-=.3;checks['future_not_in_actor_or_critic']=True
            manifest=frozen_manifest(env,policy) if a.mode not in ('functional','rewards') else None
            pair_check=reward_fixture(env) if a.mode=='rewards' else None
            obs=env.observation_manager.compute();starts=env.trial_id.cpu().tolist()
            captured={};samples=[];frames=[];trace=[];next_frame=0
            probe.mark('construction')
            api={}
            if a.mode=='functional':
                with torch.inference_mode():extra,api=functional(env,policy,obs,guard)
                checks.update(extra)
            else:
                limit=0 if a.mode=='freeze' else (132*50 if a.mode=='rewards' else (a.window+12)*50)
                with torch.inference_mode():
                    for step in range(limit):
                        obs,reward,_,_,extras=env.step(policy.act_inference(TensorDict(obs,[env.num_envs])))
                        assert all(torch.isfinite(v).all() for v in (*obs.values(),reward))
                        if a.mode=='rewards':trace.append(extras['recovery_reward_trace'].numpy().copy())
                        for row in env.recovery_rows:
                            i=row['id']
                            if row['trial_id']==starts[i] and i not in captured:captured[i]=row
                        env.recovery_rows.clear();env.completed_rows.clear()
                        if step%50==0:
                            stable=env._strict_state()[0]
                            samples.append(dict(step=step,stable_fraction=float(stable.float().mean()),phase_counts=torch.bincount(env.recovery.phase,minlength=8).tolist(),reward_mean=float(reward.mean())))
                            guard.check()
                        if a.mode=='video':
                            t=(step+1)*.02
                            if next_frame/30<=t+1e-9:
                                image=env.render()
                                if image is None:raise RuntimeError('录像没有图像')
                                while next_frame/30<=t+1e-9:
                                    frames.append((next_frame/30,np.asarray(image).copy()));next_frame+=1
                            end_tick=int(env.recovery.recovered_tick[0])
                            pulse_end=int(env.recovery.push_end[0])
                            if captured or (end_tick>=0 and t>=end_tick*.02+5) or (pulse_end>=0 and t>=pulse_end*.02+10):break
                        elif len(captured)==env.num_envs:break
            guard.check();checks['finite_engine_clean']=True;probe.mark('simulation')
            bind_fixture_result_ids(captured, manifest, a.mode)
            report=dict(runtime_passed=all(checks.values()),checks=checks,rows=list(captured.values()),samples=samples,api=api,
                manifest_sha256=hashlib.sha256(a.out.with_suffix('.manifest.json').read_bytes()).hexdigest() if manifest else None,
                input_manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest() if a.manifest else None,
                initialization_refresh=manifest.get('initialization_refresh') if manifest else None,
                recovery_report=env.recovery_report(),physics=physics_signature(env),environment_steps=env.control_steps_executed*env.num_envs,
                schema=schema(env,policy),curriculum_passed=False)
            if a.mode=='exam':report['metrics']=summarize(report['rows'],manifest);report['curriculum_passed']=report['metrics']['curriculum_passed']
            if a.mode=='rewards':
                if len(captured)!=env.num_envs:raise RuntimeError('四窗奖励诊断首试次不完整')
                rows=report['rows']
                for row in rows:row.update(pair_id=row['id']%96,diagnostic_group='normal' if row['id']<96 else 'strong_force')
                values=np.stack(trace);names=extras['recovery_reward_names']
                raw=a.out.with_suffix('.rewards.npz');np.savez_compressed(raw,trace=values,names=names,starts=starts)
                report.update(reward_summary=reward_summary(values,names,starts,require_windows=True),
                    pair_initial_state_check=pair_check,reward_trace=str(raw),reward_trace_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                    reward_diagnostic='normal_vs_strong_force_outside_training_distribution')
                try:report['paired_recovery']=assert_paired_recovery(values,names,starts,rows,require_windows=True,require_pairs=True)
                except RewardValidationError as error:
                    report.update(runtime_passed=False,reward_validation_error=str(error),paired_recovery=error.report)

                probe.mark('reward_analysis_and_write')
            if a.mode=='video':
                if not a.video or not frames:raise RuntimeError('缺少视频输出')
                import imageio.v2 as imageio
                import subprocess
                # 已reset时以首试次冻结行取事件时刻，避免切到第二局。
                row=next(iter(captured.values()),None)
                pulse_end=row['push_end_tick'] if row else int(env.recovery.push_end[0])
                start=max(0,(pulse_end-1)*.02-2) if pulse_end>=0 else 0
                clip_end=min(start+15,frames[-1][0]+1/30)
                if pulse_end<0:clip_end=min(10.,clip_end)
                elif row and row['events'][0]['success']:
                    clip_end=min(clip_end,pulse_end*.02+row['events'][0]['recovery_time_s']+5)
                else:
                    recovered=int(env.recovery.recovered_tick[0])
                    if recovered>=0:clip_end=min(clip_end,recovered*.02+5)
                if row:clip_end=min(clip_end,row['elapsed_s'])
                frames=[(t,f) for t,f in frames if start<=t<clip_end]

                a.video.parent.mkdir(parents=True,exist_ok=True)
                temp=a.video.with_name(a.video.stem+'.partial.mp4')
                imageio.mimwrite(str(temp),[f for _,f in frames],fps=30,codec='libx264',macro_block_size=None,
                    output_params=['-pix_fmt','yuv420p','-maxrate','8M','-bufsize','16M','-an'])
                probe.mark('encoding')
                if temp.stat().st_size>32*1024**2:raise RuntimeError('单视频超过32MiB')
                result=subprocess.run(['ffprobe','-v','error','-show_streams','-of','json',str(temp)],capture_output=True,text=True,check=True)
                stream=json.loads(result.stdout)['streams'][0]
                assert stream['codec_name']=='h264' and stream['pix_fmt']=='yuv420p' and (stream['width'],stream['height'])==(1280,720)
                assert float(stream['duration'])<=15.001
                subprocess.run(['ffmpeg','-v','error','-i',str(temp),'-f','null','-'],check=True,capture_output=True)
                temp.replace(a.video);probe.mark('video_validation_and_write')
                report.update(video=str(a.video),video_sha256=hashlib.sha256(a.video.read_bytes()).hexdigest(),video_frames=len(frames),
                    video_stream=stream,clip_start_s=start,clip_end_s=clip_end,camera=CAMERA,camera_sha256=digest(CAMERA),full_trial_success=None,diagnostic_only=True)
        finally:env.close()
    report.update(mode=a.mode,operation_id=a.operation_id,checkpoint=str(a.checkpoint),
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),seed=a.seed,window_s=a.window,
        source_sha256=source_hashes(),runtime_provenance=runtime_provenance(ROOT),
        functional_only=a.mode in ('functional','compat','compat_parent'),diagnostic_only=a.mode in ('baseline','video','rewards','freeze'),no_push=a.no_push)
    report['elapsed_s']=time.monotonic()-PROCESS_STARTED
    report['resource_cost']=probe.finish()
    atomic_json(a.out,report)
    print(json.dumps({k:v for k,v in report.items() if k in ('runtime_passed','metrics','elapsed_s','environment_steps')},ensure_ascii=False),flush=True)


def reference_indices(manifest,count):
    """严格读取fixture冻结marker；禁止旧manifest或前N题回退。"""
    return frozen_reference_indices(manifest, count)


try:
    main()
finally:
    app.app.close()
