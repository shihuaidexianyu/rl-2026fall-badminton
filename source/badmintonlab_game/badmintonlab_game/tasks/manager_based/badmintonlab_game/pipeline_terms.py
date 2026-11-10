"""v4训练和player_cfg共用206/238维接口，连续时间特征均有界。"""
import torch
from . import ground_command_terms as base
from .ground_command_interface import observation_affine
from .pipeline_spec import INTERFACE as INTERFACE, LESSONS, points  # pipeline_cfg通过terms.INTERFACE引用。


def reset_standing(env,env_ids):
    if getattr(env.cfg,'pipeline_replay',False) or getattr(env.cfg,'pipeline_adaptive_curriculum',False):
        sampled=env.sampled_lesson[env_ids].detach().cpu().tolist()
        pose=torch.tensor([LESSONS[index].pose for index in sampled],device=env.device)
        yaw=torch.tensor([LESSONS[index].yaw for index in sampled],device=env.device)
        base.reset_standing(env,env_ids,pose_scale=pose,yaw_range=yaw)
    else:
        base.reset_standing(env,env_ids)
    robot=env.scene['robot_0']
    state=robot.data.root_state_w[env_ids].clone()
    p,_=points(len(env_ids),env.device,getattr(env.cfg,'evaluation',False))
    state[:,:2]=p+env.scene.env_origins[env_ids,:2]
    robot.write_root_state_to_sim(state,env_ids=env_ids)


def actor_observation(env,asset_cfg=None,side=0):
    provider=getattr(env,'pipeline_provider',None)
    if provider is not None: return provider.actor_observation(env,asset_cfg,side)
    if not hasattr(env,'pipeline_spec'):
        raise RuntimeError('v4策略需要pipeline_provider；禁止无上层指令时静默输出全零观测')
    if not getattr(env,'_pipeline_ready',False): return torch.zeros(env.num_envs,206,device=env.device)
    if side != 0: raise RuntimeError('比赛侧1必须通过pipeline_provider执行180度规范坐标转换')
    share = getattr(env, '_pipeline_observation_scope', False) and asset_cfg is None
    if share and env._pipeline_actor_cache is not None:
        return env._pipeline_actor_cache
    raw=base.actor_raw(env,asset_cfg,0)
    no_ball=~env.require_hit|env.holding
    for start, end in ((5,11),(181,183),(194,197),(198,202)):
        raw[:,start:end]=torch.where(no_ball[:,None],0.,raw[:,start:end])
    raw[:,197]=torch.where(env.holding,0.,raw[:,197]).clamp(-20,120)
    if not hasattr(env,'_pipeline_observation_affine'):
        env._pipeline_observation_affine=observation_affine(env.device)
    scale,bias=env._pipeline_observation_affine
    # 包年龄只属于活动指令；保持不透露年龄和截断长度。
    age=torch.where(env.holding,0.,env.clock-env.frontend.packet_time).clamp(0,1)
    extra=torch.stack((env.holding.float(),(env.serve&~env.holding).float(),age,
                       (env.frontend.task_id>=0).float()),-1)
    result=torch.cat((raw*scale+bias,extra),-1)
    if share:
        env._pipeline_actor_cache=result
    return result


def compute_observations(env, update_history=True):
    """只在本次manager.compute内复用；末观测bootstrap与reset后计算绝不共用。"""
    env._pipeline_observation_scope=True
    env._pipeline_actor_cache=None
    try:
        return env.observation_manager.compute(update_history=update_history)
    finally:
        env._pipeline_observation_scope=False
        env._pipeline_actor_cache=None


def critic_observation(env):
    a=actor_observation(env)
    if not getattr(env,'_pipeline_ready',False): return torch.cat((a,torch.zeros(env.num_envs,32,device=env.device)),-1)
    root=env.robot.data.root_pos_w-env.scene.env_origins
    feet=(env.scene.sensors['feet_contact'].data.net_forces_w.norm(dim=-1)>3).float()
    target=torch.cat(((env.stand_target-root[:,:2])/8.5,(env.strike_target-root)/8.5,
                     env.target_delta_v/20,torch.where(env.holding,0.,env.deadline-env.clock)[:,None]/120),-1)
    state=torch.stack((root[:,2]/2,env.released.float(),env.hit_seen.float(),
                       env.stable_time.clamp(0,.3)/.3,env.contact_count.clamp(0,2)/2,
                       env.hold_good_steps/env.hold_total_steps.clamp_min(1),
                       env.ready_seen.float(),env.command_scored.float(),env.serve.float(),
                       env.rule_resolved.float(),env.legal_return.float(),
                       env.initial_distance/8.5,env.budget_category/2,
                       env.angle_error/180,env.magnitude_error.clamp(0,2)/2,
                       env.time_error.clamp(0,2)/2,env.hit_position_error.clamp(0,2)/2,
                       env.packet_noise[:,0]/.05,env.packet_noise[:,1]/.04,
                       env.packet_noise[:,2]/.1,env.double_fault.float()),-1)
    extra=torch.cat((target,feet,state),-1).clamp(-2,2)
    if extra.shape[-1]!=32: raise RuntimeError(f'Critic字段维数{extra.shape}')
    return torch.cat((a,extra),-1)


def timeout(env): return (env.clock>=env.window_end-1e-6)|(env.episode_length_buf>=env.max_episode_length)
