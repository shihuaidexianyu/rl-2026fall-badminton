"""恢复课reset事件；父actor/critic函数原样使用。"""
import torch
from . import ground_command_terms as base
from .pipeline_spec import points


def reset_standing(env, env_ids):
    lessons = env.recovery_lesson[env_ids]
    pose = torch.where(lessons == 0, 0., 1.)
    yaw = torch.where(lessons == 0, 0., torch.pi)
    base.reset_standing(env, env_ids, pose_scale=pose, yaw_range=yaw)
    robot = env.scene['robot_0']
    state = robot.data.root_state_w[env_ids].clone()
    p, _ = points(len(env_ids), env.device, env.cfg.evaluation)
    state[:, :2] = p+env.scene.env_origins[env_ids, :2]
    robot.write_root_state_to_sim(state, env_ids=env_ids)
