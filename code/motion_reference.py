"""人工关节关键帧生成挥拍参考，再用自由身体仿真采集实际执行数据。

生成不启动 Isaac：python code/motion_reference.py --output /abs/reference.pt
仿真验收：python code/motion_reference.py --validate /abs/reference.pt --checkpoint /abs/model.pt --headless

参考文件是待验证的动作意图；只有仿真通过的轨迹才写入 accepted 数据集。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

JOINT_NAMES = (
    "AAHead_yaw", "Left_Shoulder_Pitch", "Right_Shoulder_Pitch", "Waist", "Head_pitch",
    "Left_Shoulder_Roll", "Right_Shoulder_Roll", "Left_Hip_Pitch", "Right_Hip_Pitch",
    "Left_Elbow_Pitch", "Right_Elbow_Pitch", "Left_Hip_Roll", "Right_Hip_Roll",
    "Left_Elbow_Yaw", "Right_Elbow_Yaw", "Left_Hip_Yaw", "Right_Hip_Yaw",
    "Left_Knee_Pitch", "Right_Knee_Pitch", "Left_Ankle_Pitch", "Right_Ankle_Pitch",
    "Left_Ankle_Roll", "Right_Ankle_Roll",
)
ARM_NAMES = ("Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw")
ROOT = Path(__file__).resolve().parents[1]


def default_pose():
    """与当前 T1 资产一致，生成文件还会由运行时仿真再次核对。"""
    result = torch.zeros(23)
    patterns = {
        ".*_Shoulder_Pitch": .2, "Left_Shoulder_Roll": -1.3, "Right_Shoulder_Roll": 1.3,
        "Left_Elbow_Yaw": -.5, "Right_Elbow_Yaw": .5, ".*_Hip_Pitch": -.2,
        ".*_Knee_Pitch": .4, ".*_Ankle_Pitch": -.2,
    }
    for pattern, value in patterns.items():
        for j, name in enumerate(JOINT_NAMES):
            if re.fullmatch(pattern, name):
                result[j] = value
    return result


def axis_rotation(axis, angle):
    """批量 Rodrigues 旋转，保留对关节角的自动微分。"""
    x, y, z = axis.unbind()
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    return (torch.eye(3, device=angle.device, dtype=angle.dtype)
            + angle.sin()[..., None, None] * skew
            + (1 - angle.cos())[..., None, None] * (skew @ skew))


class RacketKinematics:
    """从真实 URDF 读取 Trunk 到甜区的链和硬限位；不假定腰在手臂运动链中。"""

    def __init__(self, path=None):
        tree = ET.parse(path or ROOT / "robots/T1/T1_23dof.urdf").getroot()
        by_child = {j.find("child").get("link"): j for j in tree.findall("joint")}
        lower, upper = [], []
        for name in JOINT_NAMES:
            limit = tree.find(f"joint[@name='{name}']/limit")
            lower.append(float(limit.get("lower")))
            upper.append(float(limit.get("upper")))
        self.lower, self.upper = torch.tensor(lower), torch.tensor(upper)
        chain, link = [], "racket_sweet_spot"
        while link != "Trunk":
            joint = by_child[link]
            origin = joint.find("origin")
            xyz = torch.tensor([float(v) for v in origin.get("xyz", "0 0 0").split()])
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
            rotation = torch.eye(3)
            for axis, angle in zip(torch.eye(3).flip(0), reversed(rpy), strict=True):
                rotation = rotation @ axis_rotation(axis, torch.tensor(angle))
            index = JOINT_NAMES.index(joint.get("name")) if joint.get("type") == "revolute" else -1
            axis_node = joint.find("axis")
            axis = torch.tensor([float(v) for v in axis_node.get("xyz").split()]) if index >= 0 else torch.zeros(3)
            chain.append((xyz, rotation, axis, index))
            link = joint.find("parent").get("link")
        self.chain = list(reversed(chain))

    def forward(self, q):
        rotation = torch.eye(3, device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 3, 3)
        position = torch.zeros(*q.shape[:-1], 3, device=q.device, dtype=q.dtype)
        for xyz, origin_rotation, axis, index in self.chain:
            position = position + (rotation @ xyz.to(q)[..., None]).squeeze(-1)
            rotation = rotation @ origin_rotation.to(q)
            if index >= 0:
                rotation = rotation @ axis_rotation(axis.to(q), q[..., index])
        return position, rotation[..., :, 0]

def hermite(times, knots, values, velocities):
    """关键帧位置与速度的分段三次 Hermite；返回 q 和 dq，时间以秒计。"""
    if (knots.ndim != 1 or len(knots) < 2 or not torch.all(knots[1:] > knots[:-1])
            or values.shape != velocities.shape or len(values) != len(knots)):
        raise ValueError("关键帧时刻必须递增，位置和速度形状必须一致")
    index = torch.searchsorted(knots, times, right=True).sub(1).clamp(0, len(knots) - 2)
    duration = knots[index + 1] - knots[index]
    s = ((times - knots[index]) / duration).clamp(0, 1)
    p0, p1, v0, v1 = values[index], values[index + 1], velocities[index], velocities[index + 1]
    h = duration[:, None]
    t = s[:, None]
    q = (2*t**3 - 3*t**2 + 1)*p0 + (t**3 - 2*t**2 + t)*h*v0
    q += (-2*t**3 + 3*t**2)*p1 + (t**3 - t**2)*h*v1
    dq = (6*t**2 - 6*t)/h*p0 + (3*t**2 - 4*t + 1)*v0
    dq += (-6*t**2 + 6*t)/h*p1 + (3*t**2 - 2*t)*v1
    return q, dq


def track_pose(model, q_reference, target_position, target_normal, iterations=5):
    """有限差分DLS，按实际根姿态修正关节参考；目标仍是同一世界空间轨迹。"""
    arm = torch.tensor([JOINT_NAMES.index(name) for name in ARM_NAMES], device=q_reference.device)
    q = q_reference.clone()
    lower, upper = model.lower.to(q)[arm], model.upper.to(q)[arm]
    for _ in range(iterations):
        samples = q[:, None].expand(-1, 5, -1).clone()
        samples[:, torch.arange(1, 5, device=q.device), arm] += .001
        p, n = model.forward(samples)
        pose = torch.cat((5*p, .35*n), -1)
        jac = ((pose[:, 1:]-pose[:, :1])/.001).transpose(-1, -2)
        error = torch.cat((5*(target_position-p[:, 0]), .35*(target_normal-n[:, 0])), -1)
        transpose = jac.transpose(-1, -2)
        lhs = transpose@jac + .003*torch.eye(4, device=q.device, dtype=q.dtype)
        delta = torch.linalg.solve(lhs, (transpose@error[..., None])).squeeze(-1)
        q[:, arm] += delta.clamp(-.2, .2)
        q[:, arm] = q[:, arm].clamp(q_reference[:, arm]-.9, q_reference[:, arm]+.9).clamp(lower, upper)
    return q


def dry_swing_acceptance(position_error, angle_error, normal_speed, desired_speed, recovered, fell):
    """入门无球动作联合筛选；不会将不动、摔倒或只满足一项的轨迹当作示范。"""
    finite = torch.isfinite(position_error) & torch.isfinite(angle_error) & torch.isfinite(normal_speed)
    return (finite & ~fell & recovered & (position_error <= .08) & (angle_error <= 20.)
            & ((normal_speed-desired_speed).abs() <= max(.2, .3*desired_speed)))


def make_reference(hit_time=1.2, normal_speed=.6, sample_dt=.02):
    """人工定义引拍、非零速度穿越、随挥和恢复；首版定位为无球入门数据。"""
    if hit_time < .5 or normal_speed <= 0 or sample_dt <= 0:
        raise ValueError("hit_time 至少 0.5 s，normal_speed 与 sample_dt 必须为正数")
    kin = RacketKinematics()
    q0 = default_pose()
    arm = torch.tensor([JOINT_NAMES.index(name) for name in ARM_NAMES])
    # 人工选定较默认姿态抬起、内收的击球构型；并不伪称已对准官方球点。
    q_hit = q0.clone()
    q_hit[arm] = torch.tensor((-.8, 1., -1., .6))
    position, normal = kin.forward(q_hit)
    # 选择朝前的面，利用真实雅可比把法向速度转换为关节速度。
    normal = normal * (1 if normal[0] >= 0 else -1)
    jac = torch.autograd.functional.jacobian(lambda q: kin.forward(q)[0], q_hit)[:, arm]
    dq_arm = torch.linalg.lstsq(jac, normal_speed * normal).solution
    dq_hit = torch.zeros_like(q0)
    dq_hit[arm] = dq_arm
    # 由命中关节速度反向/正向构造引拍和随挥，避免在击球关键帧停住。
    approach_duration = min(.22, hit_time * .25)
    q_back = q_hit - approach_duration * dq_hit
    q_follow = q_hit + approach_duration * dq_hit
    knots = torch.tensor((0., hit_time-approach_duration, hit_time,
                          hit_time+approach_duration, hit_time+.9, hit_time+1.5))
    values = torch.stack((q0, q_back, q_hit, q_follow, q0, q0))
    velocities = torch.zeros_like(values)
    velocities[1:4] = dq_hit
    times = torch.arange(round(float(knots[-1]) / sample_dt) + 1) * sample_dt
    q, dq = hermite(times, knots, values, velocities)
    low, high = kin.lower, kin.upper
    if torch.any((q < low) | (q > high)):
        raise ValueError("人工轨迹超出硬限位；请降低目标速度或调整关键帧，不能静默裁剪伪造动作")
    p, n = kin.forward(q)
    return {
        "kind": "synthetic_joint_reference", "status": "unvalidated", "ball_task": False,
        "joint_names": list(JOINT_NAMES), "controlled_joints": list(ARM_NAMES),
        "default_joint_pos": q0, "time": times, "joint_pos": q, "joint_vel": dq,
        "sweet_position_root": p, "sweet_normal_root": n, "keyframe_time": knots,
        "keyframe_pos": values, "keyframe_vel": velocities, "hit_time": float(hit_time),
        "target_position_root": position, "target_normal_root": normal,
        "target_normal_speed": float(normal_speed), "sample_dt": sample_dt,
        "predicted_incoming_velocity": torch.tensor((0., 0., -4.295209)),
        "phases": ["准备/引拍", "加速", "穿越", "随挥/恢复", "保持"],
        "description": "人工四阶段无球挥拍；不表示合法开球或动力学验收成功",
    }


def validate(args):
    """仅在显式仿真验收时加载 Isaac；实际状态/动作全部由自由身体物理产生。"""
    import sys
    import traceback

    from isaaclab.app import AppLauncher

    # 本工具不用 Hydra，避免把数据生成选项交给仿真参数解析。
    app_args = argparse.Namespace(headless=args.headless, device=args.device, enable_cameras=False)
    app = AppLauncher(app_args).app
    try:
        import badmintonlab_game.tasks  # noqa: F401
        import gymnasium as gym
        import rsl_rl.runners.on_policy_runner
        from badmintonlab_game.checkpoint import initialize_optional_fields, saved_configs
        from badmintonlab_game.config import PipelineCfg, PipelinePPORunnerCfg
        from badmintonlab_game.observations import actor_observation, foot_support, raw_actor_observation
        from badmintonlab_game.policy import PipelinePPO
        from isaaclab.utils.math import quat_apply, quat_apply_inverse
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner

        rsl_rl.runners.on_policy_runner.PipelinePPO = PipelinePPO
        reference = torch.load(args.validate, map_location="cpu", weights_only=False)
        env_data, agent_data = saved_configs(args.checkpoint)
        cfg, agent = PipelineCfg(), PipelinePPORunnerCfg()
        initialize_optional_fields(cfg, env_data)
        initialize_optional_fields(agent, agent_data)
        cfg.from_dict(env_data)
        agent.from_dict(agent_data)
        cfg.scene.num_envs = args.num_envs
        cfg.seed = agent.seed = args.seed
        cfg.sim.device = agent.device = args.device
        cfg.lesson = 0
        cfg.adaptive_curriculum = cfg.official_serve = cfg.contact_warmup = cfg.moving_stop = False
        cfg.footwork_teacher = cfg.stability_teacher = ""
        agent.algorithm.teacher_learning_rate = 0.
        env = RslRlVecEnvWrapper(gym.make("BadmintonLab-Pipeline-v4", cfg=cfg), clip_actions=agent.clip_actions)
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=args.device)
        runner.load(args.checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy(device=args.device)
        base = env.unwrapped
        if list(base.robot.joint_names) != reference["joint_names"]:
            raise ValueError("参考与仿真的关节顺序不一致")
        q0 = reference["default_joint_pos"].to(base.device)
        torch.testing.assert_close(base.robot.data.default_joint_pos[0], q0)
        arm = torch.tensor([base.robot.joint_names.index(name) for name in reference["controlled_joints"]], device=base.device)
        action_term = base.action_manager.get_term("player_0")
        scale = torch.as_tensor(action_term._scale, device=base.device)
        if scale.ndim > 1:
            scale = scale[0]
        q_ref = reference["joint_pos"].to(base.device)
        dq_ref = reference["joint_vel"].to(base.device)
        kin = RacketKinematics()
        reference_p = reference["sweet_position_root"].to(base.device)
        reference_n = reference["sweet_normal_root"].to(base.device)
        dt = base.step_dt
        if not math.isclose(dt, reference["sample_dt"]):
            raise ValueError("参考采样周期必须与策略控制周期相同")
        obs, _ = env.reset()
        # 保持全程同一身体，不让随机短episode在恢复段中途重置。
        base.window_end[:] = reference["time"][-1].item() + 2.
        base_root = base.robot.data.root_pos_w.clone()
        initial_rotation = base.robot.data.root_quat_w.clone()
        initial_p, _ = kin.forward(base.robot.data.joint_pos.cpu())
        expected_initial = base_root + quat_apply(initial_rotation, initial_p.to(base.device))
        torch.testing.assert_close(base.robot.data.body_pos_w[:, base.sweet_id], expected_initial, atol=.001, rtol=0)
        desired_p = reference["target_position_root"].to(base.device) + base_root
        desired_n = reference["target_normal_root"].to(base.device).expand(base.num_envs, -1)
        incoming = reference["predicted_incoming_velocity"].to(base.device)
        delta_v = 1.75 * (reference["target_normal_speed"] - (incoming*desired_n).sum(-1))[:, None] * desired_n
        packet = torch.cat((base.stand_target, desired_p + .03*desired_n-base.scene.env_origins,
                            torch.full((base.num_envs, 1), reference["hit_time"], device=base.device),
                            delta_v, torch.ones(base.num_envs, 1, device=base.device)), -1)
        traces = {name: [] for name in ("observation", "raw_observation", "action", "joint_pos", "joint_vel",
                                       "root_position", "root_quaternion", "root_linear_velocity", "root_angular_velocity",
                                       "command", "sweet_position", "sweet_velocity", "racket_normal")}
        fell = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
        recovery_steps = torch.zeros_like(fell, dtype=torch.long)
        physical_hit = {}
        root_motion = torch.zeros_like(fell, dtype=torch.float32)
        hit_index = round(reference["hit_time"] / dt)
        corrections_clipped = torch.zeros(base.num_envs, device=base.device)
        for step in range(len(q_ref) - 1):
            with torch.inference_mode():
                # 下身每一步读实际状态重算平衡；上身跟踪人工目标，未使用预录下肢动作。
                action = policy(obs).clone()
                # 将人工参考固定在起始世界坐标；根节点转动时用IK修正，避免只会跟随身体漂走。
                rp = reference_p[step].expand(base.num_envs, -1)
                rn = reference_n[step].expand(base.num_envs, -1)
                target_p = base_root + quat_apply(initial_rotation, rp)
                target_n = quat_apply(initial_rotation, rn)
                p_local = quat_apply_inverse(base.robot.data.root_quat_w, target_p-base.robot.data.root_pos_w)
                n_local = quat_apply_inverse(base.robot.data.root_quat_w, target_n)
                nominal = q_ref[step].expand(base.num_envs, -1)
                corrected = track_pose(kin, nominal, p_local, n_local)
                correction = corrected[:, arm]-nominal[:, arm]
                corrections_clipped += (correction.abs() >= .899).any(-1)
                target = corrected[:, arm] + args.velocity_lead*dq_ref[step, arm]
                target += args.tracking_gain * (corrected[:, arm]-base.robot.data.joint_pos[:, arm])
                target = target.clamp(kin.lower.to(base.device)[arm], kin.upper.to(base.device)[arm])
                action[:, arm] = (target-q0[arm])/scale[arm]
                # 给未来模仿的学生明确的目标/阶段；仅供记录，不改变底层保持器观测。
                saved = base.frontend.value.clone()
                holding = base.holding.clone()
                require_hit = base.require_hit.clone()
                base.frontend.value[:] = packet
                base.holding[:] = step * dt > reference["hit_time"] + .12
                base.require_hit[:] = True
                raw = raw_actor_observation(base)
                observed = actor_observation(base)
                for start, end in ((5, 11), (181, 183), (194, 197), (198, 202)):
                    raw[:, start:end] = torch.where(base.holding[:, None], 0., raw[:, start:end])
                raw[:, 197] = torch.where(base.holding, 0., raw[:, 197]).clamp(-20, 120)
                raw = torch.cat((raw, observed[:, 202:]), -1)
                base.frontend.value[:] = saved
                base.holding[:] = holding
                base.require_hit[:] = require_hit
                values = {"observation": observed, "raw_observation": raw, "action": action,
                          "joint_pos": base.robot.data.joint_pos, "joint_vel": base.robot.data.joint_vel,
                          "root_position": base.robot.data.root_pos_w,
                          "root_quaternion": base.robot.data.root_quat_w,
                          "root_linear_velocity": base.robot.data.root_lin_vel_w,
                          "root_angular_velocity": base.robot.data.root_ang_vel_w,
                          "command": packet,
                          "sweet_position": base.robot.data.body_pos_w[:, base.sweet_id],
                          "sweet_velocity": base.robot.data.body_lin_vel_w[:, base.sweet_id]}
                values["racket_normal"] = quat_apply(
                    base.robot.data.body_quat_w[:, base.sweet_id],
                    torch.tensor((1., 0., 0.), device=base.device).expand(base.num_envs, -1))
                for name, value in values.items():
                    traces[name].append(value.detach().cpu().clone())
                root_motion = torch.maximum(root_motion, (base.robot.data.root_pos_w[:, :2]-base_root[:, :2]).norm(dim=-1))
                if step == hit_index:
                    physical_hit = {name: value.detach().clone() for name, value in values.items()}
                obs, _, _, _ = env.step(action)
                fell |= base.reset_terminated
                stable = ((base.robot.data.root_pos_w[:, :2]-base_root[:, :2]).norm(dim=-1) <= .2)
                stable &= base.robot.data.root_lin_vel_w[:, :2].norm(dim=-1) <= .25
                stable &= base.robot.data.root_ang_vel_w.norm(dim=-1) <= .5
                stable &= base.robot.data.projected_gravity_b[:, 2] <= -math.cos(math.pi/12)
                stable &= foot_support(base).any(dim=-1)
                ground_force = base.scene.sensors["racket_ground_contact_0"].data.force_matrix_w
                stable &= ground_force.norm(dim=-1).flatten(1).amax(-1) <= 3.
                recovery_steps = torch.where(stable, recovery_steps+1, 0)
        if not physical_hit:
            raise ValueError("参考轨迹未覆盖击球时刻")
        position_error = (physical_hit["sweet_position"] - desired_p).norm(dim=-1)
        alignment = (physical_hit["racket_normal"]*desired_n).sum(-1).abs().clamp(0, 1)
        angle_error = torch.rad2deg(alignment.acos())
        normal_speed = (physical_hit["sweet_velocity"]*desired_n).sum(-1)
        recovered = recovery_steps * dt >= .3 - 1e-6
        accepted = dry_swing_acceptance(position_error, angle_error, normal_speed,
                                        reference["target_normal_speed"], recovered, fell)
        result = {"reference": str(Path(args.validate).resolve()), "checkpoint": str(Path(args.checkpoint).resolve()),
                  "seed": args.seed, "num_envs": base.num_envs, "ball_task": False,
                  "accepted": int(accepted.sum()), "falls": int(fell.sum()),
                  "velocity_lead_s": args.velocity_lead, "target_normal_speed": reference["target_normal_speed"],
                  "tracking_gain": args.tracking_gain, "task_mode": "synthetic_dry_swing_v1",
                  "criteria": {"position_error_max_m": .08, "normal_error_max_deg": 20.,
                               "speed_error_max_m_s": max(.2, .3*reference["target_normal_speed"]),
                               "recovery_stable_s": .3, "falls_allowed": 0},
                  "position_error_m": position_error.cpu().tolist(), "normal_error_deg": angle_error.cpu().tolist(),
                  "normal_speed_m_s": normal_speed.cpu().tolist(), "recovered": recovered.cpu().tolist(),
                  "root_displacement_max_m": root_motion.cpu().tolist(),
                  "ik_correction_limited_steps": corrections_clipped.cpu().tolist(),
                  "meaning": "无球参考跟踪，不代表真实接触、合法开球或严格课程成功"}
        out = Path(args.output or str(Path(args.validate).with_suffix("")) + "_validation")
        out.mkdir(parents=True, exist_ok=False)
        (out/"report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
        payload = {key: torch.stack(value, 1) for key, value in traces.items()}
        payload.update(accepted=accepted.cpu(), joint_names=reference["joint_names"], reference=reference,
                       observation_scale_version=cfg.observation_scale_version,
                       status="diagnostic_rollout", report=result)
        torch.save(payload, out/"rollouts.pt")
        if accepted.any():
            demonstrations = {key: value[accepted.cpu()] for key, value in payload.items()
                              if isinstance(value, torch.Tensor) and value.shape[0] == base.num_envs}
            demonstrations.update(joint_names=reference["joint_names"], reference=reference,
                                  observation_scale_version=cfg.observation_scale_version,
                                  status="accepted_dry_swing", report=result)
            torch.save(demonstrations, out/"accepted.pt")
        print("[人工参考验收] " + json.dumps(result, ensure_ascii=False), flush=True)
        env.close()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        app.app.post_quit(1)
        raise
    finally:
        app.close()
        sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", help="生成时为.pt文件；验收时为新目录")
    parser.add_argument("--hit_time", type=float, default=1.2)
    parser.add_argument("--normal_speed", type=float, default=.6)
    parser.add_argument("--validate", help="验收待验证参考文件")
    parser.add_argument("--checkpoint", help="验收时提供下身实时稳定策略")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--velocity_lead", type=float, default=.12, help="PD目标的位置速度前馈提前量，s")
    parser.add_argument("--tracking_gain", type=float, default=1., help="用实际关节误差修正PD位置目标，不修改执行器参数")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.validate:
        if not args.checkpoint or args.num_envs < 1:
            parser.error("验收需要 --checkpoint，num_envs必须为正数")
        validate(args)
    else:
        if not args.output:
            parser.error("生成需要 --output")
        output = Path(args.output)
        if output.exists():
            parser.error("参考输出已存在，请用新文件名保留旧结果")
        reference = make_reference(args.hit_time, args.normal_speed)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(reference, output)
        print(f"[人工参考] {output}；{len(reference['time'])}帧；状态=待仿真验收")


if __name__ == "__main__":
    main()
