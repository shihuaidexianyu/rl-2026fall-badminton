"""用当前自由身体与延迟PD做外部步法参考诊断；不训练、不产出成功专家标签。"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch


def prepare(path, trim, time_scale, hold):
    from footwork_reference import finite_difference, load_source, resample

    if trim < 0 or time_scale < 1 or hold < 0:
        raise ValueError("trim/hold必须非负，诊断time_scale必须至少1")
    source = load_source(path)
    start = int(np.ceil(trim*source["frequency"]-1e-8))
    if start >= len(source["time"])-3:
        raise ValueError("裁切后参考不足3帧")
    data = dict(source)
    for key, value in source.items():
        if isinstance(value, np.ndarray):
            data[key] = value[start:].copy()
    data["time"] = (data["time"]-data["time"][0])*time_scale
    data["frequency"] /= time_scale
    for key in ("joint_vel_recorded", "root_linear_velocity_recorded"):
        data[key] /= time_scale
    result = resample(data)
    result["root_position"][:, :2] -= result["root_position"][0, :2]
    result["motion_frames"] = len(result["time"])
    count = round(hold*50)
    if count:
        for key in ("joint_pos", "root_position", "root_quaternion"):
            result[key] = np.concatenate((result[key], np.repeat(result[key][-1:], count, axis=0)))
        result["time"] = np.arange(len(result["joint_pos"]))/50
    result["joint_vel"] = finite_difference(result["joint_pos"], .02)
    result["root_linear_velocity"] = finite_difference(result["root_position"], .02)
    result.update(trim_source_s=trim, time_scale=time_scale, hold_tail_s=hold,
                  note="从参考状态初始化，仅测PD跟踪；尾部保持为新增诊断动作，不冒充源数据停车")
    return result


def run(args):
    if args.output.exists():
        raise ValueError("输出目录已存在，请用新目录保留失败结果")
    reference = prepare(args.source, args.trim, args.time_scale, args.hold)
    args.output.mkdir(parents=True)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, device=args.device).app
    try:
        import badmintonlab_game.tasks  # noqa: F401
        import gymnasium as gym
        from badmintonlab_game.config import PipelineCfg
        from badmintonlab_game.motion_reference import JOINT_NAMES
        from badmintonlab_game.observations import foot_support
        from badmintonlab_game.sampling import StandingKinematics
        from isaaclab.utils.math import matrix_from_quat
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        cfg = PipelineCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.seed = args.seed
        cfg.sim.device = args.device
        cfg.lesson = 0
        cfg.adaptive_curriculum = cfg.moving_stop = cfg.official_serve = cfg.contact_warmup = False
        cfg.footwork_teacher = cfg.stability_teacher = ""
        env = RslRlVecEnvWrapper(gym.make("BadmintonLab-Pipeline-v4", cfg=cfg), clip_actions=100.)
        base = env.unwrapped
        if list(base.robot.joint_names) != list(JOINT_NAMES):
            raise ValueError("仿真关节顺序不匹配")
        env.reset()
        n, device = base.num_envs, base.device
        q = torch.tensor(reference["joint_pos"], dtype=torch.float32, device=device)
        dq = torch.tensor(reference["joint_vel"], dtype=torch.float32, device=device)
        pos = torch.tensor(reference["root_position"], dtype=torch.float32, device=device)
        quat = torch.tensor(reference["root_quaternion"], dtype=torch.float32, device=device)
        v = torch.tensor(reference["root_linear_velocity"], dtype=torch.float32, device=device)
        q_start = q[0].expand(n, -1).clone()
        kin = StandingKinematics(list(JOINT_NAMES), device)
        root_rotation = matrix_from_quat(quat[0:1])
        grounded_z = kin.grounded_height(q[0:1], root_rotation)[0]
        z_offset = grounded_z-pos[0, 2]
        pos[:, 2] += z_offset  # 仅一个全程常量，后续绝不逐步改写物理根高度。
        anchor = base.robot.data.root_pos_w.clone()
        anchor[:, 2] = base.scene.env_origins[:, 2]
        root = base.robot.data.default_root_state.clone()
        root[:, :3] = pos[0]+anchor
        root[:, 3:7] = quat[0]
        root[:, 7:10] = v[0]
        root[:, 10:13] = 0.  # 显式记录：初始角速度置零，不伪称源数据完整状态复现。
        base.robot.write_root_state_to_sim(root)
        base.robot.write_joint_state_to_sim(q_start, dq[0].expand(n, -1))
        base.scene.write_data_to_sim()
        base.sim.forward()
        base.scene.update(base.physics_dt)
        base.window_end[:] = float(reference["time"][-1])+2.
        action_term = base.action_manager.get_term("player_0")
        scale = torch.as_tensor(action_term._scale, device=device)
        if scale.ndim > 1:
            scale = scale[0]
        default = base.robot.data.default_joint_pos
        fell = torch.zeros(n, dtype=torch.bool, device=device)
        traces = {key: [] for key in ("joint_pos", "root_position", "root_quaternion", "root_linear_velocity",
                                      "action", "foot_support", "terminated")}
        for i in range(len(q)):
            with torch.inference_mode():
                # 只通过正常动作链驱动，不写后续状态；保持原质量、重力、碰撞、驱动与延迟。
                target = q[i]+args.velocity_lead*dq[i]
                action = (target-default)/scale
                values = {"joint_pos": base.robot.data.joint_pos, "root_position": base.robot.data.root_pos_w,
                          "root_quaternion": base.robot.data.root_quat_w,
                          "root_linear_velocity": base.robot.data.root_lin_vel_w,
                          "action": action, "foot_support": foot_support(base), "terminated": fell}
                for key, value in values.items():
                    traces[key].append(value.detach().cpu().clone())
                if i < len(q)-1:
                    env.step(action)
                    fell |= base.reset_terminated
        saved = {key: torch.stack(value, dim=1) for key, value in traces.items()}
        error = saved["joint_pos"]-q.cpu()[None]
        alive = ~saved["terminated"]
        # 终止后的自动重置状态保留在日志中，但不混入终止前跟踪误差。
        rmse = torch.sqrt((error.square()*alive[..., None]).sum((1, 2))/(alive.sum(1).clamp_min(1)*23))
        expected_root = pos.cpu()[None]+anchor.cpu()[:, None]
        root_error = (saved["root_position"]-expected_root).norm(dim=-1)
        support = saved["foot_support"].any(-1)
        result = {
            "source": str(args.source.resolve()), "seed": args.seed, "num_envs": n,
            "trim_source_s": args.trim, "time_scale": args.time_scale, "hold_tail_s": args.hold,
            "duration_s": float(reference["time"][-1]), "velocity_lead_s": args.velocity_lead,
            "initial_root_z_offset_m": float(z_offset),
            "initialization": "参考首状态q/dq/根姿态/线速度，按真实脚碰撞盒仅调整初始根高，初始根角速度为0；未做暖机",
            "initialization_is_task_reset": False, "falls": int(fell.sum()), "any_fall": fell.cpu().tolist(),
            "first_fall_time_s": [float(reference["time"][row.nonzero()[0, 0]]) if row.any() else None
                                  for row in saved["terminated"]],
            "joint_rmse_before_first_fall_rad": rmse.tolist(),
            "root_position_error_before_first_fall_mean_m": ((root_error*alive).sum(1)/alive.sum(1).clamp_min(1)).tolist(),
            "foot_support_fraction_before_first_fall": ((support*alive).sum(1)/alive.sum(1).clamp_min(1)).tolist(),
            "status": "diagnostic_only_not_expert_data", "training_performed": False,
            "note": "关节参考通过当前延迟PD执行，未训练反馈老师；裁切、变速和尾部保持均为诊断修改。摔倒不删分母。",
        }
        saved.update(reference={key: torch.from_numpy(value.copy()) if isinstance(value, np.ndarray) else value
                                for key, value in reference.items()}, joint_names=list(JOINT_NAMES), report=result,
                     env_origins=base.scene.env_origins.cpu(), time=torch.tensor(reference["time"]))
        saved["reference_world_anchor"] = anchor.cpu()
        torch.save(saved, args.output/"rollouts.pt")
        (args.output/"report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
        print("[步法PD诊断] "+json.dumps(result, ensure_ascii=False), flush=True)
        env.close()
    finally:
        app.close()


def render_saved(path, output):
    import imageio.v2 as imageio
    from motion_reference import ROOT
    from PIL import Image
    from render_motion_reference import Renderer, RobotModel, root_transform, text

    if output.exists():
        raise ValueError("输出已存在，请用新目录保留原预览")
    output.mkdir(parents=True)
    data = torch.load(path, map_location="cpu", weights_only=False)
    reference = data["reference"]
    name = Path(data["report"]["source"]).stem.replace("sai_t1_", "")
    terminated = data["terminated"][0]
    first = int(terminated.nonzero()[0, 0]) if terminated.any() else len(terminated)
    if first < 2:
        raise ValueError("终止前有效记录不足")
    model = RobotModel(data["joint_names"], ROOT/"robots/T1/T1_23dof.urdf")
    actual, nominal = [], []
    shift = data["reference_world_anchor"][0].numpy()
    for i in range(first):
        actual.append(model.forward(data["joint_pos"][0, i].numpy(), root_transform(
            data["root_position"][0, i].numpy()-shift, data["root_quaternion"][0, i].numpy())))
        nominal.append(model.forward(reference["joint_pos"][i].numpy(), root_transform(
            reference["root_position"][i].numpy(), reference["root_quaternion"][i].numpy())))
    renderer = Renderer(model, (580, 650))
    renderer.center = np.array([.1, -.08, .65])
    mesh_bounds = []
    for name_mesh, mesh, _ in model.meshes:
        low = mesh.reshape(-1, 3).min(0)
        high = mesh.reshape(-1, 3).max(0)
        corners = np.array(list(itertools.product(*zip(low, high, strict=True))))
        mesh_bounds.append((name_mesh, corners))
    points = []
    for pose in (*nominal, *actual):
        for name_mesh, corners in mesh_bounds:
            transform = pose[name_mesh]
            points.append(corners @ transform[:3, :3].T+transform[:3, 3])
    projected = (np.concatenate(points)-renderer.center) @ renderer.camera.T
    low, high = projected[:, :2].min(0), projected[:, :2].max(0)
    mid = (low+high)/2
    renderer.center += mid[0]*renderer.camera[0]+mid[1]*renderer.camera[1]
    renderer.scale = min(580/(high[0]-low[0]+.16), 650/(high[1]-low[1]+.16))
    sheet = Image.new("RGB", (2400, 1650), "white")
    text(sheet, (30, 12), f"{name} · 参考与PD物理执行对照", 40, bold=True)
    text(sheet, (30, 78), f"上排参考 / 下排实际记录  |  去掉前{reference['trim_source_s']:.2f}秒 · "
         f"时间放慢{reference['time_scale']:g}倍 · 仅初始高度调整  |  非学习策略", 23)
    indices = np.round(np.linspace(0, first-1, 4)).astype(int)
    for col, i in enumerate(indices):
        text(sheet, (35+600*col, 130), f"t = {float(data['time'][i]):.2f} s", 28, bold=True)
        for row, poses in enumerate((nominal, actual)):
            sheet.paste(renderer.draw(poses[i]), (10+600*col, 190+row*690))
    text(sheet, (30, 160), "参考", 23, bold=True)
    text(sheet, (30, 850), "实际执行", 23, bold=True)
    end = float(data["time"][first]) if terminated.any() else None
    message = f"轨迹0在{end:.2f} s触发摔倒终止；只展示终止前记录，不播放自动重置段。" if end else "无摔倒终止。"
    text(sheet, (30, 1555), message, 25, fill="#B44E3E", bold=True)
    text(sheet, (30, 1600), f"本次诊断：{data['report']['falls']}/{data['report']['num_envs']}摔倒；未进行RL训练，不生成成功专家数据。", 23)
    sheet.save(output/"pd_reference_vs_actual.png")
    gifs = []
    view = Renderer(model, (640, 660))
    view.center, view.scale = renderer.center, renderer.scale*min(640/580, 660/650)
    with imageio.get_writer(output/"pd_reference_vs_actual.mp4", fps=25, codec="libx264", macro_block_size=2) as writer:
        for i in range(first):
            image = Image.new("RGB", (1320, 850), "white")
            text(image, (20, 8), f"{name} · PD跟踪物理诊断", 34, bold=True)
            text(image, (20, 61), "0.5倍速播放诊断过程 / 初始状态为裁切后参考，非从默认站姿起步", 21)
            for x, poses, label in ((5, nominal, "参考"), (675, actual, "实际物理执行")):
                image.paste(view.draw(poses[i]), (x, 120))
                text(image, (x+18, 102), label, 24, bold=True)
            text(image, (1000, 20), f"t = {float(data['time'][i]):.2f} s", 26)
            text(image, (22, 794), message, 20, fill="#B44E3E")
            writer.append_data(np.asarray(image))
            if i % 2 == 0:
                gifs.append(image.resize((924, 595), Image.Resampling.LANCZOS))
    gifs[0].save(output/"pd_reference_vs_actual.gif", save_all=True, append_images=gifs[1:], duration=80, loop=0)
    info = {"source_rollouts": str(path.resolve()), "displayed_environment": 0,
            "last_displayed_time_s": float(data["time"][first-1]),
            "first_fall_time_s": [float(data["time"][row.nonzero()[0, 0]]) if row.any() else None
                                  for row in data["terminated"]],
            "note": "只显示首次终止前的物理记录，自动重置后的轨迹不混入视频"}
    (output/"preview_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n")
    print(f"[物理对照预览] {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source", type=Path)
    source_group.add_argument("--render-saved", type=Path, help="仅从已保存轨迹生成对照，不启动Isaac")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trim", type=float, default=.08)
    parser.add_argument("--time-scale", type=float, default=2.)
    parser.add_argument("--hold", type=float, default=.4)
    parser.add_argument("--velocity-lead", type=float, default=.04)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("num-envs必须为正数")
    if args.render_saved:
        render_saved(args.render_saved, args.output)
    else:
        run(args)
