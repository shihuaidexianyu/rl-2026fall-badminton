"""检查外部T1步法轨迹，输出本地携拍模型的几何预览；不把预览当物理执行。"""

from __future__ import annotations

import argparse
import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

if __package__:
    from .motion_reference import JOINT_NAMES, ROOT, RacketKinematics
    from .sampling import StandingKinematics
else:
    from motion_reference import JOINT_NAMES, ROOT, RacketKinematics
    from sampling import StandingKinematics

FEET = ("left_foot_link", "right_foot_link")


def finite_difference(values, dt):
    return np.gradient(values, dt, axis=0, edge_order=2 if len(values) > 2 else 1)


def load_source(path):
    """只读取数值/字符串数组，必须有明确名称和时基，按MuJoCo qpos wxyz解释根姿态。"""
    with np.load(path, allow_pickle=False) as data:
        if "joint_names" not in data or "frequency" not in data:
            raise ValueError("缺少joint_names或frequency，不能按其他文件猜测")
        names = data["joint_names"].tolist()
        if names[0] != "root" or len(names) != 24 or len(set(names)) != 24:
            raise ValueError("预期一个root和23个唯一关节名称")
        if set(names[1:]) != set(JOINT_NAMES):
            raise ValueError("关节集合与本地23自由度T1不一致")
        hz = float(data["frequency"])
        qpos, qvel = data["qpos"].copy(), data["qvel"].copy()
    if hz <= 0 or not np.isfinite(hz) or qpos.ndim != 2 or qpos.shape[1] != 30 or len(qpos) < 3:
        raise ValueError("无效采样率或qpos形状")
    if qvel.shape != (len(qpos), 29) or not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError("qvel形状不符或存在非有限数")
    order = [names[1:].index(name) for name in JOINT_NAMES]
    quaternion = qpos[:, 3:7]
    norm = np.linalg.norm(quaternion, axis=-1)
    if np.max(np.abs(norm-1)) > .01:
        raise ValueError("根四元数非单位，不能静默修改大误差")
    quaternion = quaternion / norm[:, None]
    rotations = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]])
    # 仅平移世界XY原点并绕竖直轴统一初始朝向；不升降根、不改动作、不逐帧贴地。
    forward = rotations[0].apply([1., 0., 0.])
    yaw = np.arctan2(forward[1], forward[0])
    align = Rotation.from_euler("z", -yaw)
    position = qpos[:, :3].copy()
    position[:, :2] -= position[0, :2]
    position = align.apply(position)
    quaternion = (align*rotations).as_quat()[:, [3, 0, 1, 2]]
    for i in range(1, len(quaternion)):
        if np.dot(quaternion[i-1], quaternion[i]) < 0:
            quaternion[i] *= -1
    return {
        "source": str(path.resolve()), "time": np.arange(len(qpos))/hz, "frequency": hz,
        "joint_pos": qpos[:, 7:][:, order], "joint_vel_recorded": qvel[:, 6:][:, order],
        "root_position": position, "root_quaternion": quaternion,
        "root_linear_velocity_recorded": align.apply(qvel[:, :3]),
        "alignment_yaw_rad": float(-yaw), "quaternion_order": "wxyz, MuJoCo qpos convention",
        "status": "unvalidated_kinematic_reference", "ball_task": False,
    }


def resample(source, frequency=50.):
    """用三次插值/旋转SLERP生成等步长参考；仅供预览，未宣称已做动力学修复。"""
    if frequency <= 0 or not np.isfinite(frequency):
        raise ValueError("目标频率必须为正")
    times = np.arange(int(np.floor(source["time"][-1]*frequency+1e-8))+1)/frequency
    if len(times) < 3:
        raise ValueError("参考过短，不能重采样")
    result = dict(source)
    result["time"], result["frequency"] = times, frequency
    for key in ("joint_pos", "root_position"):
        result[key] = CubicSpline(source["time"], source[key], axis=0)(times)
    rotations = Rotation.from_quat(source["root_quaternion"][:, [1, 2, 3, 0]])
    result["root_quaternion"] = Slerp(source["time"], rotations)(times).as_quat()[:, [3, 0, 1, 2]]
    result["joint_vel"] = finite_difference(result["joint_pos"], 1/frequency)
    result["root_linear_velocity"] = finite_difference(result["root_position"], 1/frequency)
    result["source_frequency"] = source["frequency"]
    result["source_duration_s"] = float(source["time"][-1])
    result.pop("joint_vel_recorded")
    result.pop("root_linear_velocity_recorded")
    return result


def foot_geometry(source):
    quat = source["root_quaternion"]
    rotation = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    kin = StandingKinematics(list(JOINT_NAMES), "cpu")
    corners = kin.foot_corners(torch.tensor(source["joint_pos"], dtype=torch.float32),
                              torch.tensor(rotation, dtype=torch.float32)).numpy()
    return corners + source["root_position"][:, None, None]


def geometry_metrics(corners, times, near_height=.02, penetration=.02, slip_speed=.2):
    """接触只是几何候选；速度取各时刻最低角点的运动，不将滚脚中心位移一概当脚滑。"""
    height = corners[..., 2].min(axis=-1)
    velocity = finite_difference(corners, float(times[1]-times[0]))
    corner_speed = np.linalg.norm(velocity[..., :2], axis=-1)
    lowest = corners[..., 2].argmin(axis=-1)
    bottom_speed = np.take_along_axis(corner_speed, lowest[..., None], axis=-1).squeeze(-1)
    near = np.abs(height) <= near_height
    sliding = near & (bottom_speed > slip_speed)
    speed_values = bottom_speed[near]
    report = {
        "foot_lowest_z_min_m": height.min(axis=0).tolist(),
        "foot_lowest_z_max_m": height.max(axis=0).tolist(),
        "penetration_frame_fraction": float((height < -penetration).any(axis=-1).mean()),
        "near_ground_frame_fraction": float(near.any(axis=-1).mean()),
        "both_feet_above_near_band_fraction": float((height > near_height).all(axis=-1).mean()),
        "near_ground_samples": int(near.sum()),
        "slip_proxy_fraction_given_near_ground": float(sliding.sum()/max(1, near.sum())),
        "near_ground_bottom_speed_p50_p90_m_s": np.quantile(speed_values, [.5, .9]).tolist()
        if len(speed_values) else None,
        "thresholds": {"near_ground_abs_z_m": near_height, "penetration_depth_m": penetration,
                       "bottom_xy_slip_speed_m_s": slip_speed},
        "meaning": "URDF碰撞盒的几何筛查，接近地面不等于真实接触，未计算接触力",
    }
    return report, height, bottom_speed, near


def analyze(source):
    kin = RacketKinematics()
    q = source["joint_pos"]
    violation = np.maximum(np.maximum(kin.lower.numpy()-q, q-kin.upper.numpy()), 0)
    velocity = finite_difference(q, 1/source["frequency"])
    tree = ET.parse(ROOT / "robots/T1/T1_23dof.urdf").getroot()
    speed_limits = np.array([float(tree.find(f"joint[@name='{n}']/limit").get("velocity")) for n in JOINT_NAMES])
    corners = foot_geometry(source)
    geometry, height, bottom_speed, near = geometry_metrics(corners, source["time"])
    # 单次常量高度对齐作为诊断：区分全局地面偏置与随时变形，不写回原始参考。
    lift = .001-float(height.min())
    lifted_report, *_ = geometry_metrics(corners+[0., 0., lift], source["time"])
    root_speed = np.linalg.norm(finite_difference(source["root_position"], 1/source["frequency"])[:, :2], axis=-1)
    recorded = source["joint_vel_recorded"]
    edge_speed = max(1, round(.04*source["frequency"]))
    report = {
        "source": source["source"], "source_frequency_hz": source["frequency"],
        "duration_s": float(source["time"][-1]), "frames": len(q), "joint_names": list(JOINT_NAMES),
        "quaternion_order": source["quaternion_order"], "root_alignment_yaw_rad": source["alignment_yaw_rad"],
        "coordinate_note": "只统一初始XY与朝向；绝对Z和所有关节姿态保留，未假设外部模型完全一致",
        "joint_limit_bad_frames": int((violation > 1e-4).any(axis=-1).sum()),
        "joint_limit_max_excess_rad": float(violation.max()),
        "urdf_joint_speed_excess_frame_fraction": float((np.abs(velocity) > speed_limits).any(axis=-1).mean()),
        "joint_speed_abs_max_rad_s": float(np.abs(velocity).max()),
        "recorded_vs_difference_joint_speed_rmse_rad_s": float(np.sqrt(((velocity-recorded)**2).mean())),
        "root_speed_start_end_mean_m_s": [float(root_speed[:edge_speed].mean()), float(root_speed[-edge_speed:].mean())],
        "root_path_length_m": float(np.linalg.norm(np.diff(source["root_position"][:, :2], axis=0), axis=-1).sum()),
        "root_net_displacement_m": float(np.linalg.norm(source["root_position"][-1, :2])),
        "loop_joint_position_gap_max_rad": float(np.abs(q[-1]-q[0]).max()),
        "loop_joint_velocity_gap_max_rad_s": float(np.abs(velocity[-1]-velocity[0]).max()),
        "raw_geometry": geometry,
        "constant_lift_diagnostic": {"height_offset_m": lift, "geometry": lifted_report,
                                     "note": "仅分析一个全程固定抬高量；未修复脚轨迹，未修改输出参考"},
        "status": "needs_repair_before_physics_tracking", "dynamics_validated": False,
    }
    reasons = []
    if report["joint_limit_bad_frames"]:
        reasons.append("参考关节角超过本地URDF硬限位")
    if geometry["penetration_frame_fraction"] > .05:
        reasons.append("本地脚碰撞盒穿地超过2 cm的帧占比大于5%")
    if geometry["slip_proxy_fraction_given_near_ground"] > .3:
        reasons.append("几何近地候选脚的水平运动较大，需要接触/坐标核查")
    if report["urdf_joint_speed_excess_frame_fraction"] > .01:
        reasons.append("参考关节差分速度超过本地URDF速度上限")
    if report["loop_joint_position_gap_max_rad"] > .1:
        reasons.append("首尾关节姿态不连续，不能直接循环")
    if max(report["root_speed_start_end_mean_m_s"]) > .25:
        reasons.append("未完整覆盖从静止到稳定停车")
    report["screening_reasons"] = reasons
    if not reasons:
        report["status"] = "candidate_needs_physics_validation"
    return report, {"corners": corners, "height": height, "bottom_speed": bottom_speed, "near": near,
                    "root_speed": root_speed}


def racket_bottom(model, reference):
    """球拍真实碰撞盒的最低角点，不用甜区高度替代球拍接地。"""
    from render_motion_reference import origin, root_transform

    tree = ET.parse(ROOT / "robots/T1/T1_23dof.urdf").getroot()
    collision = tree.find("link[@name='racket_link']/collision")
    size = np.fromstring(collision.find("geometry/box").get("size"), sep=" ")
    transform = origin(collision.find("origin"))
    local = np.array(list(itertools.product((-.5, .5), repeat=3)))*size
    local = local @ transform[:3, :3].T+transform[:3, 3]
    poses, minimum = [], []
    for q, pos, quat in zip(reference["joint_pos"], reference["root_position"], reference["root_quaternion"], strict=True):
        pose = model.forward(q, root_transform(pos, quat))
        matrix = pose["racket_link"]
        minimum.append(float((local @ matrix[:3, :3].T+matrix[:3, 3])[:, 2].min()))
        poses.append(pose)
    return poses, np.array(minimum)


def render_preview(model, reference, poses, report, output, video=True):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from render_motion_reference import Renderer, text

    name = Path(reference["source"]).stem.replace("sai_t1_", "")
    sheet = Image.new("RGB", (2400, 1060), "white")
    text(sheet, (30, 15), f"{name} · 本地携拍T1动作预览", 40, bold=True)
    text(sheet, (30, 78), "几何播放 / 尚未物理执行  |  左腿青色 · 右腿蓝色 · 球拍橙色  |  原始Z保留", 24)
    renderer = Renderer(model, (580, 700), direction=(5., -7., 3.))
    renderer.scale = 330
    indices = np.round(np.linspace(0, len(poses)-1, 4)).astype(int)
    for col, index in enumerate(indices):
        root = reference["root_position"][index]
        renderer.center = root+np.array([0., 0., -.02])
        img = renderer.draw(poses[index], ground_center=root[:2])
        sheet.paste(img, (20+600*col, 165))
        text(sheet, (35+600*col, 125), f"t = {reference['time'][index]:.2f} s", 28, bold=True)
    raw = report["raw_geometry"]
    text(sheet, (35, 886), f"足底穿地 > 2 cm：{raw['penetration_frame_fraction']:.1%} 帧  |  "
         f"近地脚运动筛查：{raw['slip_proxy_fraction_given_near_ground']:.1%} 超阈值", 27, fill="#B44E3E")
    text(sheet, (35, 935), "脚部指标基于碰撞盒；近地仅是接触候选，未测量接触力。镜头跟随身体，地面坐标不随身体改写。", 21)
    text(sheet, (35, 982), "结论：需要修复后再做物理跟踪；不把这些片段直接收入成功专家集。", 24, bold=True)
    sheet.save(output / f"{name}_keyframes.png")
    if not video:
        return
    views = [Renderer(model, (640, 670), direction=direction) for direction in ((5., -7., 3.), (0., -7., 1.3))]
    for view in views:
        view.scale = 355
    gifs = []
    with imageio.get_writer(output/f"{name}_preview.mp4", fps=25, codec="libx264", macro_block_size=2) as writer:
        for i, pose in enumerate(poses):
            image = Image.new("RGB", (1320, 850), "white")
            text(image, (22, 8), f"{name} · 几何预览，未进行物理验收", 32, bold=True)
            text(image, (22, 61), "0.5 倍速 / 携拍模型 / 原始Z保留 / 镜头跟随身体", 21)
            text(image, (970, 17), f"t = {reference['time'][i]:.2f} s", 27)
            for x, view in zip((5, 675), views, strict=True):
                root = reference["root_position"][i]
                view.center = root+np.array([0., 0., -.02])
                image.paste(view.draw(pose, ground_center=root[:2]), (x, 108))
            text(image, (23, 108), "斜前方", 23)
            text(image, (692, 108), "右侧方", 23)
            text(image, (23, 780), "原始参考存在穿地/近地脚移动等问题；动作播放不表示机器人能够执行。", 22, fill="#B44E3E")
            draw = ImageDraw.Draw(image)
            draw.line((25, 832, 1290, 832), fill="#DEE7EF", width=5)
            draw.line((25, 832, 25+1265*i/(len(poses)-1), 832), fill="#3180BF", width=5)
            writer.append_data(np.asarray(image))
            if i % 2 == 0:
                gifs.append(image.resize((924, 595), Image.Resampling.LANCZOS))
    gifs[0].save(output/f"{name}_preview.gif", save_all=True, append_images=gifs[1:], duration=80, loop=0)


def plot_diagnostics(source, values, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    times = source["time"]
    for j, (name, color) in enumerate(zip(("左脚", "右脚"), ("#2F9E92", "#3180BF"), strict=True)):
        axes[0].plot(times, values["height"][:, j]*100, label=name, color=color)
        axes[1].plot(times, values["bottom_speed"][:, j], label=name, color=color)
    axes[0].axhline(0, color="black", lw=.8)
    axes[0].axhline(-2, color="#C65C49", ls="--", label="穿地筛查线 -2 cm")
    axes[0].set_ylabel("碰撞盒最低点 (cm)")
    axes[0].legend(ncol=3)
    axes[1].axhline(.2, color="#C65C49", ls="--", label="近地时速度筛查线")
    axes[1].set_ylabel("最低角点水平速度 (m/s)")
    axes[1].legend(ncol=3)
    axes[2].plot(times, values["root_speed"], color="#55657D")
    axes[2].set_ylabel("根水平速度 (m/s)")
    axes[2].set_xlabel("源文件时基下的时间 (s)")
    for axis in axes:
        axis.grid(alpha=.18)
    name = Path(source["source"]).stem.replace("sai_t1_", "")
    fig.suptitle(f"{name}：原始轨迹的本地运动学检查（未计算接触力）")
    fig.savefig(output/f"{name}_diagnostics.png", dpi=160)
    plt.close(fig)


def run(args):
    from PIL import Image
    from render_motion_reference import RobotModel, text

    if args.output.exists():
        raise ValueError("输出目录已存在，请使用新目录保留先前结果")
    args.output.mkdir(parents=True)
    model = RobotModel(list(JOINT_NAMES), ROOT / "robots/T1/T1_23dof.urdf")
    left = {"Hip_Pitch_Left", "Hip_Roll_Left", "Hip_Yaw_Left", "Shank_Left", "Ankle_Cross_Left", "left_foot_link"}
    right = {"Hip_Pitch_Right", "Hip_Roll_Right", "Hip_Yaw_Right", "Shank_Right", "Ankle_Cross_Right", "right_foot_link"}
    model.meshes = [(name, mesh, np.array((47, 158, 146)) if name in left else np.array((49, 128, 191))
                     if name in right else color) for name, mesh, color in model.meshes]
    reports, images = {}, []
    for path in args.sources:
        name = path.stem.replace("sai_t1_", "")
        try:
            source = load_source(path)
        except ValueError as exc:
            reports[name] = {"source": str(path.resolve()), "status": "metadata_incomplete", "reason": str(exc)}
            print(f"[暂不导入] {name}: {exc}", flush=True)
            continue
        report, values = analyze(source)
        reference = resample(source)
        poses, racket_min = racket_bottom(model, reference)
        report["racket_collision_min_z_m"] = float(racket_min.min())
        report["racket_below_ground_fraction_50hz"] = float((racket_min < -.005).mean())
        if report["racket_below_ground_fraction_50hz"] > .01:
            report["screening_reasons"].append("携拍后球拍碰撞盒低于地面超过5 mm")
            report["status"] = "needs_repair_before_physics_tracking"
        report["preview_frequency_hz"] = reference["frequency"]
        report["preview_last_time_s"] = float(reference["time"][-1])
        report["preview_note"] = "相机跟随根XY；只做运动学播放。重采样为预览插值，未作低通或物理修复。"
        # 仅保存已明确标记待修复的参考，绝不生成accepted标签或虚构控制动作。
        reference.update(status=report["status"], joint_names=list(JOINT_NAMES), report=report)
        torch.save({key: torch.from_numpy(value.copy()) if isinstance(value, np.ndarray) else value
                    for key, value in reference.items()}, args.output/f"{name}_reference_unvalidated.pt")
        reports[name] = report
        plot_diagnostics(source, values, args.output)
        render_preview(model, reference, poses, report, args.output, video=not args.no_video)
        with Image.open(args.output/f"{name}_keyframes.png") as image:
            images.append(image.resize((1600, 707), Image.Resampling.LANCZOS))
        (args.output/"screening_report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2)+"\n")
        print(f"[预览完成] {name}: {json.dumps(report['screening_reasons'], ensure_ascii=False)}", flush=True)
    (args.output/"screening_report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2)+"\n")
    if images:
        sheet = Image.new("RGB", (1600, len(images)*707+90), "white")
        text(sheet, (22, 8), "首批步法参考检查 · 几何播放不代表物理可执行", 30, bold=True)
        for i, image in enumerate(images):
            sheet.paste(image, (0, 85+i*707))
        sheet.save(args.output/"footwork_overview.png")
    print(f"[筛查结束] {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    run(parser.parse_args())
