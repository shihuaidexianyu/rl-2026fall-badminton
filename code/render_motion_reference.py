"""从已保存的参考/物理轨迹与 URDF 网格导出关键帧、动画，不启动仿真。"""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
INK = "#172C42"
BLUE = (49, 128, 191)
ORANGE = (236, 139, 45)
STAGES = ("准备", "引拍到位", "穿越目标", "随挥", "恢复", "保持")


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def origin(element):
    result = np.eye(4)
    if element is not None:
        result[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(element.get("rpy", "0 0 0"), sep=" ")
        for axis, angle in zip(np.eye(3)[::-1], rpy[::-1], strict=True):
            result[:3, :3] = result[:3, :3] @ rotation(axis, angle)
    return result


def root_transform(position, quaternion):
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    result = np.eye(4)
    result[:3, 3] = position
    result[:3, :3] = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    return result


class RobotModel:
    def __init__(self, names, urdf):
        self.joints = []
        self.meshes = []
        tree = ET.parse(urdf).getroot()
        for joint in tree.findall("joint"):
            name = joint.get("name")
            axis = joint.find("axis")
            self.joints.append((
                joint.find("parent").get("link"), joint.find("child").get("link"),
                origin(joint.find("origin")), names.index(name) if name in names else -1,
                np.fromstring(axis.get("xyz"), sep=" ") if axis is not None else np.zeros(3),
            ))
        for link in tree.findall("link"):
            name = link.get("name")
            color = ORANGE if name == "racket_link" else BLUE if name in {
                "AR1", "AR2", "AR3", "right_hand_link",
            } else (166, 180, 193)
            for visual in link.findall("visual"):
                mesh_node = visual.find("geometry/mesh")
                if mesh_node is None:
                    continue
                mesh = trimesh.load_mesh(urdf.parent / mesh_node.get("filename"), process=False)
                vertices = np.asarray(mesh.vertices)
                # 顶点簇平均只用于显示降面，保持毫米量级的网格精度；不改 FK 或动作。
                _, mapping = np.unique(np.round(vertices / .006), axis=0, return_inverse=True)
                count = np.bincount(mapping)
                clustered = np.stack([
                    np.bincount(mapping, weights=vertices[:, k]) / count for k in range(3)
                ], axis=-1)
                faces = mapping[mesh.faces]
                valid = ((faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2])
                         & (faces[:, 1] != faces[:, 2]))
                faces = faces[valid]
                _, unique = np.unique(np.sort(faces, axis=-1), axis=0, return_index=True)
                triangles = clustered[faces[unique]]
                transform = origin(visual.find("origin"))
                scale = np.fromstring(mesh_node.get("scale", "1 1 1"), sep=" ")
                triangles = (triangles * scale) @ transform[:3, :3].T + transform[:3, 3]
                self.meshes.append((name, triangles, np.asarray(color)))

    def forward(self, q, root):
        transforms = {"Trunk": root}
        pending = list(self.joints)
        while pending:
            remaining = []
            for parent, child, offset, index, axis in pending:
                if parent not in transforms:
                    remaining.append((parent, child, offset, index, axis))
                    continue
                transform = transforms[parent] @ offset
                if index >= 0:
                    spin = np.eye(4)
                    spin[:3, :3] = rotation(axis, q[index])
                    transform = transform @ spin
                transforms[child] = transform
            if len(remaining) == len(pending):
                raise ValueError("URDF 存在无法从 Trunk 到达的关节")
            pending = remaining
        return transforms


class Renderer:
    def __init__(self, model, size, direction=(4., -6., 2.7)):
        self.model, self.size = model, size
        forward = -np.asarray(direction)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        self.camera = np.stack((right, up, forward))
        self.center = np.array([.12, -.32, .67])
        self.scale = min(size[0] / 1.85, size[1] / 1.65)

    def project(self, points):
        points = (np.asarray(points) - self.center) @ self.camera.T
        pixels = points[..., :2] * [self.scale, -self.scale]
        pixels += np.array(self.size) / 2
        return pixels, points[..., 2]

    def draw(self, transforms, path=None, target=None, normal=None, ground_center=None):
        width, height = self.size
        canvas = np.full((height, width, 3), (246, 249, 252), dtype=np.uint8)
        gx, gy = (0., 0.) if ground_center is None else np.floor(np.asarray(ground_center) / .2) * .2
        for along in np.arange(-1.4, 1.41, .2):
            for start, end in (([gx+along, gy-1.4, 0], [gx+along, gy+1.4, 0]),
                               ([gx-1.4, gy+along, 0], [gx+1.4, gy+along, 0])):
                line, _ = self.project([start, end])
                cv2.line(canvas, *np.round(line).astype(int), (226, 233, 240), 1, cv2.LINE_AA)
        # 轨迹在网格背后绘制，避免其穿过实体造成深度错觉。
        if path is not None:
            pixels, _ = self.project(path)
            cv2.polylines(canvas, [np.round(pixels).astype(int)], False, (239, 199, 151), 2, cv2.LINE_AA)
        triangles, colors = [], []
        light = np.array([-.4, -.7, 1.4])
        light /= np.linalg.norm(light)
        for name, mesh, color in self.model.meshes:
            transform = transforms[name]
            world = mesh @ transform[:3, :3].T + transform[:3, 3]
            normals = np.cross(world[:, 1]-world[:, 0], world[:, 2]-world[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
            brightness = .48 + .52 * np.maximum(normals @ light, 0)
            triangles.append(world)
            colors.append((color[None] * brightness[:, None]).astype(np.uint8))
        triangles = np.concatenate(triangles)
        colors = np.concatenate(colors)
        pixels, depths = self.project(triangles)
        polygons = np.round(pixels).astype(np.int32)
        for index in np.argsort(depths.mean(axis=1))[::-1]:
            cv2.fillConvexPoly(canvas, polygons[index], tuple(int(v) for v in colors[index]))
        sweet = transforms["racket_sweet_spot"][:3, 3]
        point, _ = self.project([sweet])
        cv2.circle(canvas, tuple(np.round(point[0]).astype(int)), 5, ORANGE, -1, cv2.LINE_AA)
        if target is not None:
            goal, _ = self.project([target])
            gx, gy = np.round(goal[0]).astype(int)
            cv2.circle(canvas, (gx, gy), 8, (68, 158, 146), 2, cv2.LINE_AA)
            cv2.line(canvas, (gx-12, gy), (gx+12, gy), (68, 158, 146), 1, cv2.LINE_AA)
            cv2.line(canvas, (gx, gy-12), (gx, gy+12), (68, 158, 146), 1, cv2.LINE_AA)
        if normal is not None:
            ends, _ = self.project([sweet, sweet + normal * .16])
            cv2.arrowedLine(canvas, *np.round(ends).astype(int), (47, 124, 186), 2, cv2.LINE_AA, tipLength=.24)
        return Image.fromarray(canvas)


def text(image, xy, value, size=24, fill=INK, bold=False):
    ImageDraw.Draw(image).text(xy, value, font=ImageFont.truetype(BOLD if bold else FONT, size), fill=fill)


def run(args):
    reference = torch.load(args.reference, map_location="cpu", weights_only=False)
    dataset = torch.load(args.rollout, map_location="cpu", weights_only=False)
    env = args.env_index
    if not bool(dataset["accepted"][env]) or reference["joint_names"] != dataset["joint_names"]:
        raise ValueError("请选择已验收且与参考关节顺序一致的轨迹")
    args.output.mkdir(parents=True, exist_ok=True)
    model = RobotModel(reference["joint_names"], ROOT / "robots/T1/T1_23dof.urdf")
    q = dataset["joint_pos"][env].numpy()
    root_positions = dataset["root_position"][env].numpy().copy()
    shift = np.array([*root_positions[0, :2], 0.])
    root_positions -= shift
    root_quaternions = dataset["root_quaternion"][env].numpy()
    initial = root_transform(root_positions[0], root_quaternions[0])
    actual, nominal = [], []
    for index in range(len(q)):
        actual.append(model.forward(q[index], root_transform(root_positions[index], root_quaternions[index])))
        nominal.append(model.forward(reference["joint_pos"][index].numpy(), initial))
    actual_tip = np.stack([pose["racket_sweet_spot"][:3, 3] for pose in actual])
    nominal_tip = np.stack([pose["racket_sweet_spot"][:3, 3] for pose in nominal])
    actual_normals = np.stack([pose["racket_sweet_spot"][:3, 0] for pose in actual])
    expected_tip = dataset["sweet_position"][env].numpy() - shift
    position_error = np.linalg.norm(actual_tip-expected_tip, axis=-1)
    normal_error = np.linalg.norm(actual_normals-dataset["racket_normal"][env].numpy(), axis=-1)
    if position_error.max() > .003 or normal_error.max() > .01:
        raise ValueError(f"渲染 FK 与物理日志不一致: {position_error.max()=}, {normal_error.max()=}")
    print(f"FK verified: position max {position_error.max():.7f} m; normal max {normal_error.max():.7f}", flush=True)
    target = initial[:3, :3] @ reference["target_position_root"].numpy() + initial[:3, 3]
    times = reference["time"][:len(q)].numpy()
    frame_times = list(reference["keyframe_time"][:5].numpy()) + [float(times[-1])]
    indices = [int(np.abs(times-t).argmin()) for t in frame_times]
    renderer = Renderer(model, (780, 620))
    sheet = Image.new("RGB", (2400, 1560), "white")
    text(sheet, (40, 18), "人工挥拍 · 物理仿真关键帧", 42, bold=True)
    text(sheet, (40, 82), "同一条实际执行轨迹  /  右臂蓝色 · 球拍橙色 · 绿圈为固定目标  /  无球入门动作", 25)
    for column, (index, stage) in enumerate(zip(indices, STAGES, strict=True)):
        x, y = 10 + (column % 3)*800, 142 + (column // 3)*688
        image = renderer.draw(actual[index], actual_tip, target, actual_normals[index])
        sheet.paste(image, (x, y+42))
        text(sheet, (x+22, y), f"0{column+1}  {stage}    {times[index]:.2f} s", 29, bold=True)
    text(sheet, (40, 1510), "seed 42 · 轨迹 0  |  最后一帧为实际日志的 2.68 s；动作参考结束于 2.70 s", 22)
    sheet.save(args.output / "keyframes_actual.png")
    print("Actual keyframes saved", flush=True)

    small = Renderer(model, (480, 430))
    comparison = Image.new("RGB", (2920, 1200), "white")
    text(comparison, (32, 15), "关键帧对照：参考动作与物理执行", 40, bold=True)
    text(comparison, (32, 78), "上排：人工关节参考，躯干固定在初始位姿    下排：自由身体仿真记录，保留真实姿态偏差", 25)
    for column, (index, stage) in enumerate(zip(indices, STAGES, strict=True)):
        x = 20+column*480
        text(comparison, (x+15, 140), f"{stage}  {times[index]:.2f} s", 26, bold=True)
        for row, (poses, path) in enumerate(((nominal, nominal_tip), (actual, actual_tip))):
            image = small.draw(poses[index], path, target, poses[index]["racket_sweet_spot"][:3, 0])
            comparison.paste(image, (x, 215+row*465))
    text(comparison, (32, 187), "人工参考", 22, fill="#3C7DAB", bold=True)
    text(comparison, (32, 652), "实际执行", 22, fill="#3C7DAB", bold=True)
    text(comparison, (32, 1138), "橙线：整段甜区路径  ·  绿圈：穿越目标  ·  蓝箭头：当前拍面法向  |  这里只演示无球动作", 24)
    comparison.save(args.output / "keyframes_comparison.png")

    animated = Renderer(model, (700, 650))
    frames = []
    video_path = args.output / "swing_slow_motion.mp4"
    # 取全部 50 Hz 物理状态，以 25 fps 播放，即 0.5 倍速度，不插造状态。
    with imageio.get_writer(video_path, fps=25, codec="libx264", macro_block_size=2) as writer:
        for index in range(len(q)):
            frame = Image.new("RGB", (1440, 850), "white")
            text(frame, (24, 10), "人工挥拍 · 参考与实际执行", 35, bold=True)
            text(frame, (24, 66), "0.5 倍速  |  蓝色右臂 · 橙色球拍 · 绿圈目标  |  无球动作", 22)
            for x, poses, path, label in ((10, nominal, nominal_tip, "人工参考"),
                                          (730, actual, actual_tip, "物理执行")):
                frame.paste(animated.draw(poses[index], path, target,
                                         poses[index]["racket_sweet_spot"][:3, 0]), (x, 155))
                text(frame, (x+25, 113), label, 27, bold=True)
            phase = ("准备 / 引拍" if times[index] < frame_times[1] else "加速 / 穿越目标"
                     if times[index] <= frame_times[3] else "恢复" if times[index] < frame_times[4] else "保持")
            text(frame, (960, 16), f"t = {times[index]:.2f} s   {phase}", 26)
            draw = ImageDraw.Draw(frame)
            draw.line((35, 823, 1405, 823), fill="#D7E1EB", width=6)
            draw.line((35, 823, 35+1370*index/(len(q)-1), 823), fill=ORANGE, width=6)
            hit_x = 35+1370*float(reference["hit_time"])/float(times[-1])
            draw.ellipse((hit_x-7, 816, hit_x+7, 830), fill="#449E92")
            writer.append_data(np.asarray(frame))
            if index % 2 == 0:
                frames.append(frame.resize((1008, 595), Image.Resampling.LANCZOS))
            if index % 25 == 0:
                print(f"Animation {index+1}/{len(q)}", flush=True)
    frames[0].save(args.output / "swing_slow_motion.gif", save_all=True, append_images=frames[1:],
                   duration=80, loop=0, optimize=False)
    with (args.output / "keyframes_angles.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        arm = reference["controlled_joints"]
        columns = [reference["joint_names"].index(name) for name in arm]
        writer.writerow(["stage", "time_s", *[f"reference_{name}_rad" for name in arm],
                         *[f"actual_{name}_rad" for name in arm]])
        for stage, index in zip(STAGES, indices, strict=True):
            writer.writerow([stage, float(times[index]), *reference["joint_pos"][index, columns].tolist(),
                             *q[index, columns].tolist()])
    metadata = {
        "reference": str(args.reference), "rollout": str(args.rollout), "environment_index": env,
        "times_s": [float(times[i]) for i in indices], "ball_task": False,
        "fk_max_position_error_m": float(position_error.max()),
        "fk_max_normal_vector_error": float(normal_error.max()),
        "display_mesh_clustering_m": .006, "playback_speed": .5,
        "note": "参考固定初始根位姿；实际姿态由保存的根位置/四元数与全部23关节重建。末帧2.68 s。",
    }
    (args.output / "render_info.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n")
    print(f"Saved to {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--rollout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--env-index", type=int, default=0)
    run(parser.parse_args())
