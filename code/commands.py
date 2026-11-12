"""指令接收前端和 202 维原始观测的固定尺度。"""

from __future__ import annotations

import math

import torch


def observation_affine(device="cpu", dtype=torch.float32, version=1):
    """202维物理量到固定尺度输入的仿射映射；不裁剪倒计时。

    version=1 是原始尺度（现有存档都用它）。version=2 参照 legged_gym 让常见取值落在 1 附近：
    第一版里目标点相对位置除以 8.5、躯干线速度和角速度除以 20，判“到位、停稳”用的 0.2 m、
    0.25 m/s、0.5 rad/s 在输入里只剩 0.01–0.03，策略很难分辨。
    """
    scale = torch.ones(202, device=device, dtype=dtype)
    bias = torch.zeros_like(scale)
    scale[2:5] = torch.tensor((1 / 3.35, 1 / 2.59, 1 / 1.8), device=device, dtype=dtype)
    bias[2] = 1.0
    if version == 2:
        scale[5:8] = 0.5  # 球相对位置：预览点最远约 7 m
        scale[8:11] = 0.2  # 球相对速度
        scale[11:14] = 2.0  # 躯干线速度（legged_gym lin_vel 2.0）
        scale[14:17] = 0.5  # 躯干角速度
        scale[20:89] = 1.0  # 关节相对默认姿态的角度（legged_gym dof_pos 1.0）
        scale[89:112] = 1 / 20  # 关节角速度（与 legged_gym dof_vel 0.05 相同）
        scale[183:186] = 1.0  # 甜区相对根节点的位置，约 1 m 以内
        scale[186:189] = 0.2  # 甜区相对速度
        scale[192:197] = 1.0  # 站位与击球点相对位置，单位 m
        scale[197] = 0.25  # 距截止的秒数
        scale[198:201] = 0.1  # 目标 Δv
        return scale, bias
    if version != 1:
        raise ValueError(f"未知的观测尺度版本：{version}")
    for start in (5, 183, 194):
        scale[start : start + 3] = torch.tensor((1 / 8.5, 1 / 8.5, 1 / 1.8), device=device, dtype=dtype)
    for start in (8, 11, 14, 186, 198):
        scale[start : start + 3] = 1 / 20
    scale[20:89] = 1 / torch.pi
    scale[89:112] = 1 / 20
    scale[192:194] = 1 / 8.5
    scale[197] = 1 / 15
    return scale, bias


class CommandFrontend:
    """收到的10维世界坐标包：[站位2、点3、绝对时刻1、Δv3、击球1]。

    包生成器负责传输延迟；本前端拒绝过期task内乱序包，并以收到的新task首包
    初始化，后续只用已收到包进行因果滤波。不会读取环境真实球点/预约。
    """

    def __init__(self, count, device, tau=0.06):
        self.value = torch.zeros((count, 10), device=device)
        self.packet = torch.zeros_like(self.value)
        self.task_id = torch.full((count,), -1, device=device, dtype=torch.long)
        self.packet_time = torch.full((count,), -torch.inf, device=device)
        self.tau = tau

    def receive(self, ids, packet, task_id, timestamp):
        current_task = self.task_id[ids]
        accepted = (task_id > current_task) | ((task_id == current_task) & (timestamp >= self.packet_time[ids]))
        selected = ids[accepted]
        fresh = task_id[accepted] != self.task_id[selected]
        self.packet[selected] = packet[accepted]
        self.value[selected[fresh]] = packet[accepted][fresh]
        self.value[selected, 9] = packet[accepted, 9]
        self.task_id[selected] = task_id[accepted]
        self.packet_time[selected] = timestamp[accepted]
        return accepted

    def advance(self, dt):
        alpha = 1 - math.exp(-dt / self.tau)
        self.value[:, :9] += alpha * (self.packet[:, :9] - self.value[:, :9])

    def reset(self, ids):
        self.task_id[ids] = -1
        self.packet_time[ids] = -torch.inf
        self.value[ids] = 0
        self.packet[ids] = 0
