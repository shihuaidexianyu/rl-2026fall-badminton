"""训练和部署共用的指令接收、坐标转换与固定观测尺度。"""

from __future__ import annotations

import math

import torch


def observation_affine(device="cpu", dtype=torch.float32):
    """202维物理量到固定尺度输入的仿射映射；不裁剪倒计时。"""
    scale = torch.ones(202, device=device, dtype=dtype)
    bias = torch.zeros_like(scale)
    scale[2:5] = torch.tensor((1 / 3.35, 1 / 2.59, 1 / 1.8), device=device, dtype=dtype)
    bias[2] = 1.0
    for start in (5, 183, 194):
        scale[start : start + 3] = torch.tensor((1 / 8.5, 1 / 8.5, 1 / 1.8), device=device, dtype=dtype)
    for start in (8, 11, 14, 186, 198):
        scale[start : start + 3] = 1 / 20
    scale[20:89] = 1 / torch.pi
    scale[89:112] = 1 / 20
    scale[192:194] = 1 / 8.5
    scale[197] = 1 / 15
    return scale, bias


def canonical_vector(vector, side):
    """side1绕z旋转180度，不交换左右肢体。"""
    result = vector.clone()
    if side == 1:
        result[..., :2] *= -1
    elif side != 0:
        raise ValueError("side只允许0或1")
    return result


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
        accepted &= torch.isfinite(packet).all(-1) & torch.isfinite(timestamp)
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
