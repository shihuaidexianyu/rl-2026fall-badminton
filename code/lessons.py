"""课程表、目标采样和命令时限；训练与评测共用。"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

import torch

BOUNDS = (-6.55, -1.25, -2.44, 2.44)
DIAMETER = math.hypot(BOUNDS[1] - BOUNDS[0], BOUNDS[3] - BOUNDS[2])


@dataclass(frozen=True)
class Lesson:
    name: str
    distance: tuple = (0.0, 0.0)
    pose: float = 0.0
    yaw: float = 0.0
    windows: tuple = (0.8, 0.1, 0.1)
    hit_fraction: float = 0.0
    heights: tuple = (1.0, 1.0)
    azimuth: float = 0.0
    speeds: tuple = (8.0, 8.0)
    direction_required: bool = False
    magnitude_required: bool = False
    legal_required: bool = False
    noise: float = 0.0
    commands: int = 2


# 移动和击球技能课（S1a–S4）不抽 20–60 s 的长保持：长保持由 S0 和末段课负责。
# 长保持会放大“迈步摔倒”的代价（摔倒后整段保持奖励都拿不到），让策略宁可原地不动。
SKILL_WINDOWS = (0.9, 0.1, 0.0)

LESSONS = (
    Lesson("S0a_default"),
    Lesson("S0b_persistent", pose=1.0, yaw=math.pi, windows=(0.4, 0.3, 0.3)),
    Lesson("S1a_near", (0.25, 0.5), 1.0, math.pi, SKILL_WINDOWS, commands=1),
    Lesson("S1b_medium", (0.1, 2.0), 1.0, math.pi, SKILL_WINDOWS),
    Lesson("S1c_court", (0.1, DIAMETER), 1.0, math.pi, SKILL_WINDOWS),
    Lesson("S2a_contact", (0.0, 0.0), 1.0, 0.26, windows=SKILL_WINDOWS, hit_fraction=0.5, noise=0.05),
    Lesson("S2b_height_low", (0.1, 0.5), 1.0, 0.5, windows=SKILL_WINDOWS, hit_fraction=0.6, heights=(0.75, 1.15), noise=0.1),
    Lesson("S2c_height_high", (0.1, 0.5), 1.0, 0.8, windows=SKILL_WINDOWS, hit_fraction=0.6, heights=(0.7, 1.65), noise=0.1),
    Lesson(
        "S3a_direction10",
        (0.1, 0.5),
        1.0,
        0.8,
        windows=SKILL_WINDOWS,
        hit_fraction=0.6,
        heights=(0.8, 1.5),
        azimuth=10.0,
        direction_required=True,
        noise=0.1,
    ),
    Lesson(
        "S3b_direction20",
        (0.1, 1.0),
        1.0,
        1.0,
        windows=SKILL_WINDOWS,
        hit_fraction=0.6,
        heights=(0.7, 1.65),
        azimuth=20.0,
        direction_required=True,
        noise=0.15,
    ),
    Lesson(
        "S3c_direction35",
        (0.1, 1.5),
        1.0,
        1.0,
        windows=SKILL_WINDOWS,
        hit_fraction=0.6,
        heights=(0.7, 1.65),
        azimuth=35.0,
        direction_required=True,
        noise=0.2,
    ),
    Lesson(
        "S4_impulse_legal",
        (0.1, 1.5),
        1.0,
        1.0,
        windows=SKILL_WINDOWS,
        hit_fraction=0.6,
        heights=(0.7, 1.65),
        azimuth=35.0,
        speeds=(5.0, 12.0),
        direction_required=True,
        magnitude_required=True,
        legal_required=True,
        noise=0.25,
    ),
    Lesson(
        "S5a_move_hit",
        (0.1, 3.0),
        1.0,
        math.pi,
        hit_fraction=0.6,
        heights=(0.7, 1.65),
        azimuth=35.0,
        speeds=(5.0, 16.0),
        direction_required=True,
        magnitude_required=True,
        legal_required=True,
        noise=0.3,
    ),
    Lesson(
        "S5b_court_hit",
        (0.1, DIAMETER),
        1.0,
        math.pi,
        hit_fraction=0.6,
        heights=(0.7, 1.65),
        azimuth=35.0,
        speeds=(5.0, 20.0),
        direction_required=True,
        magnitude_required=True,
        legal_required=True,
        noise=0.4,
    ),
    Lesson(
        "S6a_noise",
        (0.1, DIAMETER),
        1.0,
        math.pi,
        (0.4, 0.3, 0.3),
        0.6,
        (0.7, 1.65),
        35.0,
        (5.0, 25.0),
        True,
        True,
        True,
        0.5,
    ),
    Lesson(
        "S6b_continuous",
        (0.1, DIAMETER),
        1.0,
        math.pi,
        (0.3, 0.3, 0.4),
        1.0,
        (0.7, 1.65),
        35.0,
        (5.0, 30.0),
        True,
        True,
        True,
        1.0,
        commands=3,
    ),
)

def lesson_table(device):
    """把课程表按字段转成张量，用 table.<字段>[env.lesson] 逐环境查当前课的参数。"""
    columns = dict(
        pose=[lesson.pose for lesson in LESSONS],
        yaw=[lesson.yaw for lesson in LESSONS],
        windows=[lesson.windows for lesson in LESSONS],
        hit_fraction=[lesson.hit_fraction for lesson in LESSONS],
        commands=[lesson.commands for lesson in LESSONS],
        height_low=[lesson.heights[0] for lesson in LESSONS],
        height_high=[lesson.heights[1] for lesson in LESSONS],
        noise=[lesson.noise for lesson in LESSONS],
        azimuth=[lesson.azimuth for lesson in LESSONS],
        speed_low=[lesson.speeds[0] for lesson in LESSONS],
        speed_high=[lesson.speeds[1] for lesson in LESSONS],
        direction_required=[lesson.direction_required for lesson in LESSONS],
        magnitude_required=[lesson.magnitude_required for lesson in LESSONS],
        legal_required=[lesson.legal_required for lesson in LESSONS],
    )
    return SimpleNamespace(**dict((name, torch.tensor(values, device=device)) for name, values in columns.items()))


def motion_reference(distance):
    d = torch.as_tensor(distance)
    t = torch.where(d <= 1.5, 2 * torch.sqrt(d / 6), d / 3 + 0.5)
    return t + 0.34


def time_budget(distance, category, fraction):
    lower = torch.tensor((1.05, 1.35, 3.0), device=distance.device)[category]
    upper = torch.tensor((1.35, 3.0, 8.0), device=distance.device)[category]
    return torch.ceil(motion_reference(distance) * (lower + fraction * (upper - lower)) / 0.02) * 0.02


def points(count, device):
    """场内 6x6 格分层采样站位：内部/边缘/角格按 50/30/20。"""
    kinds = torch.multinomial(torch.tensor((0.5, 0.3, 0.2), device=device), count, True)
    groups = [[], [], []]
    for x in range(6):
        for y in range(6):
            groups[int(x in (0, 5)) + int(y in (0, 5))].append(x * 6 + y)
    cell = torch.empty(count, device=device, dtype=torch.long)
    for k, group in enumerate(groups):
        ids = (kinds == k).nonzero().flatten()
        cell[ids] = torch.tensor(group, device=device)[torch.randint(len(group), (len(ids),), device=device)]
    unit = (torch.stack((cell // 6, cell % 6), -1) + torch.rand(count, 2, device=device)) / 6
    lo = torch.tensor((BOUNDS[0], BOUNDS[2]), device=device)
    width = torch.tensor((BOUNDS[1] - BOUNDS[0], BOUNDS[3] - BOUNDS[2]), device=device)
    return lo + unit * width, cell


def targets(start, upper, return_recovery=False, lower=0.1):
    """按当前起点可行距离发行，不把中央不可能的对角线题缩成已完成长距。"""
    n = len(start)
    dev = start.device
    corners = torch.tensor([(x, y) for x in BOUNDS[:2] for y in BOUNDS[2:]], device=dev)
    far = (start[:, None] - corners).norm(dim=-1).amax(-1) - 0.015
    upper = torch.minimum(torch.full_like(far, float(upper)), far)
    nearest = start.clone()
    nearest[:, 0] = nearest[:, 0].clamp(BOUNDS[0] + 0.002, BOUNDS[1] - 0.002)
    nearest[:, 1] = nearest[:, 1].clamp(BOUNDS[2] + 0.002, BOUNDS[3] - 0.002)
    minimum = (nearest - start).norm(dim=-1)
    recovery = (minimum > upper) | (upper < lower)

    # 每个距离阶梯均保留短距；最远组只在可行起点发行。
    group = torch.multinomial(torch.tensor((0.3, 0.35, 0.35), device=dev), n, True)
    lo = torch.where(
        group == 0, 0.1, torch.where(group == 1, torch.minimum(upper * 0.4, torch.ones_like(upper) * 0.5), upper * 0.65)
    )
    hi = torch.where(
        group == 0,
        torch.minimum(upper, torch.ones_like(upper) * 0.5),
        torch.where(group == 1, torch.maximum(lo, upper * 0.65), upper),
    )
    lo = torch.maximum(lo, minimum + 0.001)
    lo = torch.maximum(lo, torch.full_like(lo, float(lower)))
    hi = torch.maximum(lo, hi)
    radius = lo + (hi - lo) * torch.rand(n, device=dev)
    result = torch.empty_like(start)
    result[recovery] = nearest[recovery]
    pending = ~recovery
    for _ in range(32):
        ids = pending.nonzero().flatten()
        a = torch.rand(len(ids), device=dev) * 2 * math.pi
        p = start[ids] + radius[ids, None] * torch.stack((a.cos(), a.sin()), -1)
        good = (p[:, 0] >= BOUNDS[0]) & (p[:, 0] <= BOUNDS[1]) & (p[:, 1] >= BOUNDS[2]) & (p[:, 1] <= BOUNDS[3])
        result[ids[good]] = p[good]
        pending[ids[good]] = False
    ids = pending.nonzero().flatten()
    if len(ids):
        a = torch.arange(1024, device=dev) * 2 * math.pi / 1024
        p = start[ids, None] + radius[ids, None, None] * torch.stack((a.cos(), a.sin()), -1)
        good = (
            (p[:, :, 0] >= BOUNDS[0])
            & (p[:, :, 0] <= BOUNDS[1])
            & (p[:, :, 1] >= BOUNDS[2])
            & (p[:, :, 1] <= BOUNDS[3])
        )
        possible = good.any(-1)
        failed = ids[~possible]
        result[failed] = nearest[failed]
        recovery[failed] = True
        ids = ids[possible]
        good = good[possible]
        p = p[possible]
        if len(ids):
            pick = torch.multinomial(good.float(), 1).flatten()
            result[ids] = p[torch.arange(len(ids), device=dev), pick]
    return (result, recovery) if return_recovery else result


def legal_delta_v(strike, incoming, mass=0.00519, drag=0.00110, gravity_z=-9.81, prefer_easy=False):
    """与 player_cfg 相同的确定性合法出球候选；返回期望出球速度减去预测来速。"""
    n, device = strike.shape[0], strike.device
    speeds = torch.tensor((6.0, 8.0, 10.0, 12.0, 16.0, 20.0), device=device)
    elevations = torch.tensor((0.2, 0.4, 0.65, 0.9), device=device)
    speed, elevation = torch.meshgrid(speeds, elevations, indexing="ij")
    speed, elevation = speed.flatten(), elevation.flatten()
    azimuth = torch.atan2(-strike[:, 1], 3.5 - strike[:, 0]).clamp(-math.radians(35), math.radians(35))
    direction = torch.stack(
        (
            elevation.cos()[None] * azimuth[:, None].cos(),
            elevation.cos()[None] * azimuth[:, None].sin(),
            elevation.sin()[None].expand(n, -1),
        ),
        dim=-1,
    )
    outgoing = speed[None, :, None] * direction
    count = outgoing.shape[1]
    position = strike[:, None].expand(-1, count, -1).reshape(-1, 3)
    velocity = outgoing.reshape(-1, 3)
    positions = [position]
    gravity = torch.tensor((0.0, 0.0, gravity_z), device=device)
    for _ in range(150):
        k1 = gravity - drag / mass * velocity.norm(dim=-1, keepdim=True) * velocity
        u = velocity + 0.01 * k1
        k2 = gravity - drag / mass * u.norm(dim=-1, keepdim=True) * u
        u = velocity + 0.01 * k2
        k3 = gravity - drag / mass * u.norm(dim=-1, keepdim=True) * u
        u = velocity + 0.02 * k3
        k4 = gravity - drag / mass * u.norm(dim=-1, keepdim=True) * u
        position = position + 0.02 * velocity + 0.02**2 / 6 * (k1 + k2 + k3)
        velocity = velocity + 0.02 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        positions.append(position)
    positions = torch.stack(positions).reshape(151, n, count, 3)
    active = torch.ones((n, count), dtype=torch.bool, device=device)
    crossed = torch.zeros_like(active)
    bad = torch.zeros_like(active)
    landed = torch.zeros_like(active)
    land = torch.zeros((n, count, 2), device=device)
    for index in range(150):
        old, new = positions[index], positions[index + 1]
        cross = active & (old[..., 0] < 0) & (new[..., 0] >= 0)
        fraction = (-old[..., 0] / (new[..., 0] - old[..., 0]).clamp_min(1e-9)).clamp(0, 1)
        at = old + fraction[..., None] * (new - old)
        net = 1.524 + (1.55 - 1.524) * at[..., 1].abs() / 3.05
        bad |= cross & (at[..., 2] < net + 0.04)
        crossed |= cross
        bad |= active & ((new[..., 0].abs() > 6.65) | (new[..., 1].abs() > 2.54))
        ground = active & (new[..., 2] <= 0.03)
        valid_ground = ground & crossed & (new[..., 0] > 0) & ~bad
        landed |= valid_ground
        land = torch.where(valid_ground[..., None], new[..., :2], land)
        active &= ~(ground | bad)
        if not bool(active.any()):
            break
    score = (land[..., 0] - 3.5).square() + land[..., 1].square() + 0.002 * speed[None]
    if prefer_easy:
        # 正式发球先学最容易的合法过网，不为靠近对方底线额外要求很大的挥拍冲量。
        score = (outgoing - incoming[:, None]).norm(dim=-1)
    chosen = torch.where(landed, score, torch.full_like(score, torch.inf)).argmin(dim=1)
    selected = outgoing[torch.arange(n, device=device), chosen]
    fallback = torch.tensor((8.0, 0.0, 3.0), device=device)
    selected = torch.where(landed.any(dim=1)[:, None], selected, fallback.expand(n, -1))
    return selected - incoming


def official_serve_plan(half_length, mass=0.00519, drag=0.00110, gravity_z=-9.81, device="cpu"):
    """官方固定开球：2.2 m 静止落球，预测首次下降经过 1 m 的点、时刻和来速。

    与 player_cfg 的 20 ms RK4 外推及线性插值保持一致；返回值不带 batch 维。
    """
    start = torch.tensor((-0.5 * half_length + 0.8, 0.0, 2.2), device=device)
    position = start.clone()
    velocity = torch.zeros(3, device=device)
    positions, velocities = [position], [velocity]
    gravity = torch.tensor((0.0, 0.0, gravity_z), device=device)
    for _ in range(150):
        k1 = gravity - drag / mass * velocity.norm() * velocity
        u = velocity + 0.01 * k1
        k2 = gravity - drag / mass * u.norm() * u
        u = velocity + 0.01 * k2
        k3 = gravity - drag / mass * u.norm() * u
        u = velocity + 0.02 * k3
        k4 = gravity - drag / mass * u.norm() * u
        position = position + 0.02 * velocity + 0.02**2 / 6 * (k1 + k2 + k3)
        velocity = velocity + 0.02 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        positions.append(position)
        velocities.append(velocity)
    positions, velocities = torch.stack(positions), torch.stack(velocities)
    descending = (positions[:, 2] <= 1.0) & (velocities[:, 2] <= 0)
    if not descending.any():
        raise RuntimeError("官方落球在 3 s 预测窗口内没有经过 1 m 击球高度")
    index = descending.nonzero()[0, 0]
    previous = (index - 1).clamp_min(0)
    z0, z1 = positions[previous, 2], positions[index, 2]
    fraction = ((z0 - 1.0) / (z0 - z1).clamp_min(1e-6)).clamp(0, 1) if index > 0 else torch.tensor(0.0, device=device)
    strike = positions[previous] + fraction * (positions[index] - positions[previous])
    incoming = velocities[previous] + fraction * (velocities[index] - velocities[previous])
    hit_time = (previous + fraction) * 0.02
    stand = torch.stack((strike[0] - 0.4, strike[1] + 0.4))
    delta_v = legal_delta_v(strike[None], incoming[None], mass, drag, gravity_z, prefer_easy=True)[0]
    return SimpleNamespace(
        start=start, strike=strike, stand=stand, hit_time=hit_time, incoming=incoming, delta_v=delta_v
    )


@torch.jit.script
def incoming_flight(velocity: torch.Tensor, mass: float = 0.00519, drag: float = 0.00110,
                    dt: float = 0.001, gravity: float = -9.81) -> tuple[torch.Tensor, torch.Tensor]:
    """释放后 0.23 s 的位移和来速，与训练球的半隐式积分一致。"""
    position = torch.zeros_like(velocity)
    velocity = velocity.clone()
    for _ in range(int(round(0.23 / dt))):
        acceleration = -drag / mass * torch.linalg.vector_norm(velocity, dim=-1, keepdim=True) * velocity
        acceleration[:, 2] += gravity
        velocity = velocity + acceleration * dt
        position = position + velocity * dt
    return position, velocity


def ballistic_valid(position, delta_v, mass=0.00519, drag=0.00110, dt=0.001, incoming=None):
    """只筛选请求可行性；实际球始终由1ms物理执行。考虑下落来速。"""
    import numpy as np

    p = position.detach().cpu().numpy().astype(np.float64).copy()
    v = delta_v.detach().cpu().numpy().astype(np.float64).copy()
    if incoming is None:
        vz = 0.0
        for _ in range(230):
            vz += (-9.81 - drag / mass * abs(vz) * vz) * 0.001
        v[:, 2] += vz
    else:
        v += incoming.detach().cpu().numpy()
    active = np.ones(len(p), dtype=bool)
    crossed = np.zeros(len(p), dtype=bool)
    bad = np.zeros(len(p), dtype=bool)
    landed = np.zeros(len(p), dtype=bool)
    for _ in range(round(4 / dt)):
        old = p.copy()
        v += (-drag / mass * np.linalg.norm(v, axis=-1, keepdims=True) * v + np.array((0.0, 0.0, -9.81))) * dt
        p += v * dt
        cross = active & (old[:, 0] < 0) & (p[:, 0] >= 0)
        f = -old[:, 0] / np.maximum(p[:, 0] - old[:, 0], 1e-9)
        at = old + (p - old) * f[:, None]
        net = 1.524 + (1.55 - 1.524) * np.abs(at[:, 1]) / 3.05
        bad |= cross & (at[:, 2] < net + 0.04)
        crossed |= cross
        bad |= active & ((np.abs(p[:, 0]) > 6.65) | (np.abs(p[:, 1]) > 2.54))
        hit_ground = active & (p[:, 2] <= 0.03)
        landed |= hit_ground & crossed & (p[:, 0] > 0) & ~bad
        active &= ~(hit_ground | bad)
        if not active.any():
            break
    return torch.as_tensor(landed & ~bad, device=position.device)
