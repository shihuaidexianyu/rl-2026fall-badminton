"""发球机：给定出手点、目标点和飞行时间，求球的初速度。

球受重力和二次空气阻力 ``-k|v|v``，没有解析解。课程组的 BadmintonLab-Motion 每次发球都用牛顿法打靶求解，
目标点范围固定，所以可以预先解好一批；步法训练的目标点跟着机器人走，每步都可能有球场要发球，
逐次求解太慢。这里在初始化时把问题按“水平距离 × 飞行时间 × 出手高度”预先解成一张速度表，
发球时三线性插值，几乎不花计算。

问题本身只依赖这三个量：水平方向上球沿出手点到目标点的直线飞，阻力只改变速度大小、不改变水平方向。
"""

from __future__ import annotations

import torch


def _rollout(vh: torch.Tensor, vz: torch.Tensor, z0: torch.Tensor, n_steps: torch.Tensor,
             drag_per_mass: float, gravity_z: float, physics_dt: float):
    """二维（水平距离 h、高度 z）按仿真器的方式积分 ``n_steps`` 个物理步，返回 (h, z, 末速度 vz)。

    环境在每个物理步开始时按当前速度算一次力，仿真器再按半隐式欧拉推进：先更新速度，再用新速度更新位置。
    这里逐步复现同样的离散化，所以解出的初速度在仿真里会精确地到达目标点；
    用连续时间的精确积分来解，又快又高的球会差出十几厘米。
    """
    h = torch.zeros_like(vh)
    z = z0.clone()
    u = vh.clone()
    w = vz.clone()
    h_out, z_out, w_out = torch.zeros_like(vh), torch.zeros_like(vh), torch.zeros_like(vh)
    for k in range(1, int(n_steps.max()) + 1):
        speed = torch.sqrt(u * u + w * w)
        u, w = u - drag_per_mass * speed * u * physics_dt, w + (gravity_z - drag_per_mass * speed * w) * physics_dt
        h = h + u * physics_dt
        z = z + w * physics_dt
        done = n_steps == k
        h_out = torch.where(done, h, h_out)
        z_out = torch.where(done, z, z_out)
        w_out = torch.where(done, w, w_out)
    return h_out, z_out, w_out


class FeederTable:
    """预先解好的初速度表。``solve`` 返回球的三维初速度和实际采用的飞行时间。"""

    def __init__(
        self,
        device: torch.device | str,
        drag_per_mass: float,
        gravity_z: float,
        target_height: float,
        distance_range: tuple[float, float] = (2.5, 13.0),
        distance_step: float = 0.05,
        time_range: tuple[float, float] = (0.8, 3.0),
        time_step: float = 0.02,
        start_height_range: tuple[float, float] = (1.6, 2.4),
        start_height_step: float = 0.2,
        physics_dt: float = 0.005,
        newton_iters: int = 10,
    ):
        self.device = torch.device(device)
        self.target_height = float(target_height)
        self.d0, self.dd = float(distance_range[0]), float(distance_step)
        self.t0, self.dt = float(time_range[0]), float(time_step)
        self.z0, self.dz = float(start_height_range[0]), float(start_height_step)
        dist = torch.arange(distance_range[0], distance_range[1] + 1e-6, distance_step, device=self.device)
        time = torch.arange(time_range[0], time_range[1] + 1e-6, time_step, device=self.device)
        height = torch.arange(start_height_range[0], start_height_range[1] + 1e-6, start_height_step, device=self.device)
        self.shape = (len(dist), len(time), len(height))
        D, T, Z = (g.reshape(-1) for g in torch.meshgrid(dist, time, height, indexing="ij"))
        # 飞行时间格点取物理步长的整数倍，到达时刻正好落在某个物理步上
        n = torch.round(T / physics_dt).long()
        args = (drag_per_mass, gravity_z, physics_dt)

        # 初值：不计阻力的抛体速度，水平方向再放大一些补偿阻力
        vh = 1.3 * D / T
        vz = (self.target_height - Z) / T - 0.5 * gravity_z * T
        eps = 1e-2
        for _ in range(newton_iters):
            h0, z0, _ = _rollout(vh, vz, Z, n, *args)
            hh, zh, _ = _rollout(vh + eps, vz, Z, n, *args)
            hv, zv, _ = _rollout(vh, vz + eps, Z, n, *args)
            j00, j10 = (hh - h0) / eps, (zh - z0) / eps
            j01, j11 = (hv - h0) / eps, (zv - z0) / eps
            rh, rz = h0 - D, z0 - self.target_height
            det = j00 * j11 - j01 * j10
            det = torch.where(det.abs() < 1e-8, torch.full_like(det, 1e-8), det)
            vh = vh - ((j11 * rh - j01 * rz) / det).clamp(-5.0, 5.0)
            vz = vz - ((-j10 * rh + j00 * rz) / det).clamp(-5.0, 5.0)
        h_end, z_end, vz_end = _rollout(vh, vz, Z, n, *args)
        residual = torch.sqrt((h_end - D) ** 2 + (z_end - self.target_height) ** 2)
        speed = torch.sqrt(vh * vh + vz * vz)
        # 有效：解收敛、到达时正在下降（这样“下降过参考高度”的时刻就是计划的时刻）、初速度不离谱
        valid = (residual < 0.01) & (vz_end < -0.3) & (vh > 0.0) & (speed < 45.0)
        self.vh = vh.reshape(self.shape)
        self.vz = vz.reshape(self.shape)
        self.valid = valid.reshape(self.shape)
        self.max_residual = float(residual[valid].max()) if bool(valid.any()) else float("nan")
        self.valid_fraction = float(valid.float().mean())

        # 每个（距离, 高度）格子上有效飞行时间的区间，发球时把飞行时间夹进去
        idx = torch.arange(self.shape[1], device=self.device).view(1, -1, 1).expand(self.shape)
        big = self.shape[1]
        self.t_lo = torch.where(self.valid, idx, torch.full_like(idx, big)).amin(dim=1)
        self.t_hi = torch.where(self.valid, idx, torch.full_like(idx, -1)).amax(dim=1)

    def _frac_index(self, value: torch.Tensor, origin: float, step: float, size: int):
        x = ((value - origin) / step).clamp(0.0, size - 1 - 1e-4)
        i = x.floor().long()
        return i, x - i

    def solve(self, start: torch.Tensor, target: torch.Tensor, flight_time: torch.Tensor):
        """start、target 为 (N, 3) 球场局部坐标（target 的高度取表的参考高度），flight_time 为 (N,)。"""
        delta = target[:, :2] - start[:, :2]
        distance = torch.linalg.norm(delta, dim=-1)
        direction = delta / distance.clamp(min=1e-6).unsqueeze(-1)
        nd, nt, nz = self.shape
        idist, fdist = self._frac_index(distance, self.d0, self.dd, nd)
        iz, fz = self._frac_index(start[:, 2], self.z0, self.dz, nz)
        # 把飞行时间夹进最近格子的有效区间
        nearest_d = (idist + (fdist > 0.5).long()).clamp(max=nd - 1)
        nearest_z = (iz + (fz > 0.5).long()).clamp(max=nz - 1)
        lo = self.t_lo[nearest_d, nearest_z]
        hi = self.t_hi[nearest_d, nearest_z]
        t_lo = self.t0 + self.dt * (lo + 1).clamp(max=nt - 1).float()
        t_hi = self.t0 + self.dt * (hi - 1).clamp(min=0).float()
        ok = hi > lo + 2
        flight_time = torch.where(ok, torch.minimum(torch.maximum(flight_time, t_lo), t_hi), flight_time)
        it, ft = self._frac_index(flight_time, self.t0, self.dt, nt)

        def tri(table: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(distance)
            for a, wa in ((idist, 1 - fdist), (idist + 1, fdist)):
                for b, wb in ((it, 1 - ft), (it + 1, ft)):
                    for c, wc in ((iz, 1 - fz), (iz + 1, fz)):
                        out = out + wa * wb * wc * table[a, b, c]
            return out

        vh = tri(self.vh)
        vz = tri(self.vz)
        velocity = torch.cat((direction * vh.unsqueeze(-1), vz.unsqueeze(-1)), dim=-1)
        return velocity, flight_time, ok
