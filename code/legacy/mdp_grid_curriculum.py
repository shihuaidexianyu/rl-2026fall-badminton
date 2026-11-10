"""“距离 × 时间”网格课程（限时步法用，``curriculum_mode = "grid"``）。

所有球场共用一张网格：横轴是要走的距离，纵轴是球的飞行时间（时间预算）。做法取自 Walk These Ways 的网格课程
（Margolis & Agrawal 2022）：每格一个采样权重，开始时只开放已经会的区域；某格攒够 ``unlock_min_balls`` 个球、
成功率不低于 ``unlock_success`` 时，本格和 8 个相邻格的权重各加 ``unlock_step``，封顶 1，从不下调。所以不会出现
旧课程那种“升级、降级、再升级”的同步振荡，课程会自己找到“来得及”的边界。

每个球的来历（``kind``）：

- ``WEIGHTED``：按权重抽格子（主体）；
- ``REPLAY``：从掌握过的格子里均匀抽，防止遗忘；
- ``INFEASIBLE``：明知做不到的题，预算短于 ``infeasible_ratio`` × 最短可达时间（按假设的速度、加速度上限算）；
- ``STAND``：原地站稳的球（距离不到 0.3 m、时间宽松）。

只有前两类计入网格的成功率统计。这个模块只用 torch，不依赖仿真器，可以单独测试。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

WEIGHTED, REPLAY, INFEASIBLE, STAND = 0, 1, 2, 3
KIND_NAMES = ("weighted", "replay", "infeasible", "stand")


def min_travel_time(distance: torch.Tensor, v_max: float, a_max: float, tolerance: float) -> torch.Tensor:
    """从静止出发、到点停住的最短时间（梯形速度曲线；距离短时是三角形），距离先扣掉到位容差。"""
    d = (distance - tolerance).clamp(min=0.0)
    d_full = v_max * v_max / a_max  # 加速到 v_max 再减速到 0 至少要走的距离
    t_tri = 2.0 * torch.sqrt(d / a_max)
    t_trap = d / v_max + v_max / a_max
    return torch.where(d < d_full, t_tri, t_trap)


class GridCurriculum:
    def __init__(self, cfg, device: torch.device | str):
        self.device = torch.device(device)
        self.d_edges = torch.tensor(cfg.grid_distance_edges, dtype=torch.float32, device=self.device)
        self.t_edges = torch.tensor(cfg.grid_time_edges, dtype=torch.float32, device=self.device)
        self.nd, self.nt = len(self.d_edges) - 1, len(self.t_edges) - 1
        shape = (self.nd, self.nt)
        # 初始开放：本格最短的预算（时间下沿）不短于“本格最远的距离 / v + t0”，即旧课程飞行时间下限之上、已经会的部分
        v0, t0 = cfg.grid_init_floor
        floor = self.d_edges[1:] / float(v0) + float(t0)
        self.weight = (self.t_edges[:-1].unsqueeze(0) >= floor.unsqueeze(1)).float()
        self.balls = torch.zeros(shape, device=self.device)
        self.successes = torch.zeros(shape, device=self.device)
        self.mastered = torch.zeros(shape, dtype=torch.bool, device=self.device)
        # 最近一次评估的成功率（只用于日志和快照）；还没评估过的格子为 nan
        self.rate = torch.full(shape, float("nan"), device=self.device)
        self.total_balls = torch.zeros(shape, device=self.device)
        self.unlock_success = float(cfg.grid_unlock_success)
        self.unlock_min_balls = float(cfg.grid_unlock_min_balls)
        self.unlock_step = float(cfg.grid_unlock_step)
        self.p_replay = float(cfg.grid_replay)
        self.p_infeasible = float(cfg.grid_infeasible)
        self.p_stand = float(cfg.grid_stand)
        self.infeasible_ratio = float(cfg.grid_infeasible_ratio)
        self.tmin_speed = float(cfg.grid_tmin_speed)
        self.tmin_accel = float(cfg.grid_tmin_accel)
        self.tolerance = float(cfg.arrive_tolerance)
        self.stand_time = tuple(float(x) for x in cfg.grid_stand_time)
        self.min_flight = float(cfg.feeder_time_range[0])

    # ------------------------------------------------------------------ 抽题

    def _uniform(self, lo: torch.Tensor | float, hi: torch.Tensor | float, count: int) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(count, device=self.device)

    def sample(self, count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (距离, 飞行时间, 来历)，形状都是 (count,)。"""
        dev = self.device
        u = torch.rand(count, device=dev)
        kind = torch.full((count,), WEIGHTED, dtype=torch.long, device=dev)
        kind = torch.where(u < self.p_stand, torch.full_like(kind, STAND), kind)
        kind = torch.where(
            (u >= self.p_stand) & (u < self.p_stand + self.p_infeasible), torch.full_like(kind, INFEASIBLE), kind
        )
        lo = self.p_stand + self.p_infeasible
        kind = torch.where((u >= lo) & (u < lo + self.p_replay), torch.full_like(kind, REPLAY), kind)

        # 按权重抽格子；掌握过的格子还没有时，回放也按权重抽
        flat = self.weight.flatten()
        cells = torch.multinomial(flat / flat.sum(), count, replacement=True)
        mastered = self.mastered.flatten().nonzero(as_tuple=False).squeeze(-1)
        if len(mastered) > 0:
            pick = mastered[torch.randint(len(mastered), (count,), device=dev)]
            cells = torch.where(kind == REPLAY, pick, cells)
        else:
            kind = torch.where(kind == REPLAY, torch.full_like(kind, WEIGHTED), kind)
        i_d, i_t = cells // self.nt, cells % self.nt
        distance = self._uniform(self.d_edges[i_d], self.d_edges[i_d + 1], count)
        flight = self._uniform(self.t_edges[i_t], self.t_edges[i_t + 1], count)

        # 明知做不到的题：距离取网格范围内，预算取 [最短发球时间, infeasible_ratio × 最短可达时间)
        d_inf = self._uniform(max(float(self.d_edges[1]), self.tolerance + 0.2), float(self.d_edges[-1]), count)
        t_cap = self.infeasible_ratio * min_travel_time(d_inf, self.tmin_speed, self.tmin_accel, self.tolerance)
        possible = t_cap > self.min_flight + 0.02
        t_inf = self._uniform(torch.full_like(t_cap, self.min_flight), t_cap, count)
        use_inf = (kind == INFEASIBLE) & possible
        kind = torch.where((kind == INFEASIBLE) & ~possible, torch.full_like(kind, WEIGHTED), kind)
        distance = torch.where(use_inf, d_inf, distance)
        flight = torch.where(use_inf, t_inf, flight)

        # 原地站稳
        stand = kind == STAND
        distance = torch.where(stand, self._uniform(0.0, min(0.3, self.tolerance), count), distance)
        flight = torch.where(stand, self._uniform(self.stand_time[0], self.stand_time[1], count), flight)
        return distance, flight, kind

    # ------------------------------------------------------------------ 统计与解锁

    def cell_index(self, distance: torch.Tensor, flight: torch.Tensor) -> torch.Tensor:
        """按实际的距离和飞行时间归格（超出范围的归到边上的格子）。"""
        i_d = torch.bucketize(distance, self.d_edges[1:-1], right=True).clamp(0, self.nd - 1)
        i_t = torch.bucketize(flight, self.t_edges[1:-1], right=True).clamp(0, self.nt - 1)
        return i_d * self.nt + i_t

    def record(self, cells: torch.Tensor, success: torch.Tensor):
        """记一批结算的球（只传计入统计的球）。"""
        if len(cells) == 0:
            return
        ones = torch.ones_like(cells, dtype=torch.float32)
        self.balls.view(-1).index_add_(0, cells, ones)
        self.successes.view(-1).index_add_(0, cells, success.float())
        self.total_balls.view(-1).index_add_(0, cells, ones)

    def update(self) -> int:
        """评估攒够球的格子：达标的格子连同 8 个相邻格加权重，并记为掌握过。返回这次解锁的格子数。"""
        ready = self.balls >= self.unlock_min_balls
        if not bool(ready.any()):
            return 0
        rate = self.successes / self.balls.clamp(min=1.0)
        self.rate.copy_(torch.where(ready, rate, self.rate))
        good = ready & (rate >= self.unlock_success) & (self.weight > 0)
        self.mastered |= good
        if bool(good.any()):
            grow = F.max_pool2d(good.float()[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
            self.weight.copy_((self.weight + self.unlock_step * grow).clamp(max=1.0))
        self.balls.copy_(torch.where(ready, torch.zeros_like(self.balls), self.balls))
        self.successes.copy_(torch.where(ready, torch.zeros_like(self.successes), self.successes))
        return int(good.sum())

    # ------------------------------------------------------------------ 日志

    def log(self) -> dict[str, float]:
        out = {
            "Footwork/grid/unlocked_frac": float((self.weight > 0).float().mean()),
            "Footwork/grid/mastered_frac": float(self.mastered.float().mean()),
        }
        t_lo = self.t_edges[:-1]
        for i in range(self.nd):
            name = f"d{float(self.d_edges[i]):g}-{float(self.d_edges[i + 1]):g}"
            open_t = t_lo[self.weight[i] > 0]
            if len(open_t):
                out[f"Footwork/grid/frontier_T/{name}"] = float(open_t.min())
            good_t = t_lo[torch.nan_to_num(self.rate[i], nan=0.0) >= self.unlock_success]
            if len(good_t):
                out[f"Footwork/grid/T80/{name}"] = float(good_t.min())
        return out

    def snapshot(self) -> dict:
        """整张网格的状态（列表），写快照文件、画热图用。"""
        return {
            "distance_edges": self.d_edges.tolist(),
            "time_edges": self.t_edges.tolist(),
            "weight": self.weight.tolist(),
            "rate": [[None if v != v else round(v, 4) for v in row] for row in self.rate.tolist()],
            "mastered": self.mastered.tolist(),
            "total_balls": self.total_balls.tolist(),
        }
