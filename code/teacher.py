"""步法老师：用 11-04 训好的 fw_big 给移动段提供动作标签，供 PipelinePPO 做行为克隆（DAgger 式蒸馏）。

fw_big 在旧步法环境里训练：同一台 T1、同一套执行器（4 Hz、阻尼比 1.5、10–40 ms 延迟）、同样 50 Hz 控制、
同样的动作尺度和关节顺序。它的 189 维观测里有 181 维与本环境 202 维原始观测的前 181 列相同
（朝向、位置、球、本体速度和重力、关节角与动作的 0/1/5 步隔帧历史）。
它没有显式目标：要站的位置 S 藏在来球里，击球参考点 H = S + (0.45, -0.45)，即球下降经过 1.0 m 处。
这里给每条移动命令发一个只存在于老师观测里的虚拟球，飞到 H 的飞行时间取命令剩余时间减
teacher_time_margin（默认 0.3 s），夹到 1.0–2.4 s，再按旧 player_cfg 的写法算回合标志和落点预测。
老师只产生标签，不控制机器人，也不进入奖励。
"""

import torch

HIT_OFFSET = (0.45, -0.45)
HIT_HEIGHT = 1.0
GROUND = 0.03
RELEASE_HEIGHT = 2.0
FORECAST_DT = 0.05
FORECAST_STEPS = 50
GRAVITY = -9.81
TABLE_DISTANCE = (3.0, 13.0, 201)  # 水平距离 m：起点、终点、格数（出手点到击球点最远约 12.5 m）
TABLE_FLIGHT = (1.0, 2.4, 141)  # 飞行时间 s


def ball_step(p, v, dt: float, drag: float):
    """重力加二次阻力 -k|v|v 的一步 RK4，与旧 player_cfg 的落点预测相同。"""
    gravity = torch.zeros_like(v)
    gravity[..., 2] = GRAVITY
    k1 = gravity - drag * v.norm(dim=-1, keepdim=True) * v
    u = v + 0.5 * dt * k1
    k2 = gravity - drag * u.norm(dim=-1, keepdim=True) * u
    u = v + 0.5 * dt * k2
    k3 = gravity - drag * u.norm(dim=-1, keepdim=True) * u
    u = v + dt * k3
    k4 = gravity - drag * u.norm(dim=-1, keepdim=True) * u
    return p + dt * v + dt * dt / 6 * (k1 + k2 + k3), v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def launch_table(drag, device, iterations=30, substeps=40):
    """从 2.0 m 高处出手、flight 秒后在水平距离 D 处降到 1.0 m 的初速度（水平、竖直），按格点用牛顿法解好。"""
    distance = torch.linspace(*TABLE_DISTANCE, device=device)
    flight = torch.linspace(*TABLE_FLIGHT, device=device)
    d, t = (grid.flatten() for grid in torch.meshgrid(distance, flight, indexing="ij"))
    start = torch.zeros(len(d), 3, device=device)
    start[:, 2] = RELEASE_HEIGHT
    hit = torch.stack((d, torch.zeros_like(d), torch.full_like(d, HIT_HEIGHT)), -1)
    dt = (t / substeps)[:, None]

    def land(v):
        p = start
        for _ in range(substeps):
            p, v = ball_step(p, v, dt, drag)
        return p

    # 初值：水平方向只受阻力时 x = ln(1 + k·v0·t)/k；竖直方向按无阻力抛体
    v = torch.zeros_like(start)
    v[:, 0] = torch.expm1(drag * d) / (drag * t)
    v[:, 2] = (HIT_HEIGHT - RELEASE_HEIGHT - 0.5 * GRAVITY * t * t) / t
    for _ in range(iterations):
        p = land(v)
        jac = torch.stack([(land(v + 1e-3 * e) - p) / 1e-3 for e in torch.eye(3, device=device)], -1)
        step = torch.linalg.solve(jac, hit - p)
        # 牛顿步限幅到当前速度的一半，避免强阻力下一步跨出收敛域
        limit = 0.5 * v.norm(dim=-1, keepdim=True).clamp_min(1.0)
        v = v + step * (limit / step.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
    error = (land(v) - hit).norm(dim=-1)
    if not torch.isfinite(error).all() or error.max().item() > 1e-3:
        raise RuntimeError(f"虚拟球速度表没有收敛，最大误差 {error.nan_to_num(float('inf')).max().item():.4f} m")
    return v[:, (0, 2)].reshape(TABLE_DISTANCE[2], TABLE_FLIGHT[2], 2)


def lookup(table, distance, flight):
    """在速度表里双线性插值，返回 (水平速度, 竖直速度)。"""
    def coordinate(x, spec):
        low, high, count = spec
        x = ((x - low) / (high - low) * (count - 1)).clamp(0, count - 1 - 1e-4)
        return x.floor().long(), x - x.floor()

    i, a = coordinate(distance, TABLE_DISTANCE)
    j, b = coordinate(flight, TABLE_FLIGHT)
    a, b = a[:, None], b[:, None]
    return ((1 - a) * (1 - b) * table[i, j] + a * (1 - b) * table[i + 1, j]
            + (1 - a) * b * table[i, j + 1] + a * b * table[i + 1, j + 1])


def rotate(quat, vector, inverse=False):
    """wxyz 四元数旋转向量，inverse 时用共轭；与 isaaclab.utils.math.quat_apply(_inverse) 同一公式。"""
    xyz = -quat[:, 1:] if inverse else quat[:, 1:]
    twice = 2 * torch.cross(xyz, vector, dim=-1)
    return vector + quat[:, :1] * twice + torch.cross(xyz, twice, dim=-1)


def first_crossing(positions, vertical, level: float, descending: bool):
    """外推轨迹第一次到达 level 以下（descending 时还要求正在下降）的位置和时间，同旧 player_cfg。"""
    z = positions[..., 2]
    cond = z <= level
    if descending:
        cond = cond & (vertical <= 0)
    last = z.shape[0] - 1
    steps = torch.arange(last + 1, device=z.device).unsqueeze(1).expand_as(cond)
    index = torch.where(cond, steps, torch.full_like(steps, last)).amin(dim=0)
    found = cond.any(dim=0)
    cols = torch.arange(z.shape[1], device=z.device)
    prev = (index - 1).clamp(min=0)
    z0, z1 = z[prev, cols], z[index, cols]
    interpolate = found & (index > 0) & (z0 > level) & (z0 - z1 > 1e-6)
    frac = torch.where(interpolate, (z0 - level) / (z0 - z1).clamp(min=1e-6), torch.ones_like(z0)).clamp(0, 1)
    point = positions[prev, cols] + frac.unsqueeze(-1) * (positions[index, cols] - positions[prev, cols])
    time = torch.where(index > 0, (prev.to(z.dtype) + frac) * FORECAST_DT, torch.zeros_like(z0))
    return point, time


class VirtualBall:
    """每个环境一个虚拟球：发球前停在对面 (4.5, 0, 2.0)，发出后按阻力模型飞，落地后停住。"""

    def __init__(self, n, device, drag):
        self.drag = drag
        self.table = launch_table(drag, device)
        self.p = torch.zeros(n, 3, device=device)
        self.v = torch.zeros(n, 3, device=device)
        self.served = torch.zeros(n, dtype=torch.bool, device=device)
        self.hit_clock = torch.zeros(n, device=device)
        self.reset(torch.arange(n, device=device))

    def reset(self, ids):
        self.p[ids] = torch.tensor((4.5, 0.0, RELEASE_HEIGHT), device=self.p.device)
        self.v[ids] = 0
        self.served[ids] = False

    def serve(self, ids, stand, clock, flight):
        """对面随机出手点，flight 秒后下降经过 stand + (0.45, -0.45) 的 1.0 m 高处。"""
        k = len(ids)
        start = torch.empty(k, 3, device=self.p.device)
        start[:, 0].uniform_(3.5, 6.0)
        start[:, 1].uniform_(-2.2, 2.2)
        start[:, 2] = RELEASE_HEIGHT
        hit = stand + torch.tensor(HIT_OFFSET, device=stand.device)
        offset = hit - start[:, :2]
        distance = offset.norm(dim=-1)
        speed = lookup(self.table, distance, flight)
        self.p[ids] = start
        self.v[ids] = torch.cat((offset / distance.clamp_min(1e-6)[:, None] * speed[:, :1], speed[:, 1:]), -1)
        self.served[ids] = True
        self.hit_clock[ids] = clock + flight

    def advance(self, dt):
        flying = self.served & (self.p[:, 2] > GROUND)
        p, v = ball_step(self.p, self.v, dt, self.drag)
        self.p = torch.where(flying[:, None], p, self.p)
        self.v = torch.where(flying[:, None], v, torch.where(self.served[:, None], 0.0, self.v))

    def forecast(self, ids):
        """从当前状态外推 2.5 s：击球参考点和落地点的位置、剩余时间。"""
        p, v = self.p[ids], self.v[ids]
        positions, vertical = [p], [v[:, 2]]
        for _ in range(FORECAST_STEPS):
            p, v = ball_step(p, v, FORECAST_DT, self.drag)
            positions.append(p)
            vertical.append(v[:, 2])
        positions, vertical = torch.stack(positions), torch.stack(vertical)
        hit = first_crossing(positions, vertical, HIT_HEIGHT, True)
        land = first_crossing(positions, vertical, GROUND, False)
        return hit, land


class FootworkTeacher:
    """在环境里维护虚拟球，每个控制步给需要移动的环境算 fw_big 的动作；action/mask 供 PipelinePPO 读取。"""

    def __init__(self, path, env):
        n, device = env.num_envs, env.device
        state = torch.load(path, map_location=device, weights_only=False)["model_state_dict"]
        layers = []
        for i in range(5):
            weight = state[f"actor.{2 * i}.weight"]
            linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
            linear.weight.data.copy_(weight)
            linear.bias.data.copy_(state[f"actor.{2 * i}.bias"])
            layers += [linear, torch.nn.ELU()] if i < 4 else [linear]
        self.actor = torch.nn.Sequential(*layers).to(device).eval().requires_grad_(False)
        if self.actor[0].in_features != 189 or self.actor[-1].out_features != 23:
            raise ValueError(f"{path} 不是 189 维观测、23 维动作的 fw_big 存档")
        self.mean = state["actor_obs_normalizer._mean"].to(device)
        self.std = state["actor_obs_normalizer._std"].to(device)
        self.stable = None
        if env.cfg.stability_teacher:
            stable_state = torch.load(env.cfg.stability_teacher, map_location=device, weights_only=False)["model_state_dict"]
            layers = []
            for i in range(5):
                weight = stable_state[f"actor.{2 * i}.weight"]
                linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
                linear.weight.data.copy_(weight)
                linear.bias.data.copy_(stable_state[f"actor.{2 * i}.bias"])
                layers += [linear, torch.nn.ELU()] if i < 4 else [linear]
            self.stable = torch.nn.Sequential(*layers).to(device).eval().requires_grad_(False)
            if self.stable[0].in_features != 206 or self.stable[-1].out_features != 23:
                raise ValueError(f"{env.cfg.stability_teacher} 不是 206 维观测、23 维动作的停稳专家")
        self.distance = env.cfg.teacher_distance
        self.time_margin = env.cfg.teacher_time_margin
        self.ball = VirtualBall(n, device, env.cfg.shuttle_drag_k / env.cfg.shuttle_mass)
        self.uid = torch.full((n,), -1, dtype=torch.long, device=device)
        self.action = torch.zeros(n, 23, device=device)
        self.mask = torch.zeros(n, dtype=torch.bool, device=device)
        # 头部两个关节不参与模仿，其余关节等权
        self.joint_weight = torch.tensor([0.0 if "Head" in name else 1.0 for name in env.robot.joint_names], device=device)

    def reset(self, ids):
        self.ball.reset(ids)
        self.uid[ids] = -1
        self.mask[ids] = False

    def update(self, env, raw_observation, actor_observation=None):
        """在 _reveal_commands 之后、算观测之前调用；raw_observation(env) 返回 202 维未缩放的原始观测。"""
        self.ball.advance(env.step_dt)
        root = env.robot.data.root_pos_w - env.scene.env_origins
        active = (env.issued_commands > 0) & ~env.command_scored & ~env.holding
        new = (active & (env.command_uid != self.uid)).nonzero().flatten()
        if len(new):
            flight = (env.deadline[new] - env.clock[new] - self.time_margin).clamp(*TABLE_FLIGHT[:2])
            self.ball.serve(new, env.stand_target[new], env.clock[new], flight)
            self.uid[new] = env.command_uid[new]
        flying = self.ball.served & (env.clock < self.ball.hit_clock)
        distance = (env.stand_target - root[:, :2]).norm(dim=-1)
        far = active & flying & ~env.require_hit & (env.clock <= env.deadline) & (distance > self.distance)
        ids = far.nonzero().flatten()
        if len(ids):
            obs = self.observation(env, raw_observation(env)[ids], ids, flying[ids])
            self.action[ids] = self.actor((obs - self.mean) / (self.std + 0.01))
        self.mask = far
        if self.stable is not None:
            # 停稳专家也覆盖 ready 后的 holding 和命令结算后的尾巴；只监督远端仍会冲掉近端刹停。
            if actor_observation is None:
                raise ValueError("双专家蒸馏需要 actor_observation 回调")
            stable = (env.issued_commands > 0) & ~env.require_hit & ~far
            ids = stable.nonzero().flatten()
            if len(ids):
                self.action[ids] = self.stable(actor_observation(env)[ids])
            self.mask = far | stable

    def observation(self, env, raw, ids, flying):
        robot = env.robot
        root = robot.data.root_pos_w[ids] - env.scene.env_origins[ids]
        quat = robot.data.root_quat_w[ids]
        ball_p, ball_v = self.ball.p[ids], self.ball.v[ids]
        relative = rotate(quat, inverse=True, vector=ball_p - root)
        relative_velocity = rotate(quat, inverse=True, vector=ball_v - robot.data.root_lin_vel_w[ids])
        turn = torch.stack((flying.float(), (~self.ball.served[ids]).float()), -1)
        (hit, hit_time), (land, land_time) = self.ball.forecast(ids)
        axis = torch.zeros_like(root)
        axis[:, 0] = 1
        heading = rotate(quat, vector=axis)[:, :2]
        heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        delta = hit[:, :2] - root[:, :2]
        forward = heading[:, 0] * delta[:, 0] + heading[:, 1] * delta[:, 1]
        left = -heading[:, 1] * delta[:, 0] + heading[:, 0] * delta[:, 1]
        forecast = torch.stack((forward, left, hit_time, land[:, 0], land[:, 1], land_time), -1)
        return torch.cat((raw[:, 0:5], relative, relative_velocity, raw[:, 11:181], turn, forecast), -1)
