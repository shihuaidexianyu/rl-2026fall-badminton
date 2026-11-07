"""连续到位专项考题：固定 A，随后揭晓八方向/原地 B；失败和摔倒均保留在分母。"""

import math

import torch

from .continuation_env import FootworkContinuationEnv
from .continuation_metrics import record_exam_resets
from .footwork_eval import CENTER, DIRECTION_NAMES, DIRECTIONS_DEG


def build_continuation_plan(repeats=4, compact=False):
    rows, labels = [], []
    approaches = list(zip(DIRECTIONS_DEG, DIRECTION_NAMES))
    departures = list(zip(DIRECTIONS_DEG, DIRECTION_NAMES)) + [(None, "原地")]
    distances = [(0.5, 1.2), (1.0, 1.5), (2.0, 2.0)]
    gaps = [0.2, 0.5, 1.0]
    if compact:
        approaches = approaches[::2]
        distances = [(1.0, 1.5)]
        gaps = [0.2, 1.0]
    for approach, approach_name in approaches:
        for gap in gaps:
            for distance, budget in distances:
                for turn, turn_name in departures:
                    labels.append(
                        {
                            "approach_deg": approach,
                            "approach": approach_name,
                            "turn_deg": turn,
                            "turn": turn_name,
                            "gap_s": gap,
                            "distance_m": distance if turn is not None else 0.0,
                            "budget_s": budget,
                        }
                    )
                    for _ in range(repeats):
                        rows.append(
                            [
                                len(labels) - 1,
                                approach,
                                0 if turn is None else turn,
                                gap,
                                0 if turn is None else distance,
                                budget,
                            ]
                        )
    return {"rows": torch.tensor(rows), "conditions": labels, "repeats": repeats, "compact": compact}


class ContinuationEvalEnv(FootworkContinuationEnv):
    def __init__(self, cfg, plan, **kwargs):
        self._plan = plan
        self._exam_running = False
        super().__init__(cfg, **kwargs)
        self.exam_plan = plan["rows"].to(self.device)
        n = self.num_envs
        self.exam_stage = torch.zeros(n, dtype=torch.long, device=self.device)
        self.exam_done = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.exam_fell = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.exam_seen = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.exam_ok = torch.zeros_like(self.exam_seen)
        self.exam_valid = torch.zeros_like(self.exam_seen)
        self.exam_lead = torch.zeros((n, 2), device=self.device)
        self.exam_budget = torch.zeros_like(self.exam_lead)
        self.exam_energy = torch.zeros(n, device=self.device)
        self.exam_racket_sum = torch.zeros((n, 3), device=self.device)
        self.exam_racket_sq = torch.zeros(n, device=self.device)
        self.exam_racket_count = torch.zeros(n, device=self.device)
        self.exam_racket_std = torch.zeros((n, 2), device=self.device)
        self.exam_racket_std.fill_(float("nan"))
        self.exam_racket_distance = torch.full((n, 2), float("nan"), device=self.device)
        self.exam_branch_state = torch.zeros((n, 52), device=self.device)
        self._sweet_id = self._robot.find_bodies("racket_sweet_spot")[0][0]

    def begin_exam(self):
        self.exam_stage.zero_()
        self.exam_done.zero_()
        self.exam_fell.zero_()
        self.exam_seen.zero_()
        self.exam_ok.zero_()
        self.exam_valid.zero_()
        self.exam_lead.zero_()
        self.exam_budget.zero_()
        self.exam_energy.zero_()
        self.exam_racket_sum.zero_()
        self.exam_racket_sq.zero_()
        self.exam_racket_count.zero_()
        self.exam_racket_std.fill_(float("nan"))
        self.exam_racket_distance.fill_(float("nan"))
        self.exam_branch_state.zero_()
        self._exam_running = True

    def _reset_idx(self, env_ids):
        running = self._exam_running
        if running and len(env_ids):
            ids = torch.as_tensor(env_ids, device=self.device)
            # A ball may be marked successful at its crossing time and the robot
            # can still fall in that same control step. Record the fall even if
            # _record_success has already marked the trial complete.
            record_exam_resets(ids, self.reset_terminated, self.exam_done, self.exam_fell)
        super()._reset_idx(env_ids)
        if not hasattr(self, "exam_plan"):
            return
        ids = torch.as_tensor(env_ids, device=self.device)
        if running:
            self.next_launch_time[ids] = float("inf")
            return
        # 同一入场方向的所有分支从相同姿态出发。固定执行器延迟用于分支对照；原随机延迟另由原考题验收。
        angle = self.exam_plan[ids, 1] * math.pi / 180
        offset = 0.5 * torch.stack((angle.cos(), angle.sin()), dim=-1)
        state = self._robot.data.default_root_state[ids].clone()
        state[:, :2] = torch.tensor(CENTER, device=self.device) - offset + self.scene.env_origins[ids, :2]
        state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        state[:, 7:] = 0
        self._robot.write_root_state_to_sim(state, env_ids=ids)

    def _launch(self, ids, base_xy):
        ids = ids[~self.exam_done[ids]]
        if not len(ids):
            return
        before = self.exam_stage[ids]
        second = before == 1
        theta = (self.exam_plan[ids, 1] + torch.where(second, self.exam_plan[ids, 2], 0)) * math.pi / 180
        distance = torch.where(second, self.exam_plan[ids, 4], 1.0)
        budget = torch.where(second, self.exam_plan[ids, 5], 1.5)
        # A 目标按初始站位定义；B 按实际启动位置定义，保持同距离比较。
        stand = base_xy[ids] + distance.unsqueeze(-1) * torch.stack((theta.cos(), theta.sin()), dim=-1)
        self.sequence_stage[ids] = torch.where(second, 2, 1)
        self.pending_second[ids] = False
        self.exam_stage[ids] += 1
        self._fire(ids, base_xy, torch.zeros_like(ids), stand, budget)
        self.exam_racket_sum[ids] = 0
        self.exam_racket_sq[ids] = 0
        self.exam_racket_count[ids] = 0
        b = ids[second]
        if len(b):
            self.exam_branch_state[b] = torch.cat(
                (
                    self._robot.data.root_lin_vel_b[b],
                    self._robot.data.root_ang_vel_b[b],
                    self._robot.data.joint_pos[b],
                    self._robot.data.joint_vel[b],
                ),
                dim=-1,
            )

    def _record_success(self, counted, success):
        # 不调用训练课程；记录原判定以及球拍在同一准备窗口内的位置波动。
        crossed = (self.ball_state == self.INCOMING) & (self.ball_clock >= self.cross_time)
        ids = crossed.nonzero(as_tuple=False).squeeze(-1)
        col = (self.exam_stage[ids] - 1).clamp(min=0, max=1)
        self.exam_seen[ids, col] = True
        self.exam_valid[ids, col] = counted[ids]
        self.exam_ok[ids, col] = success[ids] & counted[ids]
        self.exam_lead[ids, col] = self.arrive_lead[ids]
        self.exam_budget[ids, col] = self.launch_flight[ids]
        n = self.exam_racket_count[ids].clamp(min=1)
        variance = self.exam_racket_sq[ids] / n - (self.exam_racket_sum[ids] / n.unsqueeze(-1)).square().sum(-1)
        self.exam_racket_std[ids, col] = torch.where(n >= 5, variance.clamp(min=0).sqrt(), float("nan"))
        sweet_spot = self._robot.data.body_pos_w[ids, self._sweet_id] - self.scene.env_origins[ids]
        target = torch.cat(
            (
                self.hit_point[ids],
                torch.full_like(self.hit_point[ids, :1], float(self.cfg.hit_ref_height)),
            ),
            dim=-1,
        )
        self.exam_racket_distance[ids, col] = torch.linalg.vector_norm(sweet_spot - target, dim=-1)
        first = ids[col == 0]
        second = ids[col == 1]
        self.first_success[first] = self.exam_ok[first, 0]
        self.exam_done[second] = True

    def _update_ball(self):
        active = ~self.exam_done
        self.exam_energy += (
            (self._robot.data.applied_torque * self._robot.data.joint_vel).abs().sum(-1) * self.step_dt * active
        )
        incoming = self.ball_state == self.INCOMING
        window = incoming & (self.cross_time - self.ball_clock <= self.ready_delta + 1.0e-6) & active
        # 用场地局部坐标避免远处球场的巨大坐标造成方差消减误差。
        pos = self._robot.data.body_pos_w[:, self._sweet_id] - self.scene.env_origins
        self.exam_racket_sum += pos * window.unsqueeze(-1)
        self.exam_racket_sq += pos.square().sum(-1) * window
        self.exam_racket_count += window
        super()._update_ball()
        crossed_a = self.arrive_event & (self.exam_stage == 1)
        self.next_launch_time[crossed_a] = self.ball_clock[crossed_a] + self.exam_plan[crossed_a, 3]
        self.next_launch_time[self.exam_done] = float("inf")

    def result_rows(self):
        self._exam_running = False
        return {
            key: getattr(self, "exam_" + key).detach().cpu()
            for key in (
                "ok",
                "valid",
                "seen",
                "fell",
                "lead",
                "budget",
                "energy",
                "racket_std",
                "racket_distance",
                "branch_state",
            )
        }
