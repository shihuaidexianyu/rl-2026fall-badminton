"""M1-b 后续实验：提前持续就绪，以及不重置身体的两次连续到位。

策略/价值观测、初始化、执行器和物理均沿用步法环境。30% 回合采用 A→B，B 在发球时才采样和揭晓。
时间奖励只在原准备窗口成功时结算一次；第二段失败或途中摔倒不给连续完成奖励。
"""

import math

import torch

from .continuation_terms import early_ready_score, paired_success
from .footwork_env import FootworkEnv


class FootworkContinuationEnv(FootworkEnv):
    def _init_buffers(self, cfg, n, dev):
        super()._init_buffers(cfg, n, dev)
        self.sequence_episode = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sequence_stage = torch.zeros(n, dtype=torch.long, device=dev)  # 0 原任务，1 A，2 B
        self.pending_second = torch.zeros(n, dtype=torch.bool, device=dev)
        self.first_success = torch.zeros(n, dtype=torch.bool, device=dev)
        self.first_direction = torch.zeros(n, device=dev)
        self.early_score = torch.zeros(n, device=dev)
        self.sequence_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sequence_started = torch.zeros(n, device=dev)
        self.sequence_completed = torch.zeros(n, device=dev)
        self.sequence_succeeded = torch.zeros(n, device=dev)
        self.early_total = torch.zeros(n, device=dev)
        self._l4_phi_prev = torch.zeros(n, device=dev)

    def _reset_ball_state(self, ids):
        super()._reset_ball_state(ids)
        if not len(ids):
            return
        # L4 的势函数是逐环境的回合内状态，环境重置时必须清零，不能把上回合末值带入新回合。
        self._l4_phi_prev[ids] = 0.0
        probability = float(getattr(self.cfg, "sequence_probability", 0.0))
        if probability:
            self.sequence_episode[ids] = torch.rand(len(ids), device=self.device) < probability
        else:
            self.sequence_episode[ids] = False
        self.sequence_stage[ids] = 0
        self.pending_second[ids] = False
        self.first_success[ids] = False
        self.early_score[ids] = 0.0
        self.sequence_event[ids] = False
        self.sequence_started[ids] = 0.0
        self.sequence_completed[ids] = 0.0
        self.sequence_succeeded[ids] = 0.0
        self.early_total[ids] = 0.0

    def _update_ball(self):
        self.early_score.zero_()
        self.sequence_event.zero_()
        super()._update_ball()
        # 原环境在结算后安排下一球。只替换 A→B 的间隔，时刻与成功与否无关。
        first_done = self.arrive_event & (self.sequence_stage == 1)
        ids = first_done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids):
            gaps = torch.tensor(self.cfg.sequence_gaps, device=self.device)
            selected = torch.randint(len(gaps), (len(ids),), device=self.device)
            self.next_launch_time[ids] = self.ball_clock[ids] + gaps[selected]

    def _record_success(self, counted, success):
        # B 是额外的固定分布任务，不拿它的成绩推动原网格课程解锁。
        super()._record_success(counted & (self.sequence_stage != 2), success)
        score = early_ready_score(success & counted, self.arrive_lead, self.launch_flight, self.ready_delta)
        self.early_score.copy_(score)
        self.early_total += score
        first = counted & (self.sequence_stage == 1)
        second = counted & (self.sequence_stage == 2)
        self.first_success.copy_(torch.where(first, success, self.first_success))
        self.pending_second |= first
        self.sequence_event.copy_(paired_success(self.first_success, success, second))
        self.sequence_completed += second.float()
        self.sequence_succeeded += self.sequence_event.float()

    def _launch(self, ids, base_xy):
        is_second = self.pending_second[ids]
        first_ids = ids[~is_second]
        if len(first_ids):
            self.sequence_stage[first_ids] = self.sequence_episode[first_ids].long()
            self.first_success[first_ids] = False
            self.sequence_started[first_ids] += self.sequence_episode[first_ids].float()
            super()._launch(first_ids, base_xy)
            delta = self.stand_target[first_ids] - base_xy[first_ids]
            self.first_direction[first_ids] = torch.atan2(delta[:, 1], delta[:, 0])
        second_ids = ids[is_second]
        if len(second_ids):
            self.pending_second[second_ids] = False
            self.sequence_stage[second_ids] = 2
            n = len(second_ids)
            # 八个相对来向；20% 是原地等待，避免把随时乱动学成捷径。
            turn = torch.randint(8, (n,), device=self.device) * (math.pi / 4)
            theta = self.first_direction[second_ids] + turn
            choices = torch.tensor(self.cfg.sequence_distance_budgets, device=self.device)
            pick = torch.randint(len(choices), (n,), device=self.device)
            distance, flight = choices[pick].unbind(-1)
            wait = torch.rand(n, device=self.device) < float(self.cfg.sequence_wait_probability)
            distance = torch.where(wait, torch.zeros_like(distance), distance)
            stand = base_xy[second_ids] + distance.unsqueeze(-1) * torch.stack((theta.cos(), theta.sin()), dim=-1)
            lo = torch.tensor([self.cfg.stand_region[k][0] for k in ("x", "y")], device=self.device)
            hi = torch.tensor([self.cfg.stand_region[k][1] for k in ("x", "y")], device=self.device)
            stand = torch.maximum(torch.minimum(stand, hi), lo)
            # 特殊样本不用于更新网格课程；实际距离和预算由 _fire 如实记录。
            self.ball_kind[second_ids] = 2
            level = torch.bucketize(
                torch.linalg.norm(stand - base_xy[second_ids], dim=-1), self.level_radius[:-1, 1].contiguous()
            )
            self._fire(second_ids, base_xy, level, stand, flight)

    def _reset_idx(self, env_ids):
        log = {}
        if len(env_ids) and hasattr(self, "sequence_started"):
            ids = torch.as_tensor(env_ids, device=self.device)
            started = self.sequence_started[ids].sum().clamp(min=1)
            log = {
                "Continuation/started": float(self.sequence_started[ids].sum()),
                "Continuation/completed_per_started": float(self.sequence_completed[ids].sum() / started),
                "Continuation/success_per_started": float(self.sequence_succeeded[ids].sum() / started),
                "Continuation/early_bonus_mean": float(
                    self.early_total[ids].sum() / self.stat_arrivals[ids].sum().clamp(min=1)
                ),
            }
        super()._reset_idx(env_ids)
        if log:
            self.extras.setdefault("log", {}).update(log)
