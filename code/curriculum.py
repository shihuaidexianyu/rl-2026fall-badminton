"""按近期表现的变化（进步或退步）分配课别，同时保留基础分布探索。"""

import torch


class LearningProgressSampler:
    update_batch_size = 32
    progress_floor = 0.02  # 快慢估计之差低于这个量级时视为噪声

    def __init__(self, lesson_count: int, device: torch.device, exploration: float = 0.25,
                 lessons=None, base_weights=None):
        self.lesson_count = lesson_count
        if not 0 < exploration <= 1:
            raise ValueError("curriculum_exploration 必须在 (0, 1] 内")
        self.exploration = exploration
        lessons = list(lessons or range(lesson_count))
        if len(set(lessons)) != len(lessons) or any(i < 0 or i >= lesson_count for i in lessons):
            raise ValueError("curriculum_lessons 必须是有效且不重复的课号")
        self.uniform = torch.zeros(lesson_count, device=device)
        self.uniform[lessons] = 1 / len(lessons)
        if base_weights:
            weights = torch.as_tensor(base_weights, dtype=torch.float32, device=device)
            if weights.shape != self.uniform.shape or not torch.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("curriculum_base_weights 必须为每课提供一个有限非负权重")
            weights = weights * (self.uniform > 0)
            if (weights[lessons] <= 0).any():
                raise ValueError("每门选中课程必须保留正权重")
            self.uniform.copy_(weights / weights.sum())
        self.fast_score = torch.zeros(lesson_count, device=device)
        self.slow_score = torch.zeros(lesson_count, device=device)
        self.seen = torch.zeros(lesson_count, device=device, dtype=torch.bool)
        self.pending_count = torch.zeros(lesson_count, device=device, dtype=torch.long)
        self.pending_score = torch.zeros(lesson_count, device=device)
        self.last_score = torch.zeros(lesson_count, device=device)
        self.progress = torch.zeros(lesson_count, device=device)
        self.probabilities = self.uniform.clone()

    def update(self, lesson_ids: torch.Tensor, scores: torch.Tensor) -> None:
        """累积一个 rollout 内的完成样本；并行 reset 数量不推进学习时间。"""
        self.pending_count += torch.bincount(lesson_ids, minlength=self.lesson_count)
        self.pending_score += torch.bincount(
            lesson_ids,
            weights=scores.float().clamp(0, 1),
            minlength=self.lesson_count,
        )
    def advance(self) -> None:
        """每次 PPO 更新一次快/慢估计；不足 32 样本的课继续积累。"""
        observed = (self.pending_count >= self.update_batch_size) & (self.uniform > 0)
        if not observed.any():
            return
        counts = self.pending_count.clone()
        rates = self.pending_score / counts.clamp_min(1)
        new = observed & ~self.seen
        continuing = observed & self.seen

        self.last_score[observed] = rates[observed]
        self.fast_score[new] = rates[new]
        self.slow_score[new] = rates[new]
        self.fast_score[continuing] += 0.2 * (rates[continuing] - self.fast_score[continuing])
        self.slow_score[continuing] += 0.02 * (rates[continuing] - self.slow_score[continuing])
        self.seen |= observed
        self.pending_count[observed] = 0
        self.pending_score[observed] = 0

        # 进步和退步都算学习信号：退步的课同样需要补样本
        self.progress.copy_((self.fast_score - self.slow_score).abs() * (self.uniform > 0))
        # 按「进步量 + 噪声底 × 基础分布」归一。快慢估计只差千分之几时仍基本按基础分布抽样，
        # 不会把采样噪声放大成某一门课的绝大部分概率；进步量远大于噪声底时接近纯按进步加权。
        progress_distribution = (self.progress + self.progress_floor * self.uniform) / (
            self.progress.sum() + self.progress_floor
        )
        self.probabilities.copy_(self.exploration * self.uniform + (1 - self.exploration) * progress_distribution)

    def state_dict(self):
        names = ("uniform", "fast_score", "slow_score", "seen", "pending_count", "pending_score",
                 "last_score", "progress", "probabilities")
        return {"exploration": self.exploration, **{name: getattr(self, name).clone() for name in names}}

    def load_state_dict(self, state):
        if state["exploration"] != self.exploration or not torch.equal(
            state["uniform"].to(self.uniform), self.uniform
        ):
            raise ValueError("续训课程集合或基础权重已改变；请显式传入 --reset_curriculum")
        names = ("fast_score", "slow_score", "seen", "pending_count", "pending_score",
                 "last_score", "progress", "probabilities")
        for name in names:
            value = state[name]
            if value.shape != self.uniform.shape or not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"存档选课状态无效：{name}")
        probabilities = state["probabilities"]
        if (not torch.isclose(probabilities.sum(), torch.ones((), device=probabilities.device))
                or (probabilities[self.uniform.to(probabilities.device) == 0] != 0).any()):
            raise ValueError("存档选课概率没有归一化或包含未选课程")
        for name in names:
            getattr(self, name).copy_(state[name].to(getattr(self, name)))

    def sample(self, count: int) -> torch.Tensor:
        return torch.multinomial(self.probabilities, count, replacement=True)
