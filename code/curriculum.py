"""按近期表现进步分配课别，同时保留均匀探索。"""

import torch


class LearningProgressSampler:
    update_batch_size = 32

    def __init__(self, lesson_count: int, device: torch.device, exploration: float = 0.25, lessons=None):
        self.lesson_count = lesson_count
        self.exploration = exploration
        lessons = tuple(range(lesson_count)) if lessons is None else tuple(lessons)
        if (
            not lessons
            or len(set(lessons)) != len(lessons)
            or any(not isinstance(lesson, int) or not 0 <= lesson < lesson_count for lesson in lessons)
        ):
            raise ValueError("课程集合必须包含不重复的有效课程索引")
        self.uniform = torch.zeros(lesson_count, device=device)
        self.uniform[list(lessons)] = 1 / len(lessons)
        self.fast_score = torch.zeros(lesson_count, device=device)
        self.slow_score = torch.zeros(lesson_count, device=device)
        self.seen = torch.zeros(lesson_count, device=device, dtype=torch.bool)
        self.pending_count = torch.zeros(lesson_count, device=device, dtype=torch.long)
        self.pending_score = torch.zeros(lesson_count, device=device)
        self.last_score = torch.zeros(lesson_count, device=device)
        self.progress = torch.zeros(lesson_count, device=device)
        self.probabilities = self.uniform.clone()

    def update(self, lesson_ids: torch.Tensor, scores: torch.Tensor) -> None:
        self.pending_count += torch.bincount(lesson_ids, minlength=self.lesson_count)
        self.pending_score += torch.bincount(
            lesson_ids,
            weights=scores.float().clamp(0, 1),
            minlength=self.lesson_count,
        )
        observed = self.pending_count >= self.update_batch_size
        if not observed.any():
            return
        counts = self.pending_count.clone()
        rates = self.pending_score / counts.clamp_min(1)
        new = observed & ~self.seen
        continuing = observed & self.seen

        self.last_score[observed] = rates[observed]
        self.fast_score[new] = rates[new]
        self.slow_score[new] = rates[new]
        fast_alpha = 1 - torch.pow(0.8, counts.float())
        slow_alpha = 1 - torch.pow(0.98, counts.float())
        self.fast_score[continuing] += fast_alpha[continuing] * (rates[continuing] - self.fast_score[continuing])
        self.slow_score[continuing] += slow_alpha[continuing] * (rates[continuing] - self.slow_score[continuing])
        self.seen |= observed
        self.pending_count[observed] = 0
        self.pending_score[observed] = 0

        self.progress.copy_((self.fast_score - self.slow_score).clamp_min(0) * (self.uniform > 0))
        progress_total = self.progress.sum()
        progress_distribution = torch.where(
            progress_total > 0,
            self.progress / progress_total.clamp_min(1e-8),
            self.uniform,
        )
        self.probabilities.copy_(self.exploration * self.uniform + (1 - self.exploration) * progress_distribution)

    def sample(self, count: int) -> torch.Tensor:
        return torch.multinomial(self.probabilities, count, replacement=True)
