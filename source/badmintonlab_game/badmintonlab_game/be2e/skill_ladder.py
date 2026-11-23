"""Per-environment 5-stage progressive badminton skill ladder with anti-forgetting retention replay.

Instead of throwing all parallel environments into every difficulty simultaneously (which floods PPO
with noisy failures and erodes earlier skills), each env independently advances through 5 stages:

  * L0: Near-body forehand/backhand & clean net cross (0.25-1.30 m, noise-free, single shot)
  * L1: Mid-court pinpoint placement & full arc control (0.40-2.10 m, land_err <= 0.75 m)
  * L2: Full-court high-speed lateral cross-step sprint (2.00-3.30 m, peak_speed >= 1.95 m/s)
  * L3: Extreme corner saves past singles lines (3.10-4.50 m, peak_speed >= 2.25 m/s)
  * L4: Competition multi-rally (2-4 shots) + real-match pool + obs noise + in-flight pushes

On every reset, graduated envs spend ``replay_prob`` (default 25%) of episodes re-testing a random
earlier level ``0 .. level-1`` to measure retention. Replay results use the sampled episode level only:
they never rewrite the highest mastered level. Frontier passes advance one level; failures repeat the
current level, while falls are counted separately as catastrophic failures.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

NUM_SKILL_LEVELS: int = 5
LEVEL_DIST_LO: tuple[float, ...] = (0.25, 0.40, 2.00, 3.10, 0.25)
LEVEL_DIST_HI: tuple[float, ...] = (1.30, 2.10, 3.30, 4.50, 4.50)
LEVEL_ERR_CAP: tuple[float, ...] = (1.25, 0.75, 0.95, 1.20, 1.20)
LEVEL_MIN_SPEED: tuple[float, ...] = (0.0, 0.0, 1.95, 2.25, 0.0)


@dataclass(frozen=True)
class SkillLadderCfg:
    """Hyperparameters for :class:`PerEnvSkillLadder`."""

    replay_prob: float = 0.25
    l0_min_side_y: float = 0.10
    l0_bh_min_y: float = 0.02
    l0_max_yaw_rad: float = 1.45  # ~83 deg
    min_face_align: float = 0.25
    l4_rally_prob: float = 0.70
    l1_max_net_height_error: float = 0.65
    l1_max_flight_time_error: float = 0.35
    l1_min_arc_magnitude: float = 0.35
    min_chase_progress_fraction: float = 0.40


class PerEnvSkillLadder:
    """100% GPU-vectorized per-environment skill progression & anti-forgetting replay manager."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        cfg: SkillLadderCfg | None = None,
        init_level: int = 0,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = cfg or SkillLadderCfg()
        init_l = max(0, min(NUM_SKILL_LEVELS - 1, int(init_level)))

        self.level = torch.full((self.num_envs,), init_l, dtype=torch.long, device=self.device)
        self.ep_level = torch.full((self.num_envs,), init_l, dtype=torch.long, device=self.device)
        self.is_replay = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.fail_streak = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.catastrophic_failures = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.l0_side_pass = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self.l1_arc_pass = torch.zeros_like(self.l0_side_pass)

        self._d_lo = torch.tensor(LEVEL_DIST_LO, dtype=torch.float32, device=self.device)
        self._d_hi = torch.tensor(LEVEL_DIST_HI, dtype=torch.float32, device=self.device)
        self._err_cap = torch.tensor(LEVEL_ERR_CAP, dtype=torch.float32, device=self.device)
        self._min_spd = torch.tensor(LEVEL_MIN_SPEED, dtype=torch.float32, device=self.device)

    def sample_episode_levels(
        self, env_ids: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assign active episode level ``ep_level`` (frontier or anti-forgetting replay < frontier)."""
        if len(env_ids) == 0:
            empty_l = torch.zeros(0, dtype=torch.long, device=self.device)
            empty_b = torch.zeros(0, dtype=torch.bool, device=self.device)
            return empty_l, empty_b

        cur = self.level[env_ids]
        u = torch.rand(len(env_ids), device=self.device, generator=generator)
        do_replay = (cur > 0) & (u < float(self.cfg.replay_prob))
        u_lvl = torch.rand(len(env_ids), device=self.device, generator=generator)
        replay_lvl = (u_lvl * cur.clamp_min(1).float()).long().clamp_min(0)
        ep_lvl = torch.where(do_replay, replay_lvl, cur)

        self.ep_level[env_ids] = ep_lvl
        self.is_replay[env_ids] = do_replay
        return ep_lvl, do_replay

    def dist_bounds(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-env ``(dist_min, dist_max)`` matching each env's active ``ep_level``."""
        ep_lvl = self.ep_level[env_ids]
        return self._d_lo[ep_lvl], self._d_hi[ep_lvl]

    def evaluate_pass(
        self,
        ep_lvl: torch.Tensor,
        *,
        net_clear: torch.Tensor,
        fault: torch.Tensor,
        fallen: torch.Tensor,
        land_err: torch.Tensor,
        peak_speed: torch.Tensor,
        contact_y_h: torch.Tensor,
        contact_yaw_abs: torch.Tensor,
        contact_face_nx: torch.Tensor,
        arc_command: torch.Tensor,
        actual_net_z: torch.Tensor,
        flight_s: torch.Tensor,
        uses_tempo_arc: bool,
        chase_initial_dist: torch.Tensor,
        chase_progress: torch.Tensor,
        rally_complete: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate whether each shot satisfied the promotion/retention gate of its active ``ep_lvl``."""
        clean_hit = net_clear & (~fault) & (~fallen)
        err_ok = torch.isfinite(land_err) & (land_err <= self._err_cap[ep_lvl])
        far_level = (ep_lvl == 2) | (ep_lvl == 3)
        spd_ok = (~far_level) | (
            (peak_speed >= self._min_spd[ep_lvl])
            & (chase_initial_dist >= self._d_lo[ep_lvl] - 0.25)
            & (chase_progress >= chase_initial_dist * self.cfg.min_chase_progress_fraction)
        )

        # Match the fixed-grip reward threshold and the side observed at contact.
        forehand = contact_y_h <= 0.0
        desired = torch.where(forehand, 1.0, -1.0)
        face_ok = (desired * contact_face_nx) >= self.cfg.min_face_align
        matched_side = torch.where(forehand, contact_y_h <= -self.cfg.l0_min_side_y, contact_y_h >= self.cfg.l0_bh_min_y)
        side_ok = (ep_lvl != 0) | (matched_side & (contact_yaw_abs <= self.cfg.l0_max_yaw_rad))

        z_target = (2.60 + 1.05 * arc_command) if uses_tempo_arc else (2.65 + arc_command)
        arc_ok = (actual_net_z - z_target).abs() <= self.cfg.l1_max_net_height_error
        if uses_tempo_arc:
            t_target = 0.90 + 0.45 * arc_command
            arc_ok &= (flight_s - t_target).abs() <= self.cfg.l1_max_flight_time_error
        return clean_hit & err_ok & spd_ok & face_ok & side_ok & ((ep_lvl != 1) | arc_ok) & rally_complete

    def update(
        self,
        env_ids: torch.Tensor,
        *,
        net_clear: torch.Tensor,
        missed: torch.Tensor,
        fault: torch.Tensor,
        fallen: torch.Tensor,
        land_err: torch.Tensor,
        peak_speed: torch.Tensor,
        contact_y_h: torch.Tensor,
        contact_yaw_abs: torch.Tensor,
        contact_face_nx: torch.Tensor,
        arc_command: torch.Tensor,
        actual_net_z: torch.Tensor,
        flight_s: torch.Tensor,
        uses_tempo_arc: bool,
        chase_initial_dist: torch.Tensor,
        chase_progress: torch.Tensor,
        rally_complete: torch.Tensor,
    ) -> torch.Tensor:
        """Update per-env mastery ``level`` and ``fail_streak`` after completed receive/rally shots.

        Returns boolean ``passed`` mask for per-level telemetry logging.
        """
        if len(env_ids) == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)

        cur_lvl = self.level[env_ids]
        ep_lvl = self.ep_level[env_ids]
        was_replay = self.is_replay[env_ids]
        streak = self.fail_streak[env_ids]

        passed = ~missed & self.evaluate_pass(
            ep_lvl,
            net_clear=net_clear,
            fault=fault,
            fallen=fallen,
            land_err=land_err,
            peak_speed=peak_speed,
            contact_y_h=contact_y_h,
            contact_yaw_abs=contact_yaw_abs,
            contact_face_nx=contact_face_nx,
            arc_command=arc_command,
            actual_net_z=actual_net_z,
            flight_s=flight_s,
            uses_tempo_arc=uses_tempo_arc,
            chase_initial_dist=chase_initial_dist,
            chase_progress=chase_progress,
            rally_complete=rally_complete,
        )

        # Highest mastered level is monotone: a frontier pass advances exactly one level, while every
        # failure repeats the current level. Replay evaluates ep_lvl for telemetry only and never demotes.
        frontier = ~was_replay
        front_pass = frontier & passed
        l0 = front_pass & (ep_lvl == 0)
        self.l0_side_pass[env_ids[l0], (contact_y_h[l0] > 0.0).long()] = True
        l1 = front_pass & (ep_lvl == 1) & (arc_command.abs() >= self.cfg.l1_min_arc_magnitude)
        self.l1_arc_pass[env_ids[l1], (arc_command[l1] > 0.0).long()] = True
        promote = (
            front_pass
            & ((ep_lvl != 0) | self.l0_side_pass[env_ids].all(dim=-1))
            & ((ep_lvl != 1) | self.l1_arc_pass[env_ids].all(dim=-1))
        )
        self.level[env_ids] = torch.where(promote, cur_lvl + 1, cur_lvl).clamp(max=NUM_SKILL_LEVELS - 1)
        frontier_streak = torch.where(passed, torch.zeros_like(streak), streak + 1)
        self.fail_streak[env_ids] = torch.where(frontier, frontier_streak, streak)
        self.catastrophic_failures[env_ids] += fallen.long()
        return passed

    def state_dict(self) -> dict[str, int | torch.Tensor]:
        """Persist mastery and counters; active episode assignments are deliberately resampled on resume."""
        return {
            "version": 2,
            "l0_side_pass": self.l0_side_pass.detach().cpu(),
            "l1_arc_pass": self.l1_arc_pass.detach().cpu(),
            "num_envs": self.num_envs,
            "level": self.level.detach().cpu(),
            "fail_streak": self.fail_streak.detach().cpu(),
            "catastrophic_failures": self.catastrophic_failures.detach().cpu(),
        }

    def load_state_dict(self, state: dict, *, allow_resize: bool = False, resize_init_level: int = 0) -> bool:
        """Restore per-env mastery, or explicitly reinitialize when the parallel env count changes.

        Returns True for a real restore and False for an explicit resize/reinitialization. A size mismatch
        otherwise raises so a resume cannot silently relabel every court's difficulty. Physical episodes
        must be reset by the caller after this method; no mid-episode physics state is serialized here.
        """
        saved_n = int(state.get("num_envs", len(state["level"])))
        if saved_n != self.num_envs:
            if not allow_resize:
                raise ValueError(
                    f"Skill ladder has {saved_n} envs but resume created {self.num_envs}; "
                    "use --reset_curriculum_on_resize to explicitly reinitialize curriculum state"
                )
            initial = max(0, min(NUM_SKILL_LEVELS - 1, int(resize_init_level)))
            self.l0_side_pass.zero_()
            self.l1_arc_pass.zero_()
            self.level.fill_(initial)
            self.fail_streak.zero_()
            self.catastrophic_failures.zero_()
            self.ep_level.fill_(initial)
            self.is_replay.zero_()
            return False

        level = torch.as_tensor(state["level"], device=self.device, dtype=torch.long)
        streak = torch.as_tensor(state.get("fail_streak", torch.zeros_like(level)), device=self.device, dtype=torch.long)
        catastrophic = torch.as_tensor(
            state.get("catastrophic_failures", torch.zeros_like(level)), device=self.device, dtype=torch.long
        )
        if level.shape != (self.num_envs,) or streak.shape != (self.num_envs,) or catastrophic.shape != level.shape:
            raise ValueError("Invalid per-env skill ladder checkpoint shapes")
        if (
            bool(((level < 0) | (level >= NUM_SKILL_LEVELS)).any())
            or bool((streak < 0).any())
            or bool((catastrophic < 0).any())
        ):
            raise ValueError("Invalid per-env skill ladder checkpoint values")
        evidence = {}
        for name in ("l0_side_pass", "l1_arc_pass"):
            value = torch.as_tensor(state.get(name, torch.zeros_like(self.l0_side_pass)), device=self.device)
            if value.shape != self.l0_side_pass.shape or bool(((value != 0) & (value != 1)).any()):
                raise ValueError(f"Invalid per-env skill ladder checkpoint evidence: {name}")
            evidence[name] = value
        self.l0_side_pass.copy_(evidence["l0_side_pass"])
        self.l1_arc_pass.copy_(evidence["l1_arc_pass"])
        self.level.copy_(level)
        self.fail_streak.copy_(streak)
        self.catastrophic_failures.copy_(catastrophic)
        self.ep_level.copy_(level)
        self.is_replay.zero_()
        return True


def skill_level_sample_metrics(
    ep_level: torch.Tensor, *, passed: torch.Tensor, is_replay: torch.Tensor
) -> dict[str, float]:
    """Report per-level pass rates with their frontier/replay denominators.

    The returned ``*_samples`` pairs let rollout aggregation weight each reset batch by its actual
    number of completed attempts. A high pass rate from one attempt must not look as strong as the
    same rate over a large batch, and retention replay must not be confused with frontier progress.
    """
    levels = torch.arange(NUM_SKILL_LEVELS, device=ep_level.device).unsqueeze(-1)
    selected = ep_level.unsqueeze(0) == levels
    success = passed.bool().unsqueeze(0)
    replay = is_replay.bool().unsqueeze(0)
    masks = (selected, selected & ~replay, selected & replay)
    # One host transfer instead of separate GPU synchronizations for every level and subset.
    counts = torch.stack([torch.stack((mask.sum(dim=1), (mask & success).sum(dim=1))) for mask in masks])
    values = counts.detach().cpu().tolist()
    metrics: dict[str, float] = {}
    for level in range(NUM_SKILL_LEVELS):
        for subset, name in enumerate(("", "frontier_", "replay_")):
            samples, passes = values[subset][0][level], values[subset][1][level]
            prefix = f"Skill/L{level}_{name}"
            metrics[prefix + "samples"] = float(samples)
            if samples:
                metrics[prefix + "pass"] = float(passes / samples)
    return metrics


def l4_sample_metrics(
    ep_level: torch.Tensor,
    *,
    single_mask: torch.Tensor,
    rally_mask: torch.Tensor,
    passed: torch.Tensor,
    rally_legal_shots: torch.Tensor,
    max_rally_shots: int = 4,
) -> dict[str, torch.Tensor]:
    """Separate L4 single-shot and multi-rally denominators using sampled, not highest, levels."""
    l4 = ep_level == NUM_SKILL_LEVELS - 1
    single = l4 & single_mask.bool()
    rally = l4 & rally_mask.bool()
    metrics = {
        "Skill/L4_single_samples": single.float().sum(),
        "Skill/L4_rally_samples": rally.float().sum(),
    }
    if single.any():
        metrics["Skill/L4_single_pass"] = passed[single].float().mean()
    if rally.any():
        metrics["Skill/L4_rally_pass"] = passed[rally].float().mean()
        legal = rally_legal_shots[rally]
        metrics["Skill/L4_rally_legal_shots"] = legal.float().mean()
        for length in range(max(0, int(max_rally_shots)) + 1):
            metrics[f"Skill/L4_rally_len_{length}_rate"] = (legal == length).float().mean()
    return metrics
