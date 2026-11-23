"""Two-stage warmup -> Prioritized Fictitious Self-Play (PFSP) opponent manager (plan_ac.md §6.2).

Stage A (``warmup``):
    100% of courts pit the learning policy against the multi-style hardcoded rule baseline until
    ``ema_win_vs_baseline >= promote_win_rate`` across at least ``min_warmup_rallies`` rallies.

Stage B (``selfplay``):
    After auto-promotion, completed rallies gradually unlock the target partitions. A court
    picks up its new assignment at its next reset. The final partitions are:
      * ``frac_self`` (default 50%): latest policy vs latest policy ("左脚踩右脚" main engine)
      * ``frac_hist`` (default 30%): latest policy vs PFSP-sampled historical policy snapshots
      * ``frac_base`` (default 20%): latest policy vs multi-style hardcoded anchor baseline

Pure PyTorch (zero Isaac Sim dependency) with full ``state_dict`` / ``load_state_dict`` persistence.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .network import build_ln_mlp
from .obs_layout import HL_ACT_DIM
from .tactical import infer_ln_mlp_hidden_dims
from .tactical_baseline import NUM_BASELINE_STYLES

MATCH_BASE: int = 0
MATCH_HIST: int = 1
MATCH_SELF: int = 2


@dataclass
class ArchivedOpponent:
    """One frozen historical Actor snapshot and its tracked win-rate statistics vs current learner."""

    tag: str
    iteration: int
    actor: nn.Sequential
    ema_learner_win: float = 0.5
    games: int = 0
    # Evicted from the sampling pool but still referenced by courts that are mid-rally against it. A retired
    # snapshot keeps serving those courts, is never sampled again, and is dropped once no court uses it.
    retired: bool = False


class PFSPOpponentPool:
    """Manages warmup-to-selfplay promotion, PFSP historical sampling, and court routing."""

    def __init__(
        self,
        num_courts: int,
        device: torch.device | str,
        *,
        initial_phase: str = "auto",
        promote_win_rate: float = 0.65,
        min_warmup_rallies: int = 30000,
        promote_max_serve_fault: float = 0.02,
        promote_max_fall_rate: float = 0.05,
        promote_min_rally_hits: float = 1.5,
        frac_self: float = 0.50,
        frac_hist: float = 0.30,
        frac_base: float = 0.20,
        selfplay_ramp_rallies: int | None = None,
        max_snapshots: int = 20,
        pfsp_power: float = 2.0,
        pfsp_floor: float = 0.05,
        ema_alpha: float = 0.05,
        actor_in_dim: int = 76,
        actor_out_dim: int = HL_ACT_DIM,
        actor_hidden_dims: tuple[int, ...] = (256, 256),
        activation: str = "elu",
    ) -> None:
        if initial_phase not in ("auto", "warmup", "selfplay"):
            raise ValueError(f"Unsupported initial_phase: {initial_phase!r}")
        total_f = frac_self + frac_hist + frac_base
        if abs(total_f - 1.0) > 1e-4:
            raise ValueError(f"frac_self + frac_hist + frac_base must sum to 1.0, got {total_f}")
        if int(max_snapshots) < 1:
            raise ValueError(f"max_snapshots must be >= 1, got {max_snapshots}")
        if selfplay_ramp_rallies is not None and selfplay_ramp_rallies < 0:
            raise ValueError("selfplay_ramp_rallies must be non-negative")

        self.num_courts = int(num_courts)
        self.device = torch.device(device)
        self.initial_phase = initial_phase
        self.in_selfplay: bool = initial_phase == "selfplay"
        self.auto_promote: bool = initial_phase == "auto"

        self.promote_win_rate = float(promote_win_rate)
        self.min_warmup_rallies = int(min_warmup_rallies)
        self.promote_max_serve_fault = float(promote_max_serve_fault)
        self.promote_max_fall_rate = float(promote_max_fall_rate)
        self.promote_min_rally_hits = float(promote_min_rally_hits)
        self.frac_self = float(frac_self)
        self.frac_hist = float(frac_hist)
        self.frac_base = float(frac_base)
        self.max_snapshots = int(max_snapshots)
        self.pfsp_power = float(pfsp_power)
        self.pfsp_floor = float(pfsp_floor)
        self.ema_alpha = float(ema_alpha)

        self.actor_in_dim = int(actor_in_dim)
        self.actor_out_dim = int(actor_out_dim)
        self.actor_hidden_dims = tuple(actor_hidden_dims)
        self.activation = str(activation)

        # Fixed court-index slices for deterministic partition layout (used by both_sides_selfplay=True too)
        self.n_self = int(round(self.num_courts * self.frac_self))
        self.n_hist = int(round(self.num_courts * self.frac_hist))
        self.n_base = self.num_courts - self.n_self - self.n_hist

        # Per-court assignment tensors
        self.match_type = torch.full((self.num_courts,), MATCH_BASE, dtype=torch.long, device=self.device)
        self.learner_side = torch.randint(0, 2, (self.num_courts,), dtype=torch.long, device=self.device)
        self.baseline_style = torch.randint(
            0, NUM_BASELINE_STYLES, (self.num_courts,), dtype=torch.long, device=self.device
        )
        self.hist_slot = torch.full((self.num_courts,), -1, dtype=torch.long, device=self.device)
        self.tie_sign = torch.where(torch.rand(self.num_courts, device=self.device) < 0.5, 1.0, -1.0)

        # Historical snapshot archive & telemetry EMAs
        self.snapshots: list[ArchivedOpponent] = []
        self.warmup_rallies: int = 0
        self.last_archive_iter: int = 0
        self.ema_win_base: float = 0.0
        self.ema_win_hist: float = 0.5
        self.ema_win_self: float = 0.5
        self.ema_serve_fault: float = 0.0
        self.ema_self_fall: float = 0.0
        self.ema_rally_hits: float = 0.0
        self.ema_timeout: float = 0.0
        self.completed_rallies: int = 0
        self.selfplay_ramp_rallies = 4 * self.num_courts if selfplay_ramp_rallies is None else selfplay_ramp_rallies
        self.selfplay_ramp_start: int | None = None
        self._refresh_match_types()

    @property
    def selfplay_ramp_progress(self) -> float:
        if not self.in_selfplay:
            return 0.0
        if self.selfplay_ramp_start is None or self.selfplay_ramp_rallies == 0:
            return 1.0
        elapsed = self.completed_rallies - self.selfplay_ramp_start
        return min(1.0, max(0.0, elapsed / self.selfplay_ramp_rallies))

    def _refresh_match_types(self, court_ids: torch.Tensor | None = None) -> None:
        """Assign ``match_type`` for ``court_ids`` (default: all courts) from the active phase/archive state.

        Only ever mutates the courts explicitly passed in. This must be called for a court only when that
        court is being reset (or at pool construction, before any court has started a rally) -- otherwise a
        court's opponent identity (``match_type``/``hist_slot``) would change out from under it mid-rally,
        e.g. when a new snapshot is archived or warmup promotes to selfplay while other courts are still
        mid-rally against their previously assigned opponent.
        """
        ids = torch.arange(self.num_courts, device=self.device) if court_ids is None else court_ids
        if len(ids) == 0:
            return
        self.match_type[ids] = MATCH_BASE
        progress = self.selfplay_ramp_progress
        if progress == 0.0:
            return
        is_self = ids < int(self.n_self * progress)
        self.match_type[ids[is_self]] = MATCH_SELF
        if self.num_active_snapshots > 0:
            is_hist = (ids >= self.n_self) & (ids < self.n_self + int(self.n_hist * progress))
            self.match_type[ids[is_hist]] = MATCH_HIST

    @property
    def num_active_snapshots(self) -> int:
        """Snapshots still eligible for sampling (``<= max_snapshots`` once ``add_snapshot`` has run)."""
        return sum(1 for s in self.snapshots if not s.retired)

    def sampling_probs(self) -> torch.Tensor:
        """PFSP sampling probabilities indexed by slot (harder opponents sampled more; retired slots get 0)."""
        k = len(self.snapshots)
        if k == 0:
            return torch.empty(0, device=self.device)
        wins = torch.tensor([s.ema_learner_win for s in self.snapshots], dtype=torch.float32, device=self.device)
        active = torch.tensor([not s.retired for s in self.snapshots], dtype=torch.float32, device=self.device)
        hardness = (1.0 - wins).clamp(0.0, 1.0)
        weights = (hardness.pow(self.pfsp_power) + self.pfsp_floor) * active
        return weights / weights.sum().clamp_min(1e-8)

    def _drop_unreferenced_retired(self) -> None:
        """Delete retired snapshots no court points at, remapping ``hist_slot`` of the survivors."""
        if not any(s.retired for s in self.snapshots):
            return
        in_use = set(self.hist_slot.unique().tolist())
        keep = [not (s.retired and i not in in_use) for i, s in enumerate(self.snapshots)]
        if all(keep):
            return
        keep_t = torch.tensor(keep, dtype=torch.long, device=self.device)
        remap = torch.cumsum(keep_t, dim=0) - 1  # new index of every kept slot
        self.hist_slot = torch.where(self.hist_slot >= 0, remap[self.hist_slot.clamp_min(0)], self.hist_slot)
        self.snapshots = [s for s, k in zip(self.snapshots, keep) if k]

    def _retire_one_snapshot(self) -> None:
        """Take the easiest active snapshot (highest learner win rate) out of the sampling pool.

        The oldest active snapshot stays as a long-term anchor unless it is the only one left. A snapshot that
        a live court is still playing against is only marked retired, so that court's opponent never changes
        mid-rally; it is deleted as soon as the last such court resets.
        """
        active = [i for i, s in enumerate(self.snapshots) if not s.retired]
        victim = max(active[1:] or active, key=lambda i: self.snapshots[i].ema_learner_win)
        self.snapshots[victim].retired = True
        self._drop_unreferenced_retired()

    def assign_on_reset(self, court_ids: torch.Tensor) -> None:
        """Re-randomize learner side, baseline style, tie-breaker, and PFSP snapshot on reset courts."""
        if len(court_ids) == 0:
            return
        m = len(court_ids)
        self._refresh_match_types(court_ids)
        self.learner_side[court_ids] = torch.randint(0, 2, (m,), dtype=torch.long, device=self.device)
        self.baseline_style[court_ids] = torch.randint(
            0, NUM_BASELINE_STYLES, (m,), dtype=torch.long, device=self.device
        )
        self.tie_sign[court_ids] = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)

        hist_mask = self.match_type[court_ids] == MATCH_HIST
        if hist_mask.any() and self.snapshots:
            h_ids = court_ids[hist_mask]
            probs = self.sampling_probs()
            self.hist_slot[h_ids] = torch.multinomial(probs, len(h_ids), replacement=True)
        non_hist = ~hist_mask
        if non_hist.any():
            self.hist_slot[court_ids[non_hist]] = -1
        # These courts just released their previous opponent; free retired snapshots nobody uses any more.
        self._drop_unreferenced_retired()

    def add_snapshot(self, actor_mlp: nn.Sequential, iteration: int, tag: str | None = None) -> ArchivedOpponent:
        """Freeze a deep copy of the current Actor MLP and insert it into the PFSP pool."""
        first_linear = next((m for m in actor_mlp.modules() if isinstance(m, nn.Linear)), None)
        last_linear = next((m for m in reversed(list(actor_mlp.modules())) if isinstance(m, nn.Linear)), None)
        if first_linear is not None and int(first_linear.in_features) != self.actor_in_dim:
            raise ValueError(
                f"PFSPOpponentPool.add_snapshot: actor input dim {first_linear.in_features} does not match "
                f"pool actor_in_dim={self.actor_in_dim}."
            )
        if last_linear is not None and int(last_linear.out_features) != self.actor_out_dim:
            raise ValueError(
                f"PFSPOpponentPool.add_snapshot: actor output dim {last_linear.out_features} does not match "
                f"pool actor_out_dim={self.actor_out_dim}. act_historical() would silently write a "
                f"mismatched-width action into the opponent action buffer. Construct the pool with the "
                f"correct actor_out_dim (e.g. obs_layout.HL_ACT_DIM) for this tactical contract version."
            )
        clone = copy.deepcopy(actor_mlp).to(self.device)
        clone.eval()
        for p in clone.parameters():
            p.requires_grad_(False)

        entry = ArchivedOpponent(
            tag=tag or f"iter_{iteration}",
            iteration=int(iteration),
            actor=clone,
            ema_learner_win=0.5,
            games=0,
        )
        # The sampling pool never exceeds max_snapshots. Evicted snapshots that live courts still play against
        # stay in ``self.snapshots`` as retired entries until those courts reset (see _retire_one_snapshot).
        while self.num_active_snapshots >= self.max_snapshots:
            self._retire_one_snapshot()
        self.snapshots.append(entry)
        self.last_archive_iter = int(iteration)
        return entry

    def maybe_archive_snapshot(
        self,
        actor_mlp: nn.Sequential,
        iteration: int,
        *,
        min_interval: int = 8,
        max_interval: int = 25,
        win_rate_thresh: float = 0.65,
    ) -> tuple[ArchivedOpponent | None, str]:
        """Adaptive PFSP snapshot archiving: archive as soon as learner beats historical pool or hits fallback cap."""
        if not self.in_selfplay or iteration <= 0:
            return None, ""
        gap = int(iteration) - int(self.last_archive_iter)
        if win_rate_thresh > 0.0 and gap >= max(1, int(min_interval)) and self.ema_win_hist >= float(win_rate_thresh):
            entry = self.add_snapshot(actor_mlp, iteration=iteration)
            # Reset ema_win_hist slightly toward 0.5 so consecutive archives wait for fresh dominance
            self.ema_win_hist = 0.5
            return entry, f"win_hist>={win_rate_thresh:.2f} (gap={gap})"
        if max_interval > 0 and gap >= int(max_interval):
            entry = self.add_snapshot(actor_mlp, iteration=iteration)
            self.ema_win_hist = 0.5
            return entry, f"periodic (gap={gap})"
        return None, ""

    def record_outcomes(
        self,
        court_ids: torch.Tensor,
        winner_side: torch.Tensor,
        actor_for_promotion: nn.Sequential | None = None,
        iteration: int = 0,
        *,
        serve_fault_rate: float | None = None,
        self_fall_rate: float | None = None,
        mean_rally_hits: float | None = None,
        timed_out: torch.Tensor | None = None,
    ) -> bool:
        """Update per-partition and per-snapshot win-rate EMAs; returns True if warmup just promoted."""
        if court_ids.numel() == 0:
            return False
        c_ids = court_ids
        mtype = self.match_type[c_ids]
        learner_won = (winner_side == self.learner_side[c_ids]).float()

        # Every completed attempt contributes to the denominator, including no-winner outcomes.
        n_v = len(c_ids)
        a_q = 1.0 - (1.0 - self.ema_alpha) ** max(n_v / 32.0, 1.0)
        timeout_rate = float((winner_side < 0 if timed_out is None else timed_out).float().mean())
        if self.completed_rallies == 0:
            self.ema_timeout = timeout_rate
        else:
            self.ema_timeout += a_q * (timeout_rate - self.ema_timeout)
        self.completed_rallies += n_v
        first_batch = self.warmup_rallies == 0 and not self.in_selfplay
        if serve_fault_rate is not None:
            self.ema_serve_fault = (
                float(serve_fault_rate)
                if first_batch
                else self.ema_serve_fault + a_q * (float(serve_fault_rate) - self.ema_serve_fault)
            )
        if self_fall_rate is not None:
            self.ema_self_fall = (
                float(self_fall_rate)
                if first_batch
                else self.ema_self_fall + a_q * (float(self_fall_rate) - self.ema_self_fall)
            )
        if mean_rally_hits is not None:
            self.ema_rally_hits = (
                float(mean_rally_hits)
                if first_batch
                else self.ema_rally_hits + a_q * (float(mean_rally_hits) - self.ema_rally_hits)
            )

        # 1. Baseline outcomes
        base_m = mtype == MATCH_BASE
        if base_m.any():
            n_b = int(base_m.sum().item())
            rate = float(learner_won[base_m].mean().item())
            a = 1.0 - (1.0 - self.ema_alpha) ** max(n_b / 32.0, 1.0)
            if self.warmup_rallies == 0 and not self.in_selfplay:
                self.ema_win_base = rate
            else:
                self.ema_win_base += a * (rate - self.ema_win_base)
            if not self.in_selfplay:
                self.warmup_rallies += n_b

        # 2. Historical snapshot outcomes
        hist_m = mtype == MATCH_HIST
        if hist_m.any() and self.snapshots:
            n_h = int(hist_m.sum().item())
            rate = float(learner_won[hist_m].mean().item())
            a = 1.0 - (1.0 - self.ema_alpha) ** max(n_h / 32.0, 1.0)
            self.ema_win_hist += a * (rate - self.ema_win_hist)
            slots = self.hist_slot[c_ids[hist_m]]
            wins_h = learner_won[hist_m]
            for idx in slots.unique().tolist():
                if 0 <= idx < len(self.snapshots):
                    sm = slots == idx
                    cnt = int(sm.sum().item())
                    r_i = float(wins_h[sm].mean().item())
                    snap = self.snapshots[idx]
                    a_i = 1.0 - (1.0 - self.ema_alpha) ** max(cnt / 16.0, 1.0)
                    snap.ema_learner_win = (
                        r_i if snap.games == 0 else snap.ema_learner_win + a_i * (r_i - snap.ema_learner_win)
                    )
                    snap.games += cnt

        # 3. Self-vs-Self sanity tracking (approximately half the decisively finished fraction)
        self_m = mtype == MATCH_SELF
        if self_m.any():
            n_s = int(self_m.sum().item())
            rate = float(learner_won[self_m].mean().item())
            a = 1.0 - (1.0 - self.ema_alpha) ** max(n_s / 32.0, 1.0)
            self.ema_win_self += a * (rate - self.ema_win_self)

        # 4. Automatic Stage A (warmup) -> Stage B (PFSP self-play) promotion
        quality_ok = (
            self.ema_serve_fault <= self.promote_max_serve_fault
            and self.ema_self_fall <= self.promote_max_fall_rate
            and self.ema_rally_hits >= self.promote_min_rally_hits
        )
        if (
            not self.in_selfplay
            and self.auto_promote
            and self.warmup_rallies >= self.min_warmup_rallies
            and self.ema_win_base >= self.promote_win_rate
            and quality_ok
        ):
            self.in_selfplay = True
            self.selfplay_ramp_start = self.completed_rallies
            if actor_for_promotion is not None:
                self.add_snapshot(actor_for_promotion, iteration=iteration, tag=f"warmup_grad_{iteration}")
            # NOTE: intentionally do NOT touch match_type/hist_slot here. Every court is still mid-rally
            # against its warmup-phase opponent; switching match_type now would swap opponent identity out
            # from under a live rally. Each resetting court uses the current unlocked quota.
            print(
                f"[PFSP] Auto-promoted warmup -> selfplay! "
                f"(win_vs_base={self.ema_win_base:.3f} >= {self.promote_win_rate:.2f}, "
                f"hits={self.ema_rally_hits:.2f}, srv_flt={self.ema_serve_fault:.3f}, "
                f"fall={self.ema_self_fall:.3f} over {self.warmup_rallies} rallies, snapshots={len(self.snapshots)}, "
                f"ramp_rallies={self.selfplay_ramp_rallies})",
                flush=True,
            )
            return True
        return False

    @torch.no_grad()
    def act_historical(self, hl_obs: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        """Run frozen historical snapshots for a batch of opponent observations."""
        out = torch.zeros((hl_obs.shape[0], self.actor_out_dim), device=hl_obs.device, dtype=hl_obs.dtype)
        if not self.snapshots or hl_obs.shape[0] == 0:
            return out
        for idx in slot_ids.unique().tolist():
            if 0 <= idx < len(self.snapshots):
                m = slot_ids == idx
                out[m] = self.snapshots[idx].actor(hl_obs[m])
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "in_selfplay": self.in_selfplay,
            "warmup_rallies": self.warmup_rallies,
            "completed_rallies": self.completed_rallies,
            "selfplay_ramp_start": self.selfplay_ramp_start,
            "selfplay_ramp_rallies": self.selfplay_ramp_rallies,
            "ema_timeout": self.ema_timeout,
            "last_archive_iter": self.last_archive_iter,
            "ema_win_base": self.ema_win_base,
            "ema_win_hist": self.ema_win_hist,
            "ema_win_self": self.ema_win_self,
            "ema_serve_fault": self.ema_serve_fault,
            "ema_self_fall": self.ema_self_fall,
            "ema_rally_hits": self.ema_rally_hits,
            "snapshots": [
                {
                    "tag": s.tag,
                    "iteration": s.iteration,
                    "ema_learner_win": s.ema_learner_win,
                    "games": s.games,
                    "state_dict": {k: v.cpu() for k, v in s.actor.state_dict().items()},
                }
                for s in self.snapshots
                if not s.retired
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.in_selfplay = bool(state.get("in_selfplay", self.in_selfplay))
        self.warmup_rallies = int(state.get("warmup_rallies", 0))
        self.completed_rallies = int(state.get("completed_rallies", 0))
        ramp_start = state.get("selfplay_ramp_start")
        self.selfplay_ramp_start = None if ramp_start is None else int(ramp_start)
        if self.selfplay_ramp_rallies > 0:
            self.selfplay_ramp_rallies = max(0, int(state.get("selfplay_ramp_rallies", self.selfplay_ramp_rallies)))
        self.ema_timeout = float(state.get("ema_timeout", 0.0))
        self.ema_win_base = float(state.get("ema_win_base", 0.0))
        # The old denominator cannot be reconstructed; require fresh baseline evidence for pending promotion.
        if "completed_rallies" not in state and not self.in_selfplay:
            self.warmup_rallies = 0
            self.ema_win_base = 0.0
        self.ema_win_hist = float(state.get("ema_win_hist", 0.5))
        self.ema_win_self = float(state.get("ema_win_self", 0.5))
        self.ema_serve_fault = float(state.get("ema_serve_fault", 0.0))
        self.ema_self_fall = float(state.get("ema_self_fall", 0.0))
        self.ema_rally_hits = float(state.get("ema_rally_hits", 0.0))
        serialized_snapshots = state.get("snapshots", [])
        # Reject an old 5D (or otherwise incompatible) pool before mutating the live archive. Previously
        # these actors loaded successfully and failed only when act_historical wrote into the 6D buffer.
        for index, item in enumerate(serialized_snapshots):
            sd = item["state_dict"]
            in_d = int(sd["0.weight"].shape[1])
            last_idx = max(int(k.split(".")[0]) for k in sd if k.endswith(".weight") and sd[k].ndim == 2)
            out_d = int(sd[f"{last_idx}.weight"].shape[0])
            if in_d != self.actor_in_dim or out_d != self.actor_out_dim:
                raise ValueError(
                    f"PFSP snapshot {index} has actor dims {in_d}->{out_d}, but this pool requires "
                    f"{self.actor_in_dim}->{self.actor_out_dim}; load it with its matching tactical contract."
                )
        self.snapshots.clear()
        for item in serialized_snapshots:
            sd = item["state_dict"]
            h_dims = infer_ln_mlp_hidden_dims(sd, prefix="")
            in_d = int(sd["0.weight"].shape[1])
            last_idx = max(int(k.split(".")[0]) for k in sd if k.endswith(".weight") and sd[k].ndim == 2)
            out_d = int(sd[f"{last_idx}.weight"].shape[0])
            actor = build_ln_mlp(in_d, out_d, h_dims, activation=self.activation).to(self.device)
            actor.load_state_dict(sd, strict=True)
            actor.eval()
            for p in actor.parameters():
                p.requires_grad_(False)
            self.snapshots.append(
                ArchivedOpponent(
                    tag=str(item["tag"]),
                    iteration=int(item["iteration"]),
                    actor=actor,
                    ema_learner_win=float(item.get("ema_learner_win", 0.5)),
                    games=int(item.get("games", 0)),
                )
            )
        self.last_archive_iter = int(
            state.get("last_archive_iter", max((s.iteration for s in self.snapshots), default=0))
        )
        # hist_slot indexed the archive that was just replaced, so it is meaningless now.
        self.hist_slot.fill_(-1)
        loaded = len(self.snapshots)
        while self.num_active_snapshots > self.max_snapshots:
            self._retire_one_snapshot()  # nothing references a slot yet, so this deletes immediately
        if len(self.snapshots) < loaded:
            print(
                f"[PFSP] Trimmed loaded archive from {loaded} to {len(self.snapshots)} snapshots "
                f"(max_snapshots={self.max_snapshots}).",
                flush=True,
            )
        # Every court gets a match_type AND a valid hist_slot right away. Without the slot, a hist court's
        # opponent is act_historical()'s all-zero action until that court happens to reset.
        self.assign_on_reset(torch.arange(self.num_courts, device=self.device))
