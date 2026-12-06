"""Online 3-head Saveability Critic for distinguishing saveable blind spots vs. unreachable dead balls.

Training-only module (never exported into ``policy.pt`` and free of Isaac Sim imports so every
feature transform, buffer, loss, and AUC/calibration metric can be unit-tested offline).

The critic predicts per-incoming-shot recovery probabilities at the exact moment of opponent contact:
  - ``pi_head``:   fast sliding-window estimate ``P_pi(s0)`` of the current learner policy
  - ``v2_head``:   stable teacher estimate ``P_v2(s0)`` from opponent V2 defense on the opposite half
  - ``best_head``: asymmetric upper-envelope estimate ``P_best(s0)`` fed by learner shots and
                   GRPO counterfactual breakthroughs (pos_weight > 1 so proven rescues expand the frontier)

Upper-bound feasibility is ``P_feas = max(P_pi, P_v2, P_best)`` (only activating heads with enough
samples), and learnability / regret is ``P_feas * (1 - P_pi)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e_v2.ballistic_solver import _rk4_step
from badmintonlab_game.be2e_v3.rewards import outgoing_shot_quality_reward

SAVEABILITY_FEAT_DIM = 30
POL_LEARNER = 0
POL_V2 = 1
POL_OTHER = 2


def rot_z180_quat(q: torch.Tensor) -> torch.Tensor:
    """Left-multiply wxyz quaternion(s) by 180-deg yaw rotation q_z180 = (0, 0, 0, 1)."""
    return torch.stack((-q[..., 3], -q[..., 2], q[..., 1], q[..., 0]), dim=-1)


def canonicalize_defender_state(
    sh_pos: torch.Tensor,
    sh_vel: torch.Tensor,
    rb_pos: torch.Tensor,
    rb_vel: torch.Tensor,
    rb_quat: torch.Tensor,
    rk_pos: torch.Tensor,
    defender_side: torch.Tensor | int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform court-local vectors/quaternions into the defender's canonical frame (defender owns x < 0)."""
    sh_p = sh_pos.float().clone()
    sh_v = sh_vel.float().clone()
    rb_p = rb_pos.float().clone()
    rb_v = rb_vel.float().clone()
    rb_q = rb_quat.float().clone()
    rk_p = rk_pos.float().clone()

    if isinstance(defender_side, int):
        if defender_side == 1:
            sh_p[:, :2] = -sh_p[:, :2]
            sh_v[:, :2] = -sh_v[:, :2]
            rb_p[:, :2] = -rb_p[:, :2]
            rb_v[:, :2] = -rb_v[:, :2]
            rk_p[:, :2] = -rk_p[:, :2]
            rb_q = rot_z180_quat(rb_q)
        return sh_p, sh_v, rb_p, rb_v, rb_q, rk_p

    flip = (defender_side == 1).to(device=sh_p.device)
    if bool(flip.any().item()):
        sgn = torch.where(flip, -1.0, 1.0).unsqueeze(-1)
        sh_p[:, :2] = sh_p[:, :2] * sgn
        sh_v[:, :2] = sh_v[:, :2] * sgn
        rb_p[:, :2] = rb_p[:, :2] * sgn
        rb_v[:, :2] = rb_v[:, :2] * sgn
        rk_p[:, :2] = rk_p[:, :2] * sgn
        rb_q = torch.where(flip.unsqueeze(-1), rot_z180_quat(rb_q), rb_q)
    return sh_p, sh_v, rb_p, rb_v, rb_q, rk_p


@torch.no_grad()
def extract_saveability_features_batch(
    sh_pos_c: torch.Tensor,
    sh_vel_c: torch.Tensor,
    rb_pos_c: torch.Tensor,
    rb_vel_c: torch.Tensor,
    rb_quat_c: torch.Tensor,
    rk_pos_c: torch.Tensor,
    *,
    hit_height_m: float = 0.85,
    arm_reach_m: float = 0.85,
    react_time_s: float = 0.15,
    dt: float = 0.01,
    max_steps: int = 250,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 30-D canonical physics features, in-bounds incoming mask, and required speed ``v_req``.

    All inputs must be in the defender's canonical court frame (defender owns ``x < 0``,
    net at ``x = 0``, facing ``+x`` toward the opponent).
    """
    k = int(sh_pos_c.shape[0])
    dev = sh_pos_c.device
    if k == 0:
        return (
            torch.empty((0, SAVEABILITY_FEAT_DIM), dtype=torch.float32, device=dev),
            torch.empty((0,), dtype=torch.bool, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
        )

    half_len = float(BS.COURT_HALF_LEN)
    singles_w = float(BS.SINGLES_HALF_W)
    doubles_w = float(BS.DOUBLES_HALF_W)
    landing_z = float(BS.LANDING_Z)

    p = sh_pos_c.float().clone()
    v = sh_vel_c.float().clone()

    landed = p[:, 2] <= landing_z
    p_land = p.clone()
    t_land = torch.zeros(k, dtype=torch.float32, device=dev)
    hit_found = torch.zeros(k, dtype=torch.bool, device=dev)
    p_hit = p.clone()
    t_hit = torch.zeros(k, dtype=torch.float32, device=dev)
    net_fault = torch.zeros(k, dtype=torch.bool, device=dev)
    crossed_to_def = p[:, 0] < 0.0

    for step in range(max_steps):
        stopped = landed | net_fault
        if step % 10 == 0 and bool(stopped.all()):
            break
        live = ~stopped
        p_new, v_new = _rk4_step(p, v, dt)
        t_cur = (step + 1) * dt

        # Incoming net crossing (+x -> -x at x = 0)
        cross_in = live & (~crossed_to_def) & (p[:, 0] >= 0.0) & (p_new[:, 0] < 0.0)
        if bool(cross_in.any()):
            dx = (p[:, 0] - p_new[:, 0]).clamp_min(1e-9)
            f_n = (p[:, 0] / dx).clamp(0.0, 1.0)
            y_c = p[:, 1] + f_n * (p_new[:, 1] - p[:, 1])
            z_c = p[:, 2] + f_n * (p_new[:, 2] - p[:, 2])
            net_h = BS.net_height_at_y(y_c)
            nf = cross_in & (y_c.abs() <= doubles_w) & (z_c < net_h)
            net_fault = net_fault | nf
            crossed_to_def = crossed_to_def | (cross_in & (~nf))

        live_after_net = live & (~net_fault)
        hit_now = (
            live_after_net
            & (~hit_found)
            & (p_new[:, 0] < 0.0)
            & (p_new[:, 2] <= float(hit_height_m))
            & (v_new[:, 2] < 0.0)
        )
        if bool(hit_now.any()):
            hit_found = hit_found | hit_now
            p_hit = torch.where(hit_now.unsqueeze(-1), p_new, p_hit)
            t_hit = torch.where(hit_now, torch.full_like(t_hit, t_cur), t_hit)

        land_now = live_after_net & (p_new[:, 2] <= landing_z)
        if bool(land_now.any()):
            dz = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
            f_g = ((p[:, 2] - landing_z) / dz).clamp(0.0, 1.0)
            p_g = p + f_g.unsqueeze(-1) * (p_new - p)
            p_land = torch.where(land_now.unsqueeze(-1), p_g, p_land)
            t_land = torch.where(land_now, torch.full_like(t_land, t_cur), t_land)
            landed = landed | land_now

        p = torch.where(live.unsqueeze(-1), p_new, p)
        v = torch.where(live.unsqueeze(-1), v_new, v)

    p_hit = torch.where(hit_found.unsqueeze(-1), p_hit, p_land)
    t_hit = torch.where(hit_found, t_hit, t_land)

    in_bounds = (
        landed
        & (~net_fault)
        & (p_land[:, 0] < -0.10)
        & (p_land[:, 0] > -half_len)
        & (p_land[:, 1].abs() < singles_w)
    )

    dx_hit = p_hit[:, 0] - rb_pos_c[:, 0]
    dy_hit = p_hit[:, 1] - rb_pos_c[:, 1]
    d_hit = torch.hypot(dx_hit, dy_hit).clamp_min(1e-4)
    t_eff = (t_hit - float(react_time_s)).clamp_min(0.15)
    v_req = (d_hit - float(arm_reach_m)).clamp_min(0.0) / t_eff

    q_unit = rb_quat_c / rb_quat_c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    qw, qx, qy, qz = q_unit[:, 0], q_unit[:, 1], q_unit[:, 2], q_unit[:, 3]
    fwd_x = 1.0 - 2.0 * (qy * qy + qz * qz)
    fwd_y = 2.0 * (qx * qy + qw * qz)
    fnorm = torch.hypot(fwd_x, fwd_y).clamp_min(1e-6)
    cos_yaw = fwd_x / fnorm
    sin_yaw = fwd_y / fnorm
    gz = (1.0 - 2.0 * (qx * qx + qy * qy)).clamp(-1.0, 1.0)
    tilt = torch.acos(gz)

    rb_spd = torch.hypot(rb_vel_c[:, 0], rb_vel_c[:, 1])
    v_toward = (rb_vel_c[:, 0] * dx_hit + rb_vel_c[:, 1] * dy_hit) / d_hit
    dx_body = cos_yaw * dx_hit + sin_yaw * dy_hit
    dy_body = -sin_yaw * dx_hit + cos_yaw * dy_hit
    rk_dx = p_hit[:, 0] - rk_pos_c[:, 0]
    rk_dy = p_hit[:, 1] - rk_pos_c[:, 1]

    feats = torch.stack(
        [
            p_hit[:, 0] / half_len,
            p_hit[:, 1] / singles_w,
            t_hit,
            p_land[:, 0] / half_len,
            p_land[:, 1] / singles_w,
            t_land,
            dx_hit / 4.0,
            dy_hit / 4.0,
            d_hit / 4.0,
            v_req / 3.0,
            dx_body / 4.0,
            dy_body / 4.0,
            rb_pos_c[:, 0] / half_len,
            rb_pos_c[:, 1] / singles_w,
            rb_pos_c[:, 2],
            rb_vel_c[:, 0] / 3.0,
            rb_vel_c[:, 1] / 3.0,
            rb_spd / 3.0,
            v_toward / 3.0,
            cos_yaw,
            sin_yaw,
            tilt,
            rk_dx / 4.0,
            rk_dy / 4.0,
            sh_pos_c[:, 0] / half_len,
            sh_pos_c[:, 1] / singles_w,
            sh_pos_c[:, 2] / 3.0,
            sh_vel_c[:, 0] / 15.0,
            sh_vel_c[:, 1] / 10.0,
            sh_vel_c[:, 2] / 10.0,
        ],
        dim=-1,
    )
    return feats, in_bounds, v_req


@torch.no_grad()
def extract_saveability_features_from_snapshot(
    snapshot: Any,
    learner_side: int,
) -> tuple[torch.Tensor, bool, float]:
    """Fallback 30-D saveability feature extraction directly from a ``CourtStateSnapshot``.

    Used for legacy ``FailureCase`` objects saved without cached ``saveability_feats``.
    Approximates the defender racket sweet spot from the pelvis root state when body link
    positions are absent from the snapshot.
    """
    side = int(learner_side)
    sh_root = snapshot.tensors["shuttle.root_state_w"][:1].float()
    rb_root = snapshot.tensors[f"robot_{side}.root_state_w"][:1].float()
    sh_p = sh_root[:, 0:3]
    sh_v = sh_root[:, 7:10]
    rb_p = rb_root[:, 0:3]
    rb_q = rb_root[:, 3:7]
    rb_v = rb_root[:, 7:10]
    # Approximate racket position near defender right-hand offset in canonical frame
    sh_pc, sh_vc, rb_pc, rb_vc, rb_qc, _ = canonicalize_defender_state(sh_p, sh_v, rb_p, rb_v, rb_q, rb_p, side)
    rk_pc = rb_pc.clone()
    rk_pc[:, 0] = rk_pc[:, 0] + 0.25
    rk_pc[:, 1] = rk_pc[:, 1] - 0.25
    rk_pc[:, 2] = rk_pc[:, 2] + 0.20
    feats, in_b, v_req = extract_saveability_features_batch(sh_pc, sh_vc, rb_pc, rb_vc, rb_qc, rk_pc)
    return feats[0], bool(in_b[0].item()), float(v_req[0].item())


def compute_roc_auc(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
    """Exact rank-based ROC-AUC on 1D tensors; returns NaN if only one class is present."""
    y_t = y_true.detach().float().reshape(-1).cpu()
    y_s = y_score.detach().float().reshape(-1).cpu()
    pos = y_t > 0.5
    neg = ~pos
    n_pos = int(pos.sum().item())
    n_neg = int(neg.sum().item())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(y_s, stable=True)
    sorted_s = y_s[order]
    ranks = torch.arange(1, len(y_s) + 1, dtype=torch.float64)
    # Assign average rank to tied scores for exact Mann-Whitney U
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and float(sorted_s[j].item()) == float(sorted_s[i].item()):
            j += 1
        if j - i > 1:
            ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    inv_ranks = torch.empty_like(ranks)
    inv_ranks[order] = ranks
    auc = (inv_ranks[pos].sum().item() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


class _ShotRingBuffer:
    """Fixed-capacity ring buffer storing (feats [30], clean_save, contact) on CPU."""

    def __init__(self, capacity: int, feat_dim: int = SAVEABILITY_FEAT_DIM) -> None:
        if capacity < 1:
            raise ValueError("Buffer capacity must be positive")
        self.capacity = int(capacity)
        self.feat_dim = int(feat_dim)
        self.feats = torch.zeros((self.capacity, self.feat_dim), dtype=torch.float32)
        self.clean = torch.zeros((self.capacity,), dtype=torch.float32)
        self.contact = torch.zeros((self.capacity,), dtype=torch.float32)
        self.size = 0
        self.ptr = 0
        self.total_added = 0

    def __len__(self) -> int:
        return self.size

    def add(self, feats: torch.Tensor, clean: torch.Tensor, contact: torch.Tensor) -> int:
        n = int(feats.shape[0])
        if n == 0:
            return 0
        f = feats.detach().cpu().float()
        yc = clean.detach().cpu().float().reshape(-1)
        yk = contact.detach().cpu().float().reshape(-1)
        finite = torch.isfinite(f).all(dim=-1) & torch.isfinite(yc) & torch.isfinite(yk)
        if not bool(finite.all().item()):
            f, yc, yk = f[finite], yc[finite], yk[finite]
            n = int(f.shape[0])
            if n == 0:
                return 0
        if n >= self.capacity:
            self.feats.copy_(f[-self.capacity :])
            self.clean.copy_(yc[-self.capacity :])
            self.contact.copy_(yk[-self.capacity :])
            self.size = self.capacity
            self.ptr = 0
        else:
            end = self.ptr + n
            if end <= self.capacity:
                self.feats[self.ptr : end] = f
                self.clean[self.ptr : end] = yc
                self.contact[self.ptr : end] = yk
            else:
                first = self.capacity - self.ptr
                self.feats[self.ptr :] = f[:first]
                self.clean[self.ptr :] = yc[:first]
                self.contact[self.ptr :] = yk[:first]
                rem = n - first
                self.feats[:rem] = f[first:]
                self.clean[:rem] = yc[first:]
                self.contact[:rem] = yk[first:]
            self.ptr = end % self.capacity
            self.size = min(self.capacity, self.size + n)
        self.total_added += n
        return n

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (min(batch_size, self.size),))
        return (
            self.feats[idx].to(device),
            self.clean[idx].to(device),
            self.contact[idx].to(device),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "feat_dim": self.feat_dim,
            "size": self.size,
            "ptr": self.ptr,
            "total_added": self.total_added,
            "feats": self.feats[: self.size].clone(),
            "clean": self.clean[: self.size].clone(),
            "contact": self.contact[: self.size].clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        n = int(state["size"])
        self.size = 0
        self.ptr = 0
        if n > 0:
            self.add(state["feats"][:n], state["clean"][:n], state["contact"][:n])
        self.total_added = int(state.get("total_added", self.size))


class ThreeHeadSaveabilityCritic(nn.Module):
    """Lightweight 30-D MLP predicting current learner, V2 teacher, and expanding frontier saveability."""

    def __init__(
        self,
        in_dim: int = SAVEABILITY_FEAT_DIM,
        hidden_dim: int = 128,
        *,
        pi_capacity: int = 12_000,
        v2_capacity: int = 24_000,
        best_capacity: int = 32_000,
        best_pos_weight: float = 2.0,
        min_head_samples: int = 64,
        lr: float = 2e-3,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.best_pos_weight = float(best_pos_weight)
        self.min_head_samples = int(min_head_samples)

        self.register_buffer("obs_mean", torch.zeros(self.in_dim))
        self.register_buffer("obs_inv_std", torch.ones(self.in_dim))
        self.encoder = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        # Each head outputs [clean_save_logit, contact_logit]
        self.pi_head = nn.Linear(self.hidden_dim, 2)
        self.v2_head = nn.Linear(self.hidden_dim, 2)
        self.best_head = nn.Linear(self.hidden_dim, 2)

        self.pi_buf = _ShotRingBuffer(pi_capacity, self.in_dim)
        self.v2_buf = _ShotRingBuffer(v2_capacity, self.in_dim)
        self.best_buf = _ShotRingBuffer(best_capacity, self.in_dim)
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=float(lr), weight_decay=1e-4)
        self.update_steps = 0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = ((x.float() - self.obs_mean) * self.obs_inv_std).clamp(-5.0, 5.0)
        z = self.encoder(xn)
        return self.pi_head(z), self.v2_head(z), self.best_head(z)

    def has_warm_head(self, head: str) -> bool:
        buf = {"pi": self.pi_buf, "v2": self.v2_buf, "best": self.best_buf}[head]
        return len(buf) >= self.min_head_samples and self.update_steps > 0

    def add_online_samples(
        self,
        feats: torch.Tensor,
        pol_ids: torch.Tensor,
        clean_save: torch.Tensor,
        contact: torch.Tensor,
    ) -> dict[str, int]:
        """Ingest online shots from PFSP rollouts into the three timescale buffers."""
        f_cpu = feats.detach().cpu().float()
        p_cpu = pol_ids.detach().cpu().long().reshape(-1)
        c_cpu = clean_save.detach().cpu().float().reshape(-1)
        k_cpu = contact.detach().cpu().float().reshape(-1)
        m_pi = p_cpu == POL_LEARNER
        m_v2 = p_cpu == POL_V2
        n_pi = self.pi_buf.add(f_cpu[m_pi], c_cpu[m_pi], k_cpu[m_pi]) if bool(m_pi.any().item()) else 0
        n_v2 = self.v2_buf.add(f_cpu[m_v2], c_cpu[m_v2], k_cpu[m_v2]) if bool(m_v2.any().item()) else 0
        # Best/frontier buffer absorbs learner shots and V2 successes to track upper reachability
        n_best = 0
        if n_pi > 0:
            n_best += self.best_buf.add(f_cpu[m_pi], c_cpu[m_pi], k_cpu[m_pi])
        m_v2_pos = m_v2 & (c_cpu > 0.5)
        if bool(m_v2_pos.any().item()):
            n_best += self.best_buf.add(f_cpu[m_v2_pos], c_cpu[m_v2_pos], k_cpu[m_v2_pos])
        return {"pi": n_pi, "v2": n_v2, "best": n_best}

    def add_grpo_breakthroughs(self, feats: torch.Tensor, *, repeats: int = 2) -> int:
        """Feed newly discovered GRPO recoveries into best_buf to expand the frontier envelope."""
        n = int(feats.shape[0])
        if n == 0:
            return 0
        ones = torch.ones((n,), dtype=torch.float32)
        added = 0
        for _ in range(max(1, int(repeats))):
            added += self.best_buf.add(feats, ones, ones)
        return added

    def _refresh_norm(self) -> None:
        chunks = [b.feats[: b.size] for b in (self.pi_buf, self.v2_buf, self.best_buf) if b.size > 0]
        if not chunks:
            return
        cat = torch.cat(chunks, dim=0)
        mean = cat.mean(dim=0)
        std = cat.std(dim=0, unbiased=False).clamp_min(1e-3)
        self.obs_mean.copy_(mean.to(self.obs_mean.device))
        self.obs_inv_std.copy_((1.0 / std).to(self.obs_inv_std.device))

    def train_online(self, *, steps: int = 16, batch_size: int = 256) -> dict[str, float]:
        """Run fast (<5 ms) supervised updates over active timescale buffers."""
        ready_pi = len(self.pi_buf) >= self.min_head_samples
        ready_v2 = len(self.v2_buf) >= self.min_head_samples
        ready_best = len(self.best_buf) >= self.min_head_samples
        if not (ready_pi or ready_v2 or ready_best):
            return {
                "SaveCrit/updates": 0.0,
                "SaveCrit/pi_buf": float(len(self.pi_buf)),
                "SaveCrit/v2_buf": float(len(self.v2_buf)),
                "SaveCrit/best_buf": float(len(self.best_buf)),
            }

        self._refresh_norm()
        dev = self.obs_mean.device
        bce = nn.BCEWithLogitsLoss(reduction="none")
        pos_w = torch.tensor([self.best_pos_weight, self.best_pos_weight], device=dev)
        bce_best = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        self.train()
        loss_sum = 0.0
        for _ in range(max(1, int(steps))):
            loss = torch.zeros((), device=dev)
            n_terms = 0
            if ready_pi:
                xf, yc, yk = self.pi_buf.sample(batch_size, dev)
                l_pi, _, _ = self(xf)
                loss = loss + bce(l_pi, torch.stack((yc, yk), dim=-1)).mean()
                n_terms += 1
            if ready_v2:
                xf, yc, yk = self.v2_buf.sample(batch_size, dev)
                _, l_v2, _ = self(xf)
                loss = loss + bce(l_v2, torch.stack((yc, yk), dim=-1)).mean()
                n_terms += 1
            if ready_best:
                xf, yc, yk = self.best_buf.sample(batch_size, dev)
                _, _, l_best = self(xf)
                loss = loss + bce_best(l_best, torch.stack((yc, yk), dim=-1))
                n_terms += 1
            if n_terms > 0:
                loss = loss / float(n_terms)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                self.optimizer.step()
                loss_sum += float(loss.item())
                self.update_steps += 1

        self.eval()
        metrics: dict[str, float] = {
            "SaveCrit/loss": loss_sum / max(1, int(steps)),
            "SaveCrit/updates": float(self.update_steps),
            "SaveCrit/pi_buf": float(len(self.pi_buf)),
            "SaveCrit/v2_buf": float(len(self.v2_buf)),
            "SaveCrit/best_buf": float(len(self.best_buf)),
        }
        with torch.no_grad():
            if ready_pi:
                xf, yc, _ = self.pi_buf.sample(min(1024, len(self.pi_buf)), dev)
                l_pi, _, _ = self(xf)
                p_pi = torch.sigmoid(l_pi[:, 0])
                auc_pi = compute_roc_auc(yc, p_pi)
                if math.isfinite(auc_pi):
                    metrics["SaveCrit/auc_pi"] = auc_pi
                metrics["SaveCrit/mean_p_pi"] = float(p_pi.mean().item())
            if ready_v2:
                xf, yc, _ = self.v2_buf.sample(min(1024, len(self.v2_buf)), dev)
                _, l_v2, _ = self(xf)
                p_v2 = torch.sigmoid(l_v2[:, 0])
                auc_v2 = compute_roc_auc(yc, p_v2)
                if math.isfinite(auc_v2):
                    metrics["SaveCrit/auc_v2"] = auc_v2
                metrics["SaveCrit/mean_p_v2"] = float(p_v2.mean().item())
        return metrics

    @torch.no_grad()
    def predict_scores(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict saveability probabilities and regret for a batch of 30-D features."""
        was_training = self.training
        self.eval()
        try:
            dev = self.obs_mean.device
            x = feats.to(device=dev, dtype=torch.float32)
            n = int(x.shape[0])
            if n == 0:
                empty = torch.empty((0,), dtype=torch.float32, device=dev)
                return {
                    "p_pi": empty,
                    "p_v2": empty,
                    "p_best": empty,
                    "p_feas": empty,
                    "p_reach": empty,
                    "regret": empty,
                    "v2_gap": empty,
                }
            warm_pi = self.has_warm_head("pi")
            warm_v2 = self.has_warm_head("v2")
            warm_best = self.has_warm_head("best")
            if not (warm_pi or warm_v2 or warm_best):
                # Cold-start safe neutral estimates so nothing gets erroneously filtered
                half = torch.full((n,), 0.5, dtype=torch.float32, device=dev)
                zeros = torch.zeros((n,), dtype=torch.float32, device=dev)
                return {
                    "p_pi": half,
                    "p_v2": half,
                    "p_best": half,
                    "p_feas": half,
                    "p_reach": half,
                    "regret": torch.full((n,), 0.25, dtype=torch.float32, device=dev),
                    "v2_gap": zeros,
                }
            l_pi, l_v2, l_best = self(x)
            p_pi_all = torch.sigmoid(l_pi)
            p_v2_all = torch.sigmoid(l_v2)
            p_best_all = torch.sigmoid(l_best)

            p_pi = p_pi_all[:, 0] if warm_pi else torch.full((n,), 0.5, device=dev)
            p_v2 = p_v2_all[:, 0] if warm_v2 else torch.zeros((n,), device=dev)
            p_best = p_best_all[:, 0] if warm_best else torch.zeros((n,), device=dev)

            feas_parts = []
            reach_parts = []
            if warm_pi:
                feas_parts.append(p_pi)
                reach_parts.append(p_pi_all[:, 1])
            if warm_v2:
                feas_parts.append(p_v2)
                reach_parts.append(p_v2_all[:, 1])
            if warm_best:
                feas_parts.append(p_best)
                reach_parts.append(p_best_all[:, 1])
            p_feas = torch.stack(feas_parts, dim=0).amax(dim=0)
            p_reach = torch.stack(reach_parts, dim=0).amax(dim=0)
            regret = p_feas * (1.0 - p_pi)
            v2_gap = (p_v2 - p_pi).clamp_min(0.0) if (warm_v2 and warm_pi) else torch.zeros((n,), device=dev)
            return {
                "p_pi": p_pi,
                "p_v2": p_v2,
                "p_best": p_best,
                "p_feas": p_feas,
                "p_reach": p_reach,
                "regret": regret,
                "v2_gap": v2_gap,
            }
        finally:
            if was_training:
                self.train()

    def state_dict_bundle(self) -> dict[str, Any]:
        return {
            "model_state_dict": self.state_dict(),
            "opt_state_dict": self.optimizer.state_dict(),
            "update_steps": self.update_steps,
            "pi_buf": self.pi_buf.state_dict(),
            "v2_buf": self.v2_buf.state_dict(),
            "best_buf": self.best_buf.state_dict(),
        }

    def load_state_dict_bundle(self, bundle: dict[str, Any]) -> None:
        self.load_state_dict(bundle["model_state_dict"], strict=True)
        if "opt_state_dict" in bundle:
            self.optimizer.load_state_dict(bundle["opt_state_dict"])
        self.update_steps = int(bundle.get("update_steps", 0))
        if "pi_buf" in bundle:
            self.pi_buf.load_state_dict(bundle["pi_buf"])
        if "v2_buf" in bundle:
            self.v2_buf.load_state_dict(bundle["v2_buf"])
        if "best_buf" in bundle:
            self.best_buf.load_state_dict(bundle["best_buf"])


@dataclass
class ShotBatchEmission:
    feats: torch.Tensor
    pol_ids: torch.Tensor
    clean_save: torch.Tensor
    contact: torch.Tensor


class OnlineSaveabilityTracker:
    """Per-side incoming-shot tracker that labels every in-bounds shot across all courts without dropping returns.

    Tracks player 0 and player 1 slots independently ``[num_envs, 2]`` so a defender's 15-step
    post-contact upright check never blocks tracking the opponent's new incoming shot on the other slot.
    """

    def __init__(self, num_envs: int, device: torch.device, *, post_contact_steps: int = 15) -> None:
        self.num_envs = int(num_envs)
        self.device = device
        self.post_contact_steps = max(1, int(post_contact_steps))
        self.active = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=device)
        self.pol_id = torch.full((self.num_envs, 2), POL_OTHER, dtype=torch.long, device=device)
        self.feats = torch.zeros((self.num_envs, 2, SAVEABILITY_FEAT_DIM), dtype=torch.float32, device=device)
        self.contacted = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=device)
        self.clean_shot = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=device)
        self.post_steps = torch.zeros((self.num_envs, 2), dtype=torch.long, device=device)

    def reset_all(self) -> None:
        self.active.zero_()
        self.contacted.zero_()
        self.clean_shot.zero_()
        self.post_steps.zero_()

    def reset_courts(self, court_ids: torch.Tensor) -> None:
        if len(court_ids) == 0:
            return
        self.active[court_ids] = False
        self.contacted[court_ids] = False
        self.clean_shot[court_ids] = False
        self.post_steps[court_ids] = 0

    @torch.no_grad()
    def step(
        self,
        *,
        just_hit: torch.Tensor,
        court_fell: torch.Tensor,
        done_mask: torch.Tensor,
        tout_mask: torch.Tensor,
        rally_loser: torch.Tensor,
        foul_mask: torch.Tensor,
        sh_pos_local: torch.Tensor,
        sh_vel: torch.Tensor,
        rb_pos_local: tuple[torch.Tensor, torch.Tensor],
        rb_vel: tuple[torch.Tensor, torch.Tensor],
        rb_quat: tuple[torch.Tensor, torch.Tensor],
        rk_pos_local: tuple[torch.Tensor, torch.Tensor],
        side_pol_ids: torch.Tensor,
    ) -> ShotBatchEmission | None:
        """Advance per-side shot tracking by one control step and emit newly resolved samples."""
        emitted_f: list[torch.Tensor] = []
        emitted_p: list[torch.Tensor] = []
        emitted_c: list[torch.Tensor] = []
        emitted_k: list[torch.Tensor] = []

        def _emit(side: int, mask: torch.Tensor, clean_ok: torch.Tensor, contact_ok: torch.Tensor) -> None:
            if not bool(mask.any().item()):
                return
            ids = mask.nonzero(as_tuple=False).squeeze(-1)
            emitted_f.append(self.feats[ids, side].clone())
            emitted_p.append(self.pol_id[ids, side].clone())
            emitted_c.append(clean_ok[ids].float())
            emitted_k.append(contact_ok[ids].float())
            self.active[ids, side] = False
            self.contacted[ids, side] = False
            self.clean_shot[ids, side] = False
            self.post_steps[ids, side] = 0

        for side in (0, 1):
            opp = 1 - side
            # 1. Resolve already-contacted shots after post_contact_steps, fall, opp return, or rally end
            post_m = self.active[:, side] & self.contacted[:, side]
            if bool(post_m.any().item()):
                self.post_steps[post_m, side] += 1
                fell_now = court_fell[:, side]
                opp_ret = just_hit[:, opp]
                res_m = post_m & (fell_now | (self.post_steps[:, side] >= self.post_contact_steps) | opp_ret | done_mask)
                if bool(res_m.any().item()):
                    def_lost = done_mask & (~tout_mask) & (rally_loser == side)
                    clean_ok = self.clean_shot[:, side] & (~fell_now) & (~def_lost)
                    _emit(side, res_m, clean_ok, torch.ones_like(clean_ok))

            # 2. Defender just touched the incoming ball
            wait_m = self.active[:, side] & (~self.contacted[:, side])
            hit_m = wait_m & just_hit[:, side]
            if bool(hit_m.any().item()):
                hids = hit_m.nonzero(as_tuple=False).squeeze(-1)
                sp = sh_pos_local[hids].clone()
                sv = sh_vel[hids].clone()
                if side == 1:
                    sp[:, :2] = -sp[:, :2]
                    sv[:, :2] = -sv[:, :2]
                _, s_info = outgoing_shot_quality_reward(sp, sv)
                self.contacted[hids, side] = True
                self.clean_shot[hids, side] = s_info["clean_legal"] & (~foul_mask[hids])
                self.post_steps[hids, side] = 0
                imm = done_mask[hids]
                if bool(imm.any().item()):
                    imm_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                    imm_mask[hids[imm]] = True
                    fell_i = court_fell[:, side]
                    lost_i = (~tout_mask) & (rally_loser == side)
                    clean_i = self.clean_shot[:, side] & (~fell_i) & (~lost_i)
                    _emit(side, imm_mask, clean_i, torch.ones_like(clean_i))

            # 3. Uncontacted pending shot ended with rally termination
            end_m = self.active[:, side] & (~self.contacted[:, side]) & done_mask
            if bool(end_m.any().item()):
                # Emit as missed shot ONLY when defender actually lost (incoming ball landed in-bounds!)
                def_lost_u = end_m & (~tout_mask) & (rally_loser == side)
                zeros = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                _emit(side, def_lost_u, zeros, zeros)
                # Otherwise incoming shot itself faulted (out/net/timeout): discard silently
                self.active[end_m, side] = False
                self.contacted[end_m, side] = False
                self.clean_shot[end_m, side] = False
                self.post_steps[end_m, side] = 0

        # 4. Register new incoming shots whenever hitter touches the ball on a live rally
        for hitter in (0, 1):
            defender = 1 - hitter
            new_hit = just_hit[:, hitter] & (~done_mask)
            if bool(new_hit.any().item()):
                hids = new_hit.nonzero(as_tuple=False).squeeze(-1)
                sh_p, sh_v, rb_p, rb_v, rb_q, rk_p = canonicalize_defender_state(
                    sh_pos_local[hids],
                    sh_vel[hids],
                    rb_pos_local[defender][hids],
                    rb_vel[defender][hids],
                    rb_quat[defender][hids],
                    rk_pos_local[defender][hids],
                    defender,
                )
                feats, in_b, _ = extract_saveability_features_batch(sh_p, sh_v, rb_p, rb_v, rb_q, rk_p)
                if bool(in_b.any().item()):
                    vids = hids[in_b]
                    self.active[vids, defender] = True
                    self.pol_id[vids, defender] = side_pol_ids[vids, defender]
                    self.feats[vids, defender] = feats[in_b]
                    self.contacted[vids, defender] = False
                    self.clean_shot[vids, defender] = False
                    self.post_steps[vids, defender] = 0

        if bool(done_mask.any().item()):
            self.reset_courts(done_mask.nonzero(as_tuple=False).squeeze(-1))

        if not emitted_f:
            return None
        return ShotBatchEmission(
            feats=torch.cat(emitted_f, dim=0),
            pol_ids=torch.cat(emitted_p, dim=0),
            clean_save=torch.cat(emitted_c, dim=0),
            contact=torch.cat(emitted_k, dim=0),
        )
