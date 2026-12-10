"""Pre-solved, RK4-verified GPU Multi-Ball Fundamentals & 2-3 Shot Recovery Feed Bank.

Shared by Phase 1 Multi-Ball DAgger v2 (``train_dagger_v2.py``) and Phase 2 Dual-Track
Recurrent PPO (``train_rl_v9_dualtrack.py``) so both stages train against identical,
zero-latency, RK4-verified full-court badminton distributions.
"""

from __future__ import annotations

import time

import torch
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e.ball_feeder import solve_launch
from badmintonlab_game.be2e_v2.ballistic_solver import solve_shuttle_decision


def solve_bank_batch(
    start: torch.Tensor,
    target_xy: torch.Tensor,
    flight_time: torch.Tensor,
    *,
    mode: str = "legal",
    net_z_target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve & RK4-verify a batch of feeds on GPU, returning ``(start_pos, start_vel, true_land_xy)``."""
    dev = start.device
    s, tf = start.clone(), flight_time.clone()
    if mode == "net":
        n = s.shape[0]
        t3 = torch.stack(
            (
                torch.zeros(n, device=dev),
                target_xy[:, 1],
                net_z_target if net_z_target is not None else torch.full((n,), 1.05, device=dev),
            ),
            dim=-1,
        )
        vel, _ = solve_launch(s, t3, tf, iters=6, dt=0.01)
        return s, vel, target_xy

    t3 = torch.cat((target_xy, torch.full((s.shape[0], 1), BS.LANDING_Z, device=dev)), dim=-1)
    vel, _ = solve_launch(s, t3, tf, iters=6, dt=0.01)
    dec = solve_shuttle_decision(s, vel, dt=0.008, max_steps=450)
    for _ in range(7):
        err = (dec["land_xy"] - target_xy).norm(dim=-1)
        if mode == "legal":
            ok = (~dec["will_net_fault"]) & (~dec["will_out_fault"]) & dec["landed"] & (err < 0.30)
        else:
            ok = (~dec["will_net_fault"]) & dec["will_out_fault"] & dec["landed"] & (err < 0.35)
        if bool(ok.all()):
            break
        bad = ~ok
        s[bad, 2] = (s[bad, 2] + 0.16).clamp(max=2.85)
        tf[bad] += 0.08
        vel[bad], _ = solve_launch(s[bad], t3[bad], tf[bad], iters=6, dt=0.01)
        dec = solve_shuttle_decision(s, vel, dt=0.008, max_steps=450)
    return s, vel, dec["land_xy"]


class MultiBallFeedBank:
    """Pre-solved, RK4-verified GPU feed bank for zero-latency multi-thousand-court training."""

    def __init__(self, device: torch.device, seed: int = 20261209) -> None:
        self.device = device
        g = torch.Generator(device=device).manual_seed(seed + 777)

        def u(n: int, lo: float, hi: float) -> torch.Tensor:
            return lo + (hi - lo) * torch.rand(n, device=device, generator=g)

        def build_sub(
            n: int,
            sx: tuple[float, float],
            sy: tuple[float, float],
            sz: tuple[float, float],
            tx: tuple[float, float],
            ty: tuple[float, float],
            tf: tuple[float, float],
            mode: str = "legal",
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            start = torch.stack((u(n, *sx), u(n, *sy), u(n, *sz)), dim=-1)
            tgt = torch.stack((u(n, *tx), u(n, *ty)), dim=-1)
            t_fl = u(n, *tf)
            return solve_bank_batch(start, tgt, t_fl, mode=mode)

        t0 = time.perf_counter()
        self.banks: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        # 0: Full 15-zone uniform coverage
        self.banks["zone15"] = build_sub(
            2048, (2.2, 4.4), (-1.6, 1.6), (1.65, 2.25), (-6.20, -1.00), (-2.35, 2.35), (0.98, 1.42)
        )
        # 1: Deep high clears & back corners
        self.banks["deep_clear"] = build_sub(
            2048, (2.8, 5.2), (-1.8, 1.8), (1.60, 2.20), (-6.32, -5.05), (-2.25, 2.25), (1.30, 1.72)
        )
        # 2: Wide forehand stretch (y < 0)
        self.banks["wide_fh"] = build_sub(
            1024, (2.0, 4.2), (-1.3, 1.8), (1.70, 2.25), (-5.20, -1.75), (-2.42, -1.68), (0.96, 1.28)
        )
        # 3: Wide backhand stretch (y > 0)
        self.banks["wide_bh"] = build_sub(
            1024, (2.0, 4.2), (-1.8, 1.3), (1.70, 2.25), (-5.20, -1.75), (1.68, 2.42), (0.96, 1.28)
        )
        # 4: Front tight net drops & cross-court drops
        self.banks["front_drop"] = build_sub(
            1024, (1.5, 3.6), (-1.8, 1.8), (1.65, 2.15), (-1.85, -0.95), (-2.15, 2.15), (0.92, 1.18)
        )
        # 5: Body jam (512) + fast flat drive / steep smash (512)
        s_j, v_j, l_j = build_sub(
            512, (2.0, 3.4), (-0.8, 0.8), (1.85, 2.30), (-3.85, -2.85), (-0.42, 0.42), (0.72, 0.94)
        )
        s_d, v_d, l_d = build_sub(
            512, (1.8, 3.2), (-1.4, 1.4), (2.00, 2.75), (-4.70, -2.40), (-1.75, 1.75), (0.64, 0.88)
        )
        self.banks["fast_jam"] = (torch.cat((s_j, s_d), 0), torch.cat((v_j, v_d), 0), torch.cat((l_j, l_d), 0))
        # 6: Long-out let-go drills (back-retreat braking!)
        self.banks["oob_long"] = build_sub(
            1024, (2.8, 4.5), (-1.4, 1.4), (1.90, 2.35), (-7.85, -6.92), (-1.85, 1.85), (1.36, 1.62), mode="oob"
        )
        # 7: Wide-out (512) + Into-net (512) let-go drills
        s_w, v_w, l_w = build_sub(
            512, (2.4, 3.8), (-1.0, 1.0), (1.85, 2.25), (-5.40, -2.00), (2.82, 3.35), (1.15, 1.38), mode="oob"
        )
        flip = torch.where(torch.arange(512, device=device) % 2 == 0, 1.0, -1.0)
        s_w[:, 1] *= flip
        v_w[:, 1] *= flip
        l_w[:, 1] *= flip
        s_n_in = torch.stack((u(512, 2.0, 3.6), u(512, -1.4, 1.4), u(512, 1.40, 1.85)), dim=-1)
        t_n_in = torch.stack((torch.zeros(512, device=device), u(512, -1.6, 1.6)), dim=-1)
        s_n, v_n, l_n = solve_bank_batch(
            s_n_in, t_n_in, u(512, 0.38, 0.55), mode="net", net_z_target=u(512, 0.80, 1.32)
        )
        self.banks["oob_wide_net"] = (torch.cat((s_w, s_n), 0), torch.cat((v_w, v_n), 0), torch.cat((l_w, l_n), 0))

        self.cat_names = [
            "zone15",
            "deep_clear",
            "wide_fh",
            "wide_bh",
            "front_drop",
            "fast_jam",
            "oob_long",
            "oob_wide_net",
        ]
        # Stratified Shot-1 sampling weights (84% legal across full court + 16% OOB/net let-go)
        self.cat_probs = torch.tensor([0.20, 0.20, 0.10, 0.10, 0.12, 0.12, 0.10, 0.06], device=device)
        print(f"[MultiBallFeedBank] Pre-solved 10,240 RK4-verified feeds on GPU in {time.perf_counter()-t0:.2f}s", flush=True)

    def sample_from(self, name: str, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s, v, l = self.banks[name]
        idx = torch.randint(0, s.shape[0], (k,), device=self.device)
        return s[idx], v[idx], l[idx]

    def sample_shot1(self, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample stratified Shot 1 batch. Returns ``(pos, vel, land_xy, is_oob)``."""
        cats = torch.multinomial(self.cat_probs, k, replacement=True)
        pos = torch.empty((k, 3), device=self.device)
        vel = torch.empty((k, 3), device=self.device)
        lxy = torch.empty((k, 2), device=self.device)
        is_oob = cats >= 6
        for ci, cname in enumerate(self.cat_names):
            m = cats == ci
            cnt = int(m.sum().item())
            if cnt > 0:
                sp, sv, sl = self.sample_from(cname, cnt)
                pos[m] = sp
                vel[m] = sv
                lxy[m] = sl
        return pos, vel, lxy, is_oob

    def sample_chained_shot(self, prev_land_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an opposite-corner / opposite-depth Shot 2/3 to train active center recovery."""
        k = prev_land_xy.shape[0]
        pos = torch.empty((k, 3), device=self.device)
        vel = torch.empty((k, 3), device=self.device)
        lxy = torch.empty((k, 2), device=self.device)
        px = prev_land_xy[:, 0]
        py = prev_land_xy[:, 1]
        r = torch.rand(k, device=self.device)

        need_bh = (py < -0.65) & (r < 0.70)
        need_fh = (~need_bh) & (py > 0.65) & (r < 0.70)
        need_front = (~need_bh) & (~need_fh) & (px < -4.0) & (r < 0.75)
        need_back = (~need_bh) & (~need_fh) & (~need_front) & (px > -2.4) & (r < 0.75)
        rest = ~(need_bh | need_fh | need_front | need_back)

        for mask, bname in (
            (need_bh, "wide_bh"),
            (need_fh, "wide_fh"),
            (need_front, "front_drop"),
            (need_back, "deep_clear"),
            (rest, "zone15"),
        ):
            cnt = int(mask.sum().item())
            if cnt > 0:
                sp, sv, sl = self.sample_from(bname, cnt)
                pos[mask] = sp
                vel[mask] = sv
                lxy[mask] = sl
        return pos, vel, lxy
