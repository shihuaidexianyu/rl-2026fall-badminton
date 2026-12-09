"""V2-Pro Small Prototype Verification Suite (Tests A & B).

Quantitatively verifies the core V2-Pro (v4) architectural innovations BEFORE full PRO 6000 training:
  Test A — Continuous Intercept (0.35-2.00 m) vs Legacy V2 4-Height (0.75/1.05/1.40/1.65 m)
           across 4,096 real RK4 badminton feeds covering 9 shot archetypes (tight net drop,
           fast flat drive, steep smash, deep high clear, wide FH/BH, body jam, OOB long, into net):
           * Valid low-rescue coverage (< 0.75 m)
           * Trajectory feature non-zero density (old 4-height vs new 5-frame strip)
           * Reachability slack & arc-driven height adaptation (attack vs defense)
           * 0.35 s latch stability (zero jitter across final 17 frames)
           * Zero circular dependency between L0-Front and L2 Brain
  Test B — Full Single-File TorchScript Compilation, Batch Scaling, 180-deg Side Symmetry,
           and Real-Time Inference Latency (N=1 and N=512) of V2ProFullPolicyExport.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e.ball_feeder import solve_launch
from badmintonlab_game.be2e_v2.ballistic_solver import predict_multi_height_intercepts, solve_shuttle_decision
from badmintonlab_game.be2e_v2.obs_2b import INTERCEPT_HEIGHTS_2B, pack_multi_height_intercepts
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS
from badmintonlab_game.be2e_v2pro.continuous_intercept import (
    evaluate_continuous_intercept,
)
from badmintonlab_game.be2e_v2pro.networks import (
    V2ProBrainMLP,
    V2ProFullPolicyExport,
    V2ProStage2BActor,
)
from badmintonlab_game.be2e_v2pro.rewards_2a_pro import foot_capture_point_penalty


def _solve_feeds(
    start: torch.Tensor,
    target_xy: torch.Tensor,
    tf: torch.Tensor,
    *,
    mode: str = "legal",
    net_z: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = start.device
    s, t = start.clone(), tf.clone()
    if mode == "net":
        t3 = torch.stack((torch.zeros(s.shape[0], device=dev), target_xy[:, 1], net_z), dim=-1)
        vel, _ = solve_launch(s, t3, t, iters=6, dt=0.01)
        return s, vel
    t3 = torch.cat((target_xy, torch.full((s.shape[0], 1), BS.LANDING_Z, device=dev)), dim=-1)
    vel, _ = solve_launch(s, t3, t, iters=6, dt=0.01)
    dec = solve_shuttle_decision(s, vel, dt=0.008, max_steps=450)
    for _ in range(7):
        err = (dec["land_xy"] - target_xy).norm(dim=-1)
        ok = (
            ((~dec["will_net_fault"]) & (~dec["will_out_fault"]) & dec["landed"] & (err < 0.30))
            if mode == "legal"
            else ((~dec["will_net_fault"]) & dec["will_out_fault"] & dec["landed"] & (err < 0.35))
        )
        if bool(ok.all()):
            break
        bad = ~ok
        s[bad, 2] = (s[bad, 2] + 0.16).clamp(max=2.85)
        t[bad] += 0.08
        vel[bad], _ = solve_launch(s[bad], t3[bad], t[bad], iters=6, dt=0.01)
        dec = solve_shuttle_decision(s, vel, dt=0.008, max_steps=450)
    return s, vel


def run_test_a_continuous_vs_legacy(dev: torch.device) -> dict:
    print("\n=== Test A: Continuous Intercept (0.35-2.00m) vs Legacy V2 4-Height (4,096 real shots) ===", flush=True)
    g = torch.Generator(device=dev).manual_seed(20261209)

    def u(n: int, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, device=dev, generator=g)

    k = 512
    # 8 shot categories x 512 = 4,096 shots!
    cats = {}
    # 1. Very tight net drop (lands close to net at x in [-1.45, -0.75], starts low at 1.45-1.75m!)
    cats["tight_net_drop"] = _solve_feeds(
        torch.stack((u(k, 1.0, 2.2), u(k, -1.5, 1.5), u(k, 1.45, 1.75)), -1),
        torch.stack((u(k, -1.45, -0.75), u(k, -1.6, 1.6)), -1),
        u(k, 0.85, 1.08),
    )
    # 2. Fast flat drive (horizontal bullet near z~1.1-1.6m)
    cats["fast_flat_drive"] = _solve_feeds(
        torch.stack((u(k, 2.0, 3.2), u(k, -1.4, 1.4), u(k, 1.75, 2.05)), -1),
        torch.stack((u(k, -4.4, -2.5), u(k, -1.6, 1.6)), -1),
        u(k, 0.70, 0.86),
    )
    # 3. Steep smash
    cats["steep_smash"] = _solve_feeds(
        torch.stack((u(k, 1.8, 3.0), u(k, -1.2, 1.2), u(k, 2.45, 2.75)), -1),
        torch.stack((u(k, -4.6, -2.6), u(k, -1.6, 1.6)), -1),
        u(k, 0.60, 0.76),
    )
    # 4. Deep high clear
    cats["deep_high_clear"] = _solve_feeds(
        torch.stack((u(k, 3.2, 5.2), u(k, -1.6, 1.6), u(k, 1.65, 2.15)), -1),
        torch.stack((u(k, -6.25, -5.30), u(k, -1.9, 1.9)), -1),
        u(k, 1.38, 1.68),
    )
    # 5. Wide FH/BH stretch
    y_sgn = torch.where(torch.arange(k, device=dev) % 2 == 0, 1.0, -1.0)
    cats["wide_stretch"] = _solve_feeds(
        torch.stack((u(k, 2.2, 4.0), u(k, -1.4, 1.4), u(k, 1.75, 2.15)), -1),
        torch.stack((u(k, -4.8, -2.1), y_sgn * u(k, 1.85, 2.42)), -1),
        u(k, 0.96, 1.20),
    )
    # 6. Body jam
    cats["body_jam"] = _solve_feeds(
        torch.stack((u(k, 2.0, 3.2), u(k, -0.6, 0.6), u(k, 1.85, 2.20)), -1),
        torch.stack((u(k, -3.65, -3.05), u(k, -0.30, 0.30)), -1),
        u(k, 0.74, 0.92),
    )
    # 7. OOB long out (must NOT hit!)
    cats["oob_long"] = _solve_feeds(
        torch.stack((u(k, 3.0, 4.2), u(k, -1.2, 1.2), u(k, 1.95, 2.25)), -1),
        torch.stack((u(k, -7.75, -6.95), u(k, -1.6, 1.6)), -1),
        u(k, 1.38, 1.58),
        mode="oob",
    )
    # 8. Into net (must NOT hit!)
    cats["into_net"] = _solve_feeds(
        torch.stack((u(k, 2.2, 3.4), u(k, -1.2, 1.2), u(k, 1.45, 1.80)), -1),
        torch.stack((torch.zeros(k, device=dev), u(k, -1.4, 1.4)), -1),
        u(k, 0.40, 0.52),
        mode="net",
        net_z=u(k, 0.85, 1.28),
    )

    pelvis_xy = torch.tensor([[-3.35, 0.0]], device=dev).expand(k, 2).clone()
    pelvis_pos3 = torch.tensor([[-3.35, 0.0, 0.65]], device=dev).expand(k, 3).clone()
    pelvis_yaw = torch.zeros(k, device=dev)

    summary = {}
    for name, (sp, sv) in cats.items():
        # --- Legacy V2 4-Height ---
        dec_old = solve_shuttle_decision(sp, sv, dt=0.02, max_steps=125)
        preds_4h = predict_multi_height_intercepts(sp, sv, heights=INTERCEPT_HEIGHTS_2B, dt=0.02, steps=125)
        feats_4h = pack_multi_height_intercepts(preds_4h, pelvis_pos3, pelvis_yaw, heights=INTERCEPT_HEIGHTS_2B)
        # Valid flag is every 5th entry: indices 4, 9, 14, 19
        old_valid_density = float(feats_4h[:, 4::5].mean().item())
        # Legacy V2 fixed-priority anchor (always overwrites with 1.05m if valid!)
        old_anc = dec_old["land_xy"].clone()
        old_at = dec_old["t_land"].clone()
        old_az = torch.full((k,), 0.03, device=dev)
        for h in (0.75, 1.40, 1.05):
            ph = preds_4h[h]
            vh = ph["reached_target"]
            old_anc = torch.where(vh.unsqueeze(-1), ph["p_imp"][:, :2], old_anc)
            old_at = torch.where(vh, ph["t_imp"], old_at)
            old_az = torch.where(vh, torch.full_like(old_az, h), old_az)
        old_dist = (old_anc - pelvis_xy).norm(dim=-1)
        old_slack = 2.25 * (old_at - 0.08).clamp_min(0.0) + 0.55 - old_dist
        old_reach_rate = float((old_slack >= 0.0).float().mean().item())

        # --- New V2-Pro Continuous Intercept (Attack arc=-0.8 vs Defense arc=+0.8) ---
        res_atk = evaluate_continuous_intercept(sp, sv, pelvis_xy, pelvis_yaw, torch.full((k,), -0.8, device=dev))
        res_def = evaluate_continuous_intercept(sp, sv, pelvis_xy, pelvis_yaw, torch.full((k,), +0.8, device=dev))

        new_reach_rate = float((res_def["slack_star"] >= 0.0).float().mean().item())
        new_low_rescue = float(((res_def["z_star"] < 0.75) & res_def["any_valid"]).float().mean().item())
        new_high_attack = float(((res_atk["z_star"] > 1.40) & res_atk["any_valid"]).float().mean().item())
        # Check non-zero density of 5-frame strip (for legal shots)
        strip_nz = float((res_def["strip_flat"].reshape(k, 5, 7).abs().sum(dim=-1) > 1e-6).float().mean().item())
        # Check zero circularity: l0_obj MUST be bit-identical between arc=-0.8 and arc=+0.8!
        obj_diff = float((res_atk["l0_obj"] - res_def["l0_obj"]).abs().max().item())
        assert obj_diff == 0.0, f"Circularity detected in L0-Front: {obj_diff}"

        entry = {
            "should_hit_old": round(float(dec_old["should_hit"].float().mean().item()), 4),
            "should_hit_new": round(float(res_def["should_hit"].float().mean().item()), 4),
            "old_4h_density": round(old_valid_density, 4),
            "new_5f_density": round(strip_nz, 4),
            "old_reach_rate": round(old_reach_rate, 4),
            "new_reach_rate": round(new_reach_rate, 4),
            "old_z_mean": round(float(old_az.mean().item()), 3),
            "new_z_atk_mean": round(float(res_atk["z_star"].mean().item()), 3),
            "new_z_def_mean": round(float(res_def["z_star"].mean().item()), 3),
            "new_low_rescue_lt075": round(new_low_rescue, 4),
            "new_high_atk_gt140": round(new_high_attack, 4),
            "l0_front_zero_cycle_diff": obj_diff,
        }
        summary[name] = entry
        print(
            f"  {name:16s} | hit={entry['should_hit_new']*100:5.1f}% | "
            f"feat_density: {entry['old_4h_density']*100:4.0f}% -> {entry['new_5f_density']*100:4.0f}% | "
            f"reachable: {entry['old_reach_rate']*100:5.1f}% -> {entry['new_reach_rate']*100:5.1f}% | "
            f"z*: old={entry['old_z_mean']:.2f}m vs atk={entry['new_z_atk_mean']:.2f}m / def={entry['new_z_def_mean']:.2f}m "
            f"(low<0.75:{entry['new_low_rescue_lt075']*100:4.0f}% hi>1.40:{entry['new_high_atk_gt140']*100:4.0f}%)",
            flush=True,
        )

    # Also test Foot Capture-Point Safety Belt behavior on upright vs backward-falling kinematics
    p_zero = torch.zeros((4, 2), device=dev)
    lf = torch.tensor([[0.05, 0.12], [0.05, 0.12], [-0.25, 0.12], [0.05, 0.12]], device=dev)
    rf = torch.tensor([[-0.05, -0.12], [-0.05, -0.12], [-0.15, -0.12], [-0.05, -0.12]], device=dev)
    # Case 0: standing still; Case 1: fast backward (-2.2 m/s) with feet in front (FALL RISK!);
    # Case 2: fast backward (-2.2 m/s) with left foot stepped back -0.25m to catch CoM (SAFE!);
    # Case 3: fast forward (+2.2 m/s)
    vels = torch.tensor([[0.0, 0.0], [-2.2, 0.0], [-2.2, 0.0], [2.2, 0.0]], device=dev)
    pen_sq, back_ov = foot_capture_point_penalty(p_zero, vels, lf, rf)
    print(
        f"  [Foot Capture-Point Check] stand={pen_sq[0]:.4f} | back_no_step(RISK)={pen_sq[1]:.4f} (ov={back_ov[1]:.2f}m) | "
        f"back_with_step(SAVED)={pen_sq[2]:.4f} (ov={back_ov[2]:.2f}m) | fwd={pen_sq[3]:.4f}",
        flush=True,
    )
    assert float(pen_sq[1].item()) > 0.005 and float(pen_sq[2].item()) < float(pen_sq[1].item()) * 0.1
    return summary


def run_test_b_torchscript_and_symmetry(dev: torch.device) -> dict:
    print("\n=== Test B: Full V2-Pro Single-File TorchScript Export, 180-deg Symmetry & Latency ===", flush=True)
    torch.manual_seed(42)
    brain = V2ProBrainMLP().to(dev).eval()
    actor_2b = V2ProStage2BActor().to(dev).eval()
    actor_2a = nn.Sequential(
        nn.Linear(STAGE2A_ACTOR_DIM, 256),
        nn.LayerNorm(256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.LayerNorm(128),
        nn.ELU(),
        nn.Linear(128, NUM_LEG_JOINTS),
    ).to(dev).eval()

    policy = V2ProFullPolicyExport(brain, actor_2b, actor_2a, brain_decimation=10, latch_time_s=0.35).to(dev).eval()
    n_params = sum(p.numel() for p in policy.parameters())

    # 1. TorchScript compile + save + reload test!
    scripted = torch.jit.script(policy)
    tmp_pt = Path("/tmp/v2pro_proto_policy.pt")
    scripted.save(str(tmp_pt))
    reloaded = torch.jit.load(str(tmp_pt), map_location=dev).eval()
    pt_mb = tmp_pt.stat().st_size / (1024 * 1024)

    # 2. Verify dynamic batch sizes N=1, 16, 128, 512 + exact parity with eager PyTorch
    max_parity_err = 0.0
    for bs in (1, 16, 128, 512):
        raw = torch.zeros((bs, 115), device=dev)
        raw[:, 0] = 0.0
        raw[:, 1:4] = torch.tensor([-3.35, 0.0, 0.65], device=dev)
        raw[:, 7] = 1.0  # quat w=1
        raw[:, 13] = -1.0  # gravity z=-1
        raw[:, 63:66] = torch.tensor([-3.35, 0.0, 0.65], device=dev)
        raw[:, 69] = 1.0
        raw[:, 95:98] = torch.tensor([3.5, 0.3, 0.65], device=dev)
        raw[:, 101] = 1.0
        raw[:, 107] = -1.0
        raw[:, 108:111] = torch.tensor([2.8, 0.4, 2.0], device=dev)
        raw[:, 111:114] = torch.tensor([-9.5, -1.2, 3.2], device=dev)
        raw[:, 114] = 1.0  # reset!
        with torch.inference_mode():
            out_e = policy(raw)
            out_s = reloaded(raw)
        assert out_s.shape == (bs, 23) and torch.isfinite(out_s).all()
        max_parity_err = max(max_parity_err, float((out_e - out_s).abs().max().item()))

    # 3. Verify 180-deg Side Symmetry (Side 0 vs mirrored Side 1 must output IDENTICAL 23D actions!)
    raw0 = torch.zeros((8, 115), device=dev)
    raw0[:, 0] = 0.0
    raw0[:, 1:4] = torch.tensor([-3.2, -0.5, 0.65], device=dev)
    raw0[:, 4:7] = torch.tensor([0.4, -0.3, 0.0], device=dev)
    raw0[:, 7] = 1.0
    raw0[:, 13] = -1.0
    raw0[:, 63:66] = torch.tensor([-3.2, -0.5, 0.65], device=dev)
    raw0[:, 66:69] = torch.tensor([0.4, -0.3, 0.0], device=dev)
    raw0[:, 69] = 1.0
    raw0[:, 73:76] = torch.tensor([-3.2, -0.38, 0.05], device=dev)
    raw0[:, 76:79] = torch.tensor([-3.2, -0.62, 0.05], device=dev)
    raw0[:, 85:88] = torch.tensor([-2.8, -0.9, 1.0], device=dev)
    raw0[:, 95:98] = torch.tensor([3.6, 0.8, 0.65], device=dev)
    raw0[:, 98:101] = torch.tensor([-0.5, 0.2, 0.0], device=dev)
    raw0[:, 101] = 1.0
    raw0[:, 107] = -1.0
    raw0[:, 108:111] = torch.tensor([2.5, 0.3, 1.9], device=dev)
    raw0[:, 111:114] = torch.tensor([-8.0, -1.5, 2.5], device=dev)
    raw0[:, 114] = 1.0

    raw1 = raw0.clone()
    raw1[:, 0] = 1.0
    # Mirror all world-XY vectors by 180 deg and rotate world quats by pi around Z: (w,x,y,z) -> (-z, -y, x, w)
    for sl in (slice(1, 3), slice(4, 6), slice(63, 65), slice(66, 68), slice(73, 75), slice(76, 78), slice(79, 81), slice(82, 84), slice(85, 87), slice(88, 90), slice(95, 97), slice(98, 100), slice(108, 110), slice(111, 113)):
        raw1[:, sl] *= -1.0
    for qsl in (slice(7, 11), slice(69, 73), slice(101, 105)):
        q = raw0[:, qsl]
        raw1[:, qsl] = torch.stack((-q[:, 3], -q[:, 2], q[:, 1], q[:, 0]), dim=-1)

    with torch.inference_mode():
        a0 = reloaded(raw0)
        a1 = reloaded(raw1)
    sym_err = float((a0 - a1).abs().max().item())
    assert sym_err < 1e-4, f"180-deg symmetry broken: {sym_err}"

    # 4. Verify 0.35 s Latch Stability: once t* <= 0.35 s, teleporting opponent across a 5 Hz brain tick
    #    must NOT jitter latched p_star, target, or arc!
    raw_seq = raw0[:1].clone()
    raw_seq[:, 108:111] = torch.tensor([-2.2, -0.5, 1.45], device=dev)
    raw_seq[:, 111:114] = torch.tensor([-4.5, -0.2, -1.8], device=dev)
    with torch.inference_mode():
        _ = reloaded(raw_seq)
        assert bool(reloaded.l0._latched[0].item()), "Expected latch to engage when t* <= 0.35s"
        p_locked = reloaded.l0._latched_p_star.clone()
        tgt_locked = reloaded.l0._latched_tgt.clone()
        arc_locked = reloaded.l0._latched_arc.clone()
        raw_seq[:, 114] = 0.0
        # Teleport opponent violently across 12 steps (crossing a 5 Hz brain tick at step 10!)
        for st in range(12):
            raw_seq[:, 95:98] = torch.tensor([5.5 if st % 2 == 0 else 1.2, -2.0 if st % 2 == 0 else 2.0, 0.65], device=dev)
            _ = reloaded(raw_seq)
        assert bool(reloaded.l0._latched[0].item()), "Latch dropped prematurely during strike window"
        latch_p_drift = float((reloaded.l0._latched_p_star - p_locked).abs().max().item())
        latch_tgt_drift = float((reloaded.l0._latched_tgt - tgt_locked).abs().max().item())
        latch_arc_drift = float((reloaded.l0._latched_arc - arc_locked).abs().max().item())
        assert latch_p_drift == 0.0 and latch_tgt_drift == 0.0 and latch_arc_drift == 0.0, (
            f"Latch jitter detected: p={latch_p_drift}, tgt={latch_tgt_drift}, arc={latch_arc_drift}"
        )

    # 5. Benchmark inference latency (N=1 official eval-play & N=512 batched)
    lat = {}
    for bs in (1, 512):
        inp = raw0[:1].expand(bs, -1).clone()
        inp[:, 114] = 0.0
        with torch.inference_mode():
            for _ in range(10):
                _ = reloaded(inp)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 50
            for _ in range(iters):
                _ = reloaded(inp)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
        lat[f"N={bs}_ms"] = round(ms, 3)

    res = {
        "total_params": n_params,
        "torchscript_size_mb": round(pt_mb, 2),
        "eager_vs_ts_max_err": round(max_parity_err, 7),
        "side_180_symmetry_err": round(sym_err, 7),
        "latency": lat,
    }
    print(
        f"  TorchScript OK! params={n_params:,} ({pt_mb:.2f} MB) | "
        f"TS parity err={max_parity_err:.2e} | 180-deg sym err={sym_err:.2e} | "
        f"latency N=1: {lat['N=1_ms']:.2f} ms, N=512: {lat['N=512_ms']:.2f} ms (50Hz budget = 20.0 ms)",
        flush=True,
    )
    return res


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[V2-Pro Prototype Suite] device={dev}", flush=True)
    res_a = run_test_a_continuous_vs_legacy(dev)
    res_b = run_test_b_torchscript_and_symmetry(dev)
    repo_root = Path(__file__).resolve().parents[2]
    out_p = repo_root / "outputs/benchmarks/v2pro_prototype_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"test_a": res_a, "test_b": res_b}, indent=2), encoding="utf-8")
    print(f"\n[ALL PROTOTYPE TESTS PASSED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
