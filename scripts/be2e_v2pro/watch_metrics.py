"""Remote & local Stage 2A / 2B / 2C training health & biomechanical watchdog inspector."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "N/A"


def _g(block: str, key: str) -> float:
    m = re.search(re.escape(key) + r":\s+([0-9.eE+-]+)", block)
    return float(m.group(1)) if m else float("nan")


def main() -> None:
    log_path = Path(
        sys.argv[1] if len(sys.argv) > 1 else "/personal_fast_storage/v2pro_runs/s1_2a_1ms_v4_gait.log"
    )
    ckpt_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    gpu = _cmd_out(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"]
    )
    ps = _cmd_out(["bash", "-c", "ps -eo pid,pcpu,pmem,rss,comm | grep python | head -n 6 || true"])
    print(f"[GPU] {gpu}")
    print(f"[PROC]\n{ps}")

    if ckpt_dir is not None and ckpt_dir.exists():
        ckpts = sorted(
            ckpt_dir.glob("model_*.pt"),
            key=lambda p: int(re.search(r"model_(\d+)\.pt$", p.name).group(1))
            if re.search(r"model_(\d+)\.pt$", p.name)
            else -1,
        )
        print(f"[CKPTS] dir={ckpt_dir} count={len(ckpts)} latest={[p.name for p in ckpts[-5:]]}")

    if not log_path.exists():
        print(f"[LOG] missing: {log_path}")
        return

    txt = log_path.read_text(errors="replace")
    active_txt = txt.split("=== [HOT-PATCH RESUME")[-1] if "=== [HOT-PATCH RESUME" in txt else txt
    physx_errs = [
        ln
        for ln in active_txt.splitlines()
        if ("[error]" in ln.lower() and ("physx" in ln.lower() or "cuda" in ln.lower() or "nan" in ln.lower()))
        or "traceback" in ln.lower()
    ]
    print(f"[PHYSX_ERRS] count={len(physx_errs)}")
    for e in physx_errs[-3:]:
        print("  ERR:", e[:160])

    blocks = txt.split("Learning iteration ")
    n_it = len(blocks) - 1
    print(f"[ITERS] {n_it} logged ({log_path.name})")
    if n_it <= 0:
        print("[TAIL]\n" + "\n".join(txt.splitlines()[-10:]))
        return

    is_stage4 = "SelfPlay/win_rate" in blocks[-1] or "Rally/mean_hits" in blocks[-1] or "SelfPlay/phase" in blocks[-1]
    is_stage2b = "Hit/contact_rate" in blocks[-1] or "Hit/legal_hit_rate" in blocks[-1]

    if is_stage4:
        print("Iter |   Rew  | EpLen | Win%  | Rally | Fall% | SrvF% | OOBLv% | Pool | Phase")
        rows4 = []
        for b in blocks[1:]:
            it = int(b.split("/")[0])
            win = _g(b, "SelfPlay/win_rate")
            if win != win:
                win = _g(b, "Rally/win_rate")
            rh = _g(b, "Rally/mean_hits")
            if rh != rh:
                rh = _g(b, "SelfPlay/rally_hits")
            fl = _g(b, "SelfPlay/fall_rate")
            if fl != fl:
                fl = _g(b, "Rally/fall_rate")
            sf = _g(b, "SelfPlay/serve_fault_rate")
            if sf != sf:
                sf = _g(b, "Rally/serve_fault_rate")
            ol = _g(b, "SelfPlay/oob_leave_rate")
            pl = _g(b, "SelfPlay/pool_size")
            ph = _g(b, "SelfPlay/phase")
            rows4.append((it, _g(b, "Mean reward"), _g(b, "Mean episode length"), win * 100.0, rh, fl * 100.0, sf * 100.0, ol * 100.0, pl, ph))
        step = max(10, (rows4[-1][0] // 10) // 10 * 10 or 10)
        show = set([0] + [i for i in range(len(rows4)) if rows4[i][0] % step == 0] + list(range(max(0, len(rows4) - 5), len(rows4))))
        for i in sorted(show):
            r = rows4[i]
            print(
                f"{r[0]:4d} | {r[1]:6.2f} | {r[2]:5.1f} | {r[3]:5.1f} | {r[4]:5.2f} | {r[5]:5.1f} | "
                f"{r[6]:5.1f} | {r[7]:6.1f} | {r[8]:4.0f} | {r[9]:5.1f}"
            )
        flags4: list[str] = []
        if physx_errs:
            flags4.append(f"PHYSX_ERR({len(physx_errs)})")
        print("[HEALTH]", "ALERTS: " + ", ".join(flags4) if flags4 else "ALL_NOMINAL")
        return

    if is_stage2b:
        print("Iter|  Rew |EpLen|Fall%|HCon%|HNet%|HIn% |LndE|Srv%|SHiF|LtG%|DstM|  LR  |KLst|EV_t|ItS")
        rows = []
        for b in blocks[1:]:
            it = int(b.split("/")[0])
            hc = _g(b, "Hit/hittable_contact_rate")
            if hc != hc:
                hc = _g(b, "Hit/contact_rate")
            hn = _g(b, "Hit/hittable_net_clear_rate")
            if hn != hn:
                hn = _g(b, "Hit/net_clear_rate")
            hi = _g(b, "Hit/hittable_land_in_rate")
            if hi != hi:
                hi = _g(b, "Hit/land_in_rate")
            m_it = re.search(r"Iteration time:\s+([0-9.]+)s", b)
            it_s = float(m_it.group(1)) if m_it else float("nan")
            rows.append(
                (
                    it,
                    _g(b, "Mean reward"),
                    _g(b, "Mean episode length"),
                    _g(b, "Task/fall_rate") * 100.0,
                    hc * 100.0,
                    hn * 100.0,
                    hi * 100.0,
                    _g(b, "Hit/land_err_m"),
                    _g(b, "Serve/legal_rate") * 100.0,
                    _g(b, "Serve/high_fault_rate") * 100.0,
                    _g(b, "Hit/letgo_clean_rate") * 100.0,
                    _g(b, "Curriculum/receive_dist_m"),
                    _g(b, "Mean actor_lr loss"),
                    _g(b, "Mean kl_early_stop loss"),
                    _g(b, "Mean critic_ev_task loss"),
                    it_s,
                )
            )
        step = max(10, (rows[-1][0] // 10) // 10 * 10 or 10)
        show = set([0] + [i for i in range(len(rows)) if rows[i][0] % step == 0] + list(range(max(0, len(rows) - 5), len(rows))))
        for i in sorted(show):
            r = rows[i]
            print(
                f"{r[0]:4d}|{r[1]:6.1f}|{r[2]:5.1f}|{r[3]:5.1f}|{r[4]:5.1f}|{r[5]:5.1f}|{r[6]:5.1f}|"
                f"{r[7]:4.2f}|{r[8]:4.1f}|{r[9]:4.1f}|{r[10]:4.1f}|{r[11]:4.2f}|{r[12]:.4f}|{r[13]:4.2f}|{r[14]:4.2f}|{r[15]:4.1f}"
            )
        flags: list[str] = []
        if physx_errs:
            flags.append(f"PHYSX_ERR({len(physx_errs)})")
        if len(rows) >= 10:
            recent = rows[-10:]
            if sum(1 for r in recent if r[13] > 0.5) / len(recent) >= 0.7:
                flags.append("HIGH_KL_STOP")
            if sum(r[2] for r in recent) / len(recent) > 360.0:
                flags.append("STATUE_EPLEN_HIGH")
            if sum(r[3] for r in recent) / len(recent) > 12.0:
                flags.append(f"HIGH_FALL({sum(r[3] for r in recent)/len(recent):.1f}%)")
            if rows[-1][0] >= 120 and sum(r[4] for r in recent) / len(recent) < 15.0:
                flags.append("LOW_CONTACT")
        print("[HEALTH]", "ALERTS: " + ", ".join(flags) if flags else "ALL_NOMINAL")
        return

    print("Iter|  Rew |EpLen|Fall%|SpFl%|Arr% |SpPk|AvSp|rGait |KHop%|AltSt |Yaw |Hcm|  LR  |KLst|EV_t")
    rows = []
    for b in blocks[1:]:
        it = int(b.split("/")[0])
        khop = _g(b, "RewMean/diag_kangaroo_hop_frac")
        if khop != khop:
            khop = _g(b, "RewMean/diag_double_flight_frac")
        rows.append(
            (
                it,
                _g(b, "Mean reward"),
                _g(b, "Mean episode length"),
                _g(b, "Task/fall_rate") * 100.0,
                _g(b, "Subtask/sprint_stop_fall_rate") * 100.0,
                _g(b, "Task/arrive_rate") * 100.0,
                _g(b, "Task/sprint_peak_speed_mps"),
                _g(b, "Task/sprint_avg_speed_mps"),
                _g(b, "RewMean/task_gait"),
                khop * 100.0,
                _g(b, "RewMean/diag_alt_step_rate"),
                _g(b, "Task/pelvis_yaw_err_deg"),
                _g(b, "Task/height_rmse_cm"),
                _g(b, "Mean actor_lr loss"),
                _g(b, "Mean kl_early_stop loss"),
                _g(b, "Mean critic_ev_task loss"),
            )
        )

    step = max(10, (rows[-1][0] // 10) // 10 * 10 or 10)
    show = set(
        [0]
        + [i for i in range(len(rows)) if rows[i][0] % step == 0]
        + list(range(max(0, len(rows) - 5), len(rows)))
    )
    for i in sorted(show):
        r = rows[i]
        print(
            f"{r[0]:4d}|{r[1]:6.1f}|{r[2]:5.1f}|{r[3]:5.1f}|{r[4]:5.1f}|{r[5]:5.1f}|"
            f"{r[6]:4.2f}|{r[7]:4.2f}|{r[8]:6.4f}|{r[9]:5.2f}|{r[10]:6.4f}|"
            f"{r[11]:4.1f}|{r[12]:3.1f}|{r[13]:.4f}|{r[14]:4.2f}|{r[15]:4.2f}"
        )

    flags = []
    if physx_errs:
        flags.append(f"PHYSX_ERR({len(physx_errs)})")
    if len(rows) >= 10:
        recent = rows[-10:]
        kl_rate = sum(1 for r in recent if r[14] > 0.5) / len(recent)
        if kl_rate >= 0.7:
            flags.append(f"HIGH_KL_STOP({kl_rate * 100:.0f}%)")
        last_it = rows[-1][0]
        kh_vals = [r[9] for r in recent if r[9] == r[9]]
        alt_vals = [r[10] for r in recent if r[10] == r[10]]
        if last_it >= 80 and kh_vals and (sum(kh_vals) / len(kh_vals)) > 4.0:
            flags.append(f"HIGH_KANGAROO_HOP({sum(kh_vals)/len(kh_vals):.1f}%)")
        if last_it >= 100 and alt_vals and (sum(alt_vals) / len(alt_vals)) < 0.025:
            flags.append(f"LOW_ALT_GAIT({sum(alt_vals)/len(alt_vals):.4f})")
    if len(rows) >= 25:
        recent = rows[-10:]
        prev = rows[-25:-15]
        rew_drop = (sum(r[1] for r in recent) / len(recent)) - (sum(r[1] for r in prev) / len(prev))
        fall_jump = (sum(r[3] for r in recent) / len(recent)) - (sum(r[3] for r in prev) / len(prev))
        if rew_drop < -20.0:
            flags.append(f"REW_DROP({rew_drop:+.1f})")
        if fall_jump > 8.0:
            flags.append(f"FALL_JUMP({fall_jump:+.1f}pp)")
    print("[HEALTH]", "ALERTS: " + ", ".join(flags) if flags else "ALL_NOMINAL")


if __name__ == "__main__":
    main()
