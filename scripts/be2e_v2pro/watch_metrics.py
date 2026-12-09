"""Remote & local Stage 2A/2B training health & gait-telemetry watchdog inspector."""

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


def main() -> None:
    log_path = Path(
        sys.argv[1] if len(sys.argv) > 1 else "/personal_fast_storage/v2pro_runs/s1_2a_minimal_1ms_gait.log"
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
    physx_errs = [
        ln
        for ln in txt.splitlines()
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

    def g(b: str, k: str) -> float:
        m = re.search(re.escape(k) + r":\s+([0-9.eE+-]+)", b)
        return float(m.group(1)) if m else float("nan")

    print(
        "Iter |   Rew  | EpLen | Fall% | SprFl% | Arr%  | SprPk | AvgSp | rGait  | KHop%  | AltSt  | YawDg | Hcm  |  LR    | KLst | EV_t"
    )
    rows = []
    for b in blocks[1:]:
        it = int(b.split("/")[0])
        khop = g(b, "RewMean/diag_kangaroo_hop_frac")
        if khop != khop:
            khop = g(b, "RewMean/diag_double_flight_frac")
        r = (
            it,
            g(b, "Mean reward"),
            g(b, "Mean episode length"),
            g(b, "Task/fall_rate") * 100.0,
            g(b, "Subtask/sprint_stop_fall_rate") * 100.0,
            g(b, "Task/arrive_rate") * 100.0,
            g(b, "Task/sprint_peak_speed_mps"),
            g(b, "Task/sprint_avg_speed_mps"),
            g(b, "RewMean/task_gait"),
            khop * 100.0,
            g(b, "RewMean/diag_alt_step_rate"),
            g(b, "Task/pelvis_yaw_err_deg"),
            g(b, "Task/height_rmse_cm"),
            g(b, "Mean actor_lr loss"),
            g(b, "Mean kl_early_stop loss"),
            g(b, "Mean critic_ev_task loss"),
        )
        rows.append(r)

    step = max(10, (rows[-1][0] // 10) // 10 * 10 or 10)
    show = set(
        [0]
        + [i for i in range(len(rows)) if rows[i][0] % step == 0]
        + list(range(max(0, len(rows) - 5), len(rows)))
    )
    for i in sorted(show):
        r = rows[i]
        print(
            f"{r[0]:4d} | {r[1]:6.1f} | {r[2]:5.1f} | {r[3]:5.1f} | {r[4]:6.1f} | {r[5]:5.1f} | "
            f"{r[6]:5.2f} | {r[7]:5.2f} | {r[8]:6.4f} | {r[9]:6.2f} | {r[10]:6.4f} | "
            f"{r[11]:5.1f} | {r[12]:4.1f} | {r[13]:.4f} | {r[14]:4.2f} | {r[15]:4.2f}"
        )

    flags: list[str] = []
    if physx_errs:
        flags.append(f"PHYSX_ERR({len(physx_errs)})")
    if len(rows) >= 10:
        recent = rows[-10:]
        kl_rate = sum(1 for r in recent if r[14] > 0.5) / len(recent)
        if kl_rate >= 0.7:
            flags.append(f"HIGH_KL_STOP({kl_rate * 100:.0f}%)")
        last_it = rows[-1][0]
        dbl_vals = [r[9] for r in recent if r[9] == r[9]]
        alt_vals = [r[10] for r in recent if r[10] == r[10]]
        if last_it >= 80 and dbl_vals and (sum(dbl_vals) / len(dbl_vals)) > 4.0:
            flags.append(f"HIGH_KANGAROO_HOP({sum(dbl_vals)/len(dbl_vals):.1f}%)")
        if last_it >= 100 and alt_vals and (sum(alt_vals) / len(alt_vals)) < 0.030:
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
