"""One-shot status of all T1 skill runs (no Isaac Sim): sessions, key metrics, checkpoints, crashes.

python scripts/skill/status.py            # all runs touched in the last 24 h
python scripts/skill/status.py --all
"""

import argparse
import glob
import os
import re
import subprocess
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNS = os.path.join(ROOT, "logs", "rsl_rl", "t1_skill")
CONSOLE = os.path.join(ROOT, "logs", "console")
KEYS = (
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Curriculum/level",
    "Curriculum/ema_track",
    "Curriculum/ema_fall",
    "Curriculum/stop_progress",
    "Task/vel/track_kernel",
    "Episode_Reward/feet_air_time",
    "Task/goto/ready_rate",
    "Task/goto/deadline_stable_rate",
    "Task/goto/max_speed",
    "Serve/legal_contact_rate",
    "Serve/net_cross_rate",
    "Serve/land_in_rate",
    "Serve/high_fault_rate",
    "Serve/fall_rate",
    "Serve/prior_scale",
    "Perf/total_fps",
)


def scalars(run: str, window: int) -> tuple[int, dict]:
    files = glob.glob(os.path.join(run, "events.*"))
    if not files:
        return -1, {}
    ea = EventAccumulator(max(files, key=os.path.getmtime), size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags()["scalars"])
    out, last = {}, -1
    for key in KEYS:
        if key in tags:
            ev = ea.Scalars(key)
            last = max(last, ev[-1].step)
            recent = [e.value for e in ev[-window:]]
            earlier = [e.value for e in ev[-3 * window : -2 * window]] or recent
            out[key] = (sum(recent) / len(recent), sum(earlier) / len(earlier))
    return last, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--window", type=int, default=20, help="Iterations averaged per metric.")
    args = parser.parse_args()

    sessions = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout
    live = [line.split(":")[0] for line in sessions.splitlines() if line.startswith("bl-game-")]
    print(f"live sessions: {live or 'none'}")
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    disk = os.statvfs(ROOT)
    print(f"gpu: {gpu}   free disk: {disk.f_bavail * disk.f_frsize / 2**30:.1f} GiB")

    for log in sorted(glob.glob(os.path.join(CONSOLE, "*.log")), key=os.path.getmtime)[-6:]:
        text = open(log, errors="ignore").read()
        flags = [m for m in ("Traceback", "out of memory", "Killed") if m in text]
        exit_line = re.findall(r"\[launcher\] exit code \d+", text)
        if flags or exit_line:
            print(f"console {os.path.basename(log)}: {flags} {exit_line[-1] if exit_line else ''}")

    now = time.time()
    for run in sorted(glob.glob(os.path.join(RUNS, "*")), key=os.path.getmtime):
        if not os.path.isdir(run) or (not args.all and now - os.path.getmtime(run) > 86400):
            continue
        models = sorted(glob.glob(os.path.join(run, "model_*.pt")), key=lambda p: int(re.findall(r"\d+", p)[-1]))
        evals = sorted(glob.glob(os.path.join(run, "*.json")))
        last, metrics = scalars(run, args.window)
        events = glob.glob(os.path.join(run, "events.*"))
        age = (now - max([os.path.getmtime(f) for f in events] or [os.path.getmtime(run)])) / 60
        print(f"\n== {os.path.basename(run)}  iter={last}  updated {age:.0f} min ago")
        print(
            f"   latest checkpoint: {os.path.basename(models[-1]) if models else '-'}  evals: {[os.path.basename(e) for e in evals]}"
        )
        for key, (recent, earlier) in metrics.items():
            print(f"   {key:34s} {recent:9.4f}   (prev window {earlier:9.4f})")


if __name__ == "__main__":
    main()
