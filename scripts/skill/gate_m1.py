"""M1 gate (doc/goal.md): level 2, 20-iter means of ema_track >= 0.60 and ema_fall <= 0.10 for >= 200 iters."""

import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("logs/rsl_rl/t1_skill/*p1a1*"))[-1]
ea = EventAccumulator(max(glob.glob(run + "/events.*")), size_guidance={"scalars": 0})
ea.Reload()
series = {
    k: {e.step: e.value for e in ea.Scalars(k)}
    for k in ("Curriculum/level", "Curriculum/ema_track", "Curriculum/ema_fall")
}
steps = sorted(series["Curriculum/ema_track"])
streak, start = 0, None
for i, s in enumerate(steps):
    win = steps[max(0, i - 19) : i + 1]
    track = sum(series["Curriculum/ema_track"][w] for w in win) / len(win)
    fall = sum(series["Curriculum/ema_fall"].get(w, 1.0) for w in win) / len(win)
    ok = series["Curriculum/level"].get(s, 0) >= 2 and len(win) == 20 and track >= 0.60 and fall <= 0.10
    streak, start = (streak + 1, start if streak else s) if ok else (0, None)
print(f"run={run} latest_iter={steps[-1]} streak={streak} since={start} passed={streak >= 200}")
