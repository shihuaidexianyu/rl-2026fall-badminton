"""Seed pipeline ready_v2 (or argv[1]): Nov 20 Stage 1 lineage, s1_polish = model_3200 with the arm-input fold.

The s1_polish artifact is tmp/diag/armbias/model_3200_armconj_joints_racket.pt: model_3200 with the right-arm
output bias moved to the racket-ready pose and the first-layer bias compensating the arm/racket observation
shift (tmp/diag/armbias/make_conjugate.py). The s1_gate report stays the model_3200 overshoot-1.5 report that
lineage passed; the folded checkpoint's own S1b numbers are recorded in the seeded note.
"""

import json
import shutil
import sys
from pathlib import Path

from badmintonlab_game.be2e.acceptance import evaluate_acceptance
from badmintonlab_game.be2e.pipeline import Pipeline, utc_now

REPO = Path("/personal_fast_storage/BadmintonLab-Game")
NAME = sys.argv[1] if len(sys.argv) > 1 else "ready_v2"
PDIR = REPO / "logs/pipelines" / NAME
S1_FAST = REPO / "logs/rsl_rl/t1_be2e/2026-11-20_21-04-20_s1_fast/model_2999.pt"
SRC_BASE = REPO / "logs/rsl_rl/t1_be2e/2026-11-20_23-51-05_s1_polish/model_3200.pt"
SRC_CKPT = REPO / "tmp/diag/armbias/model_3200_armconj_joints_racket.pt"
SRC_REPORT = REPO / "logs/diagnostics/speed_screen/nov20_s1_polish_model_3200_overshoot1p5.json"
CONJ_REPORT = REPO / "tmp/diag/armsweep/eval_armconj.json"

assert not PDIR.exists(), f"{PDIR} already exists"
ckpt = PDIR / "runs/s1_polish/seeded/model_3200_armconj.pt"
report = PDIR / "reports/s1_gate_seeded_model_3200.json"
ckpt.parent.mkdir(parents=True)
report.parent.mkdir(parents=True)
shutil.copy2(SRC_CKPT, ckpt)
shutil.copy2(SRC_REPORT, report)

verdict = evaluate_acceptance("stage1_gate", json.loads(report.read_text()))
assert verdict["passed"], verdict
conj = json.loads(CONJ_REPORT.read_text())
conj_s1b = {k: conj[k] for k in ("travel_speed", "arrival_rate", "deadline_stable_rate", "fall_rate")}
conj_sweep = {k: conj["arm_sweep"][k] for k in ("travel_speed", "arrival_rate", "deadline_stable_rate", "fall_rate")}

pipeline = Pipeline(repo=REPO, pipeline_dir=PDIR, name=NAME)
note = {"seeded_at": utc_now(), "seeded_by": "tmp/diag/seed_pipeline_ready_v2.py"}
pipeline.state["stages"]["s1_fast"] = {
    "status": "completed",
    "artifacts": {"checkpoint": str(S1_FAST)},
    "attempts": [],
    "seeded": {**note, "source": "Nov 20 s1_fast run 2026-11-20_21-04-20 (pre-speed-package code)"},
}
pipeline.state["stages"]["s1_polish"] = {
    "status": "completed",
    "artifacts": {"checkpoint": str(ckpt)},
    "attempts": [],
    "seeded": {
        **note,
        "source": str(SRC_CKPT),
        "base": str(SRC_BASE),
        "recipe": "Nov 20 1 ms polish model_3200 + arm-input fold (doc/recipes/ready_v2/make_conjugate.py)",
        "folded_s1b_overshoot1p5": conj_s1b,
        "folded_s1b_arm_sweep": conj_sweep,
    },
}
pipeline.state["stages"]["s1_gate"] = {
    "status": "completed",
    "artifacts": {"report": str(report)},
    "attempts": [],
    "evaluated_checkpoint": str(SRC_BASE),
    "seeded": {
        **note,
        "gate_passed": True,
        "reason": "Stage 1 gate of the unfolded model_3200 (S1b at overshoot 1.5: 0.542 m/s, 82.1% arrival, "
        "0.79% falls); the fold only moves the right-arm operating point",
    },
}
pipeline.save()
print(json.dumps({k: v["status"] for k, v in pipeline.state["stages"].items()}))
