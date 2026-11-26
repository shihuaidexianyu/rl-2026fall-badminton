"""Seed pipeline ready_split_v1 (or argv[1]): ready_v2's lineage and s1_ready stage, starting from the BC split actor.

The s1_polish artifact is tmp/diag/split/bc_upper_body.pt: a two-branch actor (``upper_body`` split, legs + waist
blind to the head, both arms and the racket) whose legs were cloned (DAgger, scripts/be2e/bc_split_actor.py) from
split_right_arm, itself an exact transplant of model_3200 (legs) + the ready_v2 seed (right arm). The s1_gate report
is the same model_3200 overshoot-1.5 report ready_v2 was seeded with, so s1_ready runs the identical task, budget,
std profile and gate; the only stage difference is env.arm_sweep.full_arm_ready=true.
"""

import json
import shutil
import sys
from pathlib import Path

from badmintonlab_game.be2e.acceptance import evaluate_acceptance
from badmintonlab_game.be2e.pipeline import Pipeline, utc_now

REPO = Path("/personal_fast_storage/BadmintonLab-Game")
NAME = sys.argv[1] if len(sys.argv) > 1 else "ready_split_v1"
PDIR = REPO / "logs/pipelines" / NAME
S1_FAST = REPO / "logs/rsl_rl/t1_be2e/2026-11-20_21-04-20_s1_fast/model_2999.pt"
SRC_CKPT = REPO / "tmp/diag/split/bc_upper_body.pt"
SRC_REPORT = REPO / "logs/diagnostics/speed_screen/nov20_s1_polish_model_3200_overshoot1p5.json"
BC_REPORT = REPO / "tmp/diag/split/eval_bc_upper_body.json"

assert not PDIR.exists(), f"{PDIR} already exists"
ckpt = PDIR / "runs/s1_polish/seeded/bc_upper_body.pt"
report = PDIR / "reports/s1_gate_seeded_model_3200.json"
ckpt.parent.mkdir(parents=True)
report.parent.mkdir(parents=True)
shutil.copy2(SRC_CKPT, ckpt)
shutil.copy2(SRC_REPORT, report)

verdict = evaluate_acceptance("stage1_gate", json.loads(report.read_text()))
assert verdict["passed"], verdict
bc = json.loads(BC_REPORT.read_text())
keys = ("travel_speed", "arrival_rate", "deadline_stable_rate", "fall_rate")
note = {"seeded_at": utc_now(), "seeded_by": "doc/recipes/ready_split_v1/seed_pipeline.py"}

pipeline = Pipeline(repo=REPO, pipeline_dir=PDIR, name=NAME)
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
        "recipe": "upper_body split actor: transplant of model_3200 + ready_v2 seed, legs DAgger-cloned from "
        "split_right_arm (tmp/diag/split, scripts/be2e/make_split_actor.py + bc_split_actor.py)",
        "bc_s1b_overshoot1p5": {k: bc[k] for k in keys},
        "bc_s1b_arm_sweep": {k: bc["arm_sweep"][k] for k in keys},
    },
}
pipeline.state["stages"]["s1_gate"] = {
    "status": "completed",
    "artifacts": {"report": str(report)},
    "attempts": [],
    "evaluated_checkpoint": str(REPO / "logs/rsl_rl/t1_be2e/2026-11-20_23-51-05_s1_polish/model_3200.pt"),
    "seeded": {
        **note,
        "gate_passed": True,
        "reason": "Same Stage 1 gate report ready_v2 was seeded with (model_3200 at overshoot 1.5)",
    },
}
pipeline.save()
print(json.dumps({k: v["status"] for k, v in pipeline.state["stages"].items()}))
