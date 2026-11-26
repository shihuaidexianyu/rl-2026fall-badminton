"""Seed pipeline s2_ready_overnight (or argv[1]) from ready_split_v1's Stage 1.5 model_74.

Seeds s1_fast -> s1_polish -> s1_gate -> s1_ready -> s1_ready_gate as completed under the
``overnight`` stage schedule so the pipeline starts directly at ``s2a_fast`` (with ``std_profile='stroke'``
and the relaxed Stage 2 / Stage 3 acceptance gates).
"""

import json
import shutil
import sys
from pathlib import Path

from badmintonlab_game.be2e.acceptance import evaluate_acceptance
from badmintonlab_game.be2e.pipeline import STAGE_PRESETS, Pipeline, utc_now

REPO = Path("/personal_fast_storage/BadmintonLab-Game")
NAME = sys.argv[1] if len(sys.argv) > 1 else "s2_ready_overnight"
PDIR = REPO / "logs/pipelines" / NAME

S1_FAST = REPO / "logs/rsl_rl/t1_be2e/2026-11-20_21-04-20_s1_fast/model_2999.pt"
S1_POLISH_SRC = REPO / "logs/pipelines/ready_split_v1/runs/s1_polish/seeded/bc_upper_body.pt"
S1_GATE_SRC = REPO / "logs/diagnostics/speed_screen/nov20_s1_polish_model_3200_overshoot1p5.json"
S1_READY_SRC = REPO / "logs/pipelines/ready_split_v1/runs/s1_ready/attempt_003/model_74.pt"
S1_READY_GATE_SRC = REPO / "logs/pipelines/ready_split_v1/reports/s1_ready_gate_attempt_003.json"

assert not PDIR.exists(), f"{PDIR} already exists"

s1_polish_ckpt = PDIR / "runs/s1_polish/seeded/bc_upper_body.pt"
s1_gate_report = PDIR / "reports/s1_gate_seeded_model_3200.json"
s1_ready_ckpt = PDIR / "runs/s1_ready/seeded/model_74.pt"
s1_ready_gate_report = PDIR / "reports/s1_ready_gate_seeded_model_74.json"

for path in (s1_polish_ckpt, s1_gate_report, s1_ready_ckpt, s1_ready_gate_report):
    path.parent.mkdir(parents=True, exist_ok=True)

shutil.copy2(S1_POLISH_SRC, s1_polish_ckpt)
shutil.copy2(S1_GATE_SRC, s1_gate_report)
shutil.copy2(S1_READY_SRC, s1_ready_ckpt)

s1_gate_data = json.loads(s1_gate_report.read_text(encoding="utf-8"))
assert evaluate_acceptance("stage1_gate", s1_gate_data)["passed"]

ready_report = json.loads(S1_READY_GATE_SRC.read_text(encoding="utf-8"))
ready_verdict = evaluate_acceptance("stage1_ready_gate", ready_report)
assert ready_verdict["passed"], ready_verdict
ready_report["stage1_ready_gate"] = ready_verdict
s1_ready_gate_report.write_text(json.dumps(ready_report, indent=2), encoding="utf-8")

note = {"seeded_at": utc_now(), "seeded_by": "doc/recipes/ready_split_v1/seed_stage2_overnight.py"}
pipeline = Pipeline(repo=REPO, pipeline_dir=PDIR, name=NAME, stages=STAGE_PRESETS["overnight"])
pipeline.state["stages"]["s1_fast"] = {
    "status": "completed",
    "artifacts": {"checkpoint": str(S1_FAST)},
    "attempts": [],
    "seeded": {**note, "source": str(S1_FAST)},
}
pipeline.state["stages"]["s1_polish"] = {
    "status": "completed",
    "artifacts": {"checkpoint": str(s1_polish_ckpt)},
    "attempts": [],
    "seeded": {**note, "source": str(S1_POLISH_SRC)},
}
pipeline.state["stages"]["s1_gate"] = {
    "status": "completed",
    "artifacts": {"report": str(s1_gate_report)},
    "attempts": [],
    "evaluated_checkpoint": str(REPO / "logs/rsl_rl/t1_be2e/2026-11-20_23-51-05_s1_polish/model_3200.pt"),
    "seeded": {**note, "source": str(S1_GATE_SRC), "gate_passed": True},
}
pipeline.state["stages"]["s1_ready"] = {
    "status": "completed",
    "artifacts": {"checkpoint": str(s1_ready_ckpt)},
    "attempts": [],
    "seeded": {
        **note,
        "source": str(S1_READY_SRC),
        "recipe": "ready_split_v1 upper_body split actor fine-tuned 75 iters in T1-Be2e-LocoReady-v0",
    },
}
pipeline.state["stages"]["s1_ready_gate"] = {
    "status": "completed",
    "artifacts": {"report": str(s1_ready_gate_report)},
    "attempts": [],
    "evaluated_checkpoint": str(s1_ready_ckpt),
    "seeded": {
        **note,
        "source": str(S1_READY_GATE_SRC),
        "gate_passed": True,
        "reason": "Re-evaluated attempt_003/model_74.pt against relaxed stage1_ready_gate",
    },
}
pipeline.save()
print(json.dumps({k: v["status"] for k, v in pipeline.state["stages"].items()}))
