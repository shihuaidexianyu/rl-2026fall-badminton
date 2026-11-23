"""Pure-Python tests for SwanLab scalar batching and the gate-driven be2e pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from badmintonlab_game.be2e.acceptance import evaluate_acceptance
from badmintonlab_game.be2e.pipeline import (
    DEFAULT_STAGES,
    GateFailed,
    Pipeline,
    PipelineError,
    Stage,
    build_stage_command,
    latest_checkpoint,
    remaining_iterations,
)
from badmintonlab_game.be2e.swanlab_logger import SwanLabSummaryWriter

import scripts.be2e.pipeline as pipeline_cli


class FakeRun:
    id = "run123"
    name = "unit-test"
    mode = "online"
    url = "https://example.invalid/run123"
    dir = "/tmp/swanlab-unit"

    def __init__(self):
        self.logs = []
        self.finished = None
        self.saved = []

    def log(self, data, step=None):
        self.logs.append((data, step))

    def finish(self, state="success", error=None):
        self.finished = (state, error)

    def save(self, path, policy="live"):
        self.saved.append((str(path), policy))


def test_swanlab_writer_batches_iterations_and_finishes(tmp_path):
    run = FakeRun()
    writer = SwanLabSummaryWriter(
        run,
        tmp_path,
        settings={"project": "unit", "group": "g", "job_type": "train"},
    )
    writer.add_scalar("Loss/value", 2.0, 7)
    writer.add_scalar("Train/mean_reward", 1.25, 7)
    writer.add_scalar("Train/mean_reward/time", 1.25, 19.5)
    writer.add_scalar("Bad/nan", float("nan"), 7)
    assert run.logs == []
    writer.add_scalar("Loss/value", 1.0, 8)
    assert run.logs == [({"Loss/value": 2.0, "Train/mean_reward": 1.25, "Perf/total_time_s": 19.5}, 7)]
    writer.finish("success")
    assert run.logs[-1] == ({"Loss/value": 1.0}, 8)
    assert run.finished == ("success", None)
    writer.add_scalar("Loss/ignored", 0.0, 9)
    writer.finish("crashed", "duplicate close is a no-op")
    assert len(run.logs) == 2
    assert run.finished == ("success", None)
    metadata = json.loads((tmp_path / "params" / "swanlab.json").read_text())
    assert metadata["id"] == "run123" and metadata["url"] == run.url
    assert "api_key" not in metadata


def test_pipeline_logger_uploads_progress_and_frozen_acceptance(tmp_path, monkeypatch):
    run = FakeRun()
    monkeypatch.setattr(pipeline_cli, "init_swanlab_run", lambda **_kwargs: run)
    args = SimpleNamespace(
        swanlab_mode="online",
        swanlab_project="unit",
        name="pipeline-unit",
        max_attempts=3,
    )
    (tmp_path / "state.json").write_text(
        json.dumps({"stages": {"s1_fast": {"status": "completed"}, "s1_polish": {"status": "running"}}})
    )
    logger = pipeline_cli.PipelineEventLogger(tmp_path, args)
    logger.event("s1_polish", "started", attempt=1.0)
    progress, progress_step = run.logs[-1]
    assert progress_step == 1
    assert progress["Pipeline/current_stage_index"] == 2
    assert progress["Pipeline/stages_completed"] == 1
    assert progress["Pipeline/stages_total"] == len(DEFAULT_STAGES)
    assert progress["Pipeline/stages_remaining"] == len(DEFAULT_STAGES) - 1
    assert progress["Pipeline/completion_fraction"] == pytest.approx(1 / len(DEFAULT_STAGES))
    assert progress["Pipeline/s1_polish/attempt"] == 1

    report = {
        "travel_speed": 0.60,
        "arrival_rate": 0.75,
        "deadline_stable_rate": 0.72,
        "fall_rate": 0.02,
        "racket_touch_rate": 0.001,
        "nonfinite_diagnostic": float("nan"),
    }
    report["stage1_gate"] = evaluate_acceptance("stage1_gate", report)
    report_path = tmp_path / "s1_gate.json"
    report_path.write_text(json.dumps(report))
    logger.report("s1_gate", report, report_path)
    uploaded, report_step = run.logs[-1]
    assert report_step == 2
    assert uploaded["Eval/s1_gate/actual/travel_speed_058"] == 0.60
    assert uploaded["Eval/s1_gate/target/travel_speed_058"] == 0.58
    assert uploaded["Eval/s1_gate/passed/travel_speed_058"] == 1
    assert uploaded["Eval/s1_gate/passed/fall_1p5"] == 0
    assert uploaded["Eval/s1_gate/margin/fall_1p5"] == pytest.approx(-0.005)
    assert uploaded["Eval/s1_gate/criteria_total"] == 5
    assert uploaded["Eval/s1_gate/gate_passed"] == 0
    assert not any("nonfinite" in key for key in uploaded)
    assert run.saved[-1] == (str(report_path), "live")
    logger.finish("aborted", "test gate stop")
    assert run.finished == ("aborted", "test gate stop")


def test_resume_iteration_accounting_matches_runner_clocks(tmp_path):
    low = Stage("low", "train", iterations=400)
    high = Stage("high", "train3", iterations=400)
    checkpoint = tmp_path / "model_398.pt"
    checkpoint.write_bytes(b"x")
    assert remaining_iterations(low, checkpoint) == 2
    assert remaining_iterations(high, checkpoint) == 1
    final = tmp_path / "model_399.pt"
    final.write_bytes(b"x")
    assert remaining_iterations(low, final) == 0
    assert remaining_iterations(high, final) == 0
    assert latest_checkpoint(tmp_path) == str(final.resolve())


def test_stage_commands_separate_transfer_from_resume(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    checkpoint = source / "model_199.pt"
    checkpoint.write_bytes(b"weights")
    report = tmp_path / "gate.json"
    report.write_text("{}")
    pool = tmp_path / "pool.pt"
    pool.write_bytes(b"pool")
    stage = next(stage for stage in DEFAULT_STAGES if stage.id == "s2c_fast")
    artifacts = {
        "s2b_polish": {"checkpoint": str(checkpoint)},
        "s2b_gate": {"report": str(report)},
        "s2c_pool": {"pool": str(pool)},
    }
    transfer = build_stage_command(
        stage,
        artifacts=artifacts,
        run_dir=str(tmp_path / "new"),
        output_path=str(tmp_path / "new"),
        swanlab={"mode": "disabled", "project": "p", "group": "g"},
    )
    assert "--init_checkpoint" in transfer and "--resume" not in transfer
    assert transfer[transfer.index("--max_iterations") + 1] == "400"
    assert "--std_profile" in transfer and "--pool_path" in transfer

    resumed = build_stage_command(
        stage,
        artifacts=artifacts,
        run_dir=str(tmp_path / "resume"),
        output_path=str(tmp_path / "resume"),
        swanlab={"mode": "disabled", "project": "p", "group": "g"},
        resume_from=str(checkpoint),
        previous_run_dir=str(source),
    )
    assert "--resume" in resumed and "--init_checkpoint" not in resumed
    assert resumed[resumed.index("--max_iterations") + 1] == "201"
    assert "--std_profile" not in resumed  # resume inherits learned log_std from the checkpoint
    assert "--pool_path" in resumed  # environment contract must still match the source run


def test_stage3_uses_real_cli_flags():
    fast = next(stage for stage in DEFAULT_STAGES if stage.id == "s3_fast")
    physx = next(stage for stage in DEFAULT_STAGES if stage.id == "s3_physx")
    artifacts = {
        "s2c_gate": {"report": "/tmp/report.json"},
        "s2c_polish": {"checkpoint": "/tmp/low.pt"},
        "s3_fast": {"checkpoint": "/tmp/high.pt"},
    }
    command = build_stage_command(
        physx,
        artifacts=artifacts,
        run_dir="/tmp/run",
        output_path="/tmp/run",
        swanlab={"mode": "disabled", "project": "p", "group": "g"},
    )
    assert "--low_level_checkpoint" in command and "--init_weights" in command
    assert "--ll_checkpoint" not in command and "--init_checkpoint" not in command
    assert fast.kind == "train3_fast"


def _three_stage_plan():
    return (
        Stage("s1_fast", "train", task="T1-Be2e-LocoFast-v0", num_envs=4, iterations=4),
        Stage("s1_gate", "eval", inputs={"checkpoint": "s1_fast"}, gate_key="stage1_gate"),
        Stage(
            "s2a_fast",
            "train",
            inputs={"checkpoint": "s1_fast", "report": "s1_gate"},
            task="T1-Be2e-Hit2AFast-v0",
            num_envs=4,
            iterations=1,
        ),
    )


def test_pipeline_crash_resumes_then_passes_gate_and_transfers(tmp_path):
    calls = []

    def executor(command, *, cwd, log_path, env, on_start):
        calls.append(command)
        on_start(1000 + len(calls))
        run_dir = Path(command[command.index("--log_dir") + 1]) if "--log_dir" in command else None
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
        if "train.py" in command[1] and len(calls) == 1:
            (run_dir / "model_1.pt").write_bytes(b"partial")
            return 1
        if "train.py" in command[1] and len(calls) == 2:
            assert "--resume" in command
            assert command[command.index("--max_iterations") + 1] == "3"
            (run_dir / "model_3.pt").write_bytes(b"final")
            return 0
        if "eval_s1b.py" in command[1]:
            output = Path(command[command.index("--output") + 1])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"stage1_gate": {"travel": True, "passed": True}}))
            return 0
        assert "--init_checkpoint" in command and "--resume" not in command
        (run_dir / "model_0.pt").write_bytes(b"stage2")
        return 0

    pipeline = Pipeline(
        repo=tmp_path,
        pipeline_dir=tmp_path / "pipeline",
        name="unit",
        stages=_three_stage_plan(),
        executor=executor,
    )
    pipeline.run()
    assert len(calls) == 4
    assert pipeline.state["status"] == "completed"
    assert pipeline.state["stages"]["s1_fast"]["attempts"][1]["resume_from"].endswith("model_1.pt")
    assert pipeline.state["stages"]["s2a_fast"]["artifacts"]["checkpoint"].endswith("model_0.pt")

    # A second invocation is a no-op, not another training run.
    resumed = Pipeline(
        repo=tmp_path,
        pipeline_dir=tmp_path / "pipeline",
        name="unit",
        stages=_three_stage_plan(),
        executor=executor,
    )
    resumed.run()
    assert len(calls) == 4


def test_gate_failure_stops_chain_without_retry(tmp_path):
    calls = []

    def executor(command, *, cwd, log_path, env, on_start):
        calls.append(command)
        on_start(123)
        if "train.py" in command[1]:
            run_dir = Path(command[command.index("--log_dir") + 1])
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "model_3.pt").write_bytes(b"final")
        else:
            output = Path(command[command.index("--output") + 1])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"stage1_gate": {"travel": False, "passed": False}}))
        return 0

    pipeline = Pipeline(
        repo=tmp_path,
        pipeline_dir=tmp_path / "pipeline",
        name="unit",
        stages=_three_stage_plan(),
        executor=executor,
    )
    with pytest.raises(GateFailed, match="travel"):
        pipeline.run()
    assert len(calls) == 2
    assert "s2a_fast" not in pipeline.state["stages"]
    assert pipeline.state["status"] == "gate_failed"


def test_crash_before_first_checkpoint_never_silently_restarts(tmp_path):
    calls = []

    def executor(command, *, cwd, log_path, env, on_start):
        calls.append(command)
        on_start(123)
        return 1

    plan = (Stage("s1_fast", "train", task="T1-Be2e-LocoFast-v0", iterations=4),)
    pipeline = Pipeline(
        repo=tmp_path,
        pipeline_dir=tmp_path / "pipeline",
        name="unit",
        stages=plan,
        executor=executor,
    )
    with pytest.raises(PipelineError, match="refusing to restart"):
        pipeline.run()
    assert len(calls) == 1
