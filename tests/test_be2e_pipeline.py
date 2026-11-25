"""Pure-Python tests for SwanLab scalar batching and the gate-driven be2e pipeline."""

from __future__ import annotations

import json
import os
import signal
import sys
from dataclasses import replace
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
    _swanlab_args,
    build_stage_command,
    default_executor,
    interrupt_on_termination,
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
        settings={"project": "unit", "group": "g", "job_type": "train", "metric_view": "full"},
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
        swanlab_metrics="full",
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
        "fall_rate": 0.03,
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
    assert uploaded["Eval/s1_gate/target/travel_speed_058"] == 0.49
    assert uploaded["Eval/s1_gate/passed/travel_speed_058"] == 1
    assert uploaded["Eval/s1_gate/passed/fall_1p5"] == 0
    assert uploaded["Eval/s1_gate/margin/fall_1p5"] == pytest.approx(-0.005)
    assert uploaded["Eval/s1_gate/criteria_total"] == 5
    assert uploaded["Eval/s1_gate/gate_passed"] == 0
    assert not any("nonfinite" in key for key in uploaded)
    assert run.saved[-1] == (str(report_path), "live")
    logger.finish("aborted", "test gate stop")
    assert run.finished == ("aborted", "test gate stop")


def test_simple_dashboard_keeps_episode_level_evidence_and_raw_diagnostics(tmp_path):
    run = FakeRun()
    writer = SwanLabSummaryWriter(run, tmp_path, settings={"project": "unit"})
    raw = {
        "Hit2ABCurriculum/current_level_fraction/L0": 0.5,
        "Hit2ABCurriculum/current_level_fraction/L1": 0.5,
        "Hit2ABCurriculum/active_level_fraction/L0": 0.75,
        "Hit2ABCurriculum/L0_frontier_receive_pass": 0.75,
        "Hit2ABCurriculum/L0_frontier_receive_samples": 8,
        "Hit2ABCurriculum/L0_replay_receive_pass": 0.0,
        "Hit2ABCurriculum/L0_replay_receive_samples": 0,
        "Hit2ABCurriculum/L0_promoted_count": 4,
        "Episode_Reward/specific_term": 2.0,
        "Progress/estimated_eta_s": 120,
        "Policy/std_per_joint/example": 0.25,
    }
    for key, value in raw.items():
        writer.add_scalar(key, value, 17)
    writer.finish()
    assert run.logs == [
        (
            {
                "训练/本段预计剩余 (分钟)": 2.0,
                "课程/平均档位": 0.5,
                "课程/已过起始档 (%)": 50.0,
                "攻关/2A 接发 通过率 (%)": 75.0,
                "攻关/2A 接发 样本数": 8.0,
                "回练/2A 接发 样本数": 0.0,
                "课程/本轮升档数": 4.0,
                "课程/本轮回退数": 0.0,
            },
            17,
        )
    ]
    assert json.loads((tmp_path / "swanlab_metrics_raw.jsonl").read_text()) == {"step": 17, "metrics": raw}
    assert json.loads((tmp_path / "params" / "swanlab.json").read_text())["metric_view"] == "simple"


@pytest.mark.parametrize("saved_view", [None, "simple", "full"])
def test_pipeline_resume_keeps_metric_view_and_splits_incompatible_run(tmp_path, monkeypatch, saved_view):
    metadata = {"id": "existing", "mode": "online"}
    if saved_view is not None:
        metadata["metric_view"] = saved_view
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "swanlab.json").write_text(json.dumps(metadata))
    settings = {"mode": "online", "project": "unit", "group": "pipeline-unit"}
    flags = _swanlab_args(settings, str(tmp_path))
    previous_view = saved_view or "simple"
    assert flags[flags.index("--swanlab_metrics") + 1] == previous_view
    assert flags[flags.index("--swanlab_run_id") + 1] == "existing"

    other_view = "full" if previous_view == "simple" else "simple"
    flags = _swanlab_args({**settings, "metric_view": other_view}, str(tmp_path))
    assert "--swanlab_run_id" not in flags
    assert flags[flags.index("--swanlab_metrics") + 1] == other_view

    calls = []

    def init_run(**kwargs):
        calls.append(kwargs["settings"])
        return FakeRun()

    monkeypatch.setattr(pipeline_cli, "init_swanlab_run", init_run)
    args = SimpleNamespace(
        swanlab_mode="online", swanlab_project="unit", swanlab_metrics=None, name="p", max_attempts=3
    )
    pipeline_cli.PipelineEventLogger(tmp_path, args)
    assert calls[0]["run_id"] == "existing"
    assert calls[0]["metric_view"] == previous_view


def test_simple_pipeline_uses_frozen_verdict_and_display_units(tmp_path, monkeypatch):
    run = FakeRun()
    config = {}

    def init_run(**kwargs):
        config.update(kwargs["config"])
        return run

    monkeypatch.setattr(pipeline_cli, "init_swanlab_run", init_run)
    args = SimpleNamespace(
        swanlab_mode="offline", swanlab_project="unit", swanlab_metrics=None, name="p", max_attempts=3
    )
    report = {
        "travel_speed": 0.60,
        "arrival_rate": 0.75,
        "deadline_stable_rate": 0.72,
        "fall_rate": 0.03,
        "racket_touch_rate": 0.001,
    }
    report["stage1_gate"] = evaluate_acceptance("stage1_gate", report)
    report_path = tmp_path / "gate.json"
    report_path.write_text(json.dumps(report))
    logger = pipeline_cli.PipelineEventLogger(tmp_path, args)
    logger.event("s1_gate", "gate_failed")
    logger.report("s1_gate", report, report_path, rounds=50, iteration_budget=200)
    assert run.logs[0][0]["流程/验收失败的步骤"] == 3
    uploaded = run.logs[1][0]
    assert uploaded["验收/1 移动 通过 (0或1)"] == 0
    assert uploaded["验收 1 移动/跌倒率 (%)"] == 3
    assert "已训练 50 轮，预算上限 200 轮" in uploaded["验收/结果摘要"].content
    assert "未达标，继续训练" in uploaded["验收/结果摘要"].content
    assert "跌倒率 (%)实测 3，要求 <= 2.5" in uploaded["验收/结果摘要"].content
    assert all(key.count("/") == 1 for key in uploaded)
    assert config["验收门槛"]["stage1_gate"]["跌倒率 (%)"] == {"方向": "<=", "门槛": 2.5}
    assert run.saved == [(str(report_path), "live")]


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


def test_stage3_tail_schedule_is_explicit_and_inside_budget(tmp_path, capsys):
    fast = next(stage for stage in DEFAULT_STAGES if stage.id == "s3_fast")
    physx = next(stage for stage in DEFAULT_STAGES if stage.id == "s3_physx")
    for stage in (fast, physx):
        assert stage.jitter_start_iter is not None and stage.fine50hz_start_iter is not None
        assert 0 < stage.jitter_start_iter < stage.fine50hz_start_iter < stage.iterations

    pipeline_cli.print_plan()
    plan = capsys.readouterr().out
    assert "jitter_start_iter=300" in plan and "fine50hz_start_iter=350" in plan
    assert "jitter_start_iter=450" in plan and "fine50hz_start_iter=540" in plan

    report = tmp_path / "report.json"
    report.write_text("{}")
    low = tmp_path / "model_299.pt"
    low.write_bytes(b"low")
    high = tmp_path / "model_399.pt"
    high.write_bytes(b"high")

    fast_command = build_stage_command(
        fast,
        artifacts={"s2c_gate": {"report": str(report)}},
        run_dir=str(tmp_path / "fast"),
        output_path=str(tmp_path / "fast"),
        swanlab={"mode": "disabled", "project": "p", "group": "g"},
    )
    assert fast_command[fast_command.index("--jitter_start_iter") + 1] == str(fast.jitter_start_iter)
    assert fast_command[fast_command.index("--fine50hz_start_iter") + 1] == str(fast.fine50hz_start_iter)

    physx_command = build_stage_command(
        physx,
        artifacts={
            "s2c_gate": {"report": str(report)},
            "s2c_polish": {"checkpoint": str(low)},
            "s3_fast": {"checkpoint": str(high)},
        },
        run_dir=str(tmp_path / "physx"),
        output_path=str(tmp_path / "physx"),
        swanlab={"mode": "disabled", "project": "p", "group": "g"},
    )
    assert physx_command[physx_command.index("--jitter_start_iter") + 1] == str(physx.jitter_start_iter)
    assert physx_command[physx_command.index("--fine50hz_start_iter") + 1] == str(physx.fine50hz_start_iter)


def test_stage1_polish_stops_near_the_1ms_adaptation_peak_with_dense_gates():
    stage = next(stage for stage in DEFAULT_STAGES if stage.id == "s1_polish")
    assert stage.iterations == 100
    assert stage.eval_every == 25
    assert stage.iterations // stage.eval_every == 4


def test_stage1_gate_allows_two_and_a_half_percent_falls():
    report = {
        "travel_speed": 0.55,
        "arrival_rate": 0.753,
        "deadline_stable_rate": 0.788,
        "fall_rate": 0.0201,
        "racket_touch_rate": 0.002,
    }
    assert evaluate_acceptance("stage1_gate", report)["passed"]
    assert not evaluate_acceptance("stage1_gate", {**report, "fall_rate": 0.026})["passed"]


def test_stage2c_polish_budget_covers_recalibrating_the_stage2_gate():
    stage = next(stage for stage in DEFAULT_STAGES if stage.id == "s2c_polish")
    assert stage.iterations == 300
    assert stage.eval_every == 50
    assert stage.iterations // stage.eval_every == 6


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


@pytest.mark.parametrize(("passing_round", "interrupt"), [(2, False), (4, False), (4, True), (None, False)])
def test_scheduled_check_advances_first_pass_or_stops_at_budget(tmp_path, passing_round, interrupt):
    stages = _three_stage_plan()
    plan = (replace(stages[0], iterations=5, eval_every=2), *stages[1:])
    trained = []
    evaluated = []

    def executor(command, *, cwd, log_path, env, on_start):
        on_start(123)

        def arg(flag):
            return command[command.index(flag) + 1]

        if command[1].endswith("eval_s1b.py"):
            tested = Path(arg("--checkpoint"))
            rounds = int(tested.stem.split("_")[-1]) + 1
            evaluated.append((rounds, tested))
            passed = rounds == passing_round
            Path(arg("--output")).write_text(json.dumps({"stage1_gate": {"travel": passed, "passed": passed}}))
            return 0

        run_dir = Path(arg("--log_dir"))
        run_dir.mkdir(parents=True)
        iterations = int(arg("--max_iterations"))
        if arg("--task") == "T1-Be2e-LocoFast-v0":
            if trained:
                assert "--resume_next_iteration" in command
                assert Path(arg("--checkpoint")) == evaluated[-1][1]
            trained.append(iterations)
            (run_dir / f"model_{sum(trained) - 1}.pt").write_bytes(b"training")
        else:
            assert passing_round is not None and sum(trained) == passing_round
            assert Path(arg("--init_checkpoint")) == evaluated[-1][1]
            assert Path(arg("--source_eval_report")).name == f"s1_gate_attempt_{len(evaluated):03d}.json"
            (run_dir / "model_0.pt").write_bytes(b"downstream")
        return 0

    class InterruptAfterReport:
        def event(self, *_args, **_kwargs):
            pass

        def report(self, *_args, **_kwargs):
            raise KeyboardInterrupt

    settings = dict(
        repo=tmp_path, pipeline_dir=tmp_path / "p", name="p", stages=plan, max_attempts=1, executor=executor
    )
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            Pipeline(**settings, event_logger=InterruptAfterReport()).run()
        assert trained == [2] and [rounds for rounds, _ in evaluated] == [2]
    pipeline = Pipeline(**settings)
    if passing_round is None:
        with pytest.raises(GateFailed, match="travel"):
            pipeline.run()
        assert trained == [2, 2, 1]
        assert pipeline.state["status"] == "gate_failed"
        assert "s2a_fast" not in pipeline.state["stages"]
    else:
        pipeline.run()
        assert trained == [2] * (passing_round // 2)
        assert pipeline.state["stages"]["s1_fast"]["artifacts"]["checkpoint"] == str(evaluated[-1][1])
    assert [rounds for rounds, _ in evaluated] == (
        [2, 4, 5] if passing_round is None else list(range(2, passing_round + 1, 2))
    )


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


def test_stage_entry_notification_fires_once_per_stage_not_on_retry(tmp_path):
    notices = []

    def executor(command, *, cwd, log_path, env, on_start):
        on_start(123)
        if command[1].endswith("eval_s1b.py"):
            output = Path(command[command.index("--output") + 1])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"stage1_gate": {"travel": True, "passed": True}}))
            return 0
        run_dir = Path(command[command.index("--log_dir") + 1])
        run_dir.mkdir(parents=True, exist_ok=True)
        if "--resume" in command:
            (run_dir / "model_3.pt").write_bytes(b"final")
        else:
            (run_dir / "model_0.pt").write_bytes(b"partial")
        return 0

    pipeline = Pipeline(
        repo=tmp_path,
        pipeline_dir=tmp_path / "pipeline",
        name="unit",
        stages=_three_stage_plan(),
        executor=executor,
        on_stage_enter=lambda context: notices.append((context["stage"].id, context["index"], context["total"])),
    )
    pipeline.run()

    # s1_fast retries once; its second attempt must not send another briefing.
    assert len(pipeline.state["stages"]["s1_fast"]["attempts"]) == 2
    assert notices == [("s1_fast", 1, 3), ("s1_gate", 2, 3), ("s2a_fast", 3, 3)]
    assert pipeline.state["status"] == "completed"


def test_sigterm_becomes_keyboard_interrupt_once():
    saved = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGHUP)}
    try:
        interrupt_on_termination()
        with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
            os.kill(os.getpid(), signal.SIGTERM)
        # The first signal restores the default action: a second kill would end the process at once.
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_DFL
    finally:
        for number, handler in saved.items():
            signal.signal(number, handler)


def test_interrupted_executor_stops_the_trainer_like_ctrl_c(tmp_path):
    """A killed orchestrator sends the trainer one SIGINT and waits, so the trainer closes its SwanLab run."""
    marker = tmp_path / "child.txt"
    child = (
        "import pathlib, sys, time\n"
        "marker = pathlib.Path(sys.argv[1])\n"
        "marker.write_text('started')\n"
        "try:\n"
        "    time.sleep(30)\n"
        "except KeyboardInterrupt:\n"
        "    marker.write_text('finished')\n"
    )

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM")

    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 1.5)
    try:
        with pytest.raises(KeyboardInterrupt):
            default_executor(
                [sys.executable, "-c", child, str(marker)],
                cwd=tmp_path,
                log_path=tmp_path / "stage.log",
                env=dict(os.environ),
                on_start=lambda _pid: None,
            )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert marker.read_text() == "finished"
