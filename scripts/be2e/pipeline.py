#!/usr/bin/env python3
"""Run the complete be2e chain with SwanLab dashboards, checkpoints and hard acceptance gates.

Examples (from the repository root, after ``source /personal_fast_storage/badminton/activate.sh``)::

    python scripts/be2e/pipeline.py --name full_v1
    python scripts/be2e/pipeline.py --name full_v1 --status
    python scripts/be2e/pipeline.py --name full_v1 --plan
    python scripts/be2e/pipeline.py --name full_v1 --swanlab_mode offline

Re-running the same command resumes crashed training from its newest checkpoint. A completed stage is
skipped. Scheduled checks promote the first passing frozen evaluation checkpoint. Exhausting the
training budget without a pass stops the pipeline.
"""

from __future__ import annotations

import argparse
import fcntl
import math
import os
import sys
from pathlib import Path
from typing import Any

from badmintonlab_game.be2e.acceptance import acceptance_config, acceptance_metrics
from badmintonlab_game.be2e.notify import SENDKEY_ENV, notify_stage_entry
from badmintonlab_game.be2e.pipeline import (
    DEFAULT_STAGES,
    STAGE_PRESETS,
    GateFailed,
    Pipeline,
    Stage,
    atomic_json,
    interrupt_on_termination,
    load_json,
    swanlab_metadata,
)
from badmintonlab_game.be2e.swanlab_logger import SWANLAB_PROJECT, init_swanlab_run, write_run_metadata
from badmintonlab_game.be2e.swanlab_metrics import (
    METRIC_VIEWS,
    gate_metrics,
    gate_summary,
    gate_targets,
    saved_metric_view,
)

_EVENT_NAMES = {
    "started": "开始",
    "completed": "完成",
    "checkpoint_ready": "已保存待验收",
    "needs_training": "需要续训",
    "gate_failed": "验收失败",
    "soft_gate_continue": "软门禁放行",
    "failed": "运行失败",
}


def numeric_metrics(value: Any, prefix: str = "") -> dict[str, float]:
    """Flatten only numeric report fields; paths and text stay out of metric names."""
    result: dict[str, float] = {}
    if isinstance(value, bool):
        result[prefix] = float(value)
    elif isinstance(value, (int, float)):
        result[prefix] = float(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}/{key}" if prefix else str(key)
            result.update(numeric_metrics(item, child))
    return result


class PipelineEventLogger:
    def __init__(
        self,
        pipeline_dir: Path,
        args: argparse.Namespace,
        *,
        stages: tuple[Stage, ...] = DEFAULT_STAGES,
    ):
        self.pipeline_dir = pipeline_dir
        self.stages = stages
        self.soft_gates = bool(getattr(args, "soft_gates", False))
        self.run = None
        self.step = 0
        self.step_path = pipeline_dir / "params" / "swanlab_event_step.json"
        if args.swanlab_mode == "disabled":
            return
        previous = swanlab_metadata(pipeline_dir)
        previous_view = saved_metric_view(previous) if previous else None
        self.metric_view = args.swanlab_metrics or previous_view or "simple"
        settings = {
            "project": args.swanlab_project,
            "mode": args.swanlab_mode,
            "group": args.name,
            "name": f"{args.name}-orchestrator",
            "tags": ["be2e", "pipeline"],
            "job_type": "pipeline",
            "run_id": (
                previous["id"]
                if previous
                and previous.get("mode") == args.swanlab_mode == "online"
                and self.metric_view == previous_view
                and previous.get("project", args.swanlab_project) == args.swanlab_project
                else None
            ),
            "resume": "allow",
            "metric_view": self.metric_view,
        }
        config = {
            "pipeline": args.name,
            "stages": [stage.id for stage in self.stages],
            "max_attempts": args.max_attempts,
            "soft_gates": self.soft_gates,
            "acceptance_targets": acceptance_config(),
            "acceptance_source": "frozen eval_s1b/eval_stage2/eval_stage3 gates; export numeric checks",
        }
        if self.metric_view == "simple":
            config["验收门槛"] = gate_targets()
        self.run = init_swanlab_run(log_dir=pipeline_dir, settings=settings, config=config)
        if self.step_path.is_file():
            previous_step = load_json(self.step_path)
            if previous_step.get("run_id") == str(self.run.id):
                self.step = int(previous_step["step"])
        metadata_path = write_run_metadata(pipeline_dir, self.run, settings=settings)
        print(f"[pipeline] SwanLab metadata: {metadata_path}", flush=True)
        if self.run.mode == "online":
            print(f"[pipeline] SwanLab orchestrator: {self.run.url}", flush=True)

    def event(self, stage: str, status: str, **metrics: float) -> None:
        if self.run is None:
            return
        stage_index = next(index for index, item in enumerate(self.stages, 1) if item.id == stage)
        state_path = self.pipeline_dir / "state.json"
        state = load_json(state_path) if state_path.is_file() else {"stages": {}}
        completed = sum(item.get("status") == "completed" for item in state["stages"].values())
        total = len(self.stages)
        if self.metric_view == "simple":
            data = {
                "流程/当前步骤": float(stage_index),
                "流程/已完成步骤数": float(completed),
                "流程/完成进度 (%)": 100 * completed / total,
                f"流程/{_EVENT_NAMES[status]}的步骤": float(stage_index),
            }
        else:
            safe_status = status.replace("/", "_")
            data = {
                f"Pipeline/{safe_status}": float(stage_index),
                "Pipeline/current_stage_index": float(stage_index),
                "Pipeline/stages_completed": float(completed),
                "Pipeline/stages_total": float(total),
                "Pipeline/stages_remaining": float(total - completed),
                "Pipeline/completion_fraction": float(completed / total),
            }
            data.update({f"Pipeline/{stage}/{key}": float(value) for key, value in metrics.items()})
        self._log(data)

    def _log(self, data: dict[str, Any]) -> None:
        self.step += 1
        atomic_json(self.step_path, {"run_id": str(self.run.id), "step": self.step})
        self.run.log(data, step=self.step)

    def report(
        self,
        stage: str,
        report: dict[str, Any],
        path: Path,
        *,
        rounds: int | None = None,
        iteration_budget: int | None = None,
    ) -> None:
        if self.run is None:
            return
        if self.metric_view == "simple":
            metrics = gate_metrics(stage, report)
        else:
            metrics = {f"Gate/{stage}/{key}": value for key, value in numeric_metrics(report).items()}
            metrics.update(acceptance_metrics(stage, report))
        metrics = {key: value for key, value in metrics.items() if math.isfinite(value)}
        if self.metric_view == "simple" and metrics:
            import swanlab

            summary = gate_summary(
                stage, report, rounds=rounds, iteration_budget=iteration_budget, soft_gates=self.soft_gates
            )
            metrics["验收/结果摘要"] = swanlab.Text(summary)
        self._log(metrics)
        self.run.save(path, policy="live")

    def artifact(self, _stage: str, path: Path) -> None:
        if self.run is not None:
            self.run.save(path, policy="live")

    def finish(self, state: str, error: str | None = None) -> None:
        if self.run is not None:
            self.run.finish(state=state, error=error)
            self.run = None


def print_status(pipeline_dir: Path) -> None:
    state = load_json(pipeline_dir / "state.json")
    print(f"Pipeline {state['name']}: {state['status']} (updated {state['updated_at']})")
    metadata = swanlab_metadata(pipeline_dir)
    if metadata and metadata.get("url"):
        print(f"SwanLab: {metadata['url']}")
    for planned in state["plan"]:
        stage = state["stages"].get(planned["id"], {})
        attempts = stage.get("attempts", [])
        last = attempts[-1] if attempts else {}
        artifacts = stage.get("artifacts", {})
        location = (
            artifacts.get("checkpoint") or artifacts.get("report") or artifacts.get("model") or last.get("log", "-")
        )
        status = "soft_pass" if stage.get("soft_gate_continued") else stage.get("status", "pending")
        print(f"  {planned['id']:12s} {status:12s} attempts={len(attempts)} {location}")


def print_plan(stages: tuple[Stage, ...] = DEFAULT_STAGES) -> None:
    for index, stage in enumerate(stages, 1):
        inputs = ", ".join(f"{key}={value}" for key, value in stage.inputs.items()) or "from scratch"
        iterations = f", max_iterations={stage.iterations}" if stage.iterations is not None else ""
        checks = f", evaluate_every={stage.eval_every}" if stage.eval_every is not None else ""
        schedule = ""
        if stage.jitter_start_iter is not None:
            schedule += f", jitter_start_iter={stage.jitter_start_iter}"
        if stage.fine50hz_start_iter is not None:
            schedule += f", fine50hz_start_iter={stage.fine50hz_start_iter}"
        if stage.overrides:
            schedule += f", overrides={' '.join(stage.overrides)}"
        print(f"{index:2d}. {stage.id:12s} {stage.kind:13s} {inputs}{iterations}{checks}{schedule}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Stable pipeline id; reuse it to resume the same lineage.")
    parser.add_argument("--run_root", default="logs/pipelines")
    parser.add_argument(
        "--schedule",
        choices=tuple(STAGE_PRESETS),
        default="default",
        help="Stage budget preset ('default' full chain or 'overnight' compressed Stage 2-4 chain).",
    )
    parser.add_argument("--max_attempts", type=int, default=3, help="Total attempts per stage, including the first.")
    parser.add_argument(
        "--soft_gates",
        action="store_true",
        help="At a gated stage's budget limit, log failed criteria and advance with the best evaluated checkpoint instead of stopping.",
    )
    parser.add_argument("--swanlab_mode", choices=("online", "offline", "local", "disabled"), default="online")
    parser.add_argument("--swanlab_project", default=SWANLAB_PROJECT)
    parser.add_argument("--swanlab_metrics", choices=METRIC_VIEWS, help="Select the dashboard format.")
    parser.add_argument(
        "--notify",
        choices=("auto", "on", "off"),
        default="auto",
        help=f"Server酱 stage briefings; auto uses {SENDKEY_ENV} when set.",
    )
    parser.add_argument(
        "--stop_after",
        choices=[stage.id for stage in DEFAULT_STAGES],
        default=None,
        help="Return once this stage has completed instead of running the rest of the chain.",
    )
    parser.add_argument("--status", action="store_true", help="Print persisted state without starting anything.")
    parser.add_argument("--plan", action="store_true", help="Print the DAG without creating processes or state.")
    args = parser.parse_args()
    stages = STAGE_PRESETS[args.schedule]
    if args.max_attempts < 1:
        parser.error("--max_attempts must be >= 1")
    if args.plan:
        print_plan(stages)
        return 0

    repo = Path(__file__).resolve().parents[2]
    pipeline_dir = (repo / args.run_root / args.name).resolve()
    if args.status:
        if not (pipeline_dir / "state.json").is_file():
            parser.error(f"No pipeline state at {pipeline_dir}")
        print_status(pipeline_dir)
        return 0

    if args.notify == "on" and not os.environ.get(SENDKEY_ENV):
        parser.error(f"--notify on requires {SENDKEY_ENV}")

    # kill / a closed tmux pane -> KeyboardInterrupt: the trainer and both SwanLab runs close as "aborted".
    interrupt_on_termination()
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    lock_stream = (pipeline_dir / ".lock").open("w")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"Another orchestrator holds {pipeline_dir / '.lock'}; refusing a duplicate pipeline", file=sys.stderr)
        return 2

    logger = PipelineEventLogger(pipeline_dir, args, stages=stages)
    notifier = None
    if args.notify != "off":
        if os.environ.get(SENDKEY_ENV):
            notifier = notify_stage_entry
            print("[pipeline] Server酱 stage briefings enabled", flush=True)
        else:
            print(f"[pipeline] Server酱 disabled ({SENDKEY_ENV} is not set)", flush=True)
    try:
        pipeline = Pipeline(
            repo=repo,
            pipeline_dir=pipeline_dir,
            name=args.name,
            stages=stages,
            max_attempts=args.max_attempts,
            soft_gates=args.soft_gates,
            swanlab={
                "mode": args.swanlab_mode,
                "project": args.swanlab_project,
                "group": args.name,
                "metric_view": args.swanlab_metrics,
            },
            event_logger=logger,
            on_stage_enter=notifier,
        )
        pipeline.run(stop_after=args.stop_after)
    except GateFailed as exc:
        logger.finish("aborted", str(exc)[:4000])
        print(f"[pipeline] GATE STOP: {exc}", file=sys.stderr, flush=True)
        return 3
    except KeyboardInterrupt as exc:
        logger.finish("aborted", "KeyboardInterrupt")
        print(f"[pipeline] INTERRUPTED: {exc}", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        logger.finish("crashed", f"{type(exc).__name__}: {exc}"[:4000])
        print(f"[pipeline] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    else:
        logger.finish("success")
        return 0
    finally:
        fcntl.flock(lock_stream, fcntl.LOCK_UN)
        lock_stream.close()


if __name__ == "__main__":
    sys.exit(main())
