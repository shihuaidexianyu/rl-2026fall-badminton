#!/usr/bin/env python3
"""Run the complete be2e chain with SwanLab dashboards, checkpoints and hard acceptance gates.

Examples (from the repository root, after ``source /personal_fast_storage/badminton/activate.sh``)::

    python scripts/be2e/pipeline.py --name full_v1
    python scripts/be2e/pipeline.py --name full_v1 --status
    python scripts/be2e/pipeline.py --name full_v1 --plan
    python scripts/be2e/pipeline.py --name full_v1 --swanlab_mode offline

Re-running the same command resumes crashed training from its newest checkpoint. A completed stage is
skipped. A failed evaluation gate is a deliberate stop, not a retryable crash: improve or extend the
previous policy explicitly instead of letting automation hide a failed milestone.
"""

from __future__ import annotations

import argparse
import fcntl
import math
import sys
from pathlib import Path
from typing import Any

from badmintonlab_game.be2e.acceptance import acceptance_config, acceptance_metrics
from badmintonlab_game.be2e.pipeline import (
    DEFAULT_STAGES,
    GateFailed,
    Pipeline,
    load_json,
    swanlab_metadata,
)
from badmintonlab_game.be2e.swanlab_logger import init_swanlab_run, write_run_metadata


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
    def __init__(self, pipeline_dir: Path, args: argparse.Namespace):
        self.pipeline_dir = pipeline_dir
        self.run = None
        self.step = 0
        if args.swanlab_mode == "disabled":
            return
        previous = swanlab_metadata(pipeline_dir)
        settings = {
            "project": args.swanlab_project,
            "mode": args.swanlab_mode,
            "group": args.name,
            "name": f"{args.name}-orchestrator",
            "tags": ["be2e", "pipeline"],
            "job_type": "pipeline",
            "run_id": previous.get("id") if previous and previous.get("mode") == "online" else None,
            "resume": "allow",
        }
        config = {
            "pipeline": args.name,
            "stages": [stage.id for stage in DEFAULT_STAGES],
            "max_attempts": args.max_attempts,
            "acceptance_targets": acceptance_config(),
            "acceptance_source": "frozen eval_s1b/eval_stage2/eval_stage3 gates; export numeric checks",
        }
        self.run = init_swanlab_run(log_dir=pipeline_dir, settings=settings, config=config)
        metadata_path = write_run_metadata(pipeline_dir, self.run, settings=settings)
        print(f"[pipeline] SwanLab metadata: {metadata_path}", flush=True)
        if self.run.mode == "online":
            print(f"[pipeline] SwanLab orchestrator: {self.run.url}", flush=True)

    def event(self, stage: str, status: str, **metrics: float) -> None:
        if self.run is None:
            return
        self.step += 1
        safe_status = status.replace("/", "_")
        stage_index = next(index for index, item in enumerate(DEFAULT_STAGES, 1) if item.id == stage)
        state_path = self.pipeline_dir / "state.json"
        state = load_json(state_path) if state_path.is_file() else {"stages": {}}
        completed = sum(item.get("status") == "completed" for item in state["stages"].values())
        total = len(DEFAULT_STAGES)
        data = {
            f"Pipeline/{safe_status}": float(stage_index),
            "Pipeline/current_stage_index": float(stage_index),
            "Pipeline/stages_completed": float(completed),
            "Pipeline/stages_total": float(total),
            "Pipeline/stages_remaining": float(total - completed),
            "Pipeline/completion_fraction": float(completed / total),
        }
        data.update({f"Pipeline/{stage}/{key}": float(value) for key, value in metrics.items()})
        self.run.log(data, step=self.step)

    def report(self, stage: str, report: dict[str, Any], path: Path) -> None:
        if self.run is None:
            return
        self.step += 1
        metrics = {f"Gate/{stage}/{key}": value for key, value in numeric_metrics(report).items()}
        metrics.update(acceptance_metrics(stage, report))
        metrics = {key: value for key, value in metrics.items() if math.isfinite(value)}
        self.run.log(metrics, step=self.step)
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
        print(f"  {planned['id']:12s} {stage.get('status', 'pending'):12s} attempts={len(attempts)} {location}")


def print_plan() -> None:
    for index, stage in enumerate(DEFAULT_STAGES, 1):
        inputs = ", ".join(f"{key}={value}" for key, value in stage.inputs.items()) or "from scratch"
        iterations = f", iterations={stage.iterations}" if stage.iterations is not None else ""
        print(f"{index:2d}. {stage.id:12s} {stage.kind:13s} {inputs}{iterations}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Stable pipeline id; reuse it to resume the same lineage.")
    parser.add_argument("--run_root", default="logs/pipelines")
    parser.add_argument("--max_attempts", type=int, default=3, help="Total attempts per stage, including the first.")
    parser.add_argument("--swanlab_mode", choices=("online", "offline", "local", "disabled"), default="online")
    parser.add_argument("--swanlab_project", default="badmintonlab-be2e")
    parser.add_argument("--status", action="store_true", help="Print persisted state without starting anything.")
    parser.add_argument("--plan", action="store_true", help="Print the DAG without creating processes or state.")
    args = parser.parse_args()
    if args.max_attempts < 1:
        parser.error("--max_attempts must be >= 1")
    if args.plan:
        print_plan()
        return 0

    repo = Path(__file__).resolve().parents[2]
    pipeline_dir = (repo / args.run_root / args.name).resolve()
    if args.status:
        if not (pipeline_dir / "state.json").is_file():
            parser.error(f"No pipeline state at {pipeline_dir}")
        print_status(pipeline_dir)
        return 0

    pipeline_dir.mkdir(parents=True, exist_ok=True)
    lock_stream = (pipeline_dir / ".lock").open("w")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"Another orchestrator holds {pipeline_dir / '.lock'}; refusing a duplicate pipeline", file=sys.stderr)
        return 2

    logger = PipelineEventLogger(pipeline_dir, args)
    try:
        pipeline = Pipeline(
            repo=repo,
            pipeline_dir=pipeline_dir,
            name=args.name,
            max_attempts=args.max_attempts,
            swanlab={"mode": args.swanlab_mode, "project": args.swanlab_project, "group": args.name},
            event_logger=logger,
        )
        pipeline.run()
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
