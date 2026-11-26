"""Optional SwanLab logging for be2e, with no simulator or training-framework imports.

The RSL-RL adapter batches the many ``add_scalar`` calls from one learning iteration into one
SwanLab request. ``params/swanlab.json`` binds a local run directory to its cloud run id and URL,
so a crash-resume can continue the same chart instead of creating an unrelated experiment.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from .swanlab_metrics import training_metrics

SWANLAB_PROJECT = "badmintonlab-be2e-v2"
"""Default cloud project. The first one (``badmintonlab-be2e``) still lists the English full-view metrics
of its earliest runs in its chart catalogue; runs from 2026-11-25 on start in this clean project."""


def metric_view(settings: dict[str, Any]) -> str:
    """Chinese ``simple`` is the default for fresh runs and for resumes alike."""
    return settings.get("metric_view") or "simple"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return repr(value)


def _number(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        value = value.item()
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite metric")
    return result


def _run_url(run: Any) -> str | None:
    try:
        return str(run.url) if run.mode == "online" else None
    except (AttributeError, RuntimeError, ValueError):
        return None


def write_run_metadata(log_dir: str | Path, run: Any, *, settings: dict[str, Any]) -> str:
    """Atomically persist only non-secret run identity; never write API keys or login config."""
    params = Path(log_dir) / "params"
    params.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "id": str(run.id),
        "name": str(run.name),
        "mode": str(run.mode),
        "url": _run_url(run),
        "project": settings["project"],
        "group": settings.get("group"),
        "job_type": settings.get("job_type", "train"),
        "metric_view": metric_view(settings),
        "local_dir": str(run.dir) if getattr(run, "dir", None) is not None else None,
    }
    destination = params / "swanlab.json"
    fd, temporary = tempfile.mkstemp(prefix=".swanlab_", suffix=".json", dir=params, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return str(destination)


def init_swanlab_run(*, log_dir: str | Path, settings: dict[str, Any], config: dict[str, Any]) -> Any:
    """Initialize one run lazily so console-only training does not require SwanLab."""
    import swanlab

    mode = str(settings.get("mode", "online"))
    run_id = settings.get("run_id")
    kwargs: dict[str, Any] = {
        "project": settings["project"],
        "name": settings.get("name"),
        "group": settings.get("group"),
        "tags": list(settings.get("tags", [])),
        "job_type": settings.get("job_type", "train"),
        "description": settings.get("description"),
        "mode": mode,
        "public": False,
        # A transient cloud outage must not kill a multi-day GPU run. Authentication/configuration
        # errors still raise immediately, rather than pretending that online logging works.
        "on_online_error": "offline",
        "log_dir": str(Path(log_dir) / "swanlab"),
        "config": _json_safe({**config, "metric_view": metric_view(settings)}),
    }
    if run_id:
        if mode != "online":
            raise ValueError("SwanLab run-id resume is supported only in online mode")
        kwargs["id"] = str(run_id)
        kwargs["resume"] = settings.get("resume", "allow")
    else:
        kwargs["resume"] = "never"
    return swanlab.init(**kwargs)


class SwanLabSummaryWriter:
    """RSL-RL scalar-writer interface backed by a SwanLab ``Run`` (injectable for tests)."""

    def __init__(self, run: Any, log_dir: str | Path, *, settings: dict[str, Any]):
        self.run = run
        self.log_dir = str(log_dir)
        self.metric_view = metric_view(settings)
        self._raw_path = Path(log_dir) / "swanlab_metrics_raw.jsonl"
        self._raw_write_failed = False
        self._step: int | None = None
        self._pending: dict[str, float] = {}
        self._closed = False
        self.metadata_path = write_run_metadata(log_dir, run, settings=settings)
        url = _run_url(run)
        print(f"[SwanLab] mode={run.mode} id={run.id} url={url or run.dir}", flush=True)
        print(f"[SwanLab] metadata: {self.metadata_path}", flush=True)

    def add_scalar(self, tag: str, value: Any, step: Any) -> None:
        if self._closed:
            return
        # RSL-RL logs these two tags a second time with wall-time as the x axis. SwanLab charts use
        # iteration as their x axis, so retain wall-time as its own scalar instead of corrupting steps.
        if tag in ("Train/mean_reward/time", "Train/mean_episode_length/time"):
            if self._step is not None:
                self._pending["Perf/total_time_s"] = _number(step)
            return
        iteration = int(step)
        if self._step is not None and iteration != self._step:
            self.flush()
        self._step = iteration
        try:
            self._pending[str(tag)] = _number(value)
        except (TypeError, ValueError):
            # Non-finite diagnostics must not abort PPO. The console still exposes them for debugging.
            return

    def flush(self) -> None:
        if self._closed or self._step is None or not self._pending:
            return
        if self.metric_view == "simple":
            # Keep all diagnostics for post-mortems, without generating a panel for each one.
            if not self._raw_write_failed:
                try:
                    with self._raw_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"step": self._step, "metrics": self._pending}) + "\n")
                except OSError as exc:
                    self._raw_write_failed = True
                    print(f"[SwanLab] Raw metric archive unavailable: {exc}", flush=True)
            metrics = training_metrics(self._pending)
        else:
            metrics = dict(self._pending)
        if metrics:
            self.run.log(metrics, step=self._step)
        self._pending.clear()

    def save_file(self, path: str) -> None:
        self.run.save(path, policy="live")

    def finish(self, state: str = "success", error: str | None = None) -> None:
        if self._closed:
            return
        self.flush()
        self._closed = True
        self.run.finish(state=state, error=error)


def create_swanlab_writer(*, log_dir: str | Path, runner_cfg: dict[str, Any]) -> SwanLabSummaryWriter:
    from .acceptance import acceptance_config

    settings = dict(runner_cfg.get("swanlab") or {})
    if not settings.get("project"):
        raise ValueError("logger=swanlab requires cfg['swanlab']['project']")
    config = {
        "runner": {key: value for key, value in runner_cfg.items() if key != "swanlab"},
        "context": settings.get("config", {}),
        "acceptance_targets": acceptance_config(),
    }
    run = init_swanlab_run(log_dir=log_dir, settings=settings, config=config)
    return SwanLabSummaryWriter(run, log_dir, settings=settings)
