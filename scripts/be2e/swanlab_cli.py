"""Shared SwanLab CLI options for be2e training entry points (no simulator imports)."""

from __future__ import annotations

import argparse
from typing import Any

from badmintonlab_game.be2e.swanlab_logger import SWANLAB_PROJECT
from badmintonlab_game.be2e.swanlab_metrics import METRIC_VIEWS


def add_swanlab_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("SwanLab observability")
    group.add_argument("--swanlab", action="store_true", help="Upload training metrics to SwanLab.")
    group.add_argument("--swanlab_mode", choices=("online", "offline", "local", "disabled"), default="online")
    group.add_argument("--swanlab_project", default=SWANLAB_PROJECT)
    group.add_argument("--swanlab_group", default=None, help="Group all stages/attempts of one pipeline run.")
    group.add_argument("--swanlab_name", default=None, help="Cloud experiment name (defaults to local run name).")
    group.add_argument("--swanlab_run_id", default=None, help="Existing online run id for crash-resume continuity.")
    group.add_argument("--swanlab_resume", choices=("allow", "must", "never"), default="allow")
    group.add_argument(
        "--swanlab_metrics",
        choices=METRIC_VIEWS,
        help="Use the compact dashboard (default for new runs) or the original full keys.",
    )


def apply_swanlab_args(
    train_cfg: dict[str, Any],
    args: argparse.Namespace,
    *,
    run_name: str,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Inject runner-writer settings into the plain RSL-RL config dictionary."""
    if not getattr(args, "swanlab", False):
        if getattr(args, "swanlab_run_id", None):
            raise ValueError("--swanlab_run_id requires --swanlab")
        return train_cfg
    if args.swanlab_resume == "never" and args.swanlab_run_id:
        raise ValueError("--swanlab_run_id conflicts with --swanlab_resume never")
    train_cfg["logger"] = "swanlab"
    train_cfg["swanlab"] = {
        "project": args.swanlab_project,
        "mode": args.swanlab_mode,
        "group": args.swanlab_group or run_name,
        "name": args.swanlab_name or run_name,
        "tags": ["be2e", str(context.get("task", "unknown"))],
        "job_type": "train",
        "run_id": args.swanlab_run_id,
        "resume": args.swanlab_resume,
        "metric_view": args.swanlab_metrics,
        "config": context,
    }
    return train_cfg
