"""Export an explicit 103/109 checkpoint as a 103 -> 23 TorchScript actor.

Usage: ``python code/export_policy.py /abs/run/model_N.pt [--output /abs/policy.pt]``.
The planner copy is read from that checkpoint's own ``params/`` directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsl_rl"))

from export_policy import main, resolve_checkpoint  # noqa: E402


def checked_main():
    # The new entry accepts explicit checkpoints/run directories through the
    # original resolver, but never substitutes a later workspace planner for a
    # new run's missing archived copy.
    args = sys.argv[1:]
    positional = [value for value in args if not value.startswith("-")]
    if positional and positional[0] != "--resolve":
        checkpoint = resolve_checkpoint(positional[0])
        if not (checkpoint.parent / "params" / "command_player_cfg.py").is_file():
            raise SystemExit(f"Missing archived planner: {checkpoint.parent / 'params' / 'command_player_cfg.py'}")
    main()


if __name__ == "__main__":
    checked_main()
