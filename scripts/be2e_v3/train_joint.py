"""Alternate full-rally PFSP and independent counterfactual specialist processes.

Each cycle runs complete-rally training with persistent failure capture, then repairs
sampled failures in a separate one-court process. The specialist checkpoint becomes
the next cycle's full-rally resume point. Recent cycle checkpoints are fed back as
historical opponents so repeated process restarts do not discard self-play versions.

The JSON config uses repo-relative paths unless a path is absolute. Extra argument
lists are passed verbatim to the two training entry points; managed paths, resume
options, and iteration counters stay under this driver's control.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_FORMAT = "be2e_v3_joint_state_v1"
STATE_NAME = "joint_state.json"

_CONFIG_KEYS = {
    "init_checkpoint",
    "resume",
    "v1_checkpoint",
    "history_checkpoints",
    "initial_failure_pool",
    "output_dir",
    "cycles",
    "pfsp_iterations",
    "counterfactual_iterations",
    "resume_critic_warmup_iters",
    "max_snapshots",
    "device",
    "headless",
    "export_counterfactual",
    "pfsp_args",
    "counterfactual_args",
}
_PFSP_MANAGED = {
    "--init_checkpoint",
    "--resume",
    "--v1_checkpoint",
    "--history_checkpoint",
    "--max_iterations",
    "--log_dir",
    "--export_dir",
    "--failure_pool_path",
    "--ref_anchor_mode",
    "--resume_critic_warmup_iters",
    "--max_snapshots",
    "--device",
    "--headless",
    "--eval_resume_only",
}
_CF_MANAGED = {
    "--checkpoint",
    "--failure_pool",
    "--output_dir",
    "--export_dir",
    "--iterations",
    "--device",
    "--headless",
    "--resume_optimizer",
    "--schedule_step",
    "--eval_only",
}

CommandRunner = Callable[[list[str], Path], None]


def _resolve_path(value: str | os.PathLike[str]) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.resolve())


def _positive_int(config: dict[str, Any], key: str, default: int, *, allow_zero: bool = False) -> int:
    value = int(config.get(key, default))
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    return value


def _argument_list(config: dict[str, Any], key: str, managed: set[str]) -> list[str]:
    value = config.get(key, [])
    if not isinstance(value, list) or not all(isinstance(token, str) and token for token in value):
        raise ValueError(f"{key} must be a list of non-empty command-line tokens")
    for token in value:
        flag = token.split("=", 1)[0]
        if flag in managed:
            raise ValueError(f"{key} must not override driver-managed {flag}")
    return list(value)


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Joint config must be a JSON object")
    unknown = set(raw) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown joint config keys: {sorted(unknown)}")
    for key in ("init_checkpoint", "v1_checkpoint", "output_dir"):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise ValueError(f"{key} is required")

    config = dict(raw)
    for key in ("init_checkpoint", "v1_checkpoint", "output_dir"):
        config[key] = _resolve_path(raw[key])
    for key in ("resume", "initial_failure_pool"):
        config[key] = _resolve_path(raw[key]) if raw.get(key) else None
    history = raw.get("history_checkpoints", [])
    if not isinstance(history, list) or not all(isinstance(item, str) and item for item in history):
        raise ValueError("history_checkpoints must be a list of paths")
    config["history_checkpoints"] = [_resolve_path(item) for item in history]
    config["cycles"] = _positive_int(raw, "cycles", 1)
    config["pfsp_iterations"] = _positive_int(raw, "pfsp_iterations", 8)
    config["counterfactual_iterations"] = _positive_int(raw, "counterfactual_iterations", 1)
    config["resume_critic_warmup_iters"] = _positive_int(raw, "resume_critic_warmup_iters", 2, allow_zero=True)
    config["max_snapshots"] = _positive_int(raw, "max_snapshots", 12)
    if len(history) >= config["max_snapshots"]:
        raise ValueError("max_snapshots must leave room for the Phase-1 anchor and recent joint versions")
    config["device"] = str(raw.get("device", "cuda:0"))
    for key, default in (("headless", True), ("export_counterfactual", False)):
        value = raw.get(key, default)
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false")
        config[key] = value
    config["pfsp_args"] = _argument_list(raw, "pfsp_args", _PFSP_MANAGED)
    config["counterfactual_args"] = _argument_list(raw, "counterfactual_args", _CF_MANAGED)
    config["source_config"] = str(config_path)
    return config


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, tmp)
    os.replace(tmp, destination)


def _checkpoint_iteration(path: Path) -> int:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return int(checkpoint.get("iteration", 0))


def _pool_size(path: Path) -> int:
    if not path.is_file():
        return 0
    package_path = str(REPO_ROOT / "source" / "badmintonlab_game")
    if package_path not in sys.path:
        sys.path.insert(0, package_path)
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") not in ("be2e_v3_failure_pool_v3", "be2e_v3_failure_pool_v4"):
        raise ValueError(f"Unsupported failure pool format in {path}: {payload.get('format')}")
    return len(payload["cases"])


def selected_history(state: dict[str, Any], max_snapshots: int) -> list[str]:
    """Keep user anchors plus the newest joint versions, leaving slot 0 for init."""
    external = list(state["external_history_checkpoints"])
    joint = list(state["joint_history_checkpoints"])
    joint_slots = max_snapshots - len(external) - 1
    if joint_slots < 0:
        raise ValueError("Too many external history checkpoints for max_snapshots")
    recent = joint[-joint_slots:] if joint_slots else []
    return list(dict.fromkeys(external + recent))


def _base_command(script: str, config: dict[str, Any]) -> list[str]:
    command = [sys.executable, "-u", script]
    if config["headless"]:
        command.append("--headless")
    command.extend(("--device", config["device"]))
    return command


def build_pfsp_command(config: dict[str, Any], state: dict[str, Any], cycle_dir: Path, pool_path: Path) -> list[str]:
    command = _base_command("scripts/be2e_v3/train_rl_v3.py", config)
    current = state["current_checkpoint"]
    command.extend(
        (
            "--init_checkpoint",
            config["init_checkpoint"],
            "--v1_checkpoint",
            config["v1_checkpoint"],
            "--max_iterations",
            str(state["active_end_iteration"]),
            "--max_snapshots",
            str(config["max_snapshots"]),
            "--ref_anchor_mode",
            "resume" if current else "init",
            "--log_dir",
            str(cycle_dir / "pfsp"),
            "--export_dir",
            str(cycle_dir / "pfsp" / "export"),
            "--failure_pool_path",
            str(pool_path),
        )
    )
    if current:
        command.extend(
            (
                "--resume",
                current,
                "--resume_critic_warmup_iters",
                str(config["resume_critic_warmup_iters"]),
            )
        )
    for checkpoint in selected_history(state, config["max_snapshots"]):
        command.extend(("--history_checkpoint", checkpoint))
    command.extend(config["pfsp_args"])
    return command


def build_counterfactual_command(
    config: dict[str, Any], source_checkpoint: str, cycle_dir: Path, pool_path: Path, schedule_step: int
) -> list[str]:
    command = _base_command("scripts/be2e_v3/train_counterfactual.py", config)
    command.extend(
        (
            "--checkpoint",
            source_checkpoint,
            "--failure_pool",
            str(pool_path),
            "--output_dir",
            str(cycle_dir / "counterfactual"),
            "--iterations",
            str(config["counterfactual_iterations"]),
            "--schedule_step",
            str(schedule_step),
            "--resume_optimizer",
        )
    )
    if config["export_counterfactual"]:
        command.extend(("--export_dir", str(cycle_dir / "counterfactual" / "export")))
    command.extend(config["counterfactual_args"])
    return command


def _run_command(command: list[str], log_path: Path) -> None:
    """Stream child output into both the terminal and a per-stage console log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    python_paths = [str(REPO_ROOT), str(REPO_ROOT / "source" / "badmintonlab_game")]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    printable = shlex.join(command)
    print(f"[JOINT-V3] + {printable}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"$ {printable}\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Joint stage failed with exit code {return_code}: {printable}")


def _pfsp_complete(cycle_dir: Path, end_iteration: int) -> bool:
    # model_final is written only after the complete PPO loop and before optional
    # TorchScript export. An export/verification failure must not repeat training.
    checkpoint = cycle_dir / "pfsp" / "model_final.pt"
    return checkpoint.is_file() and _checkpoint_iteration(checkpoint) == end_iteration - 1


def _counterfactual_complete(cycle_dir: Path, source_checkpoint: str) -> bool:
    checkpoint = cycle_dir / "counterfactual" / "model_final.pt"
    pool = cycle_dir / "counterfactual" / "failure_pool.pt"
    summary_path = cycle_dir / "counterfactual" / "counterfactual_summary.json"
    if not (checkpoint.is_file() and pool.is_file() and summary_path.is_file()):
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return summary.get("source_checkpoint") == source_checkpoint


def _initial_state(config: dict[str, Any]) -> dict[str, Any]:
    resume = config["resume"]
    return {
        "format": STATE_FORMAT,
        "output_dir": config["output_dir"],
        "init_checkpoint": config["init_checkpoint"],
        "v1_checkpoint": config["v1_checkpoint"],
        "next_cycle": 0,
        "next_iteration": _checkpoint_iteration(Path(resume)) + 1 if resume else 0,
        "current_checkpoint": resume,
        "external_history_checkpoints": list(config["history_checkpoints"]),
        "joint_history_checkpoints": [],
        "phase": "idle",
        "active_cycle": None,
        "active_end_iteration": None,
        "pfsp_checkpoint": None,
        "cycles": [],
    }


def _load_resumed_state(config: dict[str, Any], state_path: Path) -> dict[str, Any]:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("format") != STATE_FORMAT:
        raise ValueError(f"Unsupported joint state format: {state.get('format')}")
    for key in ("output_dir", "init_checkpoint", "v1_checkpoint"):
        if state.get(key) != config[key]:
            raise ValueError(f"Resume config {key} does not match {state_path}")
    if state["external_history_checkpoints"] != config["history_checkpoints"]:
        raise ValueError("Resume config history_checkpoints does not match the saved joint state")
    if state["phase"] not in ("idle", "pfsp_pending", "counterfactual_pending"):
        raise ValueError(f"Invalid saved joint phase: {state['phase']}")
    return state


def run_joint(config_path: str | Path, *, resume: bool = False, runner: CommandRunner | None = None) -> dict[str, Any]:
    config = load_config(config_path)
    runner = runner or _run_command
    output_dir = Path(config["output_dir"])
    state_path = output_dir / STATE_NAME
    if resume:
        state = _load_resumed_state(config, state_path)
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Refusing to start a new joint run in non-empty {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        state = _initial_state(config)
        if config["initial_failure_pool"]:
            _atomic_copy(Path(config["initial_failure_pool"]), output_dir / "failure_pool.pt")
        _atomic_json(state_path, state)

    target_cycle = state["next_cycle"] + config["cycles"]
    pool_path = output_dir / "failure_pool.pt"
    while state["next_cycle"] < target_cycle:
        if state["phase"] == "idle":
            state["phase"] = "pfsp_pending"
            state["active_cycle"] = state["next_cycle"]
            state["active_end_iteration"] = state["next_iteration"] + config["pfsp_iterations"]
            state["pfsp_checkpoint"] = None
            _atomic_json(state_path, state)

        cycle = int(state["active_cycle"])
        cycle_dir = output_dir / f"cycle_{cycle:04d}"
        pfsp_checkpoint = cycle_dir / "pfsp" / "model_final.pt"
        end_iteration = int(state["active_end_iteration"])
        if state["phase"] == "pfsp_pending":
            if not _pfsp_complete(cycle_dir, end_iteration):
                command = build_pfsp_command(config, state, cycle_dir, pool_path)
                runner(command, cycle_dir / "pfsp" / "console.log")
            if not _pfsp_complete(cycle_dir, end_iteration):
                raise RuntimeError(f"PFSP stage did not produce a complete {pfsp_checkpoint}")
            state["next_iteration"] = end_iteration
            state["current_checkpoint"] = str(pfsp_checkpoint)
            state["pfsp_checkpoint"] = str(pfsp_checkpoint)
            state["joint_history_checkpoints"].append(str(pfsp_checkpoint))
            state["phase"] = "counterfactual_pending"
            _atomic_json(state_path, state)

        if state["phase"] != "counterfactual_pending":
            raise RuntimeError(f"Unexpected joint phase: {state['phase']}")
        source_checkpoint = str(state["pfsp_checkpoint"])
        counterfactual_checkpoint = cycle_dir / "counterfactual" / "model_final.pt"
        pool_cases = _pool_size(pool_path)
        status = "skipped_empty_pool"
        specialist_checkpoint = None
        if pool_cases:
            if not _counterfactual_complete(cycle_dir, source_checkpoint):
                command = build_counterfactual_command(config, source_checkpoint, cycle_dir, pool_path, cycle)
                runner(command, cycle_dir / "counterfactual" / "console.log")
            if not _counterfactual_complete(cycle_dir, source_checkpoint):
                raise RuntimeError(f"Counterfactual stage did not produce complete outputs in {cycle_dir}")
            _atomic_copy(cycle_dir / "counterfactual" / "failure_pool.pt", pool_path)
            specialist_checkpoint = str(counterfactual_checkpoint)
            state["current_checkpoint"] = specialist_checkpoint
            state["joint_history_checkpoints"].append(specialist_checkpoint)
            status = "trained"

        state["cycles"].append(
            {
                "cycle": cycle,
                "end_iteration": end_iteration,
                "pfsp_checkpoint": source_checkpoint,
                "counterfactual_checkpoint": specialist_checkpoint,
                "counterfactual_status": status,
                "failure_pool_cases_before_specialist": pool_cases,
            }
        )
        state["next_cycle"] = cycle + 1
        state["phase"] = "idle"
        state["active_cycle"] = None
        state["active_end_iteration"] = None
        state["pfsp_checkpoint"] = None
        _atomic_json(state_path, state)
        print(
            f"[JOINT-V3] cycle {cycle} complete: iteration={end_iteration} "
            f"specialist={status} current={state['current_checkpoint']}",
            flush=True,
        )
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Joint JSON config; paths default to repo-relative.")
    parser.add_argument("--resume_joint", action="store_true", help="Continue from output_dir/joint_state.json.")
    args = parser.parse_args()
    state = run_joint(args.config, resume=args.resume_joint)
    print(
        f"[JOINT-V3] DONE cycles={state['next_cycle']} iteration={state['next_iteration']} "
        f"checkpoint={state['current_checkpoint']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
