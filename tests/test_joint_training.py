from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from scripts.be2e_v3.train_joint import run_joint, selected_history


def _value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def _values(command: list[str], flag: str) -> list[str]:
    return [command[index + 1] for index, token in enumerate(command[:-1]) if token == flag]


def _save_checkpoint(path: Path, iteration: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"iteration": iteration}, path)


class FakeRunner:
    def __init__(self, *, pool_cases: int = 1) -> None:
        self.pool_cases = pool_cases
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], log_path: Path) -> None:
        self.commands.append(list(command))
        if command[2].endswith("train_rl_v3.py"):
            log_dir = Path(_value(command, "--log_dir"))
            end_iteration = int(_value(command, "--max_iterations"))
            _save_checkpoint(log_dir / "model_final.pt", end_iteration - 1)
            (log_dir / "phase2_summary.json").write_text("{}", encoding="utf-8")
            pool_path = Path(_value(command, "--failure_pool_path"))
            pool_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"format": "be2e_v3_failure_pool_v4", "cases": [None] * self.pool_cases},
                pool_path,
            )
        elif command[2].endswith("train_counterfactual.py"):
            output_dir = Path(_value(command, "--output_dir"))
            output_dir.mkdir(parents=True, exist_ok=True)
            source = _value(command, "--checkpoint")
            source_checkpoint = torch.load(source, map_location="cpu", weights_only=False)
            _save_checkpoint(output_dir / "model_final.pt", int(source_checkpoint["iteration"]))
            (output_dir / "counterfactual_summary.json").write_text(
                json.dumps({"source_checkpoint": source}), encoding="utf-8"
            )
            shutil.copyfile(_value(command, "--failure_pool"), output_dir / "failure_pool.pt")
        else:
            raise AssertionError(command)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("fake stage completed\n", encoding="utf-8")


def _config(tmp_path: Path, *, cycles: int = 2) -> dict:
    init = tmp_path / "init.pt"
    resume = tmp_path / "resume.pt"
    history = tmp_path / "history.pt"
    v1 = tmp_path / "v1.pt"
    _save_checkpoint(init, 0)
    _save_checkpoint(resume, 9)
    _save_checkpoint(history, 5)
    v1.write_bytes(b"not loaded by the driver")
    return {
        "init_checkpoint": str(init),
        "resume": str(resume),
        "v1_checkpoint": str(v1),
        "history_checkpoints": [str(history)],
        "output_dir": str(tmp_path / "joint"),
        "cycles": cycles,
        "pfsp_iterations": 1,
        "counterfactual_iterations": 1,
        "resume_critic_warmup_iters": 0,
        "max_snapshots": 4,
        "pfsp_args": ["--num_envs", "4"],
        "counterfactual_args": ["--branches", "2", "--freeze_log_std"],
    }


def _write_config(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "joint_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_joint_cycles_resume_specialist_and_feed_recent_history(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, _config(tmp_path))
    runner = FakeRunner()

    state = run_joint(config_path, runner=runner)

    assert state["next_cycle"] == 2
    assert state["next_iteration"] == 12
    assert [cycle["counterfactual_status"] for cycle in state["cycles"]] == ["trained", "trained"]
    pfsp_commands = [command for command in runner.commands if command[2].endswith("train_rl_v3.py")]
    cf_commands = [command for command in runner.commands if command[2].endswith("train_counterfactual.py")]
    assert len(pfsp_commands) == len(cf_commands) == 2
    assert _value(cf_commands[1], "--schedule_step") == "1"
    assert "--resume_optimizer" in cf_commands[0]
    first_specialist = str(Path(_value(cf_commands[0], "--output_dir")) / "model_final.pt")
    assert _value(pfsp_commands[1], "--resume") == first_specialist
    second_history = _values(pfsp_commands[1], "--history_checkpoint")
    assert _value(cf_commands[0], "--checkpoint") in second_history
    assert first_specialist in second_history
    assert _value(pfsp_commands[1], "--max_iterations") == "12"


def test_joint_resume_continues_next_cycle(tmp_path: Path) -> None:
    config = _config(tmp_path, cycles=1)
    config_path = _write_config(tmp_path, config)
    first_runner = FakeRunner()
    first_state = run_joint(config_path, runner=first_runner)
    previous_checkpoint = first_state["current_checkpoint"]

    config["cycles"] = 1
    config_path = _write_config(tmp_path, config)
    resumed_runner = FakeRunner()
    state = run_joint(config_path, resume=True, runner=resumed_runner)

    assert state["next_cycle"] == 2
    assert state["next_iteration"] == 12
    next_pfsp = next(command for command in resumed_runner.commands if command[2].endswith("train_rl_v3.py"))
    assert _value(next_pfsp, "--resume") == previous_checkpoint
    assert _value(next_pfsp, "--max_iterations") == "12"


def test_joint_resume_does_not_repeat_training_after_export_failure(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, _config(tmp_path, cycles=1))

    class ExportFailureRunner(FakeRunner):
        def __call__(self, command: list[str], log_path: Path) -> None:
            assert command[2].endswith("train_rl_v3.py")
            log_dir = Path(_value(command, "--log_dir"))
            end_iteration = int(_value(command, "--max_iterations"))
            _save_checkpoint(log_dir / "model_final.pt", end_iteration - 1)
            pool_path = Path(_value(command, "--failure_pool_path"))
            pool_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"format": "be2e_v3_failure_pool_v4", "cases": [None]}, pool_path)
            raise RuntimeError("optional isolated export ran out of memory")

    with pytest.raises(RuntimeError, match="optional isolated export"):
        run_joint(config_path, runner=ExportFailureRunner())

    resumed_runner = FakeRunner()
    state = run_joint(config_path, resume=True, runner=resumed_runner)

    assert len(resumed_runner.commands) == 1
    assert resumed_runner.commands[0][2].endswith("train_counterfactual.py")
    assert state["next_iteration"] == 11
    assert state["cycles"][0]["end_iteration"] == 11


def test_empty_failure_pool_skips_specialist(tmp_path: Path) -> None:
    config = _config(tmp_path, cycles=1)
    config_path = _write_config(tmp_path, config)
    runner = FakeRunner(pool_cases=0)

    state = run_joint(config_path, runner=runner)

    assert len(runner.commands) == 1
    assert state["cycles"][0]["counterfactual_status"] == "skipped_empty_pool"
    assert state["cycles"][0]["counterfactual_checkpoint"] is None
    assert state["current_checkpoint"] == state["cycles"][0]["pfsp_checkpoint"]


def test_managed_cli_override_is_rejected(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config["pfsp_args"] = ["--resume", "other.pt"]
    config_path = _write_config(tmp_path, config)

    with pytest.raises(ValueError, match="driver-managed --resume"):
        run_joint(config_path, runner=FakeRunner())


def test_history_selection_keeps_external_and_recent_joint_versions() -> None:
    state = {
        "external_history_checkpoints": ["anchor-a", "anchor-b"],
        "joint_history_checkpoints": ["v1", "v2", "v3", "v4"],
    }

    assert selected_history(state, max_snapshots=5) == ["anchor-a", "anchor-b", "v3", "v4"]
    assert selected_history(state, max_snapshots=3) == ["anchor-a", "anchor-b"]
