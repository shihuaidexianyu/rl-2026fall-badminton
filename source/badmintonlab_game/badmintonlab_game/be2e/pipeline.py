"""Stateful, gate-driven orchestration for the complete be2e training chain.

This module is deliberately simulator-free. It owns subprocesses, run lineage, atomic state,
remaining-iteration arithmetic and acceptance reports; Isaac Sim stays in the existing entry points.
Scheduled acceptance checks advance the chain on the first passing checkpoint. Process failures
are retried separately, and training always resumes from a saved checkpoint after interruption.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = 1
CHECKPOINT_RE = re.compile(r"model_(\d+)\.pt$")


class PipelineError(RuntimeError):
    pass


class GateFailed(PipelineError):
    pass


@dataclass(frozen=True)
class Stage:
    id: str
    kind: str
    inputs: dict[str, str] = field(default_factory=dict)
    task: str | None = None
    num_envs: int | None = None
    iterations: int | None = None
    std_profile: str | None = None
    zero_stage2_obs: bool = False
    gate_key: str | None = None
    eval_every: int | None = None
    jitter_start_iter: int | None = None
    fine50hz_start_iter: int | None = None
    # Hydra overrides (``env.*`` / ``agent.*``) appended to every training command of the stage, resume included,
    # so the environment contract never changes between attempts.
    overrides: tuple[str, ...] = ()

    @property
    def is_training(self) -> bool:
        return self.kind in ("train", "train3", "train3_fast")


DEFAULT_STAGES: tuple[Stage, ...] = (
    # Stage 1 runs the speed-shaping package (PD overshoot 1.5, travel lean allowance, wider velocity kernel)
    # in both the 5 ms pretraining and the 1 ms polish: the polish is where the old reward lost its speed.
    Stage("s1_fast", "train", task="T1-Be2e-LocoSpeedFast-v0", num_envs=49152, iterations=3000),
    # The 1 ms adaptation peaks around 100 iterations: in the full_v4 re-polish S1b reached 0.550 m/s /
    # 75.3% arrival / 2.01% falls at 100, then traded arrival for falls (64.3% arrival at 199). Evaluate
    # densely and hand over the first passing checkpoint.
    Stage(
        "s1_polish",
        "train",
        inputs={"checkpoint": "s1_fast"},
        task="T1-Be2e-LocoSpeed-v0",
        num_envs=32768,
        iterations=100,
        std_profile="precision",
        eval_every=25,
    ),
    Stage("s1_gate", "eval", inputs={"checkpoint": "s1_polish"}, gate_key="stage1_gate"),
    # Stage 1.5 (1 ms): lift the right arm from the official hanging pose into the cliff-free racket-ready
    # guard while preserving S1b speed/stability, so Stage 2 starts every rally already clear of the cliff.
    # The environment sweeps the right arm in 40% of the episodes and the gate adds an arm-moving S1b pass,
    # so the budget covers re-learning the footwork under arm motion as well as the lift.
    Stage(
        "s1_ready",
        "train",
        inputs={"checkpoint": "s1_polish", "report": "s1_gate"},
        task="T1-Be2e-LocoReady-v0",
        num_envs=32768,
        iterations=300,
        std_profile="stroke",
        eval_every=25,
        # Sweep episodes pay the full arm_ready reward, so a scripted arm never makes an episode worth less.
        overrides=("env.arm_sweep.full_arm_ready=true",),
    ),
    Stage("s1_ready_gate", "eval", inputs={"checkpoint": "s1_ready"}, gate_key="stage1_ready_gate"),
    Stage(
        "s2a_fast",
        "train",
        inputs={"checkpoint": "s1_ready", "report": "s1_ready_gate"},
        task="T1-Be2e-Hit2AFast-v0",
        num_envs=32768,
        iterations=2700,
        std_profile="stroke",
        zero_stage2_obs=True,
    ),
    Stage(
        "s2b_polish",
        "train",
        inputs={"checkpoint": "s2a_fast"},
        task="T1-Be2e-Hit2BPolish-v0",
        num_envs=32768,
        iterations=200,
        std_profile="precision",
        eval_every=50,
    ),
    Stage(
        "s2b_gate",
        "eval",
        inputs={"checkpoint": "s2b_polish"},
        task="T1-Be2e-Hit2BPolish-v0",
        gate_key="stage2_gate",
    ),
    Stage("s2c_pool", "pool", inputs={"checkpoint": "s2b_polish"}),
    Stage(
        "s2c_fast",
        "train",
        inputs={"checkpoint": "s2b_polish", "pool": "s2c_pool", "report": "s2b_gate"},
        task="T1-Be2e-Hit2CFast-v0",
        num_envs=32768,
        iterations=400,
        std_profile="athletic",
    ),
    Stage(
        "s2c_polish",
        "train",
        inputs={"checkpoint": "s2c_fast", "pool": "s2c_pool"},
        task="T1-Be2e-Hit2C-v0",
        num_envs=32768,
        iterations=300,
        std_profile="precision",
        eval_every=50,
    ),
    Stage(
        "s2c_gate",
        "eval",
        inputs={"checkpoint": "s2c_polish"},
        task="T1-Be2e-Hit2C-v0",
        gate_key="stage2_gate",
    ),
    Stage(
        "s3_fast",
        "train3_fast",
        inputs={"report": "s2c_gate"},
        num_envs=65536,
        iterations=400,
        jitter_start_iter=300,
        fine50hz_start_iter=350,
    ),
    Stage(
        "s3_physx",
        "train3",
        inputs={"low_level": "s2c_polish", "init_weights": "s3_fast", "report": "s2c_gate"},
        task="T1-Be2e-SelfPlay-v0",
        num_envs=16384,
        iterations=600,
        eval_every=100,
        jitter_start_iter=450,
        fine50hz_start_iter=540,
    ),
    Stage(
        "s3_gate",
        "eval",
        inputs={"low_level": "s2c_polish", "high_level": "s3_physx"},
        gate_key="stage3_gate",
    ),
    Stage("s4_export", "export", inputs={"low_level": "s2c_polish", "high_level": "s3_physx"}),
)

_OVERNIGHT_OVERRIDES: dict[str, dict[str, Any]] = {
    "s2a_fast": {"iterations": 1000},
    "s2b_polish": {"iterations": 150, "eval_every": 50},
    "s2c_fast": {"iterations": 200},
    "s2c_polish": {"iterations": 150, "eval_every": 50},
    "s3_fast": {"iterations": 300, "jitter_start_iter": 220, "fine50hz_start_iter": 260},
    "s3_physx": {
        "iterations": 80,
        "eval_every": 40,
        "jitter_start_iter": 45,
        "fine50hz_start_iter": 65,
        "overrides": (
            "--promote_win_rate",
            "0.55",
            "--gate_override_reason",
            "overnight_relaxed",
            "env.selfplay.promote_max_serve_fault=0.12",
            "env.selfplay.promote_max_fall_rate=0.10",
        ),
    },
}

OVERNIGHT_STAGES: tuple[Stage, ...] = tuple(
    replace(stage, **_OVERNIGHT_OVERRIDES[stage.id]) if stage.id in _OVERNIGHT_OVERRIDES else stage
    for stage in DEFAULT_STAGES
)

STAGE_PRESETS: dict[str, tuple[Stage, ...]] = {
    "default": DEFAULT_STAGES,
    "overnight": OVERNIGHT_STAGES,
}


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def checkpoint_iteration(path: str | Path) -> int:
    match = CHECKPOINT_RE.search(Path(path).name)
    if not match:
        raise ValueError(f"Not a numbered model checkpoint: {path}")
    return int(match.group(1))


def latest_checkpoint(run_dir: str | Path) -> str | None:
    directory = Path(run_dir)
    candidates = []
    if directory.is_dir():
        for path in directory.glob("model_*.pt"):
            match = CHECKPOINT_RE.search(path.name)
            if match and path.stat().st_size > 0:
                candidates.append((int(match.group(1)), str(path.resolve())))
    return max(candidates)[1] if candidates else None


def remaining_iterations(
    stage: Stage, checkpoint: str | Path, *, target: int | None = None, resume_next: bool = False
) -> int:
    """Iterations still to run so the final checkpoint is ``model_<target-1>.pt``.

    Low-level RSL-RL resumes at iteration N (and therefore repeats that update once). Both Stage 3
    entry points explicitly advance to N+1 after loading. A final checkpoint needs no new process.
    """
    target = stage.iterations if target is None else target
    if target is None:
        raise ValueError(f"{stage.id} has no iteration target")
    index = checkpoint_iteration(checkpoint)
    if index >= target - 1:
        return 0
    next_iteration = index + int(resume_next or stage.kind in ("train3", "train3_fast"))
    return target - next_iteration


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".state_", suffix=".json", dir=destination.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def swanlab_metadata(run_dir: str | Path) -> dict[str, Any] | None:
    path = Path(run_dir) / "params" / "swanlab.json"
    return load_json(path) if path.is_file() else None


def _swanlab_args(settings: dict[str, Any], previous_run_dir: str | None = None) -> list[str]:
    from .swanlab_metrics import saved_metric_view

    if settings.get("mode") == "disabled":
        return []
    args = [
        "--swanlab",
        "--swanlab_mode",
        settings.get("mode", "online"),
        "--swanlab_project",
        settings["project"],
        "--swanlab_group",
        settings["group"],
    ]
    metadata = swanlab_metadata(previous_run_dir) if previous_run_dir else None
    previous_view = saved_metric_view(metadata) if metadata else None
    view = settings.get("metric_view") or previous_view or "simple"
    args += ["--swanlab_metrics", view]
    # A run id names a run inside one project: resume it only in that same project.
    same_project = metadata is not None and metadata.get("project", settings["project"]) == settings["project"]
    if metadata and metadata.get("mode") == settings.get("mode") == "online" and view == previous_view and same_project:
        args += ["--swanlab_run_id", str(metadata["id"]), "--swanlab_resume", "allow"]
    return args


def build_stage_command(
    stage: Stage,
    *,
    artifacts: dict[str, dict[str, Any]],
    run_dir: str,
    output_path: str,
    swanlab: dict[str, Any],
    resume_from: str | None = None,
    previous_run_dir: str | None = None,
    training_target: int | None = None,
) -> list[str]:
    """Build one auditable subprocess command from resolved upstream artifacts."""
    python = os.environ.get("PYTHON", "python")
    common_swanlab = _swanlab_args(swanlab, previous_run_dir)
    if stage.is_training:
        script = {
            "train": "scripts/be2e/train.py",
            "train3": "scripts/be2e/train_stage3.py",
            "train3_fast": "scripts/be2e/train_stage3_fast.py",
        }[stage.kind]
        remaining = training_target if training_target is not None else stage.iterations
        if resume_from:
            remaining = remaining_iterations(
                stage, resume_from, target=remaining, resume_next=training_target is not None
            )
        command = [
            python,
            script,
            "--log_dir",
            run_dir,
            "--max_iterations",
            str(remaining),
            "--seed",
            "42",
            "--keep_checkpoints",
            "8",
        ]
        if stage.kind != "train3_fast":
            command.append("--headless")
        if stage.task:
            command += ["--task", stage.task]
        if stage.num_envs is not None:
            command += ["--num_envs", str(stage.num_envs)]
        if resume_from:
            command += ["--resume", "--checkpoint", resume_from]
            if training_target is not None and stage.kind == "train":
                command.append("--resume_next_iteration")
        else:
            if "checkpoint" in stage.inputs:
                command += ["--init_checkpoint", artifacts[stage.inputs["checkpoint"]]["checkpoint"]]
            if "init_weights" in stage.inputs:
                command += ["--init_weights", artifacts[stage.inputs["init_weights"]]["checkpoint"]]
            if stage.std_profile:
                command += ["--std_profile", stage.std_profile]
            if stage.zero_stage2_obs:
                command.append("--zero_stage2_obs_weights")
        if stage.kind == "train3":
            command += ["--low_level_checkpoint", artifacts[stage.inputs["low_level"]]["checkpoint"]]
        if stage.kind in ("train3", "train3_fast"):
            if stage.jitter_start_iter is not None:
                command += ["--jitter_start_iter", str(stage.jitter_start_iter)]
            if stage.fine50hz_start_iter is not None:
                command += ["--fine50hz_start_iter", str(stage.fine50hz_start_iter)]
        if "pool" in stage.inputs:
            command += ["--pool_path", artifacts[stage.inputs["pool"]]["pool"]]
        if "report" in stage.inputs:
            command += ["--source_eval_report", artifacts[stage.inputs["report"]]["report"]]
        return command + common_swanlab + list(stage.overrides)

    if stage.kind == "eval":
        if stage.id in ("s1_gate", "s1_ready_gate"):
            script = "scripts/be2e/eval_s1b.py"
            command = [
                python,
                script,
                "--headless",
                "--checkpoint",
                artifacts[stage.inputs["checkpoint"]]["checkpoint"],
            ]
            if stage.gate_key and stage.gate_key != "stage1_gate":
                command += ["--gate_key", stage.gate_key]
        elif stage.id in ("s2b_gate", "s2c_gate"):
            command = [
                python,
                "scripts/be2e/eval_stage2.py",
                "--headless",
                "--task",
                str(stage.task),
                "--checkpoint",
                artifacts[stage.inputs["checkpoint"]]["checkpoint"],
            ]
        elif stage.id == "s3_gate":
            command = [
                python,
                "scripts/be2e/eval_stage3.py",
                "--headless",
                "--low_level_checkpoint",
                artifacts[stage.inputs["low_level"]]["checkpoint"],
                "--high_level_checkpoint",
                artifacts[stage.inputs["high_level"]]["checkpoint"],
            ]
        else:
            raise ValueError(f"Unknown evaluator for {stage.id}")
        return command + ["--output", output_path]

    if stage.kind == "pool":
        return [
            python,
            "scripts/be2e/collect_pool_2c.py",
            "--headless",
            "--checkpoint",
            artifacts[stage.inputs["checkpoint"]]["checkpoint"],
            "--output",
            output_path,
        ]

    if stage.kind == "export":
        return [
            python,
            "scripts/be2e/export_stage4.py",
            "--headless",
            "--low_level_checkpoint",
            artifacts[stage.inputs["low_level"]]["checkpoint"],
            "--high_level_checkpoint",
            artifacts[stage.inputs["high_level"]]["checkpoint"],
            "--output_dir",
            output_path,
        ]
    raise ValueError(f"Unknown stage kind: {stage.kind}")


# How long an interrupted pipeline waits for the trainer to close its SwanLab run before killing it.
CHILD_SHUTDOWN_S = 300.0


def interrupt_on_termination(signums: tuple[int, ...] = (signal.SIGTERM, signal.SIGHUP)) -> None:
    """Turn the first SIGTERM / SIGHUP into ``KeyboardInterrupt`` so shutdown code runs.

    ``kill`` and a closed tmux pane otherwise end Python on the spot: the SwanLab run never hears that it
    finished and the dashboard shows it running forever. The handler then restores the default action,
    so a second signal still kills immediately.
    """

    def handler(signum: int, _frame: Any) -> None:
        for number in signums:
            signal.signal(number, signal.SIG_DFL)
        raise KeyboardInterrupt(signal.Signals(signum).name)

    for number in signums:
        signal.signal(number, handler)


def default_executor(
    command: list[str],
    *,
    cwd: Path,
    log_path: Path,
    env: dict[str, str],
    on_start: Callable[[int], None],
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n$ {shlex.join(command)}\n")
        stream.flush()
        # Own session: a closed tmux pane or Ctrl-C reaches only the orchestrator, which stops the trainer
        # exactly once below (a second SIGINT would cut the trainer's SwanLab finish short).
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        on_start(process.pid)
        try:
            return process.wait()
        except KeyboardInterrupt:
            # Stop the trainer the way Ctrl-C does, so it saves nothing new but closes its SwanLab run.
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=CHILD_SHUTDOWN_S)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise


def _pid_is_same_command(pid: int | None, run_dir: str | None) -> bool:
    if not pid or not run_dir:
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return False
    return run_dir in cmdline


class Pipeline:
    def __init__(
        self,
        *,
        repo: Path,
        pipeline_dir: Path,
        name: str,
        stages: tuple[Stage, ...] = DEFAULT_STAGES,
        max_attempts: int = 3,
        soft_gates: bool = False,
        swanlab: dict[str, Any] | None = None,
        executor: Callable[..., int] = default_executor,
        event_logger: Any = None,
        on_stage_enter: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.repo = repo.resolve()
        self.pipeline_dir = pipeline_dir.resolve()
        self.name = name
        self.stages = stages
        self.max_attempts = max_attempts
        self.soft_gates = bool(soft_gates)
        if swanlab is None:
            from .swanlab_logger import SWANLAB_PROJECT

            swanlab = {"mode": "disabled", "project": SWANLAB_PROJECT, "group": name}
        self.swanlab = swanlab
        self.executor = executor
        self.events = event_logger
        self.on_stage_enter = on_stage_enter
        self.state_path = self.pipeline_dir / "state.json"
        if self.state_path.exists():
            self.state = load_json(self.state_path)
            if self.state.get("schema_version") != SCHEMA_VERSION or self.state.get("name") != name:
                raise PipelineError(f"Incompatible pipeline state: {self.state_path}")
            if [stage["id"] for stage in self.state.get("plan", [])] != [stage.id for stage in stages]:
                raise PipelineError("The stage plan changed; use a new pipeline name instead of mixing lineages")
        else:
            self.state = {
                "schema_version": SCHEMA_VERSION,
                "name": name,
                "status": "pending",
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "plan": [
                    {
                        "id": stage.id,
                        "kind": stage.kind,
                        "task": stage.task,
                        "iterations": stage.iterations,
                        "eval_every": stage.eval_every,
                    }
                    for stage in self.stages
                ],
                "stages": {},
            }
            self.save()

    def save(self) -> None:
        self.state["updated_at"] = utc_now()
        atomic_json(self.state_path, self.state)

    def stage_state(self, stage_id: str) -> dict[str, Any]:
        return self.state["stages"].setdefault(stage_id, {"status": "pending", "artifacts": {}, "attempts": []})

    def upstream_artifacts(self) -> dict[str, dict[str, Any]]:
        return {stage_id: value["artifacts"] for stage_id, value in self.state["stages"].items()}

    def _event(self, stage: str, status: str, **metrics: float) -> None:
        if self.events is not None:
            self.events.event(stage, status, **metrics)

    def _stage_entry_context(self, stage: Stage, run_dir: str, log_path: str) -> dict[str, Any]:
        index = next(position for position, item in enumerate(self.stages, 1) if item.id == stage.id)
        previous = self.stages[index - 2] if index > 1 else None
        upstream = {
            input_name: self.state["stages"].get(upstream_id, {}).get("artifacts", {})
            for input_name, upstream_id in stage.inputs.items()
        }
        metadata = swanlab_metadata(self.pipeline_dir) or {}
        return {
            "pipeline": self.name,
            "stage": stage,
            "index": index,
            "total": len(self.stages),
            "upstream": upstream,
            "previous": previous,
            "previous_state": self.state["stages"].get(previous.id, {}) if previous else None,
            "log_path": str(log_path),
            "run_dir": str(run_dir),
            "pipeline_dir": str(self.pipeline_dir),
            "swanlab_url": metadata.get("url"),
        }

    def _notify_stage_entry(self, stage: Stage, run_dir: str, log_path: str) -> None:
        if self.on_stage_enter is None:
            return
        try:
            self.on_stage_enter(self._stage_entry_context(stage, run_dir, log_path))
        except Exception as exc:  # noqa: BLE001 - a notification must never stop training
            print(f"[pipeline] stage notification failed: {type(exc).__name__}", flush=True)

    def _recover_orphan_state(self, stage: Stage, state: dict[str, Any]) -> None:
        if state["status"] != "running" or not state["attempts"]:
            return
        attempt = state["attempts"][-1]
        if _pid_is_same_command(attempt.get("pid"), attempt.get("output") or attempt.get("run_dir")):
            raise PipelineError(
                f"Previous process {attempt['pid']} for {stage.id} is still alive; refusing to start a duplicate"
            )
        attempt["ended_at"] = utc_now()
        attempt["error"] = "orchestrator restarted while the subprocess was no longer alive"
        state["status"] = "failed"
        self.save()

    def _new_attempt_paths(self, stage: Stage, number: int) -> tuple[str, str, str]:
        run_dir = self.pipeline_dir / "runs" / stage.id / f"attempt_{number:03d}"
        log_path = self.pipeline_dir / "logs" / f"{stage.id}_attempt_{number:03d}.log"
        if stage.kind == "eval":
            output = self.pipeline_dir / "reports" / f"{stage.id}_attempt_{number:03d}.json"
        elif stage.kind == "pool":
            output = self.pipeline_dir / "artifacts" / f"pool_2c_attempt_{number:03d}.pt"
        elif stage.kind == "export":
            output = self.pipeline_dir / f".stage4_attempt_{number:03d}_{os.getpid()}"
        else:
            output = run_dir
        return str(run_dir), str(log_path), str(output)

    def _record_swanlab(self, attempt: dict[str, Any]) -> None:
        metadata = swanlab_metadata(attempt["run_dir"])
        if metadata:
            attempt["swanlab"] = metadata
            url = metadata.get("url")
            if url:
                print(f"[pipeline] SwanLab: {url}", flush=True)

    def _record_training_checkpoint(self, state: dict[str, Any], checkpoint: str, *, awaiting_eval: bool) -> None:
        state["status"] = "awaiting_evaluation" if awaiting_eval else "completed"
        state["artifacts"] = {"checkpoint": checkpoint}
        self.save()

    def run_stage(
        self,
        stage: Stage,
        *,
        training_target: int | None = None,
        evaluation_checkpoint: str | None = None,
        iteration_budget: int | None = None,
    ) -> None:
        state = self.stage_state(stage.id)
        if state["status"] == "completed":
            print(f"[pipeline] skip completed {stage.id}", flush=True)
            return
        if state["status"] == "gate_failed":
            if self.soft_gates:
                state["status"] = "completed"
                state["soft_gate_continued"] = True
                self.state["status"] = "running"
                self.save()
                print(f"[pipeline] SOFT GATE CONTINUE previously failed {stage.id}", flush=True)
                return
            raise GateFailed(f"{stage.id} previously failed its acceptance gate; not advancing")
        if evaluation_checkpoint and state.get("evaluated_checkpoint") == evaluation_checkpoint:
            return  # An interim verdict was already recorded before an interruption.
        self._recover_orphan_state(stage, state)
        if stage.is_training and state["attempts"]:
            checkpoint = latest_checkpoint(state["attempts"][-1]["run_dir"])
            if checkpoint and remaining_iterations(stage, checkpoint, target=training_target) == 0:
                self._record_training_checkpoint(state, checkpoint, awaiting_eval=training_target is not None)
                return

        attempt_scope = {}
        if training_target is not None:
            attempt_scope["target_iterations"] = training_target
        if evaluation_checkpoint is not None:
            attempt_scope["evaluation_checkpoint"] = evaluation_checkpoint
        used_attempts = sum(
            all(attempt.get(key) == value for key, value in attempt_scope.items()) for attempt in state["attempts"]
        )
        while used_attempts < self.max_attempts:
            used_attempts += 1
            number = len(state["attempts"]) + 1
            run_dir, log_path, output_path = self._new_attempt_paths(stage, number)
            previous = state["attempts"][-1] if state["attempts"] else None
            resume_from = None
            previous_run_dir = previous.get("run_dir") if previous else None
            if stage.is_training and previous:
                resume_from = latest_checkpoint(previous["run_dir"])
                if not resume_from:
                    # A failed resume may have exited before writing its first new checkpoint.
                    prior_checkpoint = previous.get("resume_from")
                    if prior_checkpoint and Path(prior_checkpoint).is_file():
                        resume_from = prior_checkpoint
                if not resume_from and not self.soft_gates:
                    raise PipelineError(
                        f"{stage.id} failed before producing a checkpoint; refusing to restart training from scratch"
                    )
            command = build_stage_command(
                stage,
                artifacts=self.upstream_artifacts(),
                run_dir=run_dir,
                output_path=output_path,
                swanlab=self.swanlab,
                resume_from=resume_from,
                previous_run_dir=previous_run_dir,
                training_target=training_target,
            )
            if stage.kind in ("eval", "pool"):
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            attempt = {
                **attempt_scope,
                "number": number,
                "run_dir": run_dir,
                "log": log_path,
                "output": output_path,
                "command": command,
                "resume_from": resume_from,
                "started_at": utc_now(),
                "pid": None,
                "returncode": None,
            }
            state["attempts"].append(attempt)
            state["status"] = "running"
            self.state["status"] = "running"
            self.save()
            print(f"[pipeline] START {stage.id} attempt={number} try={used_attempts}/{self.max_attempts}", flush=True)
            print(f"[pipeline] log={log_path}", flush=True)
            self._event(stage.id, "started", attempt=float(number), stage_index=float(self.stages.index(stage) + 1))
            if number == 1:
                # Brief once per stage entry, not on retries or resumes of the same stage.
                self._notify_stage_entry(stage, run_dir, log_path)

            env = os.environ.copy()
            source = str(self.repo / "source" / "badmintonlab_game")
            env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env["PYTHONUNBUFFERED"] = "1"

            def on_start(pid: int) -> None:
                attempt["pid"] = pid
                self.save()

            returncode = self.executor(command, cwd=self.repo, log_path=Path(log_path), env=env, on_start=on_start)
            attempt["returncode"] = int(returncode)
            attempt["ended_at"] = utc_now()
            self._record_swanlab(attempt)

            if stage.is_training:
                checkpoint = latest_checkpoint(run_dir)
                if checkpoint:
                    attempt["checkpoint"] = checkpoint
                done = bool(checkpoint and remaining_iterations(stage, checkpoint, target=training_target) == 0)
                if returncode == 0 and not done:
                    attempt["error"] = "process exited successfully before the target iteration"
                elif returncode != 0 and done:
                    attempt["error"] = "nonzero exit after the final checkpoint; retained for independent evaluation"
                if done:
                    self._record_training_checkpoint(state, checkpoint, awaiting_eval=training_target is not None)
                    event = "checkpoint_ready" if training_target is not None else "completed"
                    self._event(stage.id, event, checkpoint_iteration=float(checkpoint_iteration(checkpoint)))
                    return
            elif stage.kind == "eval":
                if returncode == 0 and Path(output_path).is_file():
                    report = load_json(output_path)
                    resolved_report = str(Path(output_path).resolve())
                    state["artifacts"] = {"report": resolved_report}
                    verdict = report.get(stage.gate_key, {})
                    if not isinstance(verdict, dict) or not isinstance(verdict.get("passed"), bool):
                        raise PipelineError(f"Evaluator did not report a verdict for {stage.gate_key}: {output_path}")
                    passed = verdict["passed"]
                    rounds = checkpoint_iteration(evaluation_checkpoint) + 1 if evaluation_checkpoint else None
                    needs_training = (
                        not passed and rounds is not None and iteration_budget is not None and rounds < iteration_budget
                    )
                    criteria_items = [
                        (key, value) for key, value in verdict.items() if key != "passed" and isinstance(value, bool)
                    ]
                    passed_count = sum(1 for _, value in criteria_items if value)
                    total_count = len(criteria_items)
                    best = state.get("best_evaluation")
                    if evaluation_checkpoint is not None and (
                        not isinstance(best, dict) or passed_count >= int(best.get("passed_count", -1))
                    ):
                        state["best_evaluation"] = {
                            "checkpoint": evaluation_checkpoint,
                            "report": resolved_report,
                            "passed_count": passed_count,
                            "total_count": total_count,
                        }
                        best = state["best_evaluation"]

                    soft_continue = (not passed) and (not needs_training) and self.soft_gates
                    state["evaluated_checkpoint"] = evaluation_checkpoint
                    if passed:
                        state["gate_passed"] = True
                        state["soft_gate_continued"] = False
                        if evaluation_checkpoint:
                            state["selected_checkpoint"] = evaluation_checkpoint
                        state["status"] = "completed"
                        self.state["status"] = "running"
                    elif needs_training:
                        state["gate_passed"] = False
                        state["status"] = "needs_training"
                        self.state["status"] = "running"
                    elif soft_continue:
                        failed = [key for key, value in verdict.items() if value is False and key != "passed"]
                        if (
                            isinstance(best, dict)
                            and best.get("checkpoint")
                            and best.get("report")
                            and Path(best["checkpoint"]).is_file()
                            and Path(best["report"]).is_file()
                        ):
                            selected_ckpt = str(best["checkpoint"])
                            selected_report = str(best["report"])
                        else:
                            selected_ckpt = evaluation_checkpoint
                            selected_report = resolved_report
                        state["artifacts"] = {"report": selected_report}
                        if selected_ckpt is not None:
                            state["selected_checkpoint"] = selected_ckpt
                        state["gate_passed"] = False
                        state["soft_gate_continued"] = True
                        state["failed_criteria"] = failed
                        state["status"] = "completed"
                        self.state["status"] = "running"
                    else:
                        state["gate_passed"] = False
                        state["status"] = "gate_failed"
                        self.state["status"] = "gate_failed"
                    self.save()
                    if self.events is not None:
                        if rounds is None:
                            self.events.report(stage.id, report, Path(output_path))
                        else:
                            self.events.report(
                                stage.id, report, Path(output_path), rounds=rounds, iteration_budget=iteration_budget
                            )
                    event_status = (
                        "soft_gate_continue" if soft_continue else ("completed" if passed else state["status"])
                    )
                    self._event(stage.id, event_status, passed=float(passed))
                    if soft_continue:
                        print(
                            f"[pipeline] SOFT GATE CONTINUE {stage.id}: failed={','.join(failed) or 'unknown'} "
                            f"selected_ckpt={state.get('selected_checkpoint', '-')} report={state['artifacts']['report']}",
                            flush=True,
                        )
                        return
                    if state["status"] == "gate_failed":
                        failed = [key for key, value in verdict.items() if value is False]
                        raise GateFailed(f"{stage.id} acceptance failed: {', '.join(failed)}; report={output_path}")
                    return
                attempt["error"] = "evaluator failed or did not write a report"
            elif stage.kind == "pool":
                if returncode == 0 and Path(output_path).is_file() and Path(output_path).stat().st_size > 0:
                    state["status"] = "completed"
                    state["artifacts"] = {"pool": str(Path(output_path).resolve())}
                    self.save()
                    self._event(stage.id, "completed")
                    return
                attempt["error"] = "pool collection failed or wrote no output"
            elif stage.kind == "export":
                metadata_path = Path(output_path) / "export_metadata.json"
                if returncode == 0 and metadata_path.is_file():
                    metadata = load_json(metadata_path)
                    if not metadata.get("numeric_check", {}).get("passed", False):
                        raise PipelineError(f"Exporter did not pass numeric checks: {metadata_path}")
                    final_dir = self.pipeline_dir / "stage4"
                    if final_dir.exists():
                        raise PipelineError(f"Refusing to overwrite existing export: {final_dir}")
                    os.replace(output_path, final_dir)
                    state["status"] = "completed"
                    state["artifacts"] = {
                        "export_dir": str(final_dir),
                        "model": str(final_dir / "stage4.pt"),
                        "metadata": str(final_dir / "export_metadata.json"),
                    }
                    self.save()
                    if self.events is not None:
                        self.events.artifact(stage.id, final_dir / "export_metadata.json")
                    self._event(stage.id, "completed")
                    return
                attempt["error"] = "export failed or did not write metadata"

            state["status"] = "failed"
            self.state["status"] = "failed"
            self.save()
            self._event(stage.id, "failed", returncode=float(returncode))
            print(f"[pipeline] FAIL {stage.id} rc={returncode}; see {log_path}", flush=True)

        raise PipelineError(f"{stage.id} exhausted {self.max_attempts} attempts; checkpoint lineage is preserved")

    def run(self, stop_after: str | None = None) -> None:
        """Run every stage in order; with ``stop_after``, return once that stage has completed."""
        if stop_after is not None and stop_after not in {stage.id for stage in self.stages}:
            raise PipelineError(f"Unknown stop_after stage {stop_after!r}")
        gates = {
            stage.inputs.get("checkpoint", stage.inputs.get("high_level")): stage
            for stage in self.stages
            if stage.kind == "eval"
        }
        for stage in self.stages:
            if stage.eval_every and stage.id in gates:
                self._train_until_pass(stage, gates[stage.id])
            else:
                self.run_stage(stage)
            if stage.id == stop_after:
                self.state["status"] = "stopped"
                self.save()
                print(f"[pipeline] STOPPED after {stop_after} (requested)", flush=True)
                return
        self.state["status"] = "completed"
        self.save()
        print(f"[pipeline] COMPLETE export={self.pipeline_dir / 'stage4'}", flush=True)

    def _train_until_pass(self, stage: Stage, gate: Stage) -> None:
        state = self.stage_state(stage.id)
        if state["status"] == "completed":
            return  # Existing completed training runs still use their scheduled final evaluation.
        if not stage.eval_every or not stage.iterations:
            raise PipelineError(f"{stage.id} needs a positive evaluation interval and training budget")
        target = min(stage.eval_every, stage.iterations)
        gate_state = self.stage_state(gate.id)
        while True:
            if state["status"] != "awaiting_evaluation":
                last_target = state["attempts"][-1].get("target_iterations") if state["attempts"] else None
                self.run_stage(stage, training_target=last_target or target)
            checkpoint = state["artifacts"]["checkpoint"]
            self.run_stage(gate, evaluation_checkpoint=checkpoint, iteration_budget=stage.iterations)
            if gate_state["status"] == "completed":
                selected = gate_state.get("selected_checkpoint")
                if selected and Path(selected).is_file():
                    checkpoint = selected
                self._record_training_checkpoint(state, checkpoint, awaiting_eval=False)
                self._event(stage.id, "completed", checkpoint_iteration=float(checkpoint_iteration(checkpoint)))
                return
            trained = checkpoint_iteration(checkpoint) + 1
            target = min((trained // stage.eval_every + 1) * stage.eval_every, stage.iterations)
            self.run_stage(stage, training_target=target)
