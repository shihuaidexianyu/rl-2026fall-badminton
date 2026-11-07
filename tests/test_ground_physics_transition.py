"""物理切换的真实时序、谱系证据与不扩张预算回归。"""

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/rsl_rl"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = load("ground_persistent_gate")
sys.modules.setdefault("ground_persistent_gate", gate)
transition = load("ground_command_physics_transition")
run = load("ground_command_run")


def test_physics_signature_rejects_mismatched_control_or_unscaled_actuator_delay():
    env = SimpleNamespace(sim=SimpleNamespace(get_physics_dt=lambda: .001),
                          step_dt=.02, cfg=SimpleNamespace(decimation=20),
                          robot=SimpleNamespace(actuators={name: SimpleNamespace(cfg=SimpleNamespace(min_delay=10, max_delay=40))
                              for name in ("arms", "waist", "legs", "feet", "head")}))
    assert run.physics_signature(env)["actuator_delay_s"] == [.01, .04]
    env.step_dt = .004
    with pytest.raises(RuntimeError, match="50Hz"):
        run.physics_signature(env)
    env.step_dt = .02
    env.robot.actuators["legs"].cfg.max_delay = 8
    with pytest.raises(RuntimeError, match="10–40ms"):
        run.physics_signature(env)
    env.robot.actuators["legs"].cfg.max_delay = 40
    env.sim.get_physics_dt = lambda: .005
    with pytest.raises(RuntimeError, match="1ms"):
        run.physics_signature(env)


def evidence():
    previous = {"scope": "scratch_persistent_S0_S1_only", "lineage": "random_initialization_no_legacy_weights",
                "initial_checkpoint": None, "policy_interface": "persistent_hold_203_v1",
                "max_new_environment_steps": gate.MAX_STEPS, "wall_seconds_cap": 36 * 3600,
                "lesson_index": 0, "lesson_counts": [1] + [0] * 7, "completed_blocks": 0,
                "results": [], "environment_steps_this_queue": gate.SMOKE_STEPS,
                "source_sha256": {"old": "hash"}, "active_run": "formal_first_block", "prior_steps_separate": {}}
    completion = {"state": "completed", "resume_source": None, "lineage_origin": "random_initialization",
                  "policy_interface": "persistent_hold_203_v1", "run_name": "formal_first_block",
                  "source_sha256": {"old": "hash"}, "environment_steps_this_process": gate.STEPS,
                  "completed_updates_this_process": gate.UPDATES, "checkpoint": "/formal/model_249.pt"}
    command = {"expected_steps": gate.STEPS, "resume_source": None}
    return previous, completion, command


def test_transition_inherits_first_block_without_double_count_or_curriculum_reset():
    previous, completion, command = evidence()
    state = transition.continuation_state(previous, completion, command)
    assert state["completed_blocks"] == 1 and state["lesson_counts"][0] == 1
    assert state["environment_steps_this_queue"] == gate.STEPS + gate.SMOKE_STEPS
    assert state["initial_checkpoint"] == completion["checkpoint"]
    # 原协调器已经记账时，迁移不得再次相加首块样本。
    previous["environment_steps_this_queue"] += gate.STEPS
    previous["completed_blocks"] = 1
    assert transition.continuation_state(previous, completion, command) == state


@pytest.mark.parametrize("field,value", [("state", "checkpoint"), ("completed_updates_this_process", 200),
    ("environment_steps_this_process", gate.SMOKE_STEPS), ("resume_source", "/smoke.pt"),
    ("source_sha256", {"new": "hash"}), ("run_name", "smoke")])
def test_transition_rejects_partial_or_other_lineage(field, value):
    previous, completion, command = evidence()
    completion = copy.deepcopy(completion)
    completion[field] = value
    with pytest.raises(RuntimeError):
        transition.continuation_state(previous, completion, command)


def test_added_preflight_does_not_expand_original_training_budget():
    used = gate.STEPS + 2 * gate.SMOKE_STEPS
    updates = []
    for _ in range(23):
        count = transition.budgeted_updates(used)
        updates.append(count)
        used += count * 32768 * 24
    assert updates == [250] * 22 + [249]
    assert used <= gate.MAX_STEPS < used + 32768 * 24
    assert transition.budgeted_updates(used) == 0
