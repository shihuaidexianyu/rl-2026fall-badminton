"""CPU-only static fast-path guard tests for doc/36; no simulator or GPU benchmark.

Isaac Lab's full modules require SimulationApp initialization. These tests compile
only the relevant production AST nodes, so they exercise the exact hook/guard
source without creating a simulator or weakening the later Isaac equivalence test.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1] / "code" / "command_env.py"
TREE = ast.parse(SOURCE.read_text(), filename=str(SOURCE))


def _class_node(name):
    return next(node for node in TREE.body if isinstance(node, ast.ClassDef) and node.name == name)


class _Base:
    def __init__(self):
        self.base_calls = []

    def _detect_landing(self):
        self.base_calls.append("landing")
        return "original-landing"


def _probe_class():
    production = _class_node("CommandTrainEnv")
    methods = {node.name: node for node in production.body if isinstance(node, ast.FunctionDef)}
    # Execute only the fast-path flag and rejection guard, not the simulator
    # constructor that follows them in the production __init__.
    init = ast.FunctionDef(
        name="__init__",
        args=methods["__init__"].args,
        body=methods["__init__"].body[:2],
        decorator_list=[],
        returns=None,
        type_comment=None,
    )
    probe = ast.ClassDef(
        name="CommandTrainEnvProbe",
        bases=[ast.Name(id="_Base", ctx=ast.Load())],
        keywords=[],
        body=[init, methods["_apply_shuttle_forces"], methods["_detect_landing"], methods["_update_hits"]],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[probe], type_ignores=[]))
    namespace = {"torch": torch, "_Base": _Base}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace["CommandTrainEnvProbe"]


CommandTrainEnvProbe = _probe_class()


def _env(fast_path):
    env = object.__new__(CommandTrainEnvProbe)
    env._a_move_fast_path = fast_path
    return env


def test_fast_path_is_an_explicit_opt_in_and_rejects_other_stages():
    cfg = _class_node("CommandTrainEnvCfg")
    field = next(
        node
        for node in cfg.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "a_move_fast_path"
    )
    assert ast.literal_eval(field.value) is False
    with pytest.raises(ValueError, match="explicit stage=a_move"):
        CommandTrainEnvProbe(SimpleNamespace(stage="a_move_swing", a_move_fast_path=True))
    accepted = CommandTrainEnvProbe(SimpleNamespace(stage="a_move", a_move_fast_path=True))
    assert accepted._a_move_fast_path is True


def test_fast_path_static_skips_require_no_shuttle_or_command_state():
    env = _env(True)
    # Each method must return before touching tensors, command clocks or nonzero().
    assert env._apply_shuttle_forces() is None
    assert env._detect_landing() is None
    assert env._update_hits() is None


def test_non_fast_hit_path_retains_the_due_nonzero_probe(monkeypatch):
    env = _env(False)
    env.command = SimpleNamespace(
        _step=torch.zeros(2, dtype=torch.long), deadline=torch.ones(2), clock=torch.zeros(2)
    )
    env._sim_step_counter = 0
    env.physics_dt = 0.001
    env.episode_active = torch.zeros(2, dtype=torch.bool)
    env.completion_paid = torch.zeros(2, dtype=torch.bool)
    calls = []
    original = torch.Tensor.nonzero

    def checked_nonzero(tensor, *args, **kwargs):
        calls.append(tensor.clone())
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "nonzero", checked_nonzero)
    assert env._update_hits() is None
    assert len(calls) == 1
    assert calls[0].dtype == torch.bool
    assert calls[0].shape == (2,)


def test_landing_delegates_to_the_original_implementation_when_not_fast():
    normal = _env(False)
    fast = _env(True)
    normal.base_calls = []
    fast.base_calls = []
    assert normal._detect_landing() == "original-landing"
    assert normal.base_calls == ["landing"]
    assert fast._detect_landing() is None
    assert fast.base_calls == []


def test_original_zero_wrench_path_is_unchanged_when_not_fast():
    env = _env(False)
    env.num_envs = 2
    env.device = "cpu"
    composer = Mock()
    env._shuttle = SimpleNamespace(permanent_wrench_composer=composer)
    env._apply_shuttle_forces()
    composer.set_forces_and_torques.assert_called_once()
    kwargs = composer.set_forces_and_torques.call_args.kwargs
    assert torch.equal(kwargs["forces"], torch.zeros(2, 1, 3))
    assert torch.equal(kwargs["torques"], torch.zeros(2, 1, 3))
    assert kwargs["is_global"] is False
