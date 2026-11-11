"""Persisted environment/agent defaults must survive short CLI continuations."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

SPEC = importlib.util.spec_from_file_location("pipeline_checkpoint_config", Path(__file__).resolve().parents[1] / "code/checkpoint.py")
CHECKPOINT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKPOINT)


def test_saved_configs_read_isaac_tuples_slices_and_nondefault_training_settings(tmp_path):
    checkpoint = tmp_path / "model_10.pt"
    checkpoint.touch()
    params = tmp_path / "params"
    params.mkdir()
    env = {"lesson": 5, "contact_warmup": True, "contact_warmup_level": .5,
           "incoming_velocity_min": (-4., -1., -1.), "selection": slice(None)}
    agent = {"num_steps_per_env": 48, "algorithm": {"gamma": .99, "num_mini_batches": 4}}
    (params / "env.yaml").write_text(yaml.dump(env))
    (params / "agent.yaml").write_text(yaml.dump(agent))
    actual_env, actual_agent = CHECKPOINT.saved_configs(checkpoint)
    assert actual_env == env and actual_agent == agent


def test_missing_checkpoint_or_parameters_fail_instead_of_using_defaults(tmp_path):
    path = tmp_path / "model.pt"
    with pytest.raises(FileNotFoundError, match="存档不存在"):
        CHECKPOINT.saved_configs(path)
    path.touch()
    with pytest.raises(FileNotFoundError, match="缺少续训/回放配置"):
        CHECKPOINT.saved_configs(path)


def test_saved_config_loader_rejects_arbitrary_python_constructors(tmp_path):
    path = tmp_path / "model.pt"
    path.touch()
    params = tmp_path / "params"
    params.mkdir()
    (params / "env.yaml").write_text("!!python/object/apply:builtins.eval ['1+1']")
    with pytest.raises(yaml.constructor.ConstructorError):
        CHECKPOINT.saved_configs(path)


def test_optional_runtime_leaves_are_initialized_without_losing_config_objects():
    nested = SimpleNamespace(env_spacing=None, unused=None)
    cfg = SimpleNamespace(seed=None, terrain=nested, attrs={"optional": None})
    CHECKPOINT.initialize_optional_fields(cfg, {"seed": 42, "terrain": {"env_spacing": 15.},
                                               "attrs": {"optional": [1, 2]}})
    assert cfg.seed == 42 and cfg.terrain is nested and nested.env_spacing == 15.
    assert cfg.attrs["optional"] == [1, 2] and nested.unused is None
