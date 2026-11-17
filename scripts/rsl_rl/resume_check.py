"""Compare a resumed run's configuration with the checkpoint's. Plain Python: no simulator, no torch.

A checkpoint only means something under the observation it was trained on. Dimension, column list, the order of the
observation terms and the command mode are in ``params/obs_layout.json``; what each column *means* is decided by ``command_player_cfg.py``, so a run saves a
copy of that file and a resume that finds it changed is refused unless the change is asked for.
"""

from __future__ import annotations

import json
import os

import yaml

# Fields that differ between any two runs without changing what the policy was trained on.
NOISE = (
    "seed",
    "log_dir",
    "device",
    "num_envs",
    "run_name",
    "resume",
    "load_run",
    "load_checkpoint",
    "max_iterations",
)

# Policy settings that decide whether the saved weights fit the network at all.
NETWORK = (
    "actor_hidden_dims",
    "critic_hidden_dims",
    "activation",
    "actor_obs_normalization",
    "critic_obs_normalization",
)


class _TolerantLoader(yaml.SafeLoader):
    """Reads Isaac Lab's dumps, whose tuples and classes carry ``!!python`` tags, as plain lists and dicts."""


def _any_python(loader, suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


_TolerantLoader.add_multi_constructor("tag:yaml.org,2002:python/", _any_python)


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _flatten(item, f"{prefix}{key}.")
    else:
        yield prefix.rstrip("."), value


def load_params(path):
    with open(path) as handle:
        return dict(_flatten(yaml.load(handle, Loader=_TolerantLoader)))


def check_resume(parent_dir, log_dir, layout, allow_command_change=False, allow_task_variant_change=False):
    """Raise ``RuntimeError`` if the checkpoint in ``parent_dir`` does not fit the run in ``log_dir``.

    Refused: another observation size, column list, term order or command mode; another network; another
    ``command_player_cfg.py`` (unless ``allow_command_change``). Every other configuration change is printed.
    Actor-only migration may explicitly change task variant/episode length; full resume may not use that exception.
    Returns the printed lines.
    """
    notes = []
    parent = os.path.join(parent_dir, "params")
    here = os.path.join(log_dir, "params")
    if not os.path.isfile(os.path.join(parent, "obs_layout.json")):
        notes.append(f"[WARN] {parent} has no obs_layout.json: nothing to compare the resumed configuration with.")
    else:
        with open(os.path.join(parent, "obs_layout.json")) as handle:
            saved = json.load(handle)
        for key in (
            "full_dim",
            "columns",
            "kept_terms",
            "command_mode",
            "reward_design",
            "task_variant",
            "aux_episode_steps",
            "privileged_dim",
            "critic_dim",
            "critic_semantics",
        ):
            if key in saved and saved[key] != layout.get(key):
                if allow_task_variant_change and key in ("reward_design", "task_variant", "aux_episode_steps"):
                    notes.append(f"[MIGRATION] actor-only task change {key}: {saved[key]!r} -> {layout.get(key)!r}")
                    continue
                raise RuntimeError(
                    f"The checkpoint was trained with {key}={saved.get(key)!r}, this run has {layout.get(key)!r}. "
                    "The weights would load but mean something else; start a new run instead."
                )
        for name in ("agent.yaml", "env.yaml"):
            old, new = load_params(os.path.join(parent, name)), load_params(os.path.join(here, name))
            changed = {
                key: (old.get(key), new.get(key))
                for key in sorted(old.keys() | new.keys())
                if old.get(key) != new.get(key) and key.split(".")[-1] not in NOISE
            }
            architecture = [key for key in changed if key.startswith("policy.") and key.split(".")[-1] in NETWORK]
            if architecture:
                raise RuntimeError(f"Network configuration differs from the checkpoint's: {architecture}")
            notes += [f"[RESUME] {name} {key}: {before!r} -> {after!r}" for key, (before, after) in changed.items()]

    old_cfg, new_cfg = os.path.join(parent, "command_player_cfg.py"), os.path.join(here, "command_player_cfg.py")
    if not os.path.isfile(old_cfg):
        notes.append(f"[WARN] {parent} has no command_player_cfg.py: cannot tell whether the command changed.")
    else:
        with open(old_cfg) as old, open(new_cfg) as new:
            differs = old.read() != new.read()
        if differs and not allow_command_change:
            raise RuntimeError(
                "command_player_cfg.py differs from the copy the checkpoint was trained with, and the command "
                "decides what every observation column means (planner, ordering, scaling). Start a new run, "
                "or pass --allow_command_change if the change is intended."
            )
        if differs:
            notes.append("[RESUME] command_player_cfg.py differs from the checkpoint's (--allow_command_change).")
    for note in notes:
        print(note)
    return notes
