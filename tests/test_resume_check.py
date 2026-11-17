"""Resume refusals (doc/22 R8). Plain files only: no simulator, no GPU."""

import json

import pytest
from resume_check import check_resume

LAYOUT = {
    "full_dim": 103,
    "columns": list(range(103)),
    "kept_terms": [
        {"name": "own", "start": 0, "dim": 83},
        {"name": "racket", "start": 83, "dim": 9},
        {"name": "command", "start": 92, "dim": 11},
    ],
    "command_mode": "impulse",
    "reward_design": "legacy",
    "task_variant": "complete200",
    "aux_episode_steps": [200, 200],
    "privileged_dim": 6,
    "critic_dim": 109,
    "critic_semantics": "ball position and world velocity in heading frame",
}
AGENT = (
    "policy:\n  actor_hidden_dims: [512, 256, 128]\n  activation: elu\nalgorithm:\n  learning_rate: 0.001\nseed: 1\n"
)
ENV = "command_mode: impulse\nscene:\n  num_envs: 4096\n"
PLANNER = "def plan():\n    return (1, 2, 3)\n"


def write_run(root, name, layout=LAYOUT, agent=AGENT, env=ENV, planner=PLANNER):
    params = root / name / "params"
    params.mkdir(parents=True)
    if layout is not None:
        (params / "obs_layout.json").write_text(json.dumps(layout))
    (params / "agent.yaml").write_text(agent)
    (params / "env.yaml").write_text(env)
    if planner is not None:
        (params / "command_player_cfg.py").write_text(planner)
    return str(root / name)


def resume(tmp_path, saved=None, new=None, allow=False, layout=LAYOUT, allow_task_change=False):
    parent = write_run(tmp_path, "parent", **(saved or {}))
    here = write_run(tmp_path, "here", **(new or {}))
    return check_resume(parent, here, layout, allow, allow_task_variant_change=allow_task_change)


def test_identical_run_resumes_silently(tmp_path):
    assert resume(tmp_path) == []


def test_swapped_terms_with_same_dimension_are_refused(tmp_path):
    """Same 103 columns, same mode, but the command and racket blocks trade places."""
    swapped = dict(LAYOUT, kept_terms=[LAYOUT["kept_terms"][0], LAYOUT["kept_terms"][2], LAYOUT["kept_terms"][1]])
    with pytest.raises(RuntimeError, match="kept_terms"):
        resume(tmp_path, saved={"layout": swapped})


def test_reordered_command_inside_the_planner_is_refused(tmp_path):
    """The planner file decides what the 11 command columns hold; here two of them trade places."""
    with pytest.raises(RuntimeError, match="command_player_cfg.py"):
        resume(tmp_path, new={"planner": "def plan():\n    return (1, 3, 2)\n"})


def test_planner_change_is_allowed_when_asked_for(tmp_path):
    notes = resume(tmp_path, new={"planner": "def plan():\n    return (1, 3, 2)\n"}, allow=True)
    assert any("--allow_command_change" in note for note in notes)


@pytest.mark.parametrize(
    "key,value",
    [
        ("full_dim", 120),
        ("command_mode", "racket"),
        ("reward_design", "r32_v1"),
        ("task_variant", "legacy"),
        ("aux_episode_steps", [150, 150]),
        ("columns", list(range(102))),
        ("privileged_dim", 0),
        ("critic_dim", 103),
        ("critic_semantics", "wrong suffix"),
    ],
)
def test_other_observation_changes_are_refused(tmp_path, key, value):
    with pytest.raises(RuntimeError, match=key):
        resume(tmp_path, saved={"layout": dict(LAYOUT, **{key: value})})


def test_actor_migration_explicitly_allows_task_variant_metadata_changes(tmp_path):
    saved = dict(LAYOUT, task_variant="legacy", aux_episode_steps=[150, 150])
    notes = resume(tmp_path, saved={"layout": saved}, allow_task_change=True)
    assert sum(note.startswith("[MIGRATION]") for note in notes) == 2


def test_actor_migration_explicitly_allows_reward_design_change(tmp_path):
    saved = dict(LAYOUT, reward_design="legacy", task_variant="movement300")
    notes = resume(
        tmp_path,
        saved={"layout": saved},
        new={"layout": dict(LAYOUT, reward_design="r32_v1", task_variant="r32_move300")},
        layout=dict(LAYOUT, reward_design="r32_v1", task_variant="r32_move300"),
        allow_task_change=True,
    )
    assert any("reward_design" in note and note.startswith("[MIGRATION]") for note in notes)
    assert any("task_variant" in note and note.startswith("[MIGRATION]") for note in notes)


def test_actor_migration_task_exception_does_not_allow_changed_command_semantics(tmp_path):
    saved = dict(LAYOUT, task_variant="legacy", aux_episode_steps=[150, 150])
    with pytest.raises(RuntimeError, match="command_player_cfg.py"):
        resume(
            tmp_path,
            saved={"layout": saved},
            new={"planner": "def plan():\n    return (1, 3, 2)\n"},
            allow_task_change=True,
        )


def test_network_change_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="actor_hidden_dims"):
        resume(tmp_path, new={"agent": AGENT.replace("[512, 256, 128]", "[256, 256]")})


def test_hyperparameter_change_is_printed_not_refused(tmp_path, capsys):
    notes = resume(tmp_path, new={"agent": AGENT.replace("0.001", "0.0005").replace("seed: 1", "seed: 2")})
    assert len(notes) == 1 and "learning_rate" in notes[0]
    assert "learning_rate" in capsys.readouterr().out


def test_missing_records_warn(tmp_path):
    notes = resume(tmp_path, saved={"layout": None, "planner": None})
    assert sum(note.startswith("[WARN]") for note in notes) == 2
