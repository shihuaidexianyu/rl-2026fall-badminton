"""The ① 关键指标 dashboard section only carries the decisive chart for each stage."""

from __future__ import annotations

from badmintonlab_game.be2e.swanlab_metrics import KEY_GROUP, key_metrics, training_metrics


def test_group_keeps_only_the_decisive_numbers_in_display_units():
    metrics = key_metrics(
        {
            "Loco/track_kernel": 0.51,
            "Episode_Termination/fall": 0.005,
            "Loco/some_noise": 9.0,
        }
    )
    assert metrics == {f"{KEY_GROUP}/移动跟踪 (0-1)": 0.51, f"{KEY_GROUP}/跌倒率 (%)": 0.5}


def test_each_stage_family_picks_its_own_charts():
    loco = set(key_metrics({"Loco/track_kernel": 0.5}))
    hit = set(key_metrics({"Hit/contact_rate": 0.8}))
    selfplay = set(key_metrics({"PFSP/win_vs_base": 0.9}))
    assert loco == {f"{KEY_GROUP}/移动跟踪 (0-1)"}
    assert hit == {f"{KEY_GROUP}/触球率 (%)"}
    assert selfplay == {f"{KEY_GROUP}/对基线胜率 (%)"}


def test_shared_names_join_stages_into_one_line():
    """跌倒率 and the iteration count stay one chart across Stage 1 and Stage 2."""
    loco = key_metrics({"Loco/track_kernel": 0.5, "Episode_Termination/fall": 0.01})
    hit = key_metrics({"Hit/contact_rate": 0.8, "Episode_Termination/fall": 0.02})
    assert set(loco) & set(hit) == {f"{KEY_GROUP}/跌倒率 (%)"}


def test_curriculum_namespaces_do_not_leak_into_the_group():
    assert key_metrics({"Hit2ABCurriculum/L0_frontier_receive_pass": 0.5}) == {}
    assert key_metrics({"Episode_Reward/foo": 1.0}) == {}


def test_group_leads_the_compact_view_and_leaves_the_full_view_alone():
    metrics = training_metrics({"Loco/track_kernel": 0.51, "Diag/move_speed_mps": 0.65})
    assert list(metrics)[:2] == [f"{KEY_GROUP}/移动跟踪 (0-1)", f"{KEY_GROUP}/移动速度 (米每秒)"]
    assert metrics["表现/移动速度 (米每秒)"] == 0.65
