"""The ① 关键指标 dashboard section only carries the decisive chart for each stage."""

from __future__ import annotations

from badmintonlab_game.be2e.swanlab_metrics import KEY_GROUP, key_metrics, training_metrics


def test_group_keeps_only_the_decisive_numbers_in_display_units():
    metrics = key_metrics(
        {
            "Loco/track_kernel": 0.51,
            "Loco/right_arm_ready_rms": 0.24,
            "Episode_Termination/fall": 0.005,
            "Loco/some_noise": 9.0,
        }
    )
    assert metrics == {
        f"{KEY_GROUP}/移动跟踪 (0-1)": 0.51,
        f"{KEY_GROUP}/右臂架拍误差 (弧度)": 0.24,
        f"{KEY_GROUP}/跌倒率 (%)": 0.5,
    }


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
    assert "表现/移动速度 (米每秒)" not in metrics  # already a ① chart: no second copy


def test_stage2a_dashboard_shows_strokes_and_hides_flat_curriculum_charts():
    raw = {
        "Hit/contact_rate": 0.07,
        "Hit/legal_return_rate": 0.01,
        "Hit/required_fh_legal_rate": 0.0,
        "Hit/required_bh_legal_rate": 0.02,
        "Hit/wrong_face_rate": 0.4,
        "Hit/serve_high_fault": 0.0,
        "Episode_Termination/fall": 0.004,
        "Progress/iterations_completed": 78,
        "Stroke/struck_fh_frac": 0.1,
        "Stroke/req_fh_match_rate": 0.15,
        "Stroke/req_bh_match_rate": 0.04,
        "Stroke/fh_aim_ok_rate": 0.0,
        "Stroke/fh_elev_deg": -39.0,
        "Stroke/bh_net_cross_rate": 0.03,
        "Stroke/bh_normal_err_deg": 35.0,
        "Hit2ABCurriculum/current_level_fraction/L0": 1.0,
        **{f"Hit2ABCurriculum/current_level_fraction/L{i}": 0.0 for i in range(1, 9)},
        **{f"Hit2ABCurriculum/active_level_fraction/L{i}": 0.0 for i in range(0, 9)},
        "Hit2ABCurriculum/L0_promoted_count": 0,
        "Hit2ABCurriculum/L0_fallback_count": 0,
        "Hit2ABCurriculum/replay_fraction": 0.0,
    }
    metrics = training_metrics(raw)
    assert metrics[f"{KEY_GROUP}/正手球合法回球率 (%)"] == 0.0
    assert metrics[f"{KEY_GROUP}/反手球合法回球率 (%)"] == 2.0
    assert metrics["正反手/用错拍面 (%)"] == 40.0 and metrics["正反手/正手拍面仰角 (度)"] == -39.0
    assert metrics["要求正手/正手拍面命中率 (%)"] == 15.0
    assert metrics["要求反手/反手拍面命中率 (%)"] == 4.0
    assert metrics["正反手/反手拍面偏离目标法线 (度)"] == 35.0
    assert not any(key.startswith("表现/") for key in metrics)  # every 表现 number is already in ①
    assert "训练/已完成轮数" not in metrics
    courses = {key: value for key, value in metrics.items() if key.startswith("课程/")}
    assert courses == {"课程/平均档位": 0.0, "课程/已过起始档 (%)": 0.0}

    moving = {
        **raw,
        "Hit2ABCurriculum/current_level_fraction/L0": 0.75,
        "Hit2ABCurriculum/current_level_fraction/L2": 0.25,
        "Hit2ABCurriculum/L0_promoted_count": 3,
        "Hit2ABCurriculum/replay_fraction": 0.1,
    }
    courses = {key: value for key, value in training_metrics(moving).items() if key.startswith("课程/")}
    assert courses == {
        "课程/平均档位": 0.5,
        "课程/已过起始档 (%)": 25.0,
        "课程/本轮升档数": 3.0,
        "课程/本轮回退数": 0.0,
        "课程/回练占比 (%)": 10.0,
    }
