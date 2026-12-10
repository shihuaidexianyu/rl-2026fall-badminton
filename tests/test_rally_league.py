import pytest

from scripts.be2e_v3 import rally_league as league


def result(a, b, wins, losses, draws=0):
    return {"challenger": a, "opponent": b, "wins": wins, "losses": losses, "draws": draws}


def test_round_robin_champion_depends_on_all_opponents():
    matches = [result("B", "A", 40, 24), result("C", "A", 34, 30), result("C", "B", 20, 44)]
    order, board = league.standings(["A", "B", "C"], matches, "A")
    assert order[0] == "B"
    assert board["B"]["wins"] == 84 and board["B"]["games"] == 128
    with pytest.raises(ValueError, match="complete round robin"):
        league.standings(order, matches[:-1], "B")
    with pytest.raises(ValueError, match="Duplicate"):
        league.standings(order, matches + matches[:1], "B")


def test_ties_keep_incumbent_and_timeout_splits_point():
    order, board = league.standings(["A", "B"], [result("A", "B", 30, 30, 4)], "B")
    assert order == ["B", "A"]
    assert board["A"]["score"] == board["B"]["score"] == 0.5


def test_swapped_legs_use_challenger_side_and_check_poses(monkeypatch, tmp_path):
    from collections import Counter

    for name in ("leg0", "leg1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "all_summaries.json").touch()
    legs = [(Counter({0: 18, 1: 14}), [0, 1]), (Counter({0: 13, 1: 18, -1: 1}), [0, 1])]
    monkeypatch.setattr(league, "leg_result", lambda path, policies, seed: legs[int(path.name[-1])])
    players = [{"policy": p, "policy_sha256": p} for p in ("a", "b")]
    monkeypatch.setattr(league, "digest", lambda path: "test-cfg")
    m = league.qualify(tmp_path, *players, 5711)
    assert (m["wins"], m["losses"], m["draws"]) == (36, 27, 1)
    legs[1] = (legs[1][0], [1, 2])
    with pytest.raises(ValueError, match="Unpaired"):
        league.qualify(tmp_path, *players, 5711)
