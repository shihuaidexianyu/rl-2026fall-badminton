"""Stage 2 receive curriculum gate (pure python, no Isaac Sim required)."""

import pytest
from badmintonlab_game.skill import receive_gate as G

S1B_PASS = {"acceptance": {"passed": True}}
S1B_FAIL = {"acceptance": {"passed": False}}


def receive(level, rate, full=True):
    return {"level": level, "legal_return_rate": rate, "full_sample": full}


def test_level_order():
    assert [G.next_level(x) for x in G.LEVELS] == ["2b", "2c", None]
    with pytest.raises(ValueError):
        G.next_level("3a")


def test_promotes_only_when_every_check_passes():
    ok = G.promotion_decision("2a", S1B_PASS, {"legal_contact_rate": 0.95}, 0.996, receive("2a", 0.7))
    assert ok["promote"] and ok["next_level"] == "2b" and not ok["curriculum_done"]
    s1b_fail = G.promotion_decision("2a", S1B_FAIL, {"legal_contact_rate": 0.99}, 0.996, receive("2a", 0.9))
    assert not s1b_fail["promote"] and s1b_fail["next_level"] == "2a"
    serve_drop = G.promotion_decision("2b", S1B_PASS, {"legal_contact_rate": 0.93}, 0.996, receive("2b", 0.9))
    assert not serve_drop["promote"] and not serve_drop["checks"]["serve_legal_drop_ok"]
    low_return = G.promotion_decision("2b", S1B_PASS, {"legal_contact_rate": 0.99}, 0.996, receive("2b", 0.5))
    assert not low_return["promote"] and not low_return["checks"]["receive_return_ok"]


def test_exactly_five_points_is_allowed_and_2c_finishes():
    done = G.promotion_decision("2c", S1B_PASS, {"legal_contact_rate": 0.946}, 0.996, receive("2c", 0.6))
    assert done["promote"] and done["next_level"] is None and done["curriculum_done"]


def test_rejects_mismatched_or_filtered_receive_report():
    with pytest.raises(ValueError):
        G.promotion_decision("2b", S1B_PASS, {"legal_contact_rate": 0.99}, 0.996, receive("2a", 0.9))
    with pytest.raises(ValueError):
        G.promotion_decision("2a", S1B_PASS, {"legal_contact_rate": 0.99}, 0.996, receive("2a", 0.9, full=False))
