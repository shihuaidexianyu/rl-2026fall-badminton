from types import SimpleNamespace

import torch
from badmintonlab_game.be2e.stage2_feed_plan import Stage2FeedPlan


def test_arc_pairs_share_feeds_targets_and_recovery_across_random_history():
    cfg = SimpleNamespace(
        target_x_2b=(0.8, 6.2),
        target_y_2b=2.3,
        arc_range_2b=(-1.0, 1.0),
        receive_flight_s_2b=(1.2, 1.55),
        receive_height_2b=(0.6, 1.5),
        receive_target_bounds=(-6.2, -0.6, -2.35, 2.35),
        receive_max_req_speed=2.6,
        receive_min_time_margin=0.35,
        high_intercept_prob=0.0,
        high_intercept_height=(1.65, 1.95),
        rally_recover_s=(0.4, 1.0),
    )

    def make_plan():
        plan = Stage2FeedPlan(5, "cpu", seed=19, paired=True)
        plan.initial_xy = torch.tensor([[-3.7, -0.1], [-3.0, 0.5], [-2.0, 0.0], [-4.0, 0.0], [-3.1, 0.3]])[plan.rows]
        plan.build(cfg, shots=3, receive=True, receive_dist=2.5)
        return plan

    first = make_plan()
    torch.rand(127)
    second = make_plan()
    for name in ("initial_xy", "target", "start", "velocity", "recovery"):
        values = getattr(first, name)
        assert torch.equal(values, getattr(second, name))
        assert torch.equal(values[:2], values[2:4])
    assert torch.equal(first.arc[:2], -first.arc[2:4])
    assert not torch.equal(first.start[:, 0], first.start[:, 1])
