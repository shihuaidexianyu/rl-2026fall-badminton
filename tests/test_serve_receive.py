import torch
from badmintonlab_game.skill.serve_receive import PoolSpec, planned_shots


def test_joint_pool_counts_raw_requests_and_preserves_serve_rules():
    release = torch.tensor([-2.55, 0.0, 2.2])
    stance = release[:2] + torch.tensor([-0.25006529, -0.68179941])
    spec = PoolSpec(candidates=64, max_move_speed=5.0)
    pools, counts = planned_shots(spec, release, stance)
    for kind, rows in pools.items():
        report = counts[kind]
        assert 0 < len(rows["vel"]) == report["planned"] <= report["reachable"] <= report["valid_feed"] <= 64
        assert report["requests"] == 64
        assert (rows["landing_target"][:, 0] > 0).all()
    serve = pools["serve"]
    assert (serve["start"] == release).all() and (serve["vel"] == 0).all()
    assert torch.allclose(serve["move_target"], stance.expand_as(serve["move_target"]), atol=1e-5)
    assert (serve["required_move_speed"] <= 1e-4).all()
    assert (serve["hit_point"][:, 2] <= 1.15).all()
    assert (pools["receive"]["start"][:, 0] > 0).all()
    speed = pools["receive"]["required_move_speed"]
    assert (speed > 1.0).any() and (speed <= spec.max_move_speed).all()
