"""Pure-torch tests of the pre-planned receive pool."""

import torch
from badmintonlab_game.skill import receive_pool as R


def _fake_pool(n=400):
    gen = torch.Generator().manual_seed(0)
    pool = {key: torch.rand(n, 3, generator=gen) for key in R.POOL_KEYS}
    pool["move_dist"] = torch.rand(n, generator=gen) * 1.5
    pool["hit_time"] = torch.rand(n, generator=gen)
    return pool


def test_split_is_sorted_and_disjoint():
    pool = _fake_pool()
    pool["hit_time"] = torch.arange(400.0)  # unique row id
    split = R.split_sorted(pool, eval_fraction=0.1, seed=3)
    assert split["eval"]["move_dist"].shape[0] == 40 and split["train"]["move_dist"].shape[0] == 360
    for part in split.values():
        assert (part["move_dist"][1:] >= part["move_dist"][:-1]).all()
    ids = {name: set(part["hit_time"].tolist()) for name, part in split.items()}
    assert not ids["eval"] & ids["train"] and len(ids["eval"] | ids["train"]) == 400
    again = R.split_sorted(pool, eval_fraction=0.1, seed=3)
    assert torch.equal(again["eval"]["hit_time"], split["eval"]["hit_time"])


def test_rows_stay_aligned_after_split():
    pool = _fake_pool()
    pool["robot_xy"] = torch.stack((pool["move_dist"], -pool["move_dist"]), dim=-1)
    split = R.split_sorted(pool, eval_fraction=0.2, seed=1)
    for part in split.values():
        assert torch.equal(part["robot_xy"][:, 0], part["move_dist"])


def test_draw_respects_limit_and_full_fraction():
    part = R.split_sorted(_fake_pool(2000), eval_fraction=0.0, seed=0)["train"]
    rows = R.draw(part, 20000, limit=0.3, full_fraction=0.0)
    assert part["move_dist"][rows].max() <= 0.3
    rows = R.draw(part, 20000, limit=0.3, full_fraction=0.2)
    far = (part["move_dist"][rows] > 0.3).float().mean()
    # Rows above the limit are only reachable through the full draw: 0.2 * (1 - share below the limit).
    below = (part["move_dist"] <= 0.3).float().mean()
    assert abs(float(far) - 0.2 * (1 - float(below))) < 0.02


def test_draw_limit_below_smallest_row_still_returns_valid_rows():
    part = R.split_sorted(_fake_pool(), eval_fraction=0.0, seed=0)["train"]
    rows = R.draw(part, 100, limit=-1.0, full_fraction=0.0)
    assert (rows == 0).all()
    rows = R.draw(part, 100, limit=99.0, full_fraction=0.0)
    assert rows.max() < part["move_dist"].shape[0]


def test_spec_key_tracks_content_fields_only():
    base = R.PoolSpec()
    assert R.spec_key(base) == R.spec_key(R.PoolSpec(enabled=True))
    assert R.spec_key(base) != R.spec_key(R.PoolSpec(max_move_speed=1.2))
    assert R.spec_key(base) != R.spec_key(R.PoolSpec(seed=8))


def test_small_pool_contract():
    spec = R.PoolSpec(candidates=768, seed=11)
    pool = R.build_pool(spec, "cpu")
    count = pool["move_dist"].shape[0]
    assert count > 20, "a quarter of the feeds should be feasible"
    assert set(pool) == set(R.POOL_KEYS)
    assert all(value.shape[0] == count for value in pool.values())
    assert all(torch.isfinite(value).all() for value in pool.values())
    # Contact times lie on the 20 ms control grid, within the planner window, and speeds respect the limits.
    steps = pool["hit_time"] / 0.02
    assert torch.allclose(steps, steps.round(), atol=1e-3)
    assert pool["hit_time"].min() >= spec.hit_time_s[0] - 1e-6 and pool["hit_time"].max() <= spec.hit_time_s[1] + 1e-6
    assert pool["required_move_speed"].max() <= spec.max_move_speed + 1e-6
    assert pool["racket_speed"].max() <= spec.max_racket_speed + 1e-6
    # Racket pose is the ball centre pulled back along the face normal.
    gap = (pool["hit_point"] - pool["racket_position"]).norm(dim=-1)
    assert torch.allclose(gap, torch.full_like(gap, 0.03), atol=1e-4)
    # The shot crosses to the opponent half.
    assert (pool["predicted_landing"][:, 0] > 0).all()
