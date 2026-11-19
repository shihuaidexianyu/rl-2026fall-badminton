import math

import torch
from badmintonlab_game.skill import speed_curriculum as sc
from badmintonlab_game.skill.obs_norm import NORMALIZER_EPS, widen_fields

CAPS = torch.tensor((2.0, 1.0, 0.5))


def test_sector_of_axes():
    d = torch.tensor(((1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (-1.0, 0.0), (1.0, 0.9), (-1.0, 0.9)))
    assert sc.sector_of(d).tolist() == [0, 1, 1, 2, 0, 2]


def test_cap_along_hits_axis_caps_and_ellipse():
    d = torch.tensor(((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 1.0)))
    cap = sc.cap_along(d, CAPS)
    assert torch.allclose(cap[:3], torch.tensor((2.0, 1.0, 0.5)))
    u = 1 / math.sqrt(2)
    assert math.isclose(float(cap[3]), 1 / math.sqrt((u / 2) ** 2 + u**2), rel_tol=1e-5)


def test_sample_commands_respect_caps_and_frontier_band():
    torch.manual_seed(0)
    v, frontier, sector = sc.sample_commands(20000, CAPS, 0.5, (0.8, 1.0), "cpu")
    fraction = v.norm(dim=-1) / sc.cap_along(v, CAPS)
    assert (fraction <= 1.0 + 1e-5).all()
    assert (fraction[frontier] >= 0.8 - 1e-5).all()
    assert 0.45 < frontier.float().mean() < 0.55
    assert torch.equal(sector, sc.sector_of(v))


def test_outward_and_redirect_to_centre():
    box = (-10.0, -3.0, 4.0)
    pos = torch.tensor(((-2.5, 0.0), (-2.5, 0.0), (-11.0, 4.5), (-6.0, 0.0)))
    vel = torch.tensor(((1.0, 0.0), (-1.0, 0.0), (-0.5, 0.2), (3.0, 0.0)))
    assert sc.outward(pos, vel, box).tolist() == [True, False, True, False]
    centre = torch.tensor((-6.5, 0.0))
    to_centre = centre - pos[[0, 2]]
    new_v, _ = sc.redirect(vel[[0, 2]], to_centre, CAPS)
    assert not sc.outward(pos[[0, 2]], new_v, box).any()
    old_frac = vel[[0, 2]].norm(dim=-1) / sc.cap_along(vel[[0, 2]], CAPS)
    new_frac = new_v.norm(dim=-1) / sc.cap_along(new_v, CAPS)
    assert torch.allclose(old_frac, new_frac, atol=1e-5)


def test_window_step_promotes_only_good_full_windows():
    caps = [1.0, 0.6, 3.0]
    err = [0.2 * 100, 0.5 * 100, 0.1 * 100]
    fall = [1.0, 0.0, 0.0]
    count = [100.0, 100.0, 100.0]
    closed = sc.window_step(caps, err, fall, count, (4.0, 3.0, 3.0), 0.25, 0.25, 0.05, 100)
    assert caps == [1.25, 0.6, 3.0]  # sector 1 tracks badly; sector 2 is already at its max cap
    assert [c[3] for c in closed] == [True, False, False]
    assert count == [0.0, 0.0, 0.0] and err == [0.0, 0.0, 0.0]
    caps2, err2, count2 = [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [99.0, 0.0, 0.0]
    assert sc.window_step(caps2, err2, [0.0] * 3, count2, (4.0,) * 3, 0.25, 0.25, 0.05, 100) == []


def test_widen_fields_preserves_in_range_first_layer():
    torch.manual_seed(0)
    n, h = 8, 5
    mean = torch.randn(1, n)
    std = torch.rand(1, n) * 0.3 + 0.05
    sd = {
        "norm._mean": mean.clone(),
        "norm._std": std.clone(),
        "norm._var": std.square(),
        "lin.weight": torch.randn(h, n),
        "lin.bias": torch.randn(h),
    }
    old = {k: v.clone() for k, v in sd.items()}

    def layer(s, x):
        z = ((x - s["norm._mean"]) / (s["norm._std"] + NORMALIZER_EPS)).clamp(-5, 5)
        return z @ s["lin.weight"].T + s["lin.bias"]

    widen_fields(sd, "norm", "lin.weight", [2, 5], 3.0)
    x = mean + (torch.rand(1000, n) * 2 - 1) * 4.5 * (std + NORMALIZER_EPS)
    assert torch.allclose(layer(old, x), layer(sd, x), atol=1e-5)
    assert torch.allclose(sd["norm._var"], sd["norm._std"].square())
    # a value beyond the old clip edge is now distinguishable from the edge itself
    edge = mean.clone()
    far = mean.clone()
    edge[0, 2] += 5 * (std[0, 2] + NORMALIZER_EPS)
    far[0, 2] += 10 * (std[0, 2] + NORMALIZER_EPS)
    assert torch.allclose(layer(old, edge), layer(old, far))
    assert not torch.allclose(layer(sd, edge), layer(sd, far))
