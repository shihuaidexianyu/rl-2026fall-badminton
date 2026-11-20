"""Pure-torch tests of the joint footwork + swing pieces: time-constrained speed, per-task advantages, adoption."""

import torch
from badmintonlab_game.skill import footwork, obs_norm
from badmintonlab_game.skill.ppo import normalize_by_group


def test_time_constrained_speed_is_distance_over_time():
    dist, left = torch.tensor([1.0, 2.0, 0.5]), torch.tensor([2.0, 1.0, 5.0])
    v = footwork.time_constrained_speed(dist, left, brake_s=0.25, cap=10.0)
    assert torch.allclose(v, torch.tensor([0.5, 2.0, 0.1]))


def test_time_constrained_speed_late_robot_is_floored_and_capped():
    dist = torch.tensor([0.4, 0.4, 3.0])
    left = torch.tensor([-1.0, 0.0, 0.01])  # at or past the deadline
    v = footwork.time_constrained_speed(dist, left, brake_s=0.25, cap=torch.tensor([2.0, 2.0, 2.0]))
    assert torch.allclose(v, torch.tensor([1.6, 1.6, 2.0]))  # dist / brake_s, then the cap
    near = footwork.time_constrained_speed(torch.tensor([0.05]), torch.tensor([-1.0]), 0.25, 2.0)
    assert float(near) < 0.25  # falls linearly with distance: no unbounded demand at the target


def test_time_constrained_speed_accepts_per_env_cap():
    v = footwork.time_constrained_speed(
        torch.tensor([3.0, 3.0]), torch.tensor([1.0, 1.0]), 0.25, torch.tensor([1.0, 2.5])
    )
    assert torch.allclose(v, torch.tensor([1.0, 2.5]))


def test_normalize_by_group_is_standard_inside_each_task():
    gen = torch.Generator().manual_seed(0)
    adv = torch.randn(24, 200, 1, generator=gen)
    groups = (torch.arange(200) % 2).expand(24, 200)
    adv[:, groups[0] == 1] = adv[:, groups[0] == 1] * 50 + 7  # a task with a huge reward scale
    out = normalize_by_group(adv, groups)
    assert out.shape == adv.shape
    for g in (0, 1):
        part = out[groups == g]
        assert abs(float(part.mean())) < 1e-4 and abs(float(part.std()) - 1) < 1e-3


def test_normalize_by_group_small_group_keeps_global_normalisation():
    adv = torch.randn(4, 10, 1)
    groups = torch.zeros(4, 10, dtype=torch.long)
    groups[0, 0] = 1  # one sample: below min_count
    out = normalize_by_group(adv, groups, min_count=32)
    flat = adv.reshape(-1)
    expect = (flat - flat.mean()) / (flat.std() + 1e-8)
    assert torch.allclose(out.reshape(-1)[1:], expect[1:], atol=1e-5) or torch.allclose(
        out.reshape(-1)[0], expect[0], atol=1e-5
    )


def test_adopt_fields_preserves_function_when_new_inputs_are_constant():
    torch.manual_seed(1)
    n_in, hidden = 12, 8
    mean, std = torch.randn(1, n_in), torch.rand(1, n_in) + 0.1
    mean[0, 9:], std[0, 9:] = 0.0, 0.0  # fields 9..11 were constant in the old training
    sd = {
        "actor_obs_normalizer._mean": mean.clone(),
        "actor_obs_normalizer._std": std.clone(),
        "actor_obs_normalizer._var": std.square(),
        "actor.0.weight": torch.randn(hidden, n_in),
    }
    old = {k: v.clone() for k, v in sd.items()}
    obs_norm.adopt_fields(sd, "actor_obs_normalizer", "actor.0.weight", [9, 10, 11], [3.0, 2.0, 1.0])

    def first_layer(state, x):
        z = ((x - state["actor_obs_normalizer._mean"]) / (state["actor_obs_normalizer._std"] + 1e-2)).clamp(-5, 5)
        return z @ state["actor.0.weight"].T

    x = torch.randn(64, n_in) * std.clamp_min(0.1)
    x[:, 9:] = mean[:, 9:]  # the old constant
    assert torch.allclose(first_layer(old, x), first_layer(sd, x), atol=1e-5)
    # a real value no longer saturates the clip: 2.0 / (2.0 + eps) is ~1, not +-5
    y = x.clone()
    y[:, 10] = 2.0
    z = (y[:, 10] - sd["actor_obs_normalizer._mean"][0, 10]) / (sd["actor_obs_normalizer._std"][0, 10] + 1e-2)
    assert float(z.abs().max()) < 1.1
    assert torch.equal(sd["actor.0.weight"][:, 9:], torch.zeros(hidden, 3))


def test_blind_fields_zeroes_weights_and_adam_moments():
    torch.manual_seed(2)
    weight = torch.randn(6, 9)
    sd = {"actor.0.weight": weight.clone()}
    moments = {"exp_avg": torch.randn(6, 9), "exp_avg_sq": torch.rand(6, 9)}
    other = {"exp_avg": torch.randn(4, 6), "exp_avg_sq": torch.rand(4, 6)}  # a different layer: untouched
    opt = {"state": {0: {k: v.clone() for k, v in moments.items()}, 1: {k: v.clone() for k, v in other.items()}}}
    removed = obs_norm.blind_fields(sd, "actor.0.weight", [2, 3, 7], opt)
    assert removed > 0
    assert torch.equal(sd["actor.0.weight"][:, [2, 3, 7]], torch.zeros(6, 3))
    keep = [0, 1, 4, 5, 6, 8]
    assert torch.equal(sd["actor.0.weight"][:, keep], weight[:, keep])
    for key in moments:
        assert torch.equal(opt["state"][0][key][:, [2, 3, 7]], torch.zeros(6, 3))
        assert torch.equal(opt["state"][0][key][:, keep], moments[key][:, keep])
        assert torch.equal(opt["state"][1][key], other[key])
    # inputs on the blinded fields no longer change the first layer
    x = torch.randn(5, 9)
    y = x.clone()
    y[:, [2, 3, 7]] += 3.0
    assert torch.allclose(x @ sd["actor.0.weight"].T, y @ sd["actor.0.weight"].T)


def test_blind_fields_folds_constant_input_into_bias():
    torch.manual_seed(5)
    n_in, hidden = 10, 7
    mean, std = torch.randn(1, n_in), torch.rand(1, n_in) + 0.2
    sd = {
        "n._mean": mean.clone(),
        "n._std": std.clone(),
        "w": torch.randn(hidden, n_in),
        "b": torch.randn(hidden),
    }
    old = {k: v.clone() for k, v in sd.items()}
    idx = [3, 4, 8]
    obs_norm.blind_fields(sd, "w", idx, None, normalizer="n", first_bias="b")

    def layer(state, x):
        z = ((x - state["n._mean"]) / (state["n._std"] + 1e-2)).clamp(-5, 5)
        return z @ state["w"].T + state["b"]

    x = mean + torch.randn(256, n_in) * std
    x[:, idx] = 0.0  # a ball-free env feeds exactly zero
    assert torch.allclose(layer(old, x), layer(sd, x), atol=1e-5)  # same function, bias folded in
    assert torch.equal(sd["w"][:, idx], torch.zeros(hidden, 3))
    assert torch.equal(sd["n._mean"][0, idx], torch.zeros(3))
    y = x.clone()
    y[:, idx] = 2.0  # a real ball now has no effect
    assert torch.allclose(layer(sd, x), layer(sd, y), atol=1e-6)


def test_route_groups_hand_over_at_the_deadline_and_back_after_the_swing():
    from badmintonlab_game.skill import teacher_routing as T

    task = torch.tensor([0, 1, 2, 4, 4, 4, 4, 5])  # vel, cruise, s1b, receive x4, static
    clock = torch.tensor([0.5, 0.5, 0.5, 0.2, 0.7, 1.4, 2.6, 0.5])
    deadline = torch.tensor([9.0, 9.0, 9.0, 0.7, 0.7, 0.7, 0.7, 0.0])
    strike = torch.tensor([9.0, 9.0, 9.0, 1.4, 1.4, 1.4, 1.4, 1.4])
    group, swing = T.route_groups(task, clock, deadline, strike, receive_id=4, static_id=5)
    assert group.tolist() == [0, 0, 0, 1, 2, 2, 4, 3]
    assert swing.tolist() == [False, False, False, False, True, True, False, True]


def test_teacher_views_only_touch_their_own_groups():
    from badmintonlab_game.skill import teacher_routing as T

    obs = torch.arange(40.0).repeat(3, 1) + 1.0
    strike, move, mode = [10, 11], [20, 21, 22], [30, 31, 32]
    foot = T.footwork_view(obs, strike, mode)
    swing = T.swing_view(obs, move, mode)
    assert torch.equal(foot[:, strike], torch.zeros(3, 2)) and foot[0, mode].tolist() == [1.0, 0.0, 0.0]
    assert torch.equal(swing[:, move], torch.zeros(3, 3)) and swing[0, mode].tolist() == [0.0, 1.0, 0.0]
    keep = [i for i in range(40) if i not in strike + mode]
    assert torch.equal(foot[:, keep], obs[:, keep]) and not torch.equal(foot, obs)  # input is not modified in place
    assert torch.equal(obs[:, strike], torch.arange(40.0)[strike].repeat(3, 1) + 1.0)


def test_widen_factors_only_for_used_inputs_where_other_is_wider():
    from badmintonlab_game.skill import teacher_routing as T

    student = torch.tensor([0.10, 0.50, 0.00, 0.30])
    other = torch.tensor([0.30, 0.20, 0.40, 0.00])
    f = T.widen_factors(student, other)
    assert f[0] > 2.5  # other is wider on a shared input
    assert f[1] == 1.0  # student already wider
    assert f[2] == 1.0 and f[3] == 1.0  # one side unused: untouched


def test_critic_warmup_zeroes_advantages_and_entropy_then_releases():
    from types import SimpleNamespace

    from badmintonlab_game.skill.ppo import TaskBalancedPPO

    alg = object.__new__(TaskBalancedPPO)
    alg.gamma, alg.lam, alg.entropy_coef = 0.99, 0.95, 0.001
    alg._entropy_coef, alg._iterations_seen, alg.critic_warmup_iterations = 0.001, 0, 2
    alg._task_ids = []
    alg.policy = SimpleNamespace(evaluate=lambda obs: torch.zeros(4, 1))
    storage = SimpleNamespace(num_transitions_per_env=3, advantages=None)
    storage.compute_returns = lambda last, g, lam, normalize_advantage=True: setattr(
        storage, "advantages", torch.ones(3, 4, 1)
    )
    alg.storage = storage
    seen = []
    for _ in range(4):
        alg.compute_returns(None)
        seen.append((float(storage.advantages.abs().sum()), alg.entropy_coef))
    assert seen[0] == (0.0, 0.0) and seen[1] == (0.0, 0.0)  # warm-up: no actor signal, no entropy bonus
    assert seen[2][0] == 12.0 and seen[2][1] == 0.001 and seen[3][0] == 12.0  # released


def _traj(n=4):
    pos = torch.tensor([[-2.0, 0.5, 1.0]]).repeat(n, 1)
    vel = torch.tensor([[1.0, 0.0, 0.5]]).repeat(n, 1)
    normal = torch.tensor([[1.0, 0.0, 0.0]]).repeat(n, 1)
    stance = torch.tensor([[-2.4, 0.2]]).repeat(n, 1)
    return pos, vel, normal, stance


def test_carry_with_body_is_the_court_trajectory_at_the_stance_or_when_blended_in():
    from badmintonlab_game.skill import footwork

    pos, vel, normal, stance = _traj()
    zero2, zero1 = torch.zeros(4, 2), torch.zeros(4)
    # robot already at its stance, facing the net: carried == court frame for any weight
    for w in (0.0, 0.5, 1.0):
        p, v, n = footwork.carry_with_body(pos, vel, normal, stance, stance, zero2, zero1, torch.full((4,), w))
        assert torch.allclose(p, pos, atol=1e-6) and torch.allclose(v, vel, atol=1e-6) and torch.allclose(n, normal)
    # weight 1: court frame no matter where the robot is
    p, v, n = footwork.carry_with_body(
        pos, vel, normal, stance, stance + 3.0, torch.ones(4, 2), torch.full((4,), 0.7), torch.ones(4)
    )
    assert torch.allclose(p, pos) and torch.allclose(v, vel)


def test_carry_with_body_follows_translation_rotation_and_body_velocity():
    from badmintonlab_game.skill import footwork

    pos, vel, normal, stance = _traj()
    root = stance + torch.tensor([1.0, -0.5])
    p, v, n = footwork.carry_with_body(
        pos, vel, normal, stance, root, torch.tensor([[0.8, 0.0]]).repeat(4, 1), torch.zeros(4), torch.zeros(4)
    )
    assert torch.allclose(p - pos, torch.tensor([[1.0, -0.5, 0.0]]).repeat(4, 1), atol=1e-6)  # translated with the body
    assert torch.allclose(v - vel, torch.tensor([[0.8, 0.0, 0.0]]).repeat(4, 1), atol=1e-6)  # plus the body's velocity
    # a quarter turn about the stance: the racket offset (-2.0 - -2.4, 0.5 - 0.2) = (0.4, 0.3) -> (-0.3, 0.4)
    yaw = torch.full((4,), torch.pi / 2)
    p, _, n = footwork.carry_with_body(pos, vel, normal, stance, stance, torch.zeros(4, 2), yaw, torch.zeros(4))
    assert torch.allclose(p[:, :2], stance + torch.tensor([-0.3, 0.4]), atol=1e-5)
    assert torch.allclose(p[:, 2], pos[:, 2]) and torch.allclose(
        n, torch.tensor([[0.0, 1.0, 0.0]]).repeat(4, 1), atol=1e-6
    )


def test_walking_racket_blend_ramps_over_the_last_blend_seconds():
    from badmintonlab_game.skill import footwork

    deadline = torch.full((5,), 1.0)
    clock = torch.tensor([0.0, 0.89, 0.95, 1.0, 1.5])
    w = footwork.walking_racket_blend(clock, deadline, 0.1)
    assert torch.allclose(w, torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]), atol=1e-5)
