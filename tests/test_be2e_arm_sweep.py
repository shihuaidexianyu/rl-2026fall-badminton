"""Stage 1.5 scripted right-arm sweep: pose library screening, trajectories and PPO action masking."""

from __future__ import annotations

import torch
from badmintonlab_game.be2e import arm_sweep as AS
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e.network import Be2eActorCritic
from badmintonlab_game.be2e.ppo import ACTION_MASK_KEY, Be2ePPO, masked_log_prob
from badmintonlab_game.be2e.rewards import RACKET_READY_RIGHT_ARM
from tensordict import TensorDict

HUB = torch.tensor([RACKET_READY_RIGHT_ARM[name] for name in AS.RIGHT_ARM_JOINTS])
LOWER = torch.tensor([-2.6, 0.10, -2.0, -1.4])
UPPER = torch.tensor([0.9, 1.49, 1.0, 1.9])


def _library(seed: int = 7, num_poses: int = 128) -> torch.Tensor:
    return AS.build_pose_library(HUB, LOWER, UPPER, num_poses=num_poses, num_candidates=4000, seed=seed)


def test_ready_hub_is_clear_and_racket_in_front_of_the_thigh_is_not():
    fk = AS.T1Kinematics()
    hub_ok = AS.poses_clear(fk, HUB.unsqueeze(0))
    # Official default arm (racket hanging in front of the right thigh) must be rejected; the Nov 20
    # model_3200 arm (held out to the side) and the forehand lift are clear.
    default = torch.tensor([[0.2, 1.3, 0.0, 0.5]])
    side = torch.tensor([[0.19, 0.43, 0.199, 0.458]])
    assert bool(hub_ok[0])
    assert not bool(AS.poses_clear(fk, default)[0])
    assert bool(AS.poses_clear(fk, side)[0])


def test_pose_library_is_deterministic_inside_bounds_and_every_hub_path_is_clear():
    lib = _library()
    assert lib.shape == (128, 4)
    assert torch.equal(lib, _library())
    assert not torch.equal(lib, _library(seed=8))
    assert (lib >= LOWER - 1e-6).all() and (lib <= UPPER + 1e-6).all()
    # Building the library must not touch the global RNG stream (plain S1b evaluation depends on it).
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    _library()
    assert torch.equal(torch.rand(3), expected)

    fk = AS.T1Kinematics()
    fractions = torch.linspace(0.0, 1.0, 161)  # 4x finer than the screening grid
    path = HUB + fractions.view(-1, 1, 1) * (lib - HUB)
    assert AS.poses_clear(fk, path.reshape(-1, 4)).all()
    # The library covers both sides of the body and high and low racket positions, not just poses near the hub.
    points, _ = AS.arm_points(fk, lib.double())
    sweet = points[:, 4 + AS.RACKET_SAMPLES.index(0.52)]
    assert sweet[:, 2].min() < 0.0 < 0.6 < sweet[:, 2].max()
    assert sweet[:, 1].min() < -0.8 and sweet[:, 1].max() > -0.1
    assert (lib - HUB).square().mean(-1).sqrt().median() > 0.6


def test_min_jerk_profile_endpoints_and_monotonic():
    s = torch.linspace(0.0, 1.0, 101)
    w = AS.min_jerk(s)
    assert w[0] == 0.0 and torch.isclose(w[-1], torch.tensor(1.0))
    assert (w[1:] >= w[:-1]).all()
    peak = ((w[1:] - w[:-1]) / (s[1:] - s[:-1])).max()
    assert abs(float(peak) - AS.MIN_JERK_PEAK) < 0.01


def test_arm_sweep_starts_from_the_reset_pose_routes_through_the_hub_and_stays_smooth():
    torch.manual_seed(3)
    lib = _library()
    n, dt = 64, 0.02
    sweep = AS.ArmSweep(lib, HUB, LOWER, UPPER, n, "cpu", hub_noise=0.15, peak_speed=20.0)
    start = torch.tensor([0.2, 1.3, 0.0, 0.5]).expand(n, 4).clone()
    sweep.reset(torch.arange(n), start)
    clock = torch.zeros(n)
    first = sweep.targets(clock)
    assert torch.allclose(first, start)  # no jump at the first step

    previous = first
    visited_hub = torch.zeros(n, dtype=torch.bool)
    visited_library = torch.zeros(n, dtype=torch.bool)
    max_step = 0.0
    for _ in range(600):  # 12 s
        clock = clock + dt
        target = sweep.targets(clock)
        max_step = max(max_step, float((target - previous).abs().max()))
        previous = target
        near_hub = (target - HUB).abs().amax(-1) <= 0.15 + 1e-5
        near_lib = (target.unsqueeze(1) - lib.unsqueeze(0)).abs().amax(-1).min(-1).values < 1e-5
        visited_hub |= near_hub
        visited_library |= near_lib
        assert (target >= LOWER - 1e-5).all() and (target <= UPPER + 1e-5).all()
    assert visited_hub.all() and visited_library.all()
    # The min-jerk peak speed never exceeds peak_speed (20 rad/s -> 0.4 rad per 20 ms step).
    assert max_step <= 20.0 * dt + 1e-4


def test_arm_sweep_segments_alternate_between_hub_and_library():
    torch.manual_seed(5)
    lib = _library()
    sweep = AS.ArmSweep(lib, HUB, LOWER, UPPER, 16, "cpu")
    sweep.reset(torch.arange(16), HUB.expand(16, 4).clone())
    clock = torch.zeros(16)
    expect_hub = torch.ones(16, dtype=torch.bool)
    for _ in range(400):
        clock = clock + 0.02
        seg_end = sweep.seg_end.clone()
        sweep.targets(clock)
        due = clock >= seg_end
        expect_hub = torch.where(due, ~expect_hub, expect_hub)
        assert torch.equal(sweep.to_hub, expect_hub)
        to_lib = ~sweep.to_hub
        in_lib = (sweep.q_to.unsqueeze(1) - lib.unsqueeze(0)).abs().amax(-1).min(-1).values < 1e-6
        assert torch.equal(in_lib[to_lib], torch.ones(int(to_lib.sum()), dtype=torch.bool))
        assert ((sweep.q_to[sweep.to_hub] - HUB).abs() <= 0.15 + 1e-6).all()


def test_arm_sweep_reset_only_touches_the_given_envs():
    torch.manual_seed(1)
    sweep = AS.ArmSweep(_library(), HUB, LOWER, UPPER, 4, "cpu")
    sweep.reset(torch.arange(4), HUB.expand(4, 4).clone())
    for _ in range(50):
        sweep.targets(torch.full((4,), 0.5))
    before = (sweep.q_from.clone(), sweep.q_to.clone(), sweep.seg_end.clone())
    sweep.reset(torch.tensor([2]), torch.zeros(1, 4))
    keep = torch.tensor([0, 1, 3])
    assert torch.equal(sweep.q_from[keep], before[0][keep])
    assert torch.equal(sweep.q_to[keep], before[1][keep])
    assert torch.equal(sweep.seg_end[keep], before[2][keep])
    assert torch.equal(sweep.q_from[2], torch.zeros(4))
    assert bool(sweep.to_hub[2])


def test_masked_log_prob_matches_the_full_sum_and_ignores_masked_dims():
    mu, sigma = torch.randn(5, 23, requires_grad=True), torch.rand(5, 23) + 0.1
    actions = torch.randn(5, 23)
    full = torch.distributions.Normal(mu, sigma).log_prob(actions).sum(-1)
    assert torch.allclose(masked_log_prob(mu, sigma, actions, torch.ones(5, 23)), full)

    mask = torch.ones(5, 23)
    mask[:, [2, 6, 10, 14]] = 0.0
    garbage = actions.clone()
    garbage[:, [2, 6, 10, 14]] = 1e3
    assert torch.allclose(
        masked_log_prob(mu, sigma, actions, mask), masked_log_prob(mu, sigma, garbage, mask), atol=1e-5
    )
    masked_log_prob(mu, sigma, actions, mask).sum().backward()
    assert torch.all(mu.grad[:, [2, 6, 10, 14]] == 0.0)
    assert torch.any(mu.grad[:, 0] != 0.0)


def test_ppo_update_leaves_policy_outputs_of_overridden_joints_untouched():
    torch.manual_seed(0)
    n, t, arm = 32, 6, [2, 6, 10, 14]
    mask = torch.ones(n, 23)
    mask[:, arm] = 0.0  # every env swept: the policy never drove these joints
    obs = TensorDict(
        {
            "policy": torch.randn(n, OL.ACTOR_DIM),
            "critic": torch.randn(n, OL.CRITIC_DIM),
            ACTION_MASK_KEY: mask,
        },
        batch_size=[n],
    )
    policy = Be2eActorCritic(obs=obs, obs_groups={"policy": ["policy"], "critic": ["critic"]}, num_actions=23)
    ppo = Be2ePPO(
        policy=policy,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=1e-3,
        max_kl=10.0,
        desired_kl=None,
        schedule="fixed",
        entropy_coef=0.0,
        critic_warmup_max_iterations=0,
        device="cpu",
    )
    ppo.init_storage("rl", n, t, obs, (23,))
    out_w0 = policy.actor[-1].weight.detach().clone()
    out_b0 = policy.actor[-1].bias.detach().clone()
    for _ in range(t):
        ppo.act(obs)
        ppo.process_env_step(obs, torch.randn(n), torch.zeros(n), {})
    ppo.compute_returns(obs)
    metrics = ppo.update()
    assert metrics["surrogate"] != 0.0
    out_w1, out_b1 = policy.actor[-1].weight.detach(), policy.actor[-1].bias.detach()
    keep = [i for i in range(23) if i not in arm]
    assert torch.equal(out_w1[arm], out_w0[arm]) and torch.equal(out_b1[arm], out_b0[arm])
    assert not torch.equal(out_w1[keep], out_w0[keep])


# ---------------------------------------------------------------- left-arm / head evaluator sweep
UPPER_JOINTS = AS.UPPER_SWEEP_GROUPS["left_arm_head"]
UPPER_HUB = torch.tensor([0.2, -1.3, 0.0, -0.5, 0.0, 0.0])  # official default pose of those joints
UPPER_SOFT_LOWER = torch.tensor([-2.94, -1.42, -2.01, -1.93, -0.94, -0.31])
UPPER_SOFT_UPPER = torch.tensor([1.06, 0.0, 2.01, 1.52, 0.94, 0.77])


def _upper(group: str, n: int = 8, **kwargs) -> AS.ArmSweep:
    idx = [UPPER_JOINTS.index(name) for name in AS.UPPER_SWEEP_GROUPS[group]]
    return AS.upper_body_sweep(
        AS.UPPER_SWEEP_GROUPS[group],
        UPPER_HUB[idx],
        UPPER_SOFT_LOWER[idx],
        UPPER_SOFT_UPPER[idx],
        n,
        "cpu",
        num_candidates=4000,
        library_size=128,
        **kwargs,
    )


def test_left_arm_default_is_clear_and_reaching_across_the_body_is_not():
    fk = AS.T1Kinematics()
    default = UPPER_HUB[:4].unsqueeze(0)
    assert bool(AS.left_arm_poses_clear(fk, default)[0])
    # Arm hanging close to the side (roll -1.49) with the elbow bent inward puts the forearm into the torso.
    across = torch.tensor([[0.0, -1.49, -1.88, 0.76]])
    assert not bool(AS.left_arm_poses_clear(fk, across)[0])


def test_upper_body_sweep_libraries_are_deterministic_clear_and_inside_the_box():
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    sweeps = {group: _upper(group) for group in AS.UPPER_SWEEP_GROUPS}
    assert torch.equal(torch.rand(3), expected)  # building never touches the global RNG stream

    fk = AS.T1Kinematics()
    fractions = torch.linspace(0.0, 1.0, 161)
    for group, sweep in sweeps.items():
        dim = len(AS.UPPER_SWEEP_GROUPS[group])
        assert sweep.library.shape == (128, dim)
        assert torch.equal(sweep.library, _upper(group).library)
        assert (sweep.library >= sweep.lower - 1e-6).all() and (sweep.library <= sweep.upper + 1e-6).all()
        assert (sweep.lower >= -3.0).all() and (sweep.lower < sweep.hub).all() and (sweep.hub < sweep.upper).all()
        assert (sweep.library - sweep.hub).square().mean(-1).sqrt().median() > 0.3
        if group != "head":
            path = sweep.hub + fractions.view(-1, 1, 1) * (sweep.library - sweep.hub)
            assert AS.left_arm_poses_clear(fk, path.reshape(-1, dim)[:, :4].double()).all()


def test_upper_body_sweep_rejects_unknown_joint_groups_and_runs_smoothly():
    try:
        AS.upper_body_sweep(AS.RIGHT_ARM_JOINTS, HUB, LOWER, UPPER, 2, "cpu")
    except ValueError:
        pass
    else:
        raise AssertionError("a right-arm group must be rejected")

    torch.manual_seed(2)
    n, dt = 32, 0.02
    sweep = _upper("left_arm_head", n=n)
    start = UPPER_HUB.expand(n, 6).clone()
    sweep.reset(torch.arange(n), start)
    clock = torch.zeros(n)
    previous = sweep.targets(clock)
    assert torch.allclose(previous, start)
    moved = torch.zeros(n, dtype=torch.bool)
    for _ in range(400):
        clock = clock + dt
        target = sweep.targets(clock)
        assert float((target - previous).abs().max()) <= 20.0 * dt + 1e-4
        assert (target >= sweep.lower - 1e-5).all() and (target <= sweep.upper + 1e-5).all()
        moved |= (target - UPPER_HUB).abs().amax(-1) > 0.5
        previous = target
    assert moved.all()
