"""步法老师：虚拟球打靶精度、观测拼接位置，以及 PipelinePPO 行为克隆的作用范围。"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

CODE = Path(__file__).resolve().parents[1] / "code"


def load(name):
    spec = importlib.util.spec_from_file_location(f"pipeline_{name}", CODE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TEACHER = load("teacher")
POLICY = load("policy")
DRAG = 0.00110 / 0.00519


def test_virtual_ball_descends_through_the_hit_point_when_the_command_is_due(monkeypatch):
    # 粗表加快建表；插值误差随格子变大，这里只要求 0.15 m 内（老师的到位容差是 0.3 m）
    monkeypatch.setattr(TEACHER, "TABLE_DISTANCE", (3.0, 13.0, 41))
    monkeypatch.setattr(TEACHER, "TABLE_FLIGHT", (1.0, 2.4, 29))
    torch.manual_seed(44301)
    n = 300
    ball = TEACHER.VirtualBall(n, "cpu", DRAG)
    stand = torch.stack((torch.empty(n).uniform_(-6, -1), torch.empty(n).uniform_(-2.2, 2.2)), -1)
    flight = torch.empty(n).uniform_(1.0, 2.4)
    ball.serve(torch.arange(n), stand, torch.zeros(n), flight)
    hit = torch.cat((stand + torch.tensor(TEACHER.HIT_OFFSET), torch.ones(n, 1)), -1)
    error = torch.full((n,), float("inf"))
    vertical = torch.zeros(n)
    clock = 0.0
    for _ in range(130):
        ball.advance(0.02)
        clock += 0.02
        near = (clock - ball.hit_clock).abs() < 0.0101
        error = torch.where(near, (ball.p - hit).norm(dim=-1), error)
        vertical = torch.where(near, ball.v[:, 2], vertical)
    assert error.max() < 0.15
    assert (vertical < 0).all()
    # 外推得到的击球参考点也落在 H 附近：刚发球时预测点就是要去的地方
    ball.serve(torch.arange(n), stand, torch.zeros(n), flight)
    (point, time), _ = ball.forecast(torch.arange(n))
    assert (point[:, :2] - hit[:, :2]).norm(dim=-1).max() < 0.2
    assert ((time - flight).abs() < 0.08).all()


def test_teacher_observation_reuses_181_raw_columns_and_adds_ball_turn_and_forecast(monkeypatch):
    monkeypatch.setattr(TEACHER, "TABLE_DISTANCE", (3.0, 13.0, 11))
    monkeypatch.setattr(TEACHER, "TABLE_FLIGHT", (1.0, 2.4, 8))
    n = 3
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)
    robot = SimpleNamespace(data=SimpleNamespace(
        root_pos_w=torch.tensor([[-3.0, 0.5, 0.7]]).repeat(n, 1), root_quat_w=identity,
        root_lin_vel_w=torch.zeros(n, 3),
    ))
    env = SimpleNamespace(robot=robot, scene=SimpleNamespace(env_origins=torch.zeros(n, 3)))
    teacher = TEACHER.FootworkTeacher.__new__(TEACHER.FootworkTeacher)
    teacher.ball = TEACHER.VirtualBall(n, "cpu", DRAG)
    raw = torch.arange(202.0).repeat(n, 1)
    ids = torch.arange(n)
    obs = teacher.observation(env, raw, ids, torch.zeros(n, dtype=torch.bool))
    assert obs.shape == (n, 189)
    torch.testing.assert_close(obs[:, :5], raw[:, :5])
    torch.testing.assert_close(obs[:, 11:181], raw[:, 11:181])
    # 没发球：球停在对面 (4.5, 0, 2.0)，回合标志为 [不该我打, 还没开球]
    torch.testing.assert_close(obs[0, 5:8], torch.tensor([7.5, -0.5, 1.3]))
    torch.testing.assert_close(obs[0, 181:183], torch.tensor([0.0, 1.0]))


def test_stability_expert_covers_near_tail_and_holding_but_not_hit_commands():
    n = 4
    teacher = TEACHER.FootworkTeacher.__new__(TEACHER.FootworkTeacher)
    teacher.ball = SimpleNamespace(
        served=torch.zeros(n, dtype=torch.bool), hit_clock=torch.zeros(n), advance=lambda dt: None,
    )
    teacher.uid = torch.zeros(n, dtype=torch.long)
    teacher.action = torch.zeros(n, 2)
    teacher.mask = torch.zeros(n, dtype=torch.bool)
    teacher.distance = 0.3
    teacher.time_margin = 0.3
    teacher.stable = torch.nn.Linear(206, 2)
    with torch.no_grad():
        teacher.stable.weight.zero_()
        teacher.stable.bias.copy_(torch.tensor([3.0, -2.0]))
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(n, 3)))
    env = SimpleNamespace(
        robot=robot, scene=SimpleNamespace(env_origins=torch.zeros(n, 3)), step_dt=0.02,
        issued_commands=torch.tensor([1, 1, 1, 0]),
        command_scored=torch.tensor([True, False, False, False]),
        holding=torch.tensor([False, True, False, False]),
        require_hit=torch.tensor([False, False, True, False]),
        command_uid=torch.zeros(n, dtype=torch.long), clock=torch.zeros(n), deadline=torch.ones(n),
        stand_target=torch.zeros(n, 2),
    )

    def no_raw_observation(env):
        raise AssertionError("近端停稳标签不应调用步法老师的原始观测")

    teacher.update(env, no_raw_observation, lambda env: torch.zeros(n, 206))
    torch.testing.assert_close(teacher.mask, torch.tensor([True, True, False, False]))
    torch.testing.assert_close(teacher.action[:2], torch.tensor([[3.0, -2.0], [3.0, -2.0]]))


def algorithm(teacher_learning_rate=1e-2):
    torch.manual_seed(44302)
    obs = TensorDict({"policy": torch.randn(4, 3), "critic": torch.randn(4, 5)}, batch_size=[4])
    network = ActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 2,
        actor_hidden_dims=[16], critic_hidden_dims=[8], activation="elu", init_noise_std=.3,
        noise_std_type="log", actor_obs_normalization=False, critic_obs_normalization=False,
    )
    alg = POLICY.PipelinePPO(
        network, action_std_min=.02, action_std_max=1.2, max_learning_rate=1e-3,
        num_learning_epochs=1, num_mini_batches=1, learning_rate=1e-4, entropy_coef=0., desired_kl=None,
        schedule="fixed", gamma=.9, lam=.8, teacher_learning_rate=teacher_learning_rate, teacher_iterations=4,
        teacher_epochs=10, teacher_mini_batches=1,
    )
    alg.init_storage("rl", 4, 2, obs, [2])
    # 第 0、1 个环境有老师标签，第 1 个关节权重为 0（相当于头部）
    alg.teacher = SimpleNamespace(
        action=torch.tensor([[1.0, 5.0], [-1.0, 5.0], [0.0, 0.0], [0.0, 0.0]]),
        mask=torch.tensor([True, True, False, False]),
        joint_weight=torch.tensor([1.0, 0.0]),
    )
    with torch.inference_mode():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.zeros(4), torch.zeros(4), {"terminal_ids": torch.empty(0, dtype=torch.long)})
        alg.compute_returns(obs)
    with torch.inference_mode():
        alg.storage.advantages.zero_()
    return alg, obs


def test_behavior_cloning_pulls_the_labelled_mean_toward_the_teacher_and_leaves_std_and_critic_alone():
    alg, obs = algorithm()
    before = alg.policy.act_inference(obs).detach().clone()
    parameters = {name: p.detach().clone() for name, p in alg.policy.named_parameters()}
    losses = alg.update()
    after = alg.policy.act_inference(obs).detach()
    target = torch.tensor([1.0, -1.0])
    assert (after[:2, 0] - target).square().mean() < 0.5 * (before[:2, 0] - target).square().mean()
    # 权重为 0 的关节不被拉向老师给的 5.0
    assert (after[:2, 1] < 1.0).all()
    assert losses["teacher_loss_after"] < losses["teacher_loss"]
    assert losses["teacher_fraction"] == 0.5
    assert losses["teacher_learning_rate"] == 1e-2
    for name, parameter in alg.policy.named_parameters():
        if not name.startswith("actor."):
            # 优势全为 0 时 PPO 不改 actor 和标准差；critic 只由价值损失改变，行为克隆不碰它
            assert name.startswith("critic.") or torch.equal(parameter, parameters[name]), name


def test_behavior_cloning_rate_anneals_linearly_and_is_off_without_a_teacher_rate():
    alg, _ = algorithm()
    rates = []
    for _ in range(5):
        rates.append(alg.teacher_update()["teacher_learning_rate"])
    torch.testing.assert_close(torch.tensor(rates), torch.tensor([1e-2, 7.5e-3, 5e-3, 2.5e-3, 0.0]))
    off, obs = algorithm(teacher_learning_rate=0.0)
    assert off.teacher_optimizer is None and off.teacher_actions is None
    assert "teacher_loss" not in off.update()
