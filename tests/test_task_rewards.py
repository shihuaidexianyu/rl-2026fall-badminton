"""执行真实任务奖励与逐 tick 接触判定，覆盖准备、违例、持续接触和结算。"""

import ast
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[1] / "code"


def load_file(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


METRICS = load_file("metrics")


def quat_apply(quaternion, vector):
    """单位四元数旋转的轻量测试实现，避免为纯张量测试启动 Isaac。"""
    w = quaternion[:, :1]
    xyz = quaternion[:, 1:]
    twice_cross = 2 * torch.cross(xyz, vector, dim=-1)
    return vector + w * twice_cross + torch.cross(xyz, twice_cross, dim=-1)


def quat_apply_inverse(quaternion, vector):
    return quat_apply(torch.cat((quaternion[:, :1], -quaternion[:, 1:]), dim=-1), vector)


NAMESPACE = {
    "torch": torch, "math": math, "quat_apply": quat_apply, "quat_apply_inverse": quat_apply_inverse,
    "CommandFrontend": load_file("commands").CommandFrontend,
}
NAMESPACE.update({name: getattr(METRICS, name) for name in (
    "movement_performance_score", "contact_performance_score", "command_performance_score", "strict_episode_success"
)})
LESSONS_FILE = load_file("lessons")
NAMESPACE.update({name: getattr(LESSONS_FILE, name) for name in ("LESSONS", "time_budget", "targets")})
for filename, names in (
    ("observations.py", ("fallen", "foot_support")),
    ("env.py", ("_allocate_state", "_judge_ball", "_reveal_commands", "_schedule_moving_stop", "_command_packet", "_send", "_deliver")),
    ("rewards.py", ("contact_approach_reward", "racket_swing_quality", "completed_single_contact", "command_settlement_reward", "update_task", "hold_rate", "clip_living_reward")),
):
    tree = ast.parse((ROOT / filename).read_text())
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    # 模块级常量（例如 MOVE_POTENTIAL_WEIGHT）一并加载，测试与实现用同一个数
    nodes += [node for node in tree.body if isinstance(node, ast.Assign) and filename == "rewards.py"]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), NAMESPACE)


def make_env():
    env = NS(cfg=NS(shuttle_mass=0.00519, fall_penalty=40.0, step_reward_weight=0.0, step_reward_cap=3.0, survival_reward=0.0, only_positive_rewards=False, official_serve=False, swing_reward_weight=0.0, moving_stop=False, moving_stop_speed=0.55, moving_stop_budget=(3.0, 5.0), moving_stop_event_weights=(0.1, 0.45, 0.3, 0.15), direction_reward_weight=0.0, stall_penalty=0.0, single_stance_weight=0.0, settle_weight=0.0, early_arrival_weight=0.0, velocity_tracking_weight=0.0, velocity_tracking_speed=0.4, velocity_tracking_gain=2.0, velocity_tracking_deadband=0.1, velocity_tracking_sigma=0.1, gait_clock=False, gait_frequency=(1.0, 2.0), gait_swing_weight=0.0, gait_swing_period=0.2), device="cpu", step_dt=0.02, physics_dt=0.001,
             hit_tail=5.0, sampler=None)
    NAMESPACE["_allocate_state"](env, 1, "cpu")
    ground = NS(data=NS(force_matrix_w=torch.zeros(1, 1, 1, 3)))
    env.scene = NS(env_origins=torch.zeros(1, 3), sensors={"racket_ground_contact_0": ground})
    env.robot = NS(data=NS(
        root_pos_w=torch.tensor([[0., 0., .7]]), root_lin_vel_w=torch.zeros(1, 3),
        root_ang_vel_w=torch.zeros(1, 3), projected_gravity_b=torch.tensor([[0., 0., -1.]]),
        body_pos_w=torch.tensor([[[.5, 0., 1.]]]),
        body_lin_vel_w=torch.tensor([[[2., 0., 1.]]]),
        body_quat_w=torch.tensor([[[1., 0., 0., 0.]]]),
    ))
    env.feet_sensor = NS(data=NS(force_matrix_w=torch.tensor([[[[0., 0., 10.]], [[0., 0., 10.]]]])))
    env.sweet_id = 0
    env.lesson = torch.tensor([5])
    env.lesson_table = NS(**{k: torch.zeros(16, dtype=torch.bool) for k in (
        "direction_required", "magnitude_required", "legal_required"
    )})
    env.strike_target[:] = torch.tensor([.5, 0., 1.])
    env.deadline[:] = 1.
    env.clock[:] = 1.
    env.command_budget[:] = 1.
    env.stable_time[:] = .3
    env.ready_seen[:] = True
    env.planned_commands[:] = 1
    env.issued_commands[:] = 1
    env.hit_command_slots[:, 0] = 1
    env.previous_potential[:] = 1.
    env.previous_racket_distance[:] = 0
    env.require_hit[:] = True
    env.hit_seen[:] = True
    env.hit_time[:] = 1.
    env.contact_count[:] = 1
    env.hit_event[:] = True
    env.contact_end_event[:] = True
    env.grounded_hit[:] = True
    env.hit_ready[:] = True
    env.target_delta_v[:] = torch.tensor([8., 0., 0.])
    env.hit_racket_normal[:] = torch.tensor([1., 0., 0.])
    env.hit_ball_local[:] = torch.tensor([0.03, 0., 0.])
    env.measured_impulse[:] = env.target_delta_v * .00519
    return env


def settle(env):
    env.clock[:] = 6.
    env.hit_event.zero_()
    env.contact_end_event.zero_()
    return NAMESPACE["update_task"](env)


def test_prepared_hit_receives_feedback_and_success_after_recovery():
    env = make_env()
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components[0, :2], torch.tensor([4., 8.]))
    settle(env)
    assert env.successful_commands.item() == 1
    settle(env)
    assert env.successful_commands.item() == 1  # 不能重复结算
    assert env.successful_command_slots[0].tolist() == [1, 0, 0]
    assert env.successful_hit_command_slots[0].tolist() == [1, 0, 0]


def test_unrequested_direction_and_magnitude_still_shape_the_quality_bonus():
    env = make_env()
    env.measured_impulse[:] = torch.tensor([0., 0., 2.3]) * .00519  # 停拍等球：冲量小且接近竖直
    NAMESPACE["update_task"](env)
    assert env.reward_components[0, 0] == 4
    assert 2. < env.reward_components[0, 1].item() < 3.
    settle(env)
    assert env.successful_commands.item() == 1  # 这门课不要求方向/大小，严格成功不变


def test_official_legal_serve_has_broad_quality_feedback_without_relaxing_success():
    def wrong_direction(official):
        env = make_env()
        env.lesson[:] = 11
        env.lesson_table = LESSONS_FILE.lesson_table("cpu")
        env.cfg.official_serve = official
        env.measured_impulse[:] = -env.target_delta_v * env.cfg.shuttle_mass  # 方向相反、大小正确
        NAMESPACE["update_task"](env)
        return env

    ordinary = wrong_direction(False)
    assert ordinary.reward_components[0, 1].item() == 0  # 旧窄核在 180° 误差时下溢
    official = wrong_direction(True)
    assert official.reward_components[0, 1].item() > 0.1  # 宽核仍提供非零改进信号
    assert official.direction_hit_commands.item() == 0
    settle(official)
    assert official.successful_commands.item() == 0  # 严格方向与合法成功门槛没有改变


def test_official_misoriented_face_gets_no_bonus_without_changing_strict_success():
    env = make_env()
    env.cfg.official_serve = True
    env.hit_racket_normal[:] = torch.tensor([0., 1., 0.])  # 有效法向与目标相差 90°
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components[0, :2], torch.zeros(2))
    settle(env)
    assert env.successful_commands.item() == 1  # 奖励新增朝向门槛，严格成功口径不变

    env = make_env()
    env.cfg.official_serve = True
    env.hit_racket_normal[:] = torch.tensor([0.5, math.sqrt(0.75), 0.])  # 60°：连续权重 0.5
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components[0, :2], torch.tensor([2., 4.]))

    env = make_env()
    env.cfg.official_serve = True
    env.hit_racket_normal[:] = torch.tensor([1., 0., 0.])
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components[0, :2], torch.tensor([4., 8.]))


def test_swing_quality_rewards_centered_face_and_physical_forward_speed():
    target = torch.tensor([[6.36867046, 0., 9.13669968]])
    incoming = torch.tensor([[0., 0., -4.29520893]])
    goal = target / target.norm(dim=-1, keepdim=True)
    desired_speed = (incoming * goal).sum(dim=-1, keepdim=True) + target.norm(dim=-1, keepdim=True) / 1.75
    ball = torch.zeros(3, 3)
    normal = torch.cat((goal, -goal, torch.tensor([[0., 1., 0.]])))
    offset = torch.cat((0.03 * goal, 0.03 * goal, torch.tensor([[0., .094, 0.]])))
    velocity = torch.cat((desired_speed * goal, desired_speed * goal, torch.tensor([[0., 0., 3.]])))
    quality = NAMESPACE["racket_swing_quality"](
        ball - offset, velocity, normal, ball, incoming.expand(3, -1), target.expand(3, -1)
    )
    torch.testing.assert_close(quality[0], quality[1])  # 另一面朝向球时等价
    assert quality[0].item() > 0.99
    assert quality[0].item() > quality[2].item() + 0.2


def test_official_edge_contact_gets_no_bonus_without_changing_strict_success():
    env = make_env()
    env.cfg.official_serve = True
    env.hit_ball_local[0] = torch.tensor([-0.009, 0.094, -0.053])  # O4/O5 的侧沿接触
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components[0, :2], torch.zeros(2))
    settle(env)
    assert env.positioned_hit_commands.item() == 1
    assert env.successful_commands.item() == 1  # 原严格位置阈值与成功判定不变

    env = make_env()
    env.cfg.official_serve = True
    env.hit_ball_local[0] = torch.tensor([0.03, 0.0, 0.0])  # 球心位于甜区正前方
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components[0, :2], torch.tensor([4., 8.]))


def test_resolved_shot_settles_early_once_stable_and_pulls_the_schedule_forward():
    env = make_env()
    env.next_command_time[:] = 1. + env.hit_tail + 4.
    env.window_end[:] = torch.inf
    for resolved, clock, stable_time, expected in (
        (False, 1.62, .3, False),  # 球还在飞
        (True, 1.5, .3, False),  # 截止后不足 0.6 s
        (True, 1.6, 0., False),  # 还没重新稳定
        (True, 1.62, .3, True),
    ):
        env.rule_resolved[:] = resolved
        env.clock[:] = clock
        env.stable_time[:] = stable_time
        env.hit_event.zero_()
        env.contact_end_event.zero_()
        NAMESPACE["update_task"](env)
        assert env.command_scored.item() == expected, (resolved, clock, stable_time)
    assert env.successful_commands.item() == 1
    torch.testing.assert_close(env.next_command_time, torch.tensor([1.62 + 4.]))
    assert torch.isinf(env.window_end).all()

    last = make_env()
    last.rule_resolved[:] = True
    last.clock[:] = 2.
    last.next_command_time[:] = torch.inf
    last.window_end[:] = 1. + last.hit_tail + 4.
    NAMESPACE["update_task"](last)
    torch.testing.assert_close(last.window_end, torch.tensor([2. + 4.]))
    assert torch.isinf(last.next_command_time).all()


def test_new_command_starts_with_clean_reward_accounting():
    env = make_env()
    env.fault_rewarded[:] = True
    env.legal_rewarded[:] = True
    env.contact_reward_paid[:] = 4.
    env.quality_reward_paid[:] = 8.
    env.clock[:] = env.next_command_time[:] = 10.
    env.planned_commands[:] = 2
    env.lesson_table = LESSONS_FILE.lesson_table("cpu")
    env.force_hit = False
    env.cfg.contact_warmup = False
    env._park_ball = env._send = env._sample_incoming = env._sample_impulse = lambda ids: None
    env._hold_duration = lambda ids: torch.full((len(ids),), 2.)
    NAMESPACE["_reveal_commands"](env)
    assert env.issued_commands.item() == 2
    assert not env.fault_rewarded.item() and not env.legal_rewarded.item()
    assert env.contact_reward_paid.item() == 0 and env.quality_reward_paid.item() == 0


def make_moving_stop_env():
    env = make_env()
    env.cfg.moving_stop = True
    env.cfg.contact_warmup = False
    env.cfg.official_serve = False
    env.force_hit = False
    env.lesson[:] = 3
    env.lesson_table = LESSONS_FILE.lesson_table("cpu")
    env.robot.data.root_pos_w[:] = torch.tensor([-3.0, 0.0, 0.7])
    env.clock[:] = env.next_command_time[:] = 1.0
    env.planned_commands[:] = 2
    env.issued_commands.zero_()
    aux = 3
    env.auxiliary_event[:] = aux
    env.moving_stop_opportunities[:] = 1
    env._park_ball = env._send = env._sample_incoming = env._sample_impulse = lambda ids: None
    env._hold_duration = lambda ids: torch.full((len(ids),), 2.0)
    return env


def test_moving_stop_interrupts_real_motion_without_resetting_body_history():
    env = make_moving_stop_env()
    env.q_history.fill_(0.37)
    env.a_history.fill_(-0.21)
    q_history, a_history = env.q_history.clone(), env.a_history.clone()

    NAMESPACE["_reveal_commands"](env)

    assert env.issued_commands.item() == 1
    assert env.recovery_command.item()  # 前置移动不进入严格成功分母
    assert not env.stop_command.item()
    assert 0.5 - 1e-6 <= env.initial_distance.item() <= 1.0 + 1e-6
    assert 3.0 <= env.command_budget.item() <= 5.0
    assert torch.isinf(env.next_command_time).all()
    torch.testing.assert_close(env.window_end, env.deadline + 0.3)

    env.clock[:] = 2.0
    env.robot.data.root_lin_vel_w[:] = torch.tensor([0.6, 0.0, 0.0])
    NAMESPACE["_schedule_moving_stop"](env)
    assert env.moving_stop_speed_reached.item() == 1
    torch.testing.assert_close(env.stop_start_speed, torch.tensor([0.6]))
    torch.testing.assert_close(env.next_command_time, env.clock)

    # 仿真已经把机器人走到新位置；切停止命令只写任务状态，不写回身体或历史。
    env.robot.data.root_pos_w[:] = torch.tensor([-2.7, 0.1, 0.7])
    NAMESPACE["_reveal_commands"](env)

    assert env.issued_commands.item() == 2
    assert env.stop_command.item() and not env.recovery_command.item()
    torch.testing.assert_close(env.stand_target, torch.tensor([[-2.7, 0.1]]))
    torch.testing.assert_close(env.initial_distance, torch.zeros(1))
    torch.testing.assert_close(env.q_history, q_history)
    torch.testing.assert_close(env.a_history, a_history)
    assert env.moving_stop_speed_reached.item() == 1  # 切换命令不重复计数


def test_moving_stop_requires_speed_before_deadline():
    env = make_moving_stop_env()
    NAMESPACE["_reveal_commands"](env)
    env.clock[:] = 2.0
    env.robot.data.root_lin_vel_w[:] = torch.tensor([0.54, 0.0, 0.0])
    NAMESPACE["_schedule_moving_stop"](env)
    assert env.moving_stop_speed_reached.item() == 0
    assert torch.isinf(env.next_command_time).all()

    env.robot.data.root_lin_vel_w[:] = torch.tensor([0.8, 0.0, 0.0])
    env.clock[:] = env.deadline + 0.01
    NAMESPACE["_schedule_moving_stop"](env)
    assert env.moving_stop_speed_reached.item() == 0  # 截止后才加速不算达到停车前提


def test_moving_stop_success_is_counted_only_after_actual_stable_stop():
    env = make_moving_stop_env()
    NAMESPACE["_reveal_commands"](env)
    env.clock[:] = 2.0
    env.robot.data.root_lin_vel_w[:] = torch.tensor([0.6, 0.0, 0.0])
    NAMESPACE["_schedule_moving_stop"](env)
    NAMESPACE["_reveal_commands"](env)
    env.robot.data.root_lin_vel_w.zero_()
    env.clock[:] = env.deadline + 0.3
    env.stable_time[:] = 0.3

    NAMESPACE["update_task"](env)

    assert env.successful_commands.item() == 1
    assert env.moving_stop_successes.item() == 1
    # 两次发行中前置移动被排除，停车命令保留完整成功/失败分母。
    assert env.issued_commands.item() - env.recovery_commands.item() == 1


def test_official_serve_overrides_random_command_and_uses_fixed_delta_v():
    env = make_env()
    env.clock.zero_()
    env.next_command_time.zero_()
    env.issued_commands.zero_()
    env.hit_command_slots.zero_()
    env.planned_commands.fill_(1)
    env.lesson_table = LESSONS_FILE.lesson_table("cpu")
    env.force_hit = True
    env.cfg.contact_warmup = False
    env.cfg.official_serve = True
    env.official_plan = NS(hit_time=torch.tensor(0.516), delta_v=torch.tensor([8.0, 0.0, 7.3]))
    env.recovery_command.fill_(True)
    env._park_ball = env._send = env._sample_incoming = env._sample_impulse = lambda ids: None
    env._hold_duration = lambda ids: torch.full((len(ids),), 2.0)

    NAMESPACE["_reveal_commands"](env)

    assert env.require_hit.item() and env.serve.item()
    assert not env.recovery_command.item()
    torch.testing.assert_close(env.deadline, torch.tensor([0.516]))
    torch.testing.assert_close(env.target_delta_v, env.official_plan.delta_v[None])
    assert env.hit_command_slots[0, 0].item() == 1


def test_official_legal_lesson_keeps_the_same_fixed_stand_and_strike_targets():
    env = make_env()
    env.lesson[:] = 11  # S4 原本有随机站位范围，official_serve 必须覆盖它
    env.clock.zero_()
    env.next_command_time.zero_()
    env.issued_commands.zero_()
    env.hit_command_slots.zero_()
    env.planned_commands.fill_(1)
    env.lesson_table = LESSONS_FILE.lesson_table("cpu")
    env.force_hit = True
    env.cfg.contact_warmup = False
    env.cfg.official_serve = True
    env.robot.data.root_pos_w[:] = torch.tensor([-2.95, 0.40, 0.7])
    env.official_plan = NS(hit_time=torch.tensor(0.516), delta_v=torch.tensor([8.0, 0.0, 7.3]))
    env._park_ball = env._send = env._sample_incoming = env._sample_impulse = lambda ids: None
    env._hold_duration = lambda ids: torch.full((len(ids),), 2.0)

    NAMESPACE["_reveal_commands"](env)

    torch.testing.assert_close(env.stand_target, torch.tensor([[-2.95, 0.40]]))
    torch.testing.assert_close(env.strike_target[0, :2], torch.tensor([-2.55, 0.0]))
    torch.testing.assert_close(env.initial_distance, torch.zeros(1))


def test_official_serve_delivers_exact_first_packet_without_delay_or_noise():
    env = make_env()
    env.cfg.official_serve = True
    env.lesson_table = LESSONS_FILE.lesson_table("cpu")
    env.packet_noise_scale = 1.0
    env.frontend = NAMESPACE["CommandFrontend"](1, "cpu")
    env._command_packet = lambda selected: NAMESPACE["_command_packet"](env, selected)
    env._deliver = lambda: NAMESPACE["_deliver"](env)
    ids = torch.tensor([0])

    NAMESPACE["_send"](env, ids)

    assert not env.pending_valid.item()
    assert env.frontend.task_id.item() == env.command_uid.item()
    torch.testing.assert_close(env.packet_noise, torch.zeros_like(env.packet_noise))
    torch.testing.assert_close(env.frontend.value, NAMESPACE["_command_packet"](env, ids))


def test_swing_motion_at_contact_does_not_void_a_prepared_hit():
    def contact(ready_seen=True, offset=0., tilt_degrees=0., official=False):
        env = make_env()
        env.cfg.official_serve = official
        env.hit_seen.zero_()
        env.hit_ready.zero_()
        env.contact_count.zero_()
        env.released[:] = True
        env.ready_seen[:] = ready_seen
        env.racket_sensor = NS(data=NS(force_matrix_w=torch.tensor([[[[2., 0., 0.]]]])))
        env.ball = NS(data=NS(root_pos_w=torch.tensor([[.5, 0., 1.]]), root_lin_vel_w=torch.zeros(1, 3)))
        env.robot.data.root_pos_w[:, 0] = offset
        env.robot.data.root_lin_vel_w[:] = torch.tensor([1., 0., 0.])  # 挥拍带动躯干
        env.robot.data.root_ang_vel_w[:] = torch.tensor([0., 0., 3.])
        radians = math.radians(tilt_degrees)
        env.robot.data.projected_gravity_b[:] = torch.tensor([[math.sin(radians), 0., -math.cos(radians)]])
        NAMESPACE["is_net_fault"] = lambda *_: torch.tensor([False])
        NAMESPACE["is_out_of_bounds"] = lambda *_: torch.tensor([False])
        NAMESPACE["observations"] = NS(foot_support=NAMESPACE["foot_support"])
        env.cfg.court = NS()
        NAMESPACE["_judge_ball"](env, torch.zeros(1, 3), torch.zeros(1, 3))
        assert env.hit_seen.item()
        return env.hit_ready.item()

    assert contact()
    assert not contact(ready_seen=False)  # 普通课仍要求此前已经稳定过
    assert contact(ready_seen=False, official=True)  # 官方开球只把实际姿态写入 hit_ready
    assert not contact(offset=.3)  # 离开站位
    assert not contact(tilt_degrees=20.)  # 躯干倾倒


def test_official_contact_reward_does_not_relax_strict_ready_requirement():
    official = make_env()
    official.cfg.official_serve = True
    official.ready_seen.zero_()
    official.robot.data.root_lin_vel_w[:] = torch.tensor([1.0, 0.0, 0.0])  # 挥拍时未形成 ready
    NAMESPACE["update_task"](official)
    assert official.reward_components[0, 0].item() == 4
    assert official.reward_components[0, 1].item() > 0
    official.robot.data.root_lin_vel_w.zero_()
    official.stable_time.fill_(0.29)
    official.ready_seen.zero_()
    settle(official)
    assert official.successful_commands.item() == 0  # 严格成功仍要求 ready_seen

    ordinary = make_env()
    ordinary.ready_seen.zero_()
    ordinary.robot.data.root_lin_vel_w[:] = torch.tensor([1.0, 0.0, 0.0])
    NAMESPACE["update_task"](ordinary)
    torch.testing.assert_close(ordinary.reward_components[0, :2], torch.zeros(2))


def test_unprepared_unsupported_or_high_serve_cannot_collect_contact_bonuses():
    for flag in ("hit_ready", "grounded_hit", "serve_fault"):
        env = make_env()
        getattr(env, flag)[:] = flag == "serve_fault"
        NAMESPACE["update_task"](env)
        torch.testing.assert_close(env.reward_components[0, :2], torch.zeros(2))
        settle(env)
        assert env.successful_commands.item() == 0
    assert env.reward_components[0, 2] == -4  # 违例在发生步处罚一次
    settle(env)
    assert env.reward_components[0, 2] == -4


def test_later_double_hit_revokes_paid_rewards_once():
    env = make_env()
    NAMESPACE["update_task"](env)
    assert env.reward_components[0, :2].sum() == 12
    env.hit_event.zero_()
    env.contact_end_event.zero_()
    env.double_fault[:] = True
    env.contact_count[:] = 2
    env.clock[:] = 1.04
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components[0, :3], torch.tensor([0., 0., -4.]))
    settle(env)
    torch.testing.assert_close(env.reward_components[0, :4], torch.tensor([0., 0., -4., -4.]))


def test_sustained_contact_is_not_a_completed_hit():
    env = make_env()
    env.contact_open[:] = True
    env.contact_end_event.zero_()
    NAMESPACE["update_task"](env)
    assert env.quality_reward_paid.item() == 0
    settle(env)
    assert env.successful_commands.item() == 0


def test_direction_magnitude_and_legal_conditions_remain_strict():
    for requirement in ("direction_required", "magnitude_required", "legal_required"):
        env = make_env()
        getattr(env.lesson_table, requirement)[5] = True
        if requirement == "direction_required":
            env.measured_impulse[:] = torch.tensor([0., .04, 0.])
        elif requirement == "magnitude_required":
            env.measured_impulse *= 2
        settle(env)
        assert env.successful_commands.item() == 0


def test_timing_boundary_is_symmetric_and_stable_late_in_an_episode():
    for deadline in (1., 120., 299.):
        for offset_ms in (-81, -80, 80, 81):
            env = make_env()
            env.deadline[:] = deadline
            env.hit_time[:] = deadline + offset_ms * env.physics_dt
            env.clock[:] = deadline + env.hit_tail
            NAMESPACE["update_task"](env)
            expected = int(abs(offset_ms) <= 80)
            assert env.successful_commands.item() == expected, (deadline, offset_ms)
            assert env.timely_hit_commands.item() == expected
            assert (env.contact_reward_paid.item() > 0) == bool(expected)


def test_direction_and_magnitude_boundaries_allow_roundoff_but_reject_real_excess():
    for angle in (10., 10.001):
        env = make_env()
        env.lesson_table.direction_required[5] = True
        radians = math.radians(angle)
        env.measured_impulse[:] = env.measured_impulse.norm(dim=-1)[:, None] * torch.tensor(
            [[math.cos(radians), math.sin(radians), 0.]]
        )
        settle(env)
        assert env.successful_commands.item() == int(angle == 10.)
        assert env.direction_hit_commands.item() == int(angle == 10.)
    for scale in (.8, 1.2, .799, 1.201):
        env = make_env()
        env.lesson_table.magnitude_required[5] = True
        env.measured_impulse *= scale
        settle(env)
        expected = int(scale in (.8, 1.2))
        assert env.successful_commands.item() == expected
        assert env.magnitude_hit_commands.item() == expected


def test_position_boundary_allows_world_coordinate_cancellation_but_rejects_excess():
    for x, expected in ((5.9, 1), (5.9001, 0)):
        env = make_env()
        env.hit_position_error[:] = (torch.tensor([x, 0., 1.]) - torch.tensor([5.75, 0., 1.])).norm()
        settle(env)
        assert env.successful_commands.item() == expected
        assert env.positioned_hit_commands.item() == expected


def test_exact_stability_tilt_limit_is_not_rejected_by_acos_roundoff():
    for angle, expected in ((15., 1), (15.001, 0)):
        env = make_env()
        radians = math.radians(angle)
        env.robot.data.projected_gravity_b[:] = torch.tensor([[math.sin(radians), 0., -math.cos(radians)]])
        settle(env)
        assert env.successful_commands.item() == expected


def test_readiness_at_a_long_episode_deadline_uses_the_same_clock_grid():
    env = make_env()
    env.require_hit[:] = False
    env.hit_seen[:] = False
    env.ready_seen[:] = False
    env.stable_time[:] = .28
    env.deadline[:] = torch.tensor(270.) + torch.tensor(5.)
    # One of the many pairs that differ when summed vs multiplied in float32.
    ticks = torch.arange(100000, 299000, 20)
    issued = ticks.float() * .001
    deadlines = issued + 2.
    clock = (ticks + 2000).float() * .001
    index = ((clock - deadlines) > 1e-6).nonzero()[0, 0]
    env.deadline[:] = deadlines[index]
    env.clock[:] = clock[index]
    NAMESPACE["update_task"](env)
    assert env.ready_seen.item()
    assert env.deadline_ready.item()


def trajectory_return(scenario, tail):
    """Controlled physical-state traces; equal stability except specified errors."""
    env = make_env()
    env.hit_tail = tail
    env.deadline[:] = env.command_budget[:] = 2.
    for name in ("hit_seen", "hit_event", "contact_end_event", "hit_ready", "grounded_hit", "ready_seen", "holding"):
        getattr(env, name).zero_()
    env.stable_time.zero_()
    env.contact_count.zero_()
    env.measured_impulse.zero_()
    discounted_return = 0.
    for step in range(1, round((2. + tail + .4) / env.step_dt) + 1):
        time = step * env.step_dt
        env.clock[:] = time
        env.hit_event.zero_()
        env.contact_end_event.zero_()
        env.robot.data.root_lin_vel_w.zero_()
        if scenario == "unprepared" and 1.98 <= time <= 2.:
            env.robot.data.root_lin_vel_w[:, 0] = .3
        if scenario != "miss" and step == 100:
            env.hit_seen[:] = env.hit_event[:] = env.contact_end_event[:] = True
            env.contact_count[:] = 1
            env.hit_time[:] = 2.
            env.hit_ready[:] = scenario != "unprepared"
            env.grounded_hit[:] = True
            env.measured_impulse[:] = env.target_delta_v * env.cfg.shuttle_mass
        if scenario == "net_fault" and step == round((2. + min(tail - .02, 2.)) / env.step_dt):
            env.net_fault[:] = True
        if scenario == "double_hit" and step == 110:
            env.double_fault[:] = True
            env.contact_count[:] = 2
        if scenario == "fall" and step == 110:
            env.robot.data.root_pos_w[:, 2] = .3
        _, fell = NAMESPACE["update_task"](env)
        discounted_return += .999 ** (step - 1) * float(env.step_task_reward[0])
        if fell.item():
            break
    return discounted_return, env.successful_commands.item()


def test_shot_reward_ranking_does_not_pay_failed_contact_for_extra_hold_time():
    for tail in (.6, 5.):
        outcomes = {name: trajectory_return(name, tail) for name in (
            "success", "miss", "unprepared", "net_fault", "double_hit", "fall"
        )}
        assert outcomes["success"][1] == 1
        assert all(outcomes[name][1] == 0 for name in outcomes if name != "success")
        clean_miss = outcomes["miss"][0]
        assert outcomes["success"][0] > clean_miss
        assert outcomes["unprepared"][0] <= clean_miss
        assert outcomes["net_fault"][0] < clean_miss
        assert outcomes["double_hit"][0] < clean_miss
        assert outcomes["fall"][0] < min(value[0] for name, value in outcomes.items() if name != "fall")


def test_strict_hold_metric_starts_after_hit_command_settlement():
    env = make_env()
    env.clock[:] = 1.2
    env.hit_time[:] = 1.
    env.command_scored[:] = False
    env.holding[:] = False
    env.contact_open[:] = False
    NAMESPACE["update_task"](env)
    assert env.holding.item()  # observation mode may recover during the shot tail
    assert env.hold_total_steps.item() == 0

    env.clock[:] = env.deadline + env.hit_tail
    NAMESPACE["update_task"](env)
    assert env.command_scored.item()
    assert env.hold_total_steps.item() == 1
    assert env.hold_good_steps.item() == 1

    # Later idle hold contributes normally; failed contact and clean miss share
    # the same post-settlement denominator.
    env.clock[:] += env.step_dt
    env.hit_seen.zero_()
    env.contact_count.zero_()
    NAMESPACE["update_task"](env)
    assert env.hold_total_steps.item() == 2


def test_recovery_command_does_not_receive_an_unavoidable_failure_penalty():
    env = make_env()
    env.recovery_command[:] = True
    env.require_hit[:] = False
    env.hit_seen[:] = False
    settle(env)
    assert env.reward_components[0, 3] == 0
    assert env.successful_commands.item() == 0


def test_landing_reward_is_immediate_and_not_repeated():
    env = make_env()
    env.legal_return[:] = True
    NAMESPACE["update_task"](env)
    assert env.reward_components[0, 2] == 4
    settle(env)
    assert env.reward_components[0, 2] == 4


def test_reward_breakdown_includes_the_fall_penalty():
    env = make_env()
    env.robot.data.root_pos_w[:, 2] = .3
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components.sum(dim=-1), env.step_task_reward)
    assert env.step_task_reward.item() < -39


def test_physics_contact_edges_count_once_and_flag_double_hit():
    env = make_env()
    env.hit_seen.zero_()
    env.hit_event.zero_()
    env.contact_count.zero_()
    env.released[:] = True
    env.racket_sensor = NS(data=NS(force_matrix_w=torch.tensor([[[[2., 0., 0.]]]])))
    env.ball = NS(data=NS(root_pos_w=torch.tensor([[.5, 0., 1.]]), root_lin_vel_w=torch.zeros(1, 3)))
    env.last_hitter[:] = -1
    env.next_hitter[:] = 0
    NAMESPACE["is_net_fault"] = lambda *_: torch.tensor([False])
    NAMESPACE["is_out_of_bounds"] = lambda *_: torch.tensor([False])
    NAMESPACE["observations"] = NS(foot_support=NAMESPACE["foot_support"])
    env.cfg.court = NS()
    env.physics_dt = .001
    zero = torch.zeros(1, 3)
    for _ in range(3):
        NAMESPACE["_judge_ball"](env, zero, zero)
    assert env.contact_count.item() == 1
    assert env.hit_ready.item()
    torch.testing.assert_close(env.hit_sweet_velocity, torch.tensor([[2., 0., 1.]]))
    torch.testing.assert_close(env.hit_racket_normal, torch.tensor([[1., 0., 0.]]))
    assert not env.double_fault.item()
    env.racket_sensor.data.force_matrix_w.zero_()
    NAMESPACE["_judge_ball"](env, zero, zero)
    assert env.contact_end_event.item()
    assert not env.contact_open.item()
    env.racket_sensor.data.force_matrix_w.fill_(2.)
    NAMESPACE["_judge_ball"](env, zero, zero)
    assert env.double_fault.item()
    assert env.rule_resolved.item()


def test_early_arrival_bonus_prefers_faster_real_moves_and_is_paid_once():
    def run(clock, weight=12., initial_distance=.5):
        env = make_env()
        env.cfg.early_arrival_weight = weight
        for name in ("require_hit", "hit_seen", "hit_event", "contact_end_event", "ready_seen", "holding", "command_scored"):
            getattr(env, name).zero_()
        env.contact_count.zero_()
        env.clock[:] = clock
        env.command_issue[:] = 0.
        env.deadline[:] = env.command_budget[:] = 2.
        env.initial_distance[:] = initial_distance
        NAMESPACE["update_task"](env)
        assert env.ready_seen.item()
        return env, env.step_task_reward.item()

    _, baseline = run(.5, weight=0.)
    early, early_reward = run(.5)
    _, late_reward = run(1.5)
    assert math.isclose(early_reward - baseline, 12. * (2. - .5) / 2., abs_tol=1e-6)
    assert early_reward > late_reward

    # ready_seen 已经置位后不能重复拿加速奖励。
    early.clock[:] += early.step_dt
    _, previous = NAMESPACE["update_task"](early)
    assert early.step_task_reward.item() < early_reward - 8.

    # 本来就在容差内的命令不拿这份奖励。
    _, trivial = run(.5, initial_distance=.2)
    _, trivial_baseline = run(.5, weight=0., initial_distance=.2)
    assert math.isclose(trivial, trivial_baseline, abs_tol=1e-6)


def test_moving_halfway_to_the_stand_target_pays_half_the_potential_weight():
    env = make_env()
    for name in ("require_hit", "hit_seen", "hit_event", "contact_end_event", "ready_seen", "holding", "command_scored"):
        getattr(env, name).zero_()
    env.contact_count.zero_()
    env.stable_time.zero_()
    env.stand_target[:] = torch.tensor([.25, 0.])  # 机器人在原点，离站位 0.25 m
    env.initial_distance[:] = .5
    env.previous_potential[:] = 0.
    env.deadline[:] = env.command_budget[:] = 2.
    env.command_issue[:] = 0.
    NAMESPACE["update_task"](env)
    # 势能从 0 到 0.5：得 0.5 × MOVE_POTENTIAL_WEIGHT；其余移动期项（截止前质量、节奏偏差）都是 1e-2 量级
    expected = .5 * NAMESPACE["MOVE_POTENTIAL_WEIGHT"]
    assert abs(env.reward_components[0, 4].item() - expected) < .02
    assert NAMESPACE["MOVE_POTENTIAL_WEIGHT"] >= 6.
    # 往回走同样的距离要原样扣回去，来回晃不能刷分
    env.robot.data.root_pos_w[:, 0] = -.25
    NAMESPACE["update_task"](env)
    assert abs(env.reward_components[0, 4].item()) < .04


def test_landing_after_a_real_step_is_rewarded_only_while_a_move_is_needed():
    def moving_env(distance=.3):
        env = make_env()
        env.cfg.step_reward_weight = 1.
        for name in ("require_hit", "hit_seen", "hit_event", "contact_end_event", "ready_seen", "holding", "command_scored"):
            getattr(env, name).zero_()
        env.contact_count.zero_()
        env.stand_target[:] = torch.tensor([distance, 0.])
        env.initial_distance[:] = distance
        env.previous_potential[:] = 1 - distance / max(distance, .5)  # 势能不变，只看落脚项
        env.deadline[:] = env.command_budget[:] = 2.
        return env

    def step(env, left_down):
        env.feet_sensor.data.force_matrix_w[0, 0, 0, 2] = 10. if left_down else 0.
        before = env.reward_components[0, 4].item()
        NAMESPACE["update_task"](env)
        return env.reward_components[0, 4].item() - before

    env = moving_env()
    for _ in range(10):  # 左脚离地 10 个控制步 = 0.2 s
        assert abs(step(env, False)) < .02
    gained = step(env, True)
    assert abs(gained - .15) < .02  # (0.2 − 0.05) s × 1.0
    assert env.foot_air_time[0].tolist() == [0., 0.]
    # 抖一下（1 个控制步）不算迈步
    step(env, False)
    assert abs(step(env, True)) < .02
    # 每条命令封顶
    env.step_reward_paid[:] = 2.95
    for _ in range(20):
        step(env, False)
    assert abs(step(env, True) - .05) < .02
    # 已在站位容差内：不给
    near = moving_env(distance=.15)
    for _ in range(10):
        step(near, False)
    step(near, True)
    assert near.step_reward_paid.item() == 0  # 其余移动期项（截止前稳定质量）在这里不为 0，只看落脚奖励


def test_fall_penalty_follows_the_config():
    for penalty in (40., 10.):
        env = make_env()
        env.cfg.fall_penalty = penalty
        env.robot.data.root_pos_w[:, 2] = .3
        NAMESPACE["update_task"](env)
        assert -penalty - 1 < env.reward_components[0, 4].item() < -penalty + 1


def move_command_env(distance=.4):
    """机器人在原点、离站位 distance、正在执行移动命令；势能项不变，只看新加的项。"""
    env = make_env()
    for name in ("require_hit", "hit_seen", "hit_event", "contact_end_event", "ready_seen", "holding", "command_scored"):
        getattr(env, name).zero_()
    env.contact_count.zero_()
    env.stand_target[:] = torch.tensor([distance, 0.])
    env.initial_distance[:] = distance
    env.previous_potential[:] = 1 - distance / max(distance, .5)
    env.deadline[:] = env.command_budget[:] = 2.
    return env


def shaping_after_step(env):
    before = env.reward_components[0, 4].item()
    NAMESPACE["update_task"](env)
    return env.reward_components[0, 4].item() - before


def test_direction_reward_follows_the_heading_of_motion_not_its_speed():
    for velocity, sign in (((.3, 0.), 1.), ((2., 0.), 1.), ((-.3, 0.), -1.), ((0., .3), 0.)):
        env = move_command_env()
        env.cfg.direction_reward_weight = 1.
        env.robot.data.root_lin_vel_w[:, :2] = torch.tensor(velocity)
        reference = move_command_env()
        reference.robot.data.root_lin_vel_w[:, :2] = torch.tensor(velocity)
        gained = shaping_after_step(env) - shaping_after_step(reference)
        assert abs(gained - sign * .02) < 1e-4, (velocity, gained)
    # 已到站位容差内：不给
    near = move_command_env(distance=.15)
    near.cfg.direction_reward_weight = 1.
    near.robot.data.root_lin_vel_w[:, 0] = .3
    reference = move_command_env(distance=.15)
    reference.robot.data.root_lin_vel_w[:, 0] = .3
    assert abs(shaping_after_step(near) - shaping_after_step(reference)) < 1e-6


def test_stall_penalty_applies_only_when_a_move_is_needed_and_the_robot_is_still():
    for distance, velocity, expected in ((.4, 0., -.02), (.4, .3, 0.), (.15, 0., 0.)):
        env, reference = move_command_env(distance), move_command_env(distance)
        env.cfg.stall_penalty = 1.
        for item in (env, reference):
            item.robot.data.root_lin_vel_w[:, 0] = velocity
        gained = shaping_after_step(env) - shaping_after_step(reference)
        assert abs(gained - expected) < 1e-4, (distance, velocity, gained)


def test_velocity_tracking_prefers_walking_toward_the_target_over_leaning_or_standing():
    gains = {}
    for velocity in (0., .06, .4, -.4):
        env, reference = move_command_env(), move_command_env()
        env.cfg.velocity_tracking_weight = 1.
        for item in (env, reference):
            item.robot.data.root_lin_vel_w[:, 0] = velocity
        gains[velocity] = shaping_after_step(env) - shaping_after_step(reference)
    # 目标在 +x 方向 0.4 m 处：参考速度 0.4 m/s；sigma 0.1 时站着约 0.2、倾身约 0.31、走对拿满
    assert abs(gains[.4] - .02) < 1e-5
    assert abs(gains[0.] - .02 * math.exp(-1.6)) < 1e-5
    assert gains[0.] < gains[.06] < gains[.4]
    assert gains[-.4] < gains[0.]
    # 已到站位容差内：不给
    near, reference = move_command_env(distance=.15), move_command_env(distance=.15)
    near.cfg.velocity_tracking_weight = 1.
    assert abs(shaping_after_step(near) - shaping_after_step(reference)) < 1e-6


def test_velocity_tracking_short_range_deceleration_profile_is_configurable():
    gains = {}
    for profile in ("default", "short_fast"):
        for velocity in (.3, .6):
            env, reference = move_command_env(distance=.25), move_command_env(distance=.25)
            env.cfg.velocity_tracking_weight = 1.
            env.cfg.velocity_tracking_speed = 1.2
            if profile == "short_fast":
                env.cfg.velocity_tracking_gain = 3.
                env.cfg.velocity_tracking_deadband = .05
            for item in (env, reference):
                item.robot.data.root_lin_vel_w[:, 0] = velocity
            gains[profile, velocity] = shaping_after_step(env) - shaping_after_step(reference)
    # 默认在 0.25 m 处要求 0.3 m/s；短距离曲线改为 0.6 m/s，两者都给满分 0.02。
    assert abs(gains["default", .3] - .02) < 1e-5
    assert abs(gains["short_fast", .6] - .02) < 1e-5
    assert gains["default", .3] > gains["default", .6]
    assert gains["short_fast", .6] > gains["short_fast", .3]


def test_single_stance_is_rewarded_every_step_by_the_shorter_of_the_two_feet_modes():
    env, reference = move_command_env(), move_command_env()
    env.cfg.single_stance_weight = 1.
    gains = []
    for step in range(30):
        for item in (env, reference):
            item.feet_sensor.data.force_matrix_w[0, 0, 0, 2] = 0. if step < 25 else 10.  # 左脚离地 25 步
        gains.append(shaping_after_step(env) - shaping_after_step(reference))
    # 第一步：右脚已着地 1 步、左脚腾空 1 步 → 0.02 s；之后逐步增长，0.4 s 封顶
    assert abs(gains[0] - .02 * .02) < 1e-5
    assert abs(gains[9] - .02 * .2) < 1e-5
    assert abs(gains[24] - .02 * .4) < 1e-5
    assert abs(gains[25]) < 1e-6  # 双脚着地不给


def test_settle_reward_pays_both_feet_down_inside_the_tolerance_only():
    gains = dict()
    cases = (("站住", .15, 0., True), ("踏步", .15, 0., False), ("滑动", .15, .25, True), ("未到", .4, 0., True))
    for name, distance, velocity, left_down in cases:
        env, reference = move_command_env(distance), move_command_env(distance)
        env.cfg.settle_weight = 2.
        for item in (env, reference):
            item.robot.data.root_lin_vel_w[:, 0] = velocity
            item.feet_sensor.data.force_matrix_w[0, 0, 0, 2] = 10. if left_down else 0.
        gains[name] = shaping_after_step(env) - shaping_after_step(reference)
    # 0.2 m 容差内双脚着地、不动：每秒 2 分，一步 0.04
    assert abs(gains["站住"] - .04) < 1e-6
    assert abs(gains["踏步"]) < 1e-6  # 有一只脚在空中不给
    assert abs(gains["滑动"] - .04 * math.exp(-1)) < 1e-6
    assert abs(gains["未到"]) < 1e-6  # 还没进容差不给


def test_survival_reward_is_paid_only_while_alive():
    env = make_env()
    env.cfg.survival_reward = .5
    reference = make_env()
    assert abs(shaping_after_step(env) - shaping_after_step(reference) - .5 * .02) < 1e-6
    fallen, fallen_reference = make_env(), make_env()
    fallen.cfg.survival_reward = .5
    for item in (fallen, fallen_reference):
        item.robot.data.root_pos_w[:, 2] = .3
    assert abs(shaping_after_step(fallen) - shaping_after_step(fallen_reference)) < 1e-6


def test_living_reward_is_clipped_at_zero_but_the_fall_penalty_still_applies():
    clip = NAMESPACE["clip_living_reward"]
    total = torch.tensor([-3., 2., -12., -8.])
    fell = torch.tensor([False, False, True, True])
    torch.testing.assert_close(clip(total, 10., fell), torch.tensor([0., 2., -10., -8.]))


def test_gait_clock_advances_only_while_moving_and_rewards_feet_lifted_in_their_window():
    env, reference = move_command_env(), move_command_env()
    env.cfg.gait_swing_weight = 1.
    for item in (env, reference):
        item.gait_frequency[:] = 1.
        item.gait_phase[:] = .23
        item.feet_sensor.data.force_matrix_w[0, 0, 0, 2] = 0.  # 左脚离地
    gained = shaping_after_step(env) - shaping_after_step(reference)
    assert env.gait_active.item()
    assert abs(env.gait_phase.item() - .25) < 1e-6  # 1 Hz × 20 ms
    assert abs(gained - .02) < 1e-6  # 左脚在 0.25±0.1 窗口内离地：每秒 1 分 × 20 ms
    # 左脚窗口外离地不给；右脚窗口（0.75±0.1）内右脚着地也不给
    env.gait_phase[:] = .48
    assert abs(shaping_after_step(env) - shaping_after_step(reference)) < 1e-6
    # 相位对 1 取余
    env.gait_phase[:] = .99
    NAMESPACE["update_task"](env)
    assert abs(env.gait_phase.item() - .01) < 1e-5
    # 到位（容差内）：时钟停，不给分
    near = move_command_env(distance=.15)
    near.cfg.gait_swing_weight = 1.
    near.gait_frequency[:] = 1.
    near.gait_phase[:] = .23
    near.feet_sensor.data.force_matrix_w[0, 0, 0, 2] = 0.
    NAMESPACE["update_task"](near)
    assert not near.gait_active.item()
    assert abs(near.gait_phase.item() - .23) < 1e-6
