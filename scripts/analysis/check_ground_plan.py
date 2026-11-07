"""复核地面指令方案的静态规格；不运行仿真，也不把静态通过当作开训通过。

先激活项目环境，在仓库根目录执行：
  python scripts/analysis/check_ground_plan.py
  python scripts/analysis/check_ground_plan.py --require-training-ready

第二种用法在尚无真实仿真证据时以2退出，避免自动化只凭静态检查开训。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = ROOT / "doc/21-地面指令控制完整训练方案.md"
SPECIFICATION = ROOT / "doc/方案/地面指令控制-v2.yaml"
TASK = ROOT / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game"
OLD_RESULTS = Path("/personal_fast_storage/badminton/results/queues/strike_direction_v2_20261106")


def parameter_count(dimensions):
    return sum((before + 1) * after for before, after in zip(dimensions, dimensions[1:]))


def motion_time(distance, acceleration, braking, maximum_speed):
    threshold = maximum_speed**2 / (2 * acceleration) + maximum_speed**2 / (2 * braking)
    if distance <= threshold:
        peak = math.sqrt(2 * distance / (1 / acceleration + 1 / braking))
        return peak / acceleration + peak / braking
    return maximum_speed / acceleration + maximum_speed / braking + (distance - threshold) / maximum_speed


def inspect_markdown(path):
    """检查表格列数及实际存在的相对链接，代码围栏内的文本除外。"""
    errors, widths, in_code = [], [], False
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
            widths = []
            continue
        if in_code:
            continue
        if line.strip().startswith("|"):
            width = len(re.split(r"(?<!\\)\|", line.strip())) - 2
            if widths and widths[-1] != width:
                errors.append(f"{path.name}:{number} 表格列数变化 {widths[-1]}→{width}")
            widths.append(width)
        else:
            widths = []
        for link in re.findall(r"\]\(([^)]+)\)", line):
            if link.startswith(("#", "http://", "https://", "app://")):
                continue
            target = link.split("#", 1)[0].strip("<>")
            if target and not (path.parent / target).exists():
                errors.append(f"{path.name}:{number} 链接不存在 {target}")
    return errors


def validate():
    spec = yaml.safe_load(SPECIFICATION.read_text())
    document = DOCUMENT.read_text()
    checks = []

    def check(name, passed, detail=None):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    def mixture(name, values):
        if isinstance(values, dict):
            values = list(values.values())
        check(name, all(0 <= value <= 1 for value in values) and math.isclose(sum(values), 1), values)

    policy, timing, env = spec["policy"], spec["timing"], spec["environment"]
    resources, budget, acceptance = spec["resources"], spec["budget"], spec["acceptance"]
    check("规格仍明确为设计，非现有任务配置", spec["status"] == "design_only")
    actor_fields = [2, 3, 3, 3, 3, 3, 3, 69, 23, 69, 2, 3, 3, 3, 2, 3, 1, 3, 1]
    check("Actor字段维数", sum(actor_fields) == policy["actor_dim"] == 202, actor_fields)
    check("新增Critic特权维数", sum([9, 4, 5, 5, 3, 4]) == policy["new_critic_extra_dim"] == 30)
    check("Critic总维数", policy["critic_dim"] == policy["actor_dim"] + policy["existing_critic_extra_dim"] + policy["new_critic_extra_dim"] == 237)
    check("Actor均值网络参数", parameter_count([policy["actor_dim"], *policy["actor_hidden"], policy["action_dim"]]) == 533783)
    check("Critic网络参数", parameter_count([policy["critic_dim"], *policy["critic_hidden"], 1]) == 900097)
    check("控制和物理步长", math.isclose(policy["control_dt_s"], 4 * policy["physics_dt_s"]) and policy["control_dt_s"] == .02)
    check("历史时刻", policy["history_control_offsets"] == [0, 1, 5])
    normalizer = policy["normalization"]
    check("归一化逐通道且冻结需覆盖检查", normalizer["type"] == "per_channel_masked" and normalizer["freeze_requires_channel_coverage_check"])
    check("无效通道不用S0零方差", normalizer["inactive_command_and_ball_channels"] == "fixed_scale_identity_or_full_domain_calibration")
    check("逻辑和单位向量恒等处理", normalizer["logical_and_unit_vector_channels"] == "identity")

    for stage in spec["stages"]:
        mixture(f"任务混合_{stage['id']}", stage["tasks"])
    check("课程S0到S8连续", [stage["id"] for stage in spec["stages"]] == [f"S{i}" for i in range(9)])
    check("每路线阶段预算48块", sum(stage["cap_blocks"] for stage in spec["stages"]) == budget["max_blocks_each_route"] == 48)
    for name in ("position", "height", "distance"):
        mixture(f"环境混合_{name}", env[f"{name}_mixture"])
    mixture("来球混合", env["final_ball_mixture"])
    mixture("噪声等级混合", spec["noise"]["final_mixture"])
    mixture("噪声相关形式混合", spec["noise"]["noise_form_mixture"])
    mixture("时间宽范围混合", timing["budget_mixture"])
    mixture("B前置课保留比例", [spec["continuation_retention"]["old_impulse_fraction"], spec["continuation_retention"]["current_stage_tasks_scale"]])
    check("B前置课范围", spec["continuation_retention"]["early_stage_ids"] == [f"S{i}" for i in range(5)])
    for stage in spec["stages"][:5]:
        current = spec["continuation_retention"]["current_stage_tasks_scale"]
        retained = spec["continuation_retention"]["old_impulse_fraction"]
        check(f"B实际任务混合_{stage['id']}", math.isclose(sum(stage["tasks"].values()) * current + retained, 1))

    margin = env["initial_center_margin_m"]
    length = env["court_half_length_m"] - 2 * margin
    width = 2 * env["singles_half_width_m"] - 2 * margin
    maximum = math.hypot(length, width)
    check("实际最大距离与距离档一致", math.isclose(maximum, env["distance_bins_m"][-1][-1]), maximum)
    grid_x, grid_y = env["position_grid"]
    check("36位置格分为16内部16边缘4角", (grid_x - 2) * (grid_y - 2) == 16 and 2 * (grid_x + grid_y - 4) == 16)
    bins = env["height_bins_m"]
    check("高度档无缝且涵盖目标域", bins[0][0] == env["minimum_hit_height_m"] and bins[-1][1] == env["maximum_ready_height_m"] and all(a[1] == b[0] for a, b in zip(bins, bins[1:])))
    check("不改比赛物理、不练跳击/边界战术", not env["change_competition_physics"] and not env["train_jump_strike"] and not env["train_boundary_tactics"])
    check("网碰撞继承风险明确列入验证", env["restore_and_probe_official_net_collision"] and "FootworkEnvCfg.__post_init__" in document)
    check("高点必须实测", env["ready_height_requires_dynamic_validation"])
    check("禁止未来预测真值进入Actor", not spec["noise"]["forecast_oracle_allowed"] and "scheduled_ball_position" in document)

    example = timing["theoretical_example_not_robot_limit"]
    acceleration, braking, speed = (example[key] for key in ("acceleration_mps2", "braking_mps2", "speed_mps"))
    breakpoint = speed**2 / (2 * acceleration) + speed**2 / (2 * braking)
    check("三角/梯形参考时间连续", abs(motion_time(breakpoint - 1e-8, acceleration, braking, speed) - motion_time(breakpoint + 1e-8, acceleration, braking, speed)) < 1e-6)
    theoretical_rows = []
    for distance in (.5, 1, 1.5, 3, 5, maximum):
        motion = motion_time(distance, acceleration, braking, speed)
        arrival = motion + example["response_s"]
        theoretical_rows.append({"distance_m": distance, "motion_s": motion, "arrival_s": arrival, "including_hold_s": arrival + timing["ready_hold_s"]})
    check("理论时间示例与Markdown一致", all(f"{row['motion_s']:.2f}s|{row['arrival_s']:.2f}s|{row['including_hold_s']:.2f}s" in document for row in theoretical_rows), theoretical_rows)
    check("时间示例不冒充测量或极限", not timing["parameters_measured"] and timing["live_calibration_required"] and "不是T1实测值或速度保证" in document)

    bootstrap = timing["unverified_frontier_bootstrap"]
    knots = bootstrap["distance_knots_m"]
    check("无T95发行距离表有序且覆盖最大距离", all(a < b for a, b in zip(knots, knots[1:])) and math.isclose(knots[-1], maximum))
    for key in ("fast_candidate_s", "medium_s", "slow_s"):
        values = bootstrap[key]
        check(f"无T95表_{key}", len(values) == len(knots) and all(0 < value <= timing["maximum_move_task_budget_s"] for value in values) and all(a <= b for a, b in zip(values, values[1:])), values)
    check("无T95快中慢严格有序", all(a < b < c for a, b, c in zip(bootstrap["fast_candidate_s"], bootstrap["medium_s"], bootstrap["slow_s"])))
    mixture("无T95时发行比例", bootstrap["task_mixture_before_frontier"])
    check("未标定时依旧从早期包含短预算", bootstrap["task_mixture_before_frontier"] == {"fast_candidate": .1, "medium": .35, "slow": .55})
    check("未标定时启边界的样本/成功门槛", bootstrap["minimum_complete_trials_to_add_boundary"] == 128 and bootstrap["minimum_medium_slow_success_to_add_boundary"] == .8)
    check("启动表20ms插值且候选不冒称T95", bootstrap["interpolation"] == "linear_then_ceil_to_control_dt" and bootstrap["measured_frontier_required_to_label_reliable"])
    exam = timing["exam_timing"]
    check("A/B冻结共同绝对时间考试", exam["shared_reference_snapshot_before_formal_training"] and exam["store_absolute_seconds_per_trial"] and exam["final_manifest_frozen_before_formal_training"] and exam["same_manifest_sha256_for_both_routes"] and not exam["runtime_lookup_route_T95"])
    check("空慢区间有显式回退和缺口报告", timing["empty_slow_interval_fallback"]["still_empty"] == "report_uncovered_and_train_neighbor_cells" and "[max(T95+0.5s,0.8*T_cap),T_cap]" in document)
    maximum_planned_sequence = 3 * (timing["maximum_move_task_budget_s"] + timing["extra_strike_preparation_s_initial"] + env["hit_recovery_s"]) + 2 * max(env["sequence_gap_after_recovery_s"])
    check("长预算不会被行政上限截断", timing["maximum_move_task_budget_s"] + env["hit_recovery_s"] + timing["extra_strike_preparation_s_initial"] < env["hard_physics_timeout_s"] and maximum_planned_sequence < env["sequence_hard_timeout_s"], {"maximum_planned_sequence_s": maximum_planned_sequence, "sequence_cap_s": env["sequence_hard_timeout_s"]})
    check("宽快慢有行为验收而非只看等候", "不能只有等待时间改变" in document and "0.5m约2s称为快档过于保守" in document)

    rewards = spec["rewards"]
    check("球拍项锚定收到的预约并整任务封顶", rewards["racket_window_anchor"] == "currently_received_appointment" and rewards["racket_shaping_lifetime_cap_per_task"] == rewards["racket_shaping_cap"] == 2 and "预约点或时刻修正不会重置已积累额度" in document)
    check("奖励事件积分单位和接触去重明确", "该次积分奖励/dt" in document and "仅在首次接触段关闭时发出一次质量奖励" in document)
    check("终止bootstrap和最后观测规则明确", "真实任务成功/失败终止均不bootstrap" in document and "不用重置后的观测当最后观测" in document)
    check("失败分母和恢复保留", "全部计划试次包括途中过早终止" in document and env["hit_recovery_s"] == .7)
    check("准备窗口与成功标准一致", acceptance["ready_continuous_s"] == timing["ready_hold_s"] == .3 and acceptance["pre_strike_ready_window_end_s"] == -.15)
    for profile in resources["candidate_profiles"]:
        samples = profile["envs_each"] * spec["ppo"]["rollout_steps"]
        check(f"每进程每块环境步_{profile['name']}", samples * profile["iterations_per_block_each"] == resources["environment_steps_per_block"])
        check(f"每小批样本_{profile['name']}", samples / profile["minibatches_each"] == spec["ppo"]["minibatch_samples"])
        check(f"进程限制_{profile['name']}", profile["processes"] <= resources["max_active_simulation_processes"])
    total_steps = len(budget["routes"]) * budget["max_blocks_each_route"] * resources["environment_steps_per_block"]
    check("正式双路线总步数", total_steps == 18874368000)
    check("预热预算计入块并可整轮执行", all(spec["ppo"]["critic_only_warmup_rollout_samples_on_change"] % (p["envs_each"] * spec["ppo"]["rollout_steps"]) == 0 for p in resources["candidate_profiles"]))
    check("最终考试12544试次", sum([512, 3072, 2048, 3072, 2048, 1024, 768]) == budget["final_eval_trials_each_seed"] == 12544)
    check("训练开发最终seed分离", len(set([*budget["training_seeds_initial"].values(), *budget["development_eval_seeds"], *budget["final_eval_seeds"]])) == 6)
    check("两类零失败置信区间不混用", "0/512" in document and "Clopper–Pearson" in document and "Wilson" in document)
    for path in (DOCUMENT, ROOT / "doc/20-全场限时移动与高点击球方案.md", ROOT / "doc/22-训练方案复审与开训检查.md", ROOT / "doc/README.md"):
        errors = inspect_markdown(path)
        check(f"Markdown表格和相对链接_{path.name}", not errors, errors)

    # 只检查已存在的本地历史产物，不触碰GPU或启动训练。
    import torch

    old = json.loads((OLD_RESULTS / "final_unseen_seed.json").read_text())
    checkpoint = Path(old["checkpoint"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    actor_parameters = sum(t.numel() for key, t in state.items() if key.startswith("actor."))
    check("历史checkpoint的202维Actor及参数量", state["actor.0.weight"].shape == (512, 202) and actor_parameters == 533783)
    check("历史checkpoint的207维Critic", state["critic.0.weight"].shape == (1024, 207))
    metrics = old["metrics"]
    check("历史最终失败分母与成绩可复现", metrics["trials"] == metrics["hit_trials"] + metrics["old_trials"] == 768 and metrics["hit_trials"] == 558 and math.isclose(metrics["task_success_rate"], 536 / 558))

    planned = [TASK / f"ground_command_{suffix}.py" for suffix in ("env", "env_cfg", "curriculum", "terms", "sampling")]
    planned += [ROOT / "scripts/rsl_rl" / name for name in ("ground_command_transfer.py", "check_ground_command.py", "queue_ground_command.py")]
    missing = [str(path.relative_to(ROOT)) for path in planned if not path.is_file()]
    specification_passed = all(item["passed"] for item in checks)
    report = {
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "仅检查设计、离线公式和既有模型证据；不执行新环境仿真，不证明开训就绪",
        "check_count": len(checks),
        "checks": checks,
        "all_passed": specification_passed,
        "specification_checks_passed": specification_passed,
        "implementation": {"planned_file_count": len(planned), "missing_files": missing, "all_files_present": not missing},
        "runtime_validation": "not_performed_by_this_script",
        "formal_training_ready": False,
        "training_blockers": ["新环境/共享接口/迁移/评测/队列尚未完成" if missing else "文件存在仍须核验功能与任务注册", "尚无当前接口与配置下的真实仿真、计分及迁移证据", "尚无当前任务的动态时间/高点校准、学习及资源试跑产物", "尚无双方共享并冻结的实际考试manifest"],
        "environment_steps_96_blocks": total_steps,
        "files_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (DOCUMENT, SPECIFICATION, Path(__file__))},
        "historical_baseline_checkpoint": str(checkpoint),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parent / "results/diagnostics/ground_plan_20261107/validation.json")
    parser.add_argument("--require-training-ready", action="store_true")
    args = parser.parse_args()
    report = validate()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(args.out)
    failed = [item["name"] for item in report["checks"] if not item["passed"]]
    print(json.dumps({"specification_checks": report["check_count"], "specification_passed": report["specification_checks_passed"], "failed": failed, "missing_implementation_files": len(report["implementation"]["missing_files"]), "formal_training_ready": report["formal_training_ready"], "report": str(args.out)}, ensure_ascii=False, indent=2))
    if failed:
        raise SystemExit(1)
    if args.require_training_ready and not report["formal_training_ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
