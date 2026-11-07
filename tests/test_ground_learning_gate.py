"""队列关键安全条件：严格逐题门槛、独立考试、S0回退和预算。"""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gate", Path(__file__).resolve().parents[1] / "scripts/rsl_rl/ground_command_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def exam():
    return {"checks": {"function_checks_passed": True}, "zero_action_diagnostic": False,
            "metrics": {"trials": 2048, "success_rate": 1., "fall_rate": 0., "unfinished_rate": 0.,
                        "timeout_rate": 0., "kind_0_trials": 400, "kind_0_success_rate": 1.},
            "groups": {"start_cell": {str(i): {"trials": 32, "success_rate": 1.} for i in range(36)},
                       "move_category": {str(i): {"trials": 100, "success_rate": 1.} for i in range(3)},
                       "move_direction": {str(i): {"trials": 100, "success_rate": 1.} for i in range(8)}}}


def test_no_promotion_from_training_log_or_incomplete_exam():
    assert not gate.exam_passes({"Ground/success": 1.})
    data = exam()
    data["metrics"]["unfinished_rate"] = 1 / 2048
    assert not gate.exam_passes(data)
    data = exam()
    del data["groups"]["start_cell"]["35"]
    assert not gate.exam_passes(data)
    data = exam()
    data["groups"]["move_category"]["0"]["success_rate"] = .50
    assert not gate.exam_passes(data, stage=1)


def test_S0_requires_independent_and_long_hold_then_S1_retention():
    good = exam()
    assert gate.next_lesson(2, good)[0] == 2
    assert gate.next_lesson(2, good, good)[0] == 2
    long = {**good, "exam_config": {"hold_time": [20, 20]}}
    assert gate.next_lesson(2, good, good, long)[0] == 3
    assert gate.next_lesson(3, good, good)[0] == 3
    assert gate.next_lesson(3, good, good, retention=good)[0] == 4
    failed = exam()
    failed["metrics"]["success_rate"] = .90
    assert gate.next_lesson(3, good, good, retention=failed) == (2, "S0_retention_failed")
    assert gate.next_lesson(5, good, good, retention=good)[0] == 6


def test_budget_keeps_old_spend_and_counts_warmup_and_smoke():
    assert sum(lesson["cap"] for lesson in gate.LESSONS) == gate.MAX_BLOCKS
    assert gate.STEPS_PER_BLOCK == 196608000
    assert gate.SMOKE_STEPS == 196608
    assert gate.PRIOR_STEPS + gate.MAX_BLOCKS * gate.STEPS_PER_BLOCK + gate.SMOKE_STEPS < 48 * gate.STEPS_PER_BLOCK
    # 0次摔倒也必须显示有限样本上界。
    assert 0 < gate.wilson(0, 2048)[1] < .005
