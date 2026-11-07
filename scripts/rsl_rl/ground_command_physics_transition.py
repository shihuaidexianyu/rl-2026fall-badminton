"""首块持续保持训练完成后迁移物理版本，原样继承样本与课程上限。"""

from ground_persistent_gate import LESSONS, MAX_STEPS, SMOKE_STEPS, STEPS, UPDATES


def continuation_state(previous, completion, command):
    """仅接收首块的完整结束证据；不能把中途存档或预检模型当正式谱系。"""
    if (previous.get("scope") != "scratch_persistent_S0_S1_only"
            or previous.get("lineage") != "random_initialization_no_legacy_weights"
            or previous.get("initial_checkpoint") is not None
            or previous.get("policy_interface") != "persistent_hold_203_v1"
            or previous.get("max_new_environment_steps") != MAX_STEPS
            or previous.get("wall_seconds_cap") != 36 * 3600
            or previous.get("lesson_index") != 0
            or previous.get("lesson_counts") != [1] + [0] * (len(LESSONS) - 1)
            or previous.get("completed_blocks") not in (0, 1)
            or previous.get("results") != []
            or previous.get("environment_steps_this_queue") not in (SMOKE_STEPS, SMOKE_STEPS + STEPS)):
        raise RuntimeError("只允许接续原预算内、尚未晋级的正式首块S0_default")
    if (completion.get("state") != "completed" or completion.get("resume_source") is not None
            or completion.get("lineage_origin") != "random_initialization"
            or completion.get("policy_interface") != previous["policy_interface"]
            or completion.get("run_name") != previous.get("active_run")
            or completion.get("source_sha256") != previous["source_sha256"]
            or completion.get("environment_steps_this_process") != STEPS
            or completion.get("completed_updates_this_process") != UPDATES
            or command.get("expected_steps") != STEPS or command.get("resume_source") is not None
            or not completion.get("checkpoint")):
        raise RuntimeError("原首块结束hook/源码/步数/谱系不匹配，拒绝迁移")
    return {"initial_checkpoint": completion["checkpoint"],
            "lineage": "random_initialization_then_1ms_continuation",
            "environment_steps_this_queue": SMOKE_STEPS + STEPS,
            "completed_blocks": 1, "lesson_index": 0,
            "lesson_counts": [1] + [0] * (len(LESSONS) - 1),
            "prior_steps_separate": previous["prior_steps_separate"],
            "physics_transition": {"from_dt_s": .005, "to_dt_s": .001,
                                   "inherited_environment_steps": SMOKE_STEPS + STEPS,
                                   "source_sha256_before_transition": previous["source_sha256"],
                                   "checkpoint": completion["checkpoint"],
                                   "first_continuation_block": 2}}


def budgeted_updates(used, num_envs=32768):
    """迁移多一次预检仍不增加原样本预算；末块不足时缩短更新数。"""
    return min(UPDATES, max(0, (MAX_STEPS - used) // (num_envs * 24)))
