"""到位后的继续行动：只依赖 PyTorch 的计分函数，供训练和边界测试共用。"""



def early_ready_score(success, lead, budget, window):
    """成功才给提前分；扣除本来必须满足的窗口，按可用提前时间归一化，范围 [0, 1]。"""
    available = (budget - window).clamp(min=1.0e-6)
    return success.float() * ((lead - window) / available).clamp(min=0.0, max=1.0)


def paired_success(first_ok, second_ok, active):
    """两次均成功且确实是连续任务才得分；失败的第一段不能被第二段补成成功。"""
    return first_ok & second_ok & active


def early_ready_reward(env):
    return env.early_score / env.step_dt


def sequence_reward(env):
    return env.sequence_event.float() / env.step_dt
