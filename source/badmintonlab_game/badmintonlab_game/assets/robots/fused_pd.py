"""融合PD与Booster速度限矩；保留PhysX和原延迟，使用Torch当前CUDA流。"""
import torch
import warp as wp

# 不允许FMA重排或近似数学改变原Torch逐算子的浮点运算顺序。
wp.set_module_options({'enable_backward': False, 'fast_math': False, 'fuse_fp': False})


@wp.kernel
def _pd_effort(
    target_q: wp.array2d(dtype=wp.float32),
    target_dq: wp.array2d(dtype=wp.float32),
    feedforward: wp.array2d(dtype=wp.float32),
    q: wp.array2d(dtype=wp.float32),
    dq: wp.array2d(dtype=wp.float32),
    kp: wp.array2d(dtype=wp.float32),
    kd: wp.array2d(dtype=wp.float32),
    vmax: wp.array2d(dtype=wp.float32),
    taumax: wp.array2d(dtype=wp.float32),
    denom: wp.array2d(dtype=wp.float32),
    computed: wp.array2d(dtype=wp.float32),
    applied: wp.array2d(dtype=wp.float32),
):
    i, j = wp.tid()
    position_error = target_q[i, j] - q[i, j]
    velocity_error = target_dq[i, j] - dq[i, j]
    effort = kp[i, j] * position_error + kd[i, j] * velocity_error + feedforward[i, j]
    computed[i, j] = effort
    speed_limit = vmax[i, j]
    limit = taumax[i, j]
    if wp.isfinite(speed_limit):
        linear = limit * (speed_limit - wp.abs(dq[i, j])) / denom[i, j]
        limit = wp.min(wp.max(linear, 0.0), limit)
        if wp.isnan(linear):
            limit = linear
    if speed_limit <= 0.0:
        limit = 0.0
    if wp.isnan(effort) or wp.isnan(limit):
        applied[i, j] = effort + limit
    else:
        applied[i, j] = wp.min(wp.max(effort, -limit), limit)


class FusedPD:
    """常量/输出的共享视图只建立一次；逐tick仅更新五个输入视图。"""

    def __init__(self, kp, kd, vmax, taumax, denom, computed, applied):
        self.computed, self.applied = computed, applied
        self._static = [wp.from_torch(tensor) for tensor in (kp, kd, vmax, taumax, denom, computed, applied)]

    def __call__(self, target_q, target_dq, feedforward, q, dq):
        dynamic = [wp.from_torch(tensor) for tensor in (target_q, target_dq, feedforward, q, dq)]
        wp.launch(_pd_effort, dim=q.shape, inputs=dynamic+self._static,
                  stream=wp.stream_from_torch(torch.cuda.current_stream(q.device)))


def compute_pd(target_q, target_dq, feedforward, q, dq, kp, kd, vmax, taumax, denom, computed, applied):
    """独立函数供数值测试使用，执行器复用FusedPD实例以减少Python包装。"""
    FusedPD(kp, kd, vmax, taumax, denom, computed, applied)(target_q, target_dq, feedforward, q, dq)
