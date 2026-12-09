"""V2-Pro hierarchical badminton architecture (continuous RK4 intercept + dual-attractor body + 5Hz brain)."""

from .continuous_intercept import (
    INTERCEPT_Z_MAX,
    INTERCEPT_Z_MIN,
    L0_OBJ_DIM,
    TRAJ_STRIP_DIM,
    TRAJ_STRIP_OFFSETS,
    TRAJ_STRIP_STEPS,
    V2ProContinuousIntercept,
    compute_height_linked_pelvis_z,
    evaluate_continuous_intercept,
)
from .networks import (
    L2_BRAIN_ACT_DIM,
    L2_BRAIN_HIST_FRAMES,
    V2ProBrainMLP,
    V2ProStage2BActor,
    V2ProStage2BConfig,
)

__all__ = [
    "INTERCEPT_Z_MIN",
    "INTERCEPT_Z_MAX",
    "TRAJ_STRIP_OFFSETS",
    "TRAJ_STRIP_STEPS",
    "TRAJ_STRIP_DIM",
    "L0_OBJ_DIM",
    "V2ProContinuousIntercept",
    "compute_height_linked_pelvis_z",
    "evaluate_continuous_intercept",
    "L2_BRAIN_HIST_FRAMES",
    "L2_BRAIN_ACT_DIM",
    "V2ProStage2BConfig",
    "V2ProStage2BActor",
    "V2ProBrainMLP",
]
