"""Pure end-to-end single-GRU policy package (``be2e_v3``).

Exports a single-file TorchScript ``V3EndToEndGRUPolicyExport`` containing ONLY
SE(2) coordinate normalization, frozen RunningMeanStd, a Skip-Proprioception +
GRUCell(256) backbone, and a unified 23-DoF MLP head (zero RK4 physics rollouts,
zero court-boundary constants, zero hand-coded let-go/latch gates).
"""

from .e2e_gru_policy import (
    AUX_TARGET_DIM,
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    PRIV_CRITIC_EXTRA_DIM,
    RAW_OBS_DIM,
    RunningMeanStd,
    V3EndToEndGRUCore,
    V3EndToEndGRUPolicyExport,
    V3PrivilegedCritic,
    export_v3_torchscript,
    preprocess_raw_115_to_140,
)

__all__ = [
    "AUX_TARGET_DIM",
    "E2E_ACTION_DIM",
    "E2E_FEAT_DIM",
    "PRIV_CRITIC_EXTRA_DIM",
    "RAW_OBS_DIM",
    "RunningMeanStd",
    "V3EndToEndGRUCore",
    "V3EndToEndGRUPolicyExport",
    "V3PrivilegedCritic",
    "export_v3_torchscript",
    "preprocess_raw_115_to_140",
]
