"""Registered ball-preview operator for the official stateful TorchScript policy.

``stage4_policy`` imports this module while exporting. The generated official ``player_cfg`` imports it
before ``torch.jit.load`` so the serialized ``badmintonlab_be2e::preview_ball_trajectory`` call resolves.
CUDA float32 inputs use the repository's numerically validated fused Triton kernel; other inputs use the
scriptable export implementation. The operator remains inside the model's forward graph.
"""

from __future__ import annotations

import torch
from torch.library import Library

from . import ball_state as BS
from . import ball_triton as BT

PREVIEW_KEYS = (
    "p14",
    "t14",
    "p105",
    "v105",
    "t105",
    "p075",
    "t075",
    "land_p",
    "t_land",
    "landed",
    "crossed_out",
    "net_y_out",
    "net_z_out",
    "net_clear",
    "land_in_my",
    "land_in_opp",
)

_PREVIEW_LIB = Library("badmintonlab_be2e", "DEF")
_PREVIEW_LIB.define(
    "preview_ball_trajectory(Tensor pos, Tensor vel) -> "
    "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, "
    "Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
)


def _evaluate_preview(pos: torch.Tensor, vel: torch.Tensor) -> tuple:
    if pos.is_cuda and pos.dtype == torch.float32 and vel.dtype == torch.float32 and BT.HAS_TRITON:
        result = BT.triton_preview_ball_trajectory(pos, vel)
    else:
        result = BS.preview_ball_trajectory_export(pos, vel)
    return tuple(result[key] for key in PREVIEW_KEYS)


_PREVIEW_LIB.impl("preview_ball_trajectory", _evaluate_preview, "CUDA")
_PREVIEW_LIB.impl("preview_ball_trajectory", _evaluate_preview, "CPU")


def preview_ball_trajectory_op(pos: torch.Tensor, vel: torch.Tensor) -> dict[str, torch.Tensor]:
    """TorchScript-visible dict adapter around the registered fixed-schema operator."""
    values = torch.ops.badmintonlab_be2e.preview_ball_trajectory(pos, vel)
    return {
        "p14": values[0],
        "t14": values[1],
        "p105": values[2],
        "v105": values[3],
        "t105": values[4],
        "p075": values[5],
        "t075": values[6],
        "land_p": values[7],
        "t_land": values[8],
        "landed": values[9],
        "crossed_out": values[10],
        "net_y_out": values[11],
        "net_z_out": values[12],
        "net_clear": values[13],
        "land_in_my": values[14],
        "land_in_opp": values[15],
    }
