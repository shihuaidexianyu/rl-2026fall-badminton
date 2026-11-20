# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Register the badminton tasks with Gymnasium."""

from .direct import t1_be2e, t1_skill  # noqa: F401
from .manager_based import badmintonlab_game  # noqa: F401
