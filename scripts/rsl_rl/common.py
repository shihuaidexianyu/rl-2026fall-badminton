"""RSL-RL API adapters shared by training and playback."""

import math
from importlib.metadata import version
from inspect import signature

from packaging.version import Version


def prepare_agent_cfg(cfg):
    """Migrate the Isaac Lab runner config when the installed release requires it."""
    installed_version = version("rsl-rl-lib")
    if Version(installed_version) < Version("3.0.1"):
        raise RuntimeError(f"RSL-RL >= 3.0.1 is required; found {installed_version}.")
    try:
        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    except ImportError:
        return cfg
    return handle_deprecated_rsl_rl_cfg(cfg, installed_version)


def load_weights(runner, checkpoint):
    """Load a native checkpoint without restoring training state for playback."""
    if "load_cfg" in signature(runner.load).parameters:
        runner.load(checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
    else:
        runner.load(checkpoint, load_optimizer=False)


def load_training_checkpoint(runner, checkpoint, reset_optimizer=False, learning_rate=None):
    """Resume actor-critic weights, optionally starting a fresh optimizer for a new task."""
    if learning_rate is not None and (not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("续训学习率必须是有限的正数")
    configured_learning_rate = runner.alg.learning_rate
    runner.load(checkpoint, load_optimizer=not reset_optimizer)

    if learning_rate is not None:
        effective_learning_rate = learning_rate
    elif reset_optimizer:
        effective_learning_rate = configured_learning_rate
    else:
        effective_learning_rate = runner.alg.optimizer.param_groups[0]["lr"]

    runner.alg.learning_rate = effective_learning_rate
    if not math.isclose(runner.alg.learning_rate, effective_learning_rate, rel_tol=0, abs_tol=0):
        raise ValueError(
            f"续训学习率 {effective_learning_rate:g} 超出算法允许范围；"
            f"实际值被限制为 {runner.alg.learning_rate:g}"
        )
    for group in runner.alg.optimizer.param_groups:
        group["lr"] = runner.alg.learning_rate
    runner.current_learning_iteration += 1
    return runner.alg.learning_rate
