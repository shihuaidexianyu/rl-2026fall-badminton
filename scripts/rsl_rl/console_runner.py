"""Reuse RSL-RL's terminal logging and checkpointing without a scalar file writer."""

from rsl_rl.runners import OnPolicyRunner


class _DiscardScalars:
    def add_scalar(self, *_args) -> None:
        """Discard the scalar already available in the runner's console output."""


class ConsoleOnPolicyRunner(OnPolicyRunner):
    def _prepare_logging_writer(self) -> None:
        if self.cfg.get("logger") == "neptune":
            super()._prepare_logging_writer()
            return

        self.logger_type = "console"
        self.writer = _DiscardScalars()
