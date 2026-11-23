"""Reuse RSL-RL's terminal logging and checkpointing with console or SwanLab scalar output."""

from __future__ import annotations

from rsl_rl.runners import OnPolicyRunner


class _DiscardScalars:
    def add_scalar(self, *_args) -> None:
        """Discard the scalar already available in the runner's console output."""


class ConsoleOnPolicyRunner(OnPolicyRunner):
    def _prepare_logging_writer(self) -> None:
        logger = self.cfg.get("logger")
        if logger == "neptune":
            super()._prepare_logging_writer()
            return
        if logger == "swanlab":
            from badmintonlab_game.be2e.swanlab_logger import create_swanlab_writer

            self.logger_type = "swanlab"
            self.writer = create_swanlab_writer(log_dir=self.log_dir, runner_cfg=self.cfg)
            return

        self.logger_type = "console"
        self.writer = _DiscardScalars()

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        if self.logger_type == "swanlab" and locs["ep_infos"]:
            from badmintonlab_game.be2e.telemetry import aggregate_rollout_logs

            # Upstream only visits keys from the first info dict. Shot and subtask metrics
            # may first appear much later in this rollout.
            locs = {**locs, "ep_infos": [aggregate_rollout_logs(locs["ep_infos"], self.device)]}
        super().log(locs, width=width, pad=pad)
        if getattr(self, "logger_type", None) != "swanlab":
            return
        # Read the live optimizer/environment snapshot once per iteration, after the base logger has
        # updated wall time and sample counts. Telemetry is diagnostic only and must never kill PPO.
        try:
            from badmintonlab_game.be2e.telemetry import collect_live_metrics

            metrics = collect_live_metrics(
                self.env,
                self.alg,
                locs,
                total_time_s=self.tot_time,
                total_samples=self.tot_timesteps,
            )
            for tag, value in metrics.items():
                self.writer.add_scalar(tag, value, locs["it"])
            flush = getattr(self.writer, "flush", None)
            if callable(flush):
                flush()
        except Exception as exc:
            if not getattr(self, "_telemetry_warning_printed", False):
                self._telemetry_warning_printed = True
                print(f"[Telemetry] collection disabled after {type(exc).__name__}: {exc}", flush=True)

    def _finish_swanlab(self, state: str, error: str | None = None) -> None:
        if getattr(self, "logger_type", None) == "swanlab" and self.writer is not None:
            self.writer.finish(state=state, error=error)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        # The be2e entry points catch exceptions and use os._exit, which bypasses SwanLab's atexit
        # hooks. Finish explicitly so the dashboard never leaves a completed/crashed run "running".
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len=init_at_random_ep_len)
        except KeyboardInterrupt as exc:
            self._finish_swanlab("aborted", str(exc) or "KeyboardInterrupt")
            raise
        except BaseException as exc:
            self._finish_swanlab("crashed", f"{type(exc).__name__}: {exc}"[:4000])
            raise
        else:
            self._finish_swanlab("success")
