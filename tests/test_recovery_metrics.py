"""首试次分母、奖励抵消与资源报告的独立离线测试，不启动Isaac。"""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("_recovery_metrics_test", ROOT/"scripts/rsl_rl/recovery_metrics.py")
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)
NAMES = ("hold", "potential", "event", "failure", "regular")


def evidence():
    """每窗一对成败路径，末尾故意混入强力组下一试次的大额奖励。"""
    trace = np.zeros((6, 8, 6+len(NAMES)))
    starts = np.ones(8, dtype=int)
    rows = []
    for w, window in enumerate(metrics.WINDOWS):
        for offset, group in enumerate(("normal", "strong_force")):
            i = 2*w+offset
            trace[:, i, 0] = [0, 1, 2, 3, 4 if offset == 0 else 3, 5]
            trace[:, i, 1] = 1
            trace[:, i, 2] = window*50
            trace[:, i, 3] = np.arange(1, 7)*.02
            trace[:, i, 4] = [-1, -1, 3, 3, 3, 3]
            trace[:, i, 5] = [1, 1, 0, 0, int(offset == 0), 1]
            trace[[0, 1], i, 6] = .02
            trace[2, i, 7] = 3.
            trace[4, i, 7] = -3.
            trace[2:5, i, 10] = -.1
            if offset == 0:
                trace[4, i, 8] = 6.
                trace[5, i, 6] = .02
            else:
                trace[4, i, 9] = -4.
                trace[5, i, 1] = 2
                trace[5, i, 3] = .02
                trace[5, i, 6] = 100.
            rows.append(dict(id=i, trial_id=1, pair_id=w, diagnostic_group=group,
                sent=True, events=[dict(success=offset == 0)], reason=0 if offset == 0 else 4,
                elapsed_s=.12 if offset == 0 else .10, success=offset == 0,
                unfinished=False, administrative_truncation=False))
    return trace, starts, rows


class RewardSummaryTests(unittest.TestCase):
    def test_window_denominator_and_next_trial_exclusion(self):
        trace, starts, _ = evidence()
        summary = metrics.reward_summary(trace, NAMES, starts, require_windows=True)
        for window in ("6", "20", "60", "120"):
            with self.subTest(window=window):
                item = summary[window]
                self.assertEqual(item["_coverage"]["sampled_environments"], 2)
                self.assertEqual(item["_coverage"]["environment_steps"], 11)
                hold = item["episode"]["hold"]
                self.assertAlmostEqual(hold["sum"], .10)
                self.assertAlmostEqual(hold["per_episode_mean"], .05)
                self.assertEqual(hold["per_episode_count"], 2)
                self.assertEqual(hold["count"], 11)
                self.assertAlmostEqual(item["STABLE_CONFIRM"]["event"]["per_episode_mean"], 3.)
        json.dumps(summary, allow_nan=False)

    def test_discount_origins_and_pulse_exclusion(self):
        trace, starts, _ = evidence()
        summary = metrics.reward_summary(trace, NAMES, starts)
        item = summary["6"]
        self.assertAlmostEqual(item["episode"]["hold"]["discounted_sum"], .02*(2+2*.999+.999**5))
        self.assertAlmostEqual(item["observation"]["hold"]["discounted_sum"], .02*.999**2)
        self.assertAlmostEqual(item["PERTURB"]["potential"]["sum"], 6.)
        self.assertEqual(item["observation"]["potential"]["sum"], -6.)
        self.assertEqual(item["observation"]["hold"]["discount_origin"], "push_end")
        self.assertEqual(item["WAIT"]["hold"]["discount_origin"], "reset")

    def test_quantiles_and_per_second_have_physical_units(self):
        trace, starts, _ = evidence()
        hold = metrics.reward_summary(trace, NAMES, starts)["6"]["PRE_STABLE"]["hold"]
        self.assertAlmostEqual(hold["per_second_mean"], 1.)
        self.assertAlmostEqual(hold["p05"], .02)
        self.assertAlmostEqual(hold["per_episode_per_second"]["mean"], 1.)
        self.assertAlmostEqual(hold["discounted_per_episode"]["mean"], .02)

    def test_missing_window_is_explicit_and_required_gate_fails(self):
        trace, starts, _ = evidence()
        summary = metrics.reward_summary(trace[:, :2], NAMES, starts[:2])
        self.assertTrue(summary["120"]["_coverage"]["missing"])
        self.assertIsNone(summary["120"]["episode"]["hold"]["mean"])
        self.assertEqual(summary["120"]["episode"]["hold"]["count"], 0)
        with self.assertRaisesRegex(RuntimeError, "缺少"):
            metrics.reward_summary(trace[:, :2], NAMES, starts[:2], require_windows=True)

    def test_unstable_positive_hold_and_recovery_hold_rejected(self):
        trace, starts, _ = evidence()
        trace[0, 0, 5] = 0
        with self.assertRaisesRegex(RuntimeError, "不稳定步"):
            metrics.reward_summary(trace, NAMES, starts)
        trace, starts, _ = evidence()
        trace[4, 0, 6] = .02
        with self.assertRaisesRegex(RuntimeError, "恢复区间"):
            metrics.reward_summary(trace, NAMES, starts)

    def test_nonfinite_discontinuous_or_wrong_window_rejected(self):
        for bad in ("nonfinite", "gap", "window"):
            trace, starts, _ = evidence()
            if bad == "nonfinite":trace[0, 0, 6] = np.nan
            if bad == "gap":trace[1, 0, 3] += .02
            if bad == "window":trace[1, 0, 2] = 51
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                metrics.reward_summary(trace, NAMES, starts)


class PairedRecoveryTests(unittest.TestCase):
    def test_actual_recovery_pairs_pass_and_hold_is_excluded(self):
        trace, starts, rows = evidence()
        result = metrics.assert_paired_recovery(trace, NAMES, starts, rows)
        self.assertTrue(result["passed"])
        self.assertTrue(result["hold_excluded"])
        for window in result["windows"].values():
            self.assertEqual(window["eligible_pairs"], 1)
            self.assertAlmostEqual(window["trials"][0]["raw"]["task"], 6.)
            self.assertAlmostEqual(window["trials"][0]["raw"]["total"], 5.7)
            self.assertAlmostEqual(window["trials"][1]["raw"]["task"], -4.)
            self.assertAlmostEqual(window["pairs"][0]["raw"]["delta_total"], 10.)
        json.dumps(result, allow_nan=False)

    def test_regularization_cannot_overwhelm_success_signal(self):
        trace, starts, rows = evidence()
        trace[2:5, 0, 10] = -3.
        with self.assertRaises(metrics.RewardValidationError) as captured:
            metrics.assert_paired_recovery(trace, NAMES, starts, rows)
        report = captured.exception.report
        self.assertFalse(report["passed"])
        self.assertTrue(any("正则后净收益" in error for error in report["errors"]))
        self.assertLess(report["windows"]["6"]["trials"][0]["raw"]["total"], 0.)

    def test_failure_cannot_be_made_profitable_by_old_rewards(self):
        trace, starts, rows = evidence()
        trace[2:5, 1, 10] = 3.
        with self.assertRaises(metrics.RewardValidationError) as captured:
            metrics.assert_paired_recovery(trace, NAMES, starts, rows)
        self.assertTrue(any("failure 正则后" in error for error in captured.exception.report["errors"]))

    def test_missing_real_success_fails_even_if_groups_are_named(self):
        trace, starts, rows = evidence()
        rows[0]["events"][0]["success"] = False
        rows[0]["reason"] = 4
        trace[4, 0, 8] = 0.
        trace[4, 0, 9] = -4.
        with self.assertRaises(metrics.RewardValidationError) as captured:
            metrics.assert_paired_recovery(trace, NAMES, starts, rows)
        self.assertEqual(captured.exception.report["windows"]["6"]["eligible_pairs"], 0)
        self.assertTrue(any("无真实成功/失败" in e for e in captured.exception.report["errors"]))

    def test_unissued_failure_does_not_supply_recovery_negative(self):
        trace, starts, rows = evidence()
        trace[:5, 1, 0] = 0
        trace[:5, 1, 6:] = 0
        rows[1].update(sent=False, reason=1)
        with self.assertRaises(metrics.RewardValidationError) as captured:
            metrics.assert_paired_recovery(trace, NAMES, starts, rows)
        trial = captured.exception.report["windows"]["6"]["trials"][1]
        self.assertEqual(trial["outcome"], "not_sent")
        self.assertEqual(captured.exception.report["windows"]["6"]["eligible_pairs"], 0)

    def test_duplicate_missing_wrong_trial_and_truncated_rows_rejected(self):
        trace, starts, rows = evidence()
        for case in ("duplicate", "missing", "wrong_trial", "truncated", "tail_missing"):
            current = copy.deepcopy(rows)
            if case == "duplicate":current[-1] = current[0]
            if case == "missing":current.pop()
            if case == "wrong_trial":current[0]["trial_id"] = 2
            if case == "truncated":current[0]["administrative_truncation"] = True
            if case == "tail_missing":current[0]["elapsed_s"] = .14
            with self.subTest(case=case), self.assertRaises(ValueError):
                metrics.assert_paired_recovery(trace, NAMES, starts, current)

    def test_repeated_event_reward_is_rejected(self):
        trace, starts, rows = evidence()
        trace[3, 0, 8] = 1.
        with self.assertRaises(metrics.RewardValidationError) as captured:
            metrics.assert_paired_recovery(trace, NAMES, starts, rows)
        self.assertTrue(any("一次结算" in e for e in captured.exception.report["errors"]))

    def test_task_signal_sign_is_checked_without_regularization(self):
        trace, starts, rows = evidence()
        trace[4, 0, 7] = -10.
        with self.assertRaises(metrics.RewardValidationError) as captured:
            metrics.assert_paired_recovery(trace, NAMES, starts, rows)
        self.assertTrue(any("task符号错误" in e for e in captured.exception.report["errors"]))


class ResourceProbeTests(unittest.TestCase):
    def test_startup_phase_timing_disk_dedup_and_final_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/"result.json"
            with mock.patch.object(metrics.ResourceProbe, "_initialize_gpu_sampler"), \
                 mock.patch.object(metrics.ResourceProbe, "_gpu_snapshot", return_value=1234):
                probe = metrics.ResourceProbe([out, Path(folder)/"result.manifest.json"],
                    started_at=time.monotonic()-.1, interval_s=60.)
                try:
                    probe.mark("startup")
                    out.write_bytes(b"x"*100)
                    out.with_name("result.manifest.json").write_bytes(b"x"*50)
                    probe.mark("simulation")
                    report = probe.finish()
                finally:probe.finish()
            self.assertGreaterEqual(report["startup_before_probe_s"], .09)
            self.assertGreaterEqual(report["phase_seconds"]["startup"], .09)
            self.assertAlmostEqual(report["elapsed_s"], sum(report["phase_seconds"].values())+report["unmarked_s"])
            self.assertEqual(report["sampled_peak_output_disk_bytes"], 150)
            self.assertEqual(report["output_disk_growth_bytes"], 150)
            self.assertEqual(report["peak_gpu_process_memory_bytes"], 1234)
            self.assertGreater(report["peak_rss_bytes"], 0)
            self.assertTrue(report["resources_valid"])
            self.assertEqual(probe.finish(), report)
            json.dumps(report, allow_nan=False)

    def test_gpu_unavailable_is_not_reported_as_zero_gpu_use(self):
        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.object(metrics.ResourceProbe, "_initialize_gpu_sampler"), \
             mock.patch.object(metrics.ResourceProbe, "_gpu_snapshot", return_value=None):
            probe = metrics.ResourceProbe([Path(folder)/"out.json"], interval_s=60.)
            result = probe.finish()
            self.assertIsNone(result["peak_gpu_process_memory_bytes"])
            self.assertIsNone(result["gpu_memory_source"])
            self.assertEqual(result["gpu_sample_count"], 0)

    def test_probe_survives_partially_imported_torch_during_launcher_startup(self):
        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.object(metrics.ResourceProbe, "_initialize_gpu_sampler"), \
             mock.patch.object(metrics.ResourceProbe, "_gpu_snapshot", return_value=None), \
             mock.patch.dict("sys.modules", {"torch": types.SimpleNamespace()}):
            probe = metrics.ResourceProbe([Path(folder)/"out.json"], interval_s=60.)
            result = probe.finish()
            self.assertTrue(result["resources_valid"])
            self.assertEqual(result["sampling_errors"], [])

    def test_nvml_compute_graphics_process_memory_is_deduplicated(self):
        fake = types.SimpleNamespace(
            nvmlDeviceGetComputeRunningProcesses=lambda handle: [types.SimpleNamespace(pid=12, usedGpuMemory=100)],
            nvmlDeviceGetGraphicsRunningProcesses=lambda handle: [types.SimpleNamespace(pid=12, usedGpuMemory=100),
                types.SimpleNamespace(pid=13, usedGpuMemory=30), types.SimpleNamespace(pid=99, usedGpuMemory=200)])
        probe = object.__new__(metrics.ResourceProbe)
        probe._nvml = fake
        probe._gpu_handles = [object()]
        probe.gpu_unavailable_reason = None
        self.assertEqual(probe._gpu_snapshot({12, 13}), 130)

    def test_smi_fallback_counts_process_total_memory_and_deduplicates_per_gpu(self):
        probe = object.__new__(metrics.ResourceProbe)
        probe._smi_path = "/mock/nvidia-smi"
        probe.gpu_unavailable_reason = "NVML不可用"
        # 同GPU/PID重复只取最大；同PID的不同GPU显存需要相加。
        output = ("GPU-A, 12, 100\nGPU-A, 12, 100\nGPU-A, 13, 30\n"
                  "GPU-B, 12, 20\nGPU-A, 99, N/A\n")
        with mock.patch.object(metrics.subprocess, "run",
                return_value=types.SimpleNamespace(stdout=output)) as run:
            self.assertEqual(probe._smi_snapshot({12, 13}), 150*1024**2)
        self.assertEqual(probe.gpu_memory_source, "nvidia_smi_compute_process_total_memory")
        self.assertIsNone(probe.gpu_unavailable_reason)
        self.assertEqual(run.call_args.kwargs["timeout"], probe.GPU_QUERY_TIMEOUT_S)
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertIn("--query-compute-apps=gpu_uuid,pid,used_gpu_memory", run.call_args.args[0])

    def test_smi_empty_table_is_successful_zero_and_unknown_memory_is_rejected(self):
        probe = object.__new__(metrics.ResourceProbe)
        probe._smi_path = "/mock/nvidia-smi"
        with mock.patch.object(metrics.subprocess, "run",
                return_value=types.SimpleNamespace(stdout="")):
            self.assertEqual(probe._smi_snapshot({12}), 0)
        for output in ("GPU-A, 12, N/A", "GPU-A, 12, -1", "GPU-A, 12, nan",
                       "GPU-A, 12, 0.5", "GPU-A, 12", "GPU-A, unknown, 10"):
            with self.subTest(output=output), mock.patch.object(metrics.subprocess, "run",
                    return_value=types.SimpleNamespace(stdout=output)):
                with self.assertRaises(ValueError):probe._smi_snapshot({12})

    def test_missing_nvml_uses_smi_without_importing_or_initializing_torch(self):
        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.dict("sys.modules", {"pynvml": None, "torch": types.SimpleNamespace()}), \
             mock.patch.object(metrics.shutil, "which", return_value="/mock/nvidia-smi"), \
             mock.patch.object(metrics.subprocess, "run",
                return_value=types.SimpleNamespace(stdout="")) as run:
            probe = metrics.ResourceProbe([Path(folder)/"out.json"], interval_s=60.)
            try:
                # CPU/磁盘可继续采样；外部GPU查询到间隔后才执行。
                probe.sample()
                probe.sample()
                self.assertEqual(run.call_count, 1)
                result = probe.finish()
                self.assertEqual(run.call_count, 2)  # finish强制末次真实查询。
            finally:probe.finish()
            self.assertTrue(result["resources_valid"])
            self.assertEqual(result["gpu_sample_count"], 2)
            self.assertEqual(len(result["gpu_sample_elapsed_s"]), 2)
            self.assertEqual(result["peak_gpu_process_memory_bytes"], 0)
            self.assertEqual(result["gpu_memory_source"], "nvidia_smi_compute_process_total_memory")
            self.assertEqual(result["gpu_sampling_interval_s"], 60.)
            self.assertTrue(any("纯graphics" in e for e in result["gpu_visibility_limitations"]))
            self.assertTrue(any("NVML" in e for e in result["gpu_backend_notes"]))
            self.assertIsNone(result["gpu_sampling_unavailable_reason"])
            self.assertFalse(probe.thread.is_alive())
            json.dumps(result, allow_nan=False)

    def test_smi_query_failures_are_visible_and_do_not_leave_sampler_running(self):
        failures = (metrics.subprocess.TimeoutExpired("nvidia-smi", 2),
                    metrics.subprocess.CalledProcessError(1, "nvidia-smi"),
                    ValueError("显存N/A"))
        for error in failures:
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as folder, \
                 mock.patch.dict("sys.modules", {"pynvml": None}), \
                 mock.patch.object(metrics.shutil, "which", return_value="/mock/nvidia-smi"), \
                 mock.patch.object(metrics.subprocess, "run", side_effect=error):
                probe = metrics.ResourceProbe([Path(folder)/"out.json"], interval_s=60.)
                result = probe.finish()
                self.assertFalse(result["resources_valid"])
                self.assertEqual(result["gpu_sample_count"], 0)
                self.assertIsNone(result["peak_gpu_process_memory_bytes"])
                self.assertTrue(result["sampling_errors"])
                self.assertFalse(probe.thread.is_alive())

    def test_sampling_exception_is_visible_and_invalidates_resources(self):
        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.object(metrics.ResourceProbe, "_initialize_gpu_sampler"), \
             mock.patch.object(metrics.ResourceProbe, "_gpu_snapshot", side_effect=RuntimeError("sampling broke")):
            probe = metrics.ResourceProbe([Path(folder)/"out.json"], interval_s=60.)
            result = probe.finish()
            self.assertFalse(result["resources_valid"])
            self.assertTrue(any("sampling broke" in e for e in result["sampling_errors"]))

    def test_mark_cannot_be_reused_or_added_after_finish(self):
        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.object(metrics.ResourceProbe, "_initialize_gpu_sampler"), \
             mock.patch.object(metrics.ResourceProbe, "_gpu_snapshot", return_value=None):
            probe = metrics.ResourceProbe([Path(folder)/"out.json"], interval_s=60.)
            try:
                probe.mark("startup")
                with self.assertRaises(ValueError):probe.mark("startup")
            finally:probe.finish()
            with self.assertRaises(RuntimeError):probe.mark("simulation")


if __name__ == "__main__":
    unittest.main()
