"""自动汇总的完整性、文档幂等和后台退出事件回归检查；不启动仿真器。"""

import contextlib
import copy
import importlib.util
import io
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts/rsl_rl" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summary = load_script("summarize_m1next")
queue = load_script("eval_queue")
with patch.dict(sys.modules, {"summarize_m1next": summary}):
    hook = load_script("finalize_m1next")


def continuation(checkpoint):
    overall = {
        "trials": 2592, "pair_success": 1.0, "first_success": 1.0, "second_success": 1.0,
        "fall_rate": 0.0, "uncompleted_trial_rate": 0.0, "feeder_invalid_trial_rate": 0.0,
        "second_prepare_s_median_success_only": 0.98, "second_prepare_s_p90_success_only": 1.54,
        "energy_j_mean": 751.18, "racket_std_cm_median_ready_only": 17.06,
    }
    conditions = [
        {"approach_deg": a, "turn_deg": t, "gap_s": g, "distance_m": d, "budget_s": b, "trials": 4}
        for a, t, g, d, b in itertools.product(range(8), (*range(8), None), (0.2, 0.6, 1), (0.5, 1, 2), (1.2,))
    ]
    return {"overall": overall, "by_turn": {str(t): {**overall, "trials": 288} for t in range(9)},
            "conditions": conditions, "checkpoint": str(checkpoint), "seed": 0, "repeats": 4, "compact": False}


def ready(checkpoint, iteration):
    return {"iteration": iteration, "checkpoint": str(checkpoint), "obs_dim": 189, "seed": 0,
            "steps": 1000, "exam": "ready", "per_cell": 4,
            "cells": [{"distance": d, "budget": b, "balls": 384, "success": 0.9, "fall_per_ball": 0.0}
                      for d, b in itertools.product((0.5, 1, 1.5, 2, 2.5, 3, 3.5), (0.6, 0.8, 1, 1.2, 1.5, 2, 2.5))]}


class FinalizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        work = root / "work"
        work.mkdir()
        paths = {"ROOT": root, "WORK": work, "CONTINUATION": work / "continuation_final.json",
                 "BASE_CONTINUATION": work / "continuation_baseline.json",
                 "QUEUE_STATUS": work / "final_m1next_jobs.done.json",
                 "BASE_READY": root / "logs/skill/baseline/model_11000_ready.json",
                 "DOC11": root / "doc/11.md", "DOC16": root / "doc/16.md"}
        self.addCleanup(patch.stopall)
        for key, value in paths.items():
            patch.object(summary, key, value).start()
        summary.DOC11.parent.mkdir()
        summary.DOC11.write_text("# 交接\n\n手写现场与训练参数，必须保留。\n")
        summary.DOC16.write_text("# 实验\n\n手写历史。\n")
        base_checkpoint = root / "logs/rsl_rl/badmintonlab_footwork/baseline/model_11000.pt"
        self.write_json(summary.BASE_READY, ready(base_checkpoint, 11000))
        self.write_json(summary.BASE_CONTINUATION, {"fw_m1b@11000": continuation(base_checkpoint)})
        results = {}
        for label, run in summary.RUNS.items():
            checkpoint = root / "logs/rsl_rl/badmintonlab_footwork" / run / "model_11499.pt"
            spec = {"Control": "ctrl", "Time": "time", "Sequence": "seq"}[label]
            results[f"fw_m1b_{spec}@11499"] = continuation(checkpoint)
            self.write_json(root / "logs/skill" / run / "model_11499_ready.json", ready(checkpoint, 11499))
        self.write_json(summary.CONTINUATION, results)
        self.write_json(summary.QUEUE_STATUS, {"time": "fixture", "failed": []})

    @staticmethod
    def write_json(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def run_summary(self, code=0):
        with contextlib.redirect_stdout(io.StringIO()):
            result = summary.summarize(code)
        return result, json.loads((summary.WORK / "m1next_completion_status.json").read_text())

    def test_success_is_idempotent_and_preserves_handwritten_docs(self):
        with patch.object(summary, "now_cst", return_value="2026-11-06 00:20:00 CST"):
            code, status = self.run_summary()
            before = summary.DOC11.read_text(), summary.DOC16.read_text()
            self.run_summary()
        self.assertEqual(code, 0)
        self.assertTrue(status["complete"])
        self.assertTrue(status["documents_updated"])
        self.assertIn("手写现场与训练参数，必须保留。", before[0])
        self.assertIn("手写历史。", before[1])
        self.assertIn("17.06 cm", before[1])
        self.assertEqual(before, (summary.DOC11.read_text(), summary.DOC16.read_text()))

    def test_partial_strategy_empty_object_and_missing_cells_fail(self):
        original = json.loads(summary.CONTINUATION.read_text())
        for changed in ({}, {"fw_m1b_ctrl@11499": original["fw_m1b_ctrl@11499"]}):
            with self.subTest(keys=list(changed)):
                self.write_json(summary.CONTINUATION, changed)
                code, status = self.run_summary()
                self.assertEqual(code, 2)
                self.assertFalse(status["complete"])
        self.write_json(summary.CONTINUATION, original)
        path = summary.ROOT / "logs/skill" / summary.RUNS["Time"] / "model_11499_ready.json"
        data = json.loads(path.read_text())
        data["cells"].pop()
        self.write_json(path, data)
        self.assertEqual(self.run_summary()[0], 2)

    def test_bad_counts_metadata_and_rates_fail_validation(self):
        checkpoint = summary.ROOT / "model_11499.pt"
        data = continuation(checkpoint)
        for key, value in (("trials", 100), ("second_success", float("nan")), ("fall_rate", None)):
            changed = copy.deepcopy(data)
            changed["overall"][key] = value
            self.assertTrue(summary.validate_continuation(changed, checkpoint))
        changed = ready(checkpoint, 11499)
        changed["obs_dim"] = 120
        self.assertTrue(summary.validate_ready(changed, 11499, checkpoint))

    def test_queue_failure_and_exit_failure_are_recorded(self):
        self.assertFalse(self.run_summary(7)[1]["complete"])
        self.write_json(summary.QUEUE_STATUS, {"failed": ["failed-evaluation"]})
        status = self.run_summary()[1]
        self.assertIn("failed-evaluation", status["failed"])

    def test_regression_is_separate_from_artifact_completion(self):
        path = summary.ROOT / "logs/skill" / summary.RUNS["Time"] / "model_11499_ready.json"
        data = json.loads(path.read_text())
        data["cells"][0]["fall_per_ball"] = 0.01
        self.write_json(path, data)
        # 预设摔倒门槛看全部样本的每球比例；单格峰值仅作诊断。
        self.assertTrue(self.run_summary()[1]["guardrails"]["Time"]["passes_guardrails"])
        data["cells"][0]["success"] = 0.8
        self.write_json(path, data)
        code, status = self.run_summary()
        self.assertEqual(code, 0)
        self.assertEqual(status["guardrails"]["Time"]["regressed_cells"], 1)
        self.assertFalse(status["guardrails"]["Time"]["passes_guardrails"])

    def test_queue_requires_all_strategy_results(self):
        job = {"output": str(summary.CONTINUATION), "required_keys": ["a", "b", "c"]}
        for data in ({}, {"a": {"overall": {}}}, {"a": {}, "b": {}, "c": {}}):
            self.write_json(summary.CONTINUATION, data)
            self.assertFalse(queue.result_complete(job))
        self.write_json(summary.CONTINUATION, {k: {"overall": {}} for k in ("a", "b", "c")})
        self.assertTrue(queue.result_complete(job))

    def test_hook_waits_for_process_exit_and_ignores_reused_pid(self):
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.1)"]) as process:
            hook.wait_for_exit(process.pid, hook.process_start(process.pid))
            self.assertEqual(process.wait(), 0)
        hook.wait_for_exit(process.pid, None)
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.1)"]) as process:
            with patch.object(hook.select, "select", side_effect=AssertionError("不应等待不同启动时间的 PID")):
                hook.wait_for_exit(process.pid, "wrong-start")

    def test_hook_exception_leaves_failure_record(self):
        # main 会切 cwd，测试结束后恢复，所有写入都留在临时目录。
        import os

        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        with patch.object(sys, "argv", ["finalize", "--wait-pid", "1"]), \
                patch.object(hook, "wait_for_exit"), \
                patch.object(hook.subprocess, "run", side_effect=OSError("fixture failure")), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(hook.main(), 1)
        status = json.loads((summary.WORK / "m1next_completion_status.json").read_text())
        self.assertFalse(status["complete"])
        self.assertIn("fixture failure", status["failed"][0])
        self.assertEqual((summary.WORK / "final_m1next_summary.exit").read_text().strip(), "1")


if __name__ == "__main__":
    unittest.main()
