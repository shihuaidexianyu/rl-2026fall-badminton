"""恢复诊断的首试次奖励统计和资源计量；短诊断不构成课程通过。"""
from __future__ import annotations

import math
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import psutil

WINDOWS = (6, 20, 60, 120)
PHASES = {"PRE_STABLE": 0, "WAIT": 1, "PERTURB": 2, "RECOVER": 3,
          "STABLE_CONFIRM": 4, "POST_HOLD": 5}
RECOVERY_PHASES = (2, 3, 4)


class ResourceProbe:
    """从启动时间起计时，采样当前进程、编码子进程及指定输出。

    ``started_at`` 是入口在 AppLauncher 之前取得的 monotonic 时间。
    ``mark('startup')`` 将上个边界至当前的时间登记为 startup，后续
    mark 同理。实例应尽早创建；报告明确给出开始采样前的未覆盖时长。
    finish 可重复调用，不会重置 CUDA 峰值计数器。
    """

    GPU_QUERY_TIMEOUT_S = 2.
    SMI_INTERVAL_S = 1.

    def __init__(self, paths, *, started_at=None, interval_s=.25, device=None):
        now = time.monotonic()
        self.started_at = now if started_at is None else float(started_at)
        if not math.isfinite(self.started_at) or self.started_at > now:
            raise ValueError("资源计量起点必须是已发生的monotonic时刻")
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("资源采样间隔必须为有限正数")
        self.paths = tuple(Path(p).expanduser().resolve() for p in paths if p is not None)
        self.interval_s = float(interval_s)
        self.device = device
        self.sampling_started_at = now
        self.last_mark = self.started_at
        self.phase_seconds = {}
        self.marks = []
        self.peak_rss = self.peak_disk = self.peak_cpu_percent = 0
        self.peak_process_rss = self.peak_gpu_process = 0
        self.peak_gpu_allocated = self.peak_gpu_reserved = 0
        self.min_free_disk = None
        self.samples = 0
        self.errors = []
        self.gpu_sample_count = 0
        self.gpu_unavailable_reason = None
        self._nvml = None
        self._gpu_handles = []
        self._smi_path = None
        self.gpu_memory_source = None
        self.gpu_visibility_limitations = []
        self.gpu_backend_notes = []
        self.gpu_sample_times = []
        self._last_gpu_attempt_at = None
        self._finished = None
        self._lock = threading.RLock()
        self.stop_event = threading.Event()
        self.process = psutil.Process()
        self._processes = {self.process.pid: self.process}
        self.process.cpu_percent(None)
        self._initialize_gpu_sampler()
        self.initial_disk_bytes = self._output_bytes()
        self.sample()
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       name="recovery-resource-probe")
        self.thread.start()

    def _initialize_gpu_sampler(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self._gpu_handles = [pynvml.nvmlDeviceGetHandleByIndex(i)
                                 for i in range(pynvml.nvmlDeviceGetCount())]
            if self._gpu_handles:
                self._nvml = pynvml
                return
            self.gpu_backend_notes.append("NVML未发现GPU")
        except Exception as exc:
            self.gpu_backend_notes.append(f"NVML: {type(exc).__name__}: {exc}")
        self._smi_path = shutil.which("nvidia-smi")
        if self._smi_path:
            self.gpu_visibility_limitations.append(
                "nvidia-smi的compute进程表报告列中PID在该GPU的全部显存，"
                "包含同PID的PhysX/图形分配；纯graphics且未进入compute表的进程不可见")
        else:
            self.gpu_unavailable_reason = "; ".join(self.gpu_backend_notes + ["找不到nvidia-smi"])

    def _smi_snapshot(self, pids):
        """查询compute表中进程的全部显存；空表是成功的零使用采样。"""
        result = subprocess.run(
            [self._smi_path, "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=self.GPU_QUERY_TIMEOUT_S)
        by_gpu_pid = {}
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            fields = [value.strip() for value in line.split(",")]
            if len(fields) != 3:
                raise ValueError(f"nvidia-smi进程行格式无效: {line!r}")
            gpu_uuid, pid_text, used_text = fields
            if not gpu_uuid or not pid_text.isdigit():
                raise ValueError(f"nvidia-smi GPU/PID无效: {line!r}")
            pid = int(pid_text)
            if pid not in pids:
                continue
            # N/A、负数或非有限值不能伪装为被采样进程的真实零使用。
            if not used_text.isdigit():
                raise ValueError(f"nvidia-smi进程显存不可计量: {line!r}")
            used = int(used_text)*1024**2
            if not 0 <= used < 2**63:
                raise ValueError(f"nvidia-smi进程显存越界: {line!r}")
            key = (gpu_uuid, pid)
            by_gpu_pid[key] = max(by_gpu_pid.get(key, 0), used)
        self.gpu_memory_source = "nvidia_smi_compute_process_total_memory"
        self.gpu_unavailable_reason = None
        return sum(by_gpu_pid.values())

    def _gpu_snapshot(self, pids):
        """NVML包含PhysX/渲染分配；同一GPU/PID的compute/graphics去重。"""
        if not self._nvml or not self._gpu_handles:
            return self._smi_snapshot(pids) if getattr(self, "_smi_path", None) else None
        total = 0
        queried = False
        for handle in self._gpu_handles:
            by_pid = {}
            for name in ("nvmlDeviceGetComputeRunningProcesses",
                         "nvmlDeviceGetGraphicsRunningProcesses"):
                query = getattr(self._nvml, name, None)
                if query is None:
                    continue
                try:
                    entries = query(handle)
                    queried = True
                except Exception as exc:
                    self.gpu_unavailable_reason = f"{name}: {type(exc).__name__}: {exc}"
                    continue
                for entry in entries:
                    used = getattr(entry, "usedGpuMemory", None)
                    if entry.pid in pids and isinstance(used, int) and 0 <= used < 2**63:
                        by_pid[entry.pid] = max(by_pid.get(entry.pid, 0), used)
            total += sum(by_pid.values())
        if queried:
            self.gpu_memory_source = "NVML_process_compute_and_graphics"
        return total if queried else None

    def _output_bytes(self):
        files = set()
        for path in self.paths:
            if path.is_dir():
                files.update(p for p in path.rglob("*") if p.is_file())
            elif path.parent.exists():
                # 含manifest、partial视频；多个输出前缀交叠时只计一次。
                files.update(p for p in path.parent.iterdir()
                             if p.name.startswith(path.stem) and p.is_file())
        total = 0
        for path in files:
            try:
                total += path.stat().st_size
            except FileNotFoundError:
                pass  # 原子rename在采样期间发生。
        return total

    def _free_disk(self):
        devices = {}
        for path in self.paths:
            ancestor = path if path.is_dir() else path.parent
            while not ancestor.exists() and ancestor != ancestor.parent:
                ancestor = ancestor.parent
            devices[ancestor.stat().st_dev] = psutil.disk_usage(ancestor).free
        return min(devices.values()) if devices else None

    def sample(self, *, force_gpu=False):
        """同步采样；finish前也会采样一次，避免漏掉短时输出文件。"""
        with self._lock:
            if self._finished is not None:
                return
            try:
                children = self.process.children(recursive=True)
                live = {self.process.pid: self.process}
                for child in children:
                    live[child.pid] = self._processes.get(child.pid, child)
                    if child.pid not in self._processes:
                        live[child.pid].cpu_percent(None)
                self._processes = live
                rss = cpu = 0
                for proc in live.values():
                    try:
                        current_rss = proc.memory_info().rss
                        rss += current_rss
                        cpu += proc.cpu_percent(None)
                        if proc.pid == self.process.pid:
                            self.peak_process_rss = max(self.peak_process_rss, current_rss)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                self.peak_rss = max(self.peak_rss, rss)
                self.peak_cpu_percent = max(self.peak_cpu_percent, cpu)
                self.peak_disk = max(self.peak_disk, self._output_bytes())
                free = self._free_disk()
                if free is not None:
                    self.min_free_disk = free if self.min_free_disk is None else min(self.min_free_disk, free)
                gpu_now = time.monotonic()
                gpu_interval = max(self.interval_s, self.SMI_INTERVAL_S) if self._smi_path else self.interval_s
                if (force_gpu or self._last_gpu_attempt_at is None
                        or gpu_now-self._last_gpu_attempt_at >= gpu_interval):
                    self._last_gpu_attempt_at = gpu_now
                    gpu = self._gpu_snapshot(set(live))
                    if gpu is not None:
                        self.peak_gpu_process = max(self.peak_gpu_process, gpu)
                        self.gpu_sample_count += 1
                        self.gpu_sample_times.append(time.monotonic()-self.started_at)
                # 不为了计量而导入torch或提前初始化CUDA。
                torch = sys.modules.get("torch")
                cuda = getattr(torch, "cuda", None)
                # AppLauncher导入torch期间sys.modules已注册，但cuda属性可能尚未建立。
                initialized = getattr(cuda, "is_initialized", lambda: False)
                if initialized():
                    self.peak_gpu_allocated = max(self.peak_gpu_allocated,
                                                 cuda.max_memory_allocated(self.device))
                    self.peak_gpu_reserved = max(self.peak_gpu_reserved,
                                                cuda.max_memory_reserved(self.device))
                self.samples += 1
            except Exception as exc:
                self.errors.append(f"{type(exc).__name__}: {exc}")

    def _run(self):
        while not self.stop_event.wait(self.interval_s):
            self.sample()

    def mark(self, name):
        """给上个边界到现在的区间命名，例如startup/simulation/encoding/write。"""
        with self._lock:
            if self._finished is not None:
                raise RuntimeError("资源探针已经结束")
            if not name or name in self.phase_seconds:
                raise ValueError("计时阶段名必须非空且唯一")
            now = time.monotonic()
            duration = now-self.last_mark
            self.phase_seconds[name] = duration
            self.marks.append(dict(name=name, duration_s=duration,
                                   elapsed_s=now-self.started_at))
            self.last_mark = now
            return duration

    def finish(self):
        self.stop_event.set()
        self.thread.join(timeout=self.GPU_QUERY_TIMEOUT_S+.5)
        with self._lock:
            if self._finished is not None:
                return dict(self._finished)
            self.sample(force_gpu=True)
            now = time.monotonic()
            if self.thread.is_alive():
                self.errors.append("资源采样线程未及时结束")
            own_max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            own_max_rss *= 1 if sys.platform == "darwin" else 1024
            self._finished = dict(
                elapsed_s=now-self.started_at,
                startup_before_probe_s=self.sampling_started_at-self.started_at,
                phase_seconds=dict(self.phase_seconds), marks=list(self.marks),
                unmarked_s=now-self.last_mark,
                peak_rss_bytes=max(self.peak_rss, own_max_rss),
                peak_process_rss_bytes=max(self.peak_process_rss, own_max_rss),
                sampled_peak_process_cpu_percent=self.peak_cpu_percent,
                cpu_percent_one_core_is_100=True, includes_child_processes=True,
                initial_output_disk_bytes=self.initial_disk_bytes,
                sampled_peak_output_disk_bytes=self.peak_disk,
                output_disk_growth_bytes=max(0, self.peak_disk-self.initial_disk_bytes),
                minimum_free_disk_bytes=self.min_free_disk,
                peak_gpu_process_memory_bytes=self.peak_gpu_process if self.gpu_sample_count else None,
                gpu_memory_source=self.gpu_memory_source if self.gpu_sample_count else None,
                gpu_sample_count=self.gpu_sample_count,
                gpu_sample_elapsed_s=list(self.gpu_sample_times),
                gpu_sampling_interval_s=max(self.interval_s, self.SMI_INTERVAL_S) if self._smi_path else self.interval_s,
                gpu_query_timeout_s=self.GPU_QUERY_TIMEOUT_S if self._smi_path else None,
                gpu_visibility_limitations=list(self.gpu_visibility_limitations),
                gpu_backend_notes=list(self.gpu_backend_notes),
                gpu_sampling_unavailable_reason=self.gpu_unavailable_reason,
                peak_gpu_allocated_bytes=self.peak_gpu_allocated,
                peak_gpu_reserved_bytes=self.peak_gpu_reserved,
                sampling_interval_s=self.interval_s, sample_count=self.samples,
                sampling_errors=list(self.errors), resources_valid=not self.errors)
            return dict(self._finished)


def _trace_inputs(trace, names, starts, gamma, dt):
    trace = np.asarray(trace, dtype=np.float64)
    starts = np.asarray(starts)
    names = tuple(names)
    if trace.ndim != 3 or trace.shape[2] != 6+len(names) or trace.shape[0] == 0:
        raise ValueError("奖励轨迹必须为非空T×N×(6+分量数)")
    if starts.shape != (trace.shape[1],) or not np.isfinite(starts).all():
        raise ValueError("首试次编号与环境数不符")
    if len(set(names)) != len(names) or "hold" not in names:
        raise ValueError("奖励分量必须唯一且包含hold")
    if not np.isfinite(trace).all() or not math.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("奖励轨迹与折扣参数必须有限")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("控制步长必须为有限正数")
    valid = trace[:, :, 1] == starts[None, :]
    if not valid.any():
        raise ValueError("没有首试次轨迹")
    if not np.equal(starts, np.floor(starts)).all():
        raise ValueError("首试次编号必须为整数")
    phase = trace[:, :, 0]
    if not np.isin(phase[valid], range(8)).all():
        raise ValueError("未知恢复阶段")
    if not np.isin(trace[:, :, 2][valid], [round(w/dt) for w in WINDOWS]).all():
        raise ValueError("轨迹观察窗不在冻结四窗内")
    ticks = np.rint(trace[:, :, 3]/dt)
    if (ticks[valid] < 1).any() or not np.allclose(trace[:, :, 3][valid]/dt, ticks[valid], atol=.002, rtol=0):
        raise ValueError("clock必须是控制步终点时间")
    for i in range(trace.shape[1]):
        selected = ticks[:, i][valid[:, i]]
        if len(selected) and (selected[0] != 1 or not np.equal(np.diff(selected), 1).all()):
            raise ValueError("首试次轨迹必须从第一个控制步起连续记录")
        windows = np.unique(trace[:, i, 2][valid[:, i]])
        if len(windows) > 1:
            raise ValueError("同一首试次观察窗发生变化")
    values = trace[:, :, 6:]
    if (values[:, :, names.index("hold")][valid & (trace[:, :, 5] == 0)] > 1e-8).any():
        raise RuntimeError("不稳定步仍取得正保持奖励")
    recovering = valid & np.isin(phase, RECOVERY_PHASES)
    if (np.abs(values[:, :, names.index("hold")][recovering]) > 1e-8).any():
        raise RuntimeError("恢复区间错误支付保持奖励")
    return trace, names, starts, valid, values, ticks.astype(np.int64)


def _quantiles(values):
    values = np.asarray(values)
    if not values.size:
        return dict(mean=None, p05=None, p50=None, p95=None)
    q = np.quantile(values, (.05, .5, .95))
    return dict(mean=float(values.mean()), p05=float(q[0]), p50=float(q[1]), p95=float(q[2]))


def reward_summary(trace, names, starts, *, gamma=.999, dt=.02, require_windows=False):
    """按四个预定窗/阶段统计；所有episode分母仅含该窗首试次。

    元数据列为phase/trial/window_ticks/clock秒/push_end_tick/stable，之后
    是已乘dt的逐控制步奖励分量。各phase折扣从reset起算；observation
    折扣从撤力边界起算，排除脉冲步。缺失窗口显式保留，不能当作零回报。
    """
    trace, names, starts, valid, values, ticks = _trace_inputs(trace, names, starts, gamma, dt)
    result = {}
    missing = []
    for window in WINDOWS:
        wmask = valid & (trace[:, :, 2] == round(window/dt))
        env_ids = np.flatnonzero(wmask.any(0))
        if not len(env_ids):
            missing.append(window)
        stages = {}
        for stage, phase in dict(PHASES, observation=None, episode=None).items():
            mask = wmask.copy()
            exponents = ticks-1
            if stage == "observation":
                # PULSE步终点虽然已经写入push_end，脉冲自身仍不属于观察窗。
                mask &= (trace[:, :, 4] >= 0) & (trace[:, :, 0] != 2) & (ticks > trace[:, :, 4])
                exponents = np.maximum(0, ticks-1-trace[:, :, 4])
            elif stage != "episode":
                mask &= trace[:, :, 0] == phase
            weights = np.power(gamma, np.maximum(0, exponents))
            data = {}
            for i, name in enumerate(names):
                selected = values[:, :, i][mask]
                totals = np.where(mask, values[:, :, i], 0).sum(0)[env_ids]
                discounted_values = values[:, :, i]*weights
                discounted = np.where(mask, discounted_values, 0).sum(0)[env_ids]
                durations = mask.sum(0)[env_ids]*dt
                rate_ids = durations > 0
                data[name] = dict(count=int(selected.size), **_quantiles(selected),
                    sum=float(selected.sum()), discounted_sum=float(discounted.sum()),
                    discounted_step=_quantiles(discounted_values[mask]),
                    per_second_mean=float(selected.mean()/dt) if selected.size else None,
                    discounted_per_second_mean=float(discounted.sum()/(selected.size*dt)) if selected.size else None,
                    per_episode_count=int(len(env_ids)), per_episode_mean=float(totals.mean()) if len(env_ids) else None,
                    per_episode=_quantiles(totals), discounted_per_episode=_quantiles(discounted),
                    per_episode_per_second=_quantiles(totals[rate_ids]/durations[rate_ids]),
                    discounted_per_episode_per_second=_quantiles(discounted[rate_ids]/durations[rate_ids]),
                    positive_fraction=float((selected > 0).mean()) if selected.size else None,
                    negative_fraction=float((selected < 0).mean()) if selected.size else None,
                    discount_origin="push_end" if stage == "observation" else "reset")
            stages[stage] = data
        stages["_coverage"] = dict(window_s=window, sampled_environments=int(len(env_ids)),
            environment_ids=env_ids.tolist(), environment_steps=int(wmask.sum()),
            first_trial_only=True, missing=not bool(len(env_ids)))
        result[str(window)] = stages
    if require_windows and missing:
        raise RuntimeError("奖励诊断缺少冻结观察窗: "+", ".join(map(str, missing)))
    return result


class RewardValidationError(RuntimeError):
    """调用方可把report落盘，再以失败退出；不能丢掉失败诊断。"""
    def __init__(self, errors, report):
        self.report = report
        super().__init__("恢复奖励门禁失败: "+"; ".join(errors))


def assert_paired_recovery(trace, names, starts, rows, *, gamma=.999, dt=.02,
                           require_windows=True, require_pairs=True):
    """检查正常/强外力配对轨迹的真实成败奖励，不能用标签代替结果。

    rows为全部环境的已结束首试次，须包含id/trial_id/pair_id/
    diagnostic_group(normal或strong_force)、sent、events、reason等原始字段。
    同pair的物理初态和延迟一致性由checker验证。这里只检查PULSE、RECOVER、
    CONFIRM内task和旧正则的符号，以及成败差；保持项单独由reward_summary报告。
    恢复折扣从pulse开始，不把PRE/WAIT的保持回报冒充恢复净收益。
    """
    trace, names, starts, valid, values, ticks = _trace_inputs(trace, names, starts, gamma, dt)
    if not all(name in names for name in ("potential", "event", "failure")):
        raise ValueError("缺少potential/event/failure恢复分量")
    rows = list(rows)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("首试次结果重复")
    if require_pairs and {r["id"] for r in rows} != set(range(len(starts))):
        raise ValueError("成对奖励诊断缺少首试次终态")
    task_ids = [names.index(n) for n in ("potential", "event", "failure")]
    regular_ids = [i for i, n in enumerate(names) if n not in ("hold", "potential", "event", "failure")]
    per_window = {str(w): dict(trials=[], pairs=[], excluded_pairs=[], pair_count=0,
                               eligible_pairs=0, recovery_successes=0, recovery_failures=0) for w in WINDOWS}
    errors = []
    pairs = {}
    for row in rows:
        i = row["id"]
        if not isinstance(i, int) or not 0 <= i < len(starts) or row["trial_id"] != starts[i]:
            raise ValueError("结果并非对应环境的首试次")
        if row.get("unfinished", True) or row.get("administrative_truncation", False):
            raise ValueError("成对奖励诊断含未完成或行政截断首试次")
        if len(row.get("events", [])) != 1:
            raise ValueError("S0c奖励诊断必须恰好一个事件槽")
        window_values = np.unique(trace[:, i, 2][valid[:, i]])
        if len(window_values) != 1:
            raise ValueError("首试次结果缺少对应轨迹")
        window = int(round(float(window_values[0])*dt))
        if "elapsed_s" in row and not math.isclose(float(row["elapsed_s"])/dt,
                float(ticks[:, i][valid[:, i]][-1]), rel_tol=0, abs_tol=.002):
            raise ValueError("首试次奖励轨迹未覆盖实际终态")
        recovery = valid[:, i] & np.isin(trace[:, i, 0], RECOVERY_PHASES)
        success = bool(row["events"][0]["success"])
        sent = bool(row.get("sent", False))
        actual_recovery = sent and bool(recovery.any())
        if sent != bool(recovery.any()) or (success and not sent):
            raise ValueError("事件发行/成功标志与恢复轨迹不符")
        outcome = "success" if actual_recovery and success else ("failure" if actual_recovery else "not_sent")
        result = dict(id=i, trial_id=int(starts[i]), pair_id=row.get("pair_id"),
            diagnostic_group=row.get("diagnostic_group"), outcome=outcome,
            full_trial_success=bool(row.get("success", False)), reason=row.get("reason"),
            recovery_steps=int(recovery.sum()), discount_origin="pulse_start")
        if actual_recovery:
            if not np.any((trace[:, i, 0] == 2) & recovery):
                raise ValueError("恢复轨迹缺少真实PULSE步")
            if not success and row.get("reason") not in (3, 4, 5):
                raise ValueError("非恢复失败不能充当成对恢复负例")
            start_tick = ticks[:, i][recovery][0]
            weights = np.power(gamma, ticks[:, i][recovery]-start_tick)
            selected = values[:, i, :][recovery]
            event_steps = int((selected[:, names.index("event")] > 1e-8).sum())
            failure_steps = int((selected[:, names.index("failure")] < -1e-8).sum())
            if event_steps != int(success) or failure_steps != int(not success):
                errors.append(f"window={window} id={i} 事件/失败奖励并非一次结算")
            for label, weighted in (("raw", selected), ("discounted", selected*weights[:, None])):
                task = float(weighted[:, task_ids].sum())
                regular = float(weighted[:, regular_ids].sum())
                total = task+regular
                result[label] = dict(task=task, regular=regular, total=total,
                    components={name: float(weighted[:, j].sum()) for j, name in enumerate(names)})
                sign = 1 if success else -1
                if sign*task <= 0:
                    errors.append(f"window={window} id={i} {label} {outcome} task符号错误")
                if sign*total <= 0:
                    errors.append(f"window={window} id={i} {label} {outcome} 正则后净收益符号错误")
            count_key = "recovery_successes" if success else "recovery_failures"
            per_window[str(window)][count_key] += 1
        per_window[str(window)]["trials"].append(result)
        if require_pairs and (result["pair_id"] is None or result["diagnostic_group"] not in ("normal", "strong_force")):
            raise ValueError("配对诊断缺少pair_id或normal/strong_force组别")
        if result["pair_id"] is not None:
            key = (window, type(result["pair_id"]).__name__, str(result["pair_id"]))
            pairs.setdefault(key, []).append(result)
    for (window, _, pair_key), members in pairs.items():
        bucket = per_window[str(window)]
        bucket["pair_count"] += 1
        by_group = {m["diagnostic_group"]: m for m in members}
        if len(members) != 2 or set(by_group) != {"normal", "strong_force"}:
            if require_pairs:
                errors.append(f"window={window} pair={pair_key} 配对不完整")
            bucket["excluded_pairs"].append(dict(pair_id=members[0]["pair_id"], reason="incomplete_pair"))
            continue
        good, bad = by_group["normal"], by_group["strong_force"]
        if good["outcome"] != "success" or bad["outcome"] != "failure":
            bucket["excluded_pairs"].append(dict(pair_id=good["pair_id"],
                reason="normal未真实恢复成功或strong_force未真实恢复失败",
                normal_outcome=good["outcome"], strong_force_outcome=bad["outcome"]))
            continue
        pair = dict(pair_id=good["pair_id"], success_id=good["id"], failure_id=bad["id"])
        for label in ("raw", "discounted"):
            delta_task = good[label]["task"]-bad[label]["task"]
            delta_regular = good[label]["regular"]-bad[label]["regular"]
            delta_total = delta_task+delta_regular
            pair[label] = dict(delta_task=delta_task, delta_regular=delta_regular, delta_total=delta_total,
                regular_cancellation_fraction=max(0., -delta_regular)/delta_task if delta_task > 0 else None)
            if delta_task <= 0 or delta_total <= 0:
                errors.append(f"window={window} pair={pair_key} {label} 成败奖励排序被抵消")
        bucket["pairs"].append(pair)
        bucket["eligible_pairs"] += 1
    for window, bucket in per_window.items():
        if require_windows and not bucket["trials"]:
            errors.append(f"window={window} 无首试次证据")
        if require_pairs and (require_windows or bucket["trials"]) and not bucket["eligible_pairs"]:
            errors.append(f"window={window} 无真实成功/失败配对")
    report = dict(passed=not errors, gamma=gamma, dt=dt,
        comparison="paired_normal_vs_strong_force_diagnostic",
        pairing_initial_state_verified_by="caller_checker",
        recovery_phases=list(RECOVERY_PHASES), hold_excluded=True,
        windows=per_window, errors=errors)
    if errors:
        raise RewardValidationError(errors, report)
    return report
