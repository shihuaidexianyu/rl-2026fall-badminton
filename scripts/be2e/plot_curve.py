#!/usr/bin/env python3
"""Lightweight training curve viewer for be2e console logs.

Reads ``logs/console/be2e_*.log`` directly and renders:
  * Instant high-res Unicode Braille plots + health diagnosis right in the terminal
  * Optional live auto-refresh mode (``--watch 10``)
  * Optional crisp PNG chart via matplotlib (``--png [path]``)
  * Optional zero-dependency offline SVG HTML dashboard (``--html [path]``)

Examples::

    python scripts/be2e/plot_curve.py                          # latest log in terminal
    python scripts/be2e/plot_curve.py --watch 10               # live dashboard every 10s
    python scripts/be2e/plot_curve.py --png                    # save PNG next to log
    python scripts/be2e/plot_curve.py --html                   # save standalone HTML
    python scripts/be2e/plot_curve.py --list                   # list all metric keys
    python scripts/be2e/plot_curve.py --metrics "Mean reward,Loco/track_kernel"
"""

from __future__ import annotations

import argparse
import glob
import io
import math
import os
import re
import select
import shutil
import subprocess
import sys
import termios
import time
from contextlib import redirect_stdout
from dataclasses import dataclass, field

# Unicode Braille 2x4 sub-pixel bit layout:
#   col 0: bits 0,1,2,6 (rows 0..3)
#   col 1: bits 3,4,5,7 (rows 0..3)
_BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)

_ITER_RE = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
_COMP_RE = re.compile(r"Computation:\s+([\d.]+)\s+steps/s")
_KV_RE = re.compile(r"^\s*([A-Za-z0-9_./ -]+?):\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")
_STR_KV_RE = re.compile(r"^\s*(Time elapsed|ETA|Iteration time):\s+(.+?)\s*$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# ANSI 256-color palette matching the dark PNG theme
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[38;5;242m"
_BORDER = "\033[38;5;60m"
_WHITE = "\033[1;97m"
_GREEN = "\033[38;5;114m"
_RED = "\033[38;5;203m"
_YELLOW = "\033[38;5;221m"
_CYAN = "\033[38;5;81m"
_PANEL_COLORS = (
    "\033[38;5;81m",  # 亮青（总回报）
    "\033[38;5;114m",  # 翠绿（进度）
    "\033[38;5;215m",  # 琥珀橙（速度跟踪）
    "\033[38;5;203m",  # 珊瑚红（跌倒率）
    "\033[38;5;177m",  # 丁香紫（抬脚腾空）
    "\033[38;5;80m",  # 青绿（存活步数）
)
_LOWER_IS_BETTER = ("fall", "fault", "miss", "err", "clip", "stall", "power_w", "head_vel", "foot_impact", "yaw_deg")


def _paint(text: str, code: str, color: bool) -> str:
    return f"{code}{text}{_RESET}" if color else text


def _vis_width(text: str) -> int:
    clean = _ANSI_RE.sub("", text)
    return sum(2 if ord(ch) > 0x2E80 and not (0x2800 <= ord(ch) <= 0x28FF) else 1 for ch in clean)


@dataclass
class ParsedLog:
    path: str
    iters: list[int] = field(default_factory=list)
    max_iters: int = 0
    series: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    elapsed: str = "-"
    eta: str = "-"
    iter_time: str = "-"
    latest_sps: float = 0.0

    def latest(self, key: str) -> float | None:
        pts = self.series.get(key)
        return pts[-1][1] if pts else None

    def is_stage3(self) -> bool:
        if any(k.startswith("SP/") for k in self.series):
            return True
        base = os.path.basename(self.path).lower()
        return ("s3" in base) or ("selfplay" in base)

    def is_stage2(self) -> bool:
        if self.is_stage3():
            return False
        if any(k.startswith(("Hit/", "HitCur/", "Hit2ABCurriculum/")) for k in self.series):
            return True
        base = os.path.basename(self.path).lower()
        return ("s2" in base) or ("hit" in base)

    def is_stage2c_turbo(self) -> bool:
        if self.is_async_hit_2ab() or not self.is_stage2():
            return False
        if "Diag/peak_speed_mps" in self.series or "Episode_Reward/chase_vel" in self.series:
            return True
        base = os.path.basename(self.path).lower()
        return ("s2c" in base) or ("turbo" in base)

    def is_polish(self) -> bool:
        if not self.is_stage2() or self.is_stage2c_turbo():
            return False
        if "Episode_Reward/joint_power" in self.series:
            return True
        return "polish" in os.path.basename(self.path).lower()

    def is_async_loco(self) -> bool:
        return any(key.startswith("LocoCurriculum/") for key in self.series)

    def is_async_hit_2ab(self) -> bool:
        return "Hit2ABCurriculum/active_2b_fraction" in self.series

    def is_sprint_probe(self) -> bool:
        if self.is_async_loco() or self.is_stage2() or self.is_stage3():
            return False
        if "Diag/move_speed_mps" in self.series:
            return True
        return "sprint" in os.path.basename(self.path).lower()

    def stage_label(self) -> str:
        if self.is_async_loco():
            return "阶段一 · 异步步法课程"
        if self.is_stage3():
            return "阶段三 · 战术自对弈"
        if self.is_async_hit_2ab():
            return "阶段二 A/B · 异步击球课程"
        if self.is_stage2c_turbo():
            return "阶段二C · 极速弹性底盘"
        if self.is_polish():
            return "阶段二 · 功率精修"
        if self.is_stage2():
            return "阶段二 · 击球与发球"
        if self.is_sprint_probe():
            return "冲刺探底 · 5ms 极限移速"
        return "阶段一 · 敏捷移动"


def parse_console_log(path: str) -> ParsedLog:
    """Parse an RSL-RL console log file into per-metric ``(iter, value)`` series."""
    out = ParsedLog(path=path)
    cur_iter: int | None = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            m = _ITER_RE.search(line)
            if m:
                cur_iter = int(m.group(1))
                out.max_iters = int(m.group(2))
                out.iters.append(cur_iter)
                continue
            if cur_iter is None:
                continue
            mc = _COMP_RE.search(line)
            if mc:
                sps = float(mc.group(1))
                out.latest_sps = sps
                out.series.setdefault("Steps/s", []).append((cur_iter, sps))
                continue
            ms = _STR_KV_RE.match(line)
            if ms:
                k, v = ms.group(1), ms.group(2)
                if k == "Time elapsed":
                    out.elapsed = v
                elif k == "ETA":
                    out.eta = v
                elif k == "Iteration time":
                    out.iter_time = v
                    try:
                        out.series.setdefault("Iteration time (s)", []).append((cur_iter, float(v.rstrip("s"))))
                    except ValueError:
                        pass
                continue
            mk = _KV_RE.match(line)
            if mk:
                key = mk.group(1).strip()
                val = float(mk.group(2))
                if math.isfinite(val):
                    out.series.setdefault(key, []).append((cur_iter, val))
    return out


def find_latest_log(pattern: str = "logs/console/be2e_*.log") -> str:
    files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"未找到日志文件 ({pattern})，请用 --log 指定日志路径。")
    return files[0]


def ema_smooth(values: list[float], alpha: float) -> list[float]:
    if not values or alpha <= 0.0:
        return list(values)
    beta = max(0.0, min(0.99, alpha))
    out = [values[0]]
    cur = values[0]
    for v in values[1:]:
        cur = beta * cur + (1.0 - beta) * v
        out.append(cur)
    return out


# 常用指标的纯中文名称映射（用于 PNG / HTML / 终端图头）
_CN_TITLES: dict[str, str] = {
    "Mean reward": "平均总回报",
    "Mean episode length": "平均存活步数",
    "Episode_Reward/progress_best": "前进进度奖励",
    "Episode_Reward/early_arrive": "早到急停奖励",
    "Episode_Reward/vel_track": "速度跟踪奖励",
    "Episode_Reward/yaw_track": "朝向跟踪奖励",
    "Episode_Reward/feet_air_time": "抬脚腾空奖励",
    "Episode_Reward/stall_penalty": "原地停滞惩罚",
    "Episode_Reward/goto_pos": "靠近目标奖励",
    "Episode_Reward/stop_speed": "到点停稳速度奖",
    "Episode_Reward/action_oob": "动作超限拉回罚",
    "Episode_Termination/fall": "回合跌倒率",
    "Loco/track_kernel": "速度跟踪精度",
    "Loco/ready_rate": "到点刹停达标率",
    "Loco/deadline_stable_rate": "截止稳定率",
    "Loco/racket_fail_rate": "球拍触地违例率",
    "Diag/action_clip_rate": "动作裁剪率",
    "Diag/mech_power_w": "综合功耗 (W)",
    "Diag/idle_power_w": "待机功耗 (W)",
    "Diag/peak_speed_mps": "峰值移速 (m/s)",
    "Diag/peak_speed_p90": "峰值移速 P90 (m/s)",
    "Diag/move_speed_mps": "巡航移速 (m/s)",
    "Diag/chase_speed_mps": "追球移速 (m/s)",
    "Diag/head_vel_rms": "头部抖动 (rad/s)",
    "Diag/foot_impact_peak_bw": "落地冲击 (xBW)",
    "Episode_Reward/joint_power": "分相节能罚项",
    "Episode_Reward/chase_vel": "追球冲刺速度奖",
    "Episode_Reward/head_quiet": "头部云台锁罚项",
    "Episode_Reward/foot_impact_soft": "膝踝落地减震罚项",
    "Episode_Reward/arm_elastic_damp": "手臂弹性减震罚项",
    "Curriculum/level": "当前课程等级",
    "Curriculum/ema_track": "速度跟踪 (升级EMA)",
    "Curriculum/ema_ready": "到点刹停 (升级EMA)",
    "Curriculum/ema_fall": "跌倒率 (升级EMA)",
    "Hit2ABCurriculum/active_2b_fraction": "2B 回合占比",
    "Hit2ABCurriculum/replay_fraction": "旧档回练占比",
    "Hit2ABCurriculum/L0_frontier_serve_pass": "2A 发球通过率",
    "Hit2ABCurriculum/L0_frontier_receive_pass": "2A 接发通过率",
    "Mean mean_kl loss": "策略 KL 散度",
    "Mean critic_ev loss": "价值函数拟合度 (EV)",
    "Mean actor_lr loss": "策略学习率",
    "Mean kl_early_stop loss": "KL 早停比例",
    "Mean action noise std": "动作探索标准差",
    "Hit/legal_return_rate": "合法回球率",
    "Hit/contact_rate": "有效触球率",
    "Hit/sweet_rate": "甜区击球率",
    "Hit/net_cross_rate": "合法过网率",
    "Hit/serve_legal_rate": "合法开球率",
    "Hit/receive_legal_rate": "接球合法率",
    "Hit/serve_high_fault": "开球超高违例率",
    "Hit/fall_rate": "击球跌倒率",
    "Hit/miss_rate": "漏球率",
    "Hit/land_err_m": "落点误差 (米)",
    "Hit/target_hit_1m_rate": "指哪打哪≤1m命中率",
    "Hit/forehand_rate": "真正手占比(右侧+正拍面)",
    "Hit/backhand_rate": "真反手占比(左侧+反拍面)",
    "Hit/forehand_face_rate": "正拍面(+X)击球占比",
    "Hit/backhand_face_rate": "反拍面(-X)击球占比",
    "Hit/right_ball_fh_rate": "右侧球正手达标率",
    "Hit/left_ball_bh_rate": "左侧球反手达标率",
    "Hit/fh_net_cross_rate": "正手真实过网率",
    "Hit/bh_net_cross_rate": "反手真实过网率",
    "Hit/fh_face_nz": "正拍面仰角法向 nz",
    "Hit/face_net_yaw_deg": "追球面网偏角 (°)",
    "Skill/mean_level": "逐环境闯关均级 (0→4)",
    "Skill/frac_L4": "L4 毕业环境占比",
    "Skill/L0_pass": "L0 近身正反手通过率",
    "Skill/L1_pass": "L1 精准落点通过率",
    "Skill/L2_pass": "L2 满场提速通过率",
    "Skill/L3_pass": "L3 四角极限通过率",
    "Skill/L4_pass": "L4 多拍抗扰通过率",
    "Hit/rally_legal_shots": "连续多拍合法拍数",
    "Jump/rate_all": "总起跳概率",
    "Jump/rate_smash": "扣杀/高球起跳概率",
    "Jump/height_cm": "质心跳升净高 (cm)",
    "Jump/peak_root_z": "起跳质心峰高 (m)",
    "Jump/timing_lead_s": "起跳提前时机 (s)",
    "Jump/contact_z_high": "扣杀/高球击球高 (m)",
    "Jump/airborne_hit_rate": "腾空同步扣杀率",
    "HitCur/receive_dist": "接球移动距离上限 (米)",
    "HitCur/receive_dist_p90": "接球距离 P90 (米)",
    "HitCur/bridge_scale": "探索桥梁退火系数",
    "SP/win_vs_base": "对硬编码基线胜率",
    "SP/win_vs_hist": "对历史池胜率",
    "SP/win_vs_self": "自对弈胜率",
    "SP/mean_rally_hits": "回合平均拍数",
    "SP/serve_fault_rate": "开球违例率",
    "SP/self_fall_rate": "自摔率",
    "SP/pool_size": "PFSP 快照数",
    "SP/phase_selfplay": "自对弈阶段标志",
    "SP/leave_rate": "策略放球出界率",
    "Steps/s": "仿真吞吐 (步/秒)",
}


def cn_title(key: str) -> str:
    if key.startswith("LocoCurriculum/"):
        short_key = key.removeprefix("LocoCurriculum/")
        if short_key.startswith("active_level_fraction/"):
            return f"{short_key.rsplit('/', 1)[-1]} 实际训练占比"
        if short_key.endswith("_frontier_pass"):
            return f"{short_key.split('_')[0]} 当前档单局通过率"
    return _CN_TITLES.get(key, key)


def panel_threshold(log: ParsedLog, key: str) -> tuple[float, str, bool] | None:
    """Return ``(target_value, short_label, lower_is_better)`` for curriculum upgrade/acceptance gates."""
    if log.is_async_loco() or log.is_async_hit_2ab():
        return None
    if log.is_stage3():
        if key == "SP/win_vs_base":
            return (0.65, "晋级/门禁≥0.65", False)
        if key == "SP/win_vs_hist":
            return (0.65, "新档≥0.65", False)
        if key == "SP/mean_rally_hits":
            return (4.0, "多拍≥4.0", False)
        if key == "SP/serve_fault_rate":
            return (0.05, "违例≤0.05", True)
        return None
    if log.is_stage2c_turbo():
        if key == "Diag/peak_speed_mps":
            return (2.8, "≥2.8", False)
        if key == "Diag/chase_speed_mps":
            return (2.2, "≥2.2", False)
        if key == "Diag/head_vel_rms":
            return (0.5, "≤0.5", True)
        if key == "Diag/foot_impact_peak_bw":
            return (2.8, "≤2.8", True)
        if key == "Hit/contact_rate":
            return (0.80, "≥0.80", False)
        if key == "Hit/land_err_m":
            return (0.80, "≤0.80", True)
        if key == "Hit/legal_return_rate":
            return (0.80, "≥0.80", False)
        if key == "Hit/fall_rate":
            return (0.04, "≤0.04", True)
        if key == "Hit/forehand_rate":
            return (0.40, "≥0.40", False)
        if key == "Hit/right_ball_fh_rate":
            return (0.80, "≥0.80", False)
        if key == "Hit/left_ball_bh_rate":
            return (0.80, "≥0.80", False)
        if key == "Hit/fh_net_cross_rate":
            return (0.70, "≥0.70", False)
        if key == "Hit/bh_net_cross_rate":
            return (0.70, "≥0.70", False)
        if key == "Hit/forehand_face_rate":
            return (0.45, "≥0.45", False)
        if key == "Hit/face_net_yaw_deg":
            return (75.0, "≤75°", True)
        if key == "Skill/mean_level":
            return (3.0, "≥3.0", False)
        if key == "Jump/rate_smash":
            return (0.50, "≥0.50", False)
        if key == "Jump/height_cm":
            return (12.0, "≥12cm", False)
        if key == "Jump/peak_root_z":
            return (0.80, "≥0.80", False)
        if key == "Jump/contact_z_high":
            return (1.55, "≥1.55", False)
        if key == "Jump/airborne_hit_rate":
            return (0.35, "≥0.35", False)
        return None
    if log.is_polish():
        if key == "Diag/mech_power_w":
            return (210.0, "省力参考≤210W", True)
        if key == "Hit/legal_return_rate":
            return (0.80, "保持≥0.80", False)
        if key == "Hit/serve_legal_rate":
            return (0.96, "发球≥0.96", False)
        if key == "Hit/fall_rate":
            return (0.04, "稳定≤0.04", True)
        if key == "Hit/land_err_m":
            return (0.80, "目标≤0.80", True)
        return None
    if log.is_stage2():
        in_2b = (log.latest("HitCur/bridge_scale") or 1.0) < 0.999 or (log.latest("HitCur/receive_dist") or 0.45) > 0.50
        if key == "Hit/legal_return_rate":
            return (0.72, "扩距≥0.72", False) if in_2b else (0.70, "2A→2B≥0.70", False)
        if key == "Hit/serve_legal_rate":
            return (0.92, "2A→2B≥0.92", False)
        if key == "Hit/fall_rate":
            return (0.05, "升级≤0.05", True)
        if key == "Hit/serve_high_fault":
            return (0.01, "违例≤0.01", True)
        if key == "Hit/land_err_m":
            return (0.80, "目标≤0.80", True)
        return None

    if log.is_sprint_probe():
        if key == "Diag/peak_speed_mps":
            return (2.8, "≥2.8", False)
        if key == "Diag/move_speed_mps":
            return (2.2, "≥2.2", False)
        if key == "Diag/peak_speed_p90":
            return (3.2, "≥3.2", False)
        if key == "Episode_Termination/fall":
            return (0.05, "≤0.05", True)
        return None

    lvl = int(round(log.latest("Curriculum/level") or 0.0))
    if key in ("Curriculum/ema_ready", "Loco/ready_rate"):
        return (0.90, "毕业≥0.90", False) if lvl >= 2 else (0.50, "L1→L2≥0.50", False)
    if key in ("Curriculum/ema_fall", "Episode_Termination/fall"):
        if lvl == 0:
            return (0.12, "L0→L1≤0.12", True)
        if lvl == 1:
            return (0.06, "L1→L2≤0.06", True)
        return (0.03, "毕业≤0.03", True)
    if key in ("Curriculum/ema_track", "Loco/track_kernel"):
        return (0.50, "L0→L1≥0.50", False)
    if key == "Loco/racket_fail_rate":
        return (0.01, "验收≤0.01", True)
    return None


def default_panels(log: ParsedLog) -> list[tuple[str, str]]:
    """Select the 6 panels centered on active curriculum promotion & acceptance criteria."""
    if log.is_stage3():
        keys = [
            "SP/win_vs_base",
            "SP/win_vs_hist",
            "SP/mean_rally_hits",
            "SP/self_fall_rate",
            "Mean reward",
            "SP/pool_size",
        ]
    elif log.is_async_hit_2ab():
        keys = [
            "Hit2ABCurriculum/active_2b_fraction",
            "Hit2ABCurriculum/replay_fraction",
            "Hit2ABCurriculum/L0_frontier_serve_pass",
            "Hit2ABCurriculum/L0_frontier_receive_pass",
            "Episode_Termination/fall",
            "Mean reward",
        ]
    elif log.is_stage2c_turbo():
        if "Skill/mean_level" in log.series:
            keys = [
                "Skill/mean_level",
                "Diag/peak_speed_mps",
                "Hit/contact_rate",
                "Hit/legal_return_rate",
                "Hit/land_err_m",
                "Hit/right_ball_fh_rate" if "Hit/right_ball_fh_rate" in log.series else "Hit/forehand_rate",
                "Hit/left_ball_bh_rate" if "Hit/left_ball_bh_rate" in log.series else "Hit/face_net_yaw_deg",
                "Hit/fall_rate",
            ]
        elif "Hit/forehand_rate" in log.series:
            keys = [
                "Diag/peak_speed_mps",
                "Diag/chase_speed_mps",
                "Hit/contact_rate",
                "Hit/legal_return_rate",
                "Hit/land_err_m",
                "Hit/forehand_rate",
                "Hit/face_net_yaw_deg",
                "Hit/fall_rate",
            ]
        elif "Jump/rate_smash" in log.series:
            keys = [
                "Diag/peak_speed_mps",
                "Diag/chase_speed_mps",
                "Hit/contact_rate",
                "Hit/land_err_m",
                "Jump/rate_smash",
                "Jump/height_cm",
                "Jump/contact_z_high",
                "Hit/fall_rate",
            ]
        else:
            keys = [
                "Diag/peak_speed_mps",
                "Diag/chase_speed_mps",
                "Hit/contact_rate",
                "Hit/land_err_m",
                "Hit/fall_rate",
                "Diag/head_vel_rms",
                "Hit/legal_return_rate",
                "Mean reward",
            ]
    elif log.is_polish():
        keys = [
            "Diag/mech_power_w",
            "Hit/legal_return_rate",
            "Hit/land_err_m",
            "Hit/fall_rate",
            "Hit/rally_legal_shots",
            "Mean action noise std",
            "Episode_Reward/joint_power",
            "Mean reward",
        ]
    elif log.is_stage2():
        keys = [
            "Hit/legal_return_rate",
            "Hit/serve_legal_rate",
            "Hit/fall_rate",
            "Hit/serve_high_fault",
            "Hit/land_err_m",
            "Mean reward",
            "Hit/contact_rate",
            "HitCur/receive_dist",
        ]
    elif log.is_async_loco():
        keys = [f"LocoCurriculum/L{i}_frontier_pass" for i in range(3)]
        keys.extend(f"LocoCurriculum/active_level_fraction/L{i}" for i in (2, 1, 0))
        keys.extend(("Episode_Termination/fall", "Mean reward", "Loco/track_kernel"))
    elif log.is_sprint_probe():
        keys = [
            "Diag/peak_speed_mps",
            "Diag/move_speed_mps",
            "Diag/peak_speed_p90",
            "Episode_Termination/fall",
            "Mean reward",
            "Diag/action_clip_rate",
            "Episode_Reward/feet_air_time",
            "Mean episode length",
        ]
    else:
        lvl = int(round(log.latest("Curriculum/level") or 0.0))
        ready_k = "Curriculum/ema_ready" if "Curriculum/ema_ready" in log.series else "Loco/ready_rate"
        fall_k = "Curriculum/ema_fall" if "Curriculum/ema_fall" in log.series else "Episode_Termination/fall"
        track_k = "Curriculum/ema_track" if "Curriculum/ema_track" in log.series else "Loco/track_kernel"
        if lvl == 0:
            # Row 1: active L0->L1 upgrade gates; Row 2: next-level gate & gait; Row 3: overall health
            keys = [
                track_k,
                fall_k,
                ready_k,
                "Episode_Reward/feet_air_time",
                "Mean reward",
                "Episode_Reward/progress_best",
                "Mean episode length",
            ]
        else:
            # Row 1: active L1->L2 / L2 graduation gates; Row 2: L0 track & racket gate; Row 3: overall health
            keys = [
                ready_k,
                fall_k,
                track_k,
                "Loco/racket_fail_rate",
                "Mean reward",
                "Episode_Reward/feet_air_time",
                "Episode_Reward/progress_best",
                "Mean episode length",
            ]
    max_panels = (
        8
        if (log.is_stage2c_turbo() and ("Hit/forehand_rate" in log.series or "Jump/rate_smash" in log.series))
        else 6
    )
    panels = [(k, cn_title(k)) for k in keys if k in log.series]
    return panels[:max_panels] if panels else [(k, cn_title(k)) for k in list(log.series)[:6]]


def diagnose_health(log: ParsedLog) -> list[str]:
    """Produce concise plain-Chinese diagnostic bullets + active upgrade gate checklist."""
    notes: list[str] = []
    if not log.iters:
        return ["⏳ 日志中尚未出现完整 iteration 输出（环境正在初始化）"]
    it = log.iters[-1]

    # Compact alerts (appended cleanly onto the guardrail line without duplicating plotted charts)
    alerts: list[str] = []
    kl_stop = log.latest("Mean kl_early_stop loss")
    if kl_stop is not None and kl_stop > 0.5 and it > 5:
        alerts.append(f"⚠️ KL早停 {kl_stop:.0%}")

    clip = log.latest("Diag/action_clip_rate")
    if clip is not None and clip > 0.05:
        alerts.append(f"⚠️ 裁剪 {clip:.1%}")

    if log.is_stage3():
        in_sp = (log.latest("SP/phase_selfplay") or 0.0) > 0.5
        srv_f = log.latest("SP/serve_fault_rate") or 0.0
        phase_str = "PFSP 自对弈" if in_sp else "硬编码热身"
        parts = [f"🏸 {phase_str}", f"开球违例 {srv_f:.1%} {'✅' if srv_f <= 0.05 else '⏳'}"]
        notes.append("  ·  ".join(parts + alerts))
    elif log.is_async_hit_2ab():
        active = log.latest("Hit2ABCurriculum/active_2b_fraction") or 0.0
        replay = log.latest("Hit2ABCurriculum/replay_fraction") or 0.0
        notes.append("  ·  ".join([f"实际 2B {active:.1%}", f"旧档回练 {replay:.1%}", *alerts]))
    elif log.is_stage2():
        lr = log.latest("Mean actor_lr loss")
        ev = log.latest("Mean critic_ev loss")
        kl = log.latest("Mean mean_kl loss")
        if lr is not None and lr == 0.0 and (kl is None or kl == 0.0):
            alerts.insert(0, f"🧊 Critic预热 EV={ev or 0.0:.2f}/0.85")
        ret = log.latest("Hit/legal_return_rate") or 0.0
        srv = log.latest("Hit/serve_legal_rate") or 0.0
        hf = log.latest("Hit/serve_high_fault") or 0.0
        fl = log.latest("Hit/fall_rate") or 0.0
        dist = log.latest("HitCur/receive_dist") or 0.80
        in_2b = (log.latest("HitCur/bridge_scale") or 1.0) < 0.999 or dist > 0.50
        if log.is_stage2c_turbo():
            # Strictly metrics NOT already plotted in the main charts (zero duplication!)
            ral = log.latest("Hit/rally_legal_shots") or 0.0
            miss = log.latest("Hit/miss_rate") or 0.0
            parts = [
                f"🛡️ 发球 {srv:.1%} {'✅' if srv >= 0.95 else '⏳'}",
                f"漏球 {miss:.1%}",
                f"扩距 {dist:.2f}m",
                f"多拍 {ral:.2f}",
            ]
            j_lead = log.latest("Jump/timing_lead_s")
            j_all = log.latest("Jump/rate_all")
            j_air = log.latest("Jump/airborne_hit_rate")
            if j_lead is not None:
                air_txt = f" · 同步空接 {j_air:.1%}" if j_air is not None else ""
                parts.append(f"起跳提前 {j_lead:.2f}s (总跳 {j_all or 0.0:.1%}{air_txt})")
            rfh = log.latest("Hit/right_ball_fh_rate")
            lbh = log.latest("Hit/left_ball_bh_rate")
            fh = log.latest("Hit/forehand_rate")
            bh = log.latest("Hit/backhand_rate")
            yaw_d = log.latest("Hit/face_net_yaw_deg")
            if rfh is not None:
                yaw_txt = f" · 偏角 {yaw_d:.0f}°" if yaw_d is not None else ""
                parts.append(f"右球正手 {rfh:.1%}/左球反手 {lbh or 0.0:.1%}{yaw_txt}")
            elif fh is not None:
                yaw_txt = f" · 偏角 {yaw_d:.0f}°" if yaw_d is not None else ""
                parts.append(f"正手 {fh:.1%}/反手 {bh or 0.0:.1%}{yaw_txt}")
            if "Skill/mean_level" in log.series:
                lv_bits = [
                    f"L{lv}:{log.latest(f'Skill/L{lv}_pass'):.0%}"
                    for lv in range(5)
                    if log.latest(f"Skill/L{lv}_pass") is not None
                ]
                f4 = log.latest("Skill/frac_L4")
                if lv_bits:
                    f4_txt = f" (毕业L4:{f4:.0%})" if f4 is not None else ""
                    parts.append("闯关 " + " ".join(lv_bits) + f4_txt)
            notes.append("  ·  ".join(parts + alerts))
        elif log.is_polish():
            parts = [
                f"🛡️ 发球 {srv:.1%} {'✅' if srv >= 0.96 else '⏳'}",
                f"超高 {hf:.1%} {'✅' if hf <= 0.01 else '⏳'}",
            ]
            notes.append("  ·  ".join(parts + alerts))
        elif not in_2b:
            parts = [
                f"🎯 2A→2B  回球 {ret:.1%}/70% {'✅' if ret >= 0.70 else '⏳'}",
                f"开球 {srv:.1%}/92% {'✅' if srv >= 0.92 else '⏳'}",
                f"超高 {hf:.1%} {'✅' if hf <= 0.01 else '⏳'}",
                f"跌倒 {fl:.1%} {'✅' if fl <= 0.05 else '⏳'}",
            ]
            notes.append("  ·  ".join(parts + alerts))
        else:
            parts = [
                f"🎯 2B 扩距 {dist:.2f}m",
                f"回球 {ret:.1%}/72% {'✅' if ret >= 0.72 else '⏳'}",
                f"跌倒 {fl:.1%}≤5% {'✅' if fl <= 0.05 else '⏳'}",
            ]
            notes.append("  ·  ".join(parts + alerts))
    elif log.is_async_loco():
        parts = []
        endings = {key: points[-1][1] for key, points in log.series.items() if points and points[-1][0] == it}
        for level in range(3):
            prefix = f"LocoCurriculum/L{level}"
            active = endings.get(f"LocoCurriculum/active_level_fraction/L{level}", 0.0)
            count = endings.get(f"{prefix}_frontier_samples", 0.0)
            passed = endings.get(f"{prefix}_frontier_pass")
            promoted = endings.get(f"{prefix}_promoted_count", 0.0)
            fallback = endings.get(f"{prefix}_fallback_count", 0.0)
            pass_text = "无计分局" if passed is None else f"通过 {passed:.0%} (n={count:.0f})"
            parts.append(f"L{level} 占 {active:.0%} · {pass_text} · 升 {promoted:.0f} / 降 {fallback:.0f}")
        notes.append("  |  ".join(parts + alerts))
    elif log.is_sprint_probe():
        ep_len = log.latest("Mean episode length") or 0.0
        air = log.latest("Episode_Reward/feet_air_time") or 0.0
        std = log.latest("Mean action noise std") or 0.0
        parts = [
            "🏃 纯冲刺探底（PD全扭矩解锁）",
            f"步长 {ep_len:.0f}/400",
            f"腾空 {air:.2f}",
            f"噪声 {std:.2f}",
        ]
        notes.append("  ·  ".join(parts + alerts))
    else:
        lvl = log.latest("Curriculum/level")
        air = log.latest("Episode_Reward/feet_air_time") or 0.0
        prog = log.latest("Episode_Reward/progress_best") or 0.0
        fall = log.latest("Episode_Termination/fall")
        ep_len = log.latest("Mean episode length")
        track = log.latest("Loco/track_kernel") or 0.0
        ema_track = log.latest("Curriculum/ema_track")
        ema_ready = log.latest("Curriculum/ema_ready")
        ema_fall = log.latest("Curriculum/ema_fall")
        racket = log.latest("Loco/racket_fail_rate") or 0.0
        if it >= 100 and air < 1e-4 and prog < 0.02:
            notes.append("🚨 疑似「死站不动」局部最优")
        elif it >= 150 and air < 0.005 and track < 0.02:
            notes.append(f"🚨 疑似「贴地慢蹭」（air={air:.4f}, prog={prog:.3f}）")
        elif it >= 80 and air > 0.05 and prog < 0.06 and track < 0.03:
            notes.append("🚨 疑似「原地踏步」刷分")
        elif it >= 60 and (fall or 0.0) > 0.85 and track > 0.12 and (ep_len or 400.0) < 120.0:
            notes.append("🚨 疑似「鱼跃扑倒」刷速度分")
        if lvl is not None:
            li = int(round(lvl))
            t_v = ema_track if ema_track is not None else track
            r_v = ema_ready if ema_ready is not None else (log.latest("Loco/ready_rate") or 0.0)
            f_v = ema_fall if ema_fall is not None else (fall or 0.0)
            if li == 0:
                parts = [
                    f"🎯 L0→L1  跟踪 {t_v:.2f}/0.50 {'✅' if t_v >= 0.50 else '⏳'}",
                    f"跌倒 {f_v:.1%}≤12% {'✅' if f_v <= 0.12 else '⏳'}",
                ]
            elif li == 1:
                parts = [
                    f"🎯 L1→L2  刹停 {r_v:.1%}/50% {'✅' if r_v >= 0.50 else '⏳'}",
                    f"跌倒 {f_v:.1%}≤6% {'✅' if f_v <= 0.06 else '⏳'}",
                ]
            else:
                parts = [
                    f"🏆 L2 毕业  刹停 {r_v:.1%}/90% {'✅' if r_v >= 0.90 else '⏳'}",
                    f"跌倒 {f_v:.1%}≤3% {'✅' if f_v <= 0.03 else '⏳'}",
                    f"拍触地 {racket:.1%}≤1% {'✅' if racket <= 0.01 else '⏳'}",
                ]
            notes.append("  ·  ".join(parts + alerts))
        elif alerts:
            notes.append("  ·  ".join(alerts))
    return notes


def _fmt(v: float) -> str:
    av = abs(v)
    if av >= 1000:
        return f"{v:,.0f}"
    if av >= 10:
        return f"{v:.2f}"
    if av >= 0.1 or av == 0.0:
        return f"{v:.3f}"
    return f"{v:.4f}"


def render_braille_box(
    pts: list[tuple[int, float]],
    title: str,
    width: int = 38,
    height: int = 7,
    smooth: float = 0.0,
    *,
    color: bool = True,
    line_color: str = _CYAN,
    lower_is_better: bool = False,
    threshold: tuple[float, str, bool] | None = None,
) -> list[str]:
    """Render a compact high-resolution Unicode Braille line plot with optional dashed upgrade line."""
    if not pts:
        return [f" {_paint(title, _WHITE, color)}: {_paint('(暂无数据)', _DIM, color)}"]
    xs = [p[0] for p in pts]
    ys_raw = [p[1] for p in pts]
    ys = ema_smooth(ys_raw, smooth) if smooth > 0.0 else ys_raw

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if threshold is not None:
        t_val = threshold[0]
        y_min = min(y_min, t_val)
        y_max = max(y_max, t_val)
        span = max(y_max - y_min, abs(t_val) * 0.2, 0.05)
        if t_val >= y_max - 1e-9:
            y_max = t_val + 0.08 * span
        if t_val <= y_min + 1e-9 and y_min > 0.0:
            y_min = max(0.0, t_val - 0.08 * span)
    if abs(y_max - y_min) < 1e-9:
        pad = max(abs(y_max) * 0.1, 0.1)
        y_min -= pad
        y_max += pad
    if x_max == x_min:
        x_max = x_min + 1

    pw = width * 2
    ph = height * 4
    grid = [[0] * width for _ in range(height)]

    def plot_px(px: int, py: int) -> None:
        if 0 <= px < pw and 0 <= py < ph:
            cx, subx = divmod(px, 2)
            cy, suby = divmod(py, 4)
            grid[cy][cx] |= _BRAILLE_BITS[suby][subx]

    # Map points and connect consecutive pixels with Bresenham segments
    prev_px: int | None = None
    prev_py: int | None = None
    for x, y in zip(xs, ys):
        px = int(round((x - x_min) / (x_max - x_min) * (pw - 1)))
        py = int(round((1.0 - (y - y_min) / (y_max - y_min)) * (ph - 1)))
        if prev_px is not None and prev_py is not None:
            steps = max(abs(px - prev_px), abs(py - prev_py), 1)
            for s in range(steps + 1):
                ix = int(round(prev_px + (px - prev_px) * s / steps))
                iy = int(round(prev_py + (py - prev_py) * s / steps))
                plot_px(ix, iy)
        else:
            plot_px(px, py)
        prev_px, prev_py = px, py

    t_row: int | None = None
    t_bits = 0
    if threshold is not None:
        t_val, t_lbl, t_low = threshold
        t_py = max(0, min(ph - 1, int(round((1.0 - (t_val - y_min) / (y_max - y_min)) * (ph - 1)))))
        t_row, t_suby = divmod(t_py, 4)
        t_bits = _BRAILLE_BITS[t_suby][0] | _BRAILLE_BITS[t_suby][1]

    cur_v = ys_raw[-1]
    dot = _paint("●", line_color, color)
    delta = ys_raw[-1] - ys_raw[0]
    sign = "+" if delta >= 0 else ""
    improved = (delta <= 0) if lower_is_better else (delta >= 0)
    delta_col = _GREEN if improved else _RED
    delta_str = _paint(f"({sign}{_fmt(delta)})", delta_col, color) if len(ys_raw) > 1 else ""
    if threshold is not None:
        t_val, t_lbl, t_low = threshold
        met = (cur_v <= t_val) if t_low else (cur_v >= t_val)
        tag = f"[{t_lbl}{'✓' if met else ''}]"
        tag_col = _GREEN if met else _YELLOW
        header = (
            f" {dot} {_paint(title, _WHITE, color)} "
            f"{_paint(_fmt(cur_v), _BOLD + line_color, color)} "
            f"{delta_str} {_paint(tag, tag_col, color)}"
        )
    else:
        header = (
            f" {dot} {_paint(title, _WHITE, color)} "
            f"{_paint(_fmt(cur_v), _BOLD + line_color, color)} {delta_str}"
        )

    y_hi = _paint(f"{_fmt(y_max):>8} ┐", _DIM, color)
    y_mid = _paint(f"{_fmt(0.5 * (y_min + y_max)):>8} │", _DIM, color)
    y_bar = _paint(f"{' ' * 8} │", _DIM, color)
    y_lo = _paint(f"{_fmt(y_min):>8} └", _DIM, color)
    y_thr = _paint(f"{_fmt(threshold[0]):>8} ▸", _YELLOW, color) if threshold is not None else y_bar
    blank_y = " " * 8
    t_ch = chr(0x2800 + t_bits)

    def row_str(r: int) -> str:
        row_cells = grid[r]
        if r != t_row:
            return _paint("".join(chr(0x2800 + c) for c in row_cells), line_color, color)
        # Render gold dashed horizontal upgrade line on empty cells at exact Braille subpixel height
        out: list[str] = []
        for idx, c in enumerate(row_cells):
            if c != 0:
                out.append(_paint(chr(0x2800 + c), line_color, color))
            elif idx % 2 == 0:
                out.append(_paint(t_ch, _YELLOW, color))
            else:
                out.append("\u2800")
        return "".join(out)

    lines = [header]
    lines.append(
        (y_thr if t_row == 0 and threshold is not None and abs(threshold[0] - y_max) > 1e-6 else y_hi) + row_str(0)
    )
    mid_row = height // 2
    for r in range(1, height - 1):
        if r == t_row:
            gutter = y_thr
        elif r == mid_row:
            gutter = y_mid
        else:
            gutter = y_bar
        lines.append(gutter + row_str(r))
    if height > 1:
        last_r = height - 1
        gutter = y_thr if t_row == last_r and threshold is not None and abs(threshold[0] - y_min) > 1e-6 else y_lo
        lines.append(gutter + row_str(last_r))
    x_axis = f"{x_min}" + " " * max(1, width - len(str(x_min)) - len(str(x_max))) + f"{x_max}"
    lines.append(_paint(f"{blank_y}  {x_axis}", _DIM, color))
    return lines


_HW_CPU_PREV: tuple[str, float, float, float] | None = None


def _read_cgroup_cpu() -> tuple[float, float] | None:
    """Return ``(usage_sec, quota_cores)`` from cgroup v2 when available."""
    try:
        usage_usec: float | None = None
        with open("/sys/fs/cgroup/cpu.stat", encoding="utf-8") as f:
            for line in f:
                if line.startswith("usage_usec "):
                    usage_usec = float(line.split()[1])
                    break
        if usage_usec is None:
            return None
        quota_cores = float(os.cpu_count() or 1)
        try:
            with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as f:
                parts = f.read().strip().split()
                if len(parts) == 2 and parts[0] != "max":
                    quota_cores = max(0.1, float(parts[0]) / max(float(parts[1]), 1.0))
        except OSError:
            pass
        return usage_usec * 1e-6, quota_cores
    except OSError:
        return None


def _read_proc_cpu() -> tuple[float, float] | None:
    """Return ``(busy_jiffies, total_jiffies)`` from ``/proc/stat``."""
    try:
        with open("/proc/stat", encoding="utf-8") as f:
            parts = f.readline().split()
        if len(parts) < 5 or parts[0] != "cpu":
            return None
        vals = [float(x) for x in parts[1:9]]
        total = sum(vals)
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0.0)
        return total - idle, total
    except OSError:
        return None


def _sample_ram_gb() -> tuple[float, float] | None:
    """Return ``(used_gb, total_gb)`` using cgroup v2 limit when present, else ``/proc/meminfo``."""
    try:
        with open("/sys/fs/cgroup/memory.current", encoding="utf-8") as f:
            cur_b = float(f.read().strip())
        with open("/sys/fs/cgroup/memory.max", encoding="utf-8") as f:
            raw_max = f.read().strip()
        if raw_max != "max":
            max_b = float(raw_max)
            if max_b > 0:
                return cur_b / (1024.0**3), max_b / (1024.0**3)
    except (OSError, ValueError):
        pass
    try:
        mem: dict[str, float] = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, _, rest = line.partition(":")
                if k in ("MemTotal", "MemAvailable"):
                    mem[k] = float(rest.split()[0])
        if "MemTotal" in mem and "MemAvailable" in mem and mem["MemTotal"] > 0:
            tot_gb = mem["MemTotal"] / (1024.0**2)
            used_gb = (mem["MemTotal"] - mem["MemAvailable"]) / (1024.0**2)
            return used_gb, tot_gb
    except (OSError, ValueError):
        pass
    return None


def _sample_gpu_stats() -> list[dict[str, float]]:
    """Query local NVIDIA GPUs via ``nvidia-smi`` (zero Python dependency, ~20 ms)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[dict[str, float]] = []
    for line in out.strip().splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 4:
            continue

        def _f(idx: int) -> float:
            try:
                return float(cols[idx])
            except (IndexError, ValueError):
                return 0.0

        mem_used_mib = _f(1)
        mem_tot_mib = max(_f(2), 1.0)
        gpus.append(
            {
                "util": _f(0),
                "mem_used_gb": mem_used_mib / 1024.0,
                "mem_tot_gb": mem_tot_mib / 1024.0,
                "mem_pct": 100.0 * mem_used_mib / mem_tot_mib,
                "temp": _f(3),
                "power_w": _f(4),
                "power_lim_w": _f(5),
            }
        )
    return gpus


def _sample_hw_telemetry() -> tuple[list[dict[str, float]], tuple[float, float, float] | None, tuple[float, float] | None]:
    """Collect GPU, real-time CPU (overlapped with nvidia-smi latency), and RAM metrics."""
    global _HW_CPU_PREV
    now0 = time.monotonic()
    cg0 = _read_cgroup_cpu()
    pr0 = None if cg0 is not None else _read_proc_cpu()
    if _HW_CPU_PREV is None:
        if cg0 is not None:
            _HW_CPU_PREV = ("cg", now0, cg0[0], cg0[1])
        elif pr0 is not None:
            _HW_CPU_PREV = ("proc", now0, pr0[0], pr0[1])

    gpus = _sample_gpu_stats()
    ram = _sample_ram_gb()

    # Ensure >= 0.12 s elapsed for accurate one-shot CPU sampling (zero extra wait in --watch mode)
    if _HW_CPU_PREV is not None and (time.monotonic() - _HW_CPU_PREV[1]) < 0.12:
        time.sleep(max(0.0, 0.12 - (time.monotonic() - _HW_CPU_PREV[1])))

    cpu_info: tuple[float, float, float] | None = None
    now1 = time.monotonic()
    if _HW_CPU_PREV is not None and _HW_CPU_PREV[0] == "cg":
        cg1 = _read_cgroup_cpu()
        if cg1 is not None:
            dt = max(now1 - _HW_CPU_PREV[1], 1e-4)
            cores_used = max(0.0, (cg1[0] - _HW_CPU_PREV[2]) / dt)
            quota = cg1[1]
            cpu_pct = min(100.0, 100.0 * cores_used / max(quota, 0.1))
            cpu_info = (cpu_pct, cores_used, quota)
            _HW_CPU_PREV = ("cg", now1, cg1[0], quota)
    elif _HW_CPU_PREV is not None and _HW_CPU_PREV[0] == "proc":
        pr1 = _read_proc_cpu()
        if pr1 is not None:
            dtot = max(pr1[1] - _HW_CPU_PREV[3], 1e-4)
            dbusy = max(0.0, pr1[0] - _HW_CPU_PREV[2])
            ncpu = float(os.cpu_count() or 1)
            cpu_pct = min(100.0, 100.0 * dbusy / dtot)
            cpu_info = (cpu_pct, ncpu * cpu_pct / 100.0, ncpu)
            _HW_CPU_PREV = ("proc", now1, pr1[0], pr1[1])
    return gpus, cpu_info, ram


def format_hw_status_line(*, color: bool = True) -> str:
    """Build a compact colorized GPU / VRAM / CPU / RAM live status line."""
    gpus, cpu_info, ram = _sample_hw_telemetry()
    sep = f" {_paint('|', _DIM, color)} "
    parts: list[str] = []

    if gpus:
        g = gpus[0]
        u = g["util"]
        u_col = _GREEN if u >= 60.0 else (_YELLOW if u >= 20.0 else _RED)
        bw = 8
        bf = int(round(bw * min(max(u / 100.0, 0.0), 1.0)))
        gbar = _paint("█" * bf, u_col, color) + _paint("░" * (bw - bf), _DIM, color)
        m_pct = g["mem_pct"]
        m_col = _GREEN if m_pct < 75.0 else (_YELLOW if m_pct < 90.0 else _RED)
        gpu_tag = "GPU" if len(gpus) == 1 else "GPU0"
        mem_txt = f"{g['mem_used_gb']:.1f}/{g['mem_tot_gb']:.1f}GB ({m_pct:.0f}%)"
        parts.append(f"{_paint('🖥️ ' + gpu_tag, _WHITE, color)} {_paint(f'{u:3.0f}%', _BOLD + u_col, color)} [{gbar}]")
        parts.append(f"显存 {_paint(mem_txt, m_col, color)}")
        if g["power_w"] > 0.0:
            p_txt = f"{g['temp']:.0f}°C {g['power_w']:.0f}W"
            parts.append(_paint(p_txt, _CYAN, color))
        elif g["temp"] > 0.0:
            parts.append(_paint(f"{g['temp']:.0f}°C", _CYAN, color))
    else:
        parts.append(_paint("🖥️ GPU 不可用", _DIM, color))

    if cpu_info is not None:
        cpct, cused, cquota = cpu_info
        c_col = _GREEN if cpct < 75.0 else (_YELLOW if cpct < 90.0 else _RED)
        q_str = f"{cquota:.0f}" if abs(cquota - round(cquota)) < 0.05 else f"{cquota:.1f}"
        parts.append(f"CPU {_paint(f'{cpct:3.0f}% ({cused:.1f}/{q_str}核)', c_col, color)}")

    if ram is not None:
        r_used, r_tot = ram
        r_pct = 100.0 * r_used / max(r_tot, 1e-3)
        r_col = _GREEN if r_pct < 80.0 else (_YELLOW if r_pct < 92.0 else _RED)
        parts.append(f"内存 {_paint(f'{r_used:.1f}/{r_tot:.0f}GB ({r_pct:.0f}%)', r_col, color)}")

    return " " + sep.join(parts)


def print_terminal_dashboard(
    log: ParsedLog,
    panels: list[tuple[str, str]],
    smooth: float = 0.0,
    *,
    color: bool = True,
    show_table: bool = False,
) -> None:
    """Print clean zero-duplication summary header, live GPU/CPU bar, and 2-column Braille plots."""
    term_cols, term_rows = shutil.get_terminal_size((110, 44))
    cur_it = log.iters[-1] if log.iters else 0
    pct = (100.0 * cur_it / log.max_iters) if log.max_iters > 0 else 0.0
    bar_w = 12
    filled = int(round(bar_w * min(max(pct / 100.0, 0.0), 1.0)))
    bar = _paint("█" * filled, _CYAN, color) + _paint("░" * (bar_w - filled), _DIM, color)
    stage_label = log.stage_label()
    notes = diagnose_health(log)

    rule_w = min(106, max(64, term_cols - 1))
    rule = _paint("━" * rule_w, _BORDER, color)
    sps_txt = f"{log.latest_sps / 1000.0:.1f}k 步/s" if log.latest_sps >= 1000.0 else f"{log.latest_sps:.0f} 步/s"
    dot = _paint(" · ", _DIM, color)
    print(rule)
    print(
        f" {_paint('📊 ' + stage_label, _WHITE, color)}  "
        f"[{bar}] {_paint(f'{cur_it}/{log.max_iters} ({pct:.1f}%)', _BOLD + _CYAN, color)}"
        f"{dot}{_paint(sps_txt, _GREEN, color)} ({log.iter_time}/轮)"
        f"{dot}{log.elapsed} / 剩 {log.eta}"
    )
    print(format_hw_status_line(color=color))
    for note in notes:
        if note.startswith("🚨"):
            c = _BOLD + _RED
        elif note.startswith("⚠️"):
            c = _BOLD + _YELLOW
        elif note.startswith(("🏃", "🏸")):
            c = _GREEN
        else:
            c = _CYAN
        print(f" {_paint(note, c, color)}")
    print(rule)

    if not log.iters:
        return

    # Auto-fit Braille box height to terminal rows (freed 8+ rows by omitting redundant table by default!)
    n_plot_rows = max(1, math.ceil(len(panels) / 2))
    table_rows = (2 + len(panels)) if show_table else 0
    fixed_rows = 4 + len(notes) + table_rows + 2
    avail_per_row = (term_rows - fixed_rows) // n_plot_rows
    box_h = max(4, min(8, avail_per_row - 3))
    box_w = 38
    col_w = 54
    rendered = [
        render_braille_box(
            log.series.get(k, []),
            title,
            box_w,
            box_h,
            smooth,
            color=color,
            line_color=_PANEL_COLORS[i % len(_PANEL_COLORS)],
            lower_is_better=any(tok in k.lower() for tok in _LOWER_IS_BETTER),
            threshold=panel_threshold(log, k),
        )
        for i, (k, title) in enumerate(panels)
    ]
    for i in range(0, len(rendered), 2):
        left = rendered[i]
        right = rendered[i + 1] if i + 1 < len(rendered) else [""] * len(left)
        n_rows = max(len(left), len(right))
        for r in range(n_rows):
            l_txt = left[r] if r < len(left) else ""
            r_txt = right[r] if r < len(right) else ""
            pad = max(2, col_w - _vis_width(l_txt))
            print(f"{l_txt}{' ' * pad}{r_txt}")
        print()

    if not show_table:
        return

    # Compact Chinese milestone table (up to 6 evenly spaced iterations)
    n_it = len(log.iters)
    idxs = sorted({int(round(j * (n_it - 1) / min(5, n_it - 1))) for j in range(min(6, n_it))}) if n_it > 1 else [0]
    pick_iters = [log.iters[i] for i in idxs]
    lookup = {k: dict(log.series.get(k, [])) for k, _ in panels}

    def rpad(text: str, width: int) -> str:
        return " " * max(1, width - _vis_width(text)) + text

    name_w = 22
    col_w_tbl = 11
    hdr_lbl = "指标"
    hdr = _paint(hdr_lbl + " " * (name_w - _vis_width(hdr_lbl)), _BOLD + _CYAN, color)
    for j, it in enumerate(pick_iters):
        col = rpad(f"第{it}轮", col_w_tbl)
        hdr += _paint(col, _BOLD + (_WHITE if j == len(pick_iters) - 1 else _CYAN), color)
    print(hdr)
    print(_paint("─" * (name_w + col_w_tbl * len(pick_iters)), _BORDER, color))
    for i, (k, title) in enumerate(panels):
        c = _PANEL_COLORS[i % len(_PANEL_COLORS)]
        lbl = f"● {title}"
        row = _paint("● ", c, color) + _paint(title, _WHITE, color) + " " * max(1, name_w - _vis_width(lbl))
        for j, it in enumerate(pick_iters):
            v = lookup[k].get(it)
            cell = rpad(_fmt(v) if v is not None else "-", col_w_tbl)
            row += _paint(cell, _BOLD + c, color) if j == len(pick_iters) - 1 else cell
        print(row)


def save_png(log: ParsedLog, panels: list[tuple[str, str]], out_path: str, smooth: float = 0.6) -> str:
    """Export a high-DPI dark-mode multi-panel PNG chart via matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(panels)
    cols = 2 if n > 1 else 1
    rows = math.ceil(n / cols)
    plt.style.use("dark_background")
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "AR PL KaitiM GB", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(rows, cols, figsize=(7.2 * cols, 3.5 * rows), dpi=140, squeeze=False)
    fig.patch.set_facecolor("#11161d")

    colors = ("#4fc3f7", "#81c784", "#ffb74d", "#e57373", "#ba68c8", "#4dd0e1")
    for idx, (key, title) in enumerate(panels):
        ax = axes[idx // cols][idx % cols]
        ax.set_facecolor("#161c26")
        pts = log.series.get(key, [])
        thr = panel_threshold(log, key)
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            c = colors[idx % len(colors)]
            ax.plot(xs, ys, color=c, alpha=0.30, linewidth=1.0, label="原始值")
            if smooth > 0.0 and len(ys) > 2:
                ax.plot(xs, ema_smooth(ys, smooth), color=c, linewidth=2.0, label="平滑曲线")
            else:
                ax.plot(xs, ys, color=c, linewidth=2.0)
            t_note = f"  |  {thr[1]}" if thr is not None else ""
            ax.set_title(f"{title}（最新：{_fmt(ys[-1])}{t_note}）", fontsize=11, color="#e6edf3", pad=7)
        else:
            ax.set_title(f"{title}（暂无数据）", fontsize=11, color="#8b949e")
        if thr is not None:
            ax.axhline(thr[0], color="#ffd54f", linestyle="--", linewidth=1.3, alpha=0.9, label=thr[1])
            ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.set_xlabel("训练轮数", fontsize=8.5, color="#9da7b3")
        ax.grid(True, color="#2b3442", linestyle="--", linewidth=0.6)
        ax.tick_params(colors="#9da7b3", labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#3b4554")

    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    cur_it = log.iters[-1] if log.iters else 0
    pct = (100.0 * cur_it / log.max_iters) if log.max_iters > 0 else 0.0
    stage_label = f"{log.stage_label()}训练曲线"
    fig.suptitle(
        f"{stage_label}  |  进度：第 {cur_it}/{log.max_iters} 轮 ({pct:.1f}%)  |  "
        f"吞吐：{log.latest_sps:,.0f} 步/秒  |  已用时：{log.elapsed}",
        fontsize=12,
        color="#f0f6fc",
        y=0.992,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _svg_panel(
    pts: list[tuple[int, float]],
    title: str,
    color: str,
    smooth: float = 0.6,
    threshold: tuple[float, str, bool] | None = None,
) -> str:
    w, h = 540, 210
    pad_l, pad_r, pad_t, pad_b = 58, 18, 28, 28
    if not pts:
        return f'<div class="card"><h3>{title}</h3><p class="empty">暂无数据</p></div>'
    xs = [p[0] for p in pts]
    ys_raw = [p[1] for p in pts]
    ys_s = ema_smooth(ys_raw, smooth) if smooth > 0.0 else ys_raw
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(min(ys_raw), min(ys_s)), max(max(ys_raw), max(ys_s))
    if threshold is not None:
        y_min = min(y_min, threshold[0])
        y_max = max(y_max, threshold[0])
    if abs(y_max - y_min) < 1e-9:
        y_min -= 0.1
        y_max += 0.1
    if x_max == x_min:
        x_max = x_min + 1

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * (w - pad_l - pad_r)

    def sy(y: float) -> float:
        return pad_t + (1.0 - (y - y_min) / (y_max - y_min)) * (h - pad_t - pad_b)

    raw_poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys_raw))
    sm_poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys_s))
    grid_lines = []
    for frac in (0.0, 0.5, 1.0):
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="#2b3442" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" fill="#9da7b3" font-size="11">{_fmt(yv)}</text>'
        )
    thr_svg = ""
    t_badge = ""
    if threshold is not None:
        ty = sy(threshold[0])
        thr_svg = (
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{w - pad_r}" y2="{ty:.1f}" '
            f'stroke="#ffd54f" stroke-width="1.5" stroke-dasharray="6,4"/>'
            f'<text x="{w - pad_r - 4}" y="{max(pad_t + 10, ty - 4):.1f}" text-anchor="end" '
            f'fill="#ffd54f" font-size="11">{threshold[1]}</text>'
        )
        t_badge = f" · {threshold[1]}"
    return (
        f'<div class="card">'
        f'<h3>{title} <span class="val">最新 {_fmt(ys_raw[-1])}{t_badge}</span></h3>'
        f'<svg viewBox="0 0 {w} {h}" width="100%">'
        + "".join(grid_lines)
        + thr_svg
        + f'<polyline fill="none" stroke="{color}" stroke-opacity="0.28" stroke-width="1.3" points="{raw_poly}"/>'
        + f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{sm_poly}"/>'
        + f'<text x="{pad_l}" y="{h - 6}" fill="#9da7b3" font-size="11">第 {x_min} 轮</text>'
        + f'<text x="{w - pad_r}" y="{h - 6}" text-anchor="end" fill="#9da7b3" font-size="11">第 {x_max} 轮</text>'
        + "</svg></div>"
    )


def save_html(
    log: ParsedLog, panels: list[tuple[str, str]], out_path: str, smooth: float = 0.6, refresh_s: int = 0
) -> str:
    """Export a zero-dependency standalone HTML dashboard with crisp inline SVG curves."""
    colors = ("#4fc3f7", "#81c784", "#ffb74d", "#e57373", "#ba68c8", "#4dd0e1")
    cards = "\n".join(
        _svg_panel(log.series.get(k, []), title, colors[i % len(colors)], smooth, threshold=panel_threshold(log, k))
        for i, (k, title) in enumerate(panels)
    )
    notes = "".join(f"<li>{n}</li>" for n in diagnose_health(log))
    cur_it = log.iters[-1] if log.iters else 0
    stage_label = f"{log.stage_label()}训练曲线"
    refresh_meta = f'<meta http-equiv="refresh" content="{refresh_s}">' if refresh_s > 0 else ""
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">{refresh_meta}
<title>{stage_label} - {os.path.basename(log.path)}</title>
<style>
  body {{ background:#0d1117; color:#e6edf3; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; margin:18px; }}
  .head {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px 18px; margin-bottom:16px; }}
  .head h2 {{ margin:0 0 8px 0; font-size:17px; }}
  .meta {{ color:#8b949e; font-size:13px; margin-bottom:8px; }}
  .notes {{ margin:6px 0 0 18px; padding:0; font-size:13px; line-height:1.6; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:14px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:12px 14px; }}
  .card h3 {{ margin:0 0 6px 0; font-size:14px; display:flex; justify-content:space-between; }}
  .val {{ color:#58a6ff; font-family:monospace; }}
  .empty {{ color:#8b949e; font-size:13px; }}
</style>
</head>
<body>
  <div class="head">
    <h2>{stage_label}（{os.path.basename(log.path)}）</h2>
    <div class="meta">第 {cur_it}/{log.max_iters} 轮 &nbsp;|&nbsp; 吞吐 {log.latest_sps:,.0f} 步/秒 &nbsp;|&nbsp; 单轮 {log.iter_time} &nbsp;|&nbsp; 已用时 {log.elapsed} &nbsp;|&nbsp; 预计剩余 {log.eta}</div>
    <ul class="notes">{notes}</ul>
  </div>
  <div class="grid">{cards}</div>
</body>
</html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", default=None, help="Path to console log (default: latest logs/console/be2e_*.log).")
    parser.add_argument("--metrics", default=None, help="Comma-separated metric keys to plot.")
    parser.add_argument("--list", action="store_true", help="List all available metric keys in the log and exit.")
    parser.add_argument(
        "--smooth", type=float, default=0.5, help="EMA smoothing for PNG/HTML (0..0.95; terminal uses 0)."
    )
    parser.add_argument(
        "--term_smooth", type=float, default=0.0, help="Optional EMA smoothing for terminal Braille plots."
    )
    parser.add_argument("--watch", type=int, default=0, help="Auto-refresh terminal view every N seconds (0=once).")
    parser.add_argument("--png", nargs="?", const="AUTO", default=None, help="Save PNG chart (optional path).")
    parser.add_argument(
        "--html", nargs="?", const="AUTO", default=None, help="Save standalone SVG HTML (optional path)."
    )
    parser.add_argument("--table", action="store_true", help="Also print historical milestone table below plots.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI 256-color terminal styling.")
    args = parser.parse_args(argv)
    use_color = (not args.no_color) and (os.environ.get("NO_COLOR") is None)

    def run_once() -> ParsedLog:
        log_path = args.log or find_latest_log()
        log = parse_console_log(log_path)
        if args.list:
            print(f"Available metrics in {log_path} ({len(log.series)} keys):")
            for k in sorted(log.series):
                print(f"  {k:<36} ({cn_title(k)})  latest={_fmt(log.series[k][-1][1])}")
            return log
        if args.metrics:
            keys = [m.strip() for m in args.metrics.split(",") if m.strip()]
            panels = [(k, cn_title(k)) for k in keys]
        else:
            panels = default_panels(log)
        print_terminal_dashboard(log, panels, smooth=args.term_smooth, color=use_color, show_table=args.table)
        stem = os.path.splitext(log_path)[0]
        if args.png is not None:
            p_out = f"{stem}.png" if args.png == "AUTO" else args.png
            save_png(log, panels, p_out, smooth=args.smooth)
            print(f"\n🖼️  PNG 已保存: {p_out}")
        if args.html is not None:
            h_out = f"{stem}.html" if args.html == "AUTO" else args.html
            save_html(log, panels, h_out, smooth=args.smooth, refresh_s=args.watch)
            print(f"🌐 HTML 已保存: {h_out}")
        return log

    if args.watch > 0:
        # Alternate screen + hidden cursor + SGR mouse capture + cbreak no-echo:
        # swallows all scroll gestures & stray keys; only q / Q / Ctrl-C exits immediately.
        is_tty = sys.stdin.isatty()
        fd = sys.stdin.fileno() if is_tty else -1
        old_termios = None
        if is_tty:
            old_termios = termios.tcgetattr(fd)
            attrs = termios.tcgetattr(fd)
            attrs[3] &= ~(termios.ECHO | termios.ICANON)  # no echo, char-by-char; keep ISIG for Ctrl-C
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSADRAIN, attrs)
        sys.stdout.write("\033[?1049h\033[?25l\033[?1000h\033[?1006h")
        sys.stdout.flush()
        try:
            while True:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    log_now = run_once()
                    ts = time.strftime("%H:%M:%S")
                    footer = f"刷新 {ts} (每 {args.watch}s) · {os.path.basename(log_now.path)} · 按 q 退出"
                    print(f" {_paint(footer, _DIM, use_color)}")
                frame = "\033[H" + "\033[K\n".join(buf.getvalue().splitlines()) + "\033[K\033[J"
                sys.stdout.write(frame)
                sys.stdout.flush()

                deadline = time.monotonic() + args.watch
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    if not is_tty:
                        time.sleep(min(rem, 0.2))
                        continue
                    ready, _, _ = select.select([fd], [], [], min(rem, 0.2))
                    if ready:
                        chunk = os.read(fd, 4096)
                        if not chunk:
                            return 0
                        # Strip ANSI CSI/mouse escape sequences (arrows, wheel scroll, etc.) before checking exit keys
                        cleaned = re.sub(rb"\x1b\[[0-9;?<>]*[ -/]*[@-~]", b"", chunk)
                        if any(b in cleaned for b in (b"q", b"Q", b"\x03")):
                            return 0
        except KeyboardInterrupt:
            return 0
        finally:
            sys.stdout.write("\033[?1006l\033[?1000l\033[?25h\033[?1049l")
            sys.stdout.flush()
            if old_termios is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_termios)
    else:
        run_once()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
