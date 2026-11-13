"""本地实时训练 leaderboard：直接读取现有 TensorBoard 日志，不改训练流程。

    streamlit run code/dashboard.py --server.port 8501

训练曲线带探索噪声；确定性课程复测和官方对战验收在页面底部单独列出。
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = ROOT / "logs/rsl_rl/badmintonlab_pipeline_v4"
EVAL_ROOT = ROOT / "logs/eval"
SKILL_ROOT = ROOT / "logs/skill"
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
LESSONS = (
    ("S0a_default", "S0a 默认站稳", "站稳"),
    ("S0b_persistent", "S0b 持久站稳", "站稳"),
    ("S1a_near", "S1a 近距移动", "移动"),
    ("S1b_medium", "S1b 中距移动", "移动"),
    ("S1c_court", "S1c 全场移动", "移动"),
    ("S2a_contact", "S2a 原地触球", "原地击球"),
    ("S2b_height_low", "S2b 低点击球", "原地击球"),
    ("S2c_height_high", "S2c 高低点击球", "原地击球"),
    ("S3a_direction10", "S3a 方向 10°", "方向控制"),
    ("S3b_direction20", "S3b 方向 20°", "方向控制"),
    ("S3c_direction35", "S3c 方向 35°", "方向控制"),
    ("S4_impulse_legal", "S4 合法回球", "合法回球"),
    ("S5a_move_hit", "S5a 移动击球", "移动击球"),
    ("S5b_court_hit", "S5b 全场击球", "移动击球"),
    ("S6a_noise", "S6a 噪声连续", "连续多拍"),
    ("S6b_continuous", "S6b 连续三拍", "连续多拍"),
)
GLOBAL_TAGS = {
    "命令成功": "Pipeline/command_success_rate",
    "击球成功": "Pipeline/hit_command_success_rate",
    "触球率": "Pipeline/contact_rate",
    "到位率": "Pipeline/arrival_rate",
    "摔倒率": "Pipeline/fall",
    "保持质量": "Pipeline/hold_quality",
    "动作标准差": "Policy/mean_noise_std",
    "学习率": "Loss/learning_rate",
    "吞吐": "Perf/total_fps",
}


class ConfigLoader(yaml.SafeLoader):
    """只增加 Isaac YAML 的元组与切片，不执行任意 Python 对象。"""


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
ConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:builtins.slice",
    lambda loader, node: slice(*loader.construct_sequence(node)),
)


@dataclass(frozen=True)
class Run:
    name: str
    label: str
    path: Path
    event: Path | None
    modified: float
    env: dict
    agent: dict


def short_run_name(name: str) -> str:
    return re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", name)


def compact_run_name(name: str) -> str:
    label = short_run_name(name).removeprefix("v4r2_")
    label = re.sub(r"_\d+k_\d{8}$", "", label)
    return label if len(label) <= 36 else label[:33] + "…"


def read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        return yaml.load(stream, Loader=ConfigLoader) or {}


def discover_runs(root: Path) -> list[Run]:
    if not root.is_dir():
        return []
    runs = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        events = list(path.glob("events.out.tfevents.*"))
        env_path, agent_path = path / "params/env.yaml", path / "params/agent.yaml"
        if not events and not env_path.is_file():
            continue
        event = max(events, key=lambda item: item.stat().st_mtime) if events else None
        candidates = events + [env_path, agent_path]
        modified = max((item.stat().st_mtime for item in candidates if item.exists()), default=path.stat().st_mtime)
        runs.append(Run(
            name=path.name,
            label=compact_run_name(path.name),
            path=path,
            event=event,
            modified=modified,
            env=read_yaml(env_path),
            agent=read_yaml(agent_path),
        ))
    return sorted(runs, key=lambda run: run.modified, reverse=True)


def config_label(run: Run) -> str:
    env = run.env
    if env.get("adaptive_curriculum"):
        lessons = env.get("curriculum_lessons") or ()
        text = f"自适应 {len(lessons)} 课" if lessons else "自适应课程"
    else:
        index = int(env.get("lesson", 0))
        text = LESSONS[index][1].split(" ", 1)[0] if 0 <= index < len(LESSONS) else f"课程 {index}"
    if env.get("contact_warmup"):
        text += f" · 热身 {float(env.get('contact_warmup_level', 0)):.2g}"
    low = env.get("incoming_velocity_min", (0, 0, 0))
    high = env.get("incoming_velocity_max", (0, 0, 0))
    if any(value != 0 for value in tuple(low) + tuple(high)):
        text += " · 变速来球"
    return text


def read_scalars(path: Path) -> dict[str, dict[str, np.ndarray]]:
    accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0})
    accumulator.Reload()
    result = {}
    for tag in accumulator.Tags()["scalars"]:
        events = accumulator.Scalars(tag)
        result[tag] = {
            "step": np.asarray([event.step for event in events], dtype=np.int64),
            "value": np.asarray([event.value for event in events], dtype=np.float64),
            "wall_time": np.asarray([event.wall_time for event in events], dtype=np.float64),
        }
    return result


def finite_series(data: dict, tag: str, before: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    series = data.get(tag)
    if not series:
        return np.empty(0, dtype=np.int64), np.empty(0)
    steps, values = series["step"], series["value"]
    mask = np.isfinite(values)
    if before is not None:
        mask &= steps <= before
    return steps[mask], values[mask]


def window_stats(data: dict, tag: str, window: int = 20, before: int | None = None) -> dict:
    steps, values = finite_series(data, tag, before)
    if not len(values):
        return {"value": None, "delta": None, "step": None, "samples": 0}
    recent = values[-window:]
    previous = values[-2 * window:-window]
    return {
        "value": float(np.mean(recent)),
        "delta": float(np.mean(recent) - np.mean(previous)) if len(previous) else None,
        "step": int(steps[-1]),
        "samples": len(recent),
    }


def ratio_sum(data: dict, numerator: str, denominator: str, indices: np.ndarray) -> float | None:
    den = finite_series(data, denominator)[1]
    num = finite_series(data, numerator)[1]
    if not len(den) or len(den) != len(num):
        return None
    total = float(np.sum(den[indices]))
    return float(np.sum(num[indices]) / total) if total > 0 else None


def lesson_snapshot(data: dict, slug: str, window: int = 20) -> dict:
    prefix = f"Pipeline/lesson/{slug}"
    steps, episodes = finite_series(data, f"{prefix}/count/episodes")
    occupied = np.flatnonzero(episodes > 0)
    empty = {
        "score": None, "episode_success": None, "command_success": None, "delta": None,
        "episodes": 0, "commands": 0, "step": None, "fall": None, "probability": None,
    }
    if not len(occupied):
        return empty
    recent = occupied[-window:]
    previous = occupied[-2 * window:-window]
    episode_success = ratio_sum(data, f"{prefix}/count/successes", f"{prefix}/count/episodes", recent)
    command_success = ratio_sum(data, f"{prefix}/count/successful_commands", f"{prefix}/count/commands", recent)
    score = episode_success if slug.startswith("S0") else command_success
    old_score = None
    if len(previous):
        old_score = (ratio_sum(data, f"{prefix}/count/successes", f"{prefix}/count/episodes", previous)
                     if slug.startswith("S0") else
                     ratio_sum(data, f"{prefix}/count/successful_commands", f"{prefix}/count/commands", previous))
    step = int(steps[recent[-1]])
    commands = finite_series(data, f"{prefix}/count/commands")[1]
    return {
        "score": score,
        "episode_success": episode_success,
        "command_success": command_success,
        "delta": score - old_score if score is not None and old_score is not None else None,
        "episodes": int(round(float(np.sum(episodes[recent])))),
        "commands": int(round(float(np.sum(commands[recent])))) if len(commands) == len(episodes) else 0,
        "step": step,
        "fall": window_stats(data, "Pipeline/fall", before=step)["value"],
        "probability": window_stats(data, f"Pipeline/curriculum/{slug}/probability", before=step)["value"],
    }


def last_step(data: dict) -> int:
    # rsl-rl 另有 Train/*/time 序列，横轴是墙钟时间，不能混入训练轮数。
    for tag in ("Train/mean_reward", "Pipeline/fall", "Loss/surrogate"):
        series = data.get(tag)
        if series and len(series["step"]):
            return int(series["step"][-1])
    steps = [int(series["step"][-1]) for tag, series in data.items() if not tag.endswith("/time") and len(series["step"])]
    return max(steps, default=0)


def run_summary(run: Run, data: dict, now: float) -> dict:
    age = max(0, now - run.modified)
    row = {
        "状态": "● 实时" if age <= 120 else "○ 静默",
        "运行": run.label,
        "课程与难度": config_label(run),
        "轮数": last_step(data),
        "最近更新": datetime.fromtimestamp(run.modified).strftime("%m-%d %H:%M:%S"),
    }
    for name, tag in GLOBAL_TAGS.items():
        row[name] = window_stats(data, tag)["value"]
    delta = window_stats(data, "Pipeline/command_success_rate")["delta"]
    row["命令成功趋势"] = delta
    return row


def trend_text(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value * 100:+.1f} pp"


def load_evaluation_file(path: Path) -> tuple[dict | None, dict | None]:
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError, UnicodeDecodeError):
        return None, None
    if isinstance(data, dict) and isinstance(data.get("summary"), dict) and "A" in data["summary"]:
        meta, summary = data.get("meta", {}), data["summary"]["A"]
        serves = summary.get("serves") or 0
        official = {
            "模型": meta.get("a", {}).get("name", path.stem),
            "对手": meta.get("b", {}).get("name", "—"),
            "时间": meta.get("started", "—"),
            "回合": summary.get("rallies"),
            "胜率": summary.get("win_rate"),
            "开球触球率": summary.get("serve_hit", 0) / serves if serves else None,
            "摔倒率": summary.get("fell", 0) / summary["rallies"] if summary.get("rallies") else None,
        }
        return official, None
    if isinstance(data, dict) and "checkpoint" in data and "command_success_rate" in data:
        checkpoint = Path(data["checkpoint"])
        level = data.get("contact_warmup_level")
        course = f"击球热身 {level:.2g}" if data.get("contact_warmup") and level is not None else "课程复测"
        replay = {
            "模型": f"{compact_run_name(checkpoint.parent.name)}@{checkpoint.stem}",
            "设置": course,
            "控制步": data.get("control_steps"),
            "完整 episodes": data.get("completed_episodes"),
            "命令成功率": data.get("command_success_rate"),
            "触球率": data.get("contact_rate"),
            "摔倒率": data.get("fall_rate"),
            "保持质量": data.get("hold_quality_mean"),
            "完成": bool(data.get("complete")),
        }
        return None, replay
    return None, None


def discover_evaluations(roots: tuple[Path, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    official, replay = [], []
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.json"):
            if path.stat().st_size > 32 * 1024 * 1024:
                continue
            first, second = load_evaluation_file(path)
            if first:
                official.append(first)
            if second:
                replay.append(second)
    official.sort(key=lambda row: str(row["时间"]), reverse=True)
    replay.sort(key=lambda row: row["模型"], reverse=True)
    return pd.DataFrame(official), pd.DataFrame(replay)


def discover_runs_cached(root: str) -> list[Run]:
    # 不用 st.cache_data 返回脚本自定义 dataclass：Streamlit 重载后旧 pickle 的 __main__.Run 会反序列化失败。
    # 这里只扫目录和两个 YAML；较贵的事件数据仍在 read_scalars_cached 按文件变化缓存。
    return discover_runs(Path(root))


@st.cache_data(show_spinner=False)
def read_scalars_cached(path: str, modified: float, size: int) -> dict:
    del modified, size  # 缓存键：文件变化后重新读取，否则复用旧结果
    return read_scalars(Path(path))


@st.cache_data(ttl=15, show_spinner=False)
def discover_evaluations_cached(roots: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    return discover_evaluations(tuple(Path(root) for root in roots))


def percentage_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        if column in result:
            result[column] = pd.to_numeric(result[column], errors="coerce") * 100
    return result


def line_chart(frame: pd.DataFrame, selected: list[str]) -> alt.Chart:
    color = alt.Color(
        "运行:N",
        scale=alt.Scale(domain=selected, range=list(PALETTE[:len(selected)])),
        legend=alt.Legend(title=None, labelColor="#52514e", orient="bottom", columns=2, symbolType="stroke", symbolStrokeWidth=2),
    )
    base = alt.Chart(frame).encode(
        x=alt.X("轮数:Q", scale=alt.Scale(zero=False), axis=alt.Axis(grid=False, tickMinStep=1)),
        y=alt.Y("成绩:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
        color=color,
    )
    lines = base.mark_line(strokeWidth=2).encode(
        tooltip=[alt.Tooltip("运行:N"), alt.Tooltip("轮数:Q"), alt.Tooltip("成绩:Q", format=".1%")]
    )
    endpoints = frame.sort_values("轮数").groupby("运行", sort=False).tail(1)
    points = alt.Chart(endpoints).mark_point(size=64, filled=True, stroke="#fcfcfb", strokeWidth=2).encode(
        x="轮数:Q", y="成绩:Q", color=color,
        tooltip=[alt.Tooltip("运行:N"), alt.Tooltip("轮数:Q"), alt.Tooltip("成绩:Q", format=".1%")],
    )
    labels = alt.Chart(endpoints).mark_text(align="left", dx=7, fontSize=11, color="#52514e").encode(
        x="轮数:Q", y="成绩:Q", text=alt.Text("成绩:Q", format=".0%"),
    )
    return (lines + points + labels).properties(
        height=330, background="#fcfcfb", padding={"left": 8, "right": 46, "top": 12, "bottom": 8}
    ).configure_axis(
        labelColor="#898781", titleColor="#52514e", gridColor="#e1e0d9", domainColor="#c3c2b7", gridWidth=1
    ).configure_view(strokeWidth=0)


CSS = """
<style>
:root { --court:#147d64; --ink:#17252b; --muted:#60716f; --line:#dce5e0; --surface:#fcfcfb; }
.stApp { background:#f9faf8; color:var(--ink); }
[data-testid="stAppViewContainer"] { background:#f9faf8; }
[data-testid="stHeader"] { background:rgba(249,250,248,.92); }
[data-testid="stMainBlockContainer"] { max-width:1500px; padding-top:1.5rem; }
[data-testid="stSidebar"] { background:#f0f5f2; }
.mast { border-top:5px solid var(--court); border-bottom:1px solid var(--line); padding:18px 0 16px; margin-bottom:12px; }
.mast h1 { font-size:1.85rem; line-height:1.2; margin:0 0 6px; font-weight:720; letter-spacing:-.02em; }
.mast p { color:var(--muted); margin:0; max-width:72ch; }
.live-note { color:var(--muted); font-size:.86rem; margin-top:8px; }
h2 { font-size:1.25rem !important; letter-spacing:-.01em; padding-top:.5rem; }
h3 { font-size:1.02rem !important; }
[data-testid="stMetric"] { border-top:2px solid var(--court); padding-top:8px; }
[data-testid="stDataFrame"] { font-variant-numeric:tabular-nums; }
button:focus-visible, input:focus-visible { outline:2px solid var(--court) !important; outline-offset:2px; }
@media (max-width:640px) { [data-testid="stMainBlockContainer"] { padding-left:1rem; padding-right:1rem; } .mast h1 { font-size:1.55rem; } }
</style>
"""


@st.fragment(run_every=15)
def sidebar_controls() -> list[str]:
    runs = discover_runs_cached(str(RUNS_ROOT))
    st.header("对比范围")
    if not runs:
        st.warning(f"没有找到训练运行：{RUNS_ROOT}")
        return []
    only_v4r2 = st.toggle("只看 v4r2", value=True)
    query = st.text_input("筛选运行名", placeholder="例如 E3、T1、F").strip().lower()
    candidates = [run for run in runs if (not only_v4r2 or "v4r2" in run.name) and query in run.name.lower()]
    if not candidates:
        st.info("没有符合筛选条件的运行。")
        return []
    by_name = {run.name: run for run in candidates}
    selected = st.multiselect(
        "加载运行（最多 8 条）",
        options=list(by_name),
        default=[run.name for run in candidates[:6]],
        format_func=lambda name: by_name[name].label,
        max_selections=8,
        help="按文件变化缓存；历史运行只有选中后才读取。",
    )
    st.caption("每 15 秒刷新；近两分钟有日志更新才标为“实时”。")
    return selected


@st.fragment(run_every=15)
def live_dashboard(selected_names: list[str]) -> None:
    runs = discover_runs_cached(str(RUNS_ROOT))
    by_name = {run.name: run for run in runs}
    selected_names = [name for name in selected_names if name in by_name]
    if not selected_names:
        st.info("在左侧选择至少一条运行。")
        return

    loaded, errors = {}, []
    for name in selected_names:
        run = by_name[name]
        if run.event is None:
            errors.append(f"{run.label}：尚无 TensorBoard 事件")
            continue
        try:
            loaded[name] = read_scalars_cached(str(run.event), run.event.stat().st_mtime, run.event.stat().st_size)
        except Exception as error:  # 单个正在写入或损坏的日志不应让整页退出
            errors.append(f"{run.label}：{error}")
    for error in errors:
        st.warning(error)
    if not loaded:
        st.info("选中的运行还没有可读指标。")
        return

    st.subheader("当前运行")
    now = time.time()
    ordered_names = sorted(loaded, key=lambda name: by_name[name].modified, reverse=True)
    summary = pd.DataFrame([run_summary(by_name[name], loaded[name], now) for name in ordered_names])
    summary = percentage_columns(summary, ["命令成功", "击球成功", "到位率", "摔倒率", "保持质量", "命令成功趋势"])
    st.dataframe(
        summary[[
            "状态", "运行", "课程与难度", "轮数", "命令成功", "击球成功", "到位率", "摔倒率",
            "保持质量", "动作标准差", "学习率", "吞吐", "命令成功趋势", "最近更新",
        ]],
        hide_index=True,
        width="stretch",
        column_config={
            name: st.column_config.NumberColumn(name, format="%.1f%%")
            for name in ("命令成功", "击球成功", "到位率", "摔倒率", "保持质量")
        } | {
            "命令成功趋势": st.column_config.NumberColumn(format="%+.1f pp"),
            "动作标准差": st.column_config.NumberColumn(format="%.3f"),
            "学习率": st.column_config.NumberColumn(format="%.2g"),
            "吞吐": st.column_config.NumberColumn(format="%.0f 步/s"),
        },
    )
    st.caption("表格是最近 20 轮均值；趋势是相对前 20 轮的命令成功率变化。不同课程与难度不能直接比较总分。")

    st.subheader("能力矩阵")
    focus_name = st.selectbox(
        "选择一条运行查看 16 门课",
        options=list(loaded),
        format_func=lambda name: by_name[name].label,
    )
    rows = []
    for slug, label, group in LESSONS:
        snapshot = lesson_snapshot(loaded[focus_name], slug)
        rows.append({
            "能力": label,
            "类别": group,
            "成绩": snapshot["score"],
            "命令成功": snapshot["command_success"],
            "严格 episode": snapshot["episode_success"],
            "趋势": trend_text(snapshot["delta"]),
            "样本": snapshot["episodes"],
            "选课概率": snapshot["probability"],
            "截止轮": snapshot["step"],
        })
    capabilities = percentage_columns(pd.DataFrame(rows), ["成绩", "命令成功", "严格 episode", "选课概率"])
    st.dataframe(
        capabilities,
        hide_index=True,
        width="stretch",
        height=620,
        column_config={
            "成绩": st.column_config.ProgressColumn("成绩", min_value=0, max_value=100, format="%.1f%%"),
            "命令成功": st.column_config.NumberColumn(format="%.1f%%"),
            "严格 episode": st.column_config.NumberColumn(format="%.1f%%"),
            "选课概率": st.column_config.NumberColumn(format="%.1f%%"),
            "样本": st.column_config.NumberColumn(help="最近 20 个有 episode 结算的记录点"),
        },
    )
    st.caption("S0 的主成绩是严格 episode 成功率，其余课程是命令成功率。空值表示这条运行最近没有该课程的样本。")

    st.subheader("同课程排行榜与曲线")
    controls = st.columns([2, 1.4, 1])
    with controls[0]:
        lesson_label = st.selectbox("课程", [item[1] for item in LESSONS])
    slug = LESSONS[[item[1] for item in LESSONS].index(lesson_label)][0]
    metric_options = ["success"] if slug.startswith("S0") else ["command_success_rate", "success"]
    with controls[1]:
        metric = st.selectbox("指标", metric_options, format_func=lambda key: "严格 episode 成功率" if key == "success" else "命令成功率")
    with controls[2]:
        smoothing = st.selectbox("曲线平滑", [1, 5, 20, 50], index=2, help="按有数值的记录点做滚动平均；排行榜固定用 20 个有样本点")

    ranking = []
    for name, data in loaded.items():
        snapshot = lesson_snapshot(data, slug)
        value = snapshot["episode_success"] if metric == "success" else snapshot["command_success"]
        if value is None:
            continue
        ranking.append({
            "运行": by_name[name].label,
            "课程与难度": config_label(by_name[name]),
            "成绩": value,
            "样本": snapshot["episodes"],
            "近期摔倒": snapshot["fall"],
            "截止轮": snapshot["step"],
            "趋势": trend_text(snapshot["delta"]),
        })
    if ranking:
        board = percentage_columns(pd.DataFrame(ranking).sort_values("成绩", ascending=False), ["成绩", "近期摔倒"])
        st.dataframe(
            board,
            hide_index=True,
            width="stretch",
            column_config={
                "成绩": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                "近期摔倒": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
        st.caption("只按同一门课排序；热身等级、来球速度和课程集合仍可能不同，必须同时看“课程与难度”。")
    else:
        st.info("选中的运行没有这门课的排行榜样本。")

    tag = f"Pipeline/lesson/{slug}/{metric}"
    chart_rows = []
    for name, data in loaded.items():
        steps, values = finite_series(data, tag)
        if not len(values):
            continue
        rolled = pd.Series(values).rolling(smoothing, min_periods=1).mean().to_numpy()
        chart_rows.extend({"运行": by_name[name].label, "轮数": int(step), "成绩": float(value)}
                          for step, value in zip(steps, rolled))
    if chart_rows:
        chart_data = pd.DataFrame(chart_rows)
        labels = [by_name[name].label for name in loaded if (chart_data["运行"] == by_name[name].label).any()]
        st.altair_chart(line_chart(chart_data, labels), width="stretch")
        with st.expander("查看曲线数据表"):
            st.dataframe(
                percentage_columns(chart_data, ["成绩"]),
                hide_index=True,
                width="stretch",
                column_config={"成绩": st.column_config.NumberColumn(format="%.2f%%")},
            )
    else:
        st.info("选中的运行没有这门课的曲线数据。")

    st.subheader("确定性复测与对战验收")
    st.caption("这里不与带探索噪声的训练曲线混排。课程复测来自 play.py --metrics；对战来自 bl-eval 的现有 JSON。")
    official, replay = discover_evaluations_cached((str(EVAL_ROOT), str(SKILL_ROOT)))
    tabs = st.tabs([f"课程复测（{len(replay)}）", f"官方对战（{len(official)}）"])
    with tabs[0]:
        if replay.empty:
            st.info("尚无标准位置的课程复测。可用 play.py --episodes N --metrics <results/skill/某文件.json> 写入。")
        else:
            st.dataframe(
                percentage_columns(replay, ["命令成功率", "触球率", "摔倒率", "保持质量"]),
                hide_index=True,
                width="stretch",
                column_config={name: st.column_config.NumberColumn(format="%.1f%%")
                               for name in ("命令成功率", "触球率", "摔倒率", "保持质量")},
            )
    with tabs[1]:
        if official.empty:
            st.info("尚无对战验收结果。")
        else:
            st.dataframe(
                percentage_columns(official, ["胜率", "开球触球率", "摔倒率"]),
                hide_index=True,
                width="stretch",
                column_config={name: st.column_config.NumberColumn(format="%.1f%%")
                               for name in ("胜率", "开球触球率", "摔倒率")},
            )


def main() -> None:
    st.set_page_config(page_title="羽球训练台", page_icon="🏸", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="mast"><h1>羽球训练台</h1>'
        '<p>按能力、课程和难度查看训练进展；只有同口径的成绩才进入排行榜。</p>'
        '<div class="live-note">每 15 秒读取现有日志 · 不修改训练进程</div></div>',
        unsafe_allow_html=True,
    )
    with st.sidebar:
        selected = sidebar_controls()
    live_dashboard(selected)


if __name__ == "__main__":
    main()
