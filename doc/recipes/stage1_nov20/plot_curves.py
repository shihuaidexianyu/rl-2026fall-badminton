"""Draw doc/recipes/stage1_nov20/curves.png from curves.csv (parsed from the two Nov 20 console logs).

usage: python doc/recipes/stage1_nov20/plot_curves.py   (needs matplotlib; the Isaac venv has it)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import matplotlib.font_manager
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
CJK_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if CJK_FONT.exists():
    matplotlib.font_manager.fontManager.addfont(str(CJK_FONT))
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
EVENTS = ((297, "L0→L1"), (1925, "L1→L2"), (3000, "换 1 ms 精修"), (3200, "选用 model_3200"))


def load() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rows = list(csv.DictReader((HERE / "curves.csv").open()))
    # s1_polish re-logs iteration 2999 on resume; keep the s1_fast value for it
    seen, keep = set(), []
    for r in rows:
        it = int(r["iter"])
        if it in seen:
            continue
        seen.add(it)
        keep.append(r)
    it = np.array([int(r["iter"]) for r in keep])

    def col(name: str) -> np.ndarray:
        return np.array([float(r[name]) if r.get(name) not in (None, "") else np.nan for r in keep])

    return it, {
        k: col(k)
        for k in (
            "Mean reward",
            "Loco/ready_rate",
            "Loco/deadline_stable_rate",
            "Episode_Termination/fall",
            "Mean action noise std",
        )
    }


def smooth(y: np.ndarray, w: int = 15) -> np.ndarray:
    out = np.full_like(y, np.nan)
    for i in range(len(y)):
        seg = y[max(0, i - w + 1) : i + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg):
            out[i] = seg.mean()
    return out


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.axvspan(3000, 3400, color="#f2f1ee", zorder=0)
    for x, _ in EVENTS:
        ax.axvline(x, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)


def line(ax, it, y, color, label=None):
    ax.plot(it, y, color=color, linewidth=0.6, alpha=0.25, zorder=2)
    ax.plot(it, smooth(y), color=color, linewidth=2.0, label=label, zorder=3)


def main() -> None:
    it, c = load()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True, constrained_layout=True)
    a, b, d, e = axes.ravel()

    style(a, "平均回合奖励")
    line(a, it, c["Mean reward"], BLUE)
    for x, name in EVENTS:
        a.text(x + 30, 3, name, fontsize=8, color=INK2, rotation=90, va="bottom")
    a.set_ylim(0, 92)

    style(b, "训练中的到位率 / 截止稳定率")
    line(b, it, c["Loco/ready_rate"], BLUE, "到位率 ready_rate")
    line(b, it, c["Loco/deadline_stable_rate"], ORANGE, "截止稳定率 deadline_stable_rate")
    b.set_ylim(0, 0.75)
    b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    b.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK2)

    style(d, "跌倒率（回合因跌倒结束的比例，对数轴）")
    fall = c["Episode_Termination/fall"]
    line(d, it, np.clip(fall, 1e-3, None), BLUE)
    d.set_yscale("log")
    d.set_ylim(1e-3, 1.0)
    d.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    peak = int(np.nanargmax(np.where(it >= 3000, fall, np.nan)))
    d.annotate(
        f"峰值 {fall[peak]:.0%}（iter {it[peak]}）",
        (it[peak], fall[peak]),
        xytext=(2950, 0.3),
        ha="right",
        fontsize=9,
        color=INK2,
        arrowprops={"arrowstyle": "-", "color": INK2},
    )
    d.set_xlabel("训练轮次 (iteration)", color=INK2)

    style(e, "策略探索噪声 std（动作单位）")
    line(e, it, c["Mean action noise std"], BLUE)
    e.set_ylim(0.3, 0.52)
    e.set_xlabel("训练轮次 (iteration)", color=INK2)

    for ax in axes.ravel():
        ax.set_xlim(0, 3400)
    fig.suptitle(
        "11 月 20 日 Stage 1：s1_fast（5 ms×4，iter 0–2999）→ s1_polish（1 ms×20，灰底，iter 3000–3346）"
        "\n细线为每轮原值，粗线为 15 轮滑动平均",
        fontsize=11,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.savefig(HERE / "curves.png", dpi=130, facecolor="white")


if __name__ == "__main__":
    main()
