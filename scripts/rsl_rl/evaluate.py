"""用 play 分支的官方评测环境让两个模型对战，统计胜率、开球、回球和失分原因。

用法（先 ``source activate.sh``，包已 editable 安装；Isaac Lab 脚本直接运行）::

    python scripts/rsl_rl/evaluate.py <名>@7000 zero --a-config <导出的 policy_N_player_cfg.py> --no_swap
    python scripts/rsl_rl/evaluate.py /abs/a.pt /abs/b.pt --num_envs 100 --num_rallies 10

模型写法：``zero``、TorchScript 文件、训练存档 ``model_N.pt``、``<训练名>[@<轮数>]``。
后两种先调用 ``export_policy.py`` 导出并自检，结果缓存在训练目录的 ``exported/`` 下。
命令接口的模型要带自己的 ``--a-config``/``--b-config``（导出时一并生成）。

比赛规则和计分与官方 ``scripts/rsl_rl/play.py`` 完全相同：同一个环境（play 分支的
``BadmintonLab-Game-Play``）、同样每个控制步把各自的观测喂给各自的模型、同样用 ``MatchScore``
计分。多做了三件事：

1. **记录结束原因。** play 分支只在 ``info`` 里给出胜方和两个违例标志，下网、出界、落地等原因
   在环境重置时就清掉了。这里给环境的击球判定、回合判定、重置三个函数各包一层，在回合被判定的
   那个物理步读出原因。包装只读不写，不改变环境的任何状态。
2. **两侧都测。** 默认前一半球场 A 在 player_0 侧（x<0 半场），后一半在 player_1 侧；``--no_swap`` 关闭。
3. **自我核对。** 每个回合按原因推出的失分方必须与环境判的胜方一致，按球场累计的比分必须与
   ``MatchScore`` 一致，不一致会在报告里标出。

结果打印成表格，写入 ``logs/eval/<时间>_<A>_vs_<B>.json`` 和同名 ``.txt``，并在
``logs/eval/summary.csv`` 追加一行。
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import datetime
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PLAY_DIR = Path(os.environ.get("BADMINTON_PLAY_DIR", REPO.parent / "eval-play")).resolve()
if not PLAY_DIR.is_dir():
    PLAY_DIR = next(
        (parent / "eval-play" for parent in REPO.parents if (parent / "eval-play").is_dir()),
        PLAY_DIR,
    )
EVAL_DIR = Path(os.environ.get("BADMINTON_EVAL_DIR", REPO / "logs" / "eval"))
EXPORT_SCRIPT = Path(__file__).resolve().with_name("export_policy.py")

# 评测环境用上游 play 分支的源码（eval-play 工作树，含它的 match_score.py），它和本仓库的包同名：
# 排在最前面，导入的才是官方评测环境。导入后还会再核对一次路径。
sys.path[:0] = [str(PLAY_DIR / "source" / "badmintonlab_game"), str(PLAY_DIR / "scripts" / "rsl_rl")]

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="用 play 分支的评测环境对战两个模型，统计胜率与失分原因。")
parser.add_argument("a", help="模型 A：zero、TorchScript 文件、训练存档 model_N.pt 或 <训练名>[@<轮数>]")
parser.add_argument("b", help="模型 B，写法同 A")
parser.add_argument("--num_envs", type=int, default=100, help="球场数（默认 100）")
parser.add_argument(
    "--num_rallies", type=int, default=10, help="每个球场的回合数（默认 10；总回合数 = 球场数 × 回合数）"
)
parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42，与 play.py 相同）")
parser.add_argument("--a-config", default=None, help="A 的自定义 player_cfg.py；在 gym.make 前安装")
parser.add_argument("--b-config", default=None, help="B 的自定义 player_cfg.py；在 gym.make 前安装")
parser.add_argument("--no_swap", action="store_true", help="所有球场都让 A 在 player_0 侧（默认一半球场交换）")
parser.add_argument("--a-side", type=int, choices=(0, 1), default=0, help="配合 --no_swap 指定 A 所在侧")
parser.add_argument(
    "--max_rally_seconds", type=float, default=60.0, help="单个回合超过这么多仿真秒判为卡住，该球场不再等待"
)
parser.add_argument("--fall_height", type=float, default=0.35, help="机器人根部高度低于此值（米）记为摔倒，只用于统计")
parser.add_argument("--tag", default="", help="备注，写进结果文件名和汇总表")
parser.add_argument("--task", default="BadmintonLab-Game-Play", help="评测任务（play 分支注册的名字）")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.num_envs < 1 or args_cli.num_rallies < 1:
    parser.error("--num_envs 和 --num_rallies 都必须是正数")
if not args_cli.no_swap and args_cli.num_envs < 2:
    parser.error("交换场地至少需要 2 个球场；只用 1 个球场时请加 --no_swap")
if not args_cli.no_swap and args_cli.a_side != 0:
    parser.error("--a-side=1 必须与 --no_swap 一起使用")
config_paths = [
    str(Path(path).expanduser().resolve()) if path else None for path in (args_cli.a_config, args_cli.b_config)
]
if not args_cli.no_swap and any(config_paths):
    if all(config_paths) and config_paths[0] != config_paths[1]:
        parser.error("不同自定义配置不能直接换侧；请用 --no_swap，并另跑反向比赛")
    if config_paths[0] is None and args_cli.a != "zero":
        parser.error("A 没有自定义配置时不能换到 B 的观测布局；请用 --no_swap 或 --a-config")
    if config_paths[1] is None and args_cli.b != "zero":
        parser.error("B 没有自定义配置时不能换到 A 的观测布局；请用 --no_swap 或 --b-config")


def resolve_policy(spec: str) -> dict:
    """在独立进程里调用 export_policy.py --resolve：需要时导出并自检，返回 {path, name}。"""
    proc = subprocess.run([sys.executable, str(EXPORT_SCRIPT), "--resolve", spec], stdout=subprocess.PIPE, text=True)
    lines = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not lines:
        raise SystemExit(f"[eval] 无法准备模型 {spec!r}")
    return json.loads(lines[-1])


def load_player_config(path: str | None, label: str):
    """按文件路径加载，避免与 main/play 的同名 badmintonlab_game 包互相污染。"""
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location(f"_badminton_{label}_player_cfg", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"[eval] 无法加载 {label} 配置：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "install"):
        raise SystemExit(f"[eval] {path} 必须提供 install(env_cfg, side)")
    return module


POLICY_A = resolve_policy(args_cli.a)
POLICY_B = resolve_policy(args_cli.b)
POLICY_A["config"] = config_paths[0]
POLICY_B["config"] = config_paths[1]

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game
import badmintonlab_game.tasks  # noqa: F401
import match_score
from badmintonlab_game.assets.court import is_net_fault, is_out_of_bounds
from match_score import MatchScore

for module in (badmintonlab_game, match_score):
    if not Path(module.__file__).resolve().is_relative_to(PLAY_DIR):
        raise SystemExit(
            f"[eval] {module.__name__} 来自 {module.__file__}，不是 play 分支 {PLAY_DIR}；请用 bl-eval 运行"
        )

# 回合结束原因：都从失分方的角度描述
REASONS = (
    ("serve_miss", "开球没打到"),
    ("serve_high", "开球超高（>1.15 m）"),
    ("early_touch", "抢击：对方开球前碰球"),
    ("double_hit", "连击"),
    ("net", "下网"),
    ("out", "出界"),
    ("own_court", "击球后落回本方场内"),
    ("not_returned", "没接住：来球落在本方界内"),
)
SERVE_MISS, SERVE_HIGH, EARLY_TOUCH, DOUBLE_HIT, NET, OUT, OWN_COURT, NOT_RETURNED = range(len(REASONS))
# 这些原因说明失分方的最后一拍虽然碰到了球，但没有形成合法的过网球
SPOILED_SHOT = {DOUBLE_HIT, NET, OUT, OWN_COURT}
FIELDS = (
    "court",
    "server",
    "winner",
    "reason",
    "expected_loser",
    "hits0",
    "hits1",
    "duration_s",
    "serve_height",
    "land_x",
    "land_y",
    "fell0",
    "fell1",
)


class RallyRecorder:
    """包住环境的 _update_hits、_update_rally_result、_reset_idx，在回合被判定的物理步记下原因。

    每个物理步环境依次调用 _detect_landing → _update_hits → _update_rally_result；
    回合结束后，同一个控制步末尾调用 _reset_idx。包装函数先调用原函数，再读环境状态，不写环境状态。
    """

    def __init__(self, env, num_rallies: int, fall_height: float):
        self.env = env
        self.num_rallies = num_rallies
        self.fall_height = fall_height
        self.physics_dt = env.physics_dt
        self.t = 0  # 已经过的物理步数
        n, device = env.num_envs, env.device

        def full(shape, value, dtype):
            return torch.full(shape, value, dtype=dtype, device=device)

        self.count = full((n,), 0, torch.long)  # 每个球场已结束的回合数（与 MatchScore 一样只计前 num_rallies 个）
        self.server = full((n,), -1, torch.long)
        self.reason = full((n,), -1, torch.long)
        self.expected_loser = full((n,), -1, torch.long)
        self.hits = full((n, 2), 0, torch.long)  # 本回合双方的合法击球数
        self.start_t = full((n,), 0, torch.long)
        self.end_t = full((n,), -1, torch.long)
        self.serve_height = full((n,), math.nan, torch.float32)
        self.land = full((n, 2), math.nan, torch.float32)
        self.fell = full((n, 2), False, torch.bool)
        self.rows: list[list[float]] = []
        self._robots = (env.scene["robot_0"], env.scene["robot_1"])
        self._original = (env._update_hits, env._update_rally_result, env._reset_idx)
        env._update_hits = self._update_hits
        env._update_rally_result = self._update_rally_result
        env._reset_idx = self._reset_idx

    def _shuttle_height(self):
        env = self.env
        return env._shuttle.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]

    def _update_hits(self):
        env = self.env
        self.t += 1
        resolved_before = env.rally_resolved.clone()
        contact_before = env._in_contact.clone()
        hit_before = env.just_hit.clone()
        last_before = env.last_hitter.clone()
        next_before = env.next_hitter.clone()
        self._original[0]()
        height = self._shuttle_height()

        valid = env.just_hit & ~hit_before  # 这个物理步新增的合法击球
        first = valid.any(dim=1) & (self.hits.sum(dim=1) == 0)
        self.serve_height[first] = height[first]
        self.hits += valid.long()

        new = env.rally_resolved & ~resolved_before
        # 违例方：本物理步新接触球、且轮不到它击球或开球超高的一侧。环境先处理 player_0，
        # player_0 违例后 player_1 的接触不再处理，所以 player_0 违例时它就是违例方，否则是 player_1。
        touch = env._in_contact & ~contact_before
        high = (last_before < 0) & (height > env.cfg.max_serve_height)
        foul0 = touch[:, 0] & ((next_before != 0) | high)
        fouler = torch.where(foul0, 0, 1)
        double = new & env.double_hit_fault  # 轮不到自己时碰球；开球前就碰球的一定是接发球方
        self.reason[double & (last_before < 0)] = EARLY_TOUCH
        self.reason[double & (last_before >= 0)] = DOUBLE_HIT
        serve_high = new & env.serve_height_fault & ~env.double_hit_fault
        self.reason[serve_high] = SERVE_HIGH
        self.serve_height[serve_high] = height[serve_high]
        self.expected_loser[new] = fouler[new]
        self.end_t[new] = self.t

    def _update_rally_result(self):
        env = self.env
        resolved_before = env.rally_resolved.clone()
        self._original[1]()
        origins = env.scene.env_origins
        local = env.curr_shuttle_pos_w - origins
        prev_local = env.prev_shuttle_pos_w - origins
        court = env.cfg.court

        new = env.rally_resolved & ~resolved_before
        net = new & is_net_fault(prev_local, local, court)
        out = new & ~net & is_out_of_bounds(local, court) & (env.last_hitter >= 0)
        landed = new & ~net & ~out
        hitter = torch.where(env.last_hitter >= 0, env.last_hitter, env.next_hitter)
        landing_side = (local[:, 0] >= court.net_x).long()  # player_0 占 x<0 半场
        no_hit = env.last_hitter < 0
        self.reason[net] = NET
        self.reason[out] = OUT
        self.reason[landed & no_hit] = SERVE_MISS
        self.reason[landed & ~no_hit & (env.last_hitter == landing_side)] = OWN_COURT
        self.reason[landed & ~no_hit & (env.last_hitter != landing_side)] = NOT_RETURNED
        self.expected_loser[net | out] = hitter[net | out]
        self.expected_loser[landed] = landing_side[landed]
        self.land[new] = local[new, :2]
        self.end_t[new] = self.t

        # 摔倒只做统计（规则里摔倒本身不判负）：回合进行中机器人根部低于阈值
        active = ~env.rally_resolved
        for side, robot in enumerate(self._robots):
            root_height = robot.data.root_pos_w[:, 2] - origins[:, 2]
            self.fell[:, side] |= active & (root_height < self.fall_height)

    def _reset_idx(self, env_ids):
        env = self.env
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
        done = ids[env.rally_resolved[ids]]
        if done.numel() > 0:
            keep = done[self.count[done] < self.num_rallies]
            self.count[done] += 1
            if keep.numel() > 0:
                columns = (
                    keep,
                    self.server[keep],
                    env.rally_winner[keep],
                    self.reason[keep],
                    self.expected_loser[keep],
                    self.hits[keep, 0],
                    self.hits[keep, 1],
                    (self.end_t[keep] - self.start_t[keep]).float() * self.physics_dt,
                    self.serve_height[keep],
                    self.land[keep, 0],
                    self.land[keep, 1],
                    self.fell[keep, 0],
                    self.fell[keep, 1],
                )
                self.rows.extend(torch.stack([c.float() for c in columns], dim=1).cpu().tolist())
        self._original[2](env_ids)
        # 新回合：开球方由 reset 事件随机决定，写在 env.next_hitter
        self.server[ids] = env.next_hitter[ids]
        self.reason[ids] = -1
        self.expected_loser[ids] = -1
        self.hits[ids] = 0
        self.start_t[ids] = self.t
        self.end_t[ids] = -1
        self.serve_height[ids] = math.nan
        self.land[ids] = math.nan
        self.fell[ids] = False


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (center - radius) / denom, (center + radius) / denom


def ratio(k: float, n: float) -> float | None:
    return k / n if n else None


def summarize(rows: list[list[float]], a_is_p0: list[bool], official: list[list[int]], stuck: list[int]) -> dict:
    col = {name: i for i, name in enumerate(FIELDS)}
    blank = {
        "rallies": 0,
        "won": 0,
        "by_side": [[0, 0], [0, 0]],  # [回合数, 得分]，按所在侧
        "served": 0,  # 自己开球的回合
        "serve_won": 0,
        "serves": 0,  # 实际开球机会（去掉对方抢击的回合）
        "serve_hit": 0,
        "serve_good": 0,
        "receives": 0,
        "receive_won": 0,
        "incoming": 0,
        "returned": 0,
        "hits": 0,
        "fell": 0,
        "lost_by": [0] * len(REASONS),
        "serve_heights": [],
    }
    stats = {m: copy.deepcopy(blank) for m in ("A", "B")}
    hits_hist = [0] * 5  # 0、1、2、3、4 拍及以上
    durations = []
    total_hits = mismatches = unknown = 0

    for row in rows:
        court, server, winner, reason = (int(row[col[k]]) for k in ("court", "server", "winner", "reason"))
        hits = (int(row[col["hits0"]]), int(row[col["hits1"]]))
        fell = (row[col["fell0"]] > 0.5, row[col["fell1"]] > 0.5)
        loser = 1 - winner
        unknown += reason < 0
        mismatches += int(row[col["expected_loser"]]) != loser
        total_hits += hits[0] + hits[1]
        hits_hist[min(hits[0] + hits[1], 4)] += 1
        durations.append(row[col["duration_s"]])
        # 合法过网的击球数：失分方最后一拍如果下网、出界、落回本方或连击，就不算
        good = [hits[s] - int(loser == s and reason in SPOILED_SHOT and hits[s] > 0) for s in (0, 1)]
        a_side = 0 if a_is_p0[court] else 1
        for model, side in (("A", a_side), ("B", 1 - a_side)):
            st, other = stats[model], 1 - side
            won = int(winner == side)
            st["rallies"] += 1
            st["won"] += won
            st["by_side"][side][0] += 1
            st["by_side"][side][1] += won
            st["hits"] += hits[side]
            st["fell"] += int(fell[side])
            if loser == side and reason >= 0:
                st["lost_by"][reason] += 1
            if server == side:
                st["served"] += 1
                st["serve_won"] += won
                if reason != EARLY_TOUCH:  # 对方抢击时自己还没机会开球，不计入开球统计
                    st["serves"] += 1
                    st["serve_hit"] += int(hits[side] >= 1)
                    st["serve_good"] += int(good[side] >= 1)
                    height = row[col["serve_height"]]
                    if not math.isnan(height):
                        st["serve_heights"].append(height)
            else:
                st["receives"] += 1
                st["receive_won"] += won
            # 对方每一个合法过网的球都是一次来球；自己合法打回去的（不含自己的开球）算回球
            st["incoming"] += good[other]
            st["returned"] += good[side] - int(server == side and good[side] >= 1)

    for st in stats.values():
        heights = st.pop("serve_heights")
        st["serve_height_mean"] = sum(heights) / len(heights) if heights else None
        st["serve_height_max"] = max(heights) if heights else None
        st["win_rate"] = ratio(st["won"], st["rallies"])
        st["win_rate_ci95"] = wilson(st["won"], st["rallies"])
        st["lost_by"] = {key: st["lost_by"][i] for i, (key, _) in enumerate(REASONS)}

    courts = {"A": 0, "B": 0, "draw": 0}
    for court, (score0, score1) in enumerate(official):
        if court in stuck or score0 + score1 == 0:
            continue
        a, b = (score0, score1) if a_is_p0[court] else (score1, score0)
        courts["A" if a > b else "B" if b > a else "draw"] += 1
    recorded = [[0, 0] for _ in official]
    for row in rows:
        recorded[int(row[col["court"]])][int(row[col["winner"]])] += 1
    durations.sort()
    return {
        "rallies": len(rows),
        "A": stats["A"],
        "B": stats["B"],
        "hits_histogram": hits_hist,
        "hits_per_rally": total_hits / max(len(rows), 1),
        "seconds_per_rally": sum(durations) / max(len(durations), 1),
        "seconds_median": durations[len(durations) // 2] if durations else None,
        "official_courts": courts,
        "checks": {
            "reason_unknown": unknown,
            "loser_mismatch": mismatches,
            "matchscore_consistent": recorded == [list(s) for s in official],
            "stuck_courts": stuck,
        },
    }


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------


def width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text: str, size: int) -> str:
    return text + " " * max(size - width(text), 0)


def pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def frac(k: int, n: int) -> str:
    return f"{k}/{n}（{pct(ratio(k, n))}）" if n else "—"


def serve_height_text(stats: dict) -> str:
    if stats["serve_height_mean"] is None:
        return "—"
    return f"{stats['serve_height_mean']:.2f} m（最高 {stats['serve_height_max']:.2f}）"


def render(meta: dict, summary: dict) -> str:
    a, b = summary["A"], summary["B"]
    w0, w1 = 30, 24
    lines = []

    def row(label: str, left: str, right: str) -> None:
        lines.append(pad(label, w0) + pad(left, w1) + right)

    lines.append("=" * 80)
    lines.append(f"A  {meta['a']['name']}    {meta['a']['path']}")
    lines.append(f"B  {meta['b']['name']}    {meta['b']['path']}")
    for model in ("a", "b"):
        if meta[model].get("config"):
            lines.append(f"{model.upper()} 配置  {meta[model]['config']}")
    sides = (
        f"A 始终在 player_{0 if meta['a_p0_courts'] else 1} 侧"
        if meta["no_swap"]
        else f"A 在 player_0 侧 {meta['a_p0_courts']} 个球场、player_1 侧 {meta['a_p1_courts']} 个"
    )
    lines.append(
        f"play 分支 {meta['play_rev']}；{meta['num_envs']} 个球场 × {meta['num_rallies']} 回合，seed {meta['seed']}；{sides}"
    )
    lines.append(
        f"共 {summary['rallies']} 回合，耗时 {meta['wall_seconds']:.0f} 秒（各球场并行，仿真时长 {meta['sim_seconds']:.0f} 秒）"
    )
    lines.append("-" * 80)
    row("", "A", "B")
    lo, hi = a["win_rate_ci95"]
    row("得分", frac(a["won"], a["rallies"]), frac(b["won"], b["rallies"]))
    row("  A 胜率 95% 区间", f"{pct(lo)} – {pct(hi)}", "")
    for side in (0, 1):
        row(
            f"  在 player_{side} 侧",
            frac(a["by_side"][side][1], a["by_side"][side][0]),
            frac(b["by_side"][side][1], b["by_side"][side][0]),
        )
    row("开球局得分", frac(a["serve_won"], a["served"]), frac(b["serve_won"], b["served"]))
    row("  合法击中（不超高）", frac(a["serve_hit"], a["serves"]), frac(b["serve_hit"], b["serves"]))
    row("  有效（过网且没失误）", frac(a["serve_good"], a["serves"]), frac(b["serve_good"], b["serves"]))
    row("  击球时球心高度", serve_height_text(a), serve_height_text(b))
    row("接发球局得分", frac(a["receive_won"], a["receives"]), frac(b["receive_won"], b["receives"]))
    row("回球（对方合法来球）", frac(a["returned"], a["incoming"]), frac(b["returned"], b["incoming"]))
    row("每回合合法击球", f"{a['hits'] / max(a['rallies'], 1):.2f}", f"{b['hits'] / max(b['rallies'], 1):.2f}")
    row("摔倒（占回合）", frac(a["fell"], a["rallies"]), frac(b["fell"], b["rallies"]))
    lines.append("-" * 80)
    row("失分原因（占本方失分）", "A", "B")
    lost_a, lost_b = a["rallies"] - a["won"], b["rallies"] - b["won"]
    for key, label in REASONS:
        row(f"  {label}", frac(a["lost_by"][key], lost_a), frac(b["lost_by"][key], lost_b))
    lines.append("-" * 80)
    hist = summary["hits_histogram"]
    total = max(summary["rallies"], 1)
    lines.append(
        f"回合：平均 {summary['hits_per_rally']:.2f} 拍、{summary['seconds_per_rally']:.2f} 秒；拍数分布 "
        + "｜".join(
            f"{label} {100 * c / total:.0f}%" for label, c in zip(("0 拍", "1 拍", "2 拍", "3 拍", "≥4 拍"), hist)
        )
    )
    oc = summary["official_courts"]
    lines.append(
        f"官方计分（每个球场打满 {meta['num_rallies']} 回合比总分）：A 胜 {oc['A']} 个球场，B 胜 {oc['B']} 个，平 {oc['draw']} 个"
    )
    checks = summary["checks"]
    ok = checks["matchscore_consistent"] and not checks["loser_mismatch"] and not checks["reason_unknown"]
    lines.append(
        "核对："
        + ("通过。" if ok else "有问题！")
        + f"原因推出的失分方与环境判定不一致 {checks['loser_mismatch']} 个，未识别原因 {checks['reason_unknown']} 个，"
        + f"逐球场比分与 MatchScore {'一致' if checks['matchscore_consistent'] else '不一致'}"
        + (f"；卡住的球场 {checks['stuck_courts']}" if checks["stuck_courts"] else "")
    )
    if meta.get("interrupted"):
        lines.append("注意：评测被中途停止，以上只统计了已完成的回合")
    lines.append("=" * 80)
    return "\n".join(lines)


def git_rev(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save(meta: dict, summary: dict, rows: list[list[float]], report: str) -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    safe = lambda s: "".join(ch if ch.isalnum() or ch in "-_.@" else "_" for ch in s)  # noqa: E731
    stem = f"{meta['started']}_{safe(meta['a']['name'])}_vs_{safe(meta['b']['name'])}" + (
        f"_{safe(meta['tag'])}" if meta["tag"] else ""
    )
    out = EVAL_DIR / f"{stem}.json"
    out.write_text(
        json.dumps({"meta": meta, "summary": summary, "fields": FIELDS, "rows": rows}, ensure_ascii=False) + "\n"
    )
    out.with_suffix(".txt").write_text(report + "\n")
    table = EVAL_DIR / "summary.csv"
    new_file = not table.exists()
    a, b = summary["A"], summary["B"]

    def top_loss(s: dict) -> str:
        lost = s["rallies"] - s["won"]
        items = sorted(s["lost_by"].items(), key=lambda kv: -kv[1])[:2]
        return " ".join(f"{k}:{v / lost:.0%}" for k, v in items if v) if lost else ""

    with table.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(
                ["time", "a", "b", "rallies", "a_win", "a_serve_good", "a_return", "a_fall", "a_top_loss",
                 "b_win", "b_serve_good", "b_return", "b_fall", "b_top_loss", "hits_per_rally", "tag", "json"]
            )  # fmt: skip
        fmt = lambda v: "" if v is None else f"{v:.3f}"  # noqa: E731
        writer.writerow(
            [meta["started"], meta["a"]["name"], meta["b"]["name"], summary["rallies"],
             fmt(a["win_rate"]), fmt(ratio(a["serve_good"], a["serves"])), fmt(ratio(a["returned"], a["incoming"])),
             fmt(ratio(a["fell"], a["rallies"])), top_loss(a),
             fmt(b["win_rate"]), fmt(ratio(b["serve_good"], b["serves"])), fmt(ratio(b["returned"], b["incoming"])),
             fmt(ratio(b["fell"], b["rallies"])), top_loss(b),
             f"{summary['hits_per_rally']:.3f}", meta["tag"], out.name]
        )  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# 对战
# ---------------------------------------------------------------------------


@hydra_task_config(args_cli.task, "")
def main(env_cfg: ManagerBasedEnvCfg, _agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    started = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"[eval] A = {POLICY_A['name']}（{POLICY_A['path']}）", flush=True)
    print(f"[eval] B = {POLICY_B['name']}（{POLICY_B['path']}）", flush=True)
    config_a = load_player_config(config_paths[0], "a")
    config_b = load_player_config(config_paths[1], "b")
    if not args_cli.no_swap and (config_a is not None or config_b is not None):
        # 换侧时两侧必须是同一布局；zero 不依赖输入宽度，可复用对手的自定义配置。
        shared = config_a or config_b
        shared.install(env_cfg, 0)
        shared.install(env_cfg, 1)
    else:
        if config_a is not None:
            config_a.install(env_cfg, args_cli.a_side)
        if config_b is not None:
            config_b.install(env_cfg, 1 - args_cli.a_side)

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = env.unwrapped
        recorder = RallyRecorder(base, args_cli.num_rallies, args_cli.fall_height)
        obs, _ = env.reset()
        device, n = base.device, base.num_envs
        action_dim = base.action_manager.get_term("player_0").action_dim
        score = MatchScore(n, device, args_cli.num_rallies)
        policy_a = torch.jit.load(POLICY_A["path"], map_location=device).eval()
        policy_b = torch.jit.load(POLICY_B["path"], map_location=device).eval()

        a_is_p0 = torch.full((n,), args_cli.a_side == 0, dtype=torch.bool, device=device)
        if not args_cli.no_swap:
            a_is_p0[(n + 1) // 2 :] = False
        a_col = a_is_p0.unsqueeze(1)
        stuck = torch.zeros(n, dtype=torch.bool, device=device)
        max_rally_steps = int(args_cli.max_rally_seconds / base.physics_dt)
        sink = io.StringIO()
        wall_start = last_print = time.time()
        steps, interrupted = 0, False
        try:
            while simulation_app.is_running():
                with torch.inference_mode():
                    # 每个模型拿到的都是“自己那一侧”的观测；两侧观测已由环境换算到同一个规范视角
                    if args_cli.no_swap:
                        # 两个模型的配置可产生不同宽度的观测，不能在两侧观测上 torch.where。
                        act_a = policy_a(obs[f"player_{args_cli.a_side}"])
                        act_b = policy_b(obs[f"player_{1 - args_cli.a_side}"])
                    else:
                        act_a = policy_a(torch.where(a_col, obs["player_0"], obs["player_1"]))
                        act_b = policy_b(torch.where(a_col, obs["player_1"], obs["player_0"]))
                    if steps == 0:
                        for name, act in (("A", act_a), ("B", act_b)):
                            if tuple(act.shape) != (n, action_dim):
                                raise SystemExit(
                                    f"[eval] 模型 {name} 输出形状 {tuple(act.shape)}，应为 ({n}, {action_dim})"
                                )
                    if not bool(torch.isfinite(act_a).all() & torch.isfinite(act_b).all()):
                        raise FloatingPointError("评测策略输出含 NaN/Inf")
                    act_a = act_a.to(device=device, dtype=torch.float32)
                    act_b = act_b.to(device=device, dtype=torch.float32)
                    actions = torch.cat((torch.where(a_col, act_a, act_b), torch.where(a_col, act_b, act_a)), dim=-1)
                    obs, info = env.step(actions)
                with contextlib.redirect_stdout(sink):  # MatchScore 每个回合打印一行，这里不显示
                    score.update(info)
                sink.seek(0)
                sink.truncate()
                steps += 1
                if steps % 50 == 0:
                    too_long = ((recorder.t - recorder.start_t) > max_rally_steps) & ~score.finished & ~stuck
                    if bool(too_long.any()):
                        ids = too_long.nonzero().flatten().tolist()
                        print(
                            f"[eval] 警告：球场 {ids} 的回合超过 {args_cli.max_rally_seconds:.0f} 秒没有结束，不再等待",
                            flush=True,
                        )
                        stuck |= too_long
                if bool((score.finished | stuck).all()):
                    break
                if time.time() - last_print > 20:
                    last_print = time.time()
                    a_points = int(score.scores[a_is_p0, 0].sum() + score.scores[~a_is_p0, 1].sum())
                    done = int(score.scores.sum())
                    print(
                        f"[eval] 已完成 {done}/{n * args_cli.num_rallies} 回合（A {a_points} : {done - a_points} B）",
                        flush=True,
                    )
        except KeyboardInterrupt:
            interrupted = True

        a_p0 = a_is_p0.tolist()
        summary = summarize(recorder.rows, a_p0, score.scores.tolist(), stuck.nonzero().flatten().tolist())
        meta = {
            "started": started,
            "a": POLICY_A,
            "b": POLICY_B,
            "num_envs": n,
            "num_rallies": args_cli.num_rallies,
            "seed": args_cli.seed,
            "no_swap": args_cli.no_swap,
            "a_p0_courts": sum(a_p0),
            "a_p1_courts": n - sum(a_p0),
            "fall_height": args_cli.fall_height,
            "tag": args_cli.tag,
            "play_dir": str(PLAY_DIR),
            "play_rev": git_rev(PLAY_DIR),
            "main_rev": git_rev(REPO),
            "wall_seconds": time.time() - wall_start,
            "sim_seconds": recorder.t * recorder.physics_dt,
            "interrupted": interrupted,
            "official_scores": score.scores.tolist(),
        }
        report = render(meta, summary)
        out = save(meta, summary, recorder.rows, report)
        print(report, flush=True)
        print(f"[eval] 结果已写入 {out}（同名 .txt 是这份报告），汇总表 {EVAL_DIR / 'summary.csv'}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
