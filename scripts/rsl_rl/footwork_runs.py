"""步法训练目录的查找，供 skill_check.py、play_footwork.py 共用（不依赖仿真器，可以在任何地方导入）。"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOOTWORK_ROOT = REPO / "logs" / "rsl_rl" / "badmintonlab_footwork"
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_?")


def split_run_spec(spec: str) -> tuple[str, int | None]:
    """把 fw_big@1000 拆成 (fw_big, 1000)；不带 @ 时轮数为 None。"""
    if "@" in spec and not Path(spec).expanduser().exists():
        name, text = spec.rsplit("@", 1)
        if not text.isdigit():
            raise SystemExit(f"轮数要写成整数：{text!r}")
        return name, int(text)
    return spec, None


def find_run_dir(spec: str) -> Path:
    """训练目录：可以直接给目录，也可以给训练名（匹配同名或以 _<训练名> 结尾的目录，取最新的）。"""
    path = Path(spec).expanduser()
    if path.is_dir():
        return path.resolve()
    runs = sorted(d for d in FOOTWORK_ROOT.glob("*") if d.is_dir() and (d.name == spec or d.name.endswith("_" + spec)))
    if not runs:
        raise SystemExit(f"找不到训练 {spec!r}：{FOOTWORK_ROOT} 下没有同名或以 _{spec} 结尾的目录")
    if len(runs) > 1:
        print(f"[runs] {spec!r} 匹配到 {len(runs)} 个训练目录，使用最新的 {runs[-1].name}", flush=True)
    return runs[-1]


def short_name(run_dir: Path) -> str:
    """训练目录名去掉开头的时间戳：2026-11-04_11-47-09_fw_big -> fw_big。"""
    return _TIMESTAMP.sub("", run_dir.name) or run_dir.name
