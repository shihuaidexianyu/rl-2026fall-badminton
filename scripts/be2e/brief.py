#!/usr/bin/env python3
"""Print the one-page be2e brief and, unless asked otherwise, write it next to the pipeline state.

Examples::

    python scripts/be2e/brief.py --name full_v1
    python scripts/be2e/brief.py --name full_v1 --watch 60
"""

from __future__ import annotations

import argparse
import sys
import time
import unicodedata
from pathlib import Path

from badmintonlab_game.be2e.brief import StageBrief, collect, headline, render_html, render_markdown


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(width - _width(text), 0)


def print_brief(name: str, status: str, rows: list[StageBrief], updated: str) -> None:
    done = sum(row.status == "完成" for row in rows)
    print(f"\nbe2e 简报 · {name}    {status} · 完成 {done}/{len(rows)} · 更新 {updated}\n")
    widths = [max(_width(row.title) for row in rows), 6, 12]
    for row in rows:
        line = "  ".join(
            (
                _pad(row.title, widths[0]),
                _pad(row.status, widths[1]),
                _pad(row.progress, widths[2]),
                headline(row),
            )
        )
        print("  " + line.rstrip())
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Pipeline id under logs/pipelines.")
    parser.add_argument("--run_root", default="logs/pipelines")
    parser.add_argument("--watch", type=float, help="Refresh every N seconds instead of exiting.")
    parser.add_argument("--no_write", action="store_true", help="Print only; do not write the brief files.")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    pipeline_dir = (repo / args.run_root / args.name).resolve()
    state_path = pipeline_dir / "state.json"
    if not state_path.is_file():
        parser.error(f"No pipeline state at {state_path}")

    while True:
        state = __import__("json").loads(state_path.read_text(encoding="utf-8"))
        rows = collect(state, pipeline_dir / "logs")
        updated = state.get("updated_at", "-").replace("T", " ").rstrip("Z")
        print_brief(args.name, state.get("status", "-"), rows, updated)
        if not args.no_write:
            markdown = render_markdown(args.name, state.get("status", "-"), rows, updated)
            page = render_html(args.name, state.get("status", "-"), rows, updated)
            (pipeline_dir / "brief.md").write_text(markdown, encoding="utf-8")
            (pipeline_dir / "brief.html").write_text(page, encoding="utf-8")
            print(f"  已写入 {pipeline_dir / 'brief.md'}")
            print(f"  已写入 {pipeline_dir / 'brief.html'}\n")
        if not args.watch:
            return 0
        time.sleep(args.watch)


if __name__ == "__main__":
    sys.exit(main())
