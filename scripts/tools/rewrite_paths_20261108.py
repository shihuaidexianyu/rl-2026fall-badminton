"""按 doc/索引/路径迁移对照-2026-11-08.tsv 把文档和脚本里的旧路径改成新路径。

只改人写的文档（doc/**/*.md、方案 YAML、README、AGENTS）与脚本；不改 doc/进度/ 下的 JSON 证据、
各队列目录里的状态/考试记录——这些历史记录里的旧路径用对照表查。

    python scripts/tools/rewrite_paths_20261108.py            # 演练：列出将要改的位置
    python scripts/tools/rewrite_paths_20261108.py --apply
"""

import argparse
import csv
import re
from pathlib import Path

W = Path("/personal_fast_storage/badminton")
REPO = W / "rl-2026fall-badminton"
TABLE = REPO / "doc/索引/路径迁移对照-2026-11-08.tsv"
SKIP = {REPO / "scripts/tools/migrate_layout_20261108.py", REPO / "scripts/tools/rewrite_paths_20261108.py"}


def targets():
    files = [p for p in (REPO / "doc").rglob("*") if p.suffix in (".md", ".yaml") and "进度" not in p.parts]
    files += [REPO / name for name in ("README.md", "AGENTS.md", "CLAUDE.md")]
    files += [p for p in (REPO / "scripts").rglob("*.py") if p not in SKIP]
    files += [W / "README.md", *sorted((W / "bin").glob("bl-*"))]
    return [p for p in files if p.is_file()]


def rules():
    pairs = []
    with TABLE.open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if row["说明"] == "移动":
                pairs.append((row["旧路径"], row["新路径"]))
    result = []
    for old, new in sorted(pairs, key=lambda pair: -len(pair[0])):
        result.append((re.compile(re.escape(old) + r"(?![A-Za-z0-9_-])"), new))
        prefix = str(REPO / "outputs") + "/"
        if old.startswith(prefix):  # 文档里常写成相对仓库的 outputs/...
            bare = old[len(str(REPO)) + 1:]
            result.append((re.compile(r"(?<![A-Za-z0-9_/.-])" + re.escape(bare) + r"(?![A-Za-z0-9_-])"), new))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    compiled = rules()
    total = 0
    for path in targets():
        text = path.read_text()
        new_text = text
        for pattern, replacement in compiled:
            new_text = pattern.sub(replacement, new_text)
        if new_text != text:
            changed = sum(a != b for a, b in zip(text.splitlines(), new_text.splitlines()))
            total += changed
            print(f"{changed:3d} 行  {path.relative_to(W)}")
            if args.apply:
                path.write_text(new_text)
    print(("已改" if args.apply else "将改") + f" {total} 行")


if __name__ == "__main__":
    main()
