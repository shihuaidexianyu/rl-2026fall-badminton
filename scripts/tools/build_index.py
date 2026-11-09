"""扫描工作区，生成训练运行索引和结果/媒体索引（doc/索引/）。

    python scripts/tools/build_index.py            # 含 TensorBoard 末值指标（有缓存，第二次很快）
    python scripts/tools/build_index.py --no-metrics

输出：
    doc/索引/训练运行索引.md   每次训练一行：任务、代码版本、命令、存档、控制台日志、相关队列、末值指标
    doc/索引/训练运行索引.csv  同上，全部字段，便于筛选/画图
    doc/索引/结果与媒体索引.md 课程队列、诊断、评测、视频、截图、未对应到训练的控制台日志

只读扫描，不改任何数据。目录约定见 doc/00-目录与数据地图.md。
"""

import argparse
import csv
import json
import re
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
W = REPO.parent.parent if REPO.parent.name == "worktrees" else REPO.parent
OUT = REPO / "doc/索引"
CACHE = W / "tmp/index_cache.json"
RUN_DIR = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})_(.+)$")
RUN_REF = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[A-Za-z0-9_@.+-]+")
CONSOLE = re.compile(r"^train-(.+)-(\d{8})-(\d{6})\.log$")
SUCCESS_TAGS = ("Ground/success", "Strike/success", "Footwork/arrive_rate")
FALL_TAGS = ("Ground/fall", "Strike/fall", "Episode_Termination/fell")
LEVEL_TAGS = ("Footwork/level_mean", "Strike/stage")
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".sh", ".log", ".txt", ".csv"}


def human(size):
    for unit in ("B", "K", "M", "G"):
        if size < 1024:
            return f"{size:.0f}{unit}"
        size /= 1024
    return f"{size:.1f}T"


def console_logs():
    """运行名 -> [(启动时刻, 日志路径)]；bl-train 的日志名为 train-<运行名>-<YYYYMMDD-HHMMSS>.log。"""
    result = defaultdict(list)
    for path in (W / "logs").glob("train-*.log"):
        match = CONSOLE.match(path.name)
        if match:
            stamp = datetime.strptime(match.group(2) + match.group(3), "%Y%m%d%H%M%S")
            result[match.group(1)].append((stamp, path))
    return result


def parse_console(path):
    info = {"code_version": "", "dirty": "", "args": "", "exit_code": "未见退出记录"}
    with path.open(errors="replace") as file:
        head = [next(file, "") for _ in range(6)]
    for line in head:
        if "[bl-train] 代码版本" in line:
            parts = line.split("代码版本", 1)[1].split()
            info["code_version"] = parts[0] if parts else ""
            info["dirty"] = "是" if "未提交" in line else "否"
        if "[bl-train] 命令" in line:
            info["args"] = line.split("--run_name", 1)[-1].split(None, 1)[-1].strip() if "--run_name" in line else line
    with path.open("rb") as file:
        file.seek(0, 2)
        file.seek(max(0, file.tell() - 4096))
        tail = file.read().decode(errors="replace")
    match = re.findall(r"训练进程退出 exit=(\d+)", tail)
    if match:
        info["exit_code"] = match[-1]
    return info


def arg_value(args, name):
    match = re.search(rf"(?:^|\s){re.escape(name)}[ =](\S+)", args)
    return match.group(1) if match else ""


def grep_yaml(path, key):
    if not path.is_file():
        return ""
    match = re.search(rf"^\s*{re.escape(key)}:\s*(\S+)\s*$", path.read_text(errors="replace"), re.MULTILINE)
    return match.group(1) if match else ""


def resume_source(run):
    """从 params/agent.yaml 读续训来源，返回 '<运行名>@<轮数>'；从零训练返回空。"""
    agent = run / "params/agent.yaml"
    if grep_yaml(agent, "resume") != "true":
        return ""
    checkpoint = grep_yaml(agent, "load_checkpoint")
    if "/" in checkpoint:
        parent, model = Path(checkpoint).parent.name, Path(checkpoint).stem
    else:
        parent, model = grep_yaml(agent, "load_run"), Path(checkpoint).stem
    match = RUN_DIR.match(parent)
    return f"{match.group(5) if match else parent}@{model.replace('model_', '')}"


def tb_metrics(run, cache):
    events = sorted(run.glob("events.out.tfevents.*"))
    if not events:
        return {}
    key = "v2|" + "|".join(f"{p}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p in events)
    if cache.get(str(run), {}).get("key") == key:
        return cache[str(run)]["metrics"]
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

    last, best = {}, {}
    for path in events:
        for event in LegacyEventFileLoader(str(path)).Load():
            for value in event.summary.value:
                if value.HasField("simple_value"):
                    last[value.tag] = (event.step, value.simple_value)
                    if value.tag in SUCCESS_TAGS:
                        best[value.tag] = max(best.get(value.tag, float("-inf")), value.simple_value)
    metrics = {"tb_last_step": max((step for step, _ in last.values()), default="")}
    for name, tag in (("mean_reward", "Train/mean_reward"), ("episode_length", "Train/mean_episode_length")):
        if tag in last:
            metrics[name] = round(last[tag][1], 3)
    for tag in SUCCESS_TAGS:
        if tag in last:
            metrics.update(success_tag=tag, success_last=round(last[tag][1], 4), success_best=round(best[tag], 4))
            break
    for tag in FALL_TAGS:
        if tag in last:
            metrics.update(fall_tag=tag, fall_last=round(last[tag][1], 4))
            break
    for tag in LEVEL_TAGS:
        if tag in last:
            metrics.update(level_tag=tag, level_last=round(last[tag][1], 3))
            break
    cache[str(run)] = {"key": key, "metrics": metrics}
    return metrics


def queue_references():
    """在每个队列/诊断目录的文本记录里找出提到的训练目录名或运行名。"""
    refs = {}
    for root in (W / "results/queues", W / "results/diagnostics"):
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            found = set()
            for path in folder.rglob("*"):
                if path.suffix in TEXT_SUFFIXES and path.is_file() and path.stat().st_size < 8 * 1024**2:
                    text = path.read_text(errors="replace")
                    found.update(RUN_REF.findall(text))
                    found.update(re.findall(r"persistent_scratch_\w+|ground_\w+_b\d+\w*|strike\w*_b\d+\w*", text))
            refs[folder] = found
    return refs


def launch_records():
    """没有 bl-train 控制台日志的训练（冒烟、开发流水线、队列直接拉起的）：从 results/ 里的启动脚本/命令记录找出
    运行名 -> (任务, 启动记录文件, 同名控制台日志)。"""
    found = {}
    files = [p for p in (W / "results").rglob("*") if p.suffix in (".sh", ".json", ".py", ".txt") and p.is_file()
             and p.stat().st_size < 2 * 1024**2]
    for path in sorted(files):
        flat = re.sub(r"[\s\"',\[\]]+", " ", path.read_text(errors="replace"))
        for match in re.finditer(r"--run_name[ =]([A-Za-z0-9_@.+-]+)", flat):
            name = match.group(1)
            window = flat[max(0, match.start() - 800):match.end() + 300]
            tasks = re.findall(r"--task[ =]([A-Za-z0-9_.-]+)", window)
            if name not in found or (tasks and not found[name][0]):
                found[name] = (tasks[-1] if tasks else "", path)
    logs = {p.stem: p for p in (W / "results").rglob("*.log")}
    return {name: (task, path, logs.get(name)) for name, (task, path) in found.items()}


def nearby_log(name, folders):
    """在提到该运行的目录里找它的日志：同名优先，其次日志名的词都出现在运行名里（如 smoke_Control ⊂ smoke_m1next_Control）。"""
    words = set(name.lower().split("_"))
    partial = []
    for folder in folders:
        for path in folder.rglob("*.log"):
            if path.stem == name:
                return path
            if set(path.stem.lower().split("_")) <= words:
                partial.append(path)
    return partial[0] if len(partial) == 1 else None


def collect_runs(with_metrics):
    logs = console_logs()
    launches = launch_records()
    refs = queue_references()
    cache = json.loads(CACHE.read_text()) if CACHE.is_file() else {}
    rows = []
    for experiment in sorted(p for p in (W / "runs").iterdir() if p.is_dir() and not p.name.startswith("_")):
        for run in sorted(p for p in experiment.iterdir() if p.is_dir()):
            match = RUN_DIR.match(run.name)
            if not match:
                continue
            started = datetime.strptime(" ".join(match.groups()[:4]), "%Y-%m-%d %H %M %S")
            name = match.group(5)
            checkpoints = sorted(run.glob("model_*.pt"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
            row = {
                "experiment": experiment.name, "run_dir": run.name, "started": started.strftime("%Y-%m-%d %H:%M"),
                "run_name": name, "checkpoints": len(checkpoints),
                "last_checkpoint": checkpoints[-1].name if checkpoints else "",
                "checkpoint_size": human(sum(p.stat().st_size for p in checkpoints)),
                "videos": len(list(run.glob("videos/**/*.mp4"))),
                "seed": grep_yaml(run / "params/agent.yaml", "seed"),
                "max_iterations": grep_yaml(run / "params/agent.yaml", "max_iterations"),
                "num_envs": grep_yaml(run / "params/env.yaml", "num_envs"),
                "path": str(run),
            }
            candidates = sorted(logs.get(name, []))
            before = [c for c in candidates if (c[0] - started).total_seconds() <= 120]
            chosen = (before or candidates or [None])[-1]
            row["console_log"] = chosen[1].name if chosen else ""
            info = parse_console(chosen[1]) if chosen else {}
            row.update({k: info.get(k, "") for k in ("code_version", "dirty", "args", "exit_code")})
            args = info.get("args", "")
            row["task"] = arg_value(args, "--task") or ("BadmintonLab-Game（默认）" if chosen else "")
            row["resume_from"] = resume_source(run)
            progress = run / "ground_progress.json"
            if progress.is_file():
                data = json.loads(progress.read_text())
                row["ground_state"] = data.get("state", "")
                row["env_steps"] = data.get("environment_steps_this_process", "")
            related = [folder for folder, found in refs.items()
                       if run.name in found or name in found or folder.name in name]
            row["related"] = " ".join(sorted({folder.name for folder in related}))
            if not chosen:  # 冒烟/开发流水线/队列直接拉起的训练：日志在对应的 results/ 目录里
                task, script, log = launches.get(name, ("", None, None))
                row["task"] = task
                log = log or nearby_log(name, related)
                if log or script:
                    row["console_log"] = str((log or script).relative_to(W)) + ("" if log else "（启动记录）")
            if with_metrics:
                row.update(tb_metrics(run, cache))
            rows.append(row)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False))
    return rows, logs


FIELDS = ["experiment", "started", "run_name", "task", "code_version", "dirty", "seed", "num_envs", "max_iterations",
          "checkpoints", "last_checkpoint", "checkpoint_size", "resume_from", "exit_code", "ground_state", "env_steps",
          "tb_last_step", "mean_reward", "episode_length", "success_tag", "success_last", "success_best",
          "fall_tag", "fall_last", "level_tag", "level_last", "videos", "related", "console_log", "args", "run_dir", "path"]


def write_runs(rows):
    with (OUT / "训练运行索引.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 训练运行索引", "",
             f"自动生成：`python scripts/tools/build_index.py`（{datetime.now().astimezone():%Y-%m-%d %H:%M %Z}）。不要手改，重跑脚本即可更新。",
             "", "每行是一次训练进程（`runs/<实验>/<日期_时间_运行名>/`）。怎么用：",
             "", "- **找存档/曲线**：训练目录 = `/personal_fast_storage/badminton/runs/<实验>/<训练目录名>/`，里面有 `model_*.pt`、TensorBoard 事件、`params/`。",
             "- **找当时的命令和报错**：控制台日志 = `/personal_fast_storage/badminton/logs/<控制台日志>`，开头三行是启动时间、代码版本、完整命令。",
             "- **找考试/队列结论**：相关队列 = `/personal_fast_storage/badminton/results/queues/<名>/` 或 `results/diagnostics/<名>/`，见[结果与媒体索引](结果与媒体索引.md)。",
             "- **续训关系**：运行名下的“← 续自 `<运行名>@<轮数>`”来自 `params/agent.yaml` 的 `resume`/`load_checkpoint`，没有这一行的是从零训练。",
             "- **按代码版本回看**：`git show <代码版本>`；标“有改动”表示启动时工作区有未提交修改。",
             "- **成功/摔倒** 是 TensorBoard 训练期统计（最后一轮的值，成功另给训练中最高值），不是考试成绩。",
             "- 全部字段（含完整命令行）见同目录 [训练运行索引.csv](训练运行索引.csv)。", ""]
    by_experiment = defaultdict(list)
    for row in rows:
        by_experiment[row["experiment"]].append(row)
    lines += ["| 实验 | 训练次数 | 时间范围 |", "|---|---:|---|"]
    for experiment, items in by_experiment.items():
        lines.append(f"| [{experiment}](#{experiment}) | {len(items)} | {items[0]['started']} – {items[-1]['started']} |")
    for experiment, items in by_experiment.items():
        lines += ["", f"## {experiment}", "",
                  "| 开始 | 运行名 | 任务 | 代码 | 环境数 | 存档（个/最后） | 退出 | 训练期指标 | 相关队列/诊断 | 控制台日志 |",
                  "|---|---|---|---|---:|---|---|---|---|---|"]
        for r in items:
            metrics = []
            if r.get("mean_reward") != "" and r.get("mean_reward") is not None:
                metrics.append(f"奖励{r['mean_reward']}")
            if r.get("episode_length"):
                metrics.append(f"回合{r['episode_length']}步")
            if r.get("success_tag"):
                metrics.append(f"{r['success_tag'].split('/')[-1]} {r['success_last']}（最高{r['success_best']}）")
            if r.get("fall_tag"):
                metrics.append(f"摔倒{r['fall_last']}")
            if r.get("level_tag"):
                metrics.append(f"{'课程级' if 'level' in r['level_tag'] else '阶段'}{r['level_last']}")
            code = r["code_version"] + ("（有改动）" if r["dirty"] == "是" else "")
            task = r["task"].replace("BadmintonLab-", "")
            name = f"`{r['run_name']}`" + (f"<br>← 续自 `{r['resume_from']}`" if r.get("resume_from") else "")
            lines.append(f"| {r['started']} | {name} | {task} | {code} | {r['num_envs']} | "
                         f"{r['checkpoints']}/{r['last_checkpoint']} | {r['exit_code']} | {'；'.join(metrics)} | "
                         f"{r['related']} | {r['console_log']} |")
    (OUT / "训练运行索引.md").write_text("\n".join(lines) + "\n")


def folder_summary(folder):
    files = [p for p in folder.rglob("*") if p.is_file()]
    times = sorted(p.stat().st_mtime for p in files)
    span = (f"{datetime.fromtimestamp(times[0]):%m-%d %H:%M} – {datetime.fromtimestamp(times[-1]):%m-%d %H:%M}"
            if times else "")
    return len(files), human(sum(p.stat().st_size for p in files)), span


def first_line(path):
    if not path.is_file():
        return ""
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip().lstrip("#").strip()
        if line and not line.startswith("<!--"):
            return line[:160].replace("|", "/")
    return ""


def duration(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return f"{float(out):.1f}s"
    except (ValueError, subprocess.SubprocessError, FileNotFoundError):
        return ""


def doc_mentions():
    """名字 -> 提到它的文档链接（相对 doc/索引/）。用来从数据反查是哪篇文档在用它。"""
    docs = {p: p.read_text(errors="replace") for p in sorted((REPO / "doc").rglob("*.md")) if "索引" not in p.parts}

    def find(name):
        hits = [p for p, text in docs.items() if name in text]
        return " ".join(f"[{p.stem.split('-')[0]}](../{p.relative_to(REPO / 'doc')})" for p in hits)
    return find


def write_results(rows, logs):
    mentions = doc_mentions()
    lines = ["# 结果与媒体索引", "",
             f"自动生成：`python scripts/tools/build_index.py`（{datetime.now().astimezone():%Y-%m-%d %H:%M %Z}）。不要手改。",
             "", "路径都相对工作区 `/personal_fast_storage/badminton/`。目录约定见[00 目录与数据地图](../00-目录与数据地图.md)。", ""]
    lines += ["## 课程队列 `results/queues/`", "",
              "每个目录是一条后台队列：`state.json` 最终状态，`events.jsonl` 逐步事件，`progress.md` 一句话进度，"
              "`b<N>_*.json` 每块考试。目录名与它启动的训练运行名后缀一致。", "",
              "| 队列 | 文件 | 大小 | 时间 | 最终阶段 | 报告 | 文档 | 一句话进度 |", "|---|---:|---:|---|---|---|---|---|"]
    for folder in sorted((W / "results/queues").iterdir()):
        count, size, span = folder_summary(folder)
        phase = ""
        state = folder / "state.json"
        if state.is_file():
            try:
                data = json.loads(state.read_text())
                phase = data.get("phase", "") + ("（用户要求停止）" if "user_requested_stop" in data else "")
            except json.JSONDecodeError:
                phase = "state.json 无法解析"
        reports = "<br>".join(p.name for p in sorted(folder.glob("*.md")) if p.name != "progress.md")
        progress = first_line(folder / "progress.md")
        progress = progress[:110] + ("……" if len(progress) > 110 else "")
        lines.append(f"| `{folder.name}` | {count} | {size} | {span} | {phase} | {reports} | {mentions(folder.name)} | {progress} |")
    lines += ["", "## 诊断与分析 `results/diagnostics/`", "", "| 目录 | 文件 | 大小 | 时间 | 文档 | 说明 |", "|---|---:|---:|---|---|---|"]
    for folder in sorted((W / "results/diagnostics").iterdir()):
        count, size, span = folder_summary(folder)
        note = first_line(folder / "README.md") or first_line(folder / "progress.md")
        lines.append(f"| `{folder.name}` | {count} | {size} | {span} | {mentions(folder.name)} | {note} |")
    lines += ["", "## 对战评测与技能体检", ""]
    for name, text in (("eval", "对战评测（bl-eval）：每场 `<时间>_<A>_vs_<B>.json/.txt`，汇总 `summary.csv`"),
                       ("skill", "技能体检（bl-skill）：`<训练目录>/model_<轮数>*.json/.txt`，汇总 `summary*.csv`")):
        count, size, span = folder_summary(W / "results" / name)
        lines.append(f"- `results/{name}/`：{text}。{count} 个文件，{size}，{span}。")
    lines += ["", "## 视频 `videos/`", "", "封面、预览、拼图和渲染日志与视频放在同一目录。", "",
              "| 目录 | 视频（时长） | 其他文件 | 文档 | 说明 |", "|---|---|---:|---|---|"]
    for folder in sorted(p for p in (W / "videos").iterdir() if p.is_dir()):
        videos = sorted(folder.rglob("*.mp4"))
        others = sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix != ".mp4")
        listing = "<br>".join(f"{p.relative_to(folder)}（{duration(p)}）" for p in videos)
        lines.append(f"| `{folder.name}` | {listing} | {others} | {mentions(folder.name)} | {first_line(folder / 'README.md')} |")
    lines += ["", "### 训练过程中自动录的视频（在训练目录里）", "", "| 训练目录 | 视频 |", "|---|---|"]
    for row in rows:
        if row["videos"]:
            run = Path(row["path"])
            names = "<br>".join(str(p.relative_to(run)) for p in sorted(run.glob("videos/**/*.mp4")))
            lines.append(f"| `runs/{row['experiment']}/{row['run_dir']}` | {names} |")
    lines += ["", "## 截图 `screenshots/`", "", "| 目录 | 图片 | 文档 |", "|---|---|---|"]
    for folder in sorted(p for p in (W / "screenshots").iterdir() if p.is_dir()):
        images = [str(p.relative_to(folder)) for p in sorted(folder.rglob("*")) if p.suffix.lower() in (".jpg", ".png", ".jpeg", ".gif", ".svg")]
        lines.append(f"| `{folder.name}` | {'<br>'.join(images)} | {mentions(folder.name)} |")
    matched = {row["console_log"] for row in rows}
    others = defaultdict(list)
    for path in sorted((W / "logs").iterdir()):
        if path.is_file() and path.name not in matched and not path.name.endswith(".sh"):
            others[re.split(r"[-_.]", path.name, maxsplit=1)[0]].append(path.name)
    lines += ["", "## 其他控制台日志 `logs/`", "",
              "训练日志已在[训练运行索引](训练运行索引.md)里对应到训练目录；下面是评测、体检、录像、环境安装等其他后台任务，"
              "以及没有对应训练目录的训练日志（多半是启动失败或冒烟）。`.sh` 是 bl-train 生成的启动脚本，与同名 `.log` 成对。", "",
              "| 前缀 | 个数 | 文件 |", "|---|---:|---|"]
    for prefix, names in sorted(others.items(), key=lambda item: -len(item[1])):
        shown = "、".join(names[:6]) + ("……" if len(names) > 6 else "")
        lines.append(f"| `{prefix}` | {len(names)} | {shown} |")
    (OUT / "结果与媒体索引.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-metrics", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, logs = collect_runs(not args.no_metrics)
    write_runs(rows)
    write_results(rows, logs)
    print(f"训练运行 {len(rows)} 次；已写 {OUT}")


if __name__ == "__main__":
    main()
