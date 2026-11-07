"""2026-11-08 工作区目录整理：按产物类型归位，只搬不删，旧路径留兼容链接。

用法：
    python scripts/tools/migrate_layout_20261108.py            # 演练，只打印计划
    python scripts/tools/migrate_layout_20261108.py --apply    # 执行，并写旧→新路径对照表

规则见 doc/00-目录与数据地图.md。所有移动都在同一文件系统内 rename，不复制、不删除数据；
唯一的“删除”是去掉根目录两个视频的多余硬链接名（同一份数据仍在 videos/ 下）。
"""

import argparse
import os
from pathlib import Path

W = Path("/personal_fast_storage/badminton")
R = "rl-2026fall-badminton"

# (旧路径, 新路径)，均相对工作区根目录。顺序有意义：先拆子目录再搬父目录。
MOVES = [
    # ① 训练数据：每次训练的原始产物（checkpoint、TensorBoard、参数）
    *[(f"{R}/logs/rsl_rl/{exp}", f"runs/{exp}") for exp in (
        "badmintonlab_footwork", "badmintonlab_game", "badmintonlab_ground", "badmintonlab_persistent_ground")],
    ("tmp/dev/logs/rsl_rl/badmintonlab_footwork", "runs/badmintonlab_footwork_dev"),
    # Hydra 每次启动自动生成的参数快照
    *[(f"{R}/outputs/2026-11-0{d}", f"runs/_hydra/repo/2026-11-0{d}") for d in range(3, 9)],
    ("outputs/2026-11-04", "runs/_hydra/workspace/2026-11-04"),
    ("tmp/dev/outputs/2026-11-04", "runs/_hydra/tmp_dev/2026-11-04"),
    ("tmp/dev/outputs/2026-11-05", "runs/_hydra/tmp_dev/2026-11-05"),
    # ② 训练结果：后台课程队列（状态、事件、每块考试）
    *[(f"tmp/{q}", f"results/queues/{q}") for q in (
        "ground_revised_20261107", "ground_revised_20261107_r2", "ground_s0_reward_ab_20261107_143713",
        "ground_v2_diagnostic_20261107_1430", "ground_v2_diagnostic_20261107_1433",
        "ground_v2_recovery_20261107_1447", "m1_l4_20261106", "m1_next_20261105",
        "persistent_ground_1ms_20261108_0055", "persistent_ground_scratch_20261108_001112",
        "strike_20261106", "strike_direction_v2_20261106")],
    # ② 训练结果：对战评测、技能体检（代码仍写仓库 logs/eval、logs/skill，经兼容链接落到这里）
    (f"{R}/logs/eval", "results/eval"),
    (f"{R}/logs/skill", "results/skill"),
    # ② 训练结果：诊断与分析
    ("tmp/cfgtest", "results/diagnostics/cfgtest_20261103"),
    *[(f"tmp/{n}", f"results/diagnostics/inspect_env_20261103/{n}") for n in (
        "inspect_env.py", "inspect_env.log", "inspect_env.1.log", "inspect_env.2.log", "inspect_env.3.log")],
    ("tmp/footwork_dev", "results/diagnostics/footwork_dev_20261104"),
    (f"{R}/outputs/analysis/command_envelope_20261107", "results/diagnostics/command_envelope_20261107"),
    ("tmp/command_envelope_20261107.log", "results/diagnostics/command_envelope_20261107/command_envelope_20261107.log"),
    (f"{R}/outputs/analysis/ground_plan_20261107", "results/diagnostics/ground_plan_20261107"),
    (f"{R}/outputs/analysis/ground_default_hold_revision_20261107",
     "results/diagnostics/ground_default_hold_revision_20261107"),
    (f"{R}/outputs/ground_v2", "results/diagnostics/ground_v2_20261107"),
    ("tmp/ground_guard_smoke_20261107_1447.json",
     "results/diagnostics/ground_guard_smoke_20261107_1447/ground_guard_smoke_20261107_1447.json"),
    ("tmp/ground_s0_checkpoint_sweep_20261107_2135", "results/diagnostics/ground_s0_checkpoint_sweep_20261107_2135"),
    ("tmp/ground_s0_trace_b8_20261107", "results/diagnostics/ground_s0_trace_b8_20261107"),
    ("tmp/ground_s0_zero_b8_20261107", "results/diagnostics/ground_s0_zero_b8_20261107"),
    ("tmp/persistent_ground_functional_20261108", "results/diagnostics/persistent_ground_functional_20261108"),
    # ③ 视频（封面、预览、拼图、manifest、render.log 跟视频放在一起）
    *[(f"tmp/{n}", f"videos/baseline_render_20261103/{n}") for n in (
        "render_7000_vs_zero.mp4", "render_7500_selfplay.mp4", "render.log", "sheet_7000.jpg", "sheet_7500.jpg")],
    ("tmp/dev/web", "videos/footwork_web_20261104"),
    ("tmp/dev/web_l", "videos/footwork_web_l_20261105"),
    ("tmp/dev/web_tp", "videos/footwork_web_tp_20261105"),
    ("tmp/m1_video_20261105_192303", "videos/m1_video_20261105_192303"),
    ("tmp/m1next_video_20261106", "videos/m1next_video_20261106"),
    *[(f"{R}/outputs/{n}", f"videos/m1next_video_20261106/{n}") for n in (
        "对比视频.mp4", "对比视频.html", "对比视频-参数.json", "对比视频-截帧.jpg", "对比视频-预览.jpg")],
    (f"{R}/outputs/videos/strike_final_20261107", "videos/strike_final_20261107"),
    (f"{R}/outputs/videos/strike_long_range_20261107", "videos/strike_long_range_20261107"),
    ("tmp/strike_video_20261107", "videos/strike_render_tools_20261107"),
    # ④ 截图（不属于某段视频的独立图片）
    ("tmp/motion_demo", "screenshots/motion_demo_20261104"),
    # ⑤ 控制台日志统一放顶层 logs/
    *[(f"tmp/{n}", f"logs/{n}") for n in ("eval_7000_zero.log", "eval_batch.log", "eval_batch2.log", "eval_smoke.log")],
    # 早期开发杂项（脚本、日志、标记文件），子目录已在上面拆出
    ("tmp/dev", "results/diagnostics/dev_pipeline_20261104"),
    # ⑤ 文档
    ("代码与训练课程审查报告-2026-11-08.md", f"{R}/doc/29-代码与训练课程审查报告.md"),
]

# 搬空后删除的空目录（rmdir，非空会报错）
EARLY_EMPTY_DIRS = ["tmp/dev/logs/rsl_rl", "tmp/dev/logs", "tmp/dev/outputs"]  # 搬 tmp/dev 之前
EMPTY_DIRS = [f"{R}/logs/rsl_rl", f"{R}/outputs/analysis", f"{R}/outputs/videos", f"{R}/outputs", "outputs"]

# 兼容链接：代码写死的旧路径 → 新位置（相对链接，工作区整体搬家也不失效）
LINKS = [
    (f"{R}/logs/rsl_rl", "../../runs"),
    (f"{R}/logs/eval", "../../results/eval"),
    (f"{R}/logs/skill", "../../results/skill"),
    (f"{R}/outputs", "../runs/_hydra/repo"),
]

# 根目录的视频是 videos/ 下文件的硬链接：确认同一 inode 后只去掉根目录这个名字
DUPLICATE_HARDLINKS = [
    ("3至5米移动击球测试.mp4", "videos/strike_long_range_20261107/strike_long_range.mp4"),
    ("击球演示-最终模型.mp4", "videos/strike_final_20261107/strike_final_demo.mp4"),
]

NEW_DIRS = ["runs", "results/queues", "results/diagnostics", "videos", "screenshots"]


def check():
    problems = []
    device = os.stat(W).st_dev
    pending_sources = {src for src, _ in MOVES}
    for src, dst in MOVES:
        if not (W / src).exists():
            problems.append(f"源不存在：{src}")
        elif os.lstat(W / src).st_dev != device:
            problems.append(f"不在同一文件系统：{src}")
        if (W / dst).exists() and dst not in pending_sources:
            problems.append(f"目标已存在：{dst}")
    for name, _ in DUPLICATE_HARDLINKS:
        if not (W / name).exists():
            problems.append(f"根目录视频不存在：{name}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    problems = check()
    for src, dst in MOVES:
        print(f"MOVE  {src}  ->  {dst}")
    for path in EARLY_EMPTY_DIRS + EMPTY_DIRS:
        print(f"RMDIR {path}")
    for path, target in LINKS:
        print(f"LINK  {path}  ->  {target}")
    for name, target in DUPLICATE_HARDLINKS:
        print(f"UNLINK-DUP {name}  (same inode as {target})")
    if problems:
        raise SystemExit("预检失败：\n" + "\n".join(problems))
    if not args.apply:
        print("演练完成，未改动任何文件；加 --apply 执行。")
        return
    for path in NEW_DIRS:
        (W / path).mkdir(parents=True, exist_ok=True)
    root_inodes = {name: os.stat(W / name).st_ino for name, _ in DUPLICATE_HARDLINKS}
    done = []
    for src, dst in MOVES:
        if src == "tmp/dev":
            for path in EARLY_EMPTY_DIRS:
                os.rmdir(W / path)
        (W / dst).parent.mkdir(parents=True, exist_ok=True)
        if (W / dst).exists():
            raise SystemExit(f"目标已存在，停止：{dst}")
        os.rename(W / src, W / dst)
        done.append((src, dst))
    for path in EMPTY_DIRS:
        os.rmdir(W / path)
    for path, target in LINKS:
        (W / path).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, W / path)
        if not (W / path).resolve().is_dir():
            raise SystemExit(f"兼容链接无效：{path}")
    for name, target in DUPLICATE_HARDLINKS:
        if os.stat(W / target).st_ino != root_inodes[name]:
            raise SystemExit(f"{name} 与 {target} 不是同一份数据，未删除")
        os.unlink(W / name)
    table = W / R / "doc/索引/路径迁移对照-2026-11-08.tsv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w") as file:
        file.write("旧路径\t新路径\t说明\n")
        for src, dst in done:
            file.write(f"{W / src}\t{W / dst}\t移动\n")
        for path, target in LINKS:
            file.write(f"{W / path}\t{(W / path).resolve()}\t兼容链接（代码写死的旧路径）\n")
        for name, target in DUPLICATE_HARDLINKS:
            file.write(f"{W / name}\t{W / target}\t去掉多余硬链接名，数据未删\n")
    print(f"完成：移动{len(done)}项，链接{len(LINKS)}个；对照表 {table}")


if __name__ == "__main__":
    main()
