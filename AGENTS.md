# 给 agent 的说明

这是 2026 秋强化学习大作业的仓库：训练 Booster T1 人形机器人在 Isaac Lab 2.3.2 里打羽毛球单打。仓库在服务器的 `/personal_fast_storage/badminton/rl-2026fall-badminton`。

**开始工作前，先读 `doc/11-工作交接.md`**：当前进度、正在跑的训练、待办事项、踩过的坑、用户的工作习惯都在里面。然后按它列的顺序读 `doc/08`、`doc/10`、`doc/09`。

**清理后的接手记忆：** `doc/30-Codex项目工作记忆.md` 汇总2026-11-08已复核的新目录、兼容链接、历史tmux归档和用户停止训练的现场。旧文档中的“正在训练/自动续训”不代表当前状态，先核对该记忆、第29篇审查报告与真实进程。

## 必须遵守

- 用中文交流和写文档。文档先给结论，术语先解释再用，没验证过的要写明。
- 环境只用 uv：`source /personal_fast_storage/badminton/activate.sh`；装包用 `uv add`。不要用 conda，不要直接 `pip install`。
- 大的改动先给用户写方案，等用户确认再做。
- 提交、推送之前先征得用户同意。提交说明用中文。
- 不要停掉正在跑的训练（tmux 会话 `train-*`），除非用户要求。
- 改观测或机器人初始化时，训练环境和提交用的 `player_cfg.py` 必须同步（`doc/09`）。
- 数据和产物按 `doc/00-目录与数据地图.md` 放：训练数据 `runs/`，队列/诊断/评测 `results/`，视频 `videos/<主题_日期>/`，截图 `screenshots/`，控制台日志 `logs/`（都在 `/personal_fast_storage/badminton/` 下）。不要往 `tmp/`、仓库 `outputs/` 或工作区根目录放成果；不要删仓库里 `logs/rsl_rl`、`logs/eval`、`logs/skill`、`outputs` 这四个兼容链接。找过去的训练先查 `doc/索引/`，跑完一批后用 `python scripts/tools/build_index.py` 更新索引。

## 在哪里工作：服务器 Codex 直接接手（2026-11-05 更新）

**用户已明确决定把任务交给服务器上的 Codex。** 服务器 Codex 直接在 `/personal_fast_storage/badminton/rl-2026fall-badminton` 工作，不需要 SSH 自己；此前“服务器上不另开 agent”的安排已被本次决定替代。最新现场、已确认实验和授权范围见 `doc/17-Codex接手说明.md`；接手提示词见 `doc/18-服务器Codex接手提示词.md`。本轮 M1-b 三条对照及必要验证、修复、吞吐排查和正式开训已获用户同意，不必重复询问是否开始；新的重大方案、提交和推送仍按上面的规则处理。

家中机器上的 agent 若继续提供协助，仍遵守下面的 SSH 操作方式；其本机克隆只读。代码和文档始终只有服务器这一份可写工作副本。

- **登录：** `ssh -p 30016 root@120.48.166.81`。本机没有配别名；文档里的 `ssh rl` 是用户 Mac 上的别名。
- **只有一份工作副本：** 代码和文档只在服务器的仓库里改、提交、推送。本机的克隆只用来读，或者用 `git pull` 同步，不在本机改。
- **先激活环境：** 非交互的 `ssh ... '命令'` 不会加载 `~/.bashrc`，命令前要先 `source /personal_fast_storage/badminton/activate.sh`，否则找不到 `bl-*`、`uv` 和 `.venv`。多行命令用 `ssh ... 'bash -s' <<'EOF' ... EOF` 传过去，引号不会被本机的 shell 改掉。
- **长任务放进服务器的 tmux：** 训练用 `bl-train`，其他长任务用 `tmux new -d -s <名字> '...'` 或 `nohup`。不要让任务挂在 SSH 连接上：连接一断或命令超时，任务就没了。
- **文件拷回本机看：** 录像、截图用 `scp -P 30016 root@120.48.166.81:<路径> <本机临时目录>`；拷回来的东西不要放进本机的仓库。
- **时间：** 一律按服务器时间（CST，UTC+8）记录。本机 shell 里的 `date` 可能显示别的时区。

## 常用命令

- `bl-train <名字> [--task <任务名>] [其他参数]`：tmux 后台训练；`bl-tb`：TensorBoard；
- `bl-export <训练名>[@<轮数>]`：导出 TorchScript 并自检；`bl-eval <A> <B>`：在评测环境里对战；
- 详见 `doc/07-服务器使用手册.md`。自己写的 Isaac Sim 脚本要设 `OMNI_KIT_ACCEPT_EULA=YES`。
