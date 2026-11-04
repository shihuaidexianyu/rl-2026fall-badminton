# 给 agent 的说明

这是 2026 秋强化学习大作业的仓库：训练 Booster T1 人形机器人在 Isaac Lab 2.3.2 里打羽毛球单打。仓库在服务器的 `/personal_fast_storage/badminton/rl-2026fall-badminton`。

**开始工作前，先读 `doc/11-工作交接.md`**：当前进度、正在跑的训练、待办事项、踩过的坑、用户的工作习惯都在里面。然后按它列的顺序读 `doc/08`、`doc/10`、`doc/09`。

## 必须遵守

- 用中文交流和写文档。文档先给结论，术语先解释再用，没验证过的要写明。
- 环境只用 uv：`source /personal_fast_storage/badminton/activate.sh`；装包用 `uv add`。不要用 conda，不要直接 `pip install`。
- 大的改动先给用户写方案，等用户确认再做。
- 提交、推送之前先征得用户同意。提交说明用中文。
- 不要停掉正在跑的训练（tmux 会话 `train-*`），除非用户要求。
- 改观测或机器人初始化时，训练环境和提交用的 `player_cfg.py` 必须同步（`doc/09`）。

## 在哪里工作：本机通过 SSH 操作服务器

从 2026-11-04 起，agent 运行在用户家里一台常开的 Linux 机器上，通过 SSH 操作这台服务器；服务器上不另开 agent。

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
