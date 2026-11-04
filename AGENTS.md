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

## 常用命令

- `bl-train <名字> [--task <任务名>] [其他参数]`：tmux 后台训练；`bl-tb`：TensorBoard；
- `bl-export <训练名>[@<轮数>]`：导出 TorchScript 并自检；`bl-eval <A> <B>`：在评测环境里对战；
- 详见 `doc/07-服务器使用手册.md`。自己写的 Isaac Sim 脚本要设 `OMNI_KIT_ACCEPT_EULA=YES`。
