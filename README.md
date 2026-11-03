# BadmintonLab-Game

Booster T1 羽毛球机器人共享策略自对弈训练，基于 Isaac Lab 和 RSL-RL PPO。

## 安装
环境要求：

**务必使用 Isaac Lab 2.3.2 和 Isaac Sim 5.1.0。**

- Python 3.11
- Isaac Lab 2.3.2
- Isaac Sim 5.1.0
- PyTorch 2.7

环境由 [uv](https://docs.astral.sh/uv/) 管理：`pyproject.toml` 声明依赖，`uv.lock` 锁定全部 205 个包的精确版本（Isaac Sim 5.1.0、Isaac Lab 2.3.2、PyTorch 2.7.0+cu128、RSL-RL 3.1.2）。本仓库的任务包 `source/badmintonlab_game` 以 editable 方式装入，改代码不用重装。

```bash
uv sync                          # 按 uv.lock 创建 .venv（约 18G）
source .venv/bin/activate        # 之后直接用 python；也可以不激活，每条命令前加 uv run
export OMNI_KIT_ACCEPT_EULA=YES  # Isaac Sim 首次启动需要接受 EULA
```

加依赖用 `uv add <包>`，它会同时更新 `pyproject.toml` 和 `uv.lock`；不要用 pip 直接往 `.venv` 里装。

## 训练

```bash
python scripts/rsl_rl/train.py --headless
```

默认任务为 `BadmintonLab-Game`。可以先用较少球场进行冒烟检查：

```bash
python scripts/rsl_rl/train.py --headless --num_envs 4 --max_iterations 2
```
