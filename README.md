# BadmintonLab-Game

Booster T1 羽毛球机器人共享策略自对弈训练，基于 Isaac Lab 和 RSL-RL PPO。

**最新进度（2026-11-07）：** 原S0严格考试为25/1024，未过关。已修订站姿分课、动作探索限幅、站稳连续反馈及Critic容错历史；新增S0→S1预算16块，旧411,305,472步单独保留。端到端真实仿真和小型PPO预检通过后，后台队列才会自动启动。细节与动态状态见[修订笔记](doc/26-S0修订与持续课程笔记.md)、[实现与诊断](doc/24-地面指令实现与诊断训练.md)。这不表示长程移动、击球或完整A/B队列已经实现。

**数据在哪：** 训练目录、队列结果、视频、截图和日志的位置见 [doc/00-目录与数据地图](doc/00-目录与数据地图.md)，全部训练的索引见 [doc/索引/训练运行索引](doc/索引/训练运行索引.md)。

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
