# BadmintonLab-Game

Booster T1 羽毛球机器人共享策略自对弈训练，基于 Isaac Lab 和 RSL-RL PPO。

## 安装
环境要求：

**务必使用 Isaac Lab 2.3.2 和 Isaac Sim 5.1.0。**

- Python 3.11
- Isaac Lab 2.3.2
- Isaac Sim 5.1.0
- PyTorch 2.7

```bash
python -m pip install -e source/badmintonlab_game
```

## 训练

```bash
python scripts/rsl_rl/train.py --headless
```

默认任务为 `BadmintonLab-Game`。可以先用较少球场进行冒烟检查：

```bash
python scripts/rsl_rl/train.py --headless --num_envs 4 --max_iterations 2
```

### 本机训练（RTX 4060 Laptop 8 GB）

在本机 WSL2 环境中，基础双人 PPO 训练使用 3,072 个球场，关闭相机和视频。

```bash
python scripts/rsl_rl/train.py --headless --device cuda:0 --num_envs 3072
```

该配置实测完成一轮 PPO 迭代，整卡显存峰值约 5.3 GiB，最低剩余约 2.5 GiB。

## 查看训练曲线

BE2E 曲线工具直接读取 `logs/console/` 下的训练日志。

```bash
python scripts/be2e/plot_curve.py --html
```
