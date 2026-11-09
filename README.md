# BadmintonLab

用 Isaac Lab 和 RSL-RL 训练 Booster T1 羽毛球机器人。核心流程是：创建环境、采样、PPO 更新、保存模型。

## 环境

使用 Python 3.11、Isaac Lab 2.3.2、Isaac Sim 5.1.0 和 PyTorch 2.7，依赖由 `uv.lock` 固定。当前服务器直接激活已有环境：

```bash
source /personal_fast_storage/badminton/activate.sh
```

## 训练和续训

从存档继续当前站稳任务，在 tmux 后台运行：

```bash
bl-train stand_resume --task BadmintonLab-Pipeline-v4-StrictHold \
  --num_envs 8192 --max_iterations 600 --cpu_threads 4 \
  --resume --checkpoint /personal_fast_storage/badminton/runs/badmintonlab_pipeline_v4/2026-11-08_18-36-44_v4_pipeline_v4_s0b_20261108_L1_b0/model_443.pt \
  agent.num_steps_per_env=24 agent.algorithm.num_mini_batches=16
```

将存档路径换成实际文件。`--max_iterations` 是本次新增更新次数；用 `--task` 选择其他任务，从头训练时去掉 `--resume --checkpoint`。前台运行可直接用 `python scripts/rsl_rl/train.py --headless` 加相同参数。

存档、TensorBoard 和参数保存在 `runs/<实验>/<时间_运行名>/`，后台控制台日志在 `logs/train-*.log`。训练入口不依赖队列、审批、指纹、账本或考试报告。

## 评测和导出

```bash
bl-eval /path/to/model.pt zero
bl-export /path/to/model.pt
```

`doc/` 保留课程设计和历史实验；旧队列、审批及考试命令已移除。
