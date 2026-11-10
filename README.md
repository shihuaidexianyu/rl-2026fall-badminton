# BadmintonLab

用 Isaac Lab 和 RSL-RL 训练 Booster T1 羽毛球机器人。核心流程是：创建环境、采样、PPO 更新、保存模型。

## 环境

使用 Python 3.11、Isaac Lab 2.3.2、Isaac Sim 5.1.0 和 PyTorch 2.7，依赖由 `uv.lock` 固定。当前服务器直接激活已有环境：

```bash
source /personal_fast_storage/badminton/activate.sh
```

## 训练和续训

从存档继续同一任务，会恢复 PPO/Adam 状态：

```bash
bl-train stand_resume --task BadmintonLab-Pipeline-v4-StrictHold \
  --num_envs 8192 --max_iterations 600 --cpu_threads 4 \
  --resume --checkpoint /personal_fast_storage/badminton/runs/badmintonlab_pipeline_v4/2026-11-08_18-36-44_v4_pipeline_v4_s0b_20261108_L1_b0/model_443.pt \
  agent.num_steps_per_env=24 agent.algorithm.num_mini_batches=16
```

换了课程或奖励后，使用 `--resume-reset-optimizer --resume-learning-rate 0.0003`，保留策略权重但重新开始 Adam 状态，避免把前一任务已衰减的学习率和动量直接带过来。训练入口会打印实际采用的学习率。`--max_iterations` 是本次新增更新次数。

需要等当前训练结束后做自适应课程训练，在 tmux 里调用 `scripts/rsl_rl/auto_resume_train.sh <PID> <结束时checkpoint> adaptive <更新数> [学习率]`。课程采样器每累计 32 个该课 episode 后，用快慢表现分数 EMA 的正差估算近期进步，按进步分配 75% 抽样概率，另外 25% 均匀探索。每门课从训练开始就可被抽到。需要固定单课对照时，第三个参数仍可用课程索引 2–15。前台运行可在训练命令中设置 `env.pipeline_adaptive_curriculum=true`。

选课用的表现分数保留局部进展：移动看截止前相对起点缩短了多少距离，以及已有的连续到位稳定质量；击球还看击球时刻前后各 0.45 秒内球拍到击球点的最佳接近程度，以及实际单次、脚接地且无犯规触球后的时机、位置和该课要求的方向、力度、合法回球质量。这些误差尺度沿用当前任务定义。移动的两项质量等权，击球再将移动质量与击球质量等权组合；完整命令完成记 1，未完成时局部表现最多记 0.5。一个 episode 对已发行的可执行命令等权平均，recovery 命令排除；行政截断时保留当前命令的局部表现。无可执行命令时仍取保持质量，摔倒记零。PPO 奖励、任务成功条件和严格完整通过率不变，局部分数只影响选课。

TensorBoard 的 `Pipeline/curriculum_score` 和各课 `score` 是上述表现分数，`command_success_rate` 和 `Pipeline/success` 仍表示原来的完整成功。每课同时记录进步值和当前抽样概率；episode 数据只在环境 reset 时交给 RSL-RL，避免跨 step 重复累计。采样器状态保存在本次进程内，重新启动会从均匀概率重新估计。

存档、TensorBoard 和参数保存在 `runs/<实验>/<时间_运行名>/`，后台控制台日志在 `logs/train-*.log`。训练入口不依赖队列、审批、指纹、账本或考试报告。

## 评测和导出

```bash
bl-eval /path/to/model.pt zero
bl-export /path/to/model.pt
```

`doc/` 保留课程设计和历史实验；旧队列、审批及考试命令已移除。
