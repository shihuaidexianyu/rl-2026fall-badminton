# BadmintonLab

用 Isaac Lab 和 RSL-RL 训练 Booster T1 羽毛球机器人。核心流程是：创建环境、采样、PPO 更新、保存模型。

## 从哪里看代码

全部项目代码放在根目录的 `code/`，最多再分一层。主线文件直接摆在这里：

```text
code/
  train.py           训练和续训入口
  tasks.py           Isaac Lab 任务注册
  config.py          环境、奖励权重、网络、PPO 参数
  env.py             仿真推进、重置和发指令
  rewards.py         奖励和任务完成判定
  observations.py    模型输入与终止判定
  lessons.py         课程内容和目标采样
  curriculum.py      自动选课
  policy.py          策略网络与 PPO 扩展
  play.py            回放
  evaluate.py        对战评测
  export.py          模型导出
  assets/            机器人、场地和接触材质
  legacy/            历史课程与对照实验
```

| 想知道什么 | 文件 | 主要内容 |
| --- | --- | --- |
| 训练怎样启动、怎样续训 | [`code/train.py`](code/train.py) | 创建环境、加载模型、调用 RSL-RL 训练和保存 |
| 这次训练用了什么参数 | [`code/config.py`](code/config.py) | 场景、动作、奖励权重、网络结构和 PPO 参数 |
| 每门课练什么 | [`code/lessons.py`](code/lessons.py) | 移动距离、球高、方向/力度/回球要求及命令时限 |
| 什么行为得分、什么算完成 | [`code/rewards.py`](code/rewards.py) | `update_task()` 的任务反馈和命令判定；正则惩罚 |
| 为什么抽到这门课 | [`code/curriculum.py`](code/curriculum.py) | 根据近期表现进步分配抽样概率 |
| 仿真一步怎么执行 | [`code/env.py`](code/env.py) | 重置、发指令、球接触、物理推进和 episode 结束 |

需要查模型输入时看 `code/observations.py`；查选课分数与完整成功率的区别时看 `code/metrics.py`；自定义网络和 PPO 截断处理在 `code/policy.py`。`commands.py` 负责接收指令，`sampling.py` 负责共享采样和初始脚底高度。

执行顺序是 `train.py → PipelineCfg + PipelineEnv → env.step() → rewards.update_task() → RSL-RL PPO 更新`。训练环境和 PPO 配置直接使用 Isaac Lab / RSL-RL 基类，不再继承旧地面课和旧步法课。

原来的 `source/.../tasks/manager_based/...` 和旧路径兼容文件已经移除。历史任务只放在 `code/legacy/`；查看当前训练无需进入。Python 包名保留 `badmintonlab_game`，由 `code/setup.py` 直接对应到 `code/`，不需要在磁盘上再套一层同名目录。任务名仍是 `BadmintonLab-Pipeline-v4`，206/238 维观测和 checkpoint 参数结构沿用原接口。

去掉旧课程的重复初始化后，相同 seed 对应的具体随机序列会变化；课程分布、物理参数、任务奖励和成功判定保留原定义。

## 环境

使用 Python 3.11、Isaac Lab 2.3.2、Isaac Sim 5.1.0 和 PyTorch 2.7，依赖由 `uv.lock` 固定。当前服务器直接激活已有环境：

```bash
source /personal_fast_storage/badminton/activate.sh
```

新建环境或迁移目录后，在项目根目录运行 `uv sync`，即可安装 `code/` 下的任务包。

## 训练和续训

从存档继续同一任务，会恢复 PPO/Adam 状态：

```bash
bl-train stand_resume --task BadmintonLab-Pipeline-v4-StrictHold \
  --num_envs 8192 --max_iterations 600 --cpu_threads 4 \
  --resume --checkpoint /personal_fast_storage/badminton/runs/badmintonlab_pipeline_v4/2026-11-08_18-36-44_v4_pipeline_v4_s0b_20261108_L1_b0/model_443.pt \
  agent.num_steps_per_env=24 agent.algorithm.num_mini_batches=16
```

换了课程或奖励后，使用 `--resume-reset-optimizer --resume-learning-rate 0.0003`，保留策略权重但重新开始 Adam 状态，避免把前一任务已衰减的学习率和动量直接带过来。训练入口会打印实际采用的学习率。`--max_iterations` 是本次新增更新次数。

需要等当前训练结束后做自适应课程训练，在 tmux 里调用 `bash code/auto_resume_train.sh <PID> <结束时checkpoint> adaptive <更新数> [学习率]`。课程采样器每累计 32 个该课 episode 后，用快慢表现分数 EMA 的正差估算近期进步，按进步分配 75% 抽样概率，另外 25% 均匀探索。每门课从训练开始就可被抽到。需要固定单课对照时，第三个参数仍可用课程索引 2–15。前台运行可在训练命令中设置 `env.pipeline_adaptive_curriculum=true`。

需要集中练部分能力时，加 `env.pipeline_curriculum_lessons=[2,5]`，让采样器只在短距移动和原地触球两课之间选课；留空仍使用全部课程。配合 `env.force_hit=true`，触球课的每条命令都要求击球，移动课仍只要求移动。

选课用的表现分数保留局部进展：移动看截止前相对起点缩短了多少距离，以及已有的连续到位稳定质量；击球还看击球时刻前后各 0.45 秒内球拍到击球点的最佳接近程度，以及实际单次、脚接地且无犯规触球后的时机、位置和该课要求的方向、力度、合法回球质量。这些误差尺度沿用当前任务定义。移动的两项质量等权，击球再将移动质量与击球质量等权组合；完整命令完成记 1，未完成时局部表现最多记 0.5。一个 episode 对已发行的可执行命令等权平均，recovery 命令排除；行政截断时保留当前命令的局部表现。无可执行命令时仍取保持质量，摔倒记零。PPO 奖励、任务成功条件和严格完整通过率不变，局部分数只影响选课。

TensorBoard 的 `Pipeline/curriculum_score` 和各课 `score` 是上述表现分数，`command_success_rate` 和 `Pipeline/success` 仍表示原来的完整成功。每课同时记录进步值和当前抽样概率；episode 数据只在环境 reset 时交给 RSL-RL，避免跨 step 重复累计。采样器状态保存在本次进程内，重新启动会从均匀概率重新估计。

存档、TensorBoard 和参数保存在 `runs/<实验>/<时间_运行名>/`，后台控制台日志在 `logs/train-*.log`。训练入口不依赖队列、审批、指纹、账本或考试报告。

触球一直为零时，可用固定单课 `env.pipeline_lesson=5 env.contact_warmup=true` 做原地触球入门训练。从同一个存档加载，准备时间固定为 2 秒，准备期持续奖励球拍接近目标；错过后 0.6 秒结算，再等 0.4 秒发行下一球。每个 episode 仍为两条命令。起点固定在场内中心，初始关节和朝向不随机，目标固定在命令发行时机器人坐标系的 `(0.746656, -0.401710, -0.139178)` 米处。这个位置来自 URDF 中右肩 pitch=-0.2、roll=1.1、右肘 pitch=0、yaw=0.5 弧度的球拍甜点正向运动学，给初学阶段一个有几何依据的可达目标。球仍按原重力、阻力和接触物理下落。该选项默认关闭，正式单课分布和成功判据沿用原定义；入门课成绩单独报告。

`Pipeline/contact_rate` 记录已发行击球命令中真实出现球拍接触的比例，首次接触就计数，不要求后续单触球、时机或方向通过；`single_contact_rate` 继续使用原来的单次接触定义。`contacts_per_episode` 是每个 episode 首次接触命令数的平均值，`best_racket_distance` 是 episode 内击球准备期的最小拍到目标距离（米）。这些指标用于判断接近和接触是否开始出现，不能直接视为完整课程通过。

## 评测和导出

```bash
bl-eval /path/to/model.pt zero
bl-export /path/to/model.pt
```

`doc/` 保留课程设计和历史实验；旧队列、审批及考试命令已移除。
