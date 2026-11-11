# BadmintonLab

用 Isaac Lab 和 RSL-RL 训练 Booster T1 羽毛球机器人。核心流程：创建环境、采样、PPO 更新、保存模型。

## 代码

全部代码在 `code/`，Python 包名 `badmintonlab_game`（`code/setup.py` 直接把 `code/` 映射成这个包）。

```text
code/
  train.py        训练和续训入口
  play.py         在训练环境里回放存档、录视频
  tasks.py        注册 BadmintonLab-Pipeline-v4
  config.py       场景、动作、观测、奖励权重、课程开关、网络和 PPO 参数
  env.py   PipelineEnv：重置、发命令、指令传输、球物理与规则判定、episode 统计
  rewards.py      update_task()：每个控制步的任务奖励、命令成功判定；正则惩罚项
  observations.py 206 维 actor 观测、238 维 critic 观测、终止条件
  lessons.py      16 门课的定义，目标点、时限和弹道可行性采样
  curriculum.py   自适应选课（按近期进步分配抽样概率）
  metrics.py      成功率聚合、选课用的局部表现分数
  commands.py     指令接收前端和观测固定尺度
  sampling.py     按 URDF 脚底几何求站立初始高度
  policy.py       PipelinePPO：截断 bootstrap、学习率上限、动作标准差限幅
  export.py       导出评测用 TorchScript 并自检（bl-export）
  evaluate.py     在 play 分支官方环境里对战评测（bl-eval）
  player_cfg.py   提交侧原始 206 维观测、因果命令和自身初始化
  assets/         机器人与执行器、场地、训练场景
```

调用链：`train.py → PipelineCfg + PipelineEnv → env.step() → rewards.update_task() → PipelinePPO 更新`。

一个控制步是 20 个 1 ms 物理步（50 Hz）。只有选到有击球的课时，物理步里才计算球的阻力、触球和判罚。

## 环境

```bash
source /personal_fast_storage/badminton/activate.sh
```

依赖由 `uv.lock` 固定；新建环境在仓库根目录运行 `uv sync`。

## 训练

```bash
bl-train <名字> --num_envs 8192 --max_iterations 600 env.lesson=5
```

`bl-train` 在 tmux 会话 `train-<名字>` 里运行 `code/train.py`，日志写到工作区 `logs/train-<名字>-<时间>.log`。存档、TensorBoard 和参数在 `runs/badmintonlab_pipeline_v4/<时间>_<名字>/`。前台调试直接运行 `python code/train.py --headless ...`。

argparse 不认识的参数都是 Hydra 覆盖项，`env.*` 改 `PipelineCfg`，`agent.*` 改 `PipelinePPORunnerCfg`。

| 课程开关 | 作用 |
| --- | --- |
| `env.lesson=<0–15>` | 固定单课（见 `lessons.py` 的 `LESSONS`） |
| `env.adaptive_curriculum=true` | 每次 reset 按近期进步选课：75% 按进步分配，25% 均匀探索 |
| `env.curriculum_lessons=[2,5]` | 自适应选课只在这些课里选 |
| `env.force_hit=true` | 有击球的课里每条命令都要求击球 |
| `env.contact_warmup=true` | 原地触球入门，配 `env.lesson=5` |
| `env.contact_warmup_level=0.5` | 从固定入门逐步过渡到普通课分布，范围 0–1 |
| `env.incoming_velocity_min/max=[x,y,z]` | 释放时来球速度范围，默认零 |
| `env.curriculum_base_weights=[...]` | 给选中课程设置基础回放权重 |

续训：

```bash
bl-train next --resume --checkpoint /abs/model_N.pt --max_iterations 600
bl-train next --resume --checkpoint /abs/model_N.pt --reset_optimizer --learning_rate 3e-4 env.lesson=7
```

`--max_iterations` 是本次新增的更新次数。换了课程或奖励时加 `--reset_optimizer`：保留网络权重，Adam 从头开始。要等当前训练结束再接着续训，在 tmux 里运行 `bash code/auto_resume_train.sh <PID> <model_N.pt> <adaptive|课程号> <更新数> [学习率]`。

## 训练指标

`Pipeline/success` 和 `command_success_rate` 是严格的完整成功。`Pipeline/curriculum_score` 和各课的 `score` 是选课用的局部表现分数：

- 移动看距离缩短了多少，以及到位后是否稳定。
- 击球还看球拍接近击球点的程度，以及触球的时机、位置、方向、力度和是否合法回球。
- 完整完成一条命令记 1 分，没完成最多记 0.5 分。

这个分数只影响选课，不影响 PPO 奖励和成功判定。估计在每次 PPO 更新时推进，选课状态随 checkpoint 保存；换课程集合/基础权重时用 `--reset_curriculum`。S6b 每个活动 episode 发行三条击球命令。

`contact_rate` 是击球命令里真正碰到球的比例（首次接触即算）。`best_racket_distance` 是击球准备期球拍离目标的最小距离（米）。这两个指标用来看接近和接触有没有开始出现，不等于课程通过。

## 评测和导出

```bash
bl-export <训练名>@<轮数>        # 导出 TorchScript 并自检
bl-eval <A> zero --a-config code/player_cfg.py  # 当前 206 维模型配套配置
bl-eval <A> <B>   # 默认 120 维接口；A/B 可写 zero、.pt、训练名@轮数
```

`doc/` 保留课程设计和历史实验记录。

当前 206 维导出模型接收原始物理观测，固定尺度已打包进 TorchScript。不同观测配置对战用 `--no_swap`，再加 `--a-side 1` 复测反侧。训练命令率按每次 PPO 更新的总分子/分母聚合，纯保持和有命令 episode 分别记录；接口与短冒烟通过不等于能力训练通过。
