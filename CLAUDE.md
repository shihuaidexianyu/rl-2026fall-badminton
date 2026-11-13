# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

通用规则写在 AGENTS.md（与 Codex 共用），这里只补充命令和架构：

@AGENTS.md

## 常用命令

先 `source /personal_fast_storage/badminton/activate.sh`（设置 uv、`bin/` 下的 `bl-*` 命令并激活 `.venv`；`.venv` 里没有 pip，加依赖用 `uv add`）。

```bash
python -m pytest -q      # 全部测试，几秒，不启动 Isaac Sim
python -m pytest tests/test_curriculum.py -k uniform # 单个用例
ruff check code tests

# 冒烟训练（约 1 分钟，大部分是 Isaac Sim 启动）
python code/train.py --headless --num_envs 64 --max_iterations 2 --log_root /tmp/smoke

# 固定 S1b 诊断：默认确定性、沿用存档 seed，单模型模式会清空两个教师
python code/diagnose_s1b.py --headless --checkpoint /abs/model_N.pt --num_envs 256 --steps 750
# 跨模型用同一 --seed；采样敏感性用 --stochastic [--std_scale 0.5]

# 正式训练放进 tmux 后台：会话 train-<名>，日志 ../logs/train-<名>-<时间>.log
bl-train <名> --num_envs 8192 --max_iterations N \
  [--resume --checkpoint /abs/model_N.pt [--reset_optimizer --learning_rate 3e-4] [--reset_action_std 0.3] [--reset_curriculum] [--reset_training_state]] \
  env.lesson=5 agent.num_steps_per_env=24      # 结尾的 env.* / agent.* 是 Hydra 覆盖项

bl-export <存档或训练名@轮数>     # 导出 TorchScript 并在新进程里自检（不启动 Isaac Sim）
bl-eval <A> <B>           # 在 play 分支的官方评测环境里对战；A/B 可写 zero、.pt 或 训练名@轮数
bl-eval /abs/policy206.pt zero --a-config /abs/code/player_cfg.py  # 206 维自定义观测
bl-watch <名> --gate 'hold_quality>=0.85,fall<=0.02'  # 给 Monitor 挂：只在完成/失败/异常/停滞/里程碑时出一行
bl-watch <名> --once      # 一行当前状态，不记账
bl-dashboard [端口]       # 本地 Streamlit 实时 leaderboard，默认 8501，只监听本机
```

- 外层 `../README.md` 里的 `scripts/rsl_rl/train.py` 已过时，现在的入口是 `code/train.py`（`bl-train` 调用的就是它）。
- `--max_iterations` 指本次新增的更新次数。续训时如果课程或奖励变了，加 `agent.algorithm.critic_warmup_iterations=50` 和 `--reset_training_state`：新阶段前 50 次更新冻结 actor、log_std 与 BC，只训 critic；普通进程重启不要加 reset，存档会恢复 warmup/BC 进度和 BC Adam。标准差小（约 0.1）、学习率已被压到 1e-5 的存档，要沿用 Adam（不加 `--reset_optimizer`），给 `--learning_rate 1e-4`。E3b/E3c 用 3e-4 加重置 Adam，几次更新就把策略带坏了。`--reset_optimizer` 保留权重，只让 PPO Adam 从头开始。续训默认继承存档 `params/` 里的配置，命令行覆盖优先；课程集合或基础权重变了加 `--reset_curriculum`；启动时若提示存档学习率贴近 1e-5 下限，要显式给 `--learning_rate`。旧存档没有 warmup/BC 进度时会明确按新阶段从第 0 次开始，不能声称精确恢复这些历史状态。
- GPU 是共享的。启动 Isaac Sim 前先 `tmux ls` 看有没有正在跑的 `train-*`。

## 架构

**包布局。** `code/setup.py` 用 `package_dir` 把 `code/` 本身 editable 安装成 `badmintonlab_game`，子包只有 `assets/`。包内模块之间用相对导入。`train.py`、`play.py`、`evaluate.py` 是直接运行的脚本。仿真相关的导入必须放在 `AppLauncher(...)` 之后，所以 ruff 对这几个文件忽略 E402。

**执行链。** `train.py` 解析参数并启动 AppLauncher，由 `@hydra_task_config` 读取 `tasks.py` 注册的 `PipelineCfg`/`PipelinePPORunnerCfg`（`config.py`）。然后 `gym.make` 出 `PipelineEnv`（`env.py`），套上 `RslRlVecEnvWrapper`，交给 `policy.PipelineRunner.learn()`（`OnPolicyRunner` 的子类：每次 PPO 更新推进选课器，并把选课状态、学习率和随机流写进存档）。算法是 `policy.PipelinePPO`。rsl-rl 用 `eval(class_name)` 找类，所以 `train.py` 和 `play.py` 会把它挂到 `rsl_rl.runners.on_policy_runner` 模块上。

**PipelineEnv。** 所有逐环境状态都在 `_allocate_state()` 里按用途分组声明。机器人重置由 `_reset_robot()` 完成，不走 event manager。场景句柄（robot、ball、传感器）在 `load_managers()` 里、管理器初始化之前就准备好，因为观测项在初始化时就会被调用。

**一个控制步。** `step()` 重写了 Isaac Lab 的 step，依次是：

1. 物理推进：20 个 1 ms 物理步，即 50 Hz 控制。课程里有击球课时（`ball_physics`），每个物理步还要施加球的阻力（`_apply_ball_forces`），并做触球和规则判定（`_judge_ball`）。
2. 命令下发：`_deliver`/`_packet_updates`，以及 `commands.py` 的 `CommandFrontend`。
3. `rewards.update_task()`：判定命令是否完成，算任务奖励。
4. 终止判定和 reward manager。

时间截断的环境由 env 在 reset 前算好末观测（`extras["terminal_obs"]`），`PipelinePPO.process_env_step` 用它的价值 bootstrap。episode 统计（`Pipeline/*` 指标）在 reset 时由 `_episode_log()` 汇总，写进 `extras`。

**课程。** `lessons.py` 的 `LESSONS` 定义 16 门课，索引 0–15（S0a 站稳 … S6b 连续）。`lesson_table()` 把课程表转成张量，env 里用 `lesson_table.<字段>[self.lesson]` 查每个环境当前课的参数。

- `env.lesson=<索引>` 固定单课。
- `env.adaptive_curriculum=true` 时，`curriculum.LearningProgressSampler` 按 `metrics.py` 算出的局部表现分数分配抽样概率。这个分数只影响选课，不改变 PPO 奖励和严格成功判定（`Pipeline/success`、`command_success_rate`）。
- 其余开关（`curriculum_lessons`、`curriculum_exploration`、`curriculum_base_weights`、`force_hit`、`contact_warmup`、`official_serve`、`moving_stop`）都是 `PipelineCfg` 的字段，命令行用 `env.<字段>=` 覆盖。S1a 每局一条命令，S6b 三条且全部要求击球。`official_serve=true` 只用于含击球的固定单课，需同时设 `contact_warmup=false`：它使用 player_cfg 的固定站位、官方 2.2 m 立即落球、同一合法目标 Δv 和无噪声首包；用法见 `doc/04-Pipeline-v4训练设计.md`。独立停车辅助用 `env.lesson=3 env.moving_stop=true env.adaptive_curriculum=false`，达到 0.55 m/s 后在真实运动状态中切入停止命令，不改变固定 S1b 验收。

**接口。** actor 观测 206 维（202 维原始量按 `commands.observation_affine` 固定缩放，加 4 个标志），critic 观测 238 维，动作 23 维。网络不做经验归一化。官方评测（play 分支）的默认接口是 120 维观测 → 23 维动作的 TorchScript；206 维模型必须配 `code/player_cfg.py`（历史、因果命令提供者、轨迹规划和 reset），评测用 `--a-config`/`--b-config` 安装。`export.py` 遇到维数不同只发警告。

**评测与 play 分支。** `../eval-play` 是上游 play 分支的 worktree，它的导入名同样是 `badmintonlab_game`。`bl-eval`/`bl-play` 用 PYTHONPATH 让 play 分支的源码优先导入。不要在 `eval-play/` 里直接跑 `python scripts/rsl_rl/play.py`，那样加载到的是 main 的代码。

## 测试的写法

测试通过 `importlib.util.spec_from_file_location` 按文件路径单独加载 `code/` 里的模块（`curriculum.py`、`metrics.py`、`assets/delay_buffer.py`、`assets/fused_pd.py`），或用 `ast` 抽出单个函数执行，所以不启动仿真器。想写单元测试的逻辑，应放在只依赖 torch、没有包内相对导入的函数里。

## 路径

- 仓库里的 `logs/rsl_rl`、`logs/eval`、`logs/skill`、`outputs` 都是软链，分别指向工作区的 `../runs`、`../results/eval`、`../results/skill`、`../runs/_hydra/repo`。
- 存档在 `../runs/badmintonlab_pipeline_v4/<时间>_<运行名>/model_N.pt`。
- 各类产物的完整位置和命名约定见 `doc/00-目录与数据地图.md`。
- `../worktrees/` 下是其他分支的工作树，各有自己的 CLAUDE.md，修改前确认自己在哪个目录。

文档、注释和命令行输出都用中文。
