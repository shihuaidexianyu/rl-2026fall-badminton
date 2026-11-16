# BadmintonLab-Game-Play

`play` 分支加载学生提交的 TorchScript 编译模型，进行双机器人对战。策略须使用神经网络从观测端到端输出关节控制动作。

球场两侧各放置一台机器人，评测方统一配置对战环境，学生提交自己的 `player_cfg.py` 和 TorchScript 模型。每个模型只接收对应玩家配置所定义的观测，执行确定性推理。

## 安装

环境要求：

必须使用 **Isaac Lab 2.3.2** 和 **Isaac Sim 5.1.0**，不支持其他版本。

- Python 3.11
- Isaac Lab 2.3.2
- Isaac Sim 5.1.0
- PyTorch 2.7

从项目根目录执行：

```bash
python -m pip install -e source/badmintonlab_game
```

本机环境由 uv 管理：`uv.lock` 锁定了 Isaac Sim 5.1.0、Isaac Lab 2.3.2、RSL-RL 3.1.2、PyTorch 2.7.0+cu128 等全部依赖（Linux x86_64、Python 3.11），按锁重建用 `uv sync --locked`，改依赖用 `uv add`，不要裸 `pip install`。`uv lock --check` 通过即说明锁与 `pyproject.toml` 一致。

## 提交要求

每位同学需提交以下两个文件：

- `player_cfg.py`：包含 `ObsCfg` 和 `EventsCfg`，定义模型使用的观测以及自身机器人的 root 初始位姿、关节初始状态。可参考 `source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/` 下的 `player0_cfg.py` 和 `player1_cfg.py`；自定义观测或初始化所需的 MDP 函数也应包含在该文件中。
- 模型文件（`.pt`）：可由 `torch.jit.load()` 加载的 TorchScript 模型，其输入观测的内容、顺序、维度和预处理须与提交的 `player_cfg.py` 一致。

评测方将双方提交的配置分别接入 `player0_cfg.py` 和 `player1_cfg.py`，按对应玩家侧设置资产引用及镜像坐标，再通过下述命令加载双方模型。`player_cfg.py` 仅用于观测及自身机器人初始化，不得修改公共物理参数、对手配置及比赛规则。

## Play

默认以无窗口模式运行，不进行实时画面渲染。

```bash
python scripts/rsl_rl/play.py \
  --player0_checkpoint /absolute/path/to/player0.pt \
  --player1_checkpoint /absolute/path/to/player1.pt
```

默认任务为 `BadmintonLab-Game-Play`。双方均须提交可由 `torch.jit.load()` 加载的 TorchScript 模型（`.pt`），通过 `torch.jit.script()` 或 `torch.jit.trace()` 导出，再用 `torch.jit.save()` 保存。训练 checkpoint、`state_dict` 或普通 `torch.save(model)` 文件不能直接提交。

模型接口为 `forward(observations) -> actions`：输入形状为 `(N, observation_dim)`，输出为 `(N, action_dim)`，其中 `N` 为球场数。当前默认配置每方观测为 120 维、动作为 23 维；双方模型分别接收自身观测并独立推理。模型须支持不同批量大小，输出有限浮点数，并在模型内部包含训练时使用的固定观测归一化及必要的输入预处理。


## 训练（单学习者）

本分支另带一个按 play 评测规则训练的环境 `BadmintonLab-Game-Play-Train`：只有 player 0 学习，player 1 站立不动；每个回合由开球或对侧喂球开始，规则、物理和计分沿用 play 环境，训练另加击球、命令执行等奖励和 30 秒安全超时。策略看不到球和对手，观测为 103 维：自身状态 83、球拍状态 9、命令 11。命令由 `command_player_cfg.py` 里的规划器根据球的飞行生成，评测时提交的 `player_cfg.py` 就是这个文件。

```bash
source /path/to/activate.sh
python scripts/rsl_rl/train.py --headless --num_envs 2048 --run_name my_run
python scripts/rsl_rl/train.py --headless --resume --load_run '.*my_run$' --run_name my_run_2   # 续训；--load_run 是对目录名的正则，目录名以时间戳开头
python scripts/rsl_rl/export_policy.py <run 名>[@轮数]                                         # 导出 TorchScript 和对应 player_cfg.py
python scripts/rsl_rl/evaluate.py <run 名>@轮数 zero --a-config <导出的 *_player_cfg.py> --no_swap
```

- 训练存档在 `logs/rsl_rl/badmintonlab_game_play_train/<时间>_<run 名>/`，`params/` 里保存本次的环境和算法配置、观测列表以及训练时的 `command_player_cfg.py`；导出器使用这份副本，不读工作区里之后改过的文件。
- 默认命令模式为 `racket`，仍可用 `env.command_mode=impulse|racket` 选择。续训时命令模式、观测维数和列、观测项顺序、网络结构，或 `command_player_cfg.py` 与存档副本不一致，都会直接报错；其他配置变化会逐项打印。命令文件决定观测每一列的含义（规划器、列顺序、缩放），所以改了它就应另开新训练；确需沿用旧权重时加 `--allow_command_change`。
- 检查：`python -m pytest tests` 在 CPU 上运行（续训拒绝规则、超时回合的价值引导、日志聚合、学习率同步）。`python tests/isaac/check_terminal_step.py truncation|rules|components|plans` 需要模拟器和 GPU：`truncation`、`rules` 检查终止步奖励和截断回合的最终观测；`components` 检查每步奖励等于各分量之和、各分量与规则和接触一致（含终止步、含人为布置的得分步），以及记录下来的奖励在之后的步骤里没有被覆盖（环境每步原地清零缓冲区，日志必须拷贝）；`plans` 检查规划器对喂球库的判定。全部检查跑完且通过才返回 0，失败或异常返回 1。
- TensorBoard 日志（每次迭代按样本平均，`Count/<键>` 是样本数）：`Reward/<touch|quality|net|progress|win|loss|action_rate|stability>` 是各奖励分量，`Reward/total` 是环境实际奖励，`Reward/residual_abs` 是两者之差，应为 0；`Bootstrap/value_per_timeout` 是超时回合加到奖励上的 γ·V(终止观测)，与奖励分开记录；`Rally/{serve,feed}_*` 把开球和接球分开统计（是否击球、结束原因、回合击球数、落点误差）；`Plan/{serve,feed}_*` 是规划器的判定（可行、够不着、出界、无合法回球）和走位余量（时间减去走到击球点所需时间，负值表示来不及）；`Cmd/*` 是命令的执行误差。
- 奖励修订：触球 +1、质量 0–1、每拍首次合法过网 +1、胜负 ±10；去掉驻留奖励，`progress` 使用 `0.5 × (γΦ_next − Φ_now)`，训练入口从 PPO 同步 γ。`stability` 只惩罚超过倾角/根高度容许范围，动作变化权重为 0.001。新增代码在 `code/training_env.py`、`code/reward_math.py`，保留原任务注册名。
- 命令的击球位置现在是拍面中心，规划器内部保留球心目标，两者相差 3 cm；列数仍为 103，但含义已变化，应从新运行开始。旧存档导出仍使用自己的命令副本，续训检查会识别命令文件变化。
- 新奖励的 CPU 检查：`python -m pytest -q tests code/test_reward_math.py code/test_racket_dynamics.py`；实际接触与终止边界检查：`python code/check_training_rewards.py`。完整方案与实现范围见 `doc/25-racket接口分阶段训练方案.md` 第 14 节。
- 对照实验要保证同一初始化：启动时打印 `Policy initialization digest` 和 `feed bank digest`，两次运行同 seed 同观测维数时两者应相同。训练环境把 PhysX 的接触片缓冲上限调到 2^19，默认值在 4096 个球场时会溢出。
- 与 `zero` 的胜率不是验收指标；看接球样本的合法回球率、每回合击球数、过网并落在对方场内的比例。

## 导出对战视频

`render.py` 专门用于无窗口渲染和导出 MP4，不影响 `play.py` 的纯物理回放。先安装视频编码依赖：

```bash
python -m pip install -e 'source/badmintonlab_game[video]'
```

```bash
python scripts/rsl_rl/render.py \
  --player0_checkpoint /absolute/path/to/player0.pt \
  --player1_checkpoint /absolute/path/to/player1.pt \
  --video_length 1000 \
  --output outputs/videos/match.mp4
```

脚本固定渲染一个球场，自动启用 headless 相机渲染。默认分辨率为 1280×720，每个控制步记录一帧；当前环境为 50 FPS，1000 帧对应 20 秒仿真时间，期间回合结束会按环境规则自动重置。


## 环境规则

`play.py` 和 `render.py` 均支持 `--num_rallies N`（默认 100），每个球场独立进行 N 个回合，每回合胜方得 1 分。打满后比较总得分，得分高者获胜，同分为平局。

场内落地时，球所在半场的玩家输；出界、下网时，最后击球方输；发球超高或二次击球时，违例方输。开球下落后无人击球则开球方输。

- 策略控制频率为 50 Hz。
- 每回合随机选择先击球方，将球静止放置在其半场上方，自由下落，由机器人完成开球，开球击球高度不得超过1.15m。
- 落地、出界或下网结束回合并自动重置，不设置回合超时，摔倒本身不会直接判负。
- 不允许二次击球。

开球高度按球拍接触时球心相对球场地面的高度判定，超过 1.15 m 结束回合。
