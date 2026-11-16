**play-train-20261116 分支：训练环境与网络 Review**

修复进展：后续针对R1、R2、R3、R8、R9的未提交修改已经独立复核，哪些项修复成立、哪些边界仍需补齐，见 [22 修复复核意见](22-play-train修复复核意见.md)。下文保留最初审查时点的发现与数据。

审查人：Codex。日期：2026-11-16。审查对象为当前根目录、分支 `play-train-20261116`、HEAD `85a7d14`，**包含当前未提交的文件和修改**。本文用于 Claude 等接手者独立复核，不代表已经实施修复。

此前的 [20 训练环境与网络设计 Review](20-训练环境与网络设计Review意见.md) 检查了另一套代码；其中206维网络、AMP、GaitGoal存档及成功率等结论不适用于本分支。这次已重新核对实际导入路径、训练注册、工作区文件及运行链路。

当前分支能够完成创建环境、PPO更新、保存、导出和双侧官方环境推理。网络规模可以作为基线；应先处理回合边界的奖励计算，核对命令信息、可达性及训练目标，再决定是否改网络。下文把已复现实现问题、代码事实和设计建议分别说明。

**本次实际检查与边界**

| 项目 | 结果 |
|---|---|
| 实际训练入口 | `scripts/rsl_rl/train.py` → `BadmintonLab-Game-Play-Train` |
| 实际包路径 | 当前根目录 `source/badmintonlab_game/badmintonlab_game`，没有导入旧 `code/` 包 |
| 安装环境 | 使用 `/personal_fast_storage/badminton/activate.sh`；Python 3.11、Isaac Lab 2.3.2、Isaac Sim 5.1.0.0、RSL-RL 3.1.2、torch 2.7.0+cu128 |
| 依赖兼容 | `uv pip check`：217个已安装包兼容 |
| 静态检查 | 31个Python文件AST解析通过；`ruff check scripts source` 通过 |
| 真实PPO试跑 | 8个球场、2次更新，正常保存；为尽快覆盖超时路径，使用128条喂球库、16控制步超时，不能当正式能力测试 |
| 导出 | 实际试跑存档导出103→23；批量1/7/256/4096，CPU/CUDA自检通过，最大误差约3.05e−7/8.34e−7 |
| 物理探针 | 8个球场、160控制步零动作回放，观测和奖励均有限；另执行1步强制超时以检查重置时序 |
| 双侧评测接口 | 导出模型配对应命令配置，在 `eval-play` 上4球场、每场2回合；两侧均正常推理，原因/计分核对通过 |
| 官方环境一致性 | 当前 `dual_agent_env.py`、`dual_agent_env_cfg.py` 与本机 `eval-play` 的对应文件逐字节一致，后者HEAD为 `a5e0780` |

本分支没有发现原先那套 `tests/`。旧报告里的204项测试不能计为本分支测试成绩。上述PPO试跑、物理探针、导出与评测均为本次实际执行，保留了结果；没有修改训练源码、启动长训、提交或推送，也没有中断既有 `train-*` 任务。

评测的8回合中**双方总击球次数都是0**，A的4场胜利均来自对手开球未命中。因此50%胜率只验证接口和计分链路，不证明已学会开球或接球。本次没有发现该分支已有可用于能力评测的正式训练存档；此次新生成的试跑存档不应被当作正式模型。

**当前方案和网络是什么**

训练只有player 0学习，player 1收到零动作。每次reset抽取开球或对侧喂球，默认各50%；喂球可在0–1秒等待后释放。基础碰撞、球阻力、开球限高、连击、下网、出界和落地规则继承play环境，训练另加奖励和30秒安全截断。这是单学习者接发球训练，当前不是自博弈。

Actor看不到原始球和对手状态。`command_player_cfg.py` 通过球状态和比赛轮次生成计划，策略接收自己的状态、球拍状态和命令。规划器在接到本方击球轮次时规划一次；默认 `impulse` 模式给出目标球速变化的方向和大小，也提供 `racket` 模式。

| 观测 | 维数 | 内容 |
|---|---:|---|
| 自身 | 83 | 朝向2、根位置3、根线/角速度各3、重力3、关节相对位置23、关节速度23、上次动作23 |
| 球拍 | 9 | 甜区相对位置3、相对速度3、拍面法向3 |
| 命令 | 11 | 站位偏移2、击球点偏移3、剩余时间1、方向3、大小1、是否击球1 |
| 合计 | **103** | 当前没有额外历史堆叠或参考相位 |

`learner_vec_env.py` 文首“120维去掉对手后89维”是历史说明；当前管理器实际输出103维，列选择保留全部103列。运行日志已确认这一点。

| 网络 | 结构 | 可学习参数数 |
|---|---|---:|
| Actor均值网络 | 103→512→256→128→23，ELU | 220,439 |
| Critic | 103→512→256→128→1，ELU | 217,601 |

Actor和Critic都使用同一组103维观测，分别做在线观测归一化，没有特权Critic。另有23维可学习的高斯log标准差，初始std=1。动作是23个关节目标偏移，经过动作尺度、10–40ms延迟PD和速度限矩执行，不直接设置根位移。

PPO为24步rollout（0.48s）、5个epoch、16个minibatch、自适应学习率初始1e−3、γ=.995、λ=.95、entropy=.001、value clipping开启。50Hz下折扣半衰期约2.77s，5s后奖励权重约0.286，30s后约0.000543。当前大多数初级回合仅数秒，不能沿用旧报告对12秒Goal的判断；也不能据此证明这些参数已经最优。

先保留当前MLP作为基线是合理选择。延迟执行器只配一帧动作历史存在部分可观测性，未来可比较短历史堆叠；目前更明显的问题是下面的命令信息与奖励计算，增加网络容量不能补回缺失的输入或修复错位奖励。

**R1：回合结束步的正则奖励读取了重置后状态——已复现，优先修复**

位置：[training_env.py:134](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/training_env.py:134)、[training_env.py:147](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/training_env.py:147)。

父环境 `super().step()` 内部已对规则结束的回合reset，训练子类也在安全超时后reset，随后才调用 `_regularization()`。此时 `action_manager` 的当前/前次动作已清空，根姿态也已恢复出生姿态。于是本应属于旧回合结束动作的惩罚丢失，奖励读成了新回合状态。

本次在8环境中强制 `max_rally_steps=1`，动作每关节0.4：在reset前截获的正则项为约−0.0368，实际返回奖励全为0，reset后正则也为0。这是实际环境复现，覆盖了超时路径；普通规则结束路径从父类调用顺序也有同一问题。

建议在重置前完成当前转移的所有奖励计算，或者保存结束前必要的状态/奖励并在子类返回时使用。验证应同时覆盖普通结束和安全超时，确认终止步奖励对应旧回合，不能仅检查返回的观测已正确重置。

**R2：安全超时没有真实末观测，PPO用动作前价值bootstrap——代码确认，需修正截断处理**

位置：[learner_vec_env.py:73](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/learner_vec_env.py:73)、[training_env.py:137](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/training_env.py:137)。

包装器只传 `time_outs`，环境已reset并返回新回合观测，没有保存安全截断前的末观测。已安装RSL-RL 3.1.2的 `PPO.process_env_step()` 用 `transition.values`，即动作前V(s_t)，补偿超时奖励；这里没有用真实动作后V(s_t+1)。探针确认超时时返回命令clock已经回到0，也没有terminal observation字段。

这是截断末状态估值的近似/时序问题，不表示普通规则结束也应bootstrap；落地、出界等已结束的比赛回合仍应作为真实终止。建议只为安全超时保存reset前观测，使用末状态价值；如把30秒改成任务本身的有限时域，则需要另行明确终止语义。正常超时频率与实际偏差本次未量化，优先级低于R1，但应在大量超时或继续长训前处理。

**R3：空样本指标会记录NaN——试跑已复现，属于监控问题**

位置：[training_env.py:320](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/training_env.py:320)。

`_rally_log()` 每步为所有key返回张量，无样本时为空。RSL-RL日志器将一个rollout内的张量拼接后直接求mean；整个rollout都没有相关样本时，结果就是NaN。

两轮试跑的 `Cmd/dv_relative_error`、`Cmd/hit_time_error_s` 和 `Rally/feed_land_error_m` 均出现NaN。这里的观测、奖励和训练损失正常，不能把“没有击球样本”误判成模型数值发散，也不能填0伪装完美击球误差。建议保留样本计数，并在聚合时对空集合跳过标量；同时避免漏掉“首个日志没有key、后续才出现”的指标。

**R4：合法喂球不等于可执行命令，负步行余量仍被接受——已实测**

位置：[command_player_cfg.py:158](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/command_player_cfg.py:158)、[command_player_cfg.py:264](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/command_player_cfg.py:264)。

喂球库筛选过网、出界和目标落点；命令规划器在候选击球点中最大化 `flight_time−_motion_reference(walk_distance)`，但没有要求该余量非负。只要球点和回球满足几何检查就接受，fallback也没有单独的步行可达性检查。

本次seed73生成1024条喂球，1024条均生成计划，其中115条（11.23%）按规划器自己的步行估计为负余量，最小−0.580s。这里 `_motion_reference` 只是启发式估计，**不能据此宣称115条在真实物理中都绝对不可达**；能确认的是代码没有把自身可达性估计作为接收条件。

建议记录余量分布，把初级课程限制到已有策略可验证的范围，逐步扩展；也可以保留困难球但单独统计，避免把规划失败、来不及移动与挥拍失败混为一种策略失败。当前并非要求立即过滤所有负值。

零动作探针中5次未触球喂球的预测/实际落点误差均值约0.080m，样本很少。喂球库用5ms积分、物理用1ms；同一力模型不等于轨迹完全一致。正式验证宜检查更多实际轨迹的击球点和时间误差，不能只看离线过网筛选。

**R5：默认impulse命令可能丢失完成击球所需的信息——建模风险，建议优先验证racket模式**

位置：[command_player_cfg.py:267](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/command_player_cfg.py:267)。

默认模式给网络Δv方向/大小，网络不接收来球速度 `incoming`。但在代码采用的重球拍碰撞近似下，所需拍面法向速度为 `u·n = v_in·n + |Δv|/(1+e)`，因此仅给Δv不一定能唯一确定拍面动作。

直接调用本分支函数：两种来速−5、−10m/s，都要求沿x产生20m/s的Δv，impulse命令相同，但所需法向拍速分别约6.429、1.429m/s。现有 `racket` 模式会把这项差异编码进命令大小，仍保持103维。

这是碰撞信息的反例，**尚未证明这两个来球经过完整规划后，实际103维观测每一列都相同**，也没有证明impulse策略必然学不会；固定数据分布可能包含可推断的相关性。建议对真实喂球对比较命令的歧义，并在同预算下比较 `impulse` 与 `racket`，或向命令补充可信的来速。单纯增大MLP不能自动恢复未提供的信息。

**R6：站位、停稳、回位命令存在，但训练目标没有单独验收这些能力——设计缺口**

位置：[training_env.py:185](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/training_env.py:185)、[command_player_cfg.py:345](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/command_player_cfg.py:345)。

当前奖励包含甜区接近击球点、合法触球、Δv/时机质量和胜负，以及姿态/动作变化正则。没有直接的站位误差、到位停稳或回位成功奖励/统计。`_after_hit()` 虽下发回位目标和时限，当前对手是零动作，通常不会制造后续真实回球来要求这次回位。

这不表示必须添加一组手工姿态或移动塑形；端到端击球也可能间接学会移动。但现有训练目标不能独立证明“按站位命令移动并停稳、击球后回位、多拍衔接”。建议先明确本阶段是接发球入门，还是完整命令执行；后者需要补任务覆盖和分解评测，尤其是运动中下一条命令，而不是仅把向量放进观测。

**R7：正则、质量反馈的量纲和门控应审查——已确认结构，效果待实验**

动作变化惩罚 `−.01×ΣΔa²` 和姿态惩罚 `−1×sin²(tilt)` 都是**每控制步**直接加入，没有乘dt；而接近奖励中的距离核项乘了dt，事件触球/胜负是一次性奖励。以std=1且相邻动作独立同分布作为量级示例，23关节的动作变化惩罚期望约−0.46/步，即−23/秒；这不是实测策略回报，但说明应先比较奖励实际分量，不能按旧配置名称搬运权重。

质量奖励为 `5×dv_score×(.5+.5×time_score)`，所以时间误差再大，时机权重仍至少0.5。触球奖励只要求比赛轮次有效；质量反馈不检查后续是否形成合法出球，也没有在后来下网/出界后撤回。当然失败还有−10，是否造成不良偏好需用实际结果验证，不能单凭有稠密奖励就判定错误。

建议记录各奖励分量与有效样本数，比较“未击中、碰到但下网、合法回球、质量接近命令”各自的回报。姿态项对直立与完全倒置均可为0，当前也没有摔倒终止；这与官方“摔倒不直接判负”的规则并不冲突，但若目标包含稳定人形运动，需在训练目标中另作明确选择。

**R8：续训和导出还存在可复现性缺口——代码确认，当前导出链路已通过**

位置：[train.py:111](../scripts/rsl_rl/train.py:111)、[export_policy.py:142](../scripts/rsl_rl/export_policy.py:142)。

续训只 `runner.load()` 网络、优化器和轮数，环境/算法配置仍来自当前默认值与本次覆盖，不自动继承父存档的 `params`。例如同为103维的 `impulse` 和 `racket` 命令可以加载同一权重而不报维数错误，但语义不同；这里需要显式检查/恢复保存配置。RSL-RL载入Adam学习率后，算法对象的 `learning_rate` 仍是构造时的值，后续adaptive调度可能改回这一值；应复核并同步。本文没有执行长期续训来量化其影响。

导出器确实使用训练布局和归一化，自检与双侧接口这次通过，未重现旧报告的206维缩放问题。但配套 `player_cfg.py` 复制的是**导出时工作区的当前文件**，只固定command_mode；如果之后改过预测器或观测语义，再导出旧存档会携带新配置，而纯网络自检仍可通过。建议在存档params里保留对应命令配置的普通文件副本，导出直接使用它；无需账本、指纹或自动索引层。

**R9：环境当前可用，但本分支的依赖锁定和路径说明不完整**

当前已安装环境正确，`uv pip check` 通过；但本分支没有 `uv.lock`，根 `pyproject.toml` 只有ruff设置，源码包依赖也未固定Isaac Lab/Sim/RSL-RL/torch版本。`uv lock --check` 实测报缺少lockfile。因此现在的成功主要依赖已有venv，不能说本分支能从干净机器按lock重建同一环境。本次没有安装、升级或同步依赖。

`scripts/rsl_rl/evaluate.py:45` 的 `REPO = parents[1]` 实际指向仓库的 `scripts/`，使默认结果路径变成 `scripts/logs/eval`，应为 `parents[2]`。本次用 `BADMINTON_EVAL_DIR` 指到独立诊断目录绕开；PLAY_DIR由于fallback找到正确的外部 `eval-play`。这是实际路径计算错误，不影响本次已完成的指定路径评测。

另外，本机旧 `bl-train` 已不存在；README主要说明官方play与pip安装，没有描述当前训练入口、喂球及命令参数。`learner_vec_env.py` 的89维说明和任务注册模块的self-play说明也已落后于实际实现。建议更新为当前单学习者103维命令训练，避免再次检查或启动错误入口。

**建议的处理顺序与复核方式**

1. 先修复R1，针对结束步奖励加入真实环境或有意义的回归验证；同时处理R2的安全截断末观测。不要修改公共比赛规则来绕开训练时序错误。
2. 处理R3空样本日志，增加奖励分量/触球和规划样本计数，让后续试验能判断是否取得真实进步。
3. 明确R5命令定义和R6阶段目标；核查R4负余量与来球覆盖，再做短预算对照。保留当前MLP作基线，不先扩大网络。
4. 补R8的续训配置及导出配置来源、R9依赖与路径问题；达到开球/接球分解指标后再扩大训练。

请Claude逐项写明“同意／部分同意／不同意”，提供代码或结果依据，并区分实现修复、建模选择与需要实验的假设。本文没有把负步行余量等同于物理不可达，也没有把零动作胜率或两轮PPO当作能力通过。

**原始证据与复现**

| 证据 | 位置 |
|---|---|
| 本次全部诊断结果 | [play_train_review_20261116](/personal_fast_storage/badminton/results/diagnostics/play_train_review_20261116) |
| 参数/检查汇总 | [review_measurements.json](/personal_fast_storage/badminton/results/diagnostics/play_train_review_20261116/review_measurements.json) |
| 物理探针原始结果 | [runtime_probe.json](/personal_fast_storage/badminton/results/diagnostics/play_train_review_20261116/runtime_probe.json) |
| 探针脚本 | [runtime_probe.py](/personal_fast_storage/badminton/results/diagnostics/play_train_review_20261116/runtime_probe.py) |
| 实际试跑与保存配置 | [review_branch_smoke_20261116](/personal_fast_storage/badminton/runs/badmintonlab_game_play_train/2026-11-16_00-13-27_review_branch_smoke_20261116) |
| PPO控制台日志 | [smoke.log](/personal_fast_storage/badminton/logs/review-play-train-20261116-smoke.log) |
| 导出自检与配套配置 | [smoke_policy.json](/personal_fast_storage/badminton/results/diagnostics/play_train_review_20261116/smoke_policy.json)、[smoke_policy_player_cfg.py](/personal_fast_storage/badminton/results/diagnostics/play_train_review_20261116/smoke_policy_player_cfg.py) |
| 双侧评测原始结果 | [smoke_policy_vs_zero.json](/personal_fast_storage/badminton/results/diagnostics/play_train_review_20261116/eval/20261116-002033_smoke_policy_vs_zero.json) |

试跑命令如下。再次执行请换run_name以便区分；它有意缩短超时，验证PPO和回合边界，不用于正式训练：

```bash
source /personal_fast_storage/badminton/activate.sh
python scripts/rsl_rl/train.py --headless \
  --num_envs 8 --max_iterations 2 --run_name review_branch_smoke_NEW \
  env.feed_bank_size=128 env.max_rally_steps=16
```

物理探针包含单步超时、零动作自然回合、1024条喂球规划统计和命令信息示例。脚本输出路径固定，重新执行前应改为新路径以保留本次记录。没有把探针加入项目训练代码，也没有引入任何调度或索引系统。
