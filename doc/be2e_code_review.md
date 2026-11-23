# `be2e` 强化学习代码复审

复审基线为 `be2e` 分支 `6efc396`，结合训练长日志、历史评测产物、11 月 22 日同球复测和本轮源码检查。现有 1 ms PhysX、分层控制、阶段迁移和旧 5D 自对弈都已有可用成果。当前 **6D 历史对手路径存在确定性崩溃**，Stage 2/3 的部分验收结果也需要按修正后的口径重跑。保留现有单卡架构和权重，先修这两处，再比较运动和训练效率。 [训练踩坑复盘](be2e_training_lessons.md) · [训练长日志](be2e_training_log.md)

| 优先级 | 修改单元 | 完成条件 |
|---|---|---|
| P0 | 6D PFSP 路由和开局分配 | 两个 wrapper 都能晋级、调用真实 6D 历史动作、保存载入并继续。对手身份在一局内稳定。 |
| P1 | Stage 2/3 终局记录、超时观测和验收 | 每个首局都有结果。超时观测和统计取自结束步。胜负、发球、跌倒由事件判定。 |
| P1 | 续训和阶段迁移 | 模型、PPO 状态、池和调度来自同一检查点。第一次 rollout 就应用正确配置。 |
| P2 | 课程口径和运动质量 | 每环境通过升级、未过留级。冲刺、双侧击球、空中触球和多拍各有对应的固定评测。 |
| P2 | 单卡吞吐与看板 | 使用真实任务配置压测。能从采样、更新和硬件时序确定瓶颈，按达到同一验收门槛的时间选配置。 |
| 提交前 | Stage 4 | 单个 TorchScript 经官方入口加载，两侧闭环和完整前处理与推理延迟达标。 |

## P0 · 修通 6D PFSP 整条路径

- **动作维度从同一战术契约取值。** 代理和 PhysX wrapper 用 `HL_ACT_DIM=6` 构建策略和动作缓冲，历史池仍默认 5 维。把当前 Actor 归档后，`act_historical()` 会把 6 维结果写进 5 维缓冲。本轮用真实池、10 场和 6D MLP 复现了这个 `RuntimeError`。建议在创建、归档和载入时校验观测维度、动作维度和契约版本。旧 5D 工件继续按其对应版本评估，如需迁移则显式定义新维度的语义并单独验证。 [PFSP 池默认尺寸](../source/badmintonlab_game/badmintonlab_game/be2e/pfsp_pool.py#L67) · [历史动作写入](../source/badmintonlab_game/badmintonlab_game/be2e/pfsp_pool.py#L339) · [PhysX wrapper](../source/badmintonlab_game/badmintonlab_game/be2e/selfplay_env.py#L120) · [代理 wrapper](../source/badmintonlab_game/badmintonlab_game/be2e/fast_selfplay_env.py#L280)
- **对手分配和载入是一件事。** 修正宽度后，本轮载入同一份池，3 个历史场的 `hist_slot` 仍全为 `-1`，动作缓冲返回零。当前晋级会同时改写未结束场地的 `match_type`，池满淘汰时也会把仍在比赛的快照槽位指向另一个 Actor。这会切换对手并改变这局胜率的归属。建议把全局阶段和场地当前比赛分开，在 reset 时一次设置场地的类别、学习方、基线风格和快照；被在途比赛引用的快照在结算前继续可用。续训如果重新开局，池载入后统一做首次分配。最终断言每个历史场在首个动作前都已绑定有效快照。 [分配、归档与晋级](../source/badmintonlab_game/badmintonlab_game/be2e/pfsp_pool.py#L129) · [池载入](../source/badmintonlab_game/badmintonlab_game/be2e/pfsp_pool.py#L374)
- **回归测试应从晋级直达真实推理。** 现有测试覆盖晋级、难度权重和池序列化。补测两个 wrapper 的历史分支，比较 6 维输出和被选快照直接前向的结果，包含载入后的第一步、错维快照、异步 reset 和满池淘汰。再用少量 PhysX 球场跑一次从基线晋级到历史对手的完整验收。 [现有 PFSP 测试](../tests/test_be2e_stage3.py#L249)

## P1 · 让终局数据和验收口径可信

### Stage 2 首局与末拍

- **提前失败也占一个试次。** `_run_suite()` 按场地找第一个逐球记录，未限制记录必须来自首局。首局喂球前跌倒后，第二局可填上其空位；没有后续记录时，该场从发球或接球分母消失。本轮两场纯 Torch 桩复现了首局失败被第二局的成功记录替换。应每场只接收指定首局，发球前失败、无触球和截止未完赛都有明确结果，并让弧度子组也保留各自的完整分母。 [试次收集](../scripts/be2e/eval_stage2.py#L65) · [环境只为已喂球局写逐球记录](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/be2e_hit_env.py#L1715)
- **三拍通过需要完成末拍恢复窗。** `step()` 前缓存的 `pre_fell` 漏掉终止步发生的跌倒，同一机制也无法捕获该步刚发生的合法落地。本轮桩给第三拍终止步写入跌倒记录，验收仍得到 `(3, False)`。建议在环境自动 reset 前输出首局 ID、合法拍数、终止原因和实测落地数据。用末拍恢复期摔倒、同一步落地、早摔、超时四组回归固定这份协议。 [三拍读取与门槛](../scripts/be2e/eval_stage2.py#L95) · [环境重置前状态](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/be2e_hit_env.py#L1470)
- **当前验收入口固定构造 `Hit2B`。** 待验收权重若来自 2C，直接传入脚本会沿用 2B 的动作与任务配置。应显式指定已训练策略所用的动作契约和 1 ms 评测配置，同时用同一批冻结来球比较不同策略。训练中的目标跟踪模式可以继续多拍，验收应按所选规则核算实际落地、触网和落点。修完后优先用相同种子重评 `model_2600`、功率精修 `model_200` 和最新 2C 候选。 [评测入口](../scripts/be2e/eval_stage2.py#L130) · [链式多拍判定](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/be2e_hit_env.py#L751)

### Stage 3 比赛结果、发球和跌倒

- **门禁使用全试次胜率。** 由终局 `winner_side` 和开局锁存的 `learner_side` 判胜，同时报告全试次胜率、已判胜负局胜率、超时率、未完赛数量。当前用奖励正负判胜，并按已判胜负局计分。在本轮三场桩中，1 胜、1 超时、1 未完赛最终报 **100% 胜率**，至少一个未完赛槽位被下一波补齐。未来让所有预定首局入账，预算耗尽的未完赛局进入全试次分母。旧 5D 日志的 timeout 通常约 **0.02%–0.05%**，约 **89.9%** 是其训练当时记录的指标。 [Stage 3 首局循环](../scripts/be2e/eval_stage3.py#L88) · [指标及门禁](../scripts/be2e/eval_stage3.py#L134) · [历史训练记录](be2e_training_log.md)
- **真实发球和跌倒各自独立采集。** 当前发球合法率是 `1 - 超高犯规率`，本轮桩验证 0 次触球可报 **100% 发球合法**。按开球事件记录实际发球接触、超高、发球阶段终局及适用的过网/落地区判定，明确分母是本方发球机会还是双方全部发球机会。跌倒检测移出奖励系数的条件，保存学习方跌倒和任一方跌倒两个指标。当前评测将系数设为零，导致跌倒事件也被跳过。 [评测奖励配置](../scripts/be2e/eval_stage3.py#L152) · [跌倒判定](../source/badmintonlab_game/badmintonlab_game/be2e/selfplay_env.py#L586) · [物理触球事件](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/dual_agent_env.py#L74)
- **先分配阵营，再生成第一帧观测。** Stage 3 评测在 `reset()` 返回后覆盖 `learner_side`。自动 reset 也先随机阵营并生成下一局观测，随后评测循环又覆盖阵营。因此首拍可以用 A 方的观测去控制 B 方。把对手、风格和均衡阵营作为开局设置传给 wrapper，随后用同一设置生成观测、路由动作和结算。 [评测阵营设置](../scripts/be2e/eval_stage3.py#L86) · [观测与动作按阵营选取](../source/badmintonlab_game/badmintonlab_game/be2e/selfplay_env.py#L387)
- **训练侧的 PFSP 晋级也要看有效开球和超时。** 当前胜率更新只接收有赢家的局，零拍数还能通过 `mean_rally_hits == 0.0` 的判定。修完事件定义后，让训练日志保留历史指标供回看，同时明确哪套胜率、发球和有效拍数用于晋级。 [PFSP 晋级质量条件](../source/badmintonlab_game/badmintonlab_game/be2e/pfsp_pool.py#L234) · [晋级判定](../source/badmintonlab_game/badmintonlab_game/be2e/pfsp_pool.py#L306)

### PhysX 超时步的观测与统计

- **在该场 `newly_tout` 时锁存完整观测。** wrapper 从结束子步开始停止战术历史，但底层继续推进其他球场，宏步末才重新计算全场球路和语义。用移动羽毛球的桩在第 7 个控制子步同时截断两组，宏步长度 7 和 10 时，同一个超时观测最大差约 **0.0164**，测试设置的终局击球计数也从 **1** 变为 **2**。应在该子步把同一时刻的 `policy`、`critic`、击球计数和事件锁存到对应场地，按重置前的学习方映射给 PPO；正常运行可只为超时场计算额外观测。代理也应通过同一语义的回归。 [战术观测计算](../source/badmintonlab_game/badmintonlab_game/be2e/selfplay_env.py#L290) · [宏步锁存位置](../source/badmintonlab_game/badmintonlab_game/be2e/selfplay_env.py#L559) · [底层 defer reset](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/dual_agent_env.py#L266) · [PPO 超时 bootstrap](../source/badmintonlab_game/badmintonlab_game/be2e/ppo.py#L18)
- **低层任务完成的 bootstrap 单独核对。** Stage 1/2 把 `task_done` 和外部时间截断一起送进 `time_outs`，使任务完成也使用 Critic bootstrap。如果命令序列结束、末拍恢复结束等在任务定义里是终止事件，应与外部上限分开，并在标量回报用例中验收两条路径。先确认 return 的任务定义，再改训练语义。 [低层终止与截断](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/be2e_env.py#L251) · [低层 VecEnv 转换](../source/badmintonlab_game/badmintonlab_game/be2e/ppo.py#L62)

## P1 · 把 resume 和跨阶段迁移写成明确契约

| 路径 | 当前风险 | 建议修改与验收 |
|---|---|---|
| Stage 1/2 `--resume` | `precision` bounds 先于 load，随后被 checkpoint 持久化的 bounds 覆盖。 | 默认完整继承已有状态。显式选择的 profile 在 load 后生效，保留已学习的 std 并夹到新范围。测旧 checkpoint 的默认续训和明确覆盖两条路径。 |
| Stage 1/2 `--init_checkpoint` | 名义上是 Actor 迁移，实际还会载入源 `log_std`，`default` 留下继承的探索强度。 | 明确新任务默认使用选定 profile，继承 std 通过明确选项触发。测试迁移完的 Actor 均值、std 和新 Critic。 |
| 分离优化器 | warmup 的 KL backoff 会改 `actor_target_lr`，但只持久化 optimizer 和 `meta`。恢复的 `actor_lr` 也可超过当前 cap。 | 保存 warmup 目标与当前 LR，在加载时兼容旧 `meta`，统一按当前 bounds 恢复目标与 param groups。用固定 batch 比较连续运行与 save/load 后的首次更新。 |
| Stage 3 PhysX/代理 checkpoint | `pfsp_pool.pt` 随新保存覆盖。恢复较早模型会配到之后的对手池。 | 每份模型绑定同一迭代的池和调度状态，原子发布。旧共享池只能明确选择作为 warm-start，或提供能核实的配对元数据。测试恢复较早模型时不读取更新的池。 |
| Stage 3 首次 rollout | resume 初始化环境计数为 0，第一次 rollout 仍用旧 shaping 和原始宏步范围。runner 的存档下标、已完成更新数和 `hook` 迭代数含义也需校对。 | 在首次 rollout 前恢复下一轮迭代、shaping 和宏步频率。分别在 jitter 和 50 Hz 切换边界保存、加载和验证。 |
| Stage 2C 逐环境等级 | 检查点没保存课程等级。 | 同规模 resume 从 `skill_ladder_state` 恢复每环境最高等级及必要计数，全局阶段/距离/EMA 与 Loco 课程从 `curriculum_state` 恢复。改变并行数须显式 `--reset_curriculum_on_resize` 再初始化或截断补齐。物理状态重新开局，文档称为训练状态续跑。 |

Stage 3 用 2B 历史底盘时还要核对动作目标。当前 Stage 3 配置默认 `ll_action_target_overshoot_scale=1.5`，源码标注 legacy 2B 使用 `0.0`，加载器只检查网络维度。建议训练、验收和录制读取同一底层契约，显式记录覆盖。启动时同步写 `launch.yaml`，包含解析后的 CLI、revision、seed、来源 checkpoint、动作与观测版本、上阶段评测路径和实际使用的门槛覆盖原因。管线中的 Stage 3 启动示例也应对齐当前 `--low_level_checkpoint`、`--init_weights` 参数。 [Stage 1/2 加载顺序](../scripts/be2e/train.py#L118) · [std 缓冲](../source/badmintonlab_game/badmintonlab_game/be2e/network.py#L111) · [PPO 学习率](../source/badmintonlab_game/badmintonlab_game/be2e/ppo.py#L169) · [PhysX 保存与载入](../scripts/be2e/train_stage3.py#L180) · [代理保存与载入](../scripts/be2e/train_stage3_fast.py#L145) · [底层超调配置](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/selfplay_cfg.py#L36)

## P2 · 课程门禁和机器人能力

- **课程按用户定义单调进阶。** 每环境通过本级升一级，失败继续本级，同一策略收集全部环境数据后统一做 PPO。若保留 25% 旧级回测，回测只使用本局采样级，最高等级保持独立且回测不降级。跌倒只累加灾难性失败计数，不再触发降级；若需要按完整门槛衡量精度和速度退化，应另记诊断指标，而不是回写等级。L4 当前含单球和多拍，等级报告应给各自样本量和连续合法拍数。 [逐环境等级转移](../source/badmintonlab_game/badmintonlab_game/be2e/skill_ladder.py#L91) · [任务采样](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/be2e_hit_env.py#L1585)
- **冲刺和早到只在各自的时间窗计量。** L2/L3 当前用整回合峰速，可被喂球前移动和击后回位抬高。另存逐拍、`chase_active` 且触球前的峰速，并按实际来球距离与可用到达时间分桶。Stage 1 的 `ready_seen` 受 deadline 限制，`arrived_event` 没有该限制。早到奖金应按截止前达到稳定计量，晚到塑形如需保留则单独记账。验收用“慢追球、快回位”和“截止后才站稳”两条轨迹。 [速度累计](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/be2e_hit_env.py#L1207) · [早到事件](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/be2e_env.py#L405)
- **先验证运动能力，再改多任务奖励。** 同球复测中，`jump_v2` 远球峰速 **2.29 m/s**、合法 **16/30**，2B 精修 **1.88 m/s**、合法 **22/30**。四份权重各 **20** 个高球均未在空中触球，`jump_v4` 仍能在这批高球上平均抬升骨盆 **13.2 cm**。现在 2C 的显式截击预览最高 **1.40 m**，高球、起跳专项和空中触球奖励在当前 ladder 配置中关闭。先分别验证远球到位与制动、近身高球的空中触球与合法落地、双侧挥拍，再验证组合能力。`forehand_rate/backhand_rate` 目前是接触点左右侧比例，需结合拍面、挥拍方向和躯干姿态判断正反手。每次只改一个可控因素，保留同球的单拍和多拍对照。 [同球复测与历史失败案例](be2e_training_lessons.md#2-跑不快跳不起来总打反手时先拆开测) · [2C 配置](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/hit_cfg.py#L294)
- **把历史门槛写清楚。** 保存的 S1b `model_3200` 为 **0.541 m/s** 对 **0.58 m/s**，`passed=false`。2B 功率精修 `model_200` 的三拍 **61.72%** 对 **65%**，同样 `passed=false`。`model_2600` 的历史三拍为 **81.84%**，原报告 `passed=true`。实际差异和验收偏差的大小需在修好的固定套件上重测。保留旧 5D Checkpoint 和训练结果作为历史里程碑。 [原始评测文件索引](be2e_training_lessons.md#1-先校对评测分母和门槛)

## P2 · 保留服务器特化，按达标时间优化

- **粗训、精修按任务验收。** Stage 1 的 5 ms → 1 ms 历史迁移还改变了求解器迭代和自碰撞。Stage 2 四份权重在固定 60 球上对比 1 ms 与 2 ms，合法球数最多差 **1/60**，支持以 2 ms 做单球筛选，再用 1 ms 验收多拍、接触和高点。Stage 3 代理做热身，选择切入 PhysX 的时机看 1 ms 固定对手套件。战术频率从 5 Hz 变为 50 Hz 时，固定 `γ=.985` 对应的折扣时间常数从约 **13.2 s** 降为 **1.32 s**。做频率消融时同时核对物理时长上的折扣、GAE、rollout 和末拍超时。 [粗训与吞吐历史](be2e_training_lessons.md#5-单卡效率按采样和更新分别计时) · [代理调度](../scripts/be2e/train_stage3_fast.py#L155)
- **先把压测测对，再消除低级环境的冗余 RK4。** `profile_stage0.py` 为 `Hit2C/Hit2CFast` 构造常规 `Hit2B` 配置。当前 ladder 虽然仅给 L4 加观测噪声，缓存失效条件却用全局 `noise_m > 0`，L0–L3 飞行也每控制步重算。按训练入口选实效配置，分别记录采样、更新和仿真子步耗时，缓存优化前后用同来球比对接触和落点。RTX PRO 6000 96 GB、20 逻辑核和 200 GiB 内存配额下，32,768 环境的 ladder 样本窗口采样 **9.74 s**、PPO 更新 **0.77 s**。历史 Stage 2B 从 32,768 扩到 49,152 条并行的吞吐只增约 **3.3%**，应量达到同一盲测门槛的时间。保留已经通过数值对齐验证的 Triton、延迟 buffer 和批处理路径。 [压测入口](../scripts/be2e/profile_stage0.py#L37) · [球路缓存](../source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/be2e_hit_env.py#L514) · [吞吐与配置记录](be2e_training_lessons.md#5-单卡效率按采样和更新分别计时)
- **看板与训练改动可以独立核对。** 主仓的 `plot_curve.py` 显示设备利用率和显存用量。独立 `curve_it` 工作树有硬件小窗、响应式布局和独立刷新，已经区分物理核/逻辑线程、CPU 配额和等效使用、内存、GPU 利用率、SM 活跃、warp 占用和显存。不可采样的 GPU 指标显示未知。独立工作树 **17 项测试通过**，其中 132×41 总览验证了每排三张、优先分配曲线高度的布局。已用真实 Stage 2C 日志验证终端翻页、放大、窗口缩放，以及带高度目标和 KL 参考区间的 HTML/PNG 导出。 [主仓遥测入口](../scripts/be2e/plot_curve.py#L894)

## 官方提交验收

`be2e` 当前训练和录屏入口可运行 PyTorch 策略。仓库里的既有 `skill` 导出属于另一套观测与策略契约。Stage 4 仍需实现一份可由官方入口加载的端到端 TorchScript，覆盖输入和物理单位、历史初始化与重置、镜像坐标、6D 战术译码、截击门控、底层动作裁剪及输出。先逐帧比较 Python 与 TorchScript 的两侧动作，再在官方入口跑发球、两侧接球、多拍和回合重置，计入前处理核对 20 ms 周期。 [当前训练管线](be2e_pipeline.md) · [既有 skill 导出与部署边界](skill_pipeline.md)

## 本轮验证

- 本仓测试在服务端环境指定本工作树 `PYTHONPATH` 后 **36 通过**。`ruff check .` 通过，`ruff format --check .` 报 16 个文件有格式差异。
- 纯 Torch 或桩运行复现了 6D 历史动作维度错误、历史槽位未分配、Stage 2 首局串记录和末拍跌倒漏计、Stage 3 胜率及发球分母问题，以及移动球的超时观测和统计时间错位。续训、课程、阵营和启动参数问题按源码核实。
- 本轮验证范围为现有单元测试和上述小规模复现。修复后优先跑 6D 两种 wrapper 的晋级和续训冒烟，再重评历史权重。随后按同一 1 ms 盲测和服务器计时比较课程、奖励与并行配置。
