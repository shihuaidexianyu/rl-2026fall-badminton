# 运动先验与潜在技能空间：物理仿真人形「先练基本功、再学任务」的证据

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../LATENT-人形网球论文-羽毛球启示.md)。数据时长不是可行性的充分判据；当前项目不采用人类动作先验。

检索日期：2026-11-03。每个数字都注明出自哪篇论文、哪张表、与什么比较。「Inferences（推断）」里写的是根据引用推出的判断，不是论文原话。团队背景（Booster T1、23 自由度、50 Hz PD 关节位置目标、20 段约 52 s 参考动作、最终只交一个确定性 TorchScript 模型）只用来讨论适用性，本笔记没有调研团队项目本身。会议和期刊信息带「*」的，是按常见引用标注的，本轮没有在原页面上核实。

## 1. 各方法：先验怎样构建、需要多少数据、下游控制器输出什么，以及与从零训练或 AMP 基线的数字对比

### Takeaway（要点）

有些论文在同一任务上同时报告「从零训练」和「先验 + 高层」两种结果。这些论文里，先验带来的主要是**动作自然度、可复用性，以及难探索任务能否解出**，而不是稠密奖励简单任务上的回报：

- ASE 的 5 个下游任务中，只有 Reach 一项回报高于从零训练（0.75 vs 0.56）。另外 4 项从零训练的回报更高，但动作不自然。
- SMPLOlympics 中，PULSE 先验让从零 PPO 成功率为 0% 的高尔夫和点球分别达到 99.9% 和 76.6%。但在标枪上，PULSE 的距离只有从零 PPO 的约五分之一。

潜在技能空间类方法的数据量从 30 分钟（ASE、CALM、ControlVAE）到 23–40 小时（MoConVQ、PULSE、MaskedMimic），是团队 52 s 的约 35 倍到约 2,800 倍。真机路线基本都是两步：先在大规模重定向的人类动作上训练跟踪器，再在它之上做遥操作、模仿学习、引导扩散或微调。

### Cited Findings（引用发现）

#### 1.1 仿真角色：对抗先验与潜在技能空间

AMP 类方法的总奖励记为 $r$，是两项的加权和 $r = w^G r^G + w^S r^S$：$r^G$ 是任务奖励（任务完成得怎样）；$r^S$ 是风格奖励，即判别器给出的「像不像参考动作」分数，取值限定在 [0, 1]；$w^G$、$w^S$ 是两个无量纲权重。下表中的 $z$ 指技能潜在向量，低层策略据此输出 PD 关节目标。

| 方法（发表） | 先验怎样构建 | 数据量 | 下游控制器输出 | 关键数字（比较对象） |
|---|---|---|---|---|
| AMP（ACM TOG / SIGGRAPH 2021*）[来源](https://ar5iv.labs.arxiv.org/html/2104.02180) | 每个任务从头训练一个策略；最小二乘判别器给风格奖励；梯度惩罚系数 $w^{gp}=10$；$w^G=w^S=0.5$ | 每个数据集 13.6 s（Cartwheel，33 段）到 434.1 s（Locomotion，56 段，8 名演员）；Zombie 只有 1 段 18.3 s | 没有独立的下游层，任务策略直接输出 PD 目标 | Table 1 的归一化任务回报：Target Heading（Locomotion）0.90±0.01；Target Heading（Zombie）0.94±0.00；Strike（Walk+Punch）0.73±0.02；Obstacles（Run+Leap+Roll）0.27±0.10。每个策略训练 1–3 亿样本 |
| ASE（ACM TOG / SIGGRAPH 2022*）[来源](https://ar5iv.labs.arxiv.org/html/2205.01906) | 对抗模仿 + 互信息技能发现 + 多样性项；潜在空间为单位超球面；10% 的回合从摔倒状态开始，用来学会起身 | 187 段，约 30 分钟（日常走跑 + 剑盾格斗）；预训练超过 100 亿样本，单块 V100 约 10 天 | 每个任务训练一个高层策略，输出未归一化的 $z$，归一化后送入冻结的低层；下游奖励重用判别器，$w_G=0.9$，$w_S=0.1$ | Table 1 归一化回报（Scratch vs ASE）：Reach 0.56 vs **0.75**；Speed **0.95** vs 0.93；Steering **0.94** vs 0.90；Location **0.67** vs 0.45；Strike **0.87** vs 0.82 |
| CALM（SIGGRAPH 2023*）[来源](https://ar5iv.labs.arxiv.org/html/2305.02195) | 运动编码器把参考片段编码成 64 维超球面上的 $z$，策略和判别器都以 $z$ 为条件；低层 30 Hz，高层 6 Hz | 160 段、30 分钟以上（附录又写约 180 段）；单块 A100，50 亿步 | 高层输出 $z$；也可以由有限状态机直接下发 $z$，零样本完成 Location 与 Strike | 与 ASE 比（Table 1）：可控性用户研究 78% vs 35%；多样性 Inception score 19.8 vs 18.6；编码集中度 0.23 vs 0.68（越低越好） |
| ControlVAE（ACM TOG / SIGGRAPH Asia 2022*）[来源](https://ar5iv.labs.arxiv.org/html/2210.06063) | 基于模型的 VAE：在线学习世界模型，提供可微监督；状态条件先验 $p(z\mid s)$，$s$ 为角色状态；64 维；6 个专家的 MoE | LaFAN 中 4 段长序列（走、跑、跳、起身）镜像后约 30 分钟；单卡约 50 小时 | 高层输出 $z$；ControlVAE 参数冻结，任务策略借世界模型的梯度训练 | heading 控制「半小时」即可训好，PPO「much longer」（只有图）；换成 3.3 小时的数据集后反而收敛到更低回报，下游明显退化 |
| MoConVQ（ACM TOG，arXiv 2310.10198）[来源](https://ar5iv.labs.arxiv.org/html/2310.10198) | 残差向量量化（8 层，每层 512 个码）+ 物理解码器 + 世界模型 | 23.2 小时（LaFAN 213 分钟 + AMASS 子集） | 高层输出离散码：GPT 式文本到动作、LLM 上下文学习；转向任务用监督学习 | 没有在下游任务上与 ASE、CALM、PULSE 或从零训练对比 |
| PHC → PULSE（ICCV 2023* → ICLR 2024*）[来源](https://arxiv.org/html/2310.04582) | 先用 RL 训练 AMASS 全身跟踪器：PHC 训练集成功率 98.9%，清洗数据后的 PHC+ 达到 100%。再在线蒸馏成变分瓶颈，先验以本体感知为条件、可学习；32 维 | AMASS 清洗后 11,313 段训练，约 40 小时 | 高层输出潜在**残差**，加到先验均值上，送入冻结的解码器；探索方差固定为 0.22 | VR 控制器跟踪（Table 2）：Scratch 93.4% / 80.4 mm；PULSE 93.4% / 88.6 mm；ASE-30Hz 37.6%；CALM-30Hz 10.1%。消融：去掉可学习先验 45.6%，去掉残差式先验动作 18.1% |
| MaskedMimic（ACM TOG / SIGGRAPH Asia 2024*）[来源](https://arxiv.org/html/2409.14393) | 先用 RL 训练全约束的 Transformer 跟踪器（约 300 亿步），再用 DAgger 蒸馏成带学习先验的掩码条件 VAE（约 100 亿步）；16,384 个环境，4 块 A100，约 2 周 | AMASS（加镜像增强）+ SAMP 场景交互 + HumanML3D 文本 | 不为任务训练高层，靠掩码目标加有限状态机做 "goal engineering" | VR 跟踪 98.1%（没有针对这个任务训练），PULSE 93.4%、ASE 37.6%、CALM 10.1%。坐下任务：完整模型 96.9%，去掉残差先验 21.1%，去掉结构化掩码 0% |

- ASE 认为从零训练回报更高，是因为从零策略「用不自然的行为最大化奖励」，并称从零训练「tends to require more samples」，但学习曲线（Fig. 11）没给数字。去掉运动先验奖励后角色「prone to jittering」，这一点只在补充视频里展示 —— [ASE](https://ar5iv.labs.arxiv.org/html/2205.01906)
- AMP 论文称，AMP 和潜在空间模型都比不用运动数据的从零基线更自然，潜在空间模型（低层预训练 3 亿样本）解下游任务更快。这一比较只在 Fig. 5 中，正文没有数值 —— [AMP](https://ar5iv.labs.arxiv.org/html/2104.02180)
- PULSE 的生成式下游任务（速度、打击、到达、地形轨迹跟随）只给了曲线。正文称 PULSE「outperforms all baselines」，从零训练是「the closest」；在 VR 跟踪上，PULSE 的精度「can lag behind」从零训练 —— [PULSE](https://arxiv.org/html/2310.04582)
- CALM 训练方向精确控制时，需要「delicate tuning of the reward parameters」 —— [CALM](https://ar5iv.labs.arxiv.org/html/2305.02195)
- 较新的替代方案 SMP（arXiv 2512.03028，2025-12，Peng 是作者之一）：用预训练的运动扩散模型加 score distillation，构建与任务无关的先验，冻结后直接当奖励函数，下游训练不必再保留参考数据。作者称质量与对抗模仿相当 —— [SMP](https://arxiv.org/abs/2512.03028v2)
- NVIDIA ProtoMotions 当前 README（2026-10-28 做过大重构）主推四样：MaskedMimic；GPC 配方（离散潜在先验 + PEFT 适配器）；Metatron（G1 的生成式全身策略）；通用跟踪策略。徽章显示 IsaacLab-3.0、IsaacGym Preview 4、Newton、MuJoCo。README 已不再列出 AMP、ASE、CALM、PULSE。AMASS「40+ hours」可以在 4 块 A100 上 12 小时内训完 —— [ProtoMotions](https://github.com/NVlabs/ProtoMotions)

#### 1.2 体育任务上的直接对比

- SMPLOlympics（arXiv 2407.00187，2024）在同一批体育任务上比较四种设置：PPO 从零（只有任务奖励）；AMP（判别器与任务权重各 0.5）；PULSE（先验和解码器冻结，残差动作，策略 σ=0.3，PPO 和 AMP 为 0.05）；PULSE+AMP。每项 1000 次试验 —— [SMPLOlympics](https://arxiv.org/html/2407.00187)

| 任务（指标） | PPO 从零 | AMP | PULSE | PULSE+AMP |
|---|---|---|---|---|
| 跳远（成功率 / 平均距离 m） | 53.6% / 19.42 | 0% | 100% / 5.105 | — |
| 跳高 1.5 m（成功率 / 高度） | 100% / 4.11 | 0% | 100% / 1.98 | — |
| 跨栏（成功率 / 距离 / 用时 s） | 57.6% / 108.9 / 11.22 | 0% / 13.24 | 100% / 122.1 / 17.76 | — |
| 标枪（成功率 / 距离 m） | 100% / 44.5 | 0.31% / 2.03 | 100% / 9.63 | — |
| 网球（平均击球数 / 落点误差） | 2.76 / 1.92 | 3.95 / 5.30 | 2.48 / 3.50 | 2.62 / 3.64 |
| 乒乓球（平均击球数 / 误差） | 1.01 / 0.06 | 1.10 / 0.13 | 0.74 / 0.19 | 1.83 / 0.23 |
| 高尔夫（击中率 / 误差） | 0% | 100% / 1.43 | 99.9% / 1.29 | 99.9% / 2.18 |
| 点球（成功率 / 误差） | 0.0% | 0.0% | 76.6% / 0.25 | 27.5% / 0.27 |
| 罚球（成功率） | 91.4% | 0.0% | 85.6% | 89.8% |

  - 作者的解读：PPO 在多项任务上靠「inhuman」动作取胜，例如跳高 4.11 m、跳远 19.42 m。只有 PULSE 一系稳定解出高尔夫、点球和罚球，作者归因于潜在空间帮助了探索。PULSE 缺少破纪录级别的技能（如顶级标枪技术），因为 AMASS 里没有这类数据。PULSE 在跳高中自发出现了背越式 —— [SMPLOlympics](https://arxiv.org/html/2407.00187)
- DeepMimic（ACM TOG / SIGGRAPH 2018*）Table 4 的成功率：Strike-Spinkick 任务中，模仿 + 任务奖励 99%，只有模仿 19%，只有任务奖励 55%；Baseball Pitch-Throw 中依次为 75%、5%、93%。只用任务奖励的策略「awkward but functional」，具体是抱着球跑向目标 —— [DeepMimic](https://ar5iv.labs.arxiv.org/html/1804.02717)
- 网球（Zhang et al.，SIGGRAPH 2023）：从转播视频中提取大规模示范学网球。分层结构是「低层模仿策略 + 高层运动规划策略，后者在学到的运动嵌入里操纵角色」。视频提取的动作质量差，为此用一个「hybrid control policy」，以高层预测的修正覆盖运动嵌入中出错的部分。只用简单奖励、没有击球类型标注，就能打出多拍对打 —— [项目页](https://research.nvidia.com/labs/toronto-ai/vid2player3d/)
- HITTER（UC Berkeley，arXiv 2508.21043v2，2025-09）：Unitree G1（29 个关节），50 Hz 输出 PD 位置目标。参考动作只有 2 段（正手、反手），各 94 帧（50 Hz 下 1.88 s），击球发生在第 43 帧（0.86 s），只跟踪骨盆、躯干和手臂。规划器给出击球位置、速度和时刻。奖励为 $r=w_i r_i + w_g r_g + w_r r_r$：模仿项 $r_i$ 是稠密的；球拍位置、速度、姿态项 $r_r$ 只在击球前后的一个短窗口内生效；$r_g$ 含权重很高的稀疏项。真机上 26 个球回了 24 个（击中率 96.2%，回球率 92.3%），与人对打最长 106 拍。论文没有做「去掉人类参考」的消融 —— [HITTER](https://arxiv.org/html/2508.21043v2)

#### 1.3 真机：运动跟踪预训练路线

| 方法（版本 / 发表） | 先验（预训练）怎样构建 | 数据量 | 下游怎样学 | 关键数字 |
|---|---|---|---|---|
| ExBody（RSS 2024*）/ ExBody2（arXiv 2412.13196v2，2025-03）[来源](https://arxiv.org/html/2412.13196) | ExBody：单阶段 RL，只跟踪人类上半身动作，下半身跟踪根部速度。ExBody2：特权教师 + DAgger 学生（10 步历史）；训练时用基于速度的全局跟踪，部署时用局部关键点 | CMU 共 1,919 段；另有 50 段、250 段两个子集 | 跟踪器本身就是输出端，遥操作或动作生成器提供参考 | 仿真 Empjpe：ExBody 0.2020，OmniH2O* 0.1681，ExBody2 0.1079。真机：0.2178 / 0.1396 / 0.1074 |
| OmniH2O（arXiv 2406.08858，CoRL 2024*）[来源](https://arxiv.org/html/2406.08858) | AMASS 重定向，加「稳定」版本增强；特权教师 RL → DAgger 学生（25 步历史） | 14k 段 | 遥操作采集 OmniH2O-6 数据集（6 个任务，真机共 40 分钟）；扩散策略输出运动目标，交给跟踪器执行；GPT-4o 选择运动原语 | 去掉 DAgger 后成功率 47.11%，完整模型 94.10%。模仿学习：数据 25% → 4/10，100% → 8/10；BC 1/10，DP-DDPM 8/10 |
| HumanPlus（arXiv 2406.10454，CoRL 2024*）[来源](https://arxiv.org/html/2406.10454) | Humanoid Shadowing Transformer：在 AMASS 上用 PPO 训练，50 Hz 输出 19 维关节目标，1000 Hz PD | AMASS 40 小时、11,000 余段 | Humanoid Imitation Transformer，每个任务最多 40 条示范 | 成功率：叠衣 100%，整理物品 90%，打字 "AI" 80%，穿鞋并行走 60%（这一项其它方法均为 0%） |
| ASAP（arXiv 2502.01143v3，RSS 2025*）[来源](https://arxiv.org/html/2502.01143) | 视频 → TRAM 重建 → 用 MaskedMimic 过滤 → 重定向到 G1 → 训练相位条件跟踪策略；再在真机采数据训练 delta 动作模型，放进仿真后**微调**跟踪器 | 仿真评测用 43 段动作 | 微调后的跟踪器直接部署 | 真机 Eg-mpjpe：踢腿 61.2 → 50.2；分布外动作 LeBron "Silencer" 159 → 112。实验中损坏 2 台 G1 |
| KungfuBot / PBHC（arXiv 2506.12851v3）[来源](https://arxiv.org/html/2506.12851) | 视频（GVHMR）+ AMASS / LAFAN；物理过滤（看质心与压力中心是否稳定）；自适应跟踪因子 σ；非对称 actor-critic | 正文没给总量 | 每个策略只模仿一段动作 | Table 1 困难级 Eg-mpbpe：PBHC 290.36，OmniH2O 446.17，ExBody2 689.68（抽取工具提示表格数字可能有误） |
| BeyondMimic（arXiv 2508.08241v4，2025-11）[来源](https://arxiv.org/html/2508.08241)；[代码](https://github.com/HybridRobotics/whole_body_tracking) | 奖励是逐刚体的位置、姿态、线速度、角速度跟踪误差各取指数后求和，再减去关节限位、动作变化率、自碰撞惩罚；按失败率自适应采样片段；只做少量域随机化，不堆叠历史 | 约 2.5 小时人类动作，其中 30 段（共 15 分钟）上了真机。代码用 Isaac Lab v2.1.0、LAFAN1、Unitree G1，每次训练一段动作 | 用 VAE 把各跟踪策略的动作压缩成潜变量，训练「状态–潜变量」扩散模型；测试时用可微代价做分类器引导，完成摇杆、路径点、关键帧补全、避障 | 侧手翻：不用潜在编码 5%，用潜在扩散 95%。用户研究对 Unitree 原生控制器 70.8% vs 29.2%（N=77）。不用自适应采样时，4 段动作中有 3 段在 3 万次迭代后仍有学不会的片段 |
| GMT（arXiv 2506.14770v2，2025-09）[来源](https://arxiv.org/html/2506.14770) | 自适应采样 + 软 MoE；输入为下一帧加上约 2 s 未来帧的编码 | AMASS + LAFAN1 过滤后 8,925 段、33.12 小时；每个策略约 68 亿样本 | 通用跟踪器，可以跟踪文本到动作扩散模型的输出 | AMASS-Test 上 E_mpkpe：GMT 42.07，ExBody2 50.28，GMT 去掉 MoE 和自适应采样 44.34；LAFAN1 上 45.16 vs 52.34（后者为去掉两者） |

- ASAP 结论写误差降低「up to 52.7%」，与 Table V 对不上：从表中能算出的最大降幅约 29.6%（LeBron 动作的 Eg-mpjpe）。真机上只与 Vanilla 比较 —— [ASAP](https://arxiv.org/html/2502.01143)
- BeyondMimic 的代码库已于 2026-10-16 归档，README 指向后继项目 mjlab。README 称 LAFAN1 中任何能上真机的动作都可以「without tuning any parameters」地训练 —— [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)
- GMT 不支持起身、地面翻滚这类接触丰富的技能 —— [GMT](https://arxiv.org/html/2506.14770)

### Inferences（推断）

- 「先验 + 高层」相对从零训练的收益，要按任务类型分开看。稠密奖励、短视野的任务（速度、转向、到点、打击），从零训练的回报不输甚至更高，只是动作不自然。要多步协调才拿得到奖励的任务（高尔夫、点球、远处目标的迷宫），从零训练几乎为 0，这时先验才体现为「解得出」和「解不出」的差别。
- 先验不只是换一个潜在空间。PULSE 和 MaskedMimic 的消融都说明，关键是**状态条件先验 + 残差式的动作参数化**：去掉后，VR 跟踪从 93.4% 降到 45.6% 或 18.1%，坐下从 96.9% 降到 21.1%。只把动作空间换成潜在空间是不够的。
- 真机路线（ExBody2、OmniH2O、HumanPlus、GMT、BeyondMimic）的共同点：先验就是一个能跟踪任意参考动作的低层跟踪器，下游任务靠「生成参考动作或运动目标」完成，而不是在潜在空间里再做 RL。这条路线依赖大量可行的参考动作，或一个在线的运动生成器。
- 与「单一确定性 TorchScript」交付约束的关系：高层加冻结低层，可以在导出前合成一个模块（高层取均值输出）；教师-学生蒸馏（OmniH2O、ExBody2、OP3 足球）本来就得到一个学生网络。两条路都与交付形式兼容。
- 工具链：BeyondMimic 的跟踪代码基于 Isaac Lab v2.1.0 和 RSL-RL 脚本，ProtoMotions 当前标注 IsaacLab-3.0，都不是团队的 Isaac Lab 2.3.2，移植时要考虑版本差异。

### Gaps（缺口）

- PULSE 的生成式下游任务、ASE 的学习速度对比、AMP 与潜在空间模型的对比都只有曲线，没有可引用的样本数或回报数字。
- MoConVQ 和 ControlVAE 没有在相同任务上与 ASE、CALM、PULSE 或从零训练对比。
- 网球论文（SIGGRAPH 2023）的数据量、修正通道作用在哪些关节、定量结果，项目页上都没有（本轮没有抓取 PDF）。
- KungfuBot Table 1 和 ExBody2 Table X 的数字，抽取工具提示可能错位，引用前应对照 PDF。KungfuBot 页面带 NeurIPS 检查表，但没有明确写出会议。

## 2. 极小数据集（数十秒到几分钟）下潜在技能方法还能用吗？52 s 用 AMP 风格奖励合适吗？已知的失效模式

### Takeaway（要点）

没有找到任何用不到 1 分钟的数据训练 ASE、CALM、PULSE 这类潜在技能空间、并报告下游结果的研究。公开的最小数据量约 30 分钟（ASE 187 段、CALM 160 段、ControlVAE 约 30 分钟），PULSE 和 MaskedMimic 依赖约 40 小时的 AMASS。

AMP 风格奖励则有在几秒到几分钟数据上工作的直接证据：AMP 原文用 13.6–434.1 s，四足机器人只用 4.5 s。所以 52 s 在 AMP 已被证实可行的范围内。但 SMPLOlympics 显示，在运动型任务中判别器权重过大会压过任务奖励（跳远、跳高、跨栏全部 0%），示范也必须与任务匹配。

### Cited Findings（引用发现）

- AMP 原文的数据集都很小：Zombie 只有 1 段 18.3 s，Target Heading 回报 0.94，Target Location 0.50；Cartwheel 13.6 s，用于 Stepping Stones，回报 0.43 —— [AMP](https://ar5iv.labs.arxiv.org/html/2104.02180)
- Escontrela et al.（arXiv 2203.15103，IROS 2022*）：只用 4.5 s 的德牧动作捕捉（pace、trot、canter、原地转向），重定向到 A1，$w^s=0.65$，$w^g=0.35$。在 0.4 / 0.8 / 1.2 / 1.6 m/s 指令下，机械运输成本（COT，越低越省能）：AMP 1.07 / 0.93 / 1.02 / 1.12；手工风格奖励 1.54 / 1.37 / 1.40 / 1.41；不用风格奖励 14.03 / 8.00 / 6.05 / 5.18。三者速度跟踪相近。不用风格奖励的策略学到利用仿真器的剧烈腿部振动，无法上真机。训练 40 亿步，单块 V100 约 16 小时 —— [Escontrela 2022](https://ar5iv.labs.arxiv.org/html/2203.15103)
- HITTER 只用 2 段各 1.88 s 的参考做上半身模仿奖励（逐帧模仿，不用判别器），就在真机上完成了乒乓球对打 —— [HITTER](https://arxiv.org/html/2508.21043v2)
- 潜在技能方法的数据量：ASE 187 段约 30 分钟 —— [ASE](https://ar5iv.labs.arxiv.org/html/2205.01906)；CALM 160 段、30 分钟以上 —— [CALM](https://ar5iv.labs.arxiv.org/html/2305.02195)；ControlVAE 约 30 分钟 —— [ControlVAE](https://ar5iv.labs.arxiv.org/html/2210.06063)；MoConVQ 23.2 小时 —— [MoConVQ](https://ar5iv.labs.arxiv.org/html/2310.10198)；PULSE 约 40 小时（11,313 段） —— [PULSE](https://arxiv.org/html/2310.04582)
- ControlVAE 报告：数据从约 30 分钟增加到 3.3 小时后，收敛回报变低，下游性能明显退化，作者归因于网络容量有限 —— [ControlVAE](https://ar5iv.labs.arxiv.org/html/2210.06063)
- ExBody2：用 250 段精选子集训练的策略，在完整 CMU 测试集上 Empjpe 为 0.1148，优于用全部 1,919 段训练的 0.1291；在分布外的 ACCAD 上为 0.1421 vs 0.1780（表头有歧义，数字是近似读法） —— [ExBody2](https://arxiv.org/html/2412.13196)
- SkillMimic-V2（SIGGRAPH 2025）针对「稀疏、不连续、有噪声」的交互示范做增广，用了三个部件：Stitched Trajectory Graph（在已示范的技能之间找可行过渡）；State Transition Field（让邻近状态也有通往示范的连接）；自适应轨迹采样。项目图注展示了从一段简短示范学会持续运球 —— [SkillMimic-V2](https://arxiv.org/abs/2505.02094)
- CASSI（Li et al.，ICRA 2023）：用合作式对抗自监督方法，从未标注的混合动作数据中学出可控技能（代码库用的是 6 种步态混在一起的数据），部署在 Solo 8 四足上 —— [CASSI](https://arxiv.org/abs/2209.07899v3)；[代码](https://github.com/martius-lab/cassi/blob/main/README.md)
- 各论文自述的失效模式：
  - AMP：和其它 GAN 方法一样容易模式坍缩，数据集大而杂时只模仿其中一小部分。容易收敛到局部最优，例如前空翻变成向前挪步。只用行走数据的策略达不到更快的目标速度，只用跑步数据的策略达不到更慢的速度。梯度惩罚是「most vital component」，去掉后性能剧烈波动、出现可见伪影。回放缓冲用来防止判别器对最新一批策略数据过拟合 —— [AMP](https://ar5iv.labs.arxiv.org/html/2104.02180)
  - ASE：仍不能完整覆盖大数据集里丰富的行为（模式坍缩）。数据中没有起身动作，恢复时会出现「overly energetic spins and flips」。低层仍有 jittering 和突然抽动。要在归一化潜在空间里得到更宽的多样性，需要大的动作标准差，而这「can hamper learning」 —— [ASE](https://ar5iv.labs.arxiv.org/html/2205.01906)
  - CALM：模式坍缩「remains an open challenge」。以 idle 为条件时会出现不真实的微动作，使角色缓慢移动。分布外编码的质量没有保证 —— [CALM](https://ar5iv.labs.arxiv.org/html/2305.02195)
  - PULSE：随机生成时可能「stuck in a fallen or standing position」 —— [PULSE](https://arxiv.org/html/2310.04582)
  - SMPLOlympics：AMP 的判别器压过任务奖励。跳远时慢走而不起跳；网球中靠拉长回合拿风格奖励，落点变差。示范里含跑动和带球，反而拖累点球训练，作者明确说 AMP 的示范需要 task-specific。原始视频估计的动作直接当参考效果差，要先经 PHC 做物理修正（乒乓球平均击球 0.91 → 1.83） —— [SMPLOlympics](https://arxiv.org/html/2407.00187)
  - MoConVQ：后空翻和部分功夫动作在数据中稀疏，难学 —— [MoConVQ](https://ar5iv.labs.arxiv.org/html/2310.10198)
  - ControlVAE：「bounded by the training dataset」；稀疏技能（如朝一个方向走、身体朝另一个方向）难学；没见过的翻滚只会在地上挣扎 —— [ControlVAE](https://ar5iv.labs.arxiv.org/html/2210.06063)
- StyleLoco（arXiv 2503.15082，2025）指出，RL 专家策略与人类动作数据之间有固有的异质性。它用多个判别器，同时从教师策略和 LaFAN1 动作中提取技能（Unitree H1） —— [StyleLoco](https://arxiv.org/abs/2503.15082v1)
- SMP 用冻结的扩散式 score-matching 先验当奖励，下游训练时不必保留参考数据（作者称质量与对抗模仿相当） —— [SMP](https://arxiv.org/abs/2512.03028v2)

### Inferences（推断）

- 数据量对比：52 s ÷ 30 分钟 ≈ 1/35，52 s ÷ 40 小时 ≈ 1/2,770。用 20 段数据训练 ASE 或 CALM 式的潜在空间，得到的基本上只是「这 20 种动作及其过渡」的索引，不会出现数据里没有的弓步或快速挥拍。PULSE 和 MaskedMimic 的前提是先有一个大规模跟踪器，没有 AMASS 级别的数据（并重定向到 T1），这条路走不通。
- 52 s 比 AMP 原文的 Zombie（18.3 s）、四足（4.5 s）、HITTER（2 × 1.88 s）都多，数据量本身不是用 AMP 的障碍。风险在覆盖面和权重：羽毛球需要的爆发动作和步法组合如果不在这 20 段里，判别器会惩罚它们（参见 AMP 的速度上限、SMPLOlympics 的跳远）。可以借鉴三种做法：降低风格权重（ASE 在下游用 $w_S=0.1$）；只在部分身体或部分阶段施加风格或模仿约束（HITTER 只跟踪上半身，球拍奖励只在击球窗口生效）；给每种击球准备专门的参考。
- 数据极少时，逐帧跟踪或模仿奖励（DeepMimic、BeyondMimic、KungfuBot、HITTER）比判别器风格奖励更直接、更稳定。小数据下判别器过拟合的问题没有找到定量研究（见缺口），但 AMP 自述梯度惩罚和回放缓冲是训练稳定的关键。
- ExBody2「精选子集优于全集」和 ControlVAE「3.3 小时反而更差」都提示：对容量有限的控制器，数据是否可行、是否一致，比数据多少更重要。如果团队的 20 段本来就是 T1 上可行的参考，它们的价值高于等量的人类重定向数据。

### Gaps（缺口）

- 没有找到判别器过拟合与数据集大小（几十秒 vs 几十分钟）之间关系的定量研究。
- 没有找到 ASE、CALM、PULSE 在不到 1 分钟数据上的结果。
- SkillMimic-V2 的具体数字（成功率、泛化提升）没有抓到全文；StyleLoco 只读到摘要级内容。

## 3. 下游任务需要数据集里没有的动作（快速弓步、在特定时刻挥拍）时，论文怎样处理

### Takeaway（要点）

论文里出现了五类做法：

1. 高层在潜在空间输出残差（PULSE、MaskedMimic）。这只能在先验生成得出的范围内调整。
2. 高层同时直接修正低层（网球论文的 hybrid control）。
3. 对先验施加软的、可以逐渐撤掉的约束：OP3 足球的自适应 KL 权重最后降到 0；Liu 等用 KL 正则；SPiRL 用 KL 惩罚。
4. 直接微调低层（ASAP）。
5. 补充针对任务的示范或做数据增广（SMPLOlympics 的视频参考、SkillMimic-V2）。

至于「在特定时刻击球」，HITTER 的做法是把规划器给出的击球时刻、位置和速度作为观测，并且只在击球前后的窗口内给球拍奖励。

### Cited Findings（引用发现）

- PULSE：高层输出的潜在残差加到先验均值上，解码器冻结。作者承认这个瓶颈「lossy」，VR 跟踪会「lag behind」从零训练，有时以精度换稳定 —— [PULSE](https://arxiv.org/html/2310.04582)
- MaskedMimic：不做任务微调，把任务写成部分约束的目标。到达任务的目标若设在紧接着的几帧，成功率会下降，作者因此把目标设在更远的未来 —— [MaskedMimic](https://arxiv.org/html/2409.14393)
- 网球（SIGGRAPH 2023）：hybrid control policy 用高层预测的修正，覆盖运动嵌入中出错的部分 —— [项目页](https://research.nvidia.com/labs/toronto-ai/vid2player3d/)
- OP3 足球（Haarnoja et al.，Science Robotics 2024*）：学生策略对技能教师有一个 KL 项，权重 λ 用 SGD 调节。预测回报低于阈值时 λ → 1，相当于行为克隆教师；超过阈值后 λ → 0，变成纯 RL。也就是说，先验只在早期起约束作用 —— [OP3 soccer](https://ar5iv.labs.arxiv.org/html/2304.13653)
- Liu et al.（Science Robotics 2022*）：2v2 阶段把行为正则到各 drill 先验的混合上。作者称这种类似层级的先验不会过度约束最终行为 —— [Liu 2022](https://ar5iv.labs.arxiv.org/html/2105.12196)
- SPiRL（CoRL 2020*）：用 KL 惩罚替换 SAC 的熵奖励。作者指出，不加正则的微调会把策略推离先验、拖慢学习；行为克隆初始化在长视野任务上不容易微调 —— [SPiRL](https://ar5iv.labs.arxiv.org/html/2010.11944)
- ASAP：在加入 delta 动作模型的仿真里微调预训练跟踪器，部署时去掉 delta 模型 —— [ASAP](https://arxiv.org/html/2502.01143)
- SMPLOlympics：加入从视频估计、经 PHC 修正的乒乓球示范后，PULSE+AMP 平均击球 1.83（PULSE 0.74，示范不经 PHC 修正时 0.91）。但 PULSE 缺少 AMASS 以外的顶级技能，标枪 9.63 m，PPO 为 44.5 m —— [SMPLOlympics](https://arxiv.org/html/2407.00187)
- AMP：数据之外的行为一般不会出现，不过论文报告了少量新颖的恢复行为 —— [AMP](https://ar5iv.labs.arxiv.org/html/2104.02180)
- HITTER：规划器输出击球位置、速度、时刻和底座目标，同时作为 actor 和 critic 的观测。底座位置奖励只在击球前生效，球拍位置、速度、姿态奖励只在击球前后的短窗口内生效。击球平面固定在机器人前方 0.4 m，击球方式只有平推一种 —— [HITTER](https://arxiv.org/html/2508.21043v2)
- BeyondMimic：测试时的代价引导对粗粒度目标有效，对细粒度目标较差；预测视野只有 0.64 s，不够做长视野规划 —— [BeyondMimic](https://arxiv.org/html/2508.08241)
- Yin et al.（ACM TOG / SIGGRAPH 2021）跳高：刻意不用运动示范，只用自然姿态空间的 P-VAE 约束动作，再用贝叶斯多样性搜索探索初始状态，让「a rich variety of novel strategies」自然出现 —— [Yin 2021](https://arxiv.org/abs/2105.00371)

### Inferences（推断）

- 对数据外的动作，硬约束（冻结解码器、只输出潜在残差）在原理上生成不了先验支持集以外的动作。要么给高层一条绕开先验的通道（直接修正关节或加残差），要么用可撤掉的软约束，要么微调低层。
- 「在特定时刻挥拍」更像一个条件化问题：把击球时刻和击球点作为观测、在窗口内给稠密奖励（HITTER），比指望先验里自带这种时序更直接。
- 对手持球拍、23 自由度的 T1，一个可能的做法是：风格或模仿约束只施加在下半身步法和躯干上，持拍臂在击球窗口内由任务奖励主导。这是结合 HITTER 和 SMPLOlympics 的「判别器压过任务」现象得出的推断。

### Gaps（缺口）

- 没有找到在同一个运动任务上直接比较「冻结低层 + 潜在残差」与「解冻低层微调」的定量消融。
- 网球论文修正通道作用于哪些关节、贡献多大，没有拿到数字。

## 4. 运动先验 + 稠密任务塑形 + 摔倒终止：哪些工作组合了它们，各自贡献多大（消融）

### Takeaway（要点）

与团队设置（稀疏得分、对抗或自博弈）最接近的是两项工作：DeepMind 的仿真人形足球（Liu et al. 2022）和 OP3 真机足球（Haarnoja et al. 2024）。两者的消融都显示，先验和塑形缺一不可。只有稀疏奖励时，智能体陷入「滚向球」或「摔在球上」的局部最优，学不会起身；只有「倒地就惩罚」的塑形时，只学会站起来，然后站着不动。

DeepMind 之外：DeepMimic 显示，提前终止对高动态技能贡献最大（后空翻 0.791，去掉提前终止 0.379）；SMPLOlympics 显示课程同样关键（跳高 1.5 m 和跨栏，无课程 0%，有课程 100%）。

### Cited Findings（引用发现）

- Liu et al.，From motor control to team play in simulated humanoid football（Science Robotics 2022*） —— [Liu 2022（前半）](https://ar5iv.labs.arxiv.org/html/2105.12196)：
  - 先验：约 1 小时 45 分钟的足球动作捕捉，切成 4–8 s 的片段，逐段用 RL 训练跟踪策略，再蒸馏成 NPMP（60 维潜在「运动意图」）。
  - 中层：4 个 drill（跟随、带球、射门、踢向目标），每个训练 5×10^9 步（跟随 2.5×10^9 步），再蒸馏成 drill 先验。起身不是 drill，是在比赛中自发出现的。
  - 2v2 自博弈：比赛结束时给 +1 / −1 / 0 的稀疏奖励，加上稠密塑形（球员向球的速度、球向球门的速度）；行为正则到 drill 先验的混合上；塑形系数用 PBT 调。全程 8×10^10 步，墙钟时间约 6 周。
  - 消融（每个变体 3 个 16 人种群）—— [Liu 2022（后半）](https://ar5iv.labs.arxiv.org/html/2105.12196)：
    - 标准设置（drill 先验 + 塑形）最好。
    - 只有稀疏奖励时「very poor」：会进球，但摔倒后起不来，移动慢。作者称「movement skills still benefit from shaping rewards」。
    - 去掉 drill 先验（仍保留 NPMP 低层）时表现差、方差大：3 次中有 2 次球员在地上滚而不是跑，另 1 次靠摔在球上、用手打球来控球。
    - 额外加团队协作塑形后，球向对方球门的平均速度下降约 30%。
  - 作者认为，逐步获得并复用越来越复杂的技能，「addresses challenges related to exploration and credit assignment」。
- Haarnoja et al.，Learning agile soccer skills for a bipedal robot with deep RL（Science Robotics 2024*） —— [OP3 soccer](https://ar5iv.labs.arxiv.org/html/2304.13653)：
  - 流程：第一阶段分别训练起身技能和得分技能；第二阶段蒸馏成一个 1v1 智能体，与自己的历史快照自博弈。
  - 塑形：前进速度、触球、走向球；躯干倾角在 11.5° 以内的直立奖励；膝关节力矩峰值超过 5 Nm 部分的时间积分惩罚。
  - 终止：技能训练阶段，摔倒、出界、进入禁区等情况立即终止。第二阶段只在进球或满 50 s 时结束，但倒地或出界期间每步给固定惩罚，并屏蔽所有正奖励。
  - 消融（定性）：
    - 没有教师、只有进球/失球的稀疏奖励：陷入局部最优「滚向球，用腿把球拨进去」，学不会起身。
    - 没有教师、加「倒地惩罚」塑形：只学会起身然后站着不动，从未学会走动或进球。
    - 不做自博弈（固定对手）：略差。
    - 用全部快照做对手池：不稳定，收敛更差。
- DeepMimic Table 5 的归一化回报，三列依次为完整（RSI + ET）、去掉 RSI、去掉 ET（RSI 指参考状态初始化，ET 指提前终止）：后空翻 0.791 / 0.730 / 0.379；侧空翻 0.823 / 0.717 / 0.355；旋踢 0.848 / 0.858 / 0.358；走路 0.980 / 0.981 / 0.974。作者解释，提前终止消除了「摔倒后在地上比划动作」这类局部最优，否则早期数据会被「在地上徒劳挣扎」占满。没有 RSI 时，后空翻「never learns to perform a full mid-air flip」，而回报数字相近，掩盖了这一差别 —— [DeepMimic](https://ar5iv.labs.arxiv.org/html/1804.02717)
- SMPLOlympics Table 3（PULSE）：无课程时，跳高 1.5 m 成功率 0%，跨栏 0%（平均距离 13.65）；有课程时，两者都是 100%（跨栏距离 122.1，用时 17.76 s）。作者归因于局部极小 —— [SMPLOlympics](https://arxiv.org/html/2407.00187)
- Escontrela（四足，稠密的速度跟踪任务奖励 + AMP）：加风格奖励后，0.4 m/s 时 COT 从 14.03 降到 1.07，速度跟踪基本不变 —— [Escontrela 2022](https://ar5iv.labs.arxiv.org/html/2203.15103)
- ASE：下游重用判别器作为运动先验奖励（$w_G=0.9$，$w_S=0.1$）。预训练中 10% 的回合从摔倒状态开始，500 次测试全部恢复，平均 0.31 s，最长 4.1 s —— [ASE](https://ar5iv.labs.arxiv.org/html/2205.01906)
- BeyondMimic 的自适应采样消融：不用时，4 段动作中有 3 段在 3 万次迭代后仍有学不会的片段；较简单的动作，所需迭代从 4k 降到 2k —— [BeyondMimic](https://arxiv.org/html/2508.08241)
- AMP：梯度惩罚是最关键的组件 —— [AMP](https://ar5iv.labs.arxiv.org/html/2104.02180)
- HITTER：稠密模仿 + 窗口化的球拍奖励 + 高权重稀疏项，没有做消融 —— [HITTER](https://arxiv.org/html/2508.21043v2)

### Inferences（推断）

- 团队基线（稀疏奖励自博弈，只学会鱼跃发球，接球 0 个）与 OP3「无教师 + 稀疏 → 滚向球」、Liu「无 drill 先验 → 摔在球上用手打」是同一类现象：稀疏奖励下，策略一旦找到一个偶尔能得分的退化动作，就停在那里。
- 零动作 1.6 s 内摔倒，说明站立平衡本身就要学。如果只加「存活、不倒」类塑形，按 OP3 的消融，很可能得到「站着不动」的局部最优，所以必须同时有指向球的塑形，例如走向来球、球拍接近来球、击球窗口奖励。
- 文献给出的大致贡献排序（定性）：对高动态技能，提前终止的作用大于参考状态初始化；对稀疏的竞技任务，技能先验和塑形缺一不可，还要加课程；自博弈本身的边际贡献相对小（OP3 中固定对手只是「略差」）。

### Gaps（缺口）

- OP3 的消融数字和训练步数在补充材料里，本轮没取到。Liu 2022 正文没有「去掉 NPMP、完全从零」的变体，Fig. 8 的数值也读不出来。
- 没有找到在挥拍类运动上把「先验 × 塑形 × 终止」做成析因消融的工作。

## 5. 高维连续控制中的探索：Galton 板类比哪里贴切、哪里误导

### Takeaway（要点）

在「稀疏奖励 + 需要连续多步都碰对」这一点上，类比有严格的形式对应。设 Galton 板有 $n$ 排钉子（$n$ 是小球要连续经历的随机弹跳次数），每次向左、向右的概率各为 1/2，那么落进最右边一格必须 $n$ 次都向右，概率是 $2^{-n}$。bsuite 的 Deep Sea 是同一个数学结构：均匀随机策略每回合拿到奖励的概率是 $2^{-N}$，抖动式探索平均要 $2^N$ 个回合。此外，逐步独立的高斯噪声会被 PD 控制和机体动力学低通滤掉，也会在多个执行器之间相互抵消（gSDE、Lattice）。

但类比在三处误导：

1. 动作维度本身不是主因。有稠密的中间奖励时，从零 PPO 能解很多任务（ASE Table 1，SMPLOlympics 的标枪和跳高，DeepMimic 投球 93%）。
2. RL 每次更新都会移动「钉板」的中心。真正的瓶颈是缺少中间奖励带来的信用分配困难和欺骗性局部最优。
3. 先验的作用不只是「先学会走」。它通过时间抽象缩短了要连续碰对的步数，但同时也可能把某些格子永久封死。

### Cited Findings（引用发现）

- bsuite（Osband et al.，ICLR 2020*）的 Deep Sea：$N\times N$ 网格（$N$ 是网格边长，也是一回合的步数），智能体每步下移一行，$N$ 步后回合结束。每次向右有 $-0.01/N$ 的小代价，只有每一步都向右才得 +1。均匀随机策略每回合「has probability $2^{-N}$」拿到奖励；评分看能否「faster than the $2^N$ episodes expected by dithering」。示例结果中只有 Bootstrapped DQN 表现好，并且能随问题规模扩展 —— [bsuite](https://ar5iv.labs.arxiv.org/html/1908.03568)
- gSDE（Raffin, Kober, Stulp，CoRL 2021*）：「Sampling independently at each step leads to shaky behavior」；「In the real world, the system acts as a low pass filter」，「consecutive perturbations may cancel each other, leading to poor exploration」；方差「grows with the number of time-steps」。数字：PPO 在 Walker2D 上训练 2M 步，gSDE 1776±53，高斯噪声 1238±75；SAC 在 Hopper 上，gSDE-8 为 2646±45（连续性代价 2.4），非结构化噪声为 2434±190（3.6）。真机肌腱驱动颈部的实验中，非结构化噪声损伤肌腱，只好提前停止 —— [gSDE](https://ar5iv.labs.arxiv.org/html/2005.05719)
- Lattice（Chiappa et al.，NeurIPS 2023）：在过驱动系统（很多执行器驱动较少的关节）中，每个执行器各自独立的高斯噪声会相互抵消，或以与任务无关的方式扰动行为。Lattice 把时间相关的噪声注入策略网络的潜在层，相当于全协方差的动作噪声。PyBullet Humanoid 上，Lattice-SAC 比非结构化探索的回报高约 18%；在 MyoSuite 中能耗降低 20–60% —— [Lattice](https://arxiv.org/abs/2305.20065v1)
- Pink noise（Eberhard et al.，ICLR 2023 spotlight）：SAC、MPO 默认的白噪声常常探索不足。作者在 MPO 和 SAC 上系统比较了各种「颜色」的噪声，介于白噪声和红噪声（OU 噪声，接近布朗运动）之间的粉红噪声，在大量环境上显著优于白噪声和 OU 噪声等，建议把它作为连续控制的默认动作噪声 —— [ICLR 2023](https://iclr.cc/virtual/2023/poster/11515)
- SPiRL（Pertsch et al.，CoRL 2020*）：从离线数据学习固定长度动作序列的技能嵌入，以及状态条件的技能先验。主要结果：
  - 迷宫稀疏奖励任务中，「none of the baseline policies reaches the goal during training」。
  - 用非专家数据时，SPiRL 不到 1M 步就达到 100% 成功，对照基线 3M 步后仍未到达目标。
  - 只有单步动作先验（flat prior）时缺少时间抽象，在长视野任务上失败。
  - 有技能空间但没有先验、在技能空间里随机探索（SSP），同样「does not lead to efficient downstream learning」。
  - 积木堆叠平均 3.5 块，最佳基线 1.5 块。

  —— [SPiRL](https://ar5iv.labs.arxiv.org/html/2010.11944)
- 稠密奖励下从零训练并非不可行：ASE Table 1 中，Scratch 在 Speed（0.95）、Steering（0.94）、Strike（0.87）上都高于 ASE —— [ASE](https://ar5iv.labs.arxiv.org/html/2205.01906)；SMPLOlympics 中，从零 PPO 标枪 100% / 44.5 m，跳高 1.5 m 成功率 100%（但动作「inhuman」），而高尔夫和点球都是 0% —— [SMPLOlympics](https://arxiv.org/html/2407.00187)；DeepMimic 中只用任务奖励的投球成功率 93% —— [DeepMimic](https://ar5iv.labs.arxiv.org/html/1804.02717)
- 在潜在空间里可以用大得多的探索噪声：SMPLOlympics 中 PULSE 策略 σ=0.3，PPO 和 AMP 为 0.05 —— [SMPLOlympics](https://arxiv.org/html/2407.00187)；PULSE 的探索方差固定为 0.22 —— [PULSE](https://arxiv.org/html/2310.04582)；ASE 则指出，要在归一化潜在空间里得到更宽的多样性需要大的标准差，这会妨碍学习 —— [ASE](https://ar5iv.labs.arxiv.org/html/2205.01906)
- 先验封死的「格子」：AMP 只用行走数据时达不到更快的速度 —— [AMP](https://ar5iv.labs.arxiv.org/html/2104.02180)；PULSE 标枪 9.63 m，PPO 44.5 m，原因是 AMASS 缺少这类技能 —— [SMPLOlympics](https://arxiv.org/html/2407.00187)；MoConVQ 难学后空翻 —— [MoConVQ](https://ar5iv.labs.arxiv.org/html/2310.10198)

### Inferences（推断）

- 更精确的类比：设完成一个协调动作要在 $N$ 个相继的决策点上都碰对，每个点碰对的概率为 $p$（无量纲，$0<p<1$），纯抖动探索每回合成功的概率约为 $p^N$。$p=1/2$ 时就是 Galton 板和 Deep Sea 的 $2^{-N}$。起作用的是**连续要碰对的步数 $N$ 和每步的 $p$**，动作维度只通过 $p$ 间接起作用：独立噪声在多关节、PD 低通下相互抵消，沿「协调方向」的有效扰动变小，也就是 $p$ 变小。
- 降低难度有三条路，各对应一类技术：
  - 缩短 $N$：时间抽象，用技能或潜在动作、低频高层（SPiRL、CALM 的 6 Hz 高层、PULSE）。
  - 提高每步的 $p$：结构化或相关噪声（pink noise、gSDE、Lattice），或在先验的潜在空间里探索，让随机样本本身就是协调动作。
  - 把一次「全部碰对」的 $p^N$ 拆成多个中间奖励：塑形、课程、drill，让 RL 一步步把分布中心挪过去。这一条是 Galton 板没有的：钉板固定不动，策略分布却会随每次更新移动。
- 在 PD 关节位置控制下（团队用 50 Hz 位置目标），每步独立的高斯噪声对实际关节角的作用，更接近「围绕均值的有界抖动」，而不是无界的随机游走。gSDE 只给了「低通、相互抵消」的定性陈述，没有见到针对 PD 位置控制的定量分析。
- 团队基线学出鱼跃发球，说明问题不是「从来没碰到奖励」，而是碰到一个廉价的欺骗性最优后就停滞了。这与 OP3、Liu 2022 消融中的现象一致，属于信用分配和局部最优问题，而不是单纯的探索覆盖问题。

### Gaps（缺口）

- 没有找到针对 PD 位置控制的人形、定量研究高斯动作噪声在关节空间里扩散半径的理论或实验。
- Pink noise 只读到摘要级信息，没有各环境的具体数字。

## 6. 发育机器人学与神经科学论据（简述）

### Takeaway（要点）

为分阶段学习辩护时，常被引用的论据有两类：运动控制的层级结构（Merel 等 2019），以及可复用的低层运动原语或中枢模式发生器（CPG）。但发育心理学的数据同时提醒两点：婴儿学走路的练习量极大，而且跌倒频繁；早期姿势中学到的东西，不一定迁移到后来的姿势。

### Cited Findings（引用发现）

- Merel、Botvinick、Wayne，Hierarchical motor control in mammals and machines（Nature Communications 2019）：回顾运动神经科学的主流框架最优反馈控制，综合 AI 运动控制研究中的层级设计原则，把它们与神经系统中的层级联系起来，主张回到层级式的运动控制模型 —— [Merel 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6889345/)
- Ijspeert，Central pattern generators for locomotion control in animals and robots: A review（Neural Networks 2008）：综述动物与机器人运动中的中枢模式发生器（本轮没有抓取全文） —— [Ijspeert 2008](https://doi.org/10.1016/j.neunet.2008.03.014)
- Liu 2022 的足球论文明确以「逐步获得并复用越来越复杂的技能」来应对探索和信用分配 —— [Liu 2022](https://ar5iv.labs.arxiv.org/html/2105.12196)
- Adolph et al.（Psychological Science 2012）：12–19 个月大的婴儿，每小时平均走 2,368 步、跌倒 17 次（数字来自检索结果引用的摘要） —— [Adolph 2012](https://journals.sagepub.com/doi/10.1177/0956797612446346)
- Adolph 的系列研究（1997 年斜坡纵向研究、2000 年缝隙研究）报告学习有姿势特异性：从爬过渡到走时没有迁移，刚学会走的婴儿在斜坡前重新犯错；擅长坐姿的婴儿会避开危险缝隙，换成爬姿时却会掉进去。这一条根据检索摘要转述，没有逐字核对原文 —— [Adolph 2000](https://psychology.ecu.edu/wp-content/pv-uploads/sites/216/2019/03/Adolph-2000.pdf)；[Adolph 综述（PMC）](https://pmc.ncbi.nlm.nih.gov/articles/2658759)

### Inferences（推断）

- 「爬 → 走 → 运动」的类比支持分阶段学习，但发育数据说明：每个阶段本身都要海量练习和大量跌倒（相当于大量环境交互，加上稠密的感觉反馈），而且阶段之间的迁移有限。把「学任务」看成廉价的微调，与这些数据不符。

### Gaps（缺口）

- 没有查到人形 RL 论文对 CPG 或发育式课程做严格消融，只有引用层面的论证。

## 7. 综合评估团队假设：「大连续动作空间 + 稀疏奖励下随机探索几乎到不了复杂协调行为，所以先学基本运动能力，之后任务只是微调或领域内泛化」

### Takeaway（要点）

假设分四部分来看：

- 前半段「稀疏奖励下随机探索几乎到不了复杂协调行为」有强证据支持。
- 把原因归于「动作空间大」只对了一半。更本质的是要连续碰对的步数，以及缺少中间奖励。
- 「先有基本运动能力」在动作自然性和避开退化局部最优两方面有证据支持。但有效的「基本能力」往往要包含与任务相关的 drill，不只是通用的走和站。
- 「之后只是微调」被多项证据否定。即使有先验，仍然需要塑形、课程、可撤掉的先验约束，以及大量交互。

### Cited Findings（引用发现）

- 支持「随机探索到不了」：Deep Sea 的成功概率是 $2^{-N}$ —— [bsuite](https://ar5iv.labs.arxiv.org/html/1908.03568)；SMPLOlympics 中从零 PPO 高尔夫、点球均为 0%，PULSE 为 99.9% 和 76.6% —— [SMPLOlympics](https://arxiv.org/html/2407.00187)；SPiRL 的迷宫中，所有基线在训练期间都没到达过目标 —— [SPiRL](https://ar5iv.labs.arxiv.org/html/2010.11944)；OP3 没有教师、只有稀疏奖励时，只学会滚向球 —— [OP3 soccer](https://ar5iv.labs.arxiv.org/html/2304.13653)
- 修正「维度是主因」：从零 PPO 在稠密任务上的回报与先验相当甚至更高（ASE Table 1） —— [ASE](https://ar5iv.labs.arxiv.org/html/2205.01906)。独立噪声的问题在于低通和相互抵消，相关噪声可以缓解 —— [gSDE](https://ar5iv.labs.arxiv.org/html/2005.05719)；[Lattice](https://arxiv.org/abs/2305.20065v1)；[Pink noise](https://iclr.cc/virtual/2023/poster/11515)
- 支持「先有基本运动能力」：OP3 没有教师时，要么滚地，要么只会站 —— [OP3 soccer](https://ar5iv.labs.arxiv.org/html/2304.13653)；Liu 2022 去掉 drill 先验时，球员滚地或摔在球上 —— [Liu 2022](https://ar5iv.labs.arxiv.org/html/2105.12196)；四足不用风格奖励时 COT 为 14.03，用 AMP 时为 1.07 —— [Escontrela 2022](https://ar5iv.labs.arxiv.org/html/2203.15103)
- 否定「之后只是微调」：
  - Liu 2022 即使有 NPMP 和 drill 先验，只用稀疏奖励仍然「very poor」，全程用了 8×10^10 步 —— [Liu 2022](https://ar5iv.labs.arxiv.org/html/2105.12196)
  - SMPLOlympics 有 PULSE 先验但没有课程时，跳高 1.5 m 和跨栏都是 0% —— [SMPLOlympics](https://arxiv.org/html/2407.00187)
  - OP3 的先验约束要在性能超过阈值后衰减到 0 —— [OP3 soccer](https://ar5iv.labs.arxiv.org/html/2304.13653)
  - PULSE 缺少数据外的顶级技能（标枪） —— [SMPLOlympics](https://arxiv.org/html/2407.00187)
  - ASE 承认自己的下游任务「still relatively simple」 —— [ASE](https://ar5iv.labs.arxiv.org/html/2205.01906)
- 挥拍运动上，先验不一定带来更多击球：SMPLOlympics 网球中 PULSE 平均击球 2.48，低于从零 PPO 的 2.76；乒乓球中只有加了任务专用视频示范的 PULSE+AMP（1.83）超过 PPO（1.01） —— [SMPLOlympics](https://arxiv.org/html/2407.00187)
- 一条在小数据下可行的任务化路线：HITTER 只用两段 1.88 s 的参考，加上规划器给出的击球时刻、位置、速度，以及窗口化的稠密奖励，真机击中率达到 96.2% —— [HITTER](https://arxiv.org/html/2508.21043v2)

### Inferences（推断）

- 建议把假设中的「之后只是微调」换成下面四步（与 Liu 2022、OP3 的流程一致）：
  1. 用参考动作学基本能力：站立、步法、挥拍。方法是模仿或跟踪，加摔倒终止和参考状态初始化。
  2. 用分解的 drill 学任务原子，配合稠密塑形和课程。drill 包括：移动到来球落点；在给定时刻把拍面送到给定位置；击球后回中。
  3. 在稀疏的胜负奖励下自博弈。
  4. 全程用可撤掉的先验正则（OP3 式的 λ），既避免遗忘，也避免被先验锁死。
- 团队只有 52 s、20 段数据。用它来学基本功，ASE 或 PULSE 式的通用潜在先验不是性价比最高的选择。更匹配数据量的是两种做法：一是跟踪式先验（逐段模仿、自适应采样，即 BeyondMimic、KungfuBot 的做法）；二是 AMP 风格奖励，但要降低权重，并限制作用的身体部位或阶段。课程已提供 AMP 代码，后者的工程成本最低。
- 算力参考：ASE 预训练超过 100 亿样本，单块 V100 约 10 天；Escontrela 40 亿步，单块 V100 约 16 小时；GMT 每个策略约 68 亿样本；Liu 2022 全程 8×10^10 步。一块 96 GB GPU 用一个月，足够做 ASE 级别的预训练，再加若干下游阶段，但达不到 Liu 2022 的规模。硬件不同，这些数字不能直接换算。

### Gaps（缺口）

- 没有找到羽毛球人形（或任何挥拍类人形）上「先验 vs 从零」的同任务定量对比。最接近的仿真证据是 SMPLOlympics 的网球和乒乓球，在那里先验并没有带来更多击球。
- 没有找到在人形上直接测出「从零 vs 先验」样本效率倍数的论文数字，多数只有曲线或定性描述。
- 羽毛球专项工作（如腿式机械臂羽毛球）不在本笔记范围内，应由负责相关部分的研究者补充。
