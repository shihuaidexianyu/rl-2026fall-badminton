# 分层 / 模块化强化学习做全身控制：怎么实现、证据怎么说、怎样保证提交物合规（无状态、全神经网络）

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../分层羽毛球方案文献核查.md)。旧无状态/规则限制与 dt 补偿需按当前 08 决策记录及代码调用链重读；命令提供者已有实现。

**读法说明（不是独立章节，只是图例）。**
- 设计方案里的模块：M4 = 目标条件的全身底层控制器（输入"目标"，输出 23 个关节目标）；M2 = 战术高层（每 100–200 ms 输出击球点、击球时刻、球路类型、落点）；M3 = 技能调度（目标保持、事件触发重规划）。LL = 底层（low level），HL = 高层（high level）。
- 术语：**option（选项）** 指"一段持续多步的子策略 + 何时结束的规则"；**SMDP（半马尔可夫决策过程）** 指每次决策会持续可变步数的决策过程；**DAgger** 指"学生自己跑、老师给它访问到的状态打标签、反复聚合数据"的模仿学习；**KL 惩罚** 指在 RL 损失里加一项"新策略与参考策略的分布差异"。
- 核实程度标记：【本次核实】= 本次会话打开过原文页面、arXiv 摘要页或代码；【共享 bib】= 已在 `/home/hw/badminton-research/references.bib` 里、由其他调研者核过；【未核】= 来自记忆，本次没有打开原文，书目信息和具体数字都需复核。
- 涉及"需要人体动作数据"的方法一律标 **[需 mocap，排除]**；涉及"部署时需要运行时状态"的标 **[需运行时状态]**。

---

## 问题 1：不用人体动作数据的目标条件全身底层控制器（M4）——目标怎么参数化、预训练时目标怎么采样

### Takeaway
不用 mocap、靠"程序化随机采样指令 + 跟踪奖励"训练目标条件全身控制器，已有充分证据（ULC、HugWBC、Deep Whole-Body Control、Walk These Ways、ANYmal 技能库）；和我们最接近的是 Liu 等 2025 的人形羽毛球：单一策略以"下两个击球时刻 + 下一个拦截点位置 + 拍面朝向 + 剩余目标数"为条件，目标从 ~20 万条仿真球轨迹里取，三阶段训练（步法 → 挥拍 → 精修），实机回球 42/46（91.3%），完全没用动作先验。"带剩余时间的位置目标"有消融证据（ANYmal parkour 去掉时间输出后成功率下降 3.5–6.9 个百分点）。HOVER 式"多模式指令掩码"本身与数据来源无关，但 HOVER / OmniH2O / ExBody / ExBody2 / HumanPlus / HITTER 都依赖人体动作数据，不能照搬。

### Cited Findings

**(a) 与羽毛球 / 击球最接近的无 mocap 证据**
- Liu 等（2025，人形羽毛球，Unitree G1 类 21 关节）：单一全身策略，无层级；三阶段：S1 步法——到达目标区域，水平距离 d≤0.3 m 给满分，奖励 `exp(−4·max(d−0.3,0))`，约 1k 轮收敛；S2 挥拍——只在预定击球时刻给稀疏击球奖励，每回合 6 次，位置/姿态容差按课程收紧（σp 2.0→0.1，σr 8.0→1.0，σv 固定 3.0），约 20k 轮收敛；S3 精修——去掉接近目标奖励和大部分步态塑形项，打开域随机化和观测噪声，挥拍奖励再提 3–5%，能耗/力矩降约 20% — [arXiv:2511.11218 HTML v2](https://arxiv.org/html/2511.11218v2)【本次核实】
- 同上：每回合的目标元组（击球时刻、拦截位置、拍面朝向）取自预先生成的球轨迹库；正文引言说约 2 万条，附录 VII-C 说从 200 万条中选出 196,940 条，两处不一致、论文未说明 — [arXiv:2511.11218](https://arxiv.org/html/2511.11218v2)【本次核实】
- 同上：Actor 观测含 87 维基础观测 + 5 帧和 20 帧的关节位置/速度/动作历史（共 1470 维），以及"下两个击球时刻、下一个目标位置和朝向、剩余目标数"；Critic 98 维含无噪声特权状态和拍速；动作 21 维关节位置目标×0.25，策略 50 Hz、PD 500 Hz；**不用任何动作先验或专家示范**；"无预测"变体只给当前和前 5 帧球位置，critic 仍有特权击球目标，仅在仿真中评估、性能"略降" — [arXiv:2511.11218](https://arxiv.org/html/2511.11218v2)【本次核实】
- 同上消融：跳过 S1 训练发散；S1 直接到 S3 不能稳定收敛；只做 S1–S2 可部署但会停滞。成功判据：位置误差 <0.10 m 且朝向误差 <0.2 rad。实机 46 次发球回了 42 次（91.3%），拦截区 98 cm×50 cm、高度 1.4–1.7 m，出球速度最高 19.1 m/s；训练 12.4 h（单张 RTX 4090，4096 个并行环境）；仿真里两机对打最好连续 21 拍 — [arXiv:2511.11218](https://arxiv.org/html/2511.11218v2)【本次核实】
- Ma 等（2025，Science Robotics，ANYmal + 机械臂打羽毛球）：一个 RL 策略控制全身，含基于真实相机数据的感知噪声模型、球轨迹预测器、约束 RL 和系统辨识；项目页称方法也迁移到 Unitree G1 — [arXiv:2505.22974](https://arxiv.org/abs/2505.22974)；[项目页](https://sites.google.com/view/legged-racket-sport/home)【本次核实：仅摘要级】

**(b) "位置 + 剩余时间"类指令的证据**
- ANYmal parkour：5 个运动技能（走、跳、下爬、上爬、蹲伏）分别训练，指令是"在给定时间内到达目标位置，末了对准朝向"，位置和朝向奖励只在最后 1 秒（t*<1）给；技能 50 Hz — [arXiv:2306.14874 HTML](https://arxiv.org/html/2306.14874v1)【本次核实】
- 同上消融（导航成功率，地形 A/B/C）：完整 98.2/96.3/97.6%；去掉"时间"输出 94.7/89.4/91.6%；去掉"朝向"输出 89.5/88.1/94.6%；两者都去 81.1/71.9/94.0% — [arXiv:2306.14874](https://arxiv.org/html/2306.14874v1)【本次核实】
- Isaac Lab 自带的分层导航示例用 `UniformPose2dCommand`（x、y ∈[−3,3] m，朝向 ∈[−π,π]），每 8 s 重采样一次，回合长度等于重采样周期 — 服务器上 `.venv/.../isaaclab_tasks/manager_based/navigation/config/anymal_c/navigation_env_cfg.py`【本次核实：读了代码】

**(c) 无 mocap 的通用全身指令空间**
- ULC（2025）：单一策略同时跟踪根速度、根高度、躯干姿态和双臂关节位置；指令范围：vx −0.45~0.55 m/s、vy ±0.45 m/s、ωz ±1.2 rad/s、根高 0.3~0.75 m、躯干偏航 ±2.62、横滚 ±0.52、俯仰 −0.52~1.57 rad、手臂到关节极限 — [arXiv:2507.06905 HTML v2](https://arxiv.org/html/2507.06905v2)【本次核实】
- ULC 的采样技巧：指令程序化随机采样（不用 mocap）；上肢目标在相邻采样点间用五次多项式 `s(t)=10t³−15t⁴+6t⁵` 在 1.0 s 内插值；"随机延迟释放"——每个关节以 p=0.5 的伯努利掩码把增量暂存后再放出；手腕负载 0–2 kg、本体质量 ±5 kg 随机化 — [arXiv:2507.06905](https://arxiv.org/html/2507.06905v2)【本次核实】
- ULC 的课程（"按顺序习得技能"）：T1 速度 → T2 高度 → T3 躯干和手臂，每个课程参数在门槛通过时每 1000 步升 0.05（高度门槛：高度奖励 0.85、速度 0.8、髋 0.2；上身门槛：手臂与躯干奖励 0.8 且前面技能已掌握）；去掉顺序习得后躯干俯仰、横滚误差约翻倍；整个指令空间内手臂误差 0.04，对比 HOMIE/FALCON/AMO/R2S2 等解耦基线 0.10–0.15 — [arXiv:2507.06905](https://arxiv.org/html/2507.06905v2)【本次核实】
- ULC 作者认为 mocap"可能有噪声、运动学上不可行、有偏"，同时承认简化的腿部指令无法产生 mocap 方法那样复杂的腿部动作 — [arXiv:2507.06905](https://arxiv.org/html/2507.06905v2)【本次核实】
- HugWBC（RSS 2025）：通用行走指令空间，含步频、抬脚高度等步态参数和身高、腰转、躯干俯仰等姿态参数，可接受外部上身控制器实时介入；一个策略覆盖 4 种步态中的 3 种（跳跃单列）、跟踪 8 种指令 — [arXiv:2502.03206](https://www.arxiv.org/abs/2502.03206)；[RSS 论文集](https://roboticsproceedings.org/rss21/p067.html)【本次核实：仅摘要级】
- Deep Whole-Body Control（Fu、Cheng、Pathak，CoRL 2022）：足式机械臂单一策略同时跟末端执行器指令和行走速度指令；"优势混合（advantage mixing）"——手臂动作的策略梯度主要用操作优势、按比例混入行走优势，腿反之；去掉它时策略陷入只跟末端指令、不动腿的局部最优 — [arXiv:2210.10044](https://arxiv.org/abs/2210.10044)【本次核实：摘要和检索摘要级】
- Haarnoja 等（足球 OP3）的起身老师**不用 mocap**：从原厂脚本起身轨迹中取 3 个关键姿态，在其间插值作为目标姿态，约每 1.5 s 重采样，actor 与 critic 都以目标关节角和目标重力方向为条件 — [arXiv:2304.13653 HTML v2](https://arxiv.org/html/2304.13653v2)【本次核实】
- Walk These Ways（Margolis & Agrawal，CoRL 2022）：以步态参数（步频、相位、抬脚高度、身高等）为指令的"行为多样性"策略，无 mocap — [arXiv:2212.03238](https://arxiv.org/abs/2212.03238)【共享 bib；具体指令清单未核】

**(d) HOVER 的掩码机制（机制可借鉴，但 HOVER 本身需 mocap）**
- HOVER 的 oracle（老师）在 AMASS 人体动作库上训练，经 SMPL 拟合重定向和"sim-to-data"可行性过滤；**[需 mocap，排除]** — [arXiv:2410.21229 HTML v2](https://arxiv.org/html/2410.21229v2)【本次核实】
- 掩码：上下身分别选模式（关键点位置跟踪 / 关节角跟踪 / 根跟踪：速度、高度、roll/pitch/yaw），再加"稀疏掩码"丢掉单个指令元素；每个掩码位按 Bernoulli(0.5) 采样，**回合开始采一次、整回合保持不变**；声称 19 自由度机器人上有 15 种以上有用模式 — [arXiv:2410.21229](https://arxiv.org/html/2410.21229v2)【本次核实】

**(e) 需要人体动作数据、对我们排除的工作**
- HOVER **[需 mocap]**（见上）；OmniH2O（He 等 2024，arXiv:2406.08858）**[需 mocap]** — [arXiv:2406.08858](https://arxiv.org/abs/2406.08858)【共享 bib；"需 mocap"来自记忆：基于 AMASS 重定向】
- HITTER（人形乒乓，Su 等 2025）：模型规划器预测球轨迹和拍目标 + RL 全身控制器；**训练中加入人体动作参考**让动作自然 **[需 mocap]**；对人连续 106 拍 — [arXiv:2508.21043](https://arxiv.org/abs/2508.21043v2)【本次核实：摘要级】
- "Learning Human-Like Badminton Skills for Humanoid Robots"（Chen 等 2026）：用对抗动作先验（AMP）的"模仿→交互"渐进框架 **[需 mocap]** — [arXiv:2602.08370](https://arxiv.org/abs/2602.08370)【共享 bib；方法描述来自检索摘要】
- "Humanoid Badminton: Learning Dynamic Racket Skills from Limited Human Motion Data"（Cui 等，CoRL 2026）**[需少量人体动作数据]** — [arXiv:2609.31840](https://arxiv.org/abs/2609.31840)【共享 bib；内容未读】
- ExBody（Cheng 等 RSS 2024，arXiv:2402.16796）、ExBody2（Ji 等 2024，arXiv:2412.13196）、HumanPlus（Fu 等 CoRL 2024，arXiv:2406.10454）、Merel 等的 NPMP（ICLR 2019，arXiv:1811.11711）、Liu 等"From motor control to team play in simulated humanoid football"（Science Robotics 2022，arXiv:2105.12196）均以人体动作数据训练底层 **[需 mocap]**【未核：ID 与"需 mocap"均来自记忆】

### Inferences
- **M4 的目标向量**可以直接按 Liu 2025 + Hoeller 2024 组合：{相对底座目标位置(2)、到达时朝向(1)、剩余时间 / 距击球时刻(1)、相对击球点(3)、拍面朝向(2–3)、可选拍速(1–3)、剩余目标数或"本拍是否需要击球"(1)}，外加 HOVER 式掩码位，让 M2 可以只给部分分量（例如纯步法回位时屏蔽拍面项）。没有找到"无 mocap + 多模式掩码"的人形公开工作，掩码这一点属于有依据的推断，需要自己做消融。
- **目标采样**：主分布取自仿真球轨迹库（像 Liu 那样按真实来球物理生成，保证目标在可击球范围内），再混入一部分程序化均匀采样扩大覆盖（像 ULC），中间目标用五次多项式插值；掩码在每次目标重采样时采（HOVER 是每回合一次，我们若要 M2 中途改模式，应在目标重采样时重抽）。
- **奖励时机**："只在预定时刻 / 最后 1 秒给到达或击球奖励"在两篇工作里都有效（Liu S2 的稀疏击球奖励、Hoeller 的末秒奖励），这正是"剩余时间"指令有意义的前提：只有奖励与时间挂钩，网络才学得会"按时到"，而不是"尽快到"。
- **训练顺序证据**：Liu 的消融说明"先步法后挥拍"是必要的（跳过 S1 发散），ULC 说明按门槛顺序加技能比一次全开好。两者都不是 KL 或回放式防遗忘，而是"从上一阶段权重继续 + 改奖励"。
- **M4 的支撑集约束 M2**：M2 输出的目标若落在 M4 训练分布外，M4 行为不可预测。M2 的输出层应映射到 M4 训练时采样的范围（例如 tanh 后线性缩放到同一区间），这是推断，未见专门论文。

### Gaps
- 没找到不依赖 mocap、又用 HOVER 式多模式掩码的人形控制器；HugWBC 的全文细节（指令范围、上身介入如何训练）本次没读到。
- Rudin 等 2022（IROS，"Advanced Skills by Learning Locomotion and Local Navigation End-to-End"，arXiv:2209.12827，用"目标位置 + 剩余时间"指令）本次没有打开核对【未核】。
- 共享 bib 中有 Dugar 等 2025 "No More Marching: Learning Humanoid Locomotion for Short-Range SE(2) Targets"（arXiv:2508.14098），与 M4 的步法目标直接相关，但本次没读内容。
- Liu 2025 的轨迹库规模前后矛盾（2 万 vs 19.7 万），未能确认哪个是真实值。

### 本节文献（BibTeX 信息）
- Liu, Chenhao; Jiang, Leyun; Wang, Yibo; Yao, Kairan; Fu, Jinchen; Ren, Xiaoyu. 2025. *Humanoid Whole-Body Badminton via Multi-Stage Reinforcement Learning*. arXiv:2511.11218 (v2, 2025-12-09)，未列会议。https://arxiv.org/abs/2511.11218【本次核实】
- Ma, Yuntao; Cramariuc, Andrei; Farshidian, Farbod; Hutter, Marco. 2025. *Learning Coordinated Badminton Skills for Legged Manipulators*. Science Robotics 10(102): eadu3922. DOI 10.1126/scirobotics.adu3922. arXiv:2505.22974.【本次核实】
- Hoeller, David; Rudin, Nikita; Sako, Dhionis; Hutter, Marco. 2024. *ANYmal Parkour: Learning Agile Navigation for Quadrupedal Robots*. Science Robotics 9(88): eadi7566. DOI 10.1126/scirobotics.adi7566. arXiv:2306.14874.【共享 bib + 本次核实】
- Sun, Wandong; Feng, Luying; Liu, Yang; Cao, Baoshi; Jin, Yaochu; Xie, Zongwu. 2025. *ULC: A Unified and Fine-Grained Controller for Humanoid Loco-Manipulation*. arXiv:2507.06905（v2 2026-03-02）.【本次核实；作者单位：前四位与 Xie 在哈工大，Jin 在西湖大学】
- Xue, Yufei 等. 2025. *HugWBC: A Unified and General Humanoid Whole-Body Controller for Versatile Locomotion*. RSS 2025. arXiv:2502.03206. https://roboticsproceedings.org/rss21/p067.html【标题与会议本次核实；作者全名单未核】
- Fu, Zipeng; Cheng, Xuxin; Pathak, Deepak. 2022. *Deep Whole-Body Control: Learning a Unified Policy for Manipulation and Locomotion*. CoRL 2022, PMLR 205. arXiv:2210.10044.【本次核实】
- Margolis, Gabriel B.; Agrawal, Pulkit. 2022. *Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior*. CoRL 2022. arXiv:2212.03238.【共享 bib】
- He, Tairan 等（12 位作者，NVIDIA/CMU/UC Berkeley/UT Austin/UCSD）. 2025. *HOVER: Versatile Neural Whole-Body Controller for Humanoid Robots*. ICRA 2025. arXiv:2410.21229.【本次核实；完整作者名单未抄录】
- He, Tairan; Luo, Zhengyi; He, Xialin; Xiao, Wenli; Zhang, Chong; Zhang, Weinan; Kitani, Kris; Liu, Changliu; Shi, Guanya. 2024. *OmniH2O: Universal and Dexterous Human-to-Humanoid Whole-Body Teleoperation and Learning*. arXiv:2406.08858（CoRL 2024【未核】）.【共享 bib】
- Su, Zhi 等（8 位作者）. 2025. *HITTER: A HumanoId Table TEnnis Robot via Hierarchical Planning and Learning*. arXiv:2508.21043.【本次核实：标题/ID】
- Chen, Yeke 等（15 位作者）. 2026. *Learning Human-Like Badminton Skills for Humanoid Robots*. arXiv:2602.08370.【共享 bib】
- Cui, Jingzhi 等（12 位作者）. 2026. *Humanoid Badminton: Learning Dynamic Racket Skills from Limited Human Motion Data*. CoRL 2026. arXiv:2609.31840.【共享 bib】
- Cheng, Xuxin 等. 2024. *Expressive Whole-Body Control for Humanoid Robots*. RSS 2024. arXiv:2402.16796.【未核】
- Ji, Mazeyu 等. 2024. *ExBody2: Advanced Expressive Humanoid Whole-Body Control*. arXiv:2412.13196.【未核】
- Fu, Zipeng; Zhao, Qingqing; Wu, Qi; Wetzstein, Gordon; Finn, Chelsea. 2024. *HumanPlus: Humanoid Shadowing and Imitation from Humans*. CoRL 2024. arXiv:2406.10454.【未核】
- Rudin, Nikita; Hoeller, David; Bjelonic, Marko; Hutter, Marco. 2022. *Advanced Skills by Learning Locomotion and Local Navigation End-to-End*. IROS 2022. arXiv:2209.12827.【未核】
- Dugar, Pranay; Gadde, Mohitvishnu S.; Siekmann, Jonah; Godse, Yesh; Shrestha, Aayam; Fern, Alan. 2025. *No More Marching: Learning Humanoid Locomotion for Short-Range SE(2) Targets*. arXiv:2508.14098.【共享 bib】

---

## 问题 2：冻结底层之上的高层策略（M2）——动作空间、决策频率、SMDP 折扣（γ_H = γ_L^K 对不对）、RSL-RL 式 PPO 怎么处理变长选项、信用分配、足式/人形实例

### Takeaway
γ_H = γ_L^K **只在两个条件同时成立时**才精确：每个高层决策恰好持续 K 个底层步，且高层奖励是选项内的**折扣**累计 Σγ_L^i r_{t+i}；Isaac Lab 自带的分层模板（高层 5 Hz、冻结底层 50 Hz）每个高层步只在末尾算一次奖励，不是累加，稀疏事件必须由环境锁存；RSL-RL 3.1.2 的 `compute_returns` 只接受标量 γ，事件触发的变长决策需要改成逐条转移的折扣 γ_L^τ。实证上，"显式目标向量 + 离散技能选择、5 Hz 高层 / 50 Hz 底层、底层冻结、PPO"是有成功先例的标准做法（ANYmal parkour 98% 成功率，HierKick 实机 80%）；DeepMind 乒乓的高层**每来一个球只决策一次**，且发现挥拍中途换技能会把手臂推出训练分布——这直接支持"事件触发、不中途重规划"。

### Cited Findings

**(a) 理论：选项 / SMDP 的折扣**
- 选项框架：一个选项持续 k 步后，SMDP 的贝尔曼方程为 Q(s,o)=E[r_t+γr_{t+1}+…+γ^{k−1}r_{t+k−1} + γ^k V(s_{t+k})]，即折扣按实际持续步数取 γ^k、选项内奖励按步折扣累计 — Sutton, Precup & Singh 1999 — [DOI 10.1016/S0004-3702(99)00052-1](https://doi.org/10.1016/S0004-3702(99)00052-1)【未核：公式为教科书内容，本次未打开原文】
- Nachum 等 2019 的对照实验：分层 RL 在行走、导航、操作任务上的收益**主要来自时间上延展的探索**，而不是"更容易学"或结构本身；据此设计的非分层探索方法与分层方法竞争力相当 — [arXiv:1909.10618](https://arxiv.org/abs/1909.10618v1)【本次核实：摘要级】

**(b) 现成实现：Isaac Lab 的分层导航模板 与 RSL-RL 的回报计算**
- Isaac Lab 2.3.2 的 `Isaac-Navigation-Flat-Anymal-C`：底层是预训练好的 TorchScript 行走策略，作为一个"动作项" `PreTrainedPolicyActionCfg(policy_path=…, low_level_decimation=4, …)` 挂在环境里，冻结不训练；高层环境 `decimation = 底层 decimation × 10`，即底层 50 Hz、高层 5 Hz（0.2 s）；高层观测只有底座线速度、重力投影和位姿指令；高层动作直接作为底层观测里的速度指令；奖励：终止 −400、位置跟踪 tanh（std 2.0 与 0.2 各 0.5 权重）、朝向误差 −0.2 — 服务器 `.venv/lib/python3.11/site-packages/isaaclab/source/isaaclab_tasks/isaaclab_tasks/manager_based/navigation/config/anymal_c/navigation_env_cfg.py`【本次核实：读了代码】
- 同一模板的 `pre_trained_policy_action.py` 用一个 `_counter` 计数，每 `low_level_decimation` 个物理步调一次底层策略，中间保持上次的底层动作 — 服务器同目录 `navigation/mdp/pre_trained_policy_action.py` 第 69、95–101 行【本次核实】
- `ManagerBasedRLEnv.step`：先循环 `decimation` 次物理步（第 182 行），循环结束后才算一次终止和奖励 `reward_manager.compute(dt=self.step_dt)`（第 204、208 行）——即高层每步的奖励是步末快照 × step_dt，不是对内部各底层步的累加 — 服务器 `isaaclab/envs/manager_based_rl_env.py`【本次核实】
- RSL-RL 3.1.2 的 `RolloutStorage.compute_returns(last_values, gamma, lam)`：γ、λ 都是标量，δ_t = r_t + (1−d_t)γV(s_{t+1}) − V(s_t)，A_t = δ_t + (1−d_t)γλA_{t+1}，没有逐条转移的折扣 — 服务器 `rsl_rl/storage/rollout_storage.py` 第 130–151 行【本次核实】

**(c) 分层 PPO / 选项学习的方法**
- HiPPO（Li、Florensa、Clavera、Abbeel，ICLR 2020）：推导分层策略梯度，用依赖潜变量的无偏基线**同时训练各层**；"随机时间承诺"——每个技能持续的步数从 [P_min, P_max] 的类别分布里抽；随机时长对最终性能和相似任务上的零样本适应都有帮助；选 PPO 是因为分层策略的分布没有闭式 KL — [arXiv:1906.05862](https://arxiv.org/abs/1906.05862)；[ICLR 2020](https://iclr.cc/virtual/2020/poster/1924)【本次核实：摘要级】
- HiTS（Gürtler、Büchler、Martius，NeurIPS 2021）：高层输出"目标状态 + 应在多长时间后达到"的**定时子目标**；作者指出让高层面对非平稳的转移时长分布会导致不稳定和学得慢，定时子目标把时长交给高层控制；在 3 个新的动态环境上先前方法学不出稳定解、HiTS 能解 — [arXiv:2112.03100](https://arxiv.org/abs/2112.03100v1)；[NeurIPS 2021](https://papers.nips.cc/paper/2021/hash/b59c21a078fde074a6750e91ed19fb21-Abstract.html)【本次核实：摘要级】
- PPOC（Klissarov、Bacon、Harb、Precup 2017）：把 option-critic 改成连续动作 + PPO 训练，用蒙特卡洛回报算优势，选项上的 softmax 策略用同样的策略梯度学；只在 MuJoCo 上试了 2 个选项 — [arXiv:1712.00004](https://arxiv.org/abs/1712.00004v1)【本次核实：摘要级】
- HIRO（Nachum 等 NeurIPS 2018，arXiv:1805.08296）：高层每 c=10 步给一个子目标，中间用 h(s,g,s′)=s+g−s′ 让目标随状态平移（**需要保存当前目标 → [需运行时状态]**），离策略目标重标；FeUdal Networks（Vezhnevets 等 ICML 2017，arXiv:1703.01161）用膨胀 LSTM **[需运行时状态]**；HAC（Levy 等 ICLR 2019，arXiv:1712.00948）用多层后见重标【未核：均来自记忆】

**(d) 机器人实例**
- ANYmal parkour 的导航模块：在**冻结**的运动技能之上用改过的 PPO 训练；外环 5 Hz、内环 50 Hz；动作是混合分布——高斯给指令（局部位置、朝向、时间），类别分布选技能；部署时取高斯均值和概率最大的技能；输入为相对目标、剩余时间、底座速度和姿态、感知潜变量；奖励只在回合最后一步按到目标距离给（稀疏），目标距离随奖励增长加课程；成功率 98.2/96.3/97.6%，手工规则切换 95.3/60.9/75.3% — [arXiv:2306.14874](https://arxiv.org/html/2306.14874v1)【本次核实】
- 同上：技能保持为**多个独立网络**，没有蒸馏；没有专门的最短持续时间或承诺机制，实机切换"平滑、不易察觉" — [arXiv:2306.14874](https://arxiv.org/html/2306.14874v1)【本次核实】
- DeepMind 乒乓（D'Ambrosio 等 2024）：17 个底层控制器（4 个发球 + 13 个对打；11 正手 6 反手），每个约 1 万参数的膨胀门控 CNN，输入 8 个时间步（约 0.14 s）的球位置速度和关节位置，50 Hz 输出关节速度，用进化策略 BGS 在仿真中训练（作者称比 PPO、SAC 动作更平滑）；专项控制器从通用控制器继续训练 3–12 亿步 — [arXiv:2408.03906 HTML v3](https://arxiv.org/html/2408.03906v3)【本次核实】
- 同上高层：**事件驱动**——对方击球后一个时间步决策一次，选择保持到下一次击球；作者说挥拍中途切换底层控制器会让手臂离开训练分布、表现变差；还报告"3 步决策延迟对快球太慢"；正反手选择器（约 4.5k 参数）在冻结底层上训练以最大化落台率；最终选择由 5 条手写启发式各提一个候选，再按"在线偏好 H 值 + 预测回球概率"做 softmax 采样；H 值用梯度老虎机按落台与否在线更新 — [arXiv:2408.03906](https://arxiv.org/html/2408.03906v3)【本次核实】
- 同上结果：对人 29 场赢 13 场（45%），对初学者全胜、中级 55%、高级全负 — [arXiv:2408.03906](https://arxiv.org/abs/2408.03906v2)【本次核实】
- HierKick（2026，视觉足球机器人）：高层 5 Hz（YOLOv8 检测 + "教练模型"在接近、对准、带球、射门 4 步中选任务），预训练的 50 Hz 底层控制器；成功率 IsaacGym 95.2%、MuJoCo 89.8%、实机 80% — [arXiv:2603.00948](https://arxiv.org/abs/2603.00948)【本次核实：摘要级；底层是否冻结、是否用 mocap 摘要未说】

### Inferences
- **γ_H = γ_L^K 的正确用法**：若采用 Isaac Lab 模板（固定 K，每 K 步高层决策一次），设 γ_H = γ_L^K 是对的，但高层奖励必须改成选项内折扣累计 Σ_{i<K} γ_L^i r_{t+i}（或至少是和），而 Isaac Lab 默认是步末快照——击球、落地这类瞬时事件会在快照之间漏掉，需要在环境里锁存到被读取为止，或自己写一个在 decimation 循环里累加的奖励项。数字：γ_L=0.99 时 K=5 → γ_H≈0.951，K=10 → 0.904；γ_L=0.995 时 K=10 → 0.951。γ_L=0.99 在 50 Hz 下有效视野约 1/(1−γ)=100 步≈2 s，γ_L=0.995 约 4 s；评估"我方落点让对方接不到"需要覆盖至少一个来回，可能要 0.995 量级（推断，需实验）。
- **事件触发 = 变长选项**：若 M2 每次对方击球后决策一次，持续时长 τ 随来球飞行时间变化（设 25–75 步，即 0.5–1.5 s），γ_L^τ 在 0.99 下为 0.78–0.47，差别很大；用固定 γ_H 会系统性地高估或低估长飞行球路的价值。正确做法是每条高层转移带自己的折扣：δ_j = R_j + γ_L^{τ_j}(1−d_j)V(s_{j+1}) − V(s_j)，A_j = δ_j + γ_L^{τ_j}λ(1−d_j)A_{j+1}。这需要把 RSL-RL `compute_returns` 的标量 γ 改为逐条转移的张量（改动很小，但没有找到发表过的"SMDP 版 GAE"可引用，属推断）。
- **并行环境的锁步问题**：Isaac Lab 所有环境同步步进，不能让各环境的"一个高层步"含不同物理步数。可行的三种实现，按简单程度：
  1. **固定 K + 输入锁存（推荐先做）**：高层每 K 步决策，标准 PPO 不用改；M2 的输入只用"上次事件时锁存的特征"（见问题 3），于是 K 步间重复决策输出相同。缺点：事件发生后新目标最多晚 K−1 步才出（K=10 时最多 180 ms），而部署时每 20 ms 调用、会立刻更新，训练 / 部署之间有轻微不一致；乒乓论文的"3 步延迟对快球太慢"提示 K 宜小（2–5）或训练时在事件步强制决策。
  2. **50 Hz 运行 + 决策步掩码**：环境每步都跑，记录"本步是否为决策步"，非决策步的奖励折扣累加进上一条决策转移，策略损失只算决策步——即真正的 SMDP，需改存储和回报计算。
  3. **每步决策 + 训练时保持噪声**：每步都查询 M2，但探索噪声在事件时抽一次、环境里保持到下一事件；彩色噪声 PPO 的结果说明相关噪声在 PPO 里可行（见问题 3），但"整段完全相同的噪声 + 每步都算对数概率"会把同一决策的功劳重复计算，偏差大小未知（推测）。
- **动作空间**：显式目标向量（Hoeller 的位置/朝向/时间、HiTS 的定时子目标、我们 M4 的击球点/时刻）比潜变量更适合本项目：① M4 可以无 mocap 单独预训练；② M2 的"先规则后 PPO"阶段规则可以直接输出同一种目标；③ 可行性估计器（问题 4）可以以显式目标为输入。潜变量方案（HiPPO、NPMP）要求底层按潜空间训练，NPMP 一类还需要 mocap。
- **离散球路 + 连续参数**：可照 Hoeller 用"类别分布选球路 + 高斯给连续参数"的混合动作；部署时取 argmax / 均值。argmax 算不算"手写决策逻辑"有歧义（见问题 5 的 Inferences）。
- **信用分配**：M2 的奖励应该只看战术结果（是否击中、落点、对方是否接到、得分），M4 执行失败（摔倒、没击中）要么作为 M2 的惩罚，要么通过可行性特征让 M2 事先避开；Nachum 2019 的结论提醒：如果分层带来的只是探索收益，先试"单策略 + 时间相关探索噪声"作对照是必要的基线。
- **不要中途换目标**：乒乓论文的经验（挥拍中途切换控制器会出训练分布）支持设计方案里的"最短保持 + 事件触发重规划"，并提示锁存点应选在"对方击球后"而不是固定周期。

### Gaps
- 没找到在 PPO 里处理变长选项的 GAE 推导或开源实现（HiPPO 的随机时长是固定上下界内抽样，没查到其折扣细节）；上面的 SMDP-GAE 公式是推断。
- HIRO / FeUdal / HAC / option-critic 的细节本次没打开原文。
- Isaac Lab 导航示例配套的 RSL-RL 超参（高层用的 γ）本次没查。
- 乒乓论文正文后 6 万字符（实验与附录）没有读完。

### 本节文献（BibTeX 信息）
- Sutton, Richard S.; Precup, Doina; Singh, Satinder. 1999. *Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning*. Artificial Intelligence 112(1–2): 181–211. DOI 10.1016/S0004-3702(99)00052-1.【未核】
- Nachum, Ofir; Tang, Haoran; Lu, Xingyu; Gu, Shixiang; Lee, Honglak; Levine, Sergey. 2019. *Why Does Hierarchy (Sometimes) Work So Well in Reinforcement Learning?* arXiv:1909.10618.【标题/ID 本次核实；作者名单未核】
- Li, Alexander C.; Florensa, Carlos; Clavera, Ignasi; Abbeel, Pieter. 2020. *Sub-policy Adaptation for Hierarchical Reinforcement Learning*（HiPPO）. ICLR 2020. arXiv:1906.05862.【本次核实】
- Gürtler, Nico; Büchler, Dieter; Martius, Georg. 2021. *Hierarchical Reinforcement Learning with Timed Subgoals*. NeurIPS 34: 21732–21743. arXiv:2112.03100.【本次核实】
- Klissarov, Martin; Bacon, Pierre-Luc; Harb, Jean; Precup, Doina. 2017. *Learnings Options End-to-End for Continuous Action Tasks*. arXiv:1712.00004（原标题即为 "Learnings"）.【本次核实】
- Nachum, Ofir; Gu, Shixiang; Lee, Honglak; Levine, Sergey. 2018. *Data-Efficient Hierarchical Reinforcement Learning*（HIRO）. NeurIPS 2018. arXiv:1805.08296.【未核】
- Vezhnevets, Alexander Sasha 等. 2017. *FeUdal Networks for Hierarchical Reinforcement Learning*. ICML 2017. arXiv:1703.01161.【未核】
- Levy, Andrew; Konidaris, George; Platt, Robert; Saenko, Kate. 2019. *Learning Multi-Level Hierarchies with Hindsight*（HAC）. ICLR 2019. arXiv:1712.00948.【未核】
- D'Ambrosio, David B.; Abeyruwan, Saminda; Graesser, Laura; Iscen, Atil; Ben Amor, Heni; Bewley, Alex; Reed, Barney J.; Reymann, Krista; Takayama, Leila; Tassa, Yuval; Choromanski, Krzysztof; Coumans, Erwin; Jain, Deepali; Jaitly, Navdeep; Jaques, Natasha; Kataoka, Satoshi; Kuang, Yuheng; Lazic, Nevena; Mahjourian, Reza; Moore, Sherry; Oslund, Kenneth; Shankar, Anish; Sindhwani, Vikas; Vanhoucke, Vincent; Vesom, Grace; Xu, Peng; Sanketi, Pannag R. 2024. *Achieving Human Level Competitive Robot Table Tennis*. arXiv:2408.03906（v3 2025-05-01）；另有 ICLR 2025 Workshop 版本（https://mlanthology.org/iclrw/2025/dambrosio2025iclrw-achieving）.【本次核实】
- Chen, Yizhi; Zhang, Zheng; Cao, Zhanxiang; Chen, Yihe; Fu, Shengcheng; Yan, Liyun; Zhang, Yang; Liu, Jiali; Li, Haoyang; Gao, Yue. 2026. *HierKick: Hierarchical Reinforcement Learning for Vision-Guided Soccer Robot Control*. arXiv:2603.00948.【共享 bib + 本次核实】
- Isaac Lab 2.3.2 源码：`isaaclab_tasks/manager_based/navigation/config/anymal_c/navigation_env_cfg.py`、`navigation/mdp/pre_trained_policy_action.py`、`isaaclab/envs/manager_based_rl_env.py`；RSL-RL（rsl-rl-lib 3.1.2）`rsl_rl/storage/rollout_storage.py`。均为服务器 `.venv` 中已安装版本。【本次核实】

---

## 问题 3：无运行时状态下的意图保持（M3）——哪些办法和"无状态 TorchScript + 观测配置提供的记忆"兼容

### Takeaway
文献里的意图保持手段（选项终止 + 审议代价、动作重复 / 随机时长承诺、HIRO 的目标平移、乒乓的"每球决策一次"、连续 4/5 帧确认）**全部需要一个保存"当前目标 / 计数器"的状态**，不能放进无状态的 `forward(obs)`。我们的观测里过去动作是 23 个关节目标，**高层目标无法从中直接还原**。合规的路线有两条：① 把"保持"做进观测配置——我们的 `player_cfg.py` 已经有自带缓冲区的观测项 `sparse_history` 和回合状态 `turn_flags`，可以同样写一个"对方击球时锁存"的观测项，让 M2 只看锁存特征，输出自然在两次事件之间不变（事件触发重规划 + 最短保持都由观测规则实现，网络本身无状态）；② 训练期正则（CAPS / Lipschitz 平滑、切换代价奖励、时间相关探索噪声），它们部署时不需要状态，但只能让输出"平滑"，做不出真正的滞回。"用头部关节动作当记忆位"在形式上合规，但属于钻空子，必须先问助教。

### Cited Findings
- **审议代价（deliberation cost）**：Harb 等 2018 把"好的选项"定义为让有限计算的智能体学得、规划得更快的选项，在 option-critic 框架里加审议代价、用梯度学习，在 Atari 上提升性能和可解释性 — [arXiv:1709.04571](https://arxiv.org/abs/1709.04571v1)；[AAAI 2018, DOI 10.1609/aaai.v32i1.11831](https://ojs.aaai.org/index.php/AAAI/article/view/11831)【本次核实：摘要级】。机制上是"每次切换选项付一笔代价"，前提是智能体记得当前选项是谁 **[需运行时状态]**【机制细节未核】
- **option-critic**：Bacon、Harb、Precup 2017（AAAI，arXiv:1609.05140），选项内策略 + 终止函数 + 选项上的策略端到端学习 **[需运行时状态：当前选项编号]**【未核】
- **随机时长承诺**：HiPPO 每个技能持续步数从 [P_min, P_max] 抽取 **[部署需计数器 → 需运行时状态]** — [arXiv:1906.05862](https://arxiv.org/abs/1906.05862)【本次核实：摘要级】
- **事件驱动、保持到下一球**：乒乓高层在对方击球后一步决策，保持到下次击球；旋转分类器要求连续 5 次中 4 次判为下旋才接受（滞回） **[两者都需运行时状态]** — [arXiv:2408.03906](https://arxiv.org/html/2408.03906v3)【本次核实】
- **Isaac Lab 分层模板自身也有状态**：`PreTrainedPolicyAction` 用 `_counter` 和缓存的底层动作实现保持 — 服务器 `navigation/mdp/pre_trained_policy_action.py`【本次核实】
- **我们的提交配置已有"记忆放在观测里"的先例**：评测接口是无状态的 `forward(obs)`，评测方不通知回合重置、批量大小会变，所以把记忆放在观测里、由环境在每回合重置时清空；为此写了自带缓冲区的观测项 `sparse_history`（取 t、t−1、t−5 的隔帧历史）和回合状态 `turn_flags`（2 维，"该我击球 / 已开球"）；回合状态与环境内部变量逐步比对 39 万次 0 次不一致 — 本仓库 `doc/09-提交配置设计.md` 第 21、203–205、245–246、274–277 行【本次核实：读了文档】
- **T1 有两个头部关节**：`AAHead_yaw`（序号 0，范围 ±0.942 rad）和 `Head_pitch`（序号 4，范围 −0.289~0.795 rad）——它们的目标值属于 23 维动作，会以 t−1、t−2、t−6 的过去动作出现在观测里 — 本仓库 `doc/03-机器人与控制.md` 第 33、37 行【本次核实】
- **"外部记忆"作为动作**：Peshkin、Meuleau、Kaelbling 1999 提出让无记忆策略通过额外的"写记忆位"动作、再从观测读回来实现有限记忆 — [arXiv:cs/0103003](https://arxiv.org/abs/cs/0103003)【未核】
- **训练期平滑正则（部署无状态）**：CAPS（Mysore 等 ICRA 2021）在损失里加时间平滑项（相邻状态的动作差）和空间平滑项（邻近状态的动作差）— [arXiv:2012.06644](https://arxiv.org/abs/2012.06644)【共享 bib】；Lipschitz 约束策略（Chen 等 IROS 2025）对策略关于观测的梯度加罚，用于人形平滑行走 — [arXiv:2410.11825](https://arxiv.org/abs/2410.11825)【共享 bib】
- **时间相关探索噪声（只在训练期）**：粉红噪声探索（Eberhard 等 ICLR 2023）与 PPO 中的彩色噪声相关采样（Hollenstein 等 AAAI 2024，38(11):12466–12472）报告相关噪声提升探索和性能 — [arXiv:2312.11091](https://arxiv.org/abs/2312.11091)【共享 bib】
- **动作重复**：Learning to Repeat / FiGAR（Sharma 等 ICLR 2017，arXiv:1702.06054）、TempoRL（Biedenkapp 等 ICML 2021，arXiv:2106.05262）让策略额外输出"重复几步" **[部署需计数器 → 需运行时状态]**【未核】

### Inferences
**各手段与部署约束的兼容性（推断，依据上面的事实）：**

| 手段 | 部署时需要的东西 | 能否用于提交物 | 做法 |
|---|---|---|---|
| 观测配置里的事件锁存（对方击球时冻结球状态、预测拦截点、"距锁存的时间"；锁存后 T_min 内不再重锁） | 观测项自带缓冲区（与 `sparse_history` 同类） | 可以，前提是课程规则接受有状态观测项（已有 `sparse_history` / `turn_flags` 先例）| M2 只读锁存特征 + 少量连续特征 → 确定性输出在两次事件间不变；"最短保持""事件触发重规划"都是观测规则 |
| 把上一步高层目标喂回观测 | 需要知道网络内部的中间输出 | 观测配置看不到 M2 的输出；若让观测配置自己再跑一遍 M2 网络，等于把有状态策略塞进观测，违背规则精神 | 不建议 |
| 从过去关节动作反推高层目标 | 无 | 形式上合规，但 a_{t−1} 是 M4 的输出，只隐含目标，信息有损 | 只可作补充，效果未知（推测）|
| 头部关节当"记忆寄存器"（M2 把编码写进头部目标，下一步从 a_{t−1}/a_{t−2}/a_{t−6} 读回） | 无（记忆在环境的动作历史里）| 字面上无状态、全神经网络，但明显是利用评测接口的漏洞；头部会真的转动，有少量动力学副作用；只有 2 维、受关节范围和动作平滑惩罚限制 | 必须先问助教；默认不用（推测）|
| 切换代价 / 承诺奖励（训练环境记住上一个目标，对 ‖g_t−g_{t−1}‖ 或"切换次数"扣分）| 无（只在训练奖励里）| 可以 | 网络看不到 g_{t−1}，只能学成"关于观测平滑"的函数，做不出滞回；与锁存输入配合时基本多余 |
| CAPS 时间 / 空间平滑项、Lipschitz 梯度罚 | 无 | 可以 | 抑制观测小抖动引起的目标抖动；对 M2 和 M4 都适用 |
| 动作重复 / 随机时长 / 选项终止函数 / 审议代价 | 计数器或当前选项编号 | 不能直接用于提交物 | 只可在训练中用；部署时要么靠锁存输入让每步重算结果一致，要么不用 |
| 时间相关探索噪声 | 无（部署取均值）| 可以 | 训练 M2 时让探索噪声在一次决策内相关，避免每步重抽导致目标乱跳 |

- 核心观点：**在无状态约束下，"保持"必须由输入的不变性来保证，而不是由网络的记忆来保证。**羽毛球的有利条件是：两次击球之间球的飞行是确定性的，"对方击球时刻的球状态"是一个天然的锁存量，和乒乓论文"每球决策一次"的事件点完全一致。
- 若部署时 M2 每 20 ms 被调用一次、输入里还有连续变化的量（自身位置、球当前位置），输出就会随之变化。所以要决定哪些特征锁存、哪些实时：战术目标（落点、球路）只依赖锁存量；击球点 / 时刻可以随球的实时外推细化（球轨迹外推本身已是 `doc/09` 里的观测规则），这种"细化"对 M4 是好事，不是抖动。
- 需要确认：课程组是否允许观测配置里的有状态观测项做"事件锁存"（`sparse_history` 已被评测环境两侧跑通，但它只是历史缓存；锁存属于"规则计算的特征"，按任务约束应被允许，但最好书面确认）。

### Gaps
- 没有找到专门研究"无状态策略的意图保持"的文献；上表是按各方法机制推出来的。
- Harb 2018 的审议代价公式、Peshkin 1999 的外部记忆实验细节本次未读原文。
- "头部关节记忆位"是否违反课程规则无从查证，只能问助教。

### 本节文献（BibTeX 信息）
- Harb, Jean; Bacon, Pierre-Luc; Klissarov, Martin; Precup, Doina. 2018. *When Waiting Is Not an Option: Learning Options With a Deliberation Cost*. AAAI 2018, 32(1). DOI 10.1609/aaai.v32i1.11831. arXiv:1709.04571.【本次核实】
- Bacon, Pierre-Luc; Harb, Jean; Precup, Doina. 2017. *The Option-Critic Architecture*. AAAI 2017. arXiv:1609.05140.【未核】
- Peshkin, Leonid; Meuleau, Nicolas; Kaelbling, Leslie Pack. 1999. *Learning Policies with External Memory*. ICML 1999. arXiv:cs/0103003.【未核】
- Mysore, Siddharth; Mabsout, Bassel; Mancuso, Renato; Saenko, Kate. 2021. *Regularizing Action Policies for Smooth Control with Reinforcement Learning*. ICRA 2021. arXiv:2012.06644.【共享 bib】
- Chen, Zixuan; He, Xialin; Wang, Yen-Jen; Liao, Qiayuan; Ze, Yanjie; Li, Zhongyu; Sastry, S. Shankar; Wu, Jiajun; Sreenath, Koushil; Gupta, Saurabh; Peng, Xue Bin. 2025. *Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies*. IROS 2025. arXiv:2410.11825.【共享 bib】
- Eberhard, Onno; Hollenstein, Jakob; Pinneri, Cristina; Martius, Georg. 2023. *Pink Noise Is All You Need: Colored Noise Exploration in Deep Reinforcement Learning*. ICLR 2023.【共享 bib】
- Hollenstein, Jakob; Martius, Georg; Piater, Justus. 2024. *Colored Noise in PPO: Improved Exploration and Performance through Correlated Action Sampling*. AAAI 2024, 38(11): 12466–12472. DOI 10.1609/aaai.v38i11.29139. arXiv:2312.11091.【共享 bib】
- Sharma, Sahil; Lakshminarayanan, Aravind S.; Ravindran, Balaraman. 2017. *Learning to Repeat: Fine Grained Action Repetition for Deep Reinforcement Learning*. ICLR 2017. arXiv:1702.06054.【未核】
- Biedenkapp, André; Rajan, Raghu; Hutter, Frank; Lindauer, Marius. 2021. *TempoRL: Learning When to Act*. ICML 2021. arXiv:2106.05262.【未核】
- 本仓库文档：`doc/09-提交配置设计.md`、`doc/03-机器人与控制.md`（/home/hw/rl-2026fall-badminton，服务器副本为准）。【本次核实】

---

## 问题 4：可达性 / 可行性估计器——怎么从底层 rollout 学、怎么打标签、怎么用（观测特征还是训练信号）

### Takeaway
"用底层技能的成败统计或价值函数当可行性"有三类成熟做法：① 学一个以策略为条件的可达-避障价值网络（ABS，用底层 rollout 按折扣可达-避障贝尔曼方程训练）；② 直接把各技能的价值函数拼成高层的状态表示（Value Function Spaces）；③ 按来球初始状态做查表的"技能描述子"（乒乓：落台率、出球速度、落点均值与散布，仿真 2.8 万个球 × 10 次评估 + 实机数据更新）。对我们，标签可以直接用 Liu 2025 的击中判据（位置 <0.10 m、朝向 <0.2 rad）加"是否摔倒"；估计器是神经网络，作为 M2 的输入拼进同一个 TorchScript 是合规的；但 ABS 式"阈值切换"和乒乓的 KD 树查表不能留在提交物里。

### Cited Findings
- ABS（He 等 RSS 2024）：敏捷策略 + 恢复策略；切换由学到的**可达-避障（reach-avoid, RA）价值网络**决定，该网络也作为恢复策略的目标函数（可微，提供梯度）；RA 网络用敏捷策略在仿真中采集的数据、按**折扣可达-避障贝尔曼方程**训练，以策略为条件、无模型；输入是少量射线距离等低维外感受特征；Go1 实机速度超过 2 m/s — [arXiv:2401.17583](https://arxiv.org/abs/2401.17583)；[RSS 2024](https://roboticsproceedings.org/rss20/p059.html)【共享 bib + 本次核实：摘要和二手摘要级】
- 后续 BAS（Zhong 等 2025）把 RA 网络改为以物理参数估计为条件，报告实机速度 +19.8%、碰撞率降为 ABS 的 1/2.36 — [arXiv:2501.04276](https://ar5iv.labs.arxiv.org/html/2501.04276)【本次核实：仅检索摘要级】
- Value Function Spaces（Shah 等 ICLR 2022）：高层的状态抽象应取决于底层技能能做什么——把 k 个技能各自的价值函数拼成 k 维表示（VFS），价值函数充当"可供性"信号；在长时程迷宫和图像操作任务上提升长程性能和零样本泛化，对背景干扰鲁棒 — [arXiv:2111.03189](https://arxiv.org/abs/2111.03189v2)【本次核实：摘要级】
- SayCan（Ahn 等 2022）：用技能的价值函数作为"在当前状态下能否成功"的可供性分数，与语言模型打分相乘来选技能 — [arXiv:2204.01691](https://arxiv.org/abs/2204.01691)【未核】
- 乒乓的技能描述子：每个底层控制器一张 KD 树查找表，键为来球初始位置和速度，存出球速度、落点位置与散布、落台率；仿真中每个控制器在约 2.8 万个来球状态上各评估 10 次取平均；再由 4 名研究者随机选控制器对打采集实机数据（每个控制器 91–257 球），每个实机球更新树中最近的 25 个邻居，仿真与实机指标等权 — [arXiv:2408.03906](https://arxiv.org/html/2408.03906v3)【本次核实】
- 同上：高层打分 = 在线偏好 H 值 + 描述子给出的预测回球概率，再 softmax 采样 — [arXiv:2408.03906](https://arxiv.org/html/2408.03906v3)【本次核实】
- ANYmal parkour 没有单独的可行性模块，可行性由导航策略隐式学到（箱子高度变化时路径选择随之改变）— [arXiv:2306.14874](https://arxiv.org/html/2306.14874v1)【本次核实】
- 击中的标签定义可用 Liu 2025 的判据：位置误差 <0.10 m 且朝向误差 <0.2 rad — [arXiv:2511.11218](https://arxiv.org/html/2511.11218v2)【本次核实】
- Sequential Dexterity（Chen 等 CoRL 2023，arXiv:2309.00987）学"转移可行性函数"判断下一个技能能否从当前状态接上；Adversarial Skill Chaining（Lee 等 CoRL 2021，arXiv:2111.07999）用终止状态正则让技能首尾相接【未核】

### Inferences
- **标签**：在 M4 预训练环境里按 M2 将来会用的分布采样目标 g，跑完一次尝试后记 y=1（在预定时刻满足位置 <0.10 m、朝向 <0.2 rad，且未摔倒）否则 0；同时记连续量（实际拍位误差、拍速、出球落点）做多头回归，近似乒乓的"描述子"统计。训练 P(success | s, g) 用二元交叉熵。
- **不要直接拿 M4 的 critic 当可行性**：M4 的价值函数是塑形奖励的折扣和，混了能耗、姿态等项，不是成功概率；VFS / SayCan 用的是任务价值。可以给 M4 加一个只预测"本次尝试成功"的额外价值头（稀疏 0/1 奖励、尝试内 γ=1），或像 ABS 那样单独训练（推断）。
- **三种用法与合规性**：
  1. 作为 M2 的输入特征——但 M2 的输出 g 要先有才能算 P(success|s,g)。可行办法是在**一组固定候选目标**上算（例如沿预测球轨迹取 N 个候选击球点 / 时刻），得到 N 维可行性向量，就是 VFS 的思路。估计器是神经网络，与 M2、M4 组合进同一 TorchScript，合规。
  2. 只在训练里用：作为 M2 的奖励塑形（−c·(1−P)）、作为 M2 的 critic 特权输入、或在"规则版 M2"里过滤不可行目标。部署物里不出现，最安全。
  3. 不可用：ABS 式"P<阈值就切到别的策略"的硬切换，和乒乓的 KD 树查表——这两者属于提交物里的手写决策逻辑 / 非神经组件；若要保留其效果，需把它们蒸馏进神经网络（问题 5）。
- **分布偏移**：估计器是在 M4 预训练的目标分布上学的；M2 训练后会访问新的 (s,g) 组合，估计器可能过于自信。按 DAgger 的思路，M2 训练过程中持续收集 M2 选出的目标的执行结果、更新估计器（推断）。
- **击球点的可达性和"时间"强相关**：同一个击球点，剩余时间 0.3 s 和 0.8 s 可达性完全不同，所以估计器必须以"剩余时间"为输入；Liu 2025 的 EKF 结果（击球前 0.6 s 位置误差 <100 mm、0.3 s 时 10 mm）提示可行性还应考虑预测误差随剩余时间缩小（推断）。

### Gaps
- 没找到人形 / 足式机器人里"用监督学习的成功分类器给高层当观测"的直接实例与数据（ABS 用于切换、VFS 用于操作和迷宫、乒乓用查表）。
- SayCan、Sequential Dexterity、Adversarial Skill Chaining 本次未打开原文。
- ABS 的 RA 贝尔曼方程具体形式与网络结构本次没有读全文。

### 本节文献（BibTeX 信息）
- He, Tairan; Zhang, Chong; Xiao, Wenli; He, Guanqi; Liu, Changliu; Shi, Guanya. 2024. *Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion*. RSS 2024. arXiv:2401.17583.【共享 bib】
- Zhong, Yichao 等. 2025. *Bridging Adaptivity and Safety: Learning Agile Collision-Free Locomotion Across Varied Physics*（BAS）. arXiv:2501.04276.【标题来自检索结果，作者与标题均未核】
- Shah, Dhruv; Xu, Peng; Lu, Yao; Xiao, Ted; Toshev, Alexander; Levine, Sergey; Ichter, Brian. 2022. *Value Function Spaces: Skill-Centric State Abstractions for Long-Horizon Reasoning*. ICLR 2022. arXiv:2111.03189.【本次核实】
- Ahn, Michael 等. 2022. *Do As I Can, Not As I Say: Grounding Language in Robotic Affordances*. CoRL 2022. arXiv:2204.01691.【未核】
- Chen, Yuanpei 等. 2023. *Sequential Dexterity: Chaining Dexterous Policies for Long-Horizon Manipulation*. CoRL 2023. arXiv:2309.00987.【未核】
- Lee, Youngwoon; Lim, Joseph J.; Anandkumar, Anima; Zhu, Yuke. 2021. *Adversarial Skill Chaining for Long-Horizon Robot Manipulation via Terminal State Regularization*. CoRL 2021. arXiv:2111.07999.【未核】
- （D'Ambrosio 2024、Hoeller 2024、Liu 2025 见前文）

---

## 问题 5：把多个专家 / 模块蒸馏进一个学生网络——成功率与坑（提交物必须全神经网络）

### Takeaway
多专家 → 单学生的 DAgger 蒸馏在足式机器人上反复成功（Robot Parkour Learning 5 个技能 → 1 个视觉策略；Parkour in the Wild 地形专家 → 基础策略 → 再 RL 微调；HOVER 的蒸馏通才在大多数指标上胜过各模式专家、在全部 32 个指标-模式组合上胜过直接多模式 RL）；足球 OP3 用"按状态指派老师的 KL 正则 + 自适应权重"把两个老师合进一个前馈网络，消融显示不这样做就学不会起身或学不会踢球。我们已装的 RSL-RL 3.1.2 自带 `Distillation` 算法（学生执行、老师打标签，即 β=0 的 DAgger）。但对本项目，**只要每个模块本身是神经网络、连接只是张量拼接，组合成一个 TorchScript 就已合规，不一定需要蒸馏**；需要蒸馏的情形是：规则版 M2、查表 / 阈值切换、或模块间存在 if-else 选择。

### Cited Findings
- RSL-RL 3.1.2（服务器已装）含 `rsl_rl/algorithms/distillation.py` 与 `modules/student_teacher.py`：`Distillation.act` 用学生网络执行、同时记录 `privileged_actions = policy.evaluate(obs)`（老师输出）；行为损失默认 `mse`；每 `gradient_length=15` 步做一次反传；老师是从 PPO 检查点载入的 MLP，`eval()` 冻结 — 服务器 `.venv/.../rsl_rl/algorithms/distillation.py` 第 25–28、94–97、125–138 行，`modules/student_teacher.py` 第 41–68、126–141 行【本次核实：读了代码】
- HOVER 的蒸馏：DAgger——学生在仿真里跑，oracle 给访问到的状态打动作标签，监督回归（动作平方误差）；学生输入为关节位置、速度、底座角速度、重力向量和动作历史，堆叠最近 25 步；oracle 为 PPO 训练的 3 层 MLP（512,256,128） — [arXiv:2410.21229](https://arxiv.org/html/2410.21229v2)【本次核实】
- HOVER 的结果（仿真全局 MPJPE，mm，通才 vs 专家）：ExBody 模式 185 vs 275、HumanPlus 模式 182 vs 266、H2O 121 vs 137、OmniH2O 128 vs 149；但关节加速度在若干模式上通才更大（如 ExBody 3.01 vs 2.63），作者自述每个模式"12 项指标中至少 7 项"更好；与"同样掩码、从头多模式 RL"相比，32 个指标-模式组合全部更好 — [arXiv:2410.21229](https://arxiv.org/html/2410.21229v2)【本次核实】（注意：HOVER 老师用 mocap，结论只说明"蒸馏优于直接多任务 RL"这一点可迁移）
- Robot Parkour Learning（Zhuang 等 CoRL 2023）：不用任何参考动作数据，先用简单奖励分别训练攀爬、跳跃、钻爬、侧身挤过、奔跑等专家技能，再用 DAgger 蒸馏成单个基于深度相机的策略；实机攀 0.40 m（1.53 倍机身高）、跃 0.60 m 间隙（1.5 倍机身长） — [arXiv:2309.05665](https://arxiv.org/abs/2309.05665v2)【本次核实：摘要级】
- Parkour in the Wild（Rudin、He、Aurand、Hutter 2025）：地形专家 → DAgger 蒸馏为一个基础策略 → 在含真实 3D 扫描的更广地形上 RL 微调，可反复微调适应新地形，ANYmal D 实机；摘要没给定量对比，也没说微调时如何防遗忘 — [arXiv:2505.11164](https://arxiv.org/abs/2505.11164)【本次核实：摘要级】
- 足球 OP3（Haarnoja 等 Science Robotics 2024）：第二阶段把足球老师和起身老师合进一个学生：每个状态只指派一个老师（直立状态用足球老师，其余用起身老师）；把 critic 的 Q 项替换为 (1−λ)E[Q] − λ·KL(π_θ‖π_teacher)，每个老师一个 λ，λ 通过对 λ(E[Q]−Q_阈值) 做梯度下降自适应（softplus + 截断到 [0,1]）——Q 低于阈值时趋于纯模仿、高于阈值时趋于纯 RL；没有固定退火表，性能过阈值后停止蒸馏 — [arXiv:2304.13653 HTML](https://arxiv.org/html/2304.13653v2)【本次核实】
- 同上：最终是单个前馈（非循环）网络，40 Hz，本体感受堆叠 5 步；消融：只有稀疏进球奖励时收敛到"滚向球、用腿把球拨进去"的局部最优、学不会起身；有塑形奖励但不对技能正则时，学会起身和站立，但始终学不会走动和进球；自对弈对手池取前四分之一快照 + 未训练智能体，均匀采样 — [arXiv:2304.13653](https://arxiv.org/html/2304.13653v2)【本次核实】
- 乒乓系统**没有蒸馏**：17 个底层网络 + 学到的正反手选择器 + 旋转分类器 + KD 树描述子 + 5 条手写启发式 + 梯度老虎机，组合运行 — [arXiv:2408.03906](https://arxiv.org/html/2408.03906v3)【本次核实】（对我们而言其高层里的启发式与查表都不合规）
- ANYmal parkour 部署时保持 5 个独立技能网络，由导航网络的类别输出 argmax 选择 — [arXiv:2306.14874](https://arxiv.org/html/2306.14874v1)【本次核实】
- BumbleBee（2025）：先按动作类型聚类、每类训专家，再 DAgger 蒸馏成单个全身控制器；数据来源未核实（很可能是人体动作数据）— [arXiv:2506.12779](https://arxiv.org/abs/2506.12779)【仅检索摘要级】
- 经典基础：Policy Distillation（Rusu 等 ICLR 2016，arXiv:1511.06295）把多个 DQN 专家蒸馏进一个网络；Actor-Mimic（Parisotto 等 ICLR 2016，arXiv:1511.06342）；Distral（Teh 等 NeurIPS 2017，arXiv:1707.04175）多任务策略与共享"蒸馏策略"互相 KL 约束；DAgger（Ross、Gordon、Bagnell AISTATS 2011，arXiv:1011.0686）证明学生在自己诱导的状态分布上学习可避免误差累积；Czarnecki 等（AISTATS 2019，arXiv:1902.02186）"Distilling Policy Distillation"分析各种蒸馏损失 / 采样分布的理论性质，指出用老师轨迹采样（而非学生轨迹）等变体存在问题；Lee 等（Science Robotics 2020，arXiv:2010.11251）足式机器人特权老师 → 本体感受学生；MELA（Yang 等 Science Robotics 2020，arXiv:2012.05810）用门控网络对多个专家网络的权重做融合，是"全神经组合"的一种【均未核】

### Inferences
- **是否必须蒸馏**：任务约束允许"多个神经网络组合进一个 TorchScript"。若 M2、M4、可行性估计器都是神经网络，组合方式是"M2(obs) → g；M4(obs, g) → 关节目标"，中间只有拼接 / 线性缩放，这就是端到端神经网络，不需要蒸馏。需要蒸馏或替换的情形：
  1. M2 最终仍是规则（"先规则"阶段的产物）——用 DAgger 把规则蒸馏成网络。规则老师可以给任意状态打标签、代价近乎为零，最适合 DAgger；RSL-RL 的 `Distillation` 需要把老师换成自定义模块（现成实现只支持 MLP 老师）。
  2. 组合里有 `if 阶段==发球: 网络A else 网络B`、`torch.where(P<阈值, …)`、KD 树查表——这些是提交物里的手写决策逻辑。替代：把阶段标志作为观测（观测规则允许）输入同一个网络，或用学到的软门控（MELA 式）混合。
  3. 想压缩成一个网络以减少推理成本或改善平滑度。
- **argmax 的灰色地带**：对 M2 的球路类别输出取 argmax（像 ANYmal parkour 那样）是否算"手写决策逻辑"有歧义。保守做法：M2 输出连续向量（例如球路 one-hot 的 softmax 概率直接输入 M4，M4 训练时也见过软编码），或在提交前把整个组合蒸馏成一个网络。建议向助教确认（推断）。
- **蒸馏的坑**：
  - 学生的观测必须**严格等于提交用的观测**（`player_cfg.py` 那套 + 同样的噪声），老师可以用特权信息；两者信息差太大时学生学不会（Lee 2020 一类工作的经验，未核）。
  - 只用老师轨迹做行为克隆会有分布偏移；DAgger（学生执行、老师标注）是标准解，RSL-RL 的实现即如此。
  - 蒸馏后在罕见状态上会掉性能（Wołczyk 2024 称之为"不完美克隆差距"，见问题 6），所以文献普遍在蒸馏后接 RL 微调（Parkour in the Wild、足球 OP3）。
  - 平滑度可能变差：HOVER 通才的关节加速度在若干模式上高于专家——蒸馏后要重新检查抖动指标。
  - 网络容量：HOVER 的学生用 25 步历史；我们的 MLP 512-512-256-128 能否同时容纳 M2+M4 功能未知，组合（不蒸馏）可以规避这个问题。

### Gaps
- 没找到"规则高层 + RL 底层 → 蒸馏成单网络"在人形 / 足式上的定量报告。
- Robot Parkour Learning 与 Parkour in the Wild 的蒸馏前后成功率对比数字本次没读到全文。
- BumbleBee 是否用 mocap 未核实。
- 经典蒸馏文献（Rusu、Czarnecki、Distral、DAgger、Lee 2020、MELA）本次均未打开原文。

### 本节文献（BibTeX 信息）
- Zhuang, Ziwen; Fu, Zipeng; Wang, Jianren; Atkeson, Christopher; Schwertfeger, Sören; Finn, Chelsea; Zhao, Hang. 2023. *Robot Parkour Learning*. CoRL 2023（oral）. arXiv:2309.05665.【标题/会议/ID 本次核实；作者全名单未核】
- Rudin, Nikita; He, Junzhe; Aurand, Joshua; Hutter, Marco. 2025. *Parkour in the Wild: Learning a General and Extensible Agile Locomotion Policy Using Multi-expert Distillation and RL Fine-tuning*. arXiv:2505.11164.【本次核实】
- Haarnoja, Tuomas; Moran, Ben; Lever, Guy; Huang, Sandy H.; Tirumala, Dhruva; Humplik, Jan; Wulfmeier, Markus; Tunyasuvunakool, Saran; Siegel, Noah Y.; Hafner, Roland; Bloesch, Michael; Hartikainen, Kristian; Byravan, Arunkumar; Hasenclever, Leonard; Tassa, Yuval; Sadeghi, Fereshteh; Batchelor, Nathan; Casarini, Federico; Saliceti, Stefano; Game, Charles; Sreendra, Neil; Patel, Kushal; Gwira, Marlon; Huber, Andrea; Hurley, Nicole; Nori, Francesco; Hadsell, Raia; Heess, Nicolas. 2024. *Learning Agile Soccer Skills for a Bipedal Robot with Deep Reinforcement Learning*. Science Robotics 9(89): eadi8022. DOI 10.1126/scirobotics.adi8022. arXiv:2304.13653.【共享 bib + 本次核实】
- BumbleBee: *From Experts to a Generalist: Toward General Whole-Body Control for Humanoid Robots*. 2025. arXiv:2506.12779.【作者未核】
- Ross, Stéphane; Gordon, Geoffrey J.; Bagnell, J. Andrew. 2011. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*（DAgger）. AISTATS 2011. arXiv:1011.0686.【未核】
- Rusu, Andrei A. 等. 2016. *Policy Distillation*. ICLR 2016. arXiv:1511.06295.【未核】
- Parisotto, Emilio; Ba, Jimmy Lei; Salakhutdinov, Ruslan. 2016. *Actor-Mimic: Deep Multitask and Transfer Reinforcement Learning*. ICLR 2016. arXiv:1511.06342.【未核】
- Teh, Yee Whye 等. 2017. *Distral: Robust Multitask Reinforcement Learning*. NeurIPS 2017. arXiv:1707.04175.【未核】
- Czarnecki, Wojciech M. 等. 2019. *Distilling Policy Distillation*. AISTATS 2019. arXiv:1902.02186.【未核】
- Lee, Joonho; Hwangbo, Jemin; Wellhausen, Lorenz; Koltun, Vladlen; Hutter, Marco. 2020. *Learning Quadrupedal Locomotion over Challenging Terrain*. Science Robotics 5(47): eabc5986. arXiv:2010.11251.【未核】
- Yang, Chuanyu; Yuan, Kai; Zhu, Qiuguo; Yu, Wanming; Li, Zhibin. 2020. *Multi-expert Learning of Adaptive Legged Locomotion*. Science Robotics 5(49): eabb2174. arXiv:2012.05810.【未核：作者名单尤其不确定】
- RSL-RL（rsl-rl-lib 3.1.2）`rsl_rl/algorithms/distillation.py`、`rsl_rl/modules/student_teacher.py`。【本次核实】

---

## 问题 6：联合微调——对参考运动策略的 KL 正则，以及冻结层、残差策略、旧任务回放 / 混合比例；防止运动技能灾难性遗忘的证据

### Takeaway
最直接的证据来自 Wołczyk 等（ICML 2024）：RL 微调的主要障碍是"遗忘预训练能力"，标准保持手段能缓解；两种 KL 的适用场景不同——"在当前策略自己的状态上对预训练策略做 KL"（kickstarting，KS）适合"预训练策略到处都还行、只是复制不完美"的情况，"在存下来的预训练状态上做 KL"（行为克隆回放，BC）适合"微调早期不会访问到旧技能状态"的情况；在机器人操作序列任务上 BC 最好（80% 完成全部 4 段），朴素微调和从头训练几乎一样差，EWC 好于朴素微调但总不如 BC / KS。对我们：打比赛时很多步法 / 回位状态在早期不会出现，属于"状态覆盖差距"，**只做 KL-to-reference（KS）不够，必须加旧任务状态的回放或混入旧任务环境**。机器人里有自适应 KL 权重（足球 OP3）、残差动作（ULC）、分阶段续训（Liu 2025）、小适配层微调（乒乓 FiLM）等先例；没找到关于"旧任务混合比例"的定量研究。

### Cited Findings
- Wołczyk 等 2024：比较 EWC（Fisher 加权的参数偏移惩罚）、BC 回放（在预训练阶段存的状态缓冲上，最小化 KL(π*(s)‖π_θ(s))）、KS（同样的 KL，但在当前策略 rollout 的状态上算）、情景记忆（只适用于离策略算法）；不对 critic 做正则 — [arXiv:2402.02868 HTML v2](https://arxiv.org/html/2402.02868v2)【本次核实】
- 同上结果：NetHack 上 KS 最好、BC 次之；Montezuma 上 BC 最好（KS 表现差被略去）；RoboticSequence（Meta-World，SAC）上 BC 最好、其次情景记忆、再次 EWC，朴素微调与从头训练几乎无差别，BC 在 80% 的运行中完成全部 4 个阶段；EWC 处处好于朴素微调但总被其他方法超过；NetHack 上的系数：KS 0.5 且每步按 0.99998 指数衰减、BC 2.0 不衰减、EWC 2·10⁶；使用保持方法时冻结编码器、关闭熵奖励 — [arXiv:2402.02868](https://arxiv.org/html/2402.02868v2)【本次核实】
- 同上的两个机制：**状态覆盖差距**（预训练策略在"远"状态上好、在"近"状态上差，先学"近"时把"远"忘掉、事后很难恢复）适合 BC；**不完美克隆差距**（预训练策略处处尚可，但小误差使智能体很少到达"远"状态，那里的能力退化）适合 KS；KS 在状态覆盖差距下失败，因为早期数据里根本没有旧技能状态；作者提醒：若预训练策略本身次优，保持手段可能阻碍提升 — [arXiv:2402.02868](https://arxiv.org/html/2402.02868v2)【本次核实】
- 摘要中的总数字：NetHack Human Monk 场景神经网络最佳成绩从约 5K 提到 10K 以上 — [ICML 2024 / PMLR 235:53039–53078](https://proceedings.mlr.press/v235/wolczyk24a.html)【本次核实】；注意：本次网页抓取工具给出的正文总结写成"超过 1010K、22 倍、此前 SOTA 约 55K"，与摘要矛盾，判断为抓取总结出错，以摘要为准。
- 足球 OP3 的自适应 KL 权重（见问题 5）：λ 由"Q 是否超过阈值"自动调节，低于阈值时偏向模仿老师、高于阈值时偏向纯 RL — [arXiv:2304.13653](https://arxiv.org/html/2304.13653v2)【本次核实】
- Liu 2025 人形羽毛球：没有 KL、冻结或回放；每阶段从上一阶段检查点继续，S3 去掉步法塑形项以减少梯度冲突；S3 仍提升挥拍奖励 3–5%、降低能耗约 20% — [arXiv:2511.11218](https://arxiv.org/html/2511.11218v2)【本次核实】
- ULC 的"残差动作"：手臂最终指令 = 网络输出 + 插值得到的期望位置，作者称期望位置相当于前馈、网络只学修正；顺序习得 + 门控课程被作者称为防遗忘手段，但没有直接测遗忘，唯一证据是去掉后躯干误差约翻倍 — [arXiv:2507.06905](https://arxiv.org/html/2507.06905v2)【本次核实】
- 乒乓：专项控制器从通用控制器继续训练 3–12 亿步；上旋修正用约 2.8k–5k 参数的 FiLM 适配层，只训练 5k 步 — [arXiv:2408.03906](https://arxiv.org/html/2408.03906v3)【本次核实】
- Deep Whole-Body Control 的优势混合：联合训练手臂和腿时按因果结构混合两个子任务的优势，避免一方压制另一方 — [arXiv:2210.10044](https://arxiv.org/abs/2210.10044)【本次核实：摘要级】
- Parkour in the Wild：蒸馏后 RL 微调、可反复微调，但摘要未说明防遗忘做法 — [arXiv:2505.11164](https://arxiv.org/abs/2505.11164)【本次核实：摘要级】
- PPO 原文提供"自适应 KL 惩罚"变体（按目标 KL 动态调整系数）作为截断目标的替代（Schulman 等 2017，arXiv:1707.06347）；Kickstarting（Schmitt 等 2018，arXiv:1803.03835）用逐步衰减的蒸馏损失让学生从老师起步；残差策略学习（Silver 等 2018，arXiv:1812.06298；Johannink 等 ICRA 2019，arXiv:1812.03201）在固定基础控制器上学残差；EWC（Kirkpatrick 等 PNAS 2017，DOI 10.1073/pnas.1611835114）；Progressive Networks（Rusu 等 2016，arXiv:1606.04671）冻结旧列、加新列与侧向连接【均未核】

### Inferences
- **在 RSL-RL 里加 KL-to-reference 的做法**：参考策略 π_ref = 冻结的 M4（或冻结的 M2+M4 组合）；高斯策略之间的 KL 有闭式解，直接在 PPO 的损失里加 β·KL(π_θ‖π_ref)，在当前 rollout 状态上算（= KS）。按 Wołczyk 的结论，还要加一个 BC 项：保存 M4 预训练时的状态缓冲（步法、回位、各种击球点），每个更新批次抽一部分算 KL(π_ref‖π_θ)。β 可学足球 OP3 用"性能阈值"自适应，或按 Wołczyk 的 NetHack 设置指数衰减（KS 0.5、衰减 0.99998/步）作为起点。
- **混入旧任务环境**：比回放更符合 on-policy 的 PPO：把一部分并行环境（例如 10–30%，比例无文献依据，需扫参数）继续跑 M4 的目标跟踪任务，奖励用 M4 原奖励。这等价于多任务训练，能同时覆盖"状态覆盖差距"。
- **critic 的处理**：联合微调时 M4 原 critic 的价值尺度对应 M4 奖励，不能直接用于比赛奖励；常见做法是先冻结 actor、只训 critic 一段时间再放开 actor（Wołczyk 关闭熵、冻结编码器的做法同属"减少早期破坏"一类）。这是常规经验，未找到专门针对机器人的定量证据。
- **冻结 / 残差 / 适配层这几种"结构性"保护**：
  - 冻结 M4、只训 M2：最安全，Hoeller、乒乓都这样做；代价是 M4 的能力上限就是系统上限。
  - M4 冻结 + 并联一个小残差网络 Δa = r_θ(obs, g)，输出加到 M4 的关节目标上（残差策略学习 / ULC 的残差思路），残差输出限幅、初始化为 0：部署物仍是神经网络之和，合规；偏离受限幅保护。
  - FiLM 适配层（乒乓）：只训练少量调制参数，同样合规。
  - 以上三者都不需要 KL 项，可以和 KL 组合。
- **对本项目的顺序建议（推断）**：先"冻结 M4 训 M2"，只有当评测显示 M4 是瓶颈时再联合微调；联合微调时优先"残差 / 适配层 + 混入旧任务环境"，KL 作为补充。Liu 2025 表明不加任何保护的分阶段续训也能工作，但他们的后续阶段仍在同一类状态上（击球），我们从单机步法到对战的状态分布变化更大，遗忘风险更高。
- **评估遗忘**：联合微调期间固定一组 M4 基准测试（到达率、击中率、跌倒率，按记忆中"只按任务指标比较、按窗口平均"的习惯）定期跑，作为是否触发更强保持的依据。

### Gaps
- 没找到人形 / 足式机器人里"PPO 微调 + KL-to-reference"防运动技能遗忘的定量对照（足球 OP3 的 KL 用于蒸馏阶段，不是微调阶段）。
- 没找到旧任务混合比例的定量研究。
- Parkour in the Wild 正文中的微调做法、PPO 自适应 KL、残差 RL、EWC、Progressive Networks 本次均未核对原文。

### 本节文献（BibTeX 信息）
- Wołczyk, Maciej; Cupiał, Bartłomiej; Ostaszewski, Mateusz; Bortkiewicz, Michał; Zając, Michał; Pascanu, Razvan; Kuciński, Łukasz; Miłoś, Piotr. 2024. *Fine-tuning Reinforcement Learning Models is Secretly a Forgetting Mitigation Problem*. ICML 2024, PMLR 235: 53039–53078. arXiv:2402.02868.【本次核实】
- Schulman, John; Wolski, Filip; Dhariwal, Prafulla; Radford, Alec; Klimov, Oleg. 2017. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.【未核】
- Schmitt, Simon 等. 2018. *Kickstarting Deep Reinforcement Learning*. arXiv:1803.03835.【未核】
- Silver, Tom; Allen, Kelsey; Tenenbaum, Josh; Kaelbling, Leslie. 2018. *Residual Policy Learning*. arXiv:1812.06298.【未核】
- Johannink, Tobias 等. 2019. *Residual Reinforcement Learning for Robot Control*. ICRA 2019. arXiv:1812.03201.【未核】
- Kirkpatrick, James 等. 2017. *Overcoming Catastrophic Forgetting in Neural Networks*. PNAS 114(13): 3521–3526. DOI 10.1073/pnas.1611835114.【未核】
- Rusu, Andrei A. 等. 2016. *Progressive Neural Networks*. arXiv:1606.04671.【未核】
- （Haarnoja 2024、Liu 2025、ULC 2025、D'Ambrosio 2024、Fu 2022、Rudin 2025 见前文）
