# 机器人与深度强化学习中受神经科学启发、或靠结构手段抑制抖动的方法：实测效果、失效方式、代价，以及对 Booster T1 羽毛球步法训练的适用性

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../运动神经科学对抑制抖动的启示.md)。疾病与机器人只作机制类比；题录核实不等于内容或因果核实，翻转率不能单独确定频率与振荡来源。

> 调研时间：2026-11-04（服务器时间 CST）。调研范围：已实现的仿生或结构性抗抖方法（基底节门控、小脑预测、脊髓/肌肉/CPG、协同与隐动作空间、能耗奖励、门控惩罚被钻空子、约束式 RL）。
> 约定：**[硬件]** 表示有实机结果；**[仅仿真]** 表示只有仿真结果；**[推断]** 表示本笔记作者的推理，没有文献直接支持；**[未核实]** 表示书目或内容没有在本次会话中打开原文确认。
> 我方约束速记：提交的 TorchScript 模型必须是从观测到关节动作的**无状态神经网络**，网络内不能有手写决策规则；观测里已包含上一步动作；训练期的损失、奖励、课程、仿真执行器模型和观测特征都允许；多个网络拼接可以，但每个部分都必须是神经网络。

---

## 问题 1：基底节式动作选择、门控、"默认抑制"与动作保持/重复头，能否减少连续控制里的抖动？

### Takeaway
基底节门控已经在**移动机器人行为切换**上实现过（Prescott 等 2006），但在**深度 RL 连续关节控制**中，我没有找到用显式"抑制门"来抗抖、并测量了抖动的工作。与"默认抑制"最接近、又能用于连续控制的深度 RL 实现是 TAAC：一个二元头每步选择"沿用上一步动作"还是"采用新动作"（NeurIPS 2021）。作者报告训练出的策略在连续任务上也频繁重复动作，但**没有报告平滑度指标**。FiGAR、TempoRL 一类"重复 k 步"的方法在推理时需要计数器状态，违反我们的无状态要求。

### Cited Findings
- **基底节机器人模型（行为层面，不是关节层面）：** Prescott、Montes González、Gurney、Humphries、Redgrave 把 Gurney–Prescott–Redgrave 的基底节计算模型嵌入机器人，用来解决行为之间的竞争。该模型在多种感觉和动机条件下都能有效选择动作；当存在多个高显著性选项时，机器人出现了类似动物冲突情境下的"行为崩溃"。见 *Neural Networks* 19:31–61（2006），DOI 10.1016/j.neunet.2005.06.049 — [White Rose 预印本](https://eprints.whiterose.ac.uk/107037/1/Prescott%20Neural%20Networks%202006%20Preprint1.pdf)；[摘要记录](https://bohrium.dp.tech/paper/arxiv/907eea61d8a1b57b3368c7f154bcd68bce12a7fe3a9918b6bbaf5e947da89a1b)
- 检索摘要还提到：Prescott 等（2002）的机器人基底节模型会随相对"显著性"的变化在竞争通道之间切换；Girard 等（2003）报告这种选择方式**避免了"犹豫抖动"（dithering），并且比赢者通吃更省能量**。这一条来自检索结果的二手摘要，我没有打开原文，**[未核实]** — [检索结果中的 White Rose 记录](https://eprints.whiterose.ac.uk/id/eprint/114160/)
- 我**没有找到**把显式抑制门用于连续控制、并且是深度 RL 智能体的工作。找到的近邻有三类：(a) 一篇 2026 年的脉冲神经网络架构，用基底节通过"去抑制"在手臂动作和行走动作之间选择（arXiv 2606.11034，未读全文）；(b) 连续动作空间的离策略基底节 RL 模型（arXiv 2207.00636）；(c) 受基底节"运动程序"启发的技能编码预训练方法 CMS-PRL（arXiv 2311.07822）— [arXiv 2606.11034](https://arxiv.org/pdf/2606.11034)；[arXiv 2207.00636](https://pdf.arxiv.org/pdf/2207.00636)；[arXiv 2311.07822](https://arxiv.org/html/2311.07822v4)
- **TAAC（"执行还是重复"门，连续控制）：** Yu、Xu、Zhang 加了第二阶段的二元策略，在"上一步动作"和"新提出的动作"之间二选一，并配了为动作重复设计的 compare-through Q 算子。在 14 个连续控制任务上优于多个强基线；作者发现训练好的策略**即使在连续任务上也频繁重复动作**。NeurIPS 2021，arXiv 2104.06521，代码在 github.com/hnyu/taac — [arXiv](https://arxiv.org/abs/2104.06521)；[NeurIPS 页面](https://neurips.cc/virtual/2021/poster/28750)
- **FiGAR（Learning to Repeat）：** 智能体同时选择动作和重复该动作的步数。在 Atari 上用 A3C、在 MuJoCo 上用 TRPO、在 TORCS 上用 DDPG 做了测试。ICLR 2017，arXiv 1702.06054。它把 Lakshminarayanan 等（2016）的 Dynamic Frameskip DQN 视为首个"动态动作重复"工作，后者只适用于离散动作 — [ar5iv](https://ar5iv.arxiv.org/html/1702.06054)；[ICLR 归档](https://mlanthology.org/iclr/2017/sharma2017iclr-learning)
- **TempoRL：** 在状态之间引入跳跃连接，学一个"跳过几步"的策略，沿跳跃重复同一动作；比普通 Q-learning 快一个数量级学到成功策略。ICML 2021，arXiv 2106.05262。摘要**没有提到平滑度或动作切换次数** — [arXiv](https://arxiv.org/abs/2106.05262)
- **可变控制频率与"弹性时间步"（介于间歇控制和动作保持之间）：** Wang 与 Beltrame 的 SEAC 让策略同时输出动作和这一步的持续时间，报告回报更高、完成任务更快、计算更少；VTS-RL 系列对每次决策收费，以减少不必要的动作。检索摘要指出后续的 MOSEAC 只在仿真中验证 — [arXiv 2401.09286](https://www.arxiv.org/abs/2401.09286)；[arXiv 2402.14961](https://arxiv.org/pdf/2402.14961.pdf)；[arXiv 2406.01521](https://arxiv.org/pdf/2406.01521.pdf)；[arXiv 2407.00290](https://arxiv.org/pdf/2407.00290.pdf)

### Inferences
- **[推断] 与"默认抑制"对应、又满足无状态要求的结构，只有每步门控这一种。** 做法是 `a_t = g(o)·a_{t-1} + (1−g(o))·π(o)`，其中 g 是网络的 sigmoid 输出，`a_{t-1}` 直接取自观测。它和 GRU/LSTM 的门同构，可以说"所有部分都是神经网络"；但"与上一步动作做凸组合"本身是一条固定公式，性质与"在模型里用 last_action 做指数滤波"相同，属于**灰区**，需要用户或助教裁定。FiGAR、TempoRL、SEAC 需要"还剩几步"的内部计数，或者需要环境改变步长，**不符合**无状态 50 Hz 推理。
- **[推断] 可以只在训练期借用 TAAC 的思路，模型不改结构。** 例如把"变化量的 L1 惩罚"当作"每次决策的成本"：L1 范数会促使变化稀疏，动作呈分段常值，接近间歇控制；L2 惩罚则让每一步都小幅变化。这是凸优化里关于稀疏性的一般结论（类比全变差），没有找到机器人论文直接比较 L1 和 L2 动作变化惩罚对翻转率的影响。van Marum 等的人形站立/行走奖励正好用的是 L1 形式，`exp(−0.02·Σ|a_t−a_{t−1}|)`（见问题 6）。
- **[推断] Prescott 报告的"多个高显著选项时行为崩溃"，可能对应我们"等待时原地踏步"的现象。** 等待期的目标不明确，几个"子目标"势均力敌（保持平衡、对准下一个落点、维持姿势），策略在它们之间来回切换。基底节模型的解法是让一个"默认/保持"通道持续占优，只有当竞争输入的显著性超过阈值时才切换。在 RL 中对应的做法是：让"保持不动"成为等待阶段回报**最高**的状态，而不是被惩罚**最少**的状态（见问题 6）。

### Gaps
- 没有找到任何基底节式门控或动作重复方法在**连续关节控制**中测量方向翻转率、二阶差分或 FFT 平滑度的数据；TAAC 只报告了"重复频繁"。
- Girard 等（2003）"避免 dithering、省能"的原文和数值没有核实。
- 我们的规则写的是"网络内不得有手写决策规则"；门控凸组合是否违规，需要课程方确认，文献里没有答案。

---

## 问题 2：受小脑启发的方法（内部/前向模型、反馈误差学习、自适应滤波、延迟补偿的观测历史）能否减少延迟下的振荡？

### Takeaway
小脑启发控制在**机械臂、机器人眼**等系统上已有实现，最相关的是 Abadía 等 2021 年发表在 *Science Robotics* 上的工作：用小脑样脉冲网络应对**非确定性延迟**。但我没能取得它的定量结果（全文被拦截）。在深度 RL 腿足和人形机器人里，"小脑功能"实际上由**观测历史或动作历史**加**域随机化的延迟**承担：humanoid-gym 堆叠 15 帧观测，Visual CPG-RL 报告"带记忆的策略"对 90 ms 感知延迟更鲁棒。没有找到专门测量"加历史前后抖动变化"的论文。

### Cited Findings
- **Abadía、Naveros、Ros、Carrillo、Luque（2021）**：控制回路中计算和传输的可变延迟是不稳定的主要来源；经典延迟补偿不适合协作机器人的非线性动力学和柔顺关节。作者把一个"自适应、柔顺、鲁棒"的小脑样脉冲神经网络控制器放在机器人反馈回路的核心，依据是小脑通过关联当前和过去的感觉运动信号来预测运动指令，从而补偿人类几十毫秒的感觉运动延迟。*Science Robotics* 6(58)，DOI 10.1126/scirobotics.abf2756 — [UGR 摘要页](https://acn.ugr.es/publication/abadia2021/)；[UGR 文献记录](https://produccioncientifica.ugr.es/documentos/61c78a476e227a5e5cc00992?lang=en)
- **反馈误差学习（FEL）：** 它被视为小脑微回路在"受控对象补偿"中作用的最完整模型，可追溯到 Kawato（1990），Wolpert 等（1998）沿用了这一架构。Gomi 与 Kawato（1992）把反馈控制器的输出当作运动指令误差的近似，用来训练逆模型 — 见检索到的综述片段：[Frontiers in Computational Neuroscience 2015](https://frontiersin.org/articles/10.3389/fncom.2015.00039/full)；[White Rose](https://eprints.whiterose.ac.uk/1431/1/stone.j.w2.pdf)
- **Porrill 与 Dean 的递归小脑回路（自适应滤波器）：** 在一个仿真的两关节机械臂上，他们证明这种学习规则不需要实际拿不到的"运动误差"信号；他们对 FEL 的主要批评是它需要复杂的参考结构 — [White Rose 78870](https://eprints.whiterose.ac.uk/id/eprint/78870/)。**[仅仿真]**
- **Anderson 等：** 用自适应滤波器小脑模型稳定由气动人工肌肉驱动的机器人眼，学习规则在计算上类似最小均方（LMS）。**[硬件]**，数值未读 — [UWE 仓库](https://uwe-repository.worktribe.com/output/1003879/cerebellar-inspired-adaptive-control-of-a-robot-eye-actuated-by-pneumatic-artificial-muscles)
- **Tolu 等（2012）：** 小脑启发的机械臂控制，全文 PDF 在 UGR，未读 — [PDF](https://www.ugr.es/~jesusgarrido/pdf/tolu2012.pdf)
- **人形 RL 中"历史即小脑"的工程做法：** humanoid-gym 的配置是 `frame_stack = 15`、`num_single_obs = 47`，演员网络的观测维数为 705；同时做了 `action_delay = 0.5`、`action_noise = 0.02` 的域随机化，控制频率 100 Hz — [humanoid_config.py](https://raw.githubusercontent.com/roboterax/humanoid-gym/main/humanoid/envs/custom/humanoid_config.py)
- **Booster Gym（同为 T1）：** 演员网络的观测是带噪本体感觉、上一步动作、速度指令和步态周期（cos/sin），论文表格里**没有列历史堆叠**；仿真中感知到执行的延迟随机化范围为 0–20 ms，实机往返延迟实测 9–12 ms，策略推理不到 1 ms，控制频率 50 Hz — [arXiv 2506.15132 HTML](https://arxiv.org/html/2506.15132v1)
- **Visual CPG-RL：** 作者报告 CPG、显式的振荡器间耦合和"带记忆的策略表示"都有益于能效、对噪声和 **90 ms 感知延迟**的鲁棒性以及跟踪性能。Unitree Go1，**[硬件]** — [arXiv 2212.14400](https://arxiv.org/pdf/2212.14400)
- **LCP 论文的一个旁证：** 只对当前观测施加 Lipschitz 惩罚，"仍会因为历史的变化而不平滑"，所以他们把惩罚施加到包括历史在内的整个输入上 — [arXiv 2410.11825v3](https://arxiv.org/html/2410.11825v3)

### Inferences
- **[推断] 我们的延迟会把高增益反馈推向振荡。** 50 Hz 时一步是 20 ms，10–40 ms 的随机指令延迟意味着发出时有 0.5–2 步的指令"在途"。观测里只有 `a_{t−1}`，策略无法知道 `a_{t−2}` 是否已生效，只能看到关节响应的滞后。高增益反馈遇上不确定延迟是典型的极限环来源，这与"方向翻转率 15–25%"和"等待时手臂 2–7 rad/s 乱甩"相符。
- **[推断] 小脑式补偿在我们规则下最干净的实现是"传出拷贝"（efference copy）作为观测特征。** 把最近 2–3 步动作，以及 3–5 帧本体感觉（关节位置/速度、IMU）的历史放进观测。这完全是观测特征，模型仍然无状态（帧堆叠由环境或 `player_cfg.py` 提供，按 AGENTS.md 两边必须同步）。Booster Gym 的延迟范围（0–20 ms）只有我们的一半，却只用上一步动作，**不能**直接说明我们也够用。
- **[推断] 一个可选的"前向模型"辅助损失：** 训练期让一个辅助头从当前观测和动作预测下一步关节状态或基座速度，与策略共享编码器，提交时丢掉辅助头。这属于"训练期损失"，合规。文献中没有找到专门用它压抖动的人形 RL 实证。
- **[推断] 把低通滤波放进模型会进一步增加相位滞后。** 在已有 10–40 ms 延迟的情况下，这会缩小稳定裕度，与小脑思路的"预测、超前"相反。

### Gaps
- Abadía 等 2021 的定量结果（机器人型号、延迟范围、有无小脑模块时的误差或振荡）没有取到：UGR 仓库的 PDF 被反爬拦截，Science 页面需要订阅。
- 没有找到在人形或腿足 RL 中做"有无动作历史、有无观测历史"的**抖动**消融（只有对鲁棒性和跟踪的消融）。
- Kawato 1987/1990、Gomi & Kawato 1992 的原文没有打开。

---

## 问题 3：脊髓与肌肉启发的方法和"平滑正则化"家族（CPG+RL、反射层、肌肉执行器、网络内滤波层、Lipschitz/谱归一化、CAPS、L2C2、LipsNet、bang-bang）：哪些在腿足实机上站得住？

### Takeaway
有**实机和定量**证据的是"训练期正则化"这一族：CAPS（四旋翼实机，功耗降低约 80%）；LCP（4 款人形实机，动作抖动比"无平滑"低 92%，任务回报降低约 10%）；Christmann 等 2024 年的系统基准（四足实机，L2C2 和 LipsNet+L2C2 的权衡最好，平滑度提升约 27%，最坏情况性能下降 2.8%）。架构上的硬约束（局部谱归一化、Liu-Lipschitz）**平滑但常常严重掉性能**；低通滤波平滑效果不如正则化，而且降低探索和回报。CPG+RL 在四足上有实机结果，但主要价值在步态生成和能效，不是抗抖。肌肉模型（MyoSuite、DEP-RL）全部是仿真，对我们实用性低。Seyde 等指出，PPO/SAC 类策略天然倾向于"碰边界"（bang-bang），动作惩罚能缓解，但会降低名义回报。

### Cited Findings
**3a. CAPS（时间与空间平滑正则）**
- Mysore、Mabsout、Mancuso、Saenko 提出 CAPS，用来减少神经网络控制器控制信号中的高频振荡；在**真实四旋翼**上，平滑后的控制器功耗**降低近 80%**，而且在训练过程中始终能飞。ICRA 2021，arXiv 2012.06644 — [arXiv](https://arxiv.org/abs/2012.06644)。**[硬件]**
- CAPS 提出的平滑度指标被后续工作沿用：`Sm = 2/(n·f_s) · Σ M_i·f_i`，即 FFT 幅值加权的平均频率，越低越平滑 — [Christmann 等 HTML](https://arxiv.org/html/2410.16632)

**3b. 系统基准：Christmann、Luo、Mandala、Chen（IROS 2024）**
- 比较了 7 种方法，分两类：损失正则（CAPS、L2C2）和架构方法（Local SN、Liu-Lipschitz、LipsNet），外加两种混合（LipsNet+CAPS、LipsNet+L2C2）。每种方法 9 个种子；**低通滤波被刻意排除在外**，**梯度惩罚不在比较之列** — [arXiv HTML](https://arxiv.org/html/2410.16632)
- **Isaac Gym 任务**（回报↑ / Sm↓）：在四足 **Velocity** 任务上，Vanilla 为 5.98/0.40，CAPS 为 5.99/0.40（几乎没有效果），L2C2 为 5.86/0.52（更差），Local SN 为 5.71/0.35，Liu-Lipschitz 为 5.34/0.24，LipsNet 为 5.86/0.30，LipsNet+L2C2 为 5.83/0.26。在 **ShadowHand** 上，Vanilla 为 5025/1.82，Local SN 为 **166**/0.09（性能崩溃），LipsNet+CAPS 为 3923/1.58 — [arXiv HTML](https://arxiv.org/html/2410.16632)
- 汇总（不计 Ant 和 Lunar）：LipsNet+L2C2 平滑度提升约 26.8%，最坏情况回报下降 2.8%（Imitation 任务）；LipsNet+CAPS 平滑度提升约 28.4%，但最坏情况回报下降 21.9%（ShadowHand） — [arXiv 摘要](https://arxiv.org/abs/2410.16632)；[HTML](https://arxiv.org/html/2410.16632)
- **实机**（论文正文没有点名的四足，三个运动任务）：单是**域随机化就已经提高了平滑度**；L2C2 和 LipsNet+L2C2 明显比 Vanilla 平滑，任务表现相当；但在 Imitation 和 Handstand 两个任务上，**有好几种方法比只用域随机化的基线还不平滑**。作者给实践者的建议是用 L2C2 或 LipsNet+L2C2 — [HTML](https://arxiv.org/html/2410.16632)。**[硬件]**
- 失效方式：Local SN 和 Liu-Lipschitz 很平滑但掉性能严重；LipsNet 不稳定，在 Ant 和 Reacher 上明显差于 Vanilla；在 Lunar 上混合方法可能"早期陷入只优化平滑度"，作者建议做更好的超参搜索和**调度**；官方 LipsNet 代码的激活函数与论文不一致（线性还是 softplus） — [HTML](https://arxiv.org/html/2410.16632)

**3c. LCP（对观测的梯度惩罚，人形实机）**
- 目标函数为 `max J(π) − λ_gp·E[‖∇_s log π(a|s)‖²]`，主实验 λ_gp = 0.002，消融测试了 0、0.001、0.005、0.01。输入为步态相位、指令、关节位置和速度、上一步动作（按滑动均值和标准差归一化），惩罚施加在**整个输入，包括 ROA 的观测历史**上 — [arXiv 2410.11825v3](https://arxiv.org/html/2410.11825v3)
- Isaac Gym 结果（动作抖动指动作的三阶导数）：无平滑为 42.19 ± 4.72，回报 28.87；平滑奖励为 5.74，回报 26.56；低通滤波为 7.86 ± 3.00，回报 24.98；LCP 为 **3.21**，回报 26.03。能耗方面，无平滑为 42.68，LCP 为 24.57。相对"无平滑"，LCP 的抖动降低约 92%、回报降低约 10%；相对"平滑奖励"，LCP 的抖动再降约 44%，回报低约 2%。低通滤波回报最低，作者归因于**探索减少** — [arXiv HTML](https://arxiv.org/html/2410.11825v3)
- 实机平台为 Fourier GR1T1/GR1T2、Unitree H1 和 Berkeley Humanoid。平地上的动作抖动约为：GR1 1.12、H1 1.11、Berkeley 1.56。**[硬件]** — [arXiv HTML](https://arxiv.org/html/2410.11825v3)
- 作者自述的局限：**λ_gp 敏感**，太小仍抖，太大则动作迟缓、回报低、学得慢；只评估了基础行走，**没有测试跑、跳等动态技能** — [arXiv HTML](https://arxiv.org/html/2410.11825v3)

**3d. 低通滤波（在网络外或网络内）**
- LCP 论文把低通滤波和平滑奖励归为"不可微、需要逐平台大量调参"的手段，并在仿真中测得低通滤波的抖动（7.86）和回报（24.98）都不如 LCP 和平滑奖励 — [arXiv 2410.11825v3](https://arxiv.org/html/2410.11825v3)
- 实践现状：humanoid-gym 和 Booster Gym 两个人形框架都**没有使用低通滤波**，只靠奖励项（humanoid-gym 的 `action_smoothness = −0.002`；Booster 的 `action rate −1.0`、关节加速度 −1e−7、基座加速度 −1e−4） — [humanoid_config.py](https://raw.githubusercontent.com/roboterax/humanoid-gym/main/humanoid/envs/custom/humanoid_config.py)；[Booster Gym HTML](https://arxiv.org/html/2506.15132v1)

**3e. bang-bang 倾向（Seyde 等）**
- 训练出的智能体经常偏好动作空间的边界，与最优控制中的 bang-bang 现象相符；把高斯策略换成只取两端的伯努利策略，在多个基准上达到 SOTA — [arXiv 2111.02552](https://arxiv.org/abs/2111.02552)
- 正文：动作惩罚（二次幅值成本加差分成本）"有助于缓解 bang-bang 行为"，但"步态的鲁棒性只略有提高"；修改后的奖励"可能降低按名义奖励衡量的性能"（在 Quadruped 上观察到）；"只要用最大化奖励去换取最小化动作成本，探索就会受阻"；"机器人动力学会像低通滤波器一样平滑 bang-bang 输入的跳变"；切换式控制"可能危及稳定并加速磨损" — [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2111.02552)
- 发表信息：arXiv 页面没有写会议；ar5iv 正文致谢了 "NeurIPS reviewers"，据此推测是 NeurIPS 2021，**[未在会议论文集中核实]** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.02552)

**3f. 平滑探索（训练期噪声结构）**
- gSDE（Raffin、Kober、Stulp，CoRL 2021，PMLR 164:1634–1644）：逐步独立的高斯噪声在实机上会产生"抖动的运动"，gSDE 改用状态相关、按周期重采样的噪声；**重采样间隔在任务性能和运动平滑之间做权衡**。在肌腱驱动弹性机器人、四足和 RC 车三台实机上验证 — [arXiv 2005.05719](https://arxiv.org/pdf/2005.05719)；[CoRL 归档](https://mlanthology.org/corl/2021/raffin2021corl-smooth)。**[硬件]**
- Lattice（Chiappa、Marin Vargas、Huang、Mathis，NeurIPS 2023）：在策略网络的隐状态上加时间相关噪声；在 MyoSuite 肌肉骨骼任务中，找到的策略**能耗降低 20–60%**；在 PyBullet Humanoid 上回报比非结构化探索高 18% — [arXiv 2305.20065](https://arxiv.org/abs/2305.20065v1)；[NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/b0ca717599b7ba84d5e4f4c8b1ef6657-Paper-Conference.pdf)。**[仅仿真]**

**3g. CPG+RL**
- CPG-RL（Bellegarda 与 Ijspeert，RA-L 7(4)，2022，DOI 10.1109/LRA.2022.3218167）：策略调节耦合振荡器的幅值和频率，步态由 CPG 生成；迁移到 Unitree A1 实机；能承受 13.75 kg 附加负载（标称质量的 115%）；不做域随机化、只用很少的反馈（接触布尔量加振荡器状态）也能部署 — [arXiv 2211.00458](https://arxiv.org/abs/2211.00458)；[EPFL 仓库](https://infoscience.epfl.ch/handle/20.500.14299/192906)。**[硬件]**
- 人形框架里的"轻量 CPG"是一个步态相位时钟观测：humanoid-gym 用 stance mask 奖励足接触；Booster Gym 在站立指令下**把步态周期置零** — [humanoid_env.py](https://raw.githubusercontent.com/roboterax/humanoid-gym/main/humanoid/envs/custom/humanoid_env.py)；[Booster Gym HTML](https://arxiv.org/html/2506.15132v1)

**3h. 肌肉模型与 DEP-RL**
- DEP-RL（Schumacher、Haeufle、Büchler、Schmitt、Martius，ICLR 2023 oral）：用差分外在可塑性（DEP）这种自组织机制做探索，在最多 120 块肌肉的到达和奔跑任务上优于现有方法；作者指出过驱动系统需要**跨动作相关的噪声**才能有效探索 — [arXiv 2206.00484](https://arxiv.org/pdf/2206.00484.pdf)；[ICLR](https://iclr.cc/virtual/2023/poster/11618)。**[仅仿真]**
- 我没有找到把 Hill 型肌肉执行器用于电机驱动人形 RL、并测量抖动的实机工作。

### Inferences
- **[推断] LCP 在我们这里伤害"就绪率"，有机理上的解释。** 全局 Lipschitz 约束等于限制了"状态变化到动作变化"的反馈增益。要在击球时刻**精确刹停**，策略在目标附近需要高增益（速度误差稍大就要强力制动）。增益被压低后，机器人的减速变成"缓慢衰减"，于是带着 0.45 m/s 的速度到达。LCP 原文只评估行走速度跟踪，没有测精确停止类任务，作者也承认 λ 大了"迟缓"。我们的 λ = 0.001 已经比论文的 0.002 小，仍然伤到就绪率，说明这类任务对 Lipschitz 约束更敏感。
- **[推断] 更适合我们的平滑正则是"局部、只针对噪声尺度"的空间平滑。** L2C2 一类方法只约束 s 与 s+小扰动之间的动作差，不压整体增益；Christmann 的实机结论也推荐 L2C2。另一种做法是把梯度惩罚**只施加到噪声主导的输入维度**（关节速度、IMU 角速度、上一步动作），**不施加到任务关键维度**（目标相对位置、击球倒计时、相位）。这两者都是训练期损失，合规。文献中没有找到"按维度挑选惩罚"的消融。
- **[推断] 先查 bang-bang。** 统计动作是否经常贴着裁剪边界或 tanh 饱和区。如果是，15–25% 的方向翻转有一部分来自"边界切换"，Seyde 的发现表明这时小的幅值惩罚（例如 humanoid-gym 那样的 `0.05·|a|` 项）比二阶差分惩罚更对症。
- **[推断] 网络内低通滤波（一阶 EMA，用观测里的 `a_{t−1}`）属于灰区，而且证据显示它不是最优解。** 它在仿真中的抖动和回报都不如正则化（LCP 表 I），还会增加相位滞后。它唯一的优点是可以直接限制最大变化率，不需要训练。
- **[推断] 如果先在仿真里切到 gSDE 或 pink noise，可能让训练过程中的动作更平滑，但对确定性均值策略的翻转率影响不确定。** gSDE 论文强调的是实机训练时的平滑，不是部署时均值策略的平滑。RSL-RL 默认使用逐步独立高斯噪声。

### Gaps
- Christmann 实机四足的型号、实机 Sm 数值（只在图 3 中）没有取到；他们没有测试梯度惩罚或 LCP。
- 没有找到 CAPS、L2C2、LipsNet 在**人形**上的实机结果。
- LipsNet（Song 等，ICML 2023）和 L2C2（Kobayashi 2022）的原文没有打开，相关数值都来自 Christmann 的复现。
- 没有找到在"接近目标精确停止"类任务上比较平滑方法的工作；我们的"就绪率崩溃"这种失效方式，文献没有直接报告。

---

## 问题 4：协同（synergy）、隐动作空间和运动先验（PCA 动作空间、PULSE、ASE/CALM、AMP）能否减少无关关节（例如空闲手臂）的抖动？

### Takeaway
协同和隐空间方法在**肌肉骨骼仿真和图形学人形**上显著降维、提效、节能（SAR 在 MyoLegs 上 3–5M 步学会行走；PULSE 用 32 维隐空间覆盖 AMASS 中 99.8% 的动作；Lattice 能耗降低 20–60%）。但它们**都依赖参考动作数据或预训练的技能库**，而且我没有找到专门测量"空闲手臂抖动"的指标。用户已经明确不再增加 AMP 参考数据。在不加数据的前提下，针对上肢最直接的证据来自 2026 年的 DeCap：把上半身和下半身的平滑度**分组做成约束**，上半身动作变化率降低 2.5 倍、加速度降低 2.18 倍（实机人形）。

### Cited Findings
- **SAR（Berg、Caggiano、Kumar，RSS 2023）：** 从"玩耍"中学到的行为里提取肌肉协同动作表示，再复用到新任务；在 MyoLegs 上用 3–5M 步学会鲁棒行走，在 MyoHand 多物体操作上成功率超过 70%（基线不到 20%），并能零样本泛化到分布外条件；还测试了全身人形行走 — [arXiv 2307.03716](https://arxiv.org/abs/2307.03716)。**[仅仿真]**
- **PULSE（Luo 等，ICLR 2024 spotlight）：** 先训练一个动作模仿器，再用变分信息瓶颈蒸馏出概率隐空间，同时学习一个以自身状态为条件的先验；隐空间 32 维，覆盖 AMASS 中 99.8% 的动作；消融显示**在隐空间上直接做 RL 优化不稳定**，所以必须从模仿器蒸馏 — [arXiv 2310.04582](https://arxiv.org/html/2310.04582v1)；[GitHub](https://github.com/ZhengyiLuo/PULSE)。**[仅仿真]**
- **AMP 在实机上的使用（Escontrela 等，IROS 2022）：** 风格奖励从**几秒钟德国牧羊犬动捕数据**中学来，与简单任务奖励组合；带运动先验的策略运输成本（CoT）更低，并且在不同速度之间产生更节能的自然步态切换；Unitree A1 实机，代码基于 legged_gym — [项目页](https://xbpeng.github.io/projects/AMP_Locomotion/index.html)；[arXiv 2203.15103](https://arxiv.org/abs/2203.15103)。**[硬件]**
- **Lattice：** 时间相关的隐空间噪声让 MyoSuite 中的策略能耗降低 20–60%，作者推测原因是它比标准探索更多地降低了"内在维度" — [arXiv 2305.20065](https://arxiv.org/abs/2305.20065v1)。**[仅仿真]**
- **DeCap（Panchal、Kleyko、Artan、Loutfi，arXiv 2609.24552，2026-09，预印本）：** 用约束式 RL 把全身平滑度拆成上半身和下半身两个约束组，接近极限时启用有界的屏障惩罚；与奖励式平滑策略相比，**上半身动作变化率降低 2.50 倍、加速度降低 2.18 倍**；摘要称一套固定的约束可以迁移到多种地形，减少调奖励。实机人形，型号在摘要中没有给出；检索摘要提到对比实验用了 Unitree G1，**[未核实]**；任务性能数值在摘要中没有给出 — [arXiv 2609.24552](https://arxiv.org/abs/2609.24552)
- **人形上肢的其他处理（未读全文，仅作线索）：** "Hold My Beer"（arXiv 2505.24198）对末端执行器的加速度、角加速度和倾斜做惩罚，上下半身用不同的噪声设置；arXiv 2402.18294 的奖励表包含手臂关节偏差惩罚和关节加速度项 — [arXiv 2505.24198](https://arxiv.org/pdf/2505.24198)；[arXiv 2402.18294](https://arxiv.org/pdf/2402.18294)

### Inferences
- **[推断] 左臂乱甩的典型成因是"零梯度维度上的探索噪声加反馈噪声"：** 左臂对任务奖励几乎没有影响，PPO 的 log_std 不会因为任务需要而收缩；均值策略对左臂也没有约束，等待期又没有任务信号，于是左臂输出跟着其他维度的特征漂移。协同和隐空间方法从结构上去掉了这些自由度；在不加数据的前提下，最接近的替代有三个，都在训练期，合规：
  1. **对左臂单独、不加门控地施加小权重的关节速度/功率惩罚**，类似 Booster 的 power 和 torque-tiredness 项，但只针对手臂；
  2. **对左臂单独设置更小的初始 log_std 或更强的熵约束**；
  3. **按 DeCap 的思路，把上肢平滑度做成单独一组约束**（见问题 6 的 CaT）。
- **[推断] 缩小左臂的动作尺度（action scale）是"动作解释"上的改动。** 它位于 `player_cfg.py` 和环境的动作映射里，不在网络内部，理论上合规，但必须两边同步；而且这实际上是"手工降维"，左臂不再能参与平衡。
- **[推断] "PCA 动作空间"在我们这里可以退化成纯神经网络的实现：** 在策略输出层后再接一个固定的线性层（PCA 基）。它是神经网络的一层，但权重来自手工的数据分析；是否算"手写规则"，属于**灰区**。如果改为端到端可训练的低秩瓶颈层（比如 23 维输出前加一个 k 维线性瓶颈），就是纯网络结构，合规，但没有文献证据说明它能减少空闲关节抖动。

### Gaps
- 没有找到任何论文在人形上**量化"空闲手臂"抖动**，并比较协同、隐空间和惩罚三种做法。
- ASE、CALM、MyoSuite 的原文没有在本次会话中打开（只在书目中列出）。
- DeCap 的任务性能代价和机器人型号没有取到。

---

## 问题 5：腿足和人形 RL 的能耗、力矩、"最小干预"类奖励：主流框架的配置和数值

### Takeaway
主流框架（legged_gym、humanoid-gym、Booster Gym）普遍使用**不加门控、到处生效**的平滑和能耗惩罚（动作变化率、力矩平方、功率、关节速度和加速度）；只有"站立"类项按**指令**门控（指令速度 < 0.1），**没有一个框架按机器人自身速度门控**。只最小化能耗就能在四足实机上涌现自然步态（Fu 等 CoRL 2021）。Hwangbo 等 2019 用"课程系数 k_0 = 0.3"逐步放大成本项，正是为了避免"一开始就学会站着不动"这个局部最优，和我们"惩罚从 0.3 倍逐步到 1 倍"的做法同源。

### Cited Findings
- **legged_gym（Rudin 等）源码：** `_reward_action_rate = Σ(a_{t−1} − a_t)²`，**不门控**；`_reward_torques = Σ τ²`，**不门控**；`_reward_dof_acc = Σ((q̇_{t−1} − q̇_t)/dt)²`，**不门控**；`_reward_stand_still = Σ|q − q_default| · (‖cmd_xy‖ < 0.1)`，**按指令门控**；`_reward_feet_air_time` 乘以 `(‖cmd_xy‖ > 0.1)`，即"零指令时不给腾空奖励" — [legged_robot.py](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot.py)
- **humanoid-gym（Gu 等，arXiv 2404.05695）配置：** `action_smoothness = −0.002`，该项 = `Σ(a_{t−1} − a_t)² + Σ(a_t + a_{t−2} − 2a_{t−1})² + 0.05·Σ|a_t|`（一阶差分、二阶差分、L1 幅值，**都不门控**）；`torques = −1e−5`，`dof_vel = −5e−4`，`dof_acc = −1e−7`，`collision = −1`，`base_acc = 0.2`；`low_speed` 项乘以 `(|cmd_x| > 0.1)`；控制频率 100 Hz，`action_scale = 0.25` — [humanoid_config.py](https://raw.githubusercontent.com/roboterax/humanoid-gym/main/humanoid/envs/custom/humanoid_config.py)；[humanoid_env.py](https://raw.githubusercontent.com/roboterax/humanoid-gym/main/humanoid/envs/custom/humanoid_env.py)
- **Booster Gym（Wang、Chen、Han、Wu、Zhao，arXiv 2506.15132，T1 实机）：** action rate `‖a_t − a_{t−1}‖²` 权重 **−1.0**；力矩 −2e−4；力矩疲劳 `‖τ/τ_max‖²` 为 −1e−2；功率 `max(τ·q̇, 0)` 为 −2e−4；关节速度 −1e−4；关节加速度 −1e−7；基座加速度 −1e−4；足部滑移（只在支撑相）−0.1；摆动奖励（只在摆动周期）3.0。**没有显式的静止奖励**：以一定概率采样"站立"指令，并把步态周期置零。逐帧总奖励裁剪到 ≥ 0，以免智能体倾向于提前终止。50 Hz，延迟随机化 0–20 ms，没有低通滤波，**没有报告平滑度指标** — [arXiv HTML](https://arxiv.org/html/2506.15132v1)
- **Hwangbo 等（Science Robotics 2019，ANYmal）：** 课程系数 k_c 乘在除目标项之外的所有成本项上，"k_0 = 0.3、k_d = 0.997"；原文说"站立行为的主要原因是它已经是一个很好的局部最小值"，k_0 要选得能"防止一开始就站着不动的倾向"。成本项包括力矩、关节速度、抬脚高度、足部滑移、姿态，以及**平滑度（相邻步力矩的变化）** — [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/1901.08652)；[arXiv 1901.08652](https://arxiv.org/abs/1901.08652)。**[硬件]**
- **Fu、Kumar、Malik、Pathak（CoRL 2021）：** 最小化能耗是让四足实机在不同速度下涌现自然步态的关键；平地上步态结构化，类似马和羊；崎岖地形上则是非结构化的自适应运动 — [arXiv 2111.01674](https://arxiv.org/pdf/2111.01674)。二手摘要称其能效比 MPC 基线好约 50%，**[未核实]** — [alphaXiv](https://alphaxiv.org/abs/2111.01674v1)
- **van Marum 等（IROS 2024，Digit 实机）：** 人形站立/行走奖励使用 L1 型平滑项：动作差 `exp(−0.02·Σ|a_t − a_{t−1}|)` 权重 0.02；力矩 `exp(−0.02·mean|τ|/τ_max)` 权重 0.02；基座加速度权重 0.1。作者估计 RL 控制器"至少有 33 J/m 没有被有效利用"，能效不如 Agility 自带的控制器 — [arXiv 2404.19173v2 HTML](https://arxiv.org/html/2404.19173v2)
- **LCP 论文的能耗数据：** 无平滑时能耗为 42.68，平滑奖励时 25.92，LCP 时 24.57；平滑本身就把能耗降低了约 40% — [arXiv 2410.11825v3](https://arxiv.org/html/2410.11825v3)

### Inferences
- **[推断] 和这些配置相比，我们缺的是"不门控、整段都生效"的功率或力矩疲劳项，而不是更多门控项。** 功率惩罚天然覆盖了"手臂乱甩"（手臂做功）和"原地踏步"（每一步都做功），而且没有可以绕开的门限。Booster 的 power 和 torque-tiredness 项是 T1 上实测可用的起点；但我们的任务需要高速步法，权重应从 Booster 量级或更小开始，并观察到达率。
- **[推断] Booster 的 action rate 权重 −1.0 远大于 humanoid-gym 的 −0.002**（两者的动作尺度和频率不同，不能直接换算）。这说明 T1 在 50 Hz 下"重压动作变化率"在行走上是可行的。我们的冲突来自"精确停止"这一需求，这正是问题 6 讨论的门控方式问题，不是平滑项本身的问题。
- **[推断] 我们"0.3 倍到 1 倍"的爬坡与 Hwangbo 的 k_0 = 0.3 完全一致。** Hwangbo 担心的失败是"成本太早太大，学会站着不动"；我们遇到的是它的反面，"为了躲避成本而保持运动"，原因在于成本是门控的（见问题 6），与爬坡速度关系不大。

### Gaps
- 这些框架都**没有公布抖动或翻转率指标**，无法量化"某个权重对应多少抖动"。
- Isaac Lab 自带的 H1/G1 速度任务奖励权重没有在本次会话中核对。
- 用户提到的 "PACE" 我没有找到对应的人形 RL 奖励框架，HumanoidBench 不以平滑度为主题，两者都没有纳入。

---

## 问题 6：按状态阈值门控的平滑或静止惩罚被策略钻空子的已知案例，以及推荐的替代做法

### Takeaway
我**没有找到**专门记录"策略为了不进入速度门控区而保持运动"的论文，但相近的现象和对策都有文献。对策可归纳为四条：(1) 主流框架**一律按指令或任务变量门控**（指令速度、目标距离），从不按机器人自身速度门控；(2) 让期望状态成为**回报最高**的状态，而不是**惩罚最少**的状态（van Marum：静立时大多数奖励项更大）；(3) 把平滑度改成**约束**（CaT 用随机终止实现；DeCap 用有界屏障函数实现），减少权重之间的拉锯；(4) 惩罚**不加门控、到处生效**。

### Cited Findings
- **门控依据（源码层面）：** legged_gym 的 `stand_still` 和 `feet_air_time` 按 `‖cmd‖ <` 或 `> 0.1` 门控；humanoid-gym 的 `low_speed` 按 `|cmd_x| > 0.1` 门控；Booster Gym 不设静止奖励，而是把"站立"做成指令并把步态周期置零 — [legged_robot.py](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot.py)；[humanoid_env.py](https://raw.githubusercontent.com/roboterax/humanoid-gym/main/humanoid/envs/custom/humanoid_env.py)；[Booster Gym](https://arxiv.org/html/2506.15132v1)
- **van Marum 等：** 用"站立指令"指示量 c_s 门控（指令为 [0, 0, 0] 时成立）；站立时足接触和腾空项设为常数 1，"对足接触不做偏好"；**拒绝**使用双支撑奖励，因为它"惩罚了抵抗扰动所需的恢复步"；靠的是"静立且双脚着地时，大多数奖励项都比原地踏步或单脚站立时更大"。他们还发现只用指令跟踪奖励会学出**跳跃**而不是行走 — [arXiv 2404.19173v2](https://arxiv.org/html/2404.19173v2)；[检索摘要](https://arxiv.org/pdf/2404.19173)
- **用"任务距离"而不是"自身速度"门控（检索摘要，未读全文）：** 一篇四足导航论文用"到目标的距离阈值"门控静止项（arXiv 2310.03581）；ABS（Agile But Safe）用 stall 项惩罚"离目标远且朝向不对时的静止等待"（arXiv 2401.17583）。**[未核实细节]** — [arXiv 2310.03581](https://arxiv.org/pdf/2310.03581)；[arXiv 2401.17583](https://arxiv.org/pdf/2401.17583)
- **"退化静止"类钻空子：** 有快步论文需要加碰撞惩罚，才能阻止策略原地不动、白拿足部、滑移和平滑类奖励（检索摘要，**[未核实]**）；一个论坛帖子描述了跌倒终止阈值放宽时站立策略出现抖动（个案，**[未核实]**） — [检索结果来源](https://arxiv.org/pdf/2506.20036)
- **Hwangbo：** 成本项太早生效会使"站着不动"成为局部最优，解决办法是课程 k_0 = 0.3、k_d = 0.997 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.08652)
- **CaT（Chane-Sane 等，IROS 2024，Solo-12 实机）：** 约束违反时以一定概率终止回合，从而"切掉"未来回报；对 PPO 只需最小改动；包含"安全部署约束"和"风格约束"两组。动机正是腿足奖励"项太多、调参费力"。二手摘要称关键安全约束的违反率为 0%，**[未核实]** — [arXiv 2403.18765](https://arxiv.org/html/2403.18765v1)；[HAL](https://hal.ip-paris.fr/PEPR_O2R/hal-04523167v2)。**[硬件]**
- **DeCap：** 平滑度作为分组约束，用有界屏障惩罚；与奖励式相比，上半身动作变化率降低 2.5 倍 — [arXiv 2609.24552](https://arxiv.org/abs/2609.24552)。**[硬件，预印本]**
- **Seyde：** "只要用奖励最大化去换取动作成本最小化，探索就会受阻"；动作惩罚会降低名义回报 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.02552)
- **未读线索：** "Gain Tuning Is Not What You Need: Reward Gain Adaptation for Constrained Locomotion Learning"（arXiv 2510.10759），从标题看与"权重拉锯"直接相关 — [arXiv HTML](https://arxiv.org/html/2510.10759v1)

### Inferences
- **[推断] 我们的失败机制是一个典型的"惩罚只在期望状态生效"陷阱。** 静止 L1 惩罚只在"接近目标且速度 < 0.2 m/s"时计入，于是对策略来说，进入期望状态本身就是**被惩罚**的；保持在 0.2 m/s 以上就不会被罚，所以策略带着 0.45 m/s 冲到击球时刻。主流框架之所以全部按**指令或外生任务变量**门控，正是因为这类变量不受策略控制，策略无法通过改变自身状态来躲开门控。
- **[推断] 我们已经验证有效的"就绪奖励"（从击球前 0.25 s 起，奖励静止、着地、直立、位于目标内）本身就是"按任务相位门控"，属于正确的方向。** 它让抖动上升，可能有两个原因：(a) 它奖励的是**状态**（速度小、位置准），没有奖励**动作安静**，策略用高增益的小幅修正维持这些状态；(b) 它和速度门控的静止惩罚可能同时存在、互相拉扯。建议组合（都是训练期奖励，合规）：
  1. 保留按相位门控的就绪奖励；
  2. 把所有平滑类惩罚（动作一阶和二阶差分、关节速度、功率）改成**不门控的常权重**，或者门控在**击球倒计时**这类外生变量上，绝不门控在机器人自身速度上；
  3. 在就绪窗口内额外加一个按相位门控的"动作变化 L1"项，让"安静地站着"在这段时间里得到最高回报，而不是"不动但抖"；
  4. 如果仍有拉锯，把翻转率或动作变化率做成 CaT 式约束，设一个阈值（例如低于当前值的某个比例），超过阈值才以概率终止，从而避免权重拉锯。
- **[推断] "直接给阈值"的约束式方法，与我们"就绪率可以从 91% 跌到约 0%"的敏感性相匹配。** 约束只在越界时起作用，不会持续"要求再平滑一点"，因此不容易把就绪率挤掉。但这还需要我们自己的实验验证，文献只在行走任务上测过。

### Gaps
- 我没有找到正式发表、专门记录"按速度阈值门控的静止/平滑惩罚被规避"的案例；上面的机制是推断。
- CaT 中平滑类约束（动作变化率、力矩）的具体形式和数值没有读到。
- Kim 等的约束式腿足 RL（T-RO 2024，"Not Only Rewards But Also Constraints"）没有在本次会话中打开。

---

## 问题 7：逐项对照我们的提交约束（无状态神经网络、模型内不得有手写决策规则），并附实用性评估与文献条目

### Takeaway
满足约束、且有实机证据的方法都在**训练期**：平滑正则（L2C2、CAPS、LCP，后者要换成只惩罚部分维度的弱化版）、不门控或按相位门控的能耗与平滑奖励、约束式 RL（CaT、DeCap）、平滑探索噪声、延迟随机化，以及作为**观测特征**的动作和本体历史。所有"模型内部"的结构（门控凸组合、EMA 滤波、残差动作、固定 PCA 层）都是**灰区**；FiGAR、TempoRL、SEAC 这类需要内部计数器或可变步长的方法**不符合**约束。

### Cited Findings
- 方法与证据来源同问题 1–6；各方法的实机或仿真状态、关键数字如下表，数字均引自对应条目：LCP 的数字来自 [arXiv 2410.11825v3](https://arxiv.org/html/2410.11825v3)，Christmann 基准来自 [arXiv 2410.16632](https://arxiv.org/html/2410.16632)，CAPS 来自 [arXiv 2012.06644](https://arxiv.org/abs/2012.06644)，DeCap 来自 [arXiv 2609.24552](https://arxiv.org/abs/2609.24552)，框架配置来自 [Booster Gym](https://arxiv.org/html/2506.15132v1)、[humanoid-gym](https://raw.githubusercontent.com/roboterax/humanoid-gym/main/humanoid/envs/custom/humanoid_config.py) 和 [legged_gym](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot.py)。

### Inferences

**合规性与实用性对照表（"合规"指符合提交约束；实用性按"预期收益 / 实现成本 / 对就绪率的风险"粗评，全部为[推断]）**

| 方法 | 位置 | 合规 | 证据强度 | 关键数字 | 对我们的实用性 |
|---|---|---|---|---|---|
| 平滑与能耗奖励**不门控**（动作变化、功率、力矩疲劳） | 训练奖励 | 合规 | 高（主流框架；T1 实机） | Booster：action rate −1.0、power −2e−4、torque-tiredness −1e−2 | **高**：没有门限可钻，覆盖手臂和踏步；需注意到达率 |
| 静止/平滑项**改为按相位或指令门控** | 训练奖励 | 合规 | 中（legged_gym、Booster、van Marum 的做法） | — | **高**：直接修正"带速到达"的机制 |
| 动作变化 **L1** 形式（促使变化稀疏，接近间歇控制） | 训练奖励 | 合规 | 低到中（van Marum 使用；没有对比实验） | `exp(−0.02Σ|Δa|)` | 中：成本低，可以消融 |
| L2C2 或 CAPS 空间项（局部扰动平滑） | 训练损失 | 合规 | 中（四足实机，Christmann） | 平滑度约 +27%，最坏性能 −2.8%（与 LipsNet 组合时） | **中高**：不压全局增益，预计比 LCP 更少伤害就绪率 |
| LCP（全输入梯度惩罚） | 训练损失 | 合规 | 高（4 款人形实机），但只测了行走 | 抖动 −92%，回报 −10%，λ = 0.002 | 已试：伤害就绪率；可改为**只惩罚噪声维度** |
| CaT / DeCap 约束式平滑（含上下肢分组） | 训练算法 | 合规 | 中（Solo-12 实机；人形预印本） | 上肢动作变化率 ÷2.5 | **中高**：缓解权重拉锯；需改 PPO 或终止逻辑 |
| 观测里加 2–3 步动作历史和短本体历史（传出拷贝） | 观测特征 | 合规（`player_cfg.py` 必须同步） | 中（humanoid-gym 15 帧；Visual CPG-RL 90 ms 延迟） | — | **高**：直接对应 10–40 ms 随机延迟 |
| 前向模型辅助头（预测下一步状态，提交时丢弃） | 训练损失 | 合规 | 低（没有抗抖实证） | — | 中低 |
| gSDE / pink noise / Lattice 式相关探索 | 训练期噪声 | 合规 | 中（gSDE 三台实机；Lattice 仅仿真） | Lattice 能耗 −20%~−60% | 中：可能改善手臂；需改 RSL-RL 分布 |
| 左臂单独的惩罚、更小的 log_std | 训练奖励和分布 | 合规 | 低（没有专门文献） | — | **高**：成本低，针对左臂乱甩 |
| 左臂缩小动作尺度 | 动作映射（`player_cfg.py`） | 大概合规（不在网络内），要同步 | 低 | — | 中：手工降维，左臂失去平衡作用 |
| TAAC 式每步"保持或更新"门（sigmoid 凸组合 `a_{t−1}` 与新动作） | 模型结构 | **灰区** | 低（仅仿真，没有平滑指标） | — | 中低：需要课程方裁定 |
| 网络内一阶 EMA 或低通（用观测中的 `a_{t−1}`） | 模型结构 | **灰区**（固定公式） | 中（LCP 表 I：不如正则） | 抖动 7.86 vs LCP 3.21，回报最低 | 低：增加相位滞后，降低探索 |
| 残差或增量动作（`a_t = a_{t−1} + Δ`） | 模型结构 | **灰区** | 低 | — | 低到中 |
| Local SN / Liu-Lipschitz 硬约束 | 模型结构（权重归一化） | 合规（仍是神经网络） | 中（Christmann：常常严重掉性能） | ShadowHand 回报 5025 → 166 | 低 |
| LipsNet（自适应 Lipschitz 常数网络） | 模型结构 | 合规（纯网络） | 中（单独用时不稳定） | — | 中低 |
| FiGAR / TempoRL / SEAC（重复 k 步、可变步长） | 推理需要计数器或可变步长 | **不合规** | — | — | 不可用 |
| CPG 振荡器层 | 推理需要振荡器状态 | 振荡器若在模型内则**不合规**；把相位作为观测则合规 | 中（四足实机） | — | 低：我们是步法而非周期步态，相位时钟反而可能诱发原地踏步 |
| Hill 型肌肉执行器（训练期仿真） | 仿真执行器模型 | 合规（只在训练期），但与评测执行器不一致 | 低（仅仿真） | — | 低 |
| AMP / ASE / PULSE / SAR 隐空间 | 需要参考数据或预训练 | 网络合规，但用户不加参考数据 | 中（AMP 有四足实机） | — | 低（与用户约定冲突） |
| 基底节式"默认通道"选择 | 行为层 | — | 只有移动机器人 | — | 只作为思想：等待期让"静立"成为回报最高的选项 |

**[推断] 建议的优先级（最低成本、最高把握在前）：**
1. 去掉速度门控的静止惩罚，改为按击球倒计时门控，或者不门控、常权重；保留就绪奖励，并在就绪窗口内加"动作变化 L1"项。
2. 加入不门控的功率和力矩疲劳惩罚（参考 Booster 量级），以及左臂专属的关节速度惩罚。
3. 观测加入最近 2–3 步动作和 3–5 帧本体历史，同步修改 `player_cfg.py`。
4. 用 L2C2 或 CAPS 的空间项替换全输入 LCP；或者让 LCP 只惩罚噪声主导的输入维度。
5. 如果还在拉锯，再上 CaT 式约束（翻转率或动作变化率设阈值）。
6. 灰区结构（门控凸组合、EMA）放到最后，并且先向课程方确认是否允许。

**[推断] 评测指标建议：** 除了翻转率和二阶差分，加上 CAPS 和 Christmann 用的 FFT 平滑度 `Sm = 2/(n·f_s)·ΣM_i f_i`（与文献可比），以及 LCP 用的"动作三阶导数"抖动；分肢体（左臂、右臂、腿）分别统计；与就绪率和到达率一起，按窗口平均比较（参见 memory 里关于课程振荡的说明）。

### Gaps
- 课程或比赛规则对"模型内门控、滤波、残差"的裁定没有书面依据，需要用户向助教确认。
- 上述所有方法在"击球时刻精确停止"类任务上都没有文献数据，实用性评估全部是推断。

### 文献条目（BibTeX 用；✔ 表示本次会话通过 arXiv 页面、出版方页面或检索结果核对过标题、作者或编号；△ 表示部分信息来自记忆或二手页面）

1. ✔ Christmann, G., Luo, Y.-S., Mandala, H., Chen, W.-C. (2024). *Benchmarking Smoothness and Reducing High-Frequency Oscillations in Continuous Control Policies.* IROS 2024. arXiv:2410.16632. https://arxiv.org/abs/2410.16632
2. ✔ Chen, Z., He, X., Wang, Y.-J., Liao, Q., Ze, Y., Li, Z., Sastry, S. S., Wu, J., Sreenath, K., Gupta, S., Peng, X. B. (2024). *Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies.* arXiv:2410.11825（arXiv 页面没有写会议；后续发表会议 △未核实）. https://arxiv.org/abs/2410.11825
3. ✔ Mysore, S., Mabsout, B., Mancuso, R., Saenko, K. (2021). *Regularizing Action Policies for Smooth Control with Reinforcement Learning.* ICRA 2021. arXiv:2012.06644. https://arxiv.org/abs/2012.06644
4. ✔ Seyde, T., Gilitschenski, I., Schwarting, W., Stellato, B., Riedmiller, M., Wulfmeier, M., Rus, D. (2021). *Is Bang-Bang Control All You Need? Solving Continuous Control with Bernoulli Policies.* arXiv:2111.02552；会议 △推测为 NeurIPS 2021（依据正文致谢）. https://arxiv.org/abs/2111.02552
5. ✔ Biedenkapp, A., Rajan, R., Hutter, F., Lindauer, M. (2021). *TempoRL: Learning When to Act.* ICML 2021. arXiv:2106.05262. https://arxiv.org/abs/2106.05262
6. ✔ Sharma, S., Lakshminarayanan, A. S., Ravindran, B. (2017). *Learning to Repeat: Fine Grained Action Repetition for Deep Reinforcement Learning.* ICLR 2017. arXiv:1702.06054. https://arxiv.org/abs/1702.06054
7. △ Lakshminarayanan, A. S., Sharma, S., Ravindran, B. (2017). *Dynamic Action Repetition for Deep Reinforcement Learning.* AAAI 2017（前身为 2016 年的 Dynamic Frameskip DQN；书目信息来自记忆和 FiGAR 正文的引用）.
8. ✔ Yu, H., Xu, W., Zhang, H. (2021). *TAAC: Temporally Abstract Actor-Critic for Continuous Control.* NeurIPS 2021. arXiv:2104.06521. https://arxiv.org/abs/2104.06521
9. ✔ Prescott, T. J., Montes González, F. M., Gurney, K., Humphries, M. D., Redgrave, P. (2006). *A robot model of the basal ganglia: Behavior and intrinsic processing.* Neural Networks 19(1):31–61. DOI:10.1016/j.neunet.2005.06.049. https://eprints.whiterose.ac.uk/107037
10. △ Girard, B. 等 (2003). 机器人基底节动作选择（"避免 dithering、省能"）——只在检索摘要中见到，标题和出处**未核实**.
11. ✔ Abadía, I., Naveros, F., Ros, E., Carrillo, R. R., Luque, N. R. (2021). *A cerebellar-based solution to the nondeterministic time delay problem in robotic control.* Science Robotics 6(58). DOI:10.1126/scirobotics.abf2756. https://acn.ugr.es/publication/abadia2021/
12. ✔ Gawthrop, P., Loram, I., Lakie, M., Gollee, H. (2011). *Intermittent control: a computational theory of human control.* Biological Cybernetics 104:31–51. PMID 21327829（DOI △未核实）. https://eprints.gla.ac.uk/41204
13. △ Porrill, J., Dean, P. (2007). *Recurrent cerebellar loops simplify adaptive control of redundant and nonlinear motor systems.* Neural Computation（卷期页码未核实）. https://eprints.whiterose.ac.uk/id/eprint/78870/
14. △ Anderson, S. R. 等 (2009?). *Cerebellar-inspired adaptive control of a robot eye actuated by pneumatic artificial muscles.*（期刊和年份未核实）. https://uwe-repository.worktribe.com/output/1003879
15. △ Tolu, S. 等 (2012). 小脑启发的机械臂控制（标题和期刊未核实）. https://www.ugr.es/~jesusgarrido/pdf/tolu2012.pdf
16. △ Kawato, M., Furukawa, K., Suzuki, R. (1987). *A hierarchical neural-network model for control and learning of voluntary movement.* Biological Cybernetics 57:169–185（来自记忆，未核实）；Gomi, H., Kawato, M. (1992)（来自检索片段，标题未核实）.
17. ✔ Raffin, A., Kober, J., Stulp, F. (2021). *Smooth Exploration for Robotic Reinforcement Learning.* CoRL 2021, PMLR 164:1634–1644. arXiv:2005.05719. https://arxiv.org/abs/2005.05719
18. ✔ Chiappa, A. S., Marin Vargas, A., Huang, A. Z., Mathis, A. (2023). *Latent Exploration for Reinforcement Learning.* NeurIPS 2023. arXiv:2305.20065. https://arxiv.org/abs/2305.20065
19. ✔ Schumacher, P., Haeufle, D. F. B., Büchler, D., Schmitt, S., Martius, G. (2023). *DEP-RL: Embodied Exploration for Reinforcement Learning in Overactuated and Musculoskeletal Systems.* ICLR 2023. arXiv:2206.00484. https://arxiv.org/abs/2206.00484
20. ✔ Berg, C., Caggiano, V., Kumar, V. (2023). *SAR: Generalization of Physiological Agility and Dexterity via Synergistic Action Representation.* RSS 2023. arXiv:2307.03716. https://arxiv.org/abs/2307.03716
21. ✔ Luo, Z., 等 (2024). *Universal Humanoid Motion Representations for Physics-Based Control.* ICLR 2024. arXiv:2310.04582（完整作者表未核实）. https://arxiv.org/abs/2310.04582
22. ✔ Escontrela, A., 等 (2022). *Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions.* IROS 2022. arXiv:2203.15103（完整作者表未核实）. https://arxiv.org/abs/2203.15103
23. ✔ Fu, Z., Kumar, A., Malik, J., Pathak, D. (2021). *Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots.* CoRL 2021. arXiv:2111.01674. https://arxiv.org/abs/2111.01674
24. ✔ Hwangbo, J., Lee, J., Dosovitskiy, A., Bellicoso, D., Tsounis, V., Koltun, V., Hutter, M. (2019). *Learning agile and dynamic motor skills for legged robots.* Science Robotics 4(26). DOI:10.1126/scirobotics.aau5872. arXiv:1901.08652（作者表和卷期 △来自记忆）. https://arxiv.org/abs/1901.08652
25. △ Rudin, N., Hoeller, D., Reist, P., Hutter, M. (2022). *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.* CoRL 2021 / PMLR 164. arXiv:2109.11978（论文书目来自记忆；legged_gym 源码已核对）. https://github.com/leggedrobotics/legged_gym
26. ✔ Gu, X., Wang, Y.-J., Chen, J. (2024). *Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real Transfer.* arXiv:2404.05695（作者和标题 △来自记忆；编号和代码已核对）. https://github.com/roboterax/humanoid-gym
27. ✔ Wang, Y., Chen, P., Han, X., Wu, F., Zhao, M. (2025). *Booster Gym: An End-to-End Reinforcement Learning Framework for Humanoid Robot Locomotion.* arXiv:2506.15132. https://arxiv.org/abs/2506.15132
28. ✔ van Marum, B., Shrestha, A., Duan, H., Dugar, P., Dao, J., Fern, A. (2024). *Revisiting Reward Design and Evaluation for Robust Humanoid Standing and Walking.* IROS 2024. arXiv:2404.19173. https://arxiv.org/abs/2404.19173
29. ✔ Chane-Sane, E., 等 (2024). *CaT: Constraints as Terminations for Legged Locomotion Reinforcement Learning.* IROS 2024. arXiv:2403.18765（完整作者表未核实）. https://arxiv.org/abs/2403.18765
30. ✔ Panchal, U., Kleyko, D., Artan, U., Loutfi, A. (2026). *Smoothness as a Constraint for Stable Humanoid Locomotion.* arXiv:2609.24552（预印本）. https://arxiv.org/abs/2609.24552
31. ✔ Bellegarda, G., Ijspeert, A. (2022). *CPG-RL: Learning Central Pattern Generators for Quadruped Locomotion.* IEEE RA-L 7(4). DOI:10.1109/LRA.2022.3218167. arXiv:2211.00458. https://arxiv.org/abs/2211.00458
32. ✔ Bellegarda, G., Shafiee, M., Ijspeert, A. (2022/2024). *Visual CPG-RL: Learning Central Pattern Generators for Visually-Guided Quadruped Locomotion.* arXiv:2212.14400（会议或期刊未核实）. https://arxiv.org/abs/2212.14400
33. ✔ Wang, D., Beltrame, G. (2024). *Deployable Reinforcement Learning with Variable Control Rate.* arXiv:2401.09286；*Reinforcement Learning with Elastic Time Steps.* arXiv:2402.14961；MOSEAC arXiv:2406.01521；VTS-RL（T-RO）arXiv:2407.00290（后两篇的作者表和发表信息 △未逐一核实）.
34. △ 下列文献在本次会话中**没有打开**，书目来自记忆，只作线索：Peng et al. 2021 *AMP* (SIGGRAPH, arXiv:2104.02180)；Peng et al. 2022 *ASE* (SIGGRAPH, arXiv:2205.01906)；Tessler et al. 2023 *CALM* (SIGGRAPH, arXiv:2305.02195)；Caggiano et al. 2022 *MyoSuite* (arXiv:2205.13600)；Song et al. 2023 *LipsNet* (ICML 2023)；Kobayashi 2022 *L2C2* (arXiv:2202.07152)；Kim et al. 2024 *Not Only Rewards But Also Constraints* (T-RO, arXiv:2308.12517)；Peng et al. 2020 *Learning Agile Robotic Locomotion Skills by Imitating Animals* (RSS, arXiv:2004.00784，使用了动作低通滤波)；Iscen et al. 2018 *Policies Modulating Trajectory Generators* (CoRL, arXiv:1910.02812)；Metelli et al. 2020 *Control Frequency Adaptation via Action Persistence* (ICML, arXiv:2002.06836)；Eberhard et al. 2023 *Pink Noise Is All You Need* (ICLR)；Dean et al. 2010 *The cerebellar microcircuit as an adaptive filter* (Nat Rev Neurosci 11:30–43)；Radosavovic et al. 2024 *Real-World Humanoid Locomotion with RL* (Science Robotics, arXiv:2303.03381).
35. △ 检索到但未读全文的线索：arXiv 2606.11034（脉冲基底节，协调手臂与行走）；arXiv 2207.00636；arXiv 2311.07822（CMS-PRL）；arXiv 2505.24198（Hold My Beer）；arXiv 2402.18294；arXiv 2510.10759（Reward Gain Adaptation）；arXiv 2310.03581；arXiv 2401.17583（ABS）.
