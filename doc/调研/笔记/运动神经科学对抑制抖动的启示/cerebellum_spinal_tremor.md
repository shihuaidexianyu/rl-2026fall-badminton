# 小脑、脊髓回路与肌肉特性怎样抑制震颤和过冲：对 T1 人形 RL 策略抖动的启示

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../运动神经科学对抑制抖动的启示.md)。疾病与机器人只作机制类比；题录核实不等于内容或因果核实，翻转率不能单独确定频率与振荡来源。

> 调研时间：2026-11-04（CST）。范围：(a) 小脑；(b) 脊髓回路；(c) 肌肉与肢体力学；(d) 机器人/RL 中对应的做法，以及哪些符合比赛规则。
> **核实标记**：**[摘要]** = 读过原文摘要（经 Europe PMC / arXiv API 或出版社页面）；**[全文]** = 读过全文相关段落；**[二手]** = 只见到搜索摘要或引用该文的其他文献，未读原文；**[记忆]** = 来自已有知识，本次没用工具核对；**[推导]** = 本人的计算或推理，不是文献结论。
> **我们的设定**（来自任务说明）：Booster T1，23 关节，PPO，策略 50 Hz 输出关节 PD 目标；执行器是显式 PD，命令延迟随机 10–40 ms（200 Hz 物理步的 2–8 步）。实测：确定性策略每个关节有 15–25% 的步翻转动作方向；抖动在力矩里，关节角只跟随约 1.5 Hz 以下的成分；固定延迟 2、5、8 步时翻转率几乎相同，但延迟越大躯干晃得越厉害；站着不动完全靠策略反馈（给常值目标站不住）；平滑惩罚让机器人停下和到位变慢。提交模型必须是无状态的"观测 → 关节动作"神经网络（观测里含上一步动作），手写规则只能用在训练（奖励、课程、仿真执行器/环境）或作为观测特征；评测用的延迟 PD 执行器固定不变。
> **术语**：
> - **前向模型**（forward model）：输入运动指令的副本（efference copy，"传出拷贝"），预测身体下一状态或感觉后果的内部模型。**逆模型**（inverse model）：由期望运动算出所需指令。
> - **Smith 预测器**：过程控制中补偿纯延迟的结构。控制器反馈的不是延迟后的实测输出，而是"无延迟模型的预测输出 +（实测输出 − 加了延迟的模型输出）"。模型准确时，闭环特征方程里不再含延迟项。
> - **牵张反射**：肌肉被拉长 → 肌梭 Ia 传入 → 脊髓 → 同一肌肉收缩。分短潜伏期（脊髓环路，SLR/R1）和长潜伏期（经运动皮层，LLR/R2–R3）。
> - **交互抑制**（reciprocal Ia inhibition）：Ia 传入经一个抑制性中间神经元去抑制拮抗肌的运动神经元。**Renshaw 回返抑制**：运动神经元轴突的侧支兴奋 Renshaw 细胞，Renshaw 细胞再回头抑制同一及协同的运动神经元，是一个局部负反馈。
> - **阵挛**（clonus）：持续牵拉肌肉时出现的节律性收缩，多见于上运动神经元损伤后的痉挛。
> - **共收缩**（co-contraction）：主动肌和拮抗肌同时收缩，净力矩不变而关节刚度上升。**阻抗控制**（impedance control）：控制"位移 → 力"的动态关系（刚度、阻尼、惯量），而不只是位置或力。
> - **翻转率**：沿用任务说明的定义，即某关节动作增量 Δa 的符号在相邻两步间改变的比例。
> - 相关的机器人侧调研已有：`/home/hw/badminton-research/research_notes/机器人动作抖动的成因与抑制/`（policy_architecture.md、reward_regularization.md、sim_actuator_causes.md）。本文只在需要时交叉引用，不重复。

## Q1：小脑怎样在有延迟的反馈控制中防止过冲和振荡？前向模型与"Smith 预测器"的证据是什么？小脑受损后停止精度和震颤怎样变化？

### Takeaway
小脑防振荡的办法不是"把反馈增益调低"，而是给有延迟的反馈回路提供**预测**：它用传出拷贝估计当前和未来的肢体状态（TMS 干扰小脑时，人的手位估计相当于过时约 138 ms），并据此**按时**安排刹车（拮抗肌爆发），同时调节长潜伏期反馈的幅度。小脑受损时，首先坏掉的是预测性控制，病人更依赖延迟的反馈。结果是：刹车来得晚而出现过冲（拮抗肌起始延迟，小幅运动最明显）；终末/意向性震颤，频率在 3–5 Hz 量级，加质量后频率和幅度都下降；多关节动作被拆成一个关节一个关节地做（"运动分解"）。"小脑是一个 Smith 预测器"（Miall 1993）是有影响力的**假说**：前向模型和状态估计有较多间接证据支持，但"小脑里有一个显式的延迟模型"这种字面结构没有被直接证实。

### Cited Findings

**理论框架**
- Miall、Weir、Wolpert、Stein 1993 提出小脑建两个内部模型：一个预测运动的感觉后果（前向模型），另一个表示系统的时间延迟，用来把预测延迟后再与实际反馈比较；还提出小脑可能有两个 Smith 预测器，外侧小脑负责视觉/身体周围空间坐标，中间部负责运动坐标。[二手：所属机构的论文摘要页] — [Miall et al. 1993, J Mot Behav](https://doi.org/10.1080/00222895.1993.9942050)；[Birmingham research portal](https://research.birmingham.ac.uk/en/publications/is-the-cerebellum-a-smith-predictor/)
- Wolpert、Miall、Kawato 1998 综述：逆模型提供实现期望轨迹所需的指令，其存在的证据来自眼的跟随反应（ocular following response）；前向模型预测动作后果，"can be used to overcome time delays associated with feedback control"；文中还提出多对前向-逆模型的组合结构。[摘要] — [Wolpert, Miall & Kawato 1998, Trends Cogn Sci](https://doi.org/10.1016/S1364-6613(98)01221-2)
- Shadmehr、Smith、Krakauer 2010 综述：感觉反馈有噪声且有延迟，"can make movements inaccurate and unstable"；解决办法是自适应的前向模型；前向模型只有在预测无偏时才有用，靠感觉预测误差驱动的适应保持校准。[摘要] — [Shadmehr et al. 2010, Annu Rev Neurosci](https://doi.org/10.1146/annurev-neuro-060909-153135)
- Franklin & Wolpert 2011 把运动系统应对非线性、非平稳、延迟、冗余、不确定性和噪声的机制归纳为五种：最优反馈控制、阻抗控制、预测控制、贝叶斯决策和感觉运动学习。[摘要] — [Franklin & Wolpert 2011, Neuron](https://doi.org/10.1016/j.neuron.2011.10.006)

**状态估计与预测的证据**
- Miall 等 2007：健康人做慢速运动时突然改为快速伸向视觉目标，同时在同侧小脑施加 TMS。初始方向误差和终点误差都比对照条件显著增大；平均方向误差相当于从一个**过时 138 ms** 的手位估计出发去规划运动。[摘要] — [Miall et al. 2007, PLoS Biol](https://doi.org/10.1371/journal.pbio.0050316)
- Miall & King 2008：138 ms 与感觉运动通路的延迟估计一致；把 TMS 从单脉冲改为 2、3 个脉冲，误差变化不大。[摘要] — [Miall & King 2008, Cerebellum](https://doi.org/10.1007/s12311-008-0072-6)
- Ebner & Pasalar 2008：心理物理、功能成像和 TMS 研究支持小脑存储内部模型；但直接检验小脑皮层神经元是否携带前向或逆模型信号的电生理研究"only a few"。[摘要] — [Ebner & Pasalar 2008, Cerebellum](https://doi.org/10.1007/s12311-008-0059-3)
- Bastian 2006：小脑损伤对**预测性**运动的损害大于对**反应性**运动的损害，这种分离在多种运动中一致；预测受损也会影响慢速运动，"because of increased reliance on time-delayed feedback signals"；但尚未弄清小脑预测的是最优指令（逆模型）还是未来感觉状态（前向模型）。[摘要] — [Bastian 2006, Curr Opin Neurobiol](https://doi.org/10.1016/j.conb.2006.08.016)
- Tseng 等 2007：小脑依赖的伸手适应由**感觉预测误差**驱动，而不是由在线运动修正驱动；小脑病人的适应受损，且与他们在线修正的好坏无关。[摘要] — [Tseng et al. 2007, J Neurophysiol](https://doi.org/10.1152/jn.00266.2007)
- Kurtzer 等 2013：小脑损伤者对多关节扰动的长潜伏期反应（R2、R3 段）幅度变小，对多关节运动敏感性的起始略晚；作者结论是长潜伏期反应的基本模式在小脑之外产生，由小脑负责调节幅度。[二手：搜索摘要引用原文] — [Kurtzer et al. 2013, J Neurophysiol (PMC3628027)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3628027)

**小脑受损或失活时：过冲、刹车与震颤**
- Hore、Wild、Diener 1991（病人，肘、腕、手指）：有辨距不良的病人在三个关节都出现**过冲后接震颤**；5° 的小幅瞄准运动过冲最明显；最突出的肌电异常是**拮抗肌起始延迟**，并有主动肌活动建立更缓慢、持续更久；运动的峰值加速度降低、峰值减速度增大。[二手：摘要片段与引用该文的综述] — [Hore, Wild & Diener 1991, J Neurophysiol](https://doi.org/10.1152/jn.1991.65.3.563)
- Flament & Hore 1986（猴，冷却齿状核造成可逆损伤）：失调的运动分两类，带运动中振荡的和不带的；两类之后都有终末震颤。当恒定外力加在拮抗肌一侧时更容易出现运动中振荡；**给把手加质量会减弱或消除振荡**。不带振荡的运动常常过冲，加速段幅度偏小、减速段幅度偏大，异常的大减速会引发终末震颤；主动肌肌电起始不陡、幅度小、持续长，拮抗肌相位性肌电起始延迟。结论：小脑是产生"幅度和时机都合适"的主动肌/拮抗肌活动所必需的。[摘要] — [Flament & Hore 1986, J Neurophysiol](https://doi.org/10.1152/jn.1986.55.6.1221)
- Hore & Flament 1986（猴，冷却外侧小脑核）：运动中的振荡与终末震颤性质相同，**加质量后振荡的幅度和频率都下降**，且没有视觉反馈时照样出现。振荡由一次异常提前或过大的拮抗肌（肱三头肌）活动引起；随后主动肌出现第二次爆发，表现像伺服反应：幅度与速度偏差成正比，**潜伏期 50–80 ms**，但不能把肢体准确拉回预期轨迹。施加力矩脉冲扰动时，冷却后主动肌反应延长、拮抗肌起始延迟。作者认为运动中的不连续和震颤出自同一机制：失调的牵张反射与失调的伺服辅助交替出现，二者部分经过皮层通路。[摘要] — [Hore & Flament 1986, J Neurophysiol](https://doi.org/10.1152/jn.1986.56.1.123)
- Vilis & Hore 1980：冷却齿状核/中间核后，扰动肢体会引发一串振荡，扰动能重置震颤相位；作者认为小脑震颤可能是一连串交替的牵张反射，部分经运动皮层介导；晚期肌电反应没有增大，说明震颤"不只是"经皮层反射增益升高。1977 年的配套研究发现震颤频率随前肢位置改变（屈曲位高于伸展位）。[二手：搜索摘要] — [Vilis & Hore 1980, J Neurophysiol](https://doi.org/10.1152/jn.1980.43.2.279)；[Vilis & Hore 1977, J Neurophysiol](https://doi.org/10.1152/jn.1977.40.5.1214)
- Flament 1987 年的博士论文（猴，冷却小脑核）报告：牵张诱发的本体感觉活动是产生经典 **3–4 Hz** 小脑意向性震颤的必要条件，动作性震颤伴随拮抗肌的早期肌电爆发。[二手] — [Flament 1987 thesis, Western University](https://ir.lib.uwo.ca/digitizedtheses/1594)
- Becker & Person 2019（小鼠伸取，前中间核 IntA）：IntA 活动与**伸取终点**对齐，强度随肢体**减速**幅度变化；84 个神经元中 35 个在终点前后 100 ms 内达峰。光遗传**兴奋** IntA：外向速度在 21±3 ms 内偏离对照，速度下降，终点变短（欠冲，hypometric），效果随光强分级。光遗传**抑制** IntA：外向速度增加 1.7±0.2 cm/s，终点**过冲**（hypermetric）0.04±0.01 cm，成功率下降 4.9%。IntA 的终点活动随起始速度自适应变化：起始速度高的运动 IntA 活动更强、减速更大，终点保持不变；模拟"固定减速度"会让终点显著更分散（Levene 检验 p=0.019）。作者把 IntA 描述为"akin to a 'brake'"，称之为"online, predictive control of reach velocity in service of endpoint stability"。[全文] — [Becker & Person 2019, Neuron (PMC6790131)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6790131)
- Bhanpuri、Okamura、Bastian 2014：用模型可靠复现了 10 名病人的单关节伸手轨迹；扰动 11 名健康人的动力学可以复现类似病人的缺陷；按个体施加补偿后伸手准确性提高（P < 0.02）。作者认为特定的小脑病人缺陷来自**有偏差的内部动力学模型**，并认为完整的小脑对维持准确的动力学内部模型至关重要。[摘要] — [Bhanpuri et al. 2014, Brain](https://doi.org/10.1093/brain/awu115)。二手来源称偏差主要是对肢体**惯量**的错估，且加惯量会让病人过冲更多；但"过冲型对应高估还是低估惯量"在不同二手来源中说法相反，见 Gaps。— [搜索结果中的 PMC4065021 页面](https://pmc.ncbi.nlm.nih.gov/articles/PMC4065021/)
- Bastian、Martin、Keating、Thach 1996：7 名小脑病人在矢状面伸手时，肩部肌肉力矩水平不当，肘部肌肉力矩不能随肘部的动态**交互力矩**相应调节；手腕路径异常弯曲；在"慢而准"的条件下欠冲，并倾向于一次只动一个关节（**运动分解**）。结论：不能产生预先抵消交互力矩的肌肉力矩，是小脑病人典型运动学缺陷的重要原因。[二手：摘要] — [Bastian et al. 1996, J Neurophysiol](https://doi.org/10.1152/jn.1996.76.1.492)
- Day、Thompson、Harding、Marsden 1998：小脑性共济失调病人反应时延长、运动更慢；指尖路径更迂回，有无视觉都一样；终点有大的恒定误差，但**只在黑暗中**出现；病人基本能利用视觉在运动中途调整。[二手：摘要] — [Day et al. 1998, Brain (PubMed 9549511)](https://pubmed.ncbi.nlm.nih.gov/9549511)

**什么是确立的，什么有争议**
- 确立的：小脑损伤 → 过冲、拮抗肌刹车延迟、终末震颤、多关节协调差（上面多个独立研究、猴和人一致）；预测性控制比反应性控制受损更重（Bastian 2006 综述）。
- 有争议：小脑计算的是前向模型还是逆模型，Bastian 2006 明确说尚未解决 — [Bastian 2006](https://doi.org/10.1016/j.conb.2006.08.016)；直接的细胞层面证据有限 — [Ebner & Pasalar 2008](https://doi.org/10.1007/s12311-008-0059-3)；"Smith 预测器"中显式延迟模型这一部分，本次没有找到直接证据。另一种框架是"间歇式预测控制"，即连续观察、间歇动作，并把连续控制当作它的特例 — [Gawthrop et al. 2011](https://doi.org/10.1007/s00422-010-0416-4)。

### Inferences
- **原则 1：预测后按时刹车，而不是平滑。** 生物停得又快又准，靠的是一个时机准确的拮抗肌爆发（三相肌电模式中的第二相），它本身是一个"突变"。小脑受损时这个刹车来得晚，结果是过冲加振荡。对照我们的现象：action-rate（一阶差分）惩罚会把"一次性大刹车"和"来回抖动"同样当作代价，所以加了平滑项后停得慢，这正好像"人为推迟了刹车"。生物给的提示是：应该惩罚**反复的方向翻转/高频能量**，而不是惩罚单次快速变化（具体的频率选择性惩罚见 Q4）。[推导]
- **原则 2：用传出拷贝补偿延迟。** 小脑的状态估计把"已经发出、但还没生效的指令"考虑进去。我们的命令延迟最长 40 ms，等于 2 个策略步。按 Katsikopoulos & Engelbrecht 2003 的结论（固定 d 步延迟的 MDP，把最近 d 个动作并入状态后恢复马尔可夫性，见 Q5），要知道当前实际生效的是哪个目标，观测里需要 a_{t−1} 和 a_{t−2}；我们只有 a_{t−1}。而且延迟在每个回合随机采样，单步历史推断不出延迟的大小。[推导] 由于抖动与延迟无关、躯干晃动随延迟增大，补上这种"传出拷贝"更可能改善**晃动**，而不是改善抖动。
- **原则 3：用改变力学的方法区分"环路振荡"和"中枢振荡"。** 震颤研究的经典做法是加质量：反馈环路产生的振荡会改变频率（Hore & Flament：频率和幅度都下降），中枢振荡不变。我们已经做了"改变延迟"这一半实验，翻转率不变，说明抖动**不像延迟反馈环路的失稳**，更像在策略映射内部产生的（见 Q2 的诊断建议）。[推导]
- **原则 4：多关节协调需要预先抵消交互力矩。** 23 个关节的策略如果没学好关节间耦合，一个关节的修正会扰动相邻关节，相邻关节再反向修正，可能形成关节间的来回交替。值得检查：各关节的翻转在时间上是否同步或交替（如髋和踝）。[推导，未验证]
- **对 RL 的对应**：小脑的前向模型在 RL 中对应"带辅助预测损失的状态估计"（Q5 的 Ji 2022、HIM 2024）；"按时刹车"对应一个能预测停止点的策略，它需要知道自身速度和尚未生效的指令。这两项都可以只在训练中实现（辅助损失、观测特征），导出的网络仍然是 obs→action。

### Gaps
- Miall 1993 全文没有读到：它对"损伤前向模型或延迟模型分别产生什么频率的振荡"的具体预测、以及用到的视觉追踪数据，本文没有核实。
- Bhanpuri 2014 中"过冲型病人高估还是低估惯量"：一个二手来源（引用该文的 JHU 后续论文摘要）说过冲型高估、欠冲型低估；另一个二手来源（教学卡片）说法相反。原文全文本次没取到（PMC 有人机验证，Europe PMC 无全文 XML），方向未定。
- 人类小脑意向性震颤的频率只见到二手来源："共识声明定为 < 5 Hz，但可能基于缺少客观测量的动物实验"，另有 3–4 Hz、2–5 Hz 等说法 — [Semmelweis 学位论文](https://repo.lib.semmelweis.hu/bitstream/handle/123456789/8838/kovacsandrea1.e.pdf?sequence=5)。没有读到 Deuschl 1998 共识原文中的数值。
- 失调动作中"轮替运动障碍"（dysdiadochokinesia，快速交替动作做不好）本次没有找到定量的一手研究，只作为临床术语提及。
- 没有找到直接把小脑核活动与"阻尼系数"定量对应的研究；Becker & Person 的作者也没有用"阻尼"来描述。

## Q2：生理性震颤和病理性震颤（特发性震颤、小脑意向性震颤、帕金森静止性震颤、阵挛）的频率和机制是什么？是中枢振荡器还是反射环路共振？正常情况下什么在阻止它们？

### Takeaway
震颤机制分两大类。**(1) 环路共振**：肢体力学共振（惯量 + 刚度）叠加反射环路的"增益 × 延迟"。属于这一类的有生理性震颤的机械-反射成分、小脑意向性震颤（失调的经皮层伺服）和阵挛（运动神经元兴奋性高 + 反射延迟长 → 极限环）。它们的共同特征是频率随负载或质量改变。**(2) 中枢振荡**：频率不随负载变化。属于这一类的有特发性震颤（4–12 Hz，橄榄-小脑系统的异常振荡）和帕金森静止性震颤（3–6 Hz，"新生"的病理振荡）；生理性震颤里是否存在一个 8–12 Hz 的中枢成分，至今有争议（Elble 认为有，Lakie 认为可以忽略）。正常时阻止这些震颤的因素有：肌肉本身的低通滤波、运动单位放电互不同步（Renshaw 回返抑制有去相关作用）、适中且时机合适的反射增益（由小脑调节），以及被动组织的阻尼。

### Cited Findings

**频率与机制一览**（"负载依赖"指加质量/负载后频率是否改变）

| 类型 | 频率 | 主流机制 | 负载依赖 | 证据强度 |
|---|---|---|---|---|
| 生理性（手） | 峰值 6–12 Hz；姿势时约 8 Hz，慢速运动时降到约 6 Hz | 机械共振为主，反射环路参与；8–12 Hz 中枢成分有争议 | 机械成分随质量变化 | 现象确立，成因有争议 |
| 小脑意向性/终末震颤 | 共识"< 5 Hz"（二手）；猴冷却实验 3–4 Hz（二手） | 失调的牵张反射与经皮层伺服交替 | 加质量后频率和幅度都下降 | 猴实验确立 |
| 特发性震颤（ET） | 4–12 Hz（二手） | 橄榄-小脑振荡；攀缘纤维-浦肯野突触异常；浦肯野细胞丢失（有争议） | 中枢成分负载无关 | 中枢起源较确立，具体环节有争议 |
| 帕金森静止性 | 3–6 Hz（McAuley 综述）；其他来源 3–7 Hz 或 4–9 Hz（二手） | 中枢起源 | — | 确立为中枢 |
| 踝阵挛 | 3.8–5.8 Hz，随负载变化（4 名痉挛病人） | 外周反射驱动的稳定极限环 | 频率与负载强相关 | 模型 + 小样本实验 |

各行的来源见下。

**生理性震颤：反射环路、机械共振还是中枢振荡？**
- McAuley & Marsden 2000 综述：生理性震颤"likely to be multifactorial"，来源包括中枢 10 Hz 范围的振荡、运动单位放电特性、机械共振和反射环路共振，不同条件下由不同来源主导；有的病理性震颤是生理成分的畸变，有的则是新生的，如 3–6 Hz 的帕金森震颤。[摘要] — [McAuley & Marsden 2000, Brain](https://doi.org/10.1093/brain/123.8.1545)
- Lippold 1970（反射环路说）：向下阶跃推一下伸直的手指，会引发持续常超过 1 s 的近似正弦振荡，频率与该受试者的生理性震颤相同；冷却手臂使频率降低，加温使频率升高；振荡时可记录到与手指运动同相的肌电爆发，因此不只是被动的机械衰减共振。结论：8–12 Hz 生理性震颤是牵张反射伺服环路的振荡（"underdamped servo-system"）。[摘要] — [Lippold 1970, J Physiol](https://doi.org/10.1113/jphysiol.1970.sp009018)
- Elble（中枢成分说）：生理性震颤由机械-反射成分和 8–12 Hz 成分组成，后者由 8–12 Hz 的运动单位成串放电产生；区分方法是加惯性负载，机械-反射成分频率会变，中枢成分不变。[二手] — [Elble 讲义 PDF](https://smithengineering.queensu.ca/mme/faculty/deluzio/jam/files/Elble.pdf)
- Elble 2003：100 名青年和 100 名老年人，手背加 300 g 负载。大多数人肌电里没有与震颤相关的谱峰；12 名青年和 14 名老人有明确的、与震颤相干的肌电峰，其中 8 名青年和 7 名老人在加负载后峰频下降不到 1 Hz；约 8% 的健康人肌电-加速度模式与轻度 ET 无法区分。[摘要] — [Elble 2003, Clin Neurophysiol](https://doi.org/10.1016/S1388-2457(03)00006-3)
- Lakie 等 2012（共振说）：姿势状态下肌电谱较平，而加速度谱有尖峰，所以肌电 → 加速度的增益在震颤最大处（约 8 Hz）达峰，曲线形状提示机械共振；慢速自主屈伸腕使震颤变大，峰频降到约 6 Hz，这一变化不能归因于肌电，而是共振特性的变化（作者解释为触变性）。[摘要] — [Lakie et al. 2012, J Physiol](https://doi.org/10.1113/jphysiol.2011.226449)
- Lakie 等 2015：用离心机提高重力（只增加需要的肌力、不改变惯量），发现手震颤峰频"99% predictable on the basis of a resonant mechanism"，并指出用加质量的办法判断时，加质量也加大了维持姿势所需的力，结果会有歧义。[摘要] — [Lakie et al. 2015, J Physiol](https://doi.org/10.1113/JP270464)

**小脑意向性震颤**：见 Q1 的 Hore & Flament 1986、Flament & Hore 1986、Vilis & Hore 1977/1980。关键事实：加质量后频率和幅度都下降，无视觉时仍出现，伺服样反应的潜伏期 50–80 ms，属于反馈环路类机制。[摘要] — [Hore & Flament 1986](https://doi.org/10.1152/jn.1986.56.1.123)

**特发性震颤（ET）与橄榄-小脑环路**
- Pan 等 2020：ET 病人尸检小脑中攀缘纤维（CF）→ 浦肯野细胞（PC）的突触修剪缺陷与 GluRδ2 表达降低相关；GluRδ2 不足的小鼠出现类似 ET 的震颤，病毒补回 GluRδ2 可以抑制震颤；逐级的光遗传/药理抑制证明多余的 CF-PC 突触活动是产生震颤所**必需**的；**光遗传让 PC 同步放电足以在野生型小鼠中诱发震颤**；ET 病人的小脑脑电也有过度振荡。[摘要] — [Pan et al. 2020, Sci Transl Med](https://doi.org/10.1126/scitranslmed.aay1769)
- Louis 等 2007：33 例 ET 对比 21 例对照。75.8%（25/33）的 ET 脑无路易小体，但有小脑病理改变：浦肯野细胞每 100 倍视野 6.6±2.4 个，对照为 9.6±3.4 个（P < 0.01）；浦肯野细胞轴突"鱼雷样"肿胀约为对照的 7 倍。[摘要] — [Louis et al. 2007, Brain](https://doi.org/10.1093/brain/awm266)
- 哈尔明碱（harmaline）模型：药物使下橄榄核（主要是尾侧内侧副橄榄核）的攀缘纤维节律性同步放电，产生 8–12 Hz 震颤；必需结构是下橄榄、攀缘纤维和小脑深部核团，浦肯野细胞不是必需的；只有约一半能抑制哈尔明碱震颤的药物在临床上有效。[二手：Tremor and Other Hyperkinetic Movements 期刊综述的搜索摘要] — [tremorjournal.org/articles/108](https://tremorjournal.org/articles/108)
- 分类与频率：MDS 2018 共识按两条轴分类，轴 1 为临床特征（含分布、激发条件等），轴 2 为病因；ET 被保留为一个"综合征"。[摘要] — [Bhatia et al. 2018, Mov Disord](https://doi.org/10.1002/mds.27121)。ET 的 4–12 Hz 来自二手概述 — [EAN 对 2018 分类的介绍](https://www.ean.org/research/resources/neurology-updates/detail/new-classification-of-tremor-released-by-the-international-parkinson-and-movement-disorder-society)；[Scholarpedia "Tremor"（镜像）](https://encycloreader.org/r/scholarpedia.php?q=Tremor)

**帕金森静止性震颤**：3–6 Hz，属于"新生"的中枢病理振荡，而不是生理成分的畸变。[摘要] — [McAuley & Marsden 2000](https://doi.org/10.1093/brain/123.8.1545)。其他来源给出 3–7 Hz、4–9 Hz。[二手] — [Scholarpedia（镜像）](https://encycloreader.org/r/scholarpedia.php?q=Tremor)

**阵挛：高增益 + 延迟的不稳定**
- Hidler & Rymer 1999（仿真）：阵挛需要两个条件**同时**出现，即远端腿部肌肉那样长的反射延迟，加上运动神经元兴奋性升高（用降低电流阈值来表示）。兴奋性升高时正常反射变得不稳，出现类似痉挛病人的振荡；延迟短时振荡衰减，延迟长时振荡增长并持续。[二手：IEEE 摘要与搜索摘要] — [Hidler & Rymer 1999, IEEE Trans Rehabil Eng](https://ieeexplore.ieee.org/document/788469)
- Hidler & Rymer 2000（4 名痉挛病人 + 模型）：Floquet 乘子始终小于 1，稳态周期轨道与踝的初始位置无关；踝运动频率和肌电爆发频率都与外加负载强相关 → 阵挛是**由外周感受器驱动的局部稳定极限环**。模拟显示：延迟使反射在肌肉**缩短期**才出现，所以维持振荡所需的额外反射力矩很小；抵抗牵拉的主要是性质稳定的被动力学，因此这个振荡对反射通路中的小扰动很鲁棒。[摘要] — [Hidler & Rymer 2000, IEEE Trans Biomed Eng](https://doi.org/10.1109/10.887937)
- 频率：同组研究报告踝阵挛在 3.8 Hz 到最高 5.8 Hz 之间随负载变化；概述类来源给 3–8 Hz。存在"中枢发生器"的少数派观点。[二手] — [Clonus（Wikipedia，二手）](https://en.wikipedia.org/wiki/Clonus)
- Agarwal & Gottlieb 1977（人踝，正弦力矩驱动）：踝关节顺应性的共振频率在 3–8 Hz，随紧张性肌肉活动增加而升高；有紧张性活动时牵张反射共振在 5–6.5 Hz；节律牵拉诱发的肌电比牵拉起点滞后 **50–70 ms**；文中把自持性阵挛与腓肠肌-比目鱼肌疲劳联系起来。[摘要] — [Agarwal & Gottlieb 1977, J Physiol](https://doi.org/10.1113/jphysiol.1977.sp011852)

**反射潜伏期参考值**
- 短潜伏期牵张反射 R1 为 20–45 ms，长潜伏期 R2 为 50–75 ms（Scott 组的定义）；其他文献把长潜伏期写作 50–100 ms。[二手] — [Pruszynski 等（PMC2724331）](https://pmc.ncbi.nlm.nih.gov/articles/PMC2724331)；[Pruszynski & Scott 2012, Exp Brain Res](https://doi.org/10.1007/s00221-012-3041-8)

**正常时阻止震颤的因素**
- 肌肉低通：神经-肌肉标本"much less responsive to the higher frequency components contained in individual action potentials or generated in tremor"，适合产生平稳的运动。[摘要] — [Mannard & Stein 1973, J Physiol](https://doi.org/10.1113/jphysiol.1973.sp010138)
- Renshaw 去相关和对约 10 Hz 的削弱（详见 Q3）。— [Maltenfort et al. 1998](https://doi.org/10.1152/jn.1998.80.1.309)；[Williams & Baker 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2690978)
- 小脑对反馈时机和幅度的调节（Q1）；小脑震颤"不只是增益升高"，而是时机错乱。— [Vilis & Hore 1980](https://doi.org/10.1152/jn.1980.43.2.279)

### Inferences
- **从翻转率反推等效频率。** [推导] 设动作是频率 f 的正弦，以 f_s = 50 Hz 采样，则 Δa 每个周期变号 2 次，翻转率 r ≈ 2f/f_s，即 f ≈ r × 25 Hz。15–25% 对应约 **3.75–6.25 Hz**。对照：如果动作是逐步独立的白噪声，翻转率约 2/3；如果是随机游走（Δa 独立），约 1/2。我们的 15–25% 远低于这两个值，说明动作不是白噪声，更像是在慢速运动上叠加了一个约 4–6 Hz 的成分（或几种成分的混合）。这个频段恰好落在小脑震颤、阵挛、帕金森震颤所在的范围，但这只是频率巧合，不能说明机制相同。建议直接对每个关节的 a 和 τ 做功率谱，找出峰频。
- **借用震颤学的"负载/延迟依赖"诊断法。** [推导] 如果振荡来自"增益 × 延迟"的反馈环路，峰频应随环路延迟和负载变化：对于以延迟为主的环路，振荡周期约为环路总延迟的 2 倍量级。我们的环路延迟约 30–60 ms（10–40 ms 命令延迟加 0–20 ms 采样保持），对应约 8–17 Hz，而且从 10 ms 改到 40 ms 时频率应明显移动。实测翻转率不随延迟变，所以更像"中枢振荡"，即振荡在策略映射内部产生。可以补做三个对照实验（只在诊断环境里做）：(i) 给连杆加质量或 armature，看峰频是否移动；(ii) 关掉观测噪声，看抖动是否明显下降，若下降则类似"增强的生理性震颤"，即噪声被高增益放大；(iii) 冻结或替换观测中的上一步动作，看抖动是否消失。
- **"上一步动作"输入可能构成一个策略内部的振荡器。** [推导] 观测含 a_{t−1}，所以"策略 + 观测"等价于一个一步记忆的循环系统 a_t = π(s_t, a_{t−1})。如果某关节的 ∂a_t/∂a_{t−1} 明显为负（接近 −1），策略自己就会产生来回交替，而且与延迟无关，这与"翻转率不随延迟变"相符。可以对训练好的策略直接算这个雅可比（对角元）来检验。生物上的类比是回返负反馈：弱时起去相关作用，过强或带延迟时自身也可能振荡（见 Q3）。
- **躯干晃动随延迟增大，属于"阵挛型"的延迟裕度问题。** [推导] 这与 Hidler & Rymer 的结论（延迟越长越容易失稳）以及站立控制模型（Q4 的 Asai 2009）一致。它和关节级抖动是两个不同的问题，对策也不同：前者靠预测（传出拷贝、状态估计）和降低站立时的反馈增益，后者靠消除策略内部的高频成分。

### Gaps
- "手部加 1 kg 机械共振频率约降 2 Hz"只出现在搜索摘要中，出处不明，没有列入 Cited Findings。
- 没有读到 Deuschl 1998 / Bhatia 2018 共识的全文，各类震颤频率范围依赖二手概述；各来源之间范围重叠很大，频率本身不能用来区分类型（二手来源也这样说）。
- 生理性震颤中 8–12 Hz 中枢成分是否存在：Elble 与 Lakie 两派结论相反，本次没有找到能定论的研究。
- 帕金森震颤的环路机制（如基底节-丘脑-皮层与小脑-丘脑-皮层的"调光开关"模型）本次没有查证，只给出频率和"中枢起源"的结论。
- ET 中浦肯野细胞丢失是否可重复：据记忆有反对的病理研究（如 Rajput 等 2012、Symanski 等 2014），本次未核实。

## Q3：Renshaw 细胞和交互抑制对稳定性有什么贡献（限制运动神经元增益、去相关、阻尼）？证据强还是有争议？

### Takeaway
这两个回路的**解剖和生理特性是确立的**；它们在稳定性上的**功能**主要来自计算模型和人类 H 反射的间接测量，因此是"合理但有争议"。Renshaw 回返抑制被认为是可变增益调节器（弱收缩时抑制强、强收缩时抑制弱）；在模型中，它能去除运动神经元之间的相关，削弱运动神经元池输出中的谱峰，约 10 Hz 处尤其明显，从而减轻生理性震颤。但小鼠中从发育期就去掉 Renshaw 细胞的抑制性输出后，步态、协调和握力都没有变化（被代偿了），所以它"是否必需"有争议。交互抑制在屈伸运动中随运动神经元一起被中枢调节，**在共收缩时则不随之调节**；脑损伤后这种调节紊乱，可能导致不当的共收缩。

### Cited Findings
**Renshaw 回返抑制**
- Hultborn、Lindström、Wigström 1979：回返抑制明显减小运动核对给定突触输入的输出；高位中枢对 Renshaw 细胞的会聚使回返抑制可以作为运动神经元水平的**可变增益调节器**，"allow for an optimal resolution in the force control during weak as well as strong contractions"；Renshaw 细胞还抑制 γ 运动神经元和 Ia 抑制性中间神经元，三者一起构成运动系统的"输出级"。[摘要] — [Hultborn et al. 1979, Exp Brain Res](https://doi.org/10.1007/BF00237722)
- Hultborn & Pierrot-Deseilligny 1979（人，H 反射技术）：最弱的自主收缩时回返抑制增强；收缩力越大，回返抑制逐渐**减弱**。[摘要] — [Hultborn & Pierrot-Deseilligny 1979, J Physiol](https://doi.org/10.1113/jphysiol.1979.sp013037)
- Maltenfort、Heckman、Rymer 1998（仿真）：回返抑制没有像预想那样降低同步系数的平均值，而是降低了它的**方差**，即正相关和负相关都被压低；作者认为回返抑制是一种负反馈，使接受共同输入的运动神经元**去相关**；没有回返抑制时运动神经元池总输出有一个谱峰，回返抑制使其减小或消失；这是一种"在对静态增益影响最小的情况下调节群体动态行为"的有力手段；作者推测 Renshaw 细胞可减轻生理性震颤。[摘要（部分经搜索摘要）] — [Maltenfort et al. 1998, J Neurophysiol](https://doi.org/10.1152/jn.1998.80.1.309)
- Maltenfort 等 1993（NIPS）：很弱的抑制就足以使运动神经元最大程度地去同步，对总活动的影响可以忽略。[二手] — [NIPS 1993](https://papers.nips.cc/paper_files/paper/1993/hash/2823f4797102ce1a1aec05359cc16dd9-Abstract.html)
- Williams & Baker 2009（生物物理模型）：Renshaw 反馈部分抵消约 10 Hz 的活动，降低 10 Hz 处的皮层-肌肉相干性和震颤幅度；搜索摘要给出的数值是 10 Hz 相干性从 0.038 降到 0.014；作者自己说回返抑制"unlikely to be the only"减震颤系统。搜索摘要还提到同一环路会产生约 30 Hz 的运动神经元同步振荡，这一点未读原文核实。[二手] — [Williams & Baker 2009, J Neurosci (PMC2690978)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2690978)；[Newcastle 存档](https://apps-eprint4-l.ncl.ac.uk/151483)
- 2021 年灵长类研究（Edgley、Williams、Baker）在上肢运动神经元中发现回返抑制，作者认为支持减震颤假说。[二手] — [Cambridge Repository](https://www.repository.cam.ac.uk/items/56a0b640-8cfd-4f6b-9345-7570abb0de16)
- Alvarez & Fyffe 2007 综述：Renshaw 细胞已被研究 50 多年，是定义最清楚的脊髓中间神经元；新的识别手段"should aid ... clarify their role in modulating motor output"，即其功能仍有待阐明。[摘要] — [Alvarez & Fyffe 2007, J Physiol](https://doi.org/10.1113/jphysiol.2007.136200)
- Enjin 等 2017（小鼠，Chrna2 定向去除 Renshaw 细胞的 VIAAT，即去掉其抑制性输出）：药物诱发的新生鼠虚拟运动不受影响，成年鼠的步态、运动协调和握力也不变；运动神经元出现代偿：接受的自发抑制性输入频率下降、输入电阻降低、本体感觉谷氨酸能突触增多；Renshaw 细胞兴奋性升高。作者结论：Renshaw 细胞不是运动协调机制中直接必需的组成部分，但其信号塑造了运动神经元的兴奋性和突触输入。[二手：摘要] — [Enjin et al. 2017, J Neurosci (PMC6596475)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6596475)

**交互（Ia）抑制**
- Crone & Nielsen 1994 综述：Ia 传入到拮抗肌运动神经元的双突触通路是研究最充分的脊髓通路之一。在人类中，屈伸运动时大脑对 Ia 抑制性中间神经元的调节与对相应运动神经元的调节平行，但**共收缩时不是这样**；脑损伤病人中这种调节紊乱，可能导致拮抗肌不当的共收缩。[摘要] — [Crone & Nielsen 1994, Acta Physiol Scand](https://doi.org/10.1111/j.1748-1716.1994.tb09817.x)

**证据强弱小结**
- 强：回路存在及其基本生理特性（数十年的猫和人类研究）— [Alvarez & Fyffe 2007](https://doi.org/10.1113/jphysiol.2007.136200)；回返抑制随收缩力变化 — [Hultborn & Pierrot-Deseilligny 1979](https://doi.org/10.1113/jphysiol.1979.sp013037)。
- 中等（主要是模型）：去相关、削弱谱峰、减轻约 10 Hz 震颤 — [Maltenfort et al. 1998](https://doi.org/10.1152/jn.1998.80.1.309)；[Williams & Baker 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2690978)。
- 有反证/争议：去掉 Renshaw 输出后行为基本正常，可能被代偿 — [Enjin et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC6596475)。

### Inferences
- **计算原则：用弱的局部负反馈压平增益、去相关，而不改变静态输出。** [推导] 在我们的策略里，最接近 Renshaw 的东西是"上一步动作 → 本步动作"的自耦合。离散时间下，0 < ∂a_t/∂a_{t−1} < 1 相当于漏积分器（低通）；∂a_t/∂a_{t−1} < 0 相当于高通，过强时产生隔步交替。生物的版本是**弱**负反馈（Maltenfort 1993：弱抑制就够用），且作用在连续时间、经过肌肉低通之后。所以生物给的启示不是"加负反馈"，而是"自耦合要弱，并且要放在低通之后"。对策略可做的检查见 Q2（雅可比）。
- **增益调度：精细时抑制强，用力时抑制弱。** [推导] Hultborn 的"可变增益"对应到奖励设计上，是按状态调节平滑项权重：待机或站立时权重高（要求精细、安静），冲刺或挥拍时权重低（允许快速大幅变化）。这只需要改奖励，是允许的。ANYmal 羽毛球在一部分"无来球"环境中单独加回默认姿态奖励，是相近的做法（见同目录上级的 curriculum_and_sports.md）。
- **"运动模式"和"变硬模式"分开。** [推导] 中枢在屈伸运动时用交互抑制，在需要刚度时关掉它、改用共收缩。T1 的关节是一个双向力矩电机，没有"共收缩"通道，刚度由固定的 Kp/Kd 决定（见 Q4）。因此"变硬"只能靠有延迟的策略反馈实现，这天然更容易振荡。
- **跨关节去相关。** [推导] 如果多个关节的翻转是同步的（共同输入），可以考虑惩罚各关节高频分量的共模部分；这只是类比，没有文献支持。

### Gaps
- 没有找到人体中直接证明"Renshaw 抑制降低震颤"的实验（Williams & Baker 是模型，2021 年灵长类研究只读到二手摘要）。
- 交互抑制对"阻尼"或"防止过冲"的定量贡献，本次没有找到一手研究。
- Renshaw 回路"增益"的具体数值（如抑制使输出下降多少百分比）未找到可引用的数据。

## Q4：肌肉动力学"免费"提供多少平滑（带宽多少 Hz）？神经系统怎样用共收缩/阻抗在延迟下稳定姿态和任务？怎样在刚度与能耗之间取舍？

### Takeaway
从神经驱动到肌力，肌肉本身就是一个**接近临界阻尼的二阶低通滤波器**。线性驱动下，力的相位滞后在慢运动单位约 1 Hz、快运动单位约 5 Hz 处达到 90°；运动神经元对输入导数的敏感性（相当于超前补偿）能把这个频率提高约一倍（截止频率之比为 0.6–2.8）。所以无论神经信号多"抖"，肌力里很少有约 5–10 Hz 以上的成分。T1 的 PD 执行器没有这一级滤波：目标一跳，力矩立刻跟着跳。这正是我们"抖动在力矩、不在关节角"的结构性原因。人站立时，内在（零延迟）刚度只有维持平衡所需的约 64–91%，剩下的缺口靠每秒约 2.6 次的预测性"冲量式"小调整补上，而不是靠连续的高增益反馈。面对不稳定的任务，人会**有选择地**提高某个方向的阻抗（Burdet 2001），这也能降低运动噪声的影响（Selen 2009）；共收缩的程度按"稳定、准确、省力"同时优化来学习（Franklin 2008）。

### Cited Findings
**肌肉作为低通滤波器**
- Partridge 1965 是肌肉频率响应研究的早期经典。[本次只核实了书目信息，未读到摘要] — [Partridge 1965, J Appl Physiol](https://doi.org/10.1152/jappl.1965.20.1.150)
- Mannard & Stein 1973（猫比目鱼肌，随机刺激）：在中等长度和生理放电率下，频率响应接近一个"simple, linear, second-order system **near critical damping**"；肌肉对行为中常见频段的波动保持高敏感，但对单个动作电位或震颤中的高频成分响应小得多；放电率升高或肌肉被拉长时肌肉更"迟钝"（阻尼增加、固有频率降低）；靠**募集**更多运动单位来增加张力则不会变迟钝。[摘要] — [Mannard & Stein 1973, J Physiol](https://doi.org/10.1113/jphysiol.1973.sp010138)
- Bawa & Stein 1976（人比目鱼肌）：刺激 → 张力的频率响应符合二阶低通；踝背屈（肌肉变长）时低频增益上升、固有频率下降，阻尼比不变或略升。具体固有频率数值不在摘要中。[摘要] — [Bawa & Stein 1976, J Neurophysiol](https://doi.org/10.1152/jn.1976.39.4.788)
- Baldissera、Cavallari、Cerri 1998（猫运动单位，0.5–20 Hz 正弦调制）：用"无导数敏感性"的线性模型驱动时，力的相位滞后 90° 出现在慢运动单位约 **1 Hz**、快运动单位约 **5 Hz**；改用真实运动神经元驱动时，达到 90° 的频率约提高一倍；−3 dB 截止频率与运动单位的达峰时间成反比；运动神经元驱动与模型驱动的截止频率之比在 0.6–2.8 之间，与"体内实际配对"的单位最接近时比值大于 2。标题直接称之为"运动神经元对肌肉低通特性的**预补偿**"。[摘要] — [Baldissera et al. 1998, J Physiol](https://doi.org/10.1111/j.1469-7793.1998.611bh.x)
- 二手背景：肌肉响应在调制频率超过约 0.5–1 Hz 后开始衰减，而运动神经元在约 1 到 10–20 Hz 之间放大；1989 年的会议文章称运动神经元的动态敏感性使运动单位截止频率提高约 10 倍（与 1998 年的 0.6–2.8 倍不一致，以 1998 年期刊论文为准）。[二手] — [搜索摘要所引 Baldissera 1998 PDF](https://air.unimi.it/retrieve/dfa8b99f-0168-748b-e053-3a05fe0a3a96/%281998b%29%20J%20Physiol.pdf)
- 兴奋 → 激活动力学：常用一阶模型，激活时间常数约 10 ms、去激活约 40 ms（OpenSim 文档引 Zajac 1989、Winters 1990）。[二手] — [OpenSim: First-Order Activation Dynamics](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53090590/First-Order+Activation+Dynamics)
- 关节层面：人踝在正弦力矩驱动下顺应性共振在 3–8 Hz，随紧张性活动增强而升高。[摘要] — [Agarwal & Gottlieb 1977](https://doi.org/10.1113/jphysiol.1977.sp011852)
- 姿势控制的有效频段很低：Peterka 用伪随机的视觉环境/支撑面转动测站立晃动的传递函数，分析频段为 0.017–2.23 Hz，并发现随刺激幅度增大会出现"感觉通道重新加权"。[摘要] — [Peterka 2002, J Neurophysiol](https://doi.org/10.1152/jn.2002.88.3.1097)

**站立：内在刚度不够，靠预测性间歇控制**
- Loram & Lakie 2002：直接测得的踝内在刚度平均为最低稳定所需值的 **91±23%**，多数人不够；这一刚度主要来自足部、跟腱和腱膜，而不是激活的小腿肌纤维；作者提出小腿肌肉靠"预测性地、冲量式地移动弹簧的静息位置"维持平衡，而不是靠调刚度。[二手：搜索摘要引原文] — [Loram & Lakie 2002, J Physiol (PMC2290720)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2290720)
- Casadio 等对 1° 量级扰动测得 64±8% 的临界刚度，认为 91% 处于正常范围的高端。[二手] — [Casadio et al., Gait Posture](https://dx.doi.org/10.1016/j.gaitpost.2004.05.005)
- Loram、Maganaris、Lakie 2005（超声测肌肉长度，10 名受试者安静站立）：小腿肌肉平均每秒主动调整 **2.6 次**，每次单向晃动 2.8 次，每次是 30–300 μm 的小幅冲量式调整；其时序与"多感觉整合、模式识别、用内部模型预测和规划"一致，不符合"只靠局部反射"；作者认为站立是一种熟练、经过试错并自动化（可能由小脑完成）的技能。[摘要] — [Loram et al. 2005, J Physiol](https://doi.org/10.1113/jphysiol.2004.076307)
- Asai 等 2009（模型）：考虑到踝内在刚度不足、反馈延迟大，比较两种控制器：连续 PD 和间歇 PD（在相平面中靠近鞍点稳定流形时关掉 PD，可带死区）。间歇控制器的稳定增益区域大得多，因此**鲁棒得多**，且可以用小得多的反馈增益。[摘要] — [Asai et al. 2009, PLoS ONE](https://doi.org/10.1371/journal.pone.0006169)
- Gawthrop 等 2011：事件驱动的间歇控制（"continuous observation, intermittent action"）比连续控制能解释更多的人类行为；系统有显著延迟时，间歇预测控制的计算量比连续预测控制小。[摘要] — [Gawthrop et al. 2011, Biol Cybern](https://doi.org/10.1007/s00422-010-0416-4)

**阻抗、共收缩与能耗**
- Hogan 1984：提出用拮抗肌共激活来自适应地控制关节的机械阻抗，并以维持前臂姿势为例分析。[记忆，未核对摘要] — [Hogan 1984, IEEE Trans Autom Control](https://doi.org/10.1109/TAC.1984.1103644)
- Hogan 1985：把"阻抗控制"确立为机器人操作的控制框架。[记忆] — [Hogan 1985, ASME J Dyn Syst Meas Control](https://doi.org/10.1115/1.3140702)
- Burdet 等 2001：在机器人接口制造的不稳定动力学环境中，人学会通过"selective control of impedance geometry"来稳定，这种策略"skillful and energy-efficient"，即只在不稳定的方向上提高刚度。[摘要] — [Burdet et al. 2001, Nature](https://doi.org/10.1038/35106566)
- Franklin 等 2008：提出运动学习同时优化稳定、准确和效率，形式是一个"V 形"学习函数，规定了每块肌肉的前馈指令如何按误差调整；仿真中肌肉激活、力和阻抗的演变与人相似。[摘要] — [Franklin et al. 2008, J Neurosci](https://doi.org/10.1523/JNEUROSCI.3099-08.2008)
- Selen、Franklin、Wolpert 2009：肌肉收缩会通过信号相关噪声（SDN）增加内部变异；但只要刚度增加得比噪声增加得多，提高刚度就能减小运动学变异，也就是说，即使不稳定只来自被动力学和指令噪声，刚度控制也能改善稳定性。[二手：摘要片段] — [Selen et al. 2009, J Neurosci (PMC2784227)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2784227)
- Harris & Wolpert 1998：只假设神经控制信号带有方差随信号幅度增大的噪声（信号相关噪声），再选使终点方差最小的轨迹，就能预测扫视和手臂运动平滑对称的速度曲线、Fitts 定律和 2/3 幂律，**不需要显式的平滑代价**。[摘要] — [Harris & Wolpert 1998, Nature](https://doi.org/10.1038/29528)
- Todorov & Jordan 2002：在不确定性下，最优反馈控制的策略是让与任务无关的维度自由变化，只纠正干扰任务目标的偏差（"最小干预原则"）。[摘要] — [Todorov & Jordan 2002, Nat Neurosci](https://doi.org/10.1038/nn963)

### Inferences
- **结构差异：生物的低通在"指令 → 力"之间，我们的没有。** [推导] T1：τ = Kp(q*_延迟 − q) − Kd·q̇，目标到力矩之间只有延迟，没有低通。生物：神经指令先经过约 10/40 ms 的激活动力学和固有频率约 1–5 Hz、接近临界阻尼的二阶环节，才变成力。所以神经指令里的高频成分（单个放电、噪声）不会变成力的高频成分。我们实测"关节角只跟随约 1.5 Hz 以下、抖动在力矩"，恰好说明肢体惯量加 PD 只在角度层面起了低通作用，力矩层面完全没有。这也意味着在我们的系统里，"让力矩平滑"只能由策略自己做。
- **比赛规则下不能把低通放进执行器。** [推导] 只在训练执行器里加低通，会造成训练与评测的动力学不一致；评测执行器又不能改。所以"肌肉低通"只能以两种方式借鉴：(a) 写进**奖励**，作为频率选择性的惩罚；(b) 作为网络内部的固定滤波层（灰色地带，见 Q5）。
- **"肌肉式"频率选择性惩罚（允许，只改奖励）。** [推导] 一阶差分惩罚（action rate）对频率 f 的权重是 |2 sin(πf/f_s)|²：f_s = 50 Hz 时，1 Hz 处为 0.0158，25 Hz 处为 4，相差约 250 倍。二阶差分 (a_t − 2a_{t−1} + a_{t−2})² 的权重是它的平方，相差约 6.4 万倍，形状接近肌肉的二阶低通（每十倍频程 40 dB）。用"刹车"做具体对比：在 5 步（100 ms）内把目标线性改变 A，一阶差分代价为 A²/5 = 0.2A²，二阶差分代价为 2A²/25 = 0.08A²；一步幅度 ±A 的翻转，一阶差分代价为 4A²，二阶差分为 16A²。翻转与刹车的代价比，一阶差分为 20，二阶差分为 200。也就是说，同样压制翻转时，二阶差分对 100 ms 刹车的误伤约少一个数量级。更接近生物的写法是：用一个固有频率 3–5 Hz（相当于快肌）、临界阻尼的二阶滤波器 LPF，惩罚 ‖a_t − LPF(a)_t‖²，即只惩罚"肌肉滤不掉"的部分；滤波器状态只存在于训练环境中，不影响导出的网络。这只是推导，在 T1 上的效果需要实验验证。同目录上级的 reward_regularization.md 已调研过二阶差分惩罚的现有用法，可以对照。
- **预补偿是正常现象，不是缺陷。** [推导] 运动神经元用"导数敏感性"去"过驱动"肌肉的低通，以保住速度（Baldissera 1998）。policy_architecture.md 引用的 Christmann 批评"策略学会过度驱动滤波器，原始输出振荡更厉害"，在生物看来正是这种预补偿。如果最终采用网络内部的滤波，应当让策略在训练时就带着滤波学，而不是事后再加（CAPS 的事后滤波实验导致过冲和失控，见 policy_architecture.md）。
- **站立：先选"自己就稳"的姿态，再用小增益、间歇式修正。** [推导] "给常值目标站不住"对应人踝"内在刚度只有所需的 64–91%"。可以做一个具体检查：把踝（以及髋）的 Kp 换算成绕支撑点的倾倒刚度，与 m·g·h（质量 × 重力加速度 × 质心高度）比较；如果比值小于 1，说明固定 PD 在静态上就扶不住，所有平衡都要靠有延迟的策略反馈。生物的对策有三条：(1) 选被动结构更稳的姿态（Loram & Lakie：刚度主要来自肌腱和足）；对 T1 而言是调整默认关节角（更宽站距、膝更弯），使 PD 的固定刚度更接近临界值。这要改机器人初始化/默认姿态，必须同步改 `player_cfg.py`（doc/09）。(2) 允许在小范围内晃动，只修正超出范围的偏差：Asai 2009 的死区/间歇控制可以用小得多的增益，Todorov 的最小干预原则也是这个意思。我们只能在**奖励**里实现，例如站立奖励设一个死区，死区内不罚姿态偏差、只罚动作变化；不能在策略里写开关。(3) 预测性控制（Q1 原则 2）。
- **信号相关噪声训练（允许，但纯属推测）。** [推导] Harris & Wolpert 说明，只要噪声随指令幅度增大，"最小化终点方差"就自然产生平滑运动。在训练中给执行的动作加上与 |Δa| 或 |a − a_默认| 成比例的噪声，会让来回翻转在回报上变得"昂贵"（终点更不准），同时不惩罚必要的单次大动作。本次没有找到在腿足或人形 RL 中检验这一做法的文献。评测时没有这种噪声，这一点与观测噪声随机化同理，不构成违规。
- **没有"共收缩"通道。** [推导] 生物在延迟下的主要防振荡手段之一是提高零延迟的内在阻抗（共收缩），T1 在评测中做不到：Kp/Kd 固定，策略只能改变目标。策略对目标的反馈本质上是"有延迟的刚度"，延迟越大越容易引起晃动，这与"延迟大则躯干晃动大"相符。能利用的只剩"阻抗的几何"，即通过姿态改变固定 PD 在任务方向上的等效刚度（Burdet 2001 所说的选择性，只是我们靠姿态而不是靠共收缩实现）。

### Gaps
- Bawa & Stein 1976 和 Mannard & Stein 1973 的具体固有频率和阻尼比数值只在全文中，本次未读到（PMC 页面有人机验证）。搜索摘要提到另一项研究"二重极点在 1.85 Hz 加纯延迟"，出处不明，没有采用。
- Hogan 1984 的具体结论（最优共收缩水平与延迟/增益的关系）本次未核对，只按记忆列出。
- 没有找到在腿足/人形 RL 中检验"信号相关噪声"或"肌肉式二阶低通惩罚"的研究。
- T1 的 Kp、Kd、质量和质心高度本次没有查，"内在刚度/临界刚度"比值需要在服务器的配置中计算。

## Q5：机器人/RL 中有哪些对应做法和已发表证据（延迟感知策略、前向模型观测、学习的状态估计、执行器网络、可变阻抗动作空间、肌肉式执行器、低通模型、策略内滤波），对抖动有何影响？哪些对我们可用？

### Takeaway
已发表的机器人工作支持以下几点：(1) 在训练中精确模拟执行器动力学和延迟（Hwangbo 2019、Tan 2018），我们已经在做；(2) 有延迟时把"已发出未生效的动作"并入状态（Katsikopoulos 2003，DCAC）；(3) 用学习的状态估计/内部模型作为观测（Ji 2022、HIM 2024），但这些方法依赖观测历史；(4) 可变阻抗动作空间（VICES、Bogdanovic 2020、Spoljaric 2025）在鲁棒性上有收益，但**要求策略输出 PD 增益，违反我们的规则**；(5) 肌肉式执行器（Peng 2017、Wochner 2022、MyoSuite、DEP-RL）只能作为思路来源，不能用于评测；(6) 策略侧的平滑损失（LCP、CAPS）和滤波，已在同目录上级的 policy_architecture.md 中调研过，其中 LCP 是在人形上与低通滤波直接比较过的方法。**没有一项**工作专门研究"与延迟无关的人形力矩抖动"与生物机制的对应关系，下面的对应关系大多是推导。

### Cited Findings
**执行器建模与延迟**
- Hwangbo 等 2019：用真实数据训练的"执行器网络"进入仿真，仿真中训练的策略迁移到 ANYmal，实现精确的速度跟踪、更快的奔跑和复杂姿态下的摔倒恢复。[摘要] — [Hwangbo et al. 2019, Sci Robot](https://doi.org/10.1126/scirobotics.aau5872)。同一论文用"力矩变化率"平滑代价，理由是策略输入只有 t、t−0.01、t−0.02 三帧，"might not effectively capture the dynamics at high frequency (>100 Hz)"。[二手：同目录上级 reward_regularization.md 摘录原文] — [arXiv 1901.08652](https://arxiv.org/abs/1901.08652)
- Tan 等 2018：用系统辨识建立精确的执行器模型并**模拟延迟**，再加上物理参数随机化、扰动和紧凑的观测空间，在 Minitaur 上实现小跑和奔跑的仿真到实机迁移。[摘要] — [Tan et al. 2018, RSS](https://doi.org/10.15607/RSS.2018.XIV.010)
- Katsikopoulos & Engelbrecht 2003：带固定动作延迟 d 的 MDP，等价于一个把最近 d 个动作并入状态的无延迟 MDP。[记忆] — [Katsikopoulos & Engelbrecht 2003, IEEE TAC](https://doi.org/10.1109/TAC.2003.809799)
- Ramstedt、Bouteiller 等（DCAC）：研究随机延迟环境，提出事后部分重采样轨迹片段的离策略多步价值估计，在加了延迟的 MuJoCo 基准上明显优于 SAC。[摘要] — [arXiv 2010.02966](https://arxiv.org/abs/2010.02966)

**学习的状态估计/内部模型**
- Ji 等 2022：策略网络（输出期望关节位置）与状态估计网络（输出基座线速度、足端高度、接触概率）同时训练；在实机上通过多种地形，平地最高 3.75 m/s，摩擦系数 0.22 的滑板上 3.54 m/s。[摘要] — [Ji et al. 2022, IEEE RA-L](https://doi.org/10.1109/LRA.2022.3151396)
- Long 等 2024（HIM）：受经典"内模控制"启发，把地形等外部状态当作扰动，根据机器人自身的响应来估计；"混合内部嵌入"包含显式速度和隐式稳定性表示，用对比学习使其接近机器人的**下一状态**；只用关节编码器和 IMU。[摘要] — [Long et al. 2024, ICLR (arXiv 2312.11460)](https://arxiv.org/abs/2312.11460)

**可变阻抗动作空间（策略输出刚度/增益）**
- Martín-Martín 等 2019（VICES）：在路径跟随、开门、擦表面三个任务上比较多种动作空间；末端空间可变阻抗提高了样本效率，保持低能耗并保证安全，并能跨机器人和从仿真迁移到实机。[摘要] — [arXiv 1906.08880](https://arxiv.org/abs/1906.08880)
- Bogdanovic、Khadiv、Righetti 2020：策略在关节空间输出阻抗和期望位置，在接触不确定性下比力矩控制、位置控制更鲁棒；另加一项奖励来正则化阻抗，便于解释和迁移到实机。[摘要] — [arXiv 1907.07500](https://arxiv.org/abs/1907.07500)
- Spoljaric、Yan、Lee 2025：把刚度和关节位置一起放进动作空间，并分组（按关节、按腿、混合）；按腿分组的策略在速度跟踪和抗推上优于只输出位置的策略，混合分组能效最好；只在平地训练，户外多种地形上行走鲁棒。[摘要] — [arXiv 2502.09436](https://arxiv.org/abs/2502.09436)

**肌肉式执行器与动作参数化**
- Peng & van de Panne 2017：比较力矩、肌肉激活、目标关节角、目标关节角速度四种动作参数化；带局部反馈的高层参数化（如 PD 目标）显著改善学习速度、鲁棒性和动作质量。[摘要] — [arXiv 1611.01055](https://arxiv.org/abs/1611.01055)
- Wochner 等 2022：假设"高度非线性的肌肉动力学提供内在稳定性，有利于学习"，在指点、下蹲、跳高、击球任务上用最优控制、MPC 和 RL 比较肌肉与力矩执行器，结论是肌肉在数据效率、超参数敏感性和鲁棒性上有优势。具体数值本次未取得。[摘要] — [arXiv 2207.03952](https://arxiv.org/abs/2207.03952)
- Schumacher 等 2023（DEP-RL）：在过驱动的肌肉骨骼系统中，常见的探索噪声不够用；把自组织方法 DEP 引入 RL，在伸手和行走上的样本效率和鲁棒性都超过已有方法。[摘要] — [arXiv 2206.00484](https://arxiv.org/abs/2206.00484)
- Caggiano 等 2022（MyoSuite）：面向肌肉骨骼运动控制、接触丰富的仿真任务集。[摘要] — [arXiv 2205.13600](https://arxiv.org/abs/2205.13600)

**策略侧平滑（交叉引用，详见 policy_architecture.md）**
- LCP（对 log π 关于观测的梯度加惩罚）：在多款人形上，λ_gp = 0.002 时抖动降约 92%、回报降约 10%；低通滤波基线的抖动为 7.86±3.00，LCP 为 3.21。[二手：同目录上级 policy_architecture.md] — [LCP, arXiv 2410.11825](https://arxiv.org/abs/2410.11825)
- CAPS 的实验：把中值滤波、EMA 事后加到训练好的网络上，导致轻微过冲和振荡；FIR 滤波导致灾难性失控。[二手：同上] — [CAPS, arXiv 2012.06644](https://arxiv.org/abs/2012.06644)

**汇总：生物原则 → RL 做法 → 是否符合我们的规则**

| 生物原则 | RL/机器人做法 | 已发表证据 | 对抖动的证据 | 是否可用 |
|---|---|---|---|---|
| 小脑前向模型/状态估计 | 并估计器网络、预测下一状态的辅助损失 | Ji 2022；HIM 2024 | 无直接证据 | 可用：辅助损失只在训练时用；估计器若导出进同一网络仍是 obs→action。HIM 需要观测历史，需确认 `player_cfg` 是否支持 |
| 传出拷贝补偿延迟 | 观测中加入"已发出未生效的动作"（a_{t−2}） | Katsikopoulos 2003；DCAC | 无；预计主要改善晃动 | 作为观测特征可用，但要和 `player_cfg.py` 同步，并确认能否保留多步历史 |
| 精确模拟执行器 | 执行器网络/延迟模拟 | Hwangbo 2019；Tan 2018 | 间接 | 已在做（训练中用 DelayedPD 并随机化延迟） |
| 共收缩/可变阻抗 | 策略输出 Kp/Kd | VICES；Bogdanovic 2020；Spoljaric 2025 | 鲁棒性提升，非抖动 | **不可用**：评测执行器增益固定 |
| 肌肉低通/肌肉执行器 | Hill 型肌肉、低通执行器 | Peng 2017；Wochner 2022；MyoSuite | 间接（"内在稳定"） | **不可用**于评测；只在训练执行器里加会造成训练与评测不一致，不建议 |
| 肌肉低通（借鉴为代价） | 二阶差分/高通残差惩罚 | 无直接文献（推导） | 推导 | 可用（只改奖励） |
| 运动神经元预补偿 | 网络内固定 EMA，让策略带着滤波学 | CAPS/LCP 对比（负面多于正面） | 混合 | **灰色地带**：固定线性层算不算"手写规则"需要用户裁定 |
| 间歇控制/最小干预 | 死区式站立奖励、按状态调权重 | Asai 2009（生物模型）；ANYmal 无来球环境（见 curriculum_and_sports.md） | 无直接证据 | 可用（只改奖励/课程） |
| 姿态选择 | 改默认站姿以提高被动稳定性 | Burdet 2001；Loram & Lakie 2002（生物） | 推导 | 可用，但改初始化要同步 `player_cfg.py` |
| 信号相关/有色噪声 | 训练时加 SDN 或有色探索噪声 | Harris & Wolpert 1998（生物）；gSDE（见 policy_architecture.md） | gSDE 有，SDN 无 | 可用（训练时） |
| 小脑记忆/内部状态 | RNN/GRU 策略 | — | — | **不可用**：提交模型必须无状态 |

### Inferences
建议按以下优先级行动（[推导]，都需要实验验证）：
1. **先诊断，再选对策**（只做分析，不改训练）。对每个关节的 a 和 τ 做功率谱，找峰频（按 Q2 的换算，15–25% 翻转率约对应 4–6 Hz）；在诊断环境里分别加连杆质量、关掉观测噪声、冻结上一步动作输入，看峰频和翻转率怎样变化；对策略计算 ∂a_t/∂a_{t−1} 的对角元；检查各关节的翻转是否同步。如果冻结上一步动作后抖动消失或雅可比明显为负，问题就在"策略内部振荡器"，应优先处理观测中上一步动作的用法（如训练时对该输入加噪声或 dropout，或做 LCP 式梯度惩罚）。注意，改观测要同步 `player_cfg.py`。
2. **把"肌肉低通"写进奖励。** 用二阶差分或"相对于 3–5 Hz 二阶低通的残差"取代或部分替代一阶 action-rate，使惩罚集中在约 5 Hz 以上，减少对刹车的误伤。目标是同时改善"抖"和"停得慢"这两个症状。
3. **站立用间歇式、最小干预的奖励**（死区内不罚姿态、只罚动作变化），同时检查"PD 内在刚度 / m·g·h"比值，必要时调整默认站姿（同步 `player_cfg.py`）。
4. **补传出拷贝**（观测加 a_{t−2}，可选加估计的生效目标），主要针对随延迟增大的躯干晃动。
5. **训练时的信号相关噪声或有色噪声**：成本低，但证据最弱，可以放在最后试。
- 明确**不可用**的做法：策略输出 PD 增益；评测时用肌肉或低通执行器；带隐状态的循环策略；网络之外的事后滤波器。网络内固定滤波层属于灰色地带，需用户裁定。

### Gaps
- 没有找到任何把"人形 RL 力矩抖动"与生物震颤机制做系统对比的研究；本文所有对应关系都是类比和推导。
- Katsikopoulos & Engelbrecht 2003 的定理表述只按记忆列出，未读原文；随机延迟下需要多少步动作历史才能恢复马尔可夫性，本次没有核实（DCAC 论文讨论了随机延迟，但只读了摘要）。
- Wochner 2022 的数值结果（如对扰动的鲁棒性提高多少）、MyoSuite/DEP-RL 中肌肉执行器是否减少高频抖动，都没有取得。
- 可变阻抗类工作（VICES、Bogdanovic、Spoljaric）没有报告抖动/平滑指标，只报告了鲁棒性、能耗和跟踪精度。
- 比赛的 `player_cfg.py` 是否支持观测历史（如 Isaac Lab 的 `history_length`），需要在服务器仓库中确认（doc/09）。
- 有色（粉红）噪声探索：据记忆有 Eberhard 等 2023（ICLR）"Pink Noise Is All You Need"，本次未核实，也不清楚它对确定性策略抖动的影响。

## 附：文献条目（供 BibTeX）

> 格式：作者（年）. 标题. 期刊/会议 卷(期):页. DOI/URL。末尾标注核实情况：**[摘要]**/**[全文]** = 书目信息经 Europe PMC、arXiv 或出版社页面核对；**[搜索]** = 书目信息来自搜索结果；**[记忆]** = 未核对。按主题排列。

**小脑**
- Miall RC, Weir DJ, Wolpert DM, Stein JF (1993). Is the cerebellum a Smith predictor? *Journal of Motor Behavior* 25(3):203–216. doi:10.1080/00222895.1993.9942050 [搜索]
- Wolpert DM, Miall RC, Kawato M (1998). Internal models in the cerebellum. *Trends in Cognitive Sciences* 2(9):338–347. doi:10.1016/S1364-6613(98)01221-2 [摘要]
- Shadmehr R, Smith MA, Krakauer JW (2010). Error correction, sensory prediction, and adaptation in motor control. *Annual Review of Neuroscience* 33:89–108. doi:10.1146/annurev-neuro-060909-153135 [摘要]
- Franklin DW, Wolpert DM (2011). Computational mechanisms of sensorimotor control. *Neuron* 72(3):425–442. doi:10.1016/j.neuron.2011.10.006 [摘要]
- Miall RC, Christensen LOD, Cain O, Stanley J (2007). Disruption of state estimation in the human lateral cerebellum. *PLoS Biology* 5(11):e316. doi:10.1371/journal.pbio.0050316 [摘要]
- Miall RC, King D (2008). State estimation in the cerebellum. *Cerebellum* 7(4):572–576. doi:10.1007/s12311-008-0072-6 [摘要]
- Ebner TJ, Pasalar S (2008). Cerebellum predicts the future motor state. *Cerebellum* 7(4):583–588. doi:10.1007/s12311-008-0059-3 [摘要]
- Bastian AJ (2006). Learning to predict the future: the cerebellum adapts feedforward movement control. *Current Opinion in Neurobiology* 16(6):645–649. doi:10.1016/j.conb.2006.08.016 [摘要]
- Tseng YW, Diedrichsen J, Krakauer JW, Shadmehr R, Bastian AJ (2007). Sensory prediction errors drive cerebellum-dependent adaptation of reaching. *Journal of Neurophysiology* 98(1):54–62. doi:10.1152/jn.00266.2007 [摘要]
- Kurtzer I, Trautman P, Rasquinha RJ, Bhanpuri NH, Scott SH, Bastian AJ (2013). Cerebellar damage diminishes long-latency responses to multijoint perturbations. *Journal of Neurophysiology* 109(8):2228–2241. doi:10.1152/jn.00145.2012 [搜索；第三作者拼写在搜索结果中有 Rasquina/Rasquinha 两种，未核实]
- Hore J, Wild B, Diener HC (1991). Cerebellar dysmetria at the elbow, wrist, and fingers. *Journal of Neurophysiology* 65(3):563–571. doi:10.1152/jn.1991.65.3.563 [搜索]
- Flament D, Hore J (1986). Movement and electromyographic disorders associated with cerebellar dysmetria. *Journal of Neurophysiology* 55(6):1221–1233. doi:10.1152/jn.1986.55.6.1221 [摘要]
- Hore J, Flament D (1986). Evidence that a disordered servo-like mechanism contributes to tremor in movements during cerebellar dysfunction. *Journal of Neurophysiology* 56(1):123–136. doi:10.1152/jn.1986.56.1.123 [摘要]
- Vilis T, Hore J (1977). Effects of changes in mechanical state of limb on cerebellar intention tremor. *Journal of Neurophysiology* 40(5):1214–1224. doi:10.1152/jn.1977.40.5.1214 [摘要（仅书目）]
- Vilis T, Hore J (1980). Central neural mechanisms contributing to cerebellar tremor produced by limb perturbations. *Journal of Neurophysiology* 43(2):279–291. doi:10.1152/jn.1980.43.2.279 [摘要（仅书目）]
- Flament D (1987). 博士论文（Western University，猴冷却小脑核与意向性震颤）。https://ir.lib.uwo.ca/digitizedtheses/1594 [搜索；题目未核实]
- Becker MI, Person AL (2019). Cerebellar control of reach kinematics for endpoint precision. *Neuron* 103(2):335–348.e5. doi:10.1016/j.neuron.2019.05.007 [全文]
- Bhanpuri NH, Okamura AM, Bastian AJ (2014). Predicting and correcting ataxia using a model of cerebellar function. *Brain* 137(7):1931–1944. doi:10.1093/brain/awu115 [摘要]
- Bastian AJ, Martin TA, Keating JG, Thach WT (1996). Cerebellar ataxia: abnormal control of interaction torques across multiple joints. *Journal of Neurophysiology* 76(1):492–509. doi:10.1152/jn.1996.76.1.492 [搜索；DOI 记忆]
- Day BL, Thompson PD, Harding AE, Marsden CD (1998). Influence of vision on upper limb reaching movements in patients with cerebellar ataxia. *Brain* 121(2):357–372. doi:10.1093/brain/121.2.357 [搜索；DOI 记忆]
- Smith OJM (1957). Closer control of loops with dead time. *Chemical Engineering Progress* 53(5):217–219. [记忆，正文未直接引用，仅作术语来源]

**震颤**
- McAuley JH, Marsden CD (2000). Physiological and pathological tremors and rhythmic central motor control. *Brain* 123(8):1545–1567. doi:10.1093/brain/123.8.1545 [摘要]
- Lippold OCJ (1970). Oscillation in the stretch reflex arc and the origin of the rhythmical, 8–12 c/s component of physiological tremor. *Journal of Physiology* 206(2):359–382. doi:10.1113/jphysiol.1970.sp009018 [摘要]
- Elble RJ (2003). Characteristics of physiologic tremor in young and elderly adults. *Clinical Neurophysiology* 114(4):624–635. doi:10.1016/S1388-2457(03)00006-3 [摘要]
- Lakie M, Vernooij CA, Osborne TM, Reynolds RF (2012). The resonant component of human physiological hand tremor is altered by slow voluntary movements. *Journal of Physiology* 590(10):2471–2483. doi:10.1113/jphysiol.2011.226449 [摘要]
- Lakie M, Vernooij CA, Osler CJ, Stevenson AT, Scott JPR, Reynolds RF (2015). Increased gravitational force reveals the mechanical, resonant nature of physiological tremor. *Journal of Physiology* 593(19):4411–4422. doi:10.1113/JP270464 [摘要]
- Deuschl G, Bain P, Brin M (1998). Consensus statement of the Movement Disorder Society on Tremor. *Movement Disorders* 13(Suppl 3):2–23. doi:10.1002/mds.870131303 [摘要]
- Bhatia KP, Bain P, Bajaj N, Elble RJ, Hallett M, Louis ED, Raethjen J, Stamelou M, Testa CM, Deuschl G; Tremor Task Force of the MDS (2018). Consensus Statement on the classification of tremors. *Movement Disorders* 33(1):75–87. doi:10.1002/mds.27121 [摘要]
- Pan MK, Li YS, Wong SB, Ni CL, Wang YM, Liu WC, Lu LY, Lee JC, Cortes EP, Vonsattel JPG, Sun Q, Louis ED, Faust PL, Kuo SH (2020). Cerebellar oscillations driven by synaptic pruning deficits of cerebellar climbing fibers contribute to tremor pathophysiology. *Science Translational Medicine* 12(526):eaay1769. doi:10.1126/scitranslmed.aay1769 [摘要；期号记忆]
- Louis ED, Faust PL, Vonsattel JPG, et al. (2007). Neuropathological changes in essential tremor: 33 cases compared with 21 controls. *Brain* 130(12):3297–3307. doi:10.1093/brain/awm266 [摘要]
- Hidler JM, Rymer WZ (1999). A simulation study of reflex instability in spasticity: origins of clonus. *IEEE Transactions on Rehabilitation Engineering* 7(3):327–340. doi:10.1109/86.788469 [搜索]
- Hidler JM, Rymer WZ (2000). Limit cycle behavior in spasticity: analysis and evaluation. *IEEE Transactions on Biomedical Engineering* 47(12):1565–1575. doi:10.1109/10.887937 [摘要]
- Agarwal GC, Gottlieb GL (1977). Oscillation of the human ankle joint in response to applied sinusoidal torque on the foot. *Journal of Physiology* 268(1):151–176. doi:10.1113/jphysiol.1977.sp011852 [摘要]
- Pruszynski JA, Scott SH (2012). Optimal feedback control and the long-latency stretch response. *Experimental Brain Research* 218(3):341–359. doi:10.1007/s00221-012-3041-8 [搜索；DOI 记忆]

**脊髓回路**
- Hultborn H, Lindström S, Wigström H (1979). On the function of recurrent inhibition in the spinal cord. *Experimental Brain Research* 37(2):399–403. doi:10.1007/BF00237722 [摘要]
- Hultborn H, Pierrot-Deseilligny E (1979). Changes in recurrent inhibition during voluntary soleus contractions in man studied by an H-reflex technique. *Journal of Physiology* 297:229–251. doi:10.1113/jphysiol.1979.sp013037 [摘要]
- Maltenfort MG, Heckman CJ, Rymer WZ (1998). Decorrelating actions of Renshaw interneurons on the firing of spinal motoneurons within a motor nucleus: a simulation study. *Journal of Neurophysiology* 80(1):309–323. doi:10.1152/jn.1998.80.1.309 [摘要]
- Maltenfort MG, Druzinsky RE, Heckman CJ, Rymer WZ (1993). Lower boundaries of motoneuron desynchronization via Renshaw interneurons. *Advances in Neural Information Processing Systems 6 (NIPS 1993)*. https://papers.nips.cc/paper_files/paper/1993/hash/2823f4797102ce1a1aec05359cc16dd9-Abstract.html [搜索]
- Williams ER, Baker SN (2009). Renshaw cell recurrent inhibition improves physiological tremor by reducing corticomuscular coupling at 10 Hz. *Journal of Neuroscience* 29(20):6616–6624. doi:10.1523/JNEUROSCI.0272-09.2009 [搜索；DOI 记忆]
- Alvarez FJ, Fyffe REW (2007). The continuing case for the Renshaw cell. *Journal of Physiology* 584(1):31–45. doi:10.1113/jphysiol.2007.136200 [摘要]
- Enjin A, Perry S, Hilscher MM, et al. (2017). Developmental disruption of recurrent inhibitory feedback results in compensatory adaptation in the Renshaw cell–motor neuron circuit. *Journal of Neuroscience* 37(23):5634–5647. doi:10.1523/JNEUROSCI.0949-16.2017 [搜索；作者列表与 DOI 记忆]
- Crone C, Nielsen J (1994). Central control of disynaptic reciprocal inhibition in humans. *Acta Physiologica Scandinavica* 152(4):351–363. doi:10.1111/j.1748-1716.1994.tb09817.x [摘要]

**肌肉、姿势与阻抗**
- Partridge LD (1965). Modifications of neural output signals by muscles: a frequency response study. *Journal of Applied Physiology* 20(1):150–156. doi:10.1152/jappl.1965.20.1.150 [摘要（仅书目）]
- Mannard A, Stein RB (1973). Determination of the frequency response of isometric soleus muscle in the cat using random nerve stimulation. *Journal of Physiology* 229(2):275–296. doi:10.1113/jphysiol.1973.sp010138 [摘要；期号记忆]
- Bawa P, Stein RB (1976). Frequency response of human soleus muscle. *Journal of Neurophysiology* 39(4):788–793. doi:10.1152/jn.1976.39.4.788 [摘要]
- Baldissera F, Cavallari P, Cerri G (1998). Motoneuronal pre-compensation for the low-pass filter characteristics of muscle. A quantitative appraisal in cat muscle units. *Journal of Physiology* 511(2):611–627. doi:10.1111/j.1469-7793.1998.611bh.x [摘要]
- Zajac FE (1989). Muscle and tendon: properties, models, scaling, and application to biomechanics and motor control. *Critical Reviews in Biomedical Engineering* 17(4):359–411. [记忆；正文经 OpenSim 文档转引]
- OpenSim Documentation. First-Order Activation Dynamics. https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53090590/First-Order+Activation+Dynamics [搜索]
- Loram ID, Lakie M (2002). Direct measurement of human ankle stiffness during quiet standing: the intrinsic mechanical stiffness is insufficient for stability. *Journal of Physiology* 545(3):1041–1053. doi:10.1113/jphysiol.2002.025049 [搜索；DOI 记忆]
- Casadio M, Morasso PG, Sanguineti V (2005). Direct measurement of ankle stiffness during quiet standing: implications for control modelling and clinical application. *Gait & Posture* 21(4):410–424. doi:10.1016/j.gaitpost.2004.05.005 [搜索；作者、年份、卷页记忆]
- Loram ID, Maganaris CN, Lakie M (2005). Human postural sway results from frequent, ballistic bias impulses by soleus and gastrocnemius. *Journal of Physiology* 564(1):295–311. doi:10.1113/jphysiol.2004.076307 [摘要]
- Asai Y, Tasaka Y, Nomura K, Nomura T, Casadio M, Morasso P (2009). A model of postural control in quiet standing: robust compensation of delay-induced instability using intermittent activation of feedback control. *PLoS ONE* 4(7):e6169. doi:10.1371/journal.pone.0006169 [摘要]
- Gawthrop P, Loram I, Lakie M, Gollee H (2011). Intermittent control: a computational theory of human control. *Biological Cybernetics* 104(1–2):31–51. doi:10.1007/s00422-010-0416-4 [摘要]
- Peterka RJ (2002). Sensorimotor integration in human postural control. *Journal of Neurophysiology* 88(3):1097–1118. doi:10.1152/jn.2002.88.3.1097 [摘要]
- Hogan N (1984). Adaptive control of mechanical impedance by coactivation of antagonist muscles. *IEEE Transactions on Automatic Control* 29(8):681–690. doi:10.1109/TAC.1984.1103644 [记忆]
- Hogan N (1985). Impedance control: an approach to manipulation: Part I—Theory. *Journal of Dynamic Systems, Measurement, and Control* 107(1):1–7. doi:10.1115/1.3140702 [记忆]
- Burdet E, Osu R, Franklin DW, Milner TE, Kawato M (2001). The central nervous system stabilizes unstable dynamics by learning optimal impedance. *Nature* 414(6862):446–449. doi:10.1038/35106566 [摘要]
- Franklin DW, Burdet E, Tee KP, Osu R, Chew CM, Milner TE, Kawato M (2008). CNS learns stable, accurate, and efficient movements using a simple algorithm. *Journal of Neuroscience* 28(44):11165–11173. doi:10.1523/JNEUROSCI.3099-08.2008 [摘要]
- Selen LPJ, Franklin DW, Wolpert DM (2009). Impedance control reduces instability that arises from motor noise. *Journal of Neuroscience* 29(40):12606–12616. doi:10.1523/JNEUROSCI.2826-09.2009 [搜索；DOI 记忆]
- Harris CM, Wolpert DM (1998). Signal-dependent noise determines motor planning. *Nature* 394(6695):780–784. doi:10.1038/29528 [摘要]
- Todorov E, Jordan MI (2002). Optimal feedback control as a theory of motor coordination. *Nature Neuroscience* 5(11):1226–1235. doi:10.1038/nn963 [摘要]

**机器人与 RL**
- Hwangbo J, Lee J, Dosovitskiy A, Bellicoso D, Tsounis V, Koltun V, Hutter M (2019). Learning agile and dynamic motor skills for legged robots. *Science Robotics* 4(26):eaau5872. doi:10.1126/scirobotics.aau5872；arXiv:1901.08652 [摘要]
- Tan J, Zhang T, Coumans E, Iscen A, Bai Y, Hafner D, Bohez S, Vanhoucke V (2018). Sim-to-real: learning agile locomotion for quadruped robots. *Robotics: Science and Systems XIV*. doi:10.15607/RSS.2018.XIV.010；arXiv:1804.10332 [摘要]
- Katsikopoulos KV, Engelbrecht SE (2003). Markov decision processes with delays and asynchronous cost collection. *IEEE Transactions on Automatic Control* 48(4):568–574. doi:10.1109/TAC.2003.809799 [记忆]
- Ramstedt S, Bouteiller Y, Beltrame G, Pal C, Binas J (2020/2021). Reinforcement learning with random delays. arXiv:2010.02966；ICLR 2021 [摘要；arXiv 列 Ramstedt 为第一作者，ICLR 版作者顺序据记忆为 Bouteiller 在前，未核实]
- Ji G, Mun J, Kim H, Hwangbo J (2022). Concurrent training of a control policy and a state estimator for dynamic and robust legged locomotion. *IEEE Robotics and Automation Letters* 7(2):4630–4637. doi:10.1109/LRA.2022.3151396；arXiv:2202.05481 [摘要；卷页与 DOI 记忆]
- Long J, Wang Z, Li Q, Gao J, Cao L, Pang J (2024). Hybrid internal model: learning agile legged locomotion with simulated robot response. *ICLR 2024*. arXiv:2312.11460 [摘要]
- Martín-Martín R, Lee MA, Gardner R, Savarese S, Bohg J, Garg A (2019). Variable impedance control in end-effector space: an action space for reinforcement learning in contact-rich tasks. *IEEE/RSJ IROS 2019*. doi:10.1109/IROS40897.2019.8968201；arXiv:1906.08880 [摘要；DOI 记忆]
- Bogdanovic M, Khadiv M, Righetti L (2020). Learning variable impedance control for contact sensitive tasks. *IEEE Robotics and Automation Letters* 5(4):6129–6136. doi:10.1109/LRA.2020.3011379；arXiv:1907.07500 [摘要；卷页与 DOI 记忆]
- Spoljaric D, Yan Y, Lee D (2025). Variable stiffness for robust locomotion through reinforcement learning. *14th IFAC Symposium on Robotics (IFAC-PapersOnLine)*. doi:10.1016/j.ifacol.2025.10.201；arXiv:2502.09436 [摘要；DOI 来自搜索]
- Peng XB, van de Panne M (2017). Learning locomotion skills using DeepRL: does the choice of action space matter? *ACM SIGGRAPH/Eurographics Symposium on Computer Animation (SCA 2017)*. doi:10.1145/3099564.3099567；arXiv:1611.01055 [摘要；DOI 记忆]
- Wochner I, Schumacher P, Martius G, Büchler D, Schmitt S, Haeufle DFB (2022). Learning with muscles: benefits for data-efficiency and robustness in anthropomorphic tasks. *CoRL 2022, PMLR* 205:1178–1188. arXiv:2207.03952 [摘要]
- Schumacher P, Häufle D, Büchler D, Schmitt S, Martius G (2023). DEP-RL: embodied exploration for reinforcement learning in overactuated and musculoskeletal systems. *ICLR 2023*. arXiv:2206.00484 [摘要]
- Caggiano V, Wang H, Durandau G, Sartori M, Kumar V (2022). MyoSuite: a contact-rich simulation suite for musculoskeletal motor control. *L4DC 2022, PMLR* 168. arXiv:2205.13600 [摘要；页码未核实]
- Mysore S, Mabsout B, Mancuso R, Saenko K (2021). Regularizing action policies for smooth control with reinforcement learning (CAPS). *IEEE ICRA 2021*. arXiv:2012.06644 [记忆；经同目录上级笔记转引]
- LCP: Learning smooth humanoid locomotion through Lipschitz-constrained policies. arXiv:2410.11825 (2024) [作者与发表信息未核实；经同目录上级笔记转引]
- Eberhard O, Hollenstein J, Pinneri C, Martius G (2023). Pink noise is all you need: colored noise exploration in deep reinforcement learning. *ICLR 2023*. [记忆，URL 未核实；正文只在 Gaps 中提及]
