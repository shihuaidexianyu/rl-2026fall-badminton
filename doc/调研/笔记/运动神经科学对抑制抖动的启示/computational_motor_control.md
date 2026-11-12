# 计算运动控制理论：为什么生物运动平滑、没有多余动作、能精确停稳，以及如何转成人形机器人 RL 的奖励与训练设计

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../运动神经科学对抑制抖动的启示.md)。疾病与机器人只作机制类比；题录核实不等于内容或因果核实，翻转率不能单独确定频率与振荡来源。

> 写作日期：2026-11-04。面向 Booster T1 羽毛球步法训练（PPO，Isaac Lab，50 Hz，23 关节，右手持拍）。
>
> **核实标注：**
> - **[本次核实]**：本次检索时打开了原文、摘要页或出版方/索引页，核对了题目和关键结论。
> - **[记忆]**：内容来自已有知识，本次没有打开原文核对；书目信息（尤其卷期页码、DOI）要在建 BibTeX 前再核一遍。
> - **[推测]**：我自己的推断或提出的方案，没有文献直接支持。
>
> **当前问题回顾（来自任务说明，未在仓库复核）：** 确定性策略每个关节每步有 15–25% 的动作方向翻转（下文叫"抖振"，chattering：控制量在两个方向之间高频来回切换）；等待时左臂乱甩、原地踏步；加了动作二阶差分惩罚、"靠近目标且躯干速度 < 0.2 m/s"门控的静止惩罚、手臂姿态惩罚后，策略以约 0.45 m/s 的速度在击球时刻穿过目标点（绕开门控惩罚，也不用急刹）；LCP（Lipschitz 约束策略，对策略输出关于观测的梯度范数加惩罚）让到位和停稳都变慢；到位成功判定只看位置，不看是否就绪。

---

## 问题 1：最小 jerk、最小力矩变化、信号相关噪声下的最小方差——哪个最能解释平滑？在训练中注入与控制量大小相关的噪声能否得到更平滑的策略？

### Takeaway
三种理论都能复现钟形速度曲线，但只有"信号相关噪声（SDN）下最小化终点方差"给出了**为什么要平滑**的机理：大而急的指令会放大噪声、破坏任务精度，所以平滑是完成任务的手段，而不是单独的目标；后来的逆最优控制研究支持"精度/噪声项 + 能量项"的复合代价，没有哪一个单一代价完全胜出（有争议）。在 RL 里已有工作在肌骨模型中注入 SDN 并复现了 Fitts 定律等人类特征；**我没找到在足式/人形机器人 RL 中为了平滑而注入 SDN 的工作**，这是一个值得试的推测性方向。

### Cited Findings
- **术语：jerk** 是位置的三阶导数（加加速度）。Flash & Hogan（1985）的最小 jerk 模型让手的轨迹最小化 jerk 平方的时间积分，预测平面点到点伸手的直线路径和钟形速度曲线；它是纯运动学模型，不涉及手臂动力学。[记忆] — [Flash & Hogan 1985, J Neurosci](https://doi.org/10.1523/JNEUROSCI.05-07-01688.1985)
- **最小力矩变化（minimum torque-change）** 模型最小化关节力矩变化率平方的积分，依赖手臂动力学，能预测某些工作区内略弯曲的手路径，在这些条件下比最小 jerk 更贴近数据。[记忆] — [Uno, Kawato & Suzuki 1989, Biol Cybern](https://doi.org/10.1007/BF00204593)
- **信号相关噪声（signal-dependent noise, SDN）**：运动噪声的标准差与指令大小成正比。Harris & Wolpert（1998）假设在给定运动时长下最小化终点位置方差，就同时得到钟形速度曲线、Fitts 定律（速度-精度折衷）、2/3 幂律和眼跳主序列；平滑是因为急促的大指令会放大噪声、降低终点精度。[记忆] — [Harris & Wolpert 1998, Nature](https://doi.org/10.1038/29528)
- Todorov 的综述认为，jerk 之类的平滑代价缺少原理上的理由；以噪声和努力为基础的最优性原则（含最优反馈控制）解释的现象更多。[记忆] — [Todorov 2004, Nat Neurosci](https://doi.org/10.1038/nn1309)
- 用逆最优控制拟合手臂指向数据，最佳解释是**复合代价**（机械能/绝对功 + 关节角 jerk），而不是任何单一代价。[记忆] — [Berret et al. 2011, PLoS Comput Biol](https://doi.org/10.1371/journal.pcbi.1002183)
- 双手力任务中，协调方式同时由"减少努力"和"减少变异"决定，两者可以被实验分开。[记忆] — [O'Sullivan, Burdet & Diedrichsen 2009, PLoS Comput Biol](https://doi.org/10.1371/journal.pcbi.1000345)
- **RL + SDN 的直接证据：** Fischer 等（2021）在 MuJoCo 中用深度 RL（软演员-评论家 SAC）控制 7 个自由度的人上肢骨骼模型，奖励只鼓励尽快到达随机目标，同时加入信号相关噪声和常数噪声（参数取自 van Beers 等）；学到的运动复现了 Fitts 定律和 2/3 幂律。因为奖励只有到达时间，梯度信息少，他们用了自适应课程。[本次核实] — [Fischer et al. 2021, Sci Rep（PMC 全文）](https://pmc.ncbi.nlm.nih.gov/articles/PMC8280157/)；[PDF](https://epub.uni-bayreuth.de/5873/1/s41598-021-93760-1.pdf)
- Charaja 等在肌骨手臂模型上用 RL 系统地改变任务要求、执行噪声和最优性原则；噪声假设加上最小化运动时间，复现了点到点运动的若干典型特征。[本次核实摘要层面] — [arXiv 2402.13949](https://arxiv.org/html/2402.13949v2)
- 检索结果没有直接报告"注入 SDN 后 jerk 下降"这一量化结论（Fischer 等报告的是 Fitts 定律和 2/3 幂律）。[本次核实] — 同上两篇
- **与"噪声结构影响平滑"有关的机器人 RL 工作：** gSDE（广义状态相关探索）把探索噪声做成状态的函数、并定期重采样，噪声重采样间隔可以在性能和平滑之间折衷，使直接在真实机器人（弹性腱驱动臂、四足、遥控车）上训练成为可能。[本次核实] — [Raffin, Kober & Stulp, CoRL 2021 / PMLR 164（arXiv 2005.05719）](https://arxiv.org/abs/2005.05719)
- CAPS（动作策略平滑正则）加两项损失：时间平滑（相邻步动作接近）和空间平滑（相近状态映射到相近动作）；四旋翼上功耗降低 80% 以上、平滑度提升 90% 以上。[本次核实] — [Mysore et al., ICRA 2021（arXiv 2012.06644）](https://arxiv.org/abs/2012.06644v2)；[项目页](https://ai.bu.edu/caps/index.html)
- RL 学到的连续控制策略常常接近 bang-bang（只取上下限两个值）；用伯努利（bang-bang）策略在标准连续控制基准上就能得到有竞争力的结果。[记忆] — [Seyde et al., NeurIPS 2021（arXiv 2111.02552）](https://arxiv.org/abs/2111.02552)

### Inferences
- **哪个解释最好：** 已确立的是"人类点到点运动平滑、速度钟形"这一现象；有争议的是它由哪个代价产生。机理上最站得住的是"SDN 下的精度 + 努力/能量"，最小 jerk 是好的**描述**，但不是机理。对我们最有用的结论是：**在生物模型里，平滑不是单独优化的目标，而是因为不平滑会损害任务结果（精度）或耗费能量。**
- **为什么我们的二阶差分惩罚会被"交易掉"：** 动作二阶差分惩罚本质上是作用在动作上的最小 jerk 型运动学代价，与任务结果脱钩。策略可以同时降低这项惩罚和就绪程度（以 0.45 m/s 穿过目标），因为就绪本身没被要求。SDN 的思路正好相反：让抖振**直接损害就绪精度**，于是平滑和就绪站在同一边，而不是互相竞争。[推测]
- **为什么会出现 bang-bang 式抖振：** 经典最优控制结论是，如果代价里没有控制量大小项、而控制量有上下限，最优解往往是 bang-bang（时间最优问题）；只要加上二次努力代价（上面任何一种生物理论都含这一项），最优控制就变成连续的。所以首选是对**实际施加的关节力矩**（或机械功率）加始终生效的二次代价，而不是只对动作差分加惩罚。[推测，基于标准最优控制理论]
- **方案 1A（推测，只在训练中，不违反端到端约束）：执行器层面的信号相关噪声。** 在仿真里对施加力矩乘以噪声：`τ_applied = τ_cmd · (1 + k·ε)`，ε ~ N(0,1)，每步或每几步重采样；或者让 PD 目标的噪声与 `|a_t − a_{t−1}|` 成正比（"变化率相关噪声"，专门惩罚抖振）。同时保留一个小的常数噪声（Fischer 等两种都用了）。前提是奖励必须度量击球时刻的就绪结果（位置误差、躯干速度、姿态），否则噪声带来的变异不会反映到回报里。系数 k 要标定到"抖振产生的姿态变异和就绪容差同一量级"。部署时用确定性策略、不加噪声，模型仍是 obs→action 的网络。
- **方案 1B（推测）：用相关/低频探索噪声代替 PPO 每步独立的高斯噪声。** 50 Hz 下每步独立的探索噪声本身就是抖动源；gSDE 的结果说明噪声的时间结构会影响学到的策略平滑度。这只改训练，不影响部署。
- **方案 1C（推测）：** 用力矩变化率惩罚 `Σ(τ_t − τ_{t−1})²`（最小力矩变化模型的离散版）代替动作二阶差分。对 PD 位置控制来说，动作翻转主要通过力矩尖峰造成伤害，直接惩罚力矩变化更贴近物理代价。

### Gaps
- 没有找到在足式或人形机器人 RL 中为了平滑注入 SDN 的论文；也没有找到 SDN 与 PPO 结合时对训练稳定性影响的报告。
- Fischer 等和 Charaja 等是否报告了 jerk 或动作频谱等平滑度指标，检索结果中看不到，需要读全文。
- Seyde 等（2021）关于 bang-bang 的结论来自记忆，需核对原文的具体实验和条件。

---

## 问题 2：最优反馈控制与最小干预原则、无控流形——怎样转成奖励设计？它能否解释为什么门控的"静止惩罚"是错的？

### Takeaway
最优反馈控制（OFC）的核心是：代价只包括"任务相关变量在关键时刻的误差"和"始终生效的努力"，**不对运动本身计费**；只纠正会妨碍任务的偏差，与任务无关的变异放任不管（最小干预原则）。OFC 还表明"要不要停下来"必须明确写进代价：不要求停止的任务（拦截）和要求停止的任务，最优策略不同，而且稳定性与精度之间存在折衷。我们观察到的"以 0.45 m/s 穿过目标"正是"代价里没要求停止"时的最优解，门控在策略自身可控变量上的惩罚又给了它绕开的理由。

### Cited Findings
- **术语：最优反馈控制（optimal feedback control, OFC）**：把运动看作随机最优控制问题，控制器根据当前状态估计实时计算指令，而不是先规划轨迹再跟踪。Todorov & Jordan（2002）提出**最小干预原则**：只纠正妨碍任务目标的偏差；该理论预测与任务有关的结构化变异（任务无关方向变异大、任务相关方向变异小）、目标导向的纠正，以及协同（synergy）的出现。[记忆] — [Todorov & Jordan 2002, Nat Neurosci](https://doi.org/10.1038/nn963)
- **术语：无控流形（uncontrolled manifold, UCM）**：在关节构型空间中，不改变任务变量的那些方向构成的集合。Scholz & Schöner（1999）在坐站转换中把关节构型的变异分解为 UCM 内（不影响任务变量，如质心位置）和与之正交的部分，发现变异主要落在 UCM 内，说明神经系统只稳定任务变量。[记忆] — [Scholz & Schöner 1999, Exp Brain Res](https://doi.org/10.1007/s002210050738)
- Scott（2004）综述把 OFC 作为随意运动控制的框架，认为运动皮层是反馈控制器的一部分。[记忆] — [Scott 2004, Nat Rev Neurosci](https://doi.org/10.1038/nrn1427)
- Diedrichsen、Shadmehr & Ivry（2010）综述：OFC 的代价由任务误差和努力组成，这解释了为什么任务无关的偏差不被纠正；他们也讨论了 OFC 的局限（代价函数如何习得、习惯性成分等）。[记忆] — [Diedrichsen, Shadmehr & Ivry 2010, Trends Cogn Sci](https://doi.org/10.1016/j.tics.2009.11.004)
- Liu & Todorov（2007）：灵活的感觉运动策略来自对**复合代价**优化得到的控制律；末段目标扰动只被部分纠正，原因除了时间不够，还有此前未知的**稳定性-精度折衷**；模型预测降低稳定性要求会提高精度，他们用阻抗可编程的机器人目标做三维避障和拦截任务证实了这一点。[本次核实，摘要层面] — [Liu & Todorov 2007, J Neurosci（作者主页 PDF）](https://www.cs.washington.edu/homes/todorov/courses/amath533/LiuTodorov07.pdf)
- Todorov & Jordan（2002）的伸手任务代价里，除终点位置误差外还包括终点速度（以及力）项，即"停在目标上"是代价的一部分。[记忆，需核对原文的具体代价形式] — [Todorov & Jordan 2002](https://doi.org/10.1038/nn963)
- **机器人中的最小干预控制：** Calinon、Bruno & Caldwell（ICRA 2014）用示教数据估计运动过程中各方向的变异，变异大（任务相关性低）的方向降低跟踪增益，再用线性二次调节器（LQR）构成最小干预控制器，用于 7 自由度 Barrett WAM。[本次核实，摘要层面] — [Calinon et al. ICRA 2014 PDF](https://calinon.ch/papers/Calinon-ICRA2014.pdf)；教程见 [Calinon 2016, Intell Serv Robot](https://doi.org/10.1007/s11370-015-0187-9)
- **对照：legged_gym 的 stand_still 项。** Rudin 等的 legged_gym 中有"命令为零时惩罚关节偏离默认姿态"的项，门控条件是外部给定的速度命令范数是否小于阈值。[记忆，基于代码] — [legged_gym 代码库](https://github.com/leggedrobotics/legged_gym)；论文 [Rudin et al., CoRL 2021 / PMLR 164（arXiv 2109.11978）](https://arxiv.org/abs/2109.11978)
- **奖励塑形理论：** 只有"势函数差"形式的塑形奖励 `F = γΦ(s') − Φ(s)` 能保证不改变最优策略；其他形式的附加奖励可能改变最优策略。[记忆；链接为记忆中的课程阅读材料地址，未核实可访问] — [Ng, Harada & Russell 1999, ICML](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)

### Inferences
- **门控静止惩罚为什么会被利用：** （1）它对运动本身计费，而不是对努力计费，违背 OFC 的代价结构；（2）门控条件（躯干速度 < 0.2 m/s 且靠近目标）由策略自己控制，于是代价曲面在门控边界上出现断崖，"保持比 0.2 m/s 快"就能整段避开惩罚。legged_gym 的 stand_still 能用，是因为它门控在**外生变量**（命令）上，策略改变不了。规则：**优先用外生命令定义任务阶段；状态门控并非一律错误，但必须检查是否可绕过代价**（例如离击球的剩余时间、外部命令），不要放在策略自身的速度或位置上。[推测]
- 按 Ng 等（1999），这种门控惩罚不是势函数塑形，会改变最优策略；所以"以 0.45 m/s 穿过"不是 bug，而是在当前奖励下合理的最优解。[推测，基于该定理]
- **"穿过目标"恰好是 OFC 对拦截任务的预测：** 如果代价不含击球时刻的速度项，最优解就不会刹车（刹车耗努力，又损失精度，这正是 Liu & Todorov 的稳定性-精度折衷）。真实羽毛球击球常常是在移动或弓步中完成的，所以先要想清楚任务要的是"拦截式"还是"停稳就绪式"；如果要停稳，就必须把**击球时刻的躯干速度和就绪姿态写进代价和成功判定**，而不是用门控惩罚间接逼。[推测]
- **最小干预式奖励（推测）：** 定义任务变量 `y = f(s)`：击球点相对拍面可达区的误差、支撑面内的质心、躯干朝向、两脚站距、击球时刻的躯干水平速度等。奖励 = −Σ 在关键时刻（或关键窗口内）的 `‖y − y*‖²_W` − Σ 始终生效的努力（所有关节的 `τ²` 或 `|τ·q̇|`）。**不惩罚左臂的姿态本身**：左臂关节角对击球来说大部分落在 UCM 内，但它的运动要耗能，努力项会自然压住乱甩；左臂对全身角动量和平衡的影响才是任务相关的，可以通过质心/角动量项间接约束。
- **LCP 为什么让到位和停稳变慢：** LCP 惩罚 `‖∂a/∂o‖`，相当于在所有方向上均匀压低反馈增益，包括任务相关方向；最小干预原则恰恰要求任务相关方向高增益、无关方向低增益。这与观测到的"到位和停稳都变慢"一致。可试的变体：只对任务无关的观测维度（例如左臂关节速度、噪声大的特征）或只对左臂的动作输出计梯度惩罚。[推测]
- OFC 的最优控制器是时变的，还依赖状态估计（内部状态）；我们的策略每步无状态，时变增益只能靠观测特征提供，例如"距击球的剩余时间"——这属于允许的观测特征，不与端到端约束冲突。[推测]

### Gaps
- 没有找到把"最小干预原则"直接写成 RL 奖励（只惩罚任务相关误差 + 努力）并与"惩罚所有运动"做对照实验的机器人 RL 论文；Calinon 等的工作基于示教和 LQR，不是 RL。
- Todorov & Jordan（2002）伸手任务的具体代价项（是否含终点速度和力）来自记忆，需核对。
- 各向异性 Lipschitz 惩罚没有文献支持，完全是推测。

---

## 问题 3：努力/代谢代价是天然的正则项吗？人如何选择运动速度、何时停下？怎样映射到 RL 的能耗/力矩惩罚和"时间代价"（折扣）？

### Takeaway
人类研究给出一致的图景：运动速度（"活力"，vigor）由"按时间折扣的奖励"与"努力（≈代谢能量）"的权衡决定；人不会无限慢（时间有代价），也不会无限快（努力有代价）；停下来不需要"静止代价"，因为没有回报的运动只耗能。RL 中能量最小化已被证明能让四足机器人涌现自然步态。对我们的直接含义：只在击球时刻评分就绪，就没有任何理由早到；要让"早到并站稳"成为最优，就要让就绪在击球前的每一步都有回报，并让努力代价始终生效。

### Cited Findings
- **术语：活力（vigor）**：运动的速度/强度。Shadmehr、Huang & Ahmed（2016）提出决策和运动共享同一个效用：每个动作的效用 = 奖励 + 努力，二者都随时间按双曲函数折扣；他们认为努力可以用动作消耗的代谢能量客观度量，并指出伸手和走路一样，存在一个使能量代价最小的运动速度；分析覆盖走路、伸手、飞行和等长发力的数据。[本次核实题目与摘要要点；卷期页码与 DOI 为记忆] — [Shadmehr, Huang & Ahmed 2016, Curr Biol](https://doi.org/10.1016/j.cub.2016.05.065)；[PMC 版本](https://pmc.ncbi.nlm.nih.gov/articles/PMC7912535)
- 眼跳时长可以用奖励的时间折扣（"时间代价"）解释，活力随奖励价值变化。[记忆] — [Shadmehr et al. 2010, J Neurosci](https://doi.org/10.1523/JNEUROSCI.1343-10.2010)
- 在努力代价之外加入"时间的价值"项，才能解释运动时长的选择。[记忆] — [Berret & Jean 2016, J Neurosci](https://doi.org/10.1523/JNEUROSCI.1921-15.2016)
- 学习新的伸手动力学时，代谢代价在学习过程中下降，说明运动学习会持续压低能耗。[记忆] — [Huang, Kram & Ahmed 2012, J Neurosci](https://doi.org/10.1523/JNEUROSCI.4003-11.2012)
- 用外骨骼改变能量代价曲面后，人会在几分钟内把步频调整到新的能量最优点，说明能量是被持续在线优化的。[记忆] — [Selinger et al. 2015, Curr Biol](https://doi.org/10.1016/j.cub.2015.08.016)
- 最小双足模型上最小化做功，在低速时得到走、高速时得到跑。[记忆] — [Srinivasan & Ruina 2006, Nature](https://doi.org/10.1038/nature04113)
- 正常走路时的摆臂几乎不费力，反而降低总代谢；把手臂绑住或反向摆臂会增加代谢（据记忆约 +12% 和 +26%，未核实数值）。[记忆] — [Collins, Adamczyk & Kuo 2009, Proc R Soc B](https://doi.org/10.1098/rspb.2009.0664)
- **RL 中的能量最小化：** Fu 等（CoRL 2021）让四足机器人通过最小化机械能来学习运动，在真实机器人上涌现出不同速度下的自然步态；平整地面上的步态结构化、类似马和羊，粗糙地面上则是非结构化步态。（方法细节"PPO + RaiSim + A1 + RMA"来自二手摘要。）[本次核实摘要] — [Fu, Kumar, Malik & Pathak 2021（arXiv 2111.01674）](https://arxiv.org/pdf/2111.01674)
- Hwangbo 等（2019）在仿真中训练神经网络策略并迁移到 ANYmal，能精确且节能地跟踪速度命令。[本次核实摘要] — [Hwangbo et al. 2019, Sci Robot（arXiv 1901.08652）](https://arxiv.org/abs/1901.08652v1)；论文中对代价项使用"课程系数"（训练初期把力矩、关节速度等代价权重压低，随后逐渐增大）[记忆，本次检索未能确认，需查原文方法部分]

### Inferences
- **"停下来"是能量最优的副产品，而不是单独的目标：** 任务达成后，剩下的每一点运动都只耗能、不带来回报。在 RL 里，一个**始终生效、平滑**的努力项（`Σ τ²·Δt` 或机械功率 `Σ|τ·q̇|`）会让"站着不动"成为任务达成后最便宜的状态，不需要任何门控。[推测，基于以上文献]
- **"时间代价"对应到我们的奖励结构：** 人类选择的时长使"省下的努力"与"折扣后少得的奖励"边际相等。如果我们的就绪只在击球时刻打分，早到不增加回报，而站着等待还要付出支撑重力的力矩代价，最优解就是"恰好赶到"甚至"穿过"。要让早到成为最优，可以：（a）击球前的窗口内每步给"就绪驻留奖励"（正奖励，鼓励进入状态，与门控惩罚的激励方向相反）；（b）把"就绪提前量" `t_hit − t_ready` 写进成功判定或奖励。[推测]
- **折扣的量级：** 50 Hz、γ = 0.99 时有效视野约 100 步 ≈ 2 s；1 s 之后的奖励折扣约 `0.99^50 ≈ 0.61`。所以"提前到位"的价值会被折扣明显削弱，就绪驻留奖励的权重要据此标定。[推测，简单计算]
- **先学任务、再收紧正则：** 运动学习中能耗是在掌握任务后才继续下降的（Huang 等 2012）；Hwangbo 等（记忆）对代价权重用了课程。对应方案：先用较弱的努力/平滑项学会"到位并就绪"，再逐步加大努力项，同时**把就绪作为固定不变的成功/终止判据**，防止策略把就绪交易掉。[推测]
- **左臂不该一刀切地禁止运动：** 移动中的摆臂可能是能量上有利的（Collins 等），所以惩罚手臂姿态会误伤有用动作；用努力代价，可以让策略在移动中保留有用的摆臂、在等待时自动静止。[推测]
- PD 位置控制下，"保持姿态"也要付出抗重力的力矩，能量最省的姿态不一定是想要的就绪姿态；就绪姿态应在就绪判定里明确规定，而不是指望能量项自己选出来。[推测]

### Gaps
- Hwangbo 等（2019）课程系数的具体形式和数值，本次没有核实。
- 没有找到在人形机器人"移动到位后等待"这类任务中比较"始终生效的能量项"与"门控静止项"的对照实验。
- Collins 等（2009）的百分比数值需核对。

---

## 问题 4：安静站立与间歇控制——人怎样站稳？它和策略抖振是什么关系？能否通过奖励学出"超出容差才动作"，而不是手写？

### Takeaway
人安静站立时，踝关节的固有刚度不足以单独维持平衡，神经系统用间歇的、小幅的、类似"抛-接"的弹道式纠正来控制，在平衡点附近容忍一定的晃动（相当于死区）。这与我们的抖振**正好相反**：人是"长时间不改指令 + 偶尔一次纠正"，我们的策略是"每步都在反向切换"。2024 年两项工作表明，用强化学习（含延迟和噪声）可以让间歇控制**从奖励中涌现**，关键条件是对"主动施加控制"本身计费、容忍小偏差、存在噪声和反馈延迟；仅靠能量项作用有限。

### Cited Findings
- **术语：间歇控制（intermittent control）**：控制器大部分时间开环（不更新或只按预测输出），只在误差越过阈值等事件发生时才进行一次纠正。Loram & Lakie（2002a）让人用踝关节平衡一个质量和惯量与人体相当的大倒立摆，发现踝力矩分为固有机械部分和神经控制部分，神经部分以间歇的、小幅的、类似弹道的"抛-接"动作实现位置控制。[本次核实题目与摘要] — [Loram & Lakie 2002, J Physiol 540（PMC 全文）](https://pmc.ncbi.nlm.nih.gov/articles/PMC2290269)
- 直接测量安静站立时的踝关节刚度，固有机械刚度低于重力造成的"倾倒刚度"（据记忆约为其 90%），单靠固有刚度不能稳定。[记忆] — [Loram & Lakie 2002, J Physiol 545](https://doi.org/10.1113/jphysiol.2002.025049)
- Gawthrop、Loram、Lakie & Gollee（2011）提出间歇控制作为人类控制的计算理论：开环预测段被事件触发的重置打断。[记忆] — [Gawthrop et al. 2011, Biol Cybern](https://doi.org/10.1007/s00422-010-0416-4)
- 他们后来比较了两种间歇控制结构：都由开环控制段和"穿越切换面时触发的切换事件"组成，差别在开环控制信号的生成方式；并主张人类控制的一般理论应同时包含连续过程和带离散切换的间歇过程。[本次核实摘要] — [Gawthrop, Loram, Gollee & Lakie 2014, Biol Cybern（题："Intermittent control models of human standing: similarities and differences"）](https://doi.org/10.1007/s00422-014-0587-5)（DOI 为记忆）
- Asai 等（2009）的模型在相平面上某个区域关闭主动反馈，借助鞍点的稳定流形让身体自己"滑"回平衡附近；在反馈延迟下比连续控制更稳健，并能复现晃动的幂律频谱。[记忆] — [Asai et al. 2009, PLoS ONE](https://doi.org/10.1371/journal.pone.0006169)
- Bottaro 等（2005）提出安静站立晃动可能是间歇稳定过程的"残余抖振"；批评某些模型依赖不现实的假设（固定的固有肌肉刚度，或会产生不现实的抖动的背景噪声），提出比渐近稳定更弱的稳定概念，并指出滑模控制理论可作为构建间歇稳定模型的框架。[本次核实摘要] — [Bottaro, Casadio, Morasso & Sanguineti 2005, Hum Mov Sci](https://doi.org/10.1016/j.humov.2005.07.006)
- 延迟倒立摆与"漂移-再纠正"式的平衡控制。[记忆] — [Milton et al. 2009, Chaos](https://doi.org/10.1063/1.3141429)
- **RL 中涌现间歇控制（关键证据）：** Takazawa 等（2024）把带延迟 PD 反馈的单倒立摆离散成有限马尔可夫决策过程，动作是 441 组 (P, D) 增益，用值迭代求解，延迟 Δ = 0.2 s，γ = 0.99，过程噪声 σ = 0.2。结果：
  - 只有"状态误差 + 主动力矩努力 + 跌倒惩罚"（类 LQR 代价）时，只出现很窄的"关闭区"，间歇性不足；
  - 额外对 P 和 D 增益分别加惩罚（w_P = 0.001，w_D = 0.05），才得到与间歇控制模型相符的策略：沿鞍点稳定流形有关闭区、蝴蝶形轨迹，低频功率谱呈幂律（β ≈ 1.32，类 LQR 情况 β ≈ 0.06）；
  - 把努力权重 R 加倍"作用有限"；作者强调需要"对 P 和 D 增益分别做平衡的惩罚"，不能用功率惩罚代替；
  - 噪声增大（σ = 0.4）有助于间歇性；无延迟（Δ = 0）时间歇的小增益策略不出现；
  - 作者自述参数搜索有限，结论需要更多验证。
  [本次核实全文前 10 万字符] — [Takazawa et al. 2024, Biol Cybern 118:229–248](https://doi.org/10.1007/s00422-024-00993-0)；[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11289178/)
- Zhao、Hodossy、Jing、Todoh & Farina（2024）用延迟 RL 平衡单节倒立摆，得到的最优控制器是间歇的而非连续的，且该策略是从奖励学习中涌现、没有预先设定。[本次核实摘要，全文未读] — [Zhao et al. 2024, Med Eng Phys（题："Delayed reinforcement learning converges to intermittent control for human quiet stance"）](https://doi.org/10.1016/j.medengphy.2024.104197)
- 更早的会议论文（Marini、Hughes、Morasso & Masia，EMBC 2016）报告：RL 学到的反馈控制器在摆接近稳定平衡/稳定流形时间歇关闭。[本次核实，仅搜索摘要；题目未核实]
- **RL 中"学会何时行动"的框架：** Lazy-MDP 增加一个"偷懒"动作，把控制交给默认策略，并惩罚非偷懒动作，使智能体只在关键状态行动；在 Atari 上以随机默认策略也能接近 DQN，且只在一部分状态接管。[本次核实摘要] — [Jacq, Ferret, Pietquin & Geist, AAMAS 2022（arXiv 2203.08542）](https://arxiv.org/abs/2203.08542v1)
- 事件触发控制的深度 RL（同时学控制策略和"何时通信/更新"）。[记忆] — [Baumann, Zhu, Martius & Trimpe, CDC 2018（arXiv 1809.05152）](https://arxiv.org/abs/1809.05152)
- 让策略同时输出动作和重复次数：FiGAR [记忆] — [Sharma, Lakshminarayanan & Ravindran, ICLR 2017（arXiv 1702.06054）](https://arxiv.org/abs/1702.06054)；TempoRL [记忆] — [Biedenkapp et al., ICML 2021（arXiv 2106.05262）](https://arxiv.org/abs/2106.05262)

### Inferences
- **人类晃动与我们的抖振是两回事：** 人：在容差内漂移（不改指令）+ 少量、较大、平滑的弹道式纠正；机器人：每一步都在切换方向，从不"关闭"。抖振是间歇控制的反面。Bottaro 等的"残余抖振"指的是低频、受容忍的晃动，不能拿来为高频动作翻转辩护。[推测]
- **Takazawa 等给出的涌现条件，翻译到我们的奖励里（均为推测）：**
  1. **对"行动"本身计费，用 L1 而不是 L2：** Takazawa 中起关键作用的是对反馈增益（即"开启控制"）的惩罚，单靠能量项不够。可类比为对 `|a_t − a_{t−1}|` 加 **L1** 惩罚。L1 在 0 处不可导、会鼓励"恰好不变"（分段常值，类似信号处理里的全变差正则）；L2 只会让变化变小但不为零，正好留下小幅抖振。PPO 用的是回报而不是这一项的梯度，不可导没问题。
  2. **平底（死区）任务代价：** 就绪误差在容差内（例如位置误差 < 几厘米、躯干速度小）时任务代价为零，策略在容差内就没有纠正的动机；再配合努力代价，"保持"就是容差内的最优动作。这正是"超出容差才动作"的奖励版本，部署时不需要任何手写判断。
  3. **噪声和延迟：** Takazawa 发现无延迟时间歇策略不出现，噪声有助于间歇。仿真里做执行器延迟和噪声随机化，可能有助于学到"少而准"的纠正（也和问题 1 的 SDN 方案呼应）。
- **"保持"动作对无状态 MLP 是可表示的：** 观测里已有上一步动作，网络输出 `a_t = a_{t−1}` 就是"关闭"，不需要内部状态。[推测]
- **与端到端约束的冲突（需标注）：**
  - Lazy-MDP 的"默认策略"如果是手写的（如"保持上一步动作"），再加一个由网络输出的门控标量，部署模型里就含有手写规则 → **与提交规则冲突**，除非把门控和默认动作都实现为网络的一部分（例如 `a_t = g·a_new + (1−g)·a_{t−1}`，g 由网络输出）。这种"门控残差"结构是否算手写逻辑，需要用户判断；更稳妥的是只用奖励（L1 动作变化 + 平底代价），部署仍是普通 MLP。
  - FiGAR/TempoRL 需要运行时按网络输出的重复次数保持动作，即部署时需要一个有状态的执行器 → **与"每步无状态、无手写决策"冲突**。
  - 部署端的低通滤波器也需要内部状态，同样冲突；只能在训练中作为对照实验。

### Gaps
- Zhao 等（2024）的奖励设计、延迟处理和与连续控制的定量对比，本次只看到摘要。
- Takazawa 等用的是离散 MDP 和值迭代，不是神经网络；结论能否推广到高维人形机器人 + PPO 没有证据。
- 没有找到在人形或足式机器人上通过奖励学出间歇控制的论文。
- Marini 等（2016）的题目和细节未核实。

---

## 问题 5：肌肉协同/运动基元与 Bernstein 的自由度问题——降低有效维度能否抑制无关关节的独立抖动？RL 中有哪些对应做法？

### Takeaway
神经科学的证据显示，大量肌肉活动可以由少数协同（固定比例的肌肉组合）的时变组合解释，姿态反应也由少数协同完成；但这些协同是神经编码的还是任务和生物力学约束的副产品，**仍有争议**。工程上不必等这个争议解决：RL 中已有用协同动作表示（SAR）、潜空间相关探索（Lattice）提升高维控制的工作。对我们来说，最直接的应用是减少左臂这类与任务无关的关节上的独立噪声源。

### Cited Findings
- **术语：Bernstein 自由度问题**：身体的自由度远多于任务所需，神经系统如何在冗余中选择一种运动。[记忆] — [Bernstein 1967, The Co-ordination and Regulation of Movements, Pergamon](https://archive.org/details/coordinationregu0000bern)（链接为记忆，未核实）
- **术语：肌肉协同（muscle synergy）**：以固定比例共同激活的一组肌肉。d'Avella、Saltiel & Bizzi（2003）发现蛙踢腿时的肌电可以由少数（据记忆为 3 个）时变协同的组合解释。[记忆] — [d'Avella, Saltiel & Bizzi 2003, Nat Neurosci](https://doi.org/10.1038/nn1010)
- Ting & McKay（2007）：猫和人对扰动的姿态反应可以用少数肌肉协同解释，协同对应任务层面的生物力学功能（如质心处的力方向）。[记忆] — [Ting & McKay 2007, Curr Opin Neurobiol](https://doi.org/10.1016/j.conb.2008.01.002)
- 模块组合运动的综述。[记忆] — [Bizzi et al. 2008, Brain Res Rev](https://doi.org/10.1016/j.brainresrev.2007.08.004)
- **争议：** 协同可能反映任务约束和生物力学，而不是神经层面的模块。[记忆] — [Tresch & Jarc 2009, Curr Opin Neurobiol](https://doi.org/10.1016/j.conb.2009.09.002)；[Kutch & Valero-Cuevas 2012, PLoS Comput Biol](https://doi.org/10.1371/journal.pcbi.1002434)
- OFC 本身就能预测协同的出现（作为最优控制律的结构，而不是硬编码模块）。[记忆] — [Todorov & Jordan 2002](https://doi.org/10.1038/nn963)
- **RL 中的协同动作表示：** SAR（RSS 2023）先在简单任务上收集肌肉激活数据，提取低维协同表示，再用于更难的任务；腿部模型先学单步，再用其肌肉数据构建表示，实现多地形稳健行走，基线大多失败；100 个物体的随机重定向任务中，SAR 成功率超过 70%，基线低于 20%；也在机器人操作任务集和全身人形行走任务上有提升。[本次核实摘要] — [Berg, Caggiano & Kumar 2023（arXiv 2307.03716）](https://arxiv.org/abs/2307.03716)
- **潜空间相关探索：** Lattice 把探索噪声加在策略的潜表示上，使各执行器的噪声相关，用于肌骨模型的高维控制。[记忆] — [Chiappa, Marin Vargas, Huang & Mathis, NeurIPS 2023（arXiv 2305.20065）](https://arxiv.org/abs/2305.20065)
- 动作空间的选择（力矩、PD 目标等）显著影响学习效果，PD 目标通常更好。[记忆] — [Peng & van de Panne 2017, SCA](https://doi.org/10.1145/3099564.3099567)

### Inferences
- PPO 默认对 23 个关节加互相独立的高斯探索噪声，相当于 23 个独立的抖动源；对任务无关的关节（左臂），这种独立噪声没有任何任务信号把它压下去，只能靠惩罚项硬压。协同或潜空间相关噪声能直接减少独立抖动的维度。[推测]
- **方案 5A（只在训练中）：** 左臂改用相关或低频探索噪声（与问题 1B 一致），或把左臂探索方差设得更小；不影响部署。[推测]
- **方案 5B（改动作空间）：** 左臂只给 1–2 个潜维度（例如"收臂程度""前后摆"），由固定线性映射展开到各关节；或者训练时直接固定左臂 PD 目标。部署模型的输出层多了一个固定线性层，它是网络的一部分，不是决策逻辑，**大概率**不违反提交规则，但需用户确认。[推测]
- **方案 5C（类 SAR，不用外部参考数据）：** 从当前表现好的自己的策略中收集动作，做主成分分析，取前几个主成分作为动作基；这与用户"不加额外 AMP 参考数据"的偏好一致，因为数据来自自己的策略。[推测]
- 神经起源的争议不影响工程价值：降维的作用在于减少无关自由度上的独立噪声，与协同是否"真的在脊髓里"无关。

### Gaps
- 没有找到在人形机器人全身 RL 中对比"协同动作空间"与"逐关节动作空间"在动作抖振指标上的实验。
- d'Avella 等的协同数量、Ting & McKay 的具体结论来自记忆。

---

## 问题 6：准备状态——运动员在等待阶段实际做什么？分步（split step）这类小幅节律动作是"多余"的还是有用的？

### Takeaway
熟练运动员的等待状态不是"一动不动"：羽毛球和网球选手会在对手击球的瞬间做一个小跳步（split step），站距约为身高的一半，这能缩短随后的移动时间；但它的价值来自**与任务事件精确同步**，落地过早反而增加方向错误。神经层面，"准备"可以在不产生运动的情况下完成（运动皮层的输出零空间）。因此"多余动作"的准确定义是"与任务事件不同步、对任务没有贡献的运动"。我们机器人在目标点等待时的原地踏步，**不是** split step：split step 发生在对手击球、出发移动之前，而不是到位后的等待中。

### Cited Findings
- **术语：分步/垫步（split step）**："在对手击球前一刻做的一个小步"，作用是把重心放到中立位置，便于转入快速步法。Shishido & Nishijima（2025）分析 2023 年 BWF 世锦赛男单前四名的转播视频（120 个片段，实际分析 3 人），向正手后场移动时 split step 的平均反应时约 0.25 s（0.24 ± 0.06、0.24 ± 0.03、0.25 ± 0.04 s），站距约为身高的 50%（0.51–0.52），站位集中在基准位附近；该研究没有测质心高度。另外，抓取工具指出该文两个方差分析报告的 F(2,145) = 3.06 却给出不同的 p 值（0.40、0.86），统计结果需核对原文。[本次核实全文] — [Shishido & Nishijima 2025, PLoS One](https://doi.org/10.1371/journal.pone.0316632)；[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11698525/)
- Hsueh、Pan & Tsai（ISBS 2016）：8 名高水平男子大学羽毛球选手，接 6 个方向的来球，split step 起跳时刻在对手击球后约 0.014–0.037 s；与移动方向相反一侧的腿是主要蹬地腿；作者认为在对手击球后约 0.3 s 内产生峰值蹬地力与更好的回球有关。（信息来自检索摘要。）[本次核实摘要] — [ISBS Proceedings Archive](https://ojs.ub.uni-konstanz.de/cpa/article/view/6891)
- Uzu、Shinya & Oda（2009）：10 名男子大学网球选手做选择反应式"跨步-触及"任务，做 split step 时到达目标更早（764 ± 106 ms vs 868 ± 63 ms，P < 0.001）；收益取决于落地时机：如果从方向信号出现到落地的间隔短于"个人反应时均值减一个标准差"，有时能非常快地迈步，但 7.8% 的试次无法到达目标（方向出错）。（这些数字来自摘要和引用该文的二手材料。）[本次核实摘要] — [Uzu, Shinya & Oda 2009, J Sports Sci](https://doi.org/10.1080/02640410903233222)
- 二手材料提到 Nieminen 等（2014）发现在 2.70 m 的近距离移动中，做 split step 快 13.1%。[仅二手转引，原文未核实] — [检索结果摘要](https://lida.sport-iat.de/twm/Record/4017156?lng=en)
- 羽毛球 split step 对前场弓步步法生物力学影响的研究。[本次核实题目，结论未读] — [Wang et al. 2024, Bioengineering 11:501](https://doi.org/10.3390/bioengineering11050501)
- **术语：神经准备状态**。Churchland 等（2010）认为运动皮层的准备活动不是对运动参数的"表示"，而是为随后的动力学过程设定初始状态。[记忆] — [Churchland et al. 2010, Neuron](https://doi.org/10.1016/j.neuron.2010.09.015)；伸手时的群体旋转动力学 [记忆] — [Churchland et al. 2012, Nature](https://doi.org/10.1038/nature11129)
- Kaufman 等（2014）：准备期的活动变化落在读出矩阵的"输出零空间"（output-null）中，在肌肉层面相互抵消，所以能在不动的情况下完成准备；活动进入"输出有效空间"（output-potent）时才产生运动。[本次核实摘要] — [Kaufman, Churchland, Ryu & Shenoy 2014, Nat Neurosci](https://doi.org/10.1038/nn.3643)
- 争议：Lebedev（2017）的评论认为这种线性变换并不新，早期 Georgopoulos 等的工作在延迟期就观察到指向未来运动方向的群体向量，零空间结果也可能反映眼中心坐标和空间注意的变化。[本次核实摘要] — [Lebedev 2017, Front Neurosci](https://www.frontiersin.org/articles/10.3389/fnins.2017.00502/full)
- **术语：预期姿态调整（anticipatory postural adjustments, APA）**：随意运动之前出现的姿态肌活动，用来抵消运动本身将带来的平衡扰动。[记忆] — [Massion 1992, Prog Neurobiol](https://doi.org/10.1016/0301-0082(92)90034-C)

### Inferences
- **"就绪"是一个状态规范，不是"零运动"：** 宽站距（约 0.5 倍身高）、中立重心、拍面就位、对任务事件同步的小跳步。运动员的小幅动作之所以不"多余"，是因为它在时间上与对手击球严格同步，并且有功能（缩短出发时间）。[推测，基于以上研究]
- **我们的原地踏步不是 split step：** split step 出现在对手击球、出发移动之前，用来应对**未知的方向**；到达击球点之后的等待阶段没有对应的功能。[推测]
- **split step 只有在方向不确定时才有价值：** Uzu 等的收益出现在选择反应任务中。如果我们的环境在一开始就给出准确的预测击球点，机器人没有理由学 split step；只有当目标方向在"对手击球"时刻才揭晓（或预测有噪声、会更新）时，类似 split step 的预备动作才可能作为任务最优解涌现。不建议直接奖励 split step（用户以任务指标评判，不追求像人）。[推测]
- **"不动的准备"对无状态策略的含义：** Kaufman 等的零空间准备依赖神经网络的内部状态；我们的策略每步无状态，准备只能体现在身体状态（姿态、重心）上。因此就绪应定义为一个可测的身体状态，并把"距击球剩余时间"作为观测特征提供给策略，让它自己安排何时出发、何时停住——这属于允许的观测特征。[推测]
- **APA 的启示：** 击球前的躯干/左臂动作如果是为了抵消挥拍带来的角动量，它就是有功能的；判断标准应是它是否改善击球时刻的平衡指标，而不是有没有动。[推测]

### Gaps
- 没有找到测量羽毛球选手**到达击球点之后、击球之前**这一段身体静止程度（躯干速度、晃动）的研究；现有 split step 研究关注的是对手击球时刻的出发阶段。
- Uzu 等全文的方法细节、Nieminen 等（2014）原文、检索中出现的"split step 时机与腿刚度（网球世界级选手接发球）"一文，均未核实。
- Hsueh 等（2016）的数据来自会议摘要，样本小（n = 8）。

---

## 问题 7：综合——怎样在不牺牲就绪的前提下得到平滑？针对当前失败模式的具体方案

### Takeaway
各理论的共同结论是：**生物运动的平滑和"不多动"来自代价函数的结构，而不是对运动本身的惩罚**——任务相关误差只在关键时刻计费（包括"要停下"这一要求）、努力始终计费、噪声让急促指令损害任务结果、容差内不纠正。当前的失败是代价结构反了：就绪没被要求（只看位置），却对运动本身加了可绕开的门控惩罚和均匀的平滑惩罚。修正的方向是：先把就绪写进成功判定和奖励，再用始终生效的努力代价和"让抖振损害任务"的机制取代门控惩罚。

### Cited Findings
- OFC：代价 = 任务误差 + 努力，只纠正任务相关偏差。[记忆] — [Todorov & Jordan 2002](https://doi.org/10.1038/nn963)；[Diedrichsen et al. 2010](https://doi.org/10.1016/j.tics.2009.11.004)
- 是否要求停稳会改变最优策略，稳定性与精度存在折衷。[本次核实摘要] — [Liu & Todorov 2007](https://www.cs.washington.edu/homes/todorov/courses/amath533/LiuTodorov07.pdf)
- 速度由按时间折扣的奖励与努力权衡决定。[本次核实摘要] — [Shadmehr, Huang & Ahmed 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC7912535)
- SDN + 最小时间奖励在 RL 中复现人类运动规律。[本次核实] — [Fischer et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8280157/)
- 对"开启控制"计费 + 容忍偏差 + 噪声和延迟 → RL 中涌现间歇控制；单靠能量项作用有限。[本次核实] — [Takazawa et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11289178/)
- 能量最小化在机器人 RL 中带来自然步态。[本次核实摘要] — [Fu et al. 2021](https://arxiv.org/pdf/2111.01674)
- 平滑正则（CAPS）和平滑探索（gSDE）可以降低抖振。[本次核实] — [Mysore et al. 2021](https://arxiv.org/abs/2012.06644v2)；[Raffin et al. 2022](https://arxiv.org/abs/2005.05719)
- LCP 用对观测梯度的可微惩罚代替平滑奖励和低通滤波，在多种人形机器人上验证。[本次核实摘要] — [Chen et al. 2024（arXiv 2410.11825，项目页标注 IROS 2025）](https://xbpeng.github.io/projects/LCP/index.html)

### Inferences（按优先级排列的方案；除特别说明外均为 [推测]）
1. **先修成功判定（最高优先级，有 OFC 理论支持）：** 到位成功 = 在击球前至少 `T_ready` 秒内持续满足：位置误差 < r、躯干水平速度 < v_max、双脚着地、站距在范围内、拍在准备区。`T_ready` 可以作为课程变量从 0 逐渐增大。这对应 OFC 中"停在目标上"必须写进代价，也堵住"以 0.45 m/s 穿过"这条路。
2. **拆掉门控静止惩罚，换成两样东西：**（a）始终生效的努力代价（实际力矩平方或机械功率，覆盖全部关节，含左臂）；（b）击球前窗口内的**正向**就绪驻留奖励（每步满足就绪就给），让"早到并站稳"带来更多回报（"时间代价"机制）。如果确实需要门控，只门控在外生变量上（剩余时间），不门控在策略自己的速度或位置上。
3. **让抖振损害任务，而不是另算一笔账：** 训练中加执行器信号相关噪声或"变化率相关噪声"（问题 1A）；任务奖励度量击球时刻的就绪精度，抖振就会自动变得不划算。
4. **"超出容差才动作"用奖励学：** 就绪误差用平底（死区）代价；动作变化用 L1 而不是 L2 惩罚；仿真中随机化执行器延迟和噪声（问题 4）。部署时仍是普通 MLP。
5. **左臂：** 去掉姿态惩罚，靠努力代价；如有需要，降低左臂探索噪声或改为低维/相关噪声（问题 5）。
6. **平滑正则的位置：** 用力矩变化率惩罚代替动作二阶差分；LCP 要么去掉，要么只作用于任务无关的观测/输出维度；放在"任务已学会"之后用课程逐步加大权重，同时成功判定保持不变。
7. **评估方式（与用户习惯一致）：** 用任务指标比较——击球时刻就绪率、击球时刻躯干速度、`T_ready` 达成率、每关节动作翻转率、能耗；由于课程造成约 108 轮周期的振荡，只用窗口平均比较不同训练。

**与端到端提交规则的冲突汇总：**
- 不冲突（只在训练中或属于观测特征）：执行器噪声、相关探索噪声、努力代价、平底代价、L1 动作变化惩罚、就绪成功判定、课程、"距击球剩余时间"观测、延迟随机化。
- 需用户判断：左臂低维动作的固定线性解码层；网络内部"门控残差"（`a_t = g·a_new + (1−g)·a_{t−1}`）。
- 冲突：Lazy-MDP 的手写默认策略、FiGAR/TempoRL 的动作重复执行器、部署端低通滤波器（都需要部署时的手写逻辑或内部状态）。

### Gaps
- 以上方案没有一条在人形机器人"移动到位并就绪"任务上被文献直接验证；优先级排序依据的是理论一致性，不是实验证据。
- SDN 与 PPO 的组合、L1 动作变化惩罚在人形机器人上的效果、平底代价是否会导致策略在容差边界附近徘徊，都需要实验验证。

---

## 附：文献信息（供建 BibTeX；状态：V = 本次核实题目/出处，M = 记忆未核实，需再核卷期页码与 DOI）

| 简称 | 作者 | 年 | 题目 | 出处 | DOI / URL | 状态 |
|---|---|---|---|---|---|---|
| FlashHogan1985 | Flash T, Hogan N | 1985 | The coordination of arm movements: an experimentally confirmed mathematical model | J Neurosci 5(7):1688–1703 | 10.1523/JNEUROSCI.05-07-01688.1985 | M |
| Uno1989 | Uno Y, Kawato M, Suzuki R | 1989 | Formation and control of optimal trajectory in human multijoint arm movement: minimum torque-change model | Biol Cybern 61(2):89–101 | 10.1007/BF00204593 | M |
| HarrisWolpert1998 | Harris CM, Wolpert DM | 1998 | Signal-dependent noise determines motor planning | Nature 394:780–784 | 10.1038/29528 | M |
| TodorovJordan2002 | Todorov E, Jordan MI | 2002 | Optimal feedback control as a theory of motor coordination | Nat Neurosci 5(11):1226–1235 | 10.1038/nn963 | M |
| Todorov2004 | Todorov E | 2004 | Optimality principles in sensorimotor control | Nat Neurosci 7(9):907–915 | 10.1038/nn1309 | M |
| Scott2004 | Scott SH | 2004 | Optimal feedback control and the neural basis of volitional motor control | Nat Rev Neurosci 5(7):532–546 | 10.1038/nrn1427 | M |
| Diedrichsen2010 | Diedrichsen J, Shadmehr R, Ivry RB | 2010 | The coordination of movement: optimal feedback control and beyond | Trends Cogn Sci 14(1):31–39 | 10.1016/j.tics.2009.11.004 | M |
| ScholzSchoner1999 | Scholz JP, Schöner G | 1999 | The uncontrolled manifold concept: identifying control variables for a functional task | Exp Brain Res 126(3):289–306 | 10.1007/s002210050738 | M |
| ShadmehrKrakauer2008 | Shadmehr R, Krakauer JW | 2008 | A computational neuroanatomy for motor control | Exp Brain Res 185(3):359–381 | 10.1007/s00221-008-1280-5 | M（任务建议文献，正文未用） |
| LiuTodorov2007 | Liu D, Todorov E | 2007 | Evidence for the flexible sensorimotor strategies predicted by optimal feedback control | J Neurosci 27(35):9354–9368 | 10.1523/JNEUROSCI.1110-06.2007（DOI 为 M） | V |
| Berret2011 | Berret B, Chiovetto E, Nori F, Pozzo T | 2011 | Evidence for composite cost functions in arm movement planning: an inverse optimal control approach | PLoS Comput Biol 7(10):e1002183 | 10.1371/journal.pcbi.1002183 | M |
| OSullivan2009 | O'Sullivan I, Burdet E, Diedrichsen J | 2009 | Dissociating variability and effort as determinants of coordination | PLoS Comput Biol 5(4):e1000345 | 10.1371/journal.pcbi.1000345 | M |
| Fischer2021 | Fischer F, Bachinski M, Klar M, Fleig A, Müller J | 2021 | Reinforcement learning control of a biomechanical model of the upper extremity | Sci Rep 11:14445（文章号为 M） | 10.1038/s41598-021-93760-1 | V |
| Charaja2024 | Charaja J, et al.（完整作者列表未核实） | 2024 | 题目未核实（RL 肌骨手臂模型，比较奖励项、噪声与任务要求） | arXiv 2402.13949 | https://arxiv.org/abs/2402.13949 | 部分 V |
| Seyde2021 | Seyde T, Gilitschenski I, Schwarting W, Stellato B, Riedmiller M, Wulfmeier M, Rus D | 2021 | Is bang-bang control all you need? Solving continuous control with Bernoulli policies | NeurIPS 2021 | arXiv 2111.02552 | M |
| Raffin2022 | Raffin A, Kober J, Stulp F | 2022 | Smooth exploration for robotic reinforcement learning | CoRL 2021, PMLR 164 | arXiv 2005.05719 | V |
| Mysore2021 | Mysore S, Mabsout B, Mancuso R, Saenko K | 2021 | Regularizing action policies for smooth control with reinforcement learning | ICRA 2021 | arXiv 2012.06644；DOI 10.1109/ICRA48506.2021.9561138（M） | V |
| Chen2024LCP | Chen Z, He X, Wang Y-J, Liao Q, Ze Y, Li Z, Sastry SS, Wu J, Sreenath K, Gupta S, Peng XB（作者顺序为 M） | 2024 | Learning smooth humanoid locomotion through Lipschitz-constrained policies | arXiv 2410.11825；项目页标 IROS 2025 | https://arxiv.org/abs/2410.11825 | V |
| Calinon2014 | Calinon S, Bruno D, Caldwell DG | 2014 | A task-parameterized probabilistic model with minimal intervention control（题目为 M） | ICRA 2014 | https://calinon.ch/papers/Calinon-ICRA2014.pdf | V（摘要） |
| Calinon2016 | Calinon S | 2016 | A tutorial on task-parameterized movement learning and retrieval | Intell Serv Robot 9(1):1–29 | 10.1007/s11370-015-0187-9 | V（DOI 见检索 URL） |
| Rudin2022 | Rudin N, Hoeller D, Reist P, Hutter M | 2022 | Learning to walk in minutes using massively parallel deep reinforcement learning | CoRL 2021, PMLR 164 | arXiv 2109.11978 | M |
| Ng1999 | Ng AY, Harada D, Russell S | 1999 | Policy invariance under reward transformations: theory and application to reward shaping | ICML 1999 | 见正文 URL | M |
| Shadmehr2010 | Shadmehr R, Orban de Xivry JJ, Xu-Wilson M, Shih TY | 2010 | Temporal discounting of reward and the cost of time in motor control | J Neurosci 30(31):10507–10516 | 10.1523/JNEUROSCI.1343-10.2010 | M |
| Shadmehr2016 | Shadmehr R, Huang HJ, Ahmed AA | 2016 | A representation of effort in decision-making and motor control | Curr Biol 26(14):1929–1934（页码为 M） | 10.1016/j.cub.2016.05.065（M） | V（题目、卷、日期） |
| BerretJean2016 | Berret B, Jean F | 2016 | Why don't we move slower? The value of time in the neural control of action | J Neurosci 36(4):1056–1070 | 10.1523/JNEUROSCI.1921-15.2016 | M |
| Huang2012 | Huang HJ, Kram R, Ahmed AA | 2012 | Reduction of metabolic cost during motor learning of arm reaching dynamics | J Neurosci 32(6):2182–2190 | 10.1523/JNEUROSCI.4003-11.2012 | M |
| Selinger2015 | Selinger JC, O'Connor SM, Wong JD, Donelan JM | 2015 | Humans can continuously optimize energetic cost during walking | Curr Biol 25(18):2452–2456 | 10.1016/j.cub.2015.08.016 | M |
| SrinivasanRuina2006 | Srinivasan M, Ruina A | 2006 | Computer optimization of a minimal biped model discovers walking and running | Nature 439:72–75 | 10.1038/nature04113 | M |
| Collins2009 | Collins SH, Adamczyk PG, Kuo AD | 2009 | Dynamic arm swinging in human walking | Proc R Soc B 276:3679–3688 | 10.1098/rspb.2009.0664 | M |
| Fu2021 | Fu Z, Kumar A, Malik J, Pathak D | 2021 | Minimizing energy consumption leads to the emergence of gaits in legged robots | CoRL 2021 | arXiv 2111.01674 | V |
| Hwangbo2019 | Hwangbo J, Lee J, Dosovitskiy A, Bellicoso D, Tsounis V, Koltun V, Hutter M | 2019 | Learning agile and dynamic motor skills for legged robots | Sci Robot 4(26):eaau5872 | 10.1126/scirobotics.aau5872 | V（出处）；作者列表 M |
| LoramLakie2002a | Loram ID, Lakie M | 2002 | Human balancing of an inverted pendulum: position control by small, ballistic-like, throw and catch movements | J Physiol 540(3):1111–1124（页码为 M） | 10.1113/jphysiol.2001.013077（M） | V（题目、卷） |
| LoramLakie2002b | Loram ID, Lakie M | 2002 | Direct measurement of human ankle stiffness during quiet standing: the intrinsic mechanical stiffness is insufficient for stability | J Physiol 545(3):1041–1053 | 10.1113/jphysiol.2002.025049 | M |
| Gawthrop2011 | Gawthrop P, Loram I, Lakie M, Gollee H | 2011 | Intermittent control: a computational theory of human control | Biol Cybern 104(1–2):31–51 | 10.1007/s00422-010-0416-4 | M |
| Gawthrop2014 | Gawthrop P, Loram I, Gollee H, Lakie M | 2014 | Intermittent control models of human standing: similarities and differences | Biol Cybern 108(2):159–168（卷期为 M） | 10.1007/s00422-014-0587-5（M） | V（题目） |
| Asai2009 | Asai Y, Tasaka Y, Nomura K, Nomura T, Casadio M, Morasso P | 2009 | A model of postural control in quiet standing: robust compensation of delay-induced instability using intermittent activation of feedback control | PLoS ONE 4(7):e6169 | 10.1371/journal.pone.0006169 | M |
| Bottaro2005 | Bottaro A, Casadio M, Morasso PG, Sanguineti V | 2005 | Body sway during quiet standing: is it the residual chattering of an intermittent stabilization process? | Hum Mov Sci 24(4):588–615 | 10.1016/j.humov.2005.07.006 | V |
| Milton2009 | Milton J, Cabrera JL, Ohira T, Tajima S, Tonosaki Y, Eurich CW, Campbell SA | 2009 | The time-delayed inverted pendulum: implications for human balance control | Chaos 19(2):026110 | 10.1063/1.3141429 | M |
| Takazawa2024 | Takazawa T, Suzuki Y, Nakamura A, Matsuo R, Morasso P, Nomura T | 2024 | How the brain can be trained to achieve an intermittent control strategy for stabilizing quiet stance by means of reinforcement learning | Biol Cybern 118(3–4):229–248 | 10.1007/s00422-024-00993-0 | V |
| Zhao2024 | Yongkun Zhao, Balint K. Hodossy, Shibo Jing, Masahiro Todoh, Dario Farina | 2024 | Delayed reinforcement learning converges to intermittent control for human quiet stance | Med Eng Phys 130:104197 | https://doi.org/10.1016/j.medengphy.2024.104197 | 题录更正，内容核实范围同上 |
| Marini2016 | Marini F, Hughes CML, Morasso P, Masia L | 2016 | 题目未核实 | EMBC 2016 | 未核实 | 未核实 |
| Jacq2022 | Jacq A, Ferret J, Pietquin O, Geist M | 2022 | Lazy-MDPs: towards interpretable reinforcement learning by learning when to act | AAMAS 2022 | arXiv 2203.08542 | V |
| Baumann2018 | Baumann D, Zhu J-J, Martius G, Trimpe S | 2018 | Deep reinforcement learning for event-triggered control | IEEE CDC 2018 | arXiv 1809.05152 | M |
| Sharma2017 | Sharma S, Lakshminarayanan AS, Ravindran B | 2017 | Learning to repeat: fine grained action repetition for deep reinforcement learning | ICLR 2017 | arXiv 1702.06054 | M |
| Biedenkapp2021 | Biedenkapp A, Rajan R, Hutter F, Lindauer M | 2021 | TempoRL: learning when to act | ICML 2021 | arXiv 2106.05262 | M |
| Bernstein1967 | Bernstein NA | 1967 | The co-ordination and regulation of movements | Pergamon Press, Oxford | — | M |
| dAvella2003 | d'Avella A, Saltiel P, Bizzi E | 2003 | Combinations of muscle synergies in the construction of a natural motor behavior | Nat Neurosci 6(3):300–308 | 10.1038/nn1010 | M |
| TingMcKay2007 | Ting LH, McKay JL | 2007 | Neuromechanics of muscle synergies for posture and movement | Curr Opin Neurobiol 17(6):622–628 | 10.1016/j.conb.2008.01.002 | M |
| Bizzi2008 | Bizzi E, Cheung VCK, d'Avella A, Saltiel P, Tresch M | 2008 | Combining modules for movement | Brain Res Rev 57(1):125–133 | 10.1016/j.brainresrev.2007.08.004 | M |
| TreschJarc2009 | Tresch MC, Jarc A | 2009 | The case for and against muscle synergies | Curr Opin Neurobiol 19(6):601–607 | 10.1016/j.conb.2009.09.002 | M |
| Kutch2012 | Kutch JJ, Valero-Cuevas FJ | 2012 | Challenges and new approaches to proving the existence of muscle synergies of neural origin | PLoS Comput Biol 8(5):e1002434 | 10.1371/journal.pcbi.1002434 | M |
| Berg2023SAR | Berg C, Caggiano V, Kumar V | 2023 | SAR: Generalization of physiological agility and dexterity via synergistic action representation | RSS 2023（RSS 页面题目无 "Agility"） | arXiv 2307.03716 | V |
| Chiappa2023 | Chiappa AS, Marin Vargas A, Huang AZ, Mathis A | 2023 | Latent exploration for reinforcement learning | NeurIPS 2023 | arXiv 2305.20065 | M |
| PengVdP2017 | Peng XB, van de Panne M | 2017 | Learning locomotion skills using DeepRL: does the choice of action space matter? | SCA 2017 | 10.1145/3099564.3099567 | M |
| Churchland2010 | Churchland MM, Cunningham JP, Kaufman MT, Ryu SI, Shenoy KV | 2010 | Cortical preparatory activity: representation of movement or first cog in a dynamical machine? | Neuron 68(3):387–400 | 10.1016/j.neuron.2010.09.015 | M |
| Churchland2012 | Churchland MM, Cunningham JP, Kaufman MT, Foster JD, Nuyujukian P, Ryu SI, Shenoy KV | 2012 | Neural population dynamics during reaching | Nature 487:51–56 | 10.1038/nature11129 | M |
| Kaufman2014 | Kaufman MT, Churchland MM, Ryu SI, Shenoy KV | 2014 | Cortical activity in the null space: permitting preparation without movement | Nat Neurosci 17(3):440–448 | 10.1038/nn.3643 | V |
| Lebedev2017 | Lebedev MA（作者为 M） | 2017 | 评论 Kaufman 等 2014（题目未核实） | Front Neurosci 11:502（文章号由 DOI 推断） | 10.3389/fnins.2017.00502 | 部分 V |
| Massion1992 | Massion J | 1992 | Movement, posture and equilibrium: interaction and coordination | Prog Neurobiol 38(1):35–56 | 10.1016/0301-0082(92)90034-C | M |
| Uzu2009 | Uzu R, Shinya M, Oda S | 2009 | A split-step shortens the time to perform a choice reaction step-and-reach movement in a simulated tennis task | J Sports Sci 27(12):1233–1240（期号为 M） | 10.1080/02640410903233222 | V |
| Hsueh2016 | Hsueh Y-C（名为 M）, Pan K-M, Tsai C-L | 2016 | Hop timing of split step and kinematics analysis of lower extremities in badminton start footwork（OJS 页面题目写作 "kinetics analysis"，两个索引不一致，需核对） | ISBS Proceedings Archive（34th ISBS，2016） | https://ojs.ub.uni-konstanz.de/cpa/article/view/6891 | V（题目与摘要） |
| Shishido2025 | Shishido H, Nishijima T | 2025 | Characteristics of split-step skills of the world's top athletes in badminton | PLoS One 20(1):e0316632 | 10.1371/journal.pone.0316632 | V |
| Wang2024 | Wang Y, Xu L, Jiang H, Yu L, Wu H, Mei Q | 2024 | Biomechanical effects of the badminton split-step on forecourt lunging footwork | Bioengineering 11(5):501 | 10.3390/bioengineering11050501 | V（经 Shishido 文献表） |
