# 逐步逼近塑造（shaping by successive approximations）：从 Skinner 到 RL 课程，以及可直接用于分级课程的操作规则

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../机器人动作抖动的成因与抑制.md)。旧 5 ms 参数不代表当前 1 ms 配置；带宽计算、翻转率和局部雅可比不能单独排除闭环或数值因素。

> 说明：术语约定。**shaping（塑造）** 指 Skinner 意义上的“随时间提高强化标准、只强化越来越接近目标的行为”；**reward shaping（奖励塑形）** 指 Ng 等人意义上的“在环境奖励上加一个额外奖励项 F”；**curriculum（课程）** 指改变训练任务/初始状态/环境参数的分布。三者常被混用，本笔记在第 3 节专门区分。引文已尽量对照原文；凡只见二手来源或没打开原文的，标“未核实”或放进 Gaps。

## 1. 起源与行为分析中的原则：Skinner 怎样发现 shaping，教科书怎样规定 shaping 的做法

### Takeaway
Shaping 由 Skinner 1943 年在 Project Pigeon（战时鸽子制导项目）期间“现场手动给强化”时发现：不再等完整目标行为出现，而是对每一个更接近目标的动作**立即**给强化，并逐步抬高标准。行为分析教科书把它归结为几条规则：从已有行为起步、只强化当前近似并让旧近似消退、当前近似掌握后才提高标准、步子太大导致行为瓦解时退回上一步。Skinner 1948 的“迷信”实验同时说明：强化只看时间上的接近，所以与奖励偶然同时出现的无关动作也会被强化并且极难消退。

### Cited Findings

**发现过程（1943）**
- Peterson (2004) 是这段历史的标准考证：Gail B. Peterson, "A day of great illumination: B. F. Skinner's discovery of shaping," *Journal of the Experimental Analysis of Behavior* 82(3): 317–328, doi:10.1901/jeab.2004.82-317。摘要说发现发生在 "the top floor of a flour mill in Minneapolis in 1943"，是一次真正的顿悟；这件事让 Skinner 造出 "shaping" 一词，并让他认识到由“有生命的社会环境”（训练者）中介的强化，不同于与无生命物理环境的机械联系 — [PMC1285014 摘要页](https://pmc.ncbi.nlm.nih.gov/articles/PMC1285014)
- 同一摘要指出：1943 之前 Skinner 已在 *The Behavior of Organisms* (1938) 第 8 章用 "method of successive approximation" 做“反应分化”研究；1943 年的新东西是由训练者现场手动操作的强化 — [PMC1285014](https://pmc.ncbi.nlm.nih.gov/articles/PMC1285014)
- 具体场景（二手来源，未在 Peterson 原文中核对）：Karen Pryor 的转述称，当时在做保密的鸽子制导研究，团队想训练鸽子“打保龄球”（用喙把小球推向目标）；Skinner 把喂食器开关拆下来自己手按，在鸽子接近、碰到球时就按 — [Karen Pryor, "When B.F. Skinner Discovered Shaping"](https://clickertraining.com/node/76)
- 鸽子打乒乓球：Smithsonian 的人物介绍称 Skinner 在 1950 年训练鸽子打乒乓球（二手、科普来源） — [Smithsonian Magazine](https://www.smithsonianmag.com/science-nature/bf-skinner-the-man-who-taught-pigeons-to-play-ping-pong-and-rats-to-pull-levers-5363946/)
- Randløv & Alstrøm (1998) 对 shaping 的概括（引 Skinner 1953 p.93 等）："By rewarding successive approximations to the desired behavior, pigeons can be brought to pecking a selected spot"；训练者必须先弄清 "what subtasks constitute an approximation of the desired behavior, and how these should be reinforced"（引 Staddon 1983） — [Randløv & Alstrøm 1998 全文](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)

**Skinner 1948 “迷信”实验（无关动作被偶然强化）**
- 引文：Skinner, B. F. (1948). "'Superstition' in the pigeon." *Journal of Experimental Psychology*, 38, 168–172 — [psychclassics 全文](http://psychclassics.yorku.ca/Skinner/Pigeon/)
- 程序：食物按时钟定时给，"with no reference whatsoever to the bird's behavior"；15 秒间隔 "a very effective interval" — [同上](http://psychclassics.yorku.ca/Skinner/Pigeon/)
- 结果：8 只鸽子中 6 只形成了清晰的固定动作（逆时针转圈、反复把头伸向笼子上角、“抛头”动作等） — [同上](http://psychclassics.yorku.ca/Skinner/Pigeon/)
- 机制：强化只依赖 "the temporal relation only, expressed in terms of the order and proximity of response and reinforcement"；"The bird happens to be executing some response as the hopper appears" — [同上](http://psychclassics.yorku.ca/Skinner/Pigeon/)
- 间隔越短，偶然条件化越快越强（"the shorter the intervening interval, the speedier and more marked the conditioning"）；停止给食后，跳动反应记录到 "More than 10,000 responses" 才接近消退 — [同上](http://psychclassics.yorku.ca/Skinner/Pigeon/)
- 反方解释：Staddon & Simmelhag (1971), "The 'superstition' experiment: A reexamination of its implications for the principles of adaptive behavior," *Psychological Review* 78: 3–43。他们复现实验后把行为分成食物刚给完时的 "interim activities" 和临近给食时的 "terminal response"，认为很多所谓迷信行为是物种典型的觅食/预期行为，而不全是偶然接近造成的强化 — [Staddon & Simmelhag 1971 PDF](https://about.illinoisstate.edu/vfdouga/files/2019/10//Staddon_Simmelhag_1971.pdf)

**教科书中的 shaping 规则（应用行为分析，ABA）**
- 一份引 Cooper, Heron & Heward (2020) *Applied Behavior Analysis* 3rd ed. 的大学课程讲义列出的步骤：明确定义终点行为；判断 shaping 是否合适；找一个对象已经会做的起始行为；选定逼近步骤；选强化物；"reinforce each successive approximation and extinguish the previous ones"；按合适速度推进；"advance to next approximation only after current one has been mastered" — [U. Alberta Psych 282 讲义](https://sites.ualberta.ca/~kloepelm/psych282/p282s09.html)
- 同一讲义的步长规则：步子太大、行为退化时，回到上一个近似；步子太小则 "shaping will be time-consuming"、对象会厌倦 — [同上](https://sites.ualberta.ca/~kloepelm/psych282/p282s09.html)
- 同一讲义列出（归于 Cooper et al. 2020）的缺陷：耗时；"progress is not always linear--it may be erratic"；需要密切观察才能发现下一个近似；**可能无意中塑造出问题行为**（例：家长对尖叫让步会强化发脾气） — [同上](https://sites.ualberta.ca/~kloepelm/psych282/p282s09.html)
- 一个引 Cooper et al. 的非权威整理页写道：标准提得太快时学习者会停止反应（ratio strain / extinction burst），应 "Back up to the previous criterion, re-establish the behavior, then try a smaller step"；另有来源提醒标准提得太慢会让行为固定在当前水平（这些措辞**未在教科书原文核对**） — [skillsmp shaping 页](https://skillsmp.com/creators/ccashwell/agentic-behavior-analysis/skills-shaping)

### Inferences
- Skinner 1943 的关键改变有两点：(a) 标准是**动态**的，跟着当前表现走；(b) 强化是**即时**的，在近似动作发生的那一刻给，而不是等完整目标行为完成。这两点正好对应 RL 里的“自适应课程阈值”和“缩短信用分配延迟”。
- 迷信实验的教训对 RL 很直接：如果奖励与某些无目的动作在时间上高频共现（例如每个控制步都给的存活/站立奖励），策略中偶然存在的抖动就可能被“搭便车”保留下来；而且一旦形成，消退很慢（>10,000 次反应）。Staddon & Simmelhag 的反方意见也提示：并非所有伴随奖励出现的无关动作都是奖励造成的，有些可能来自学习者自身结构（在 RL 里对应策略噪声、执行器动力学等），诊断时要分开。
- “无意中塑造出问题行为”在本项目已经发生过：放宽到达判定后，机器人因“晚到”也得到强化。在 shaping 语言里，这是**降低了标准**（或标准没包含时间要求），使“晚到”成为被强化的近似。

### Gaps
- 没有拿到 Peterson (2004) 的全文 PDF，只读了摘要；“手动开关、碰球即按”的细节来自 Pryor 的二手转述。
- 鸽子乒乓球的一手文献（常被引为 Skinner 1962, "Two 'synthetic social relations'", JEAB）未能核实标题、卷期和页码；1950 年的说法只见于科普来源。
- 没有直接打开 Cooper, Heron & Heward 原书；规则来自引用该书的课程讲义和整理页。“提示消退（prompt fading）”的教科书表述本次没有找到可引来源。

## 2. RL / 机器人学中的谱系：从 shaping 到 reward shaping 和 curriculum learning（含核实后的引文）

### Takeaway
RL 里的 shaping 起于“任务序列”而非“额外奖励”：Selfridge, Sutton & Barto (1985) 让倒立摆从容易的参数逐步变到目标参数；Gullapalli & Barto (1992) 逐步提高任务复杂度并相应改奖励；Dorigo & Colombetti (1994) 用一个“训练者程序”给机器人即时强化。Matarić (1994) 和 Randløv & Alstrøm (1998) 把重心移到“设计额外奖励”，后者暴露了骑车绕圈的漏洞，直接促成 Ng, Harada & Russell (1999) 的势函数塑形理论。此后“改任务分布”这一支演变为 curriculum learning（Bengio 2009；Narvekar 2020 综述），在机器人中变成自动课程（reverse curriculum、ADR、legged_gym 地形课程）。

### Cited Findings

**Selfridge, Sutton & Barto (1985)**
- 引文：O. G. Selfridge, R. S. Sutton, A. G. Barto, "Training and Tracking in Robotics," *Proc. 9th IJCAI (IJCAI-85)*, pp. 670–672（IJCAI 官网列 670–671，DBLP 与 Randløv 引文列 670–672；PDF 页眉显示正文延续到 672） — [IJCAI 论文页](https://ijcai.org/proceedings/1985/130)，[PDF](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)，[DBLP](https://dblp.org/rec/conf/ijcai/SelfridgeSB85)
- 核心思想："it may be much easier ... to first learn to control a related system with simpler dynamics, and then to continue to learn as that system is deformed, continuously or by a sequence of steps, into the system required" — [PDF](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- 数据：摆杆质量从 0.1 kg 增到 1 kg：先训 0.1 kg 平均 68 次失败，再适应 1 kg 只需 20 次；不预训直接学 1 kg 平均 86 次 — [PDF](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- 数据：轨道 2 m（原 4.8 m）直接学平均 >250 次失败；按 4.8→4→3→2 m 每步训到标准，共 64+4+9+5≈82 次 — [PDF](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- 数据：短杆（2/3 长度和质量）从头学 119 次；先在全尺寸杆上训到标准再切换，只多 6 次，总计 73 次 — [PDF](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- 每一步的推进标准是 "criterion of 10,000 steps without failure"（即“训到标准再换下一步”） — [PDF](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- 他们把训练的作用解释为缓解二值反馈造成的 "mesa phenomenon"（只有成功/失败、没有连续梯度），并提出 "a structure of purposes"：先不失败，再减小摆角，再减小角速度，最后以最小功完成 — [PDF](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)

**Gullapalli & Barto (1992)**
- 引文：V. Gullapalli, A. G. Barto, "Shaping as a method for accelerating reinforcement learning," *Proc. 1992 IEEE International Symposium on Intelligent Control*, Glasgow, Aug. 1992（页码未核实） — [UMass ALL 出版物列表](https://all.cs.umass.edu/legacy/comp.html)
- Randløv & Alstrøm 对 Gullapalli 1992 博士论文（COINS TR 92-10）的转述：两种 shaping 实现——(1) 控制任务复杂度逐步提高，奖励函数相应改变，"most of a training run is used in learning the approximation to the current target behavior"，用于模拟机械手在计算器上按键（六个子任务）；(2) "structural shaping"：多层架构分部分训练 — [Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)

**Dorigo & Colombetti (1994; 书 1997/1998)**
- 引文：M. Dorigo, M. Colombetti, "Robot shaping: Developing autonomous agents through learning," *Artificial Intelligence* 71(2): 321–370, 1994, doi:10.1016/0004-3702(94)90047-7（题目、年份与任务给出的一致） — [bohrium 记录](https://www.bohrium.com/paper-details/robot-shaping-developing-autonomous-agents-through-learning/812416778599661568-2508)，[DBLP](https://dblp.uni-trier.de/rec/journals/ai/DorigoC94.html)
- 方法：把模拟和真实机器人接到 ALECSYS（并行学习分类器系统 + 扩展遗传算法），用 RL 把机器人塑造到预定目标行为，仿真结果可迁移到实物 — [ALECSYS 摘要记录](https://acnpsearch.tweb-dev.unibo.it/singlejournalindex/24305065)
- 书：*Robot Shaping: An Experiment in Behavior Engineering*，MIT Press。Randløv 引的 Précis（*Adaptive Behavior* 5(3–4)）写 "book from MIT Press, Oct. 1997"，而任务说明和常见引用写 1998——**出版年有 1997/1998 两种说法**，未以 MIT Press 页面核实 — [Randløv & Alstrøm 1998 参考文献](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- “训练者”机制（Randløv 转述的 Hamster Experiment，Colombetti, Dorigo & Borghi 1996）：训练者本身是程序，持有目标行为的高层表示并 "provided immediate reinforcement"；接近食物时的强化 "proportional to the decrease in the distance"；优点是 "The agent does not have to solve the delayed reinforcement problem"，缺点是训练者必须事先知道想要的高层行为、并能判断单步动作好坏 — [Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)

**Matarić (1994)**
- 引文：M. J. Matarić, "Reward Functions for Accelerated Learning," *Machine Learning: Proc. 11th ICML (1994)*, pp. 181–189, doi:10.1016/B978-1-55860-335-6.50030-1 — [ML Anthology](https://mlanthology.org/icml/1994/mataric1994icml-reward)
- 内容：在多目标、状态有噪声、强化不一致的“situated”领域，用 "heterogeneous reinforcement functions and progress estimators" 注入领域知识，用移动机器人觅食任务验证（单/多机） — [ML Anthology](https://mlanthology.org/icml/1994/mataric1994icml-reward)

**Randløv & Alstrøm (1998)**
- 引文：J. Randløv, P. Alstrøm, "Learning to Drive a Bicycle Using Reinforcement Learning and Shaping," *Proc. 15th ICML (1998)*, pp. 463–471 — [ML Anthology](https://mlanthology.org/icml/1998/randlv1998icml-learning/)，[全文](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- 列出在 RL 里实现 shaping 的三种方式："lumping basic actions together as macro-actions, by designing a reinforcement function that rewards the agent for making approximations to the desired behavior, and by structurally developing a multi-level architecture that is trained part by part" — [全文](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- 代价："we must give up the tabula rasa attitude ... This introduces the risk that the agent learns a solution to a problem that is only locally optimal" — [全文](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- 结果（Sarsa(λ)）：典型情况下约 1700 次试验学会平衡（>1000 s 不倒），约 4200 次首次到达目标，约 5700 次后几乎每次都能到达；结论 "The application of shaping accelerated the learning process immensely" — [全文](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- 绕圈漏洞与“塑形奖励过大”漏洞见第 4 节。

**Ng, Harada & Russell (1999)**
- 引文：A. Y. Ng, D. Harada, S. Russell, "Policy invariance under reward transformations: Theory and application to reward shaping," *ICML 1999*（常引页码 278–287，本次未从原文核实） — [PDF](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
- 定理：若存在 Φ: S→R 使 F(s,a,s′) = γΦ(s′) − Φ(s)，则 F 为势函数塑形；这是保证最优策略不变的**充分且必要**条件（必要性指：其他形式的 F 在不额外假设 MDP 的情况下可能产生次优策略） — [PDF](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
- 动机明确来自塑形漏洞：自行车绕圈（Randløv & Alstrøm）与足球机器人“振动”（见第 4 节）；并注明 "Similar ideas have arisen in the animal training literature; see [Saksida et al.]" — [PDF](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)

**Curriculum learning 主线**
- Y. Bengio, J. Louradour, R. Collobert, J. Weston, "Curriculum learning," *Proc. 26th ICML (2009)*, pp. 41–48, doi:10.1145/1553374.1553380（BibBase 有一条写 1–8，属个别差异）；核心主张：样本从易到难排序优于随机顺序，可显著提高泛化；作者推测课程既影响收敛速度，也影响非凸问题收敛到的局部极小值质量 — [BibTeX 记录](https://bibtex.github.io/ICML-2009-BengioLCW.html)，[ML Anthology](https://mlanthology.org/icml/2009/bengio2009icml-curriculum)，[SciSpace 摘要](https://stagecf.scispace.com/papers/curriculum-learning-a335v5etyf)
- K. A. Krueger, P. Dayan, "Flexible shaping: How learning in small steps helps," *Cognition* 110(3): 380–394, 2009, doi:10.1016/j.cognition.2008.11.014, PMID 19121518 — [Europe PMC 记录](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22Flexible%20shaping%22%20AND%20AUTH%3A%22Krueger%22&resultType=core&format=json)
- S. Narvekar, B. Peng, M. Leonetti, J. Sinapov, M. E. Taylor, P. Stone, "Curriculum Learning for Reinforcement Learning Domains: A Framework and Survey," *JMLR* 21(181): 1–50, 2020 — [arXiv:2003.04960](https://arxiv.org/abs/2003.04960)
- C. Florensa, D. Held, M. Wulfmeier, M. Zhang, P. Abbeel, "Reverse Curriculum Generation for Reinforcement Learning," *CoRL 2017*（1st Conference on Robot Learning） — [arXiv:1707.05300](https://arxiv.org/abs/1707.05300)
- OpenAI, I. Akkaya, M. Andrychowicz, M. Chociej 等, "Solving Rubik's Cube with a Robot Hand," arXiv:1910.07113, 2019；提出 ADR："automatically generates a distribution over randomized environments of ever-increasing difficulty" — [arXiv:1910.07113](https://arxiv.org/abs/1910.07113)
- N. Rudin, D. Hoeller, P. Reist, M. Hutter, "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning," CoRL 2021（arXiv 2109.11978；论文集常引为 PMLR 164, 2022，本次未核实卷号）；提出 "a novel game-inspired curriculum that is well suited for training with thousands of simulated robots in parallel" — [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)，[legged_gym 代码](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- T. Matiisen, A. Oliver, T. Cohen, J. Schulman, "Teacher-Student Curriculum Learning," arXiv:1707.00183（是否正式发表于 IEEE TNNLS 本次未核实） — [arXiv:1707.00183](https://arxiv.org/abs/1707.00183)

### Inferences
- 用户列出的题目和年份经核实基本正确；需要修正/注意的只有：Selfridge 等的页码是 670–672（IJCAI 页写 670–671）；Dorigo & Colombetti 的书名是 *Robot Shaping: An Experiment in Behavior Engineering*，出版年 1997（Randløv 引文）与 1998（常见引用）并存；Rudin 等的会议是 CoRL **2021**（论文集 2022）。
- 谱系上的分岔点是 Randløv & Alstrøm (1998)：它同时用了两种 shaping（先学平衡再学驾驶的任务分解；朝向目标的额外奖励），并明确批评 Gullapalli、Selfridge、Dorigo 的做法让“同一行为在不同时期得到不同强化信号”。此后 Ng 等走“额外奖励但不改变最优策略”的路，Bengio 等走“改数据/任务顺序”的路。

### Gaps
- Gullapalli & Barto (1992) 原文未打开，内容依赖 Randløv 对 Gullapalli 博士论文的转述；页码未核实。
- Matarić (1994) 只读到摘要级信息，"progress estimators" 的具体形式未核对原文。
- Rudin 等论文 PDF 超过抓取上限（>10 MB），地形课程细节改用官方代码核实（见第 5 节）。

## 3. 概念区分：Skinner 的 shaping、Ng 的 reward shaping、curriculum 之间的关系

### Takeaway
Skinner 的 shaping 是**随时间提高强化标准**（同一个动作，早期被强化、后期不再被强化）；Ng 意义上的 reward shaping 是**固定地叠加一个额外奖励项 F**，理想情况下（势函数形式）不改变最优策略、只改学习速度；curriculum 是**改任务分布**（初始状态、环境参数、子任务顺序），奖励定义可以不变。本项目的 L1–L10 阶梯属于“Skinner 式提高标准 + 子任务课程”的混合，它的每一级“成功判定”就是 Skinner 意义上的强化标准。

### Cited Findings
- Randløv & Alstrøm 把 shaping 定义为 "to give the learning agent a series of relatively easy problems building up to the harder problem of ultimate interest"（引 Sutton & Barto 1998），又在实现方式里列出“设计奖励近似目标行为”——说明 1998 年时“任务序列”和“额外奖励”都还叫 shaping — [Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- 他们指出 Gullapalli、Selfridge 等、Dorigo 等的实验里 "the agent received a different reinforcement signal over time for the same behavior"，认为这与“强化信号是动物脑内固定信号”的原始设想不符，因此主张 "the reinforcement function [should] be independent of what task the agent tries to learn to solve"：基本任务给低强化、高级任务给高强化（翻滚<爬<走<跑的例子），学会走之后退回爬行，所得低于预期，等效为惩罚 — [Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- Ng 等的 reward shaping 是在原 MDP 奖励上加 F；只有 F = γΦ(s′) − Φ(s) 时才保证最优策略不变；动机是“额外奖励若不满足条件会把智能体引向次优策略” — [Ng et al. 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
- Selfridge 等强调他们的“训练”是 "selecting a sequence of control tasks that ends with the required task and that presents a graded series of difficulties"，并说明这种序列由“完整的问题求解任务”组成，不同于监督学习里的正反例 — [Selfridge et al. 1985](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- Narvekar 等的综述把 curriculum 定义为“对任务或数据排序/重用经验，使困难问题可学”，并按假设、能力、目标对方法分类 — [arXiv:2003.04960](https://arxiv.org/abs/2003.04960)
- 行为分析教科书规则中的 "reinforce each successive approximation and extinguish the previous ones" 即“标准移动后，旧近似不再得到强化” — [U. Alberta 讲义](https://sites.ualberta.ca/~kloepelm/psych282/p282s09.html)

### Inferences
- 对照表（推论，供写报告时用）：

| 维度 | Skinner shaping | Ng reward shaping | Curriculum |
|---|---|---|---|
| 改什么 | 强化标准（哪些行为算“够好”） | 奖励函数加 F，通常不随时间变 | 任务/初始状态/环境参数的分布 |
| 是否非平稳 | 是，标准逐步抬高 | 否（若 F 固定） | 是，分布逐步变化 |
| 最终目标是否被改写 | 否，最后一级就是终点行为 | 势函数形式不改最优策略；非势函数形式可能改写 | 否，最后阶段回到目标任务 |
| 典型风险 | 标准放松→强化错误近似；标准抬太快→行为瓦解 | 正奖励循环、塑形项压过终端目标 | 遗忘早期任务、负迁移、阈值振荡 |

- 在本项目里，“L3 到达判定”属于 Skinner 式强化标准；“朝落点前进的稠密奖励”属于 reward shaping；“来球分布从简单到多样（L9）”属于 curriculum。三种机制的失效模式不同，监控指标也应分开。
- Randløv 的“奖励与任务无关、高级行为奖励更大”实际上就是让终端奖励的层级覆盖所有阶段，学会高级行为后退回低级行为自然得不偿失。这对“避免每升一级就改奖励定义”是有用的设计参考。

### Gaps
- 没有找到 Saksida 等（Ng 引用的动物训练与机器人 shaping 对照文献）的原文。
- 没有找到专门讨论“课程阶段切换导致奖励非平稳对 PPO 价值函数影响”的一手文献（本次未检索）。

## 4. 证据：shaping/课程什么时候有用，什么时候有害或产生捷径

### Takeaway
有用的证据集中在“目标任务奖励稀疏、从头学几乎碰不到成功”的情形：倒立摆难参数（>250 → ≈82 次失败）、自行车到达目标、长时序工作记忆任务、稀疏奖励的操作任务。有害的证据集中在三类：(1) 额外奖励可被循环刷分（自行车绕圈、足球机器人“振动”碰球）；(2) 塑形奖励量级压过终端目标（自行车一开始就往右摔）；(3) 惩罚项过重把行为推向另一种失败（倒立摆撞限位）。此外，课程会带来遗忘，需要回放早期任务。

### Cited Findings

**有用**
- Selfridge 等：分步缩短轨道 4.8→4→3→2 m 总计 ≈82 次失败，直接学 2 m >250 次；先学重量 0.1 kg 再适应 1 kg 只需 20 次，直接学 1 kg 需 86 次 — [Selfridge et al. 1985](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- Randløv & Alstrøm：不靠塑形信号、纯随机游走碰到目标所需时间极长，"Without shaping, it would not have been practical to wait for the agent to discover the goal" — [Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- Krueger & Dayan (2009)：在分层工作记忆任务（12-AX）上，shaping 显著加快学习，**加速幅度随任务的时间复杂度增大**；并使内部表示对任务反转等操纵更稳健 — [Europe PMC 记录（摘要）](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22Flexible%20shaping%22%20AND%20AUTH%3A%22Krueger%22&resultType=core&format=json)
- Florensa 等：只给目标状态，从目标附近逐步向外生成起点，解决了作者称现有方法解不了的导航和精细操作任务；消融显示“只在 good starts 上训练”比“从所有起点附近采样”更好 — [arXiv:1707.05300](https://arxiv.org/abs/1707.05300)，[PDF](https://arxiv.org/pdf/1707.05300)
- Matiisen 等（TSCL）：教师按学习进度选子任务，在 Minecraft 迷宫上解出直接训练解不了的任务，比均匀采样子任务快约一个数量级 — [arXiv:1707.00183](https://arxiv.org/abs/1707.00183)
- Bengio 等：从易到难的排序带来显著的泛化提升 — [ML Anthology](https://mlanthology.org/icml/2009/bengio2009icml-curriculum)

**有害 / 捷径**
- 正奖励循环（自行车）："we rewarded the agent for driving towards the goal but did not punish it for driving away from it. Consequently the agent drove in circles with a radius of 20–50 meters around the starting point"；而且这种圆周运动对自行车动力学本身很稳定 — [Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- 塑形项量级过大（自行车）：朝向奖励取较大值时，智能体学会朝正确方向却不会平衡，"After a few hundred trials the agent at the starting point immediately threw the bicycle to the right. The positive reinforcement it received due to the correct orientation in several time steps was large enough to make up for the punishment from falling." 最终采用的塑形信号数值很小 — [Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- “振动”刷接触奖励（足球）：David Andre 与 Astro Teller 的足球机器人（Ng 等引为私人通信）因为奖励“碰球”，学到 "remained next to the ball and 'vibrated,' touching the ball as frequently as possible" — [Ng et al. 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
- 一般化：只要存在可循环经过的状态序列且沿途塑形奖励之和为正，智能体就可能反复绕圈；势函数差在任一循环上求和为 0，从而消除这种“分心” — [Ng et al. 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
- 惩罚项副作用（倒立摆）：对“摆角在 ±1° 内”加 1/10 失败惩罚，停留比例从 22% 降到 8%；继续加大惩罚后，"hitting the stops became more attractive relatively, and balancing failures occurred more often" — [Selfridge et al. 1985](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- 局部最优风险：shaping 需要放弃 tabula rasa，"introduces the risk that the agent learns a solution to a problem that is only locally optimal" — [Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- 难度顺序不对也可能更慢：Selfridge 等直接从短杆（更难）开始需 119 次，而先学全尺寸杆再切换总共 73 次——起点选错（从难的版本开始）代价明显 — [Selfridge et al. 1985](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- 遗忘：Florensa 等称回放早期 good starts "is an important feature to avoid catastrophic forgetting"（引 Held et al.）；TSCL 的教师专门挑“表现在下降”的任务来对付遗忘 — [Florensa PDF](https://arxiv.org/pdf/1707.05300)，[arXiv:1707.00183](https://arxiv.org/abs/1707.00183)
- 行为分析的对应：shaping 可能无意中塑造问题行为；进展常常不是线性的 — [U. Alberta 讲义](https://sites.ualberta.ca/~kloepelm/psych282/p282s09.html)

### Inferences
- 足球“振动”与本项目“无目的抖动”同构：凡是“每发生一次就给一次”的事件奖励（碰拍、触球、步数、脚着地），都可能被高频小动作刷出来。L5“触球”奖励若可在同一来球中多次获得，就存在同类风险。
- 自行车“往右摔”与“存活奖励 vs 跌倒惩罚”的量级关系同构：若到位/朝向类塑形奖励在几个控制步内就能抵消跌倒惩罚，策略会接受跌倒。
- 本项目“放宽成功判定→晚到也被奖励”属于“标准中漏掉了一个维度（时间）”，与自行车“只奖励靠近、不惩罚远离”属于同一类：标准里漏掉的维度会被优化器自由利用。

### Gaps
- Krueger & Dayan 全文被 403 拦截，只读到摘要；他们关于**步骤顺序、步长、子任务间资源分配**的具体结论（任务说明提到的“step ordering and size”）本次**未能核实**，不应引用具体结论。
- 没有找到在人形机器人/腿足 PPO 上系统比较“有课程 vs 无课程”的对照实验数据（本次未专门检索；可能已在同目录 curriculum_and_sports.md 中覆盖）。
- Narvekar 综述正文中关于负迁移（negative transfer）的论述未读，只引了摘要级内容。

## 5. 可迁移到本项目分级课程的操作规则（何时提标准、步长、强化时机、退级、防遗忘、监控无关行为）

### Takeaway
把行为分析规则和 RL 自动课程的具体做法对齐后，可得到一组可直接写进训练配置的规则：用一段窗口内的平均成功率决定升/降级（参考区间：低于约 0.1–0.5 降级，高于约 0.8–0.9 升级）；升级步长以“新标准下仍有可观成功率”为界；降级与升级同等重要；最高级继续随机回放低级任务；奖励尽量在关键事件发生时立即给，但事件奖励要防止被刷；塑形奖励用势函数差、量级小于终端惩罚；持续监控与奖励共现的无关动作（如抖动）。

### Cited Findings

**升级/降级阈值的现成做法**
- legged_gym 地形课程（官方代码）：走得够远升级 `move_up = distance > self.terrain.env_length / 2`；走过距离少于指令距离一半降级 `move_down = (distance < torch.norm(self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up`；"Robots that solve the last level are sent to a random one"；初始化重置时不改等级 — [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- legged_gym 指令课程："If the tracking reward is above 80% of the maximum, increase the range of commands"，每次扩 0.5，上限 `max_curriculum` — [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- ADR：每次随机挑一个参数固定在边界上评估；结果进该边界的缓冲区，**攒满 m 个再平均**，平均 ≥ t_H 则该参数范围扩大 Δ，≤ t_L 则缩小 Δ，否则不变；训练策略时阈值取“每回合成功次数”的上下界（t_L、t_H、m、Δ 的具体数值在已读部分未给出） — [ar5iv 1910.07113](https://ar5iv.labs.arxiv.org/html/1910.07113)
- Reverse curriculum：只在 R_min < 成功率 < R_max 的“good starts”上训练，取 R_min = 0.1、R_max = 0.9；超过 R_max 视为已掌握而移出；新起点由 good starts 附近的短随机动作（"Brownian motion"，T_B = 50 步）生成；每轮混入 N_old 个回放的旧 good starts 防遗忘；该方法依赖“可把智能体重置到任意状态”的假设 — [Florensa PDF](https://arxiv.org/pdf/1707.05300)
- 行为分析：当前近似掌握后才前进；行为退化时退回上一步；步子太小则浪费时间 — [U. Alberta 讲义](https://sites.ualberta.ca/~kloepelm/psych282/p282s09.html)
- Selfridge 等：每一步训练到固定标准（10,000 步不失败）再进入下一步；倾斜方向来回切换多次、每次训到标准后，系统最终 "was eventually able to balance the pole each way without failure"（交替训练促成泛化） — [Selfridge et al. 1985](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)

**强化时机（即时性）**
- Skinner 1943 的改变就是由训练者在近似动作发生时立即按开关（二手转述）；Dorigo 等的训练者程序给 "immediate reinforcement"，从而 "The agent does not have to solve the delayed reinforcement problem" — [Pryor](https://clickertraining.com/node/76)，[Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)
- 反面：Skinner 1948 显示时间上的接近本身就足以强化任何正在发生的动作，间隔越短越强 — [Skinner 1948](http://psychclassics.yorku.ca/Skinner/Pigeon/)

**塑形奖励的形式与量级**
- 用势函数差 F = γΦ(s′) − Φ(s)，在任何循环上求和为零，避免绕圈刷分；这是保持最优策略不变的充要条件 — [Ng et al. 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
- 只奖励靠近而不惩罚远离会导致绕圈；最终方案“朝目标给正、背离给负”且数值很小（相对于跌倒惩罚） — [Randløv & Alstrøm 1998](https://www.gwern.net/doc/reinforcement-learning/model-free/1998-randlov.pdf)

**防遗忘与混合旧任务**
- 回放旧 good starts 防灾难性遗忘 — [Florensa PDF](https://arxiv.org/pdf/1707.05300)
- legged_gym 顶级机器人随机送回任一等级 — [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- TSCL 优先练进步最快的任务，同时挑表现下降的任务对付遗忘 — [arXiv:1707.00183](https://arxiv.org/abs/1707.00183)

**无关动作的监控与抑制**
- legged_gym 的标准正则项包括 `_reward_action_rate`（"Penalize changes in actions"）、`_reward_dof_acc`（"Penalize dof accelerations"）、`_reward_torques`、`_reward_stand_still`（"Penalize motion at zero commands"） — [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- 惩罚加得过重会把行为推向另一种失败（倒立摆撞限位） — [Selfridge et al. 1985](https://www.ijcai.org/Proceedings/85-1/Papers/129a.pdf)
- 迷信行为一旦形成消退很慢（>10,000 次反应） — [Skinner 1948](http://psychclassics.yorku.ca/Skinner/Pigeon/)

### Inferences
以下是把上面证据翻成本项目（L1–L10 阶梯、PPO、并行环境）的操作规则。都是推论，未在本项目验证。

1. **升级条件用窗口平均，不用瞬时值。** 参考 ADR 的“攒满 m 个结果再平均”和 legged_gym 的逐环境升降级。本项目已观察到 level_mean / arrive_rate 有约 108 次迭代周期的振荡，阈值判定应基于覆盖至少一个振荡周期的窗口平均，并给升级和降级之间留出死区（t_L < t_H），否则会在两级之间来回跳。
2. **阈值参考值。** 升级：当前级成功率 ≥ 0.8–0.9（legged_gym 80% 跟踪奖励；Florensa R_max = 0.9）。降级：成功率明显偏低时（legged_gym 用“完成不到一半”；Florensa R_min = 0.1）。中间区间是最有学习信号的区域，应让大部分环境停留在这里。
3. **步长以“下一级仍有可观成功率”为界。** 每次提高标准后，若新标准下的成功率直接掉到接近 0，说明步子太大（对应 ABA 的“行为瓦解”），应拆出中间级，而不是等它自己学会。Selfridge 的轨道 4.8→4→3→2 m 是“把一步拆成几小步”的直接示范。
4. **降级与升级同样必要。** ABA“退回上一个近似”和 legged_gym 的 move_down 是同一条规则。每个环境（而不是全局）独立升降级，可以让落后的环境回到能拿到正反馈的级别，符合“始终有可达的正反馈路径”的设计目标。
5. **混合旧级防遗忘。** 到了高级（如 L6–L9）仍按一定比例采样低级任务（参考 Florensa 的 N_old 回放、legged_gym 顶级随机重采样、TSCL 挑“表现下降”的任务）。特别是 L2“无无目的抖动的行走”和 L3“按时到达”这类基础能力，应在高级阶段持续计入奖励或定期回放，监控它们是否退化。
6. **标准里必须包含所有不能放松的维度。** “晚到也算到达”是标准漏掉时间维度。成功判定应同时约束“位置 + 时间窗口 + 姿态就绪”；放宽某一维度做过渡时，应设退场计划（在规定级别恢复），并像 ABA 那样让旧近似（晚到）重新不被强化。
7. **强化尽量即时，但事件奖励必须一次性。** 在击球接触时（而不是落地时）给与回球质量相关的奖励，可缩短信用分配延迟（对应 Skinner 的手按开关、Dorigo 的即时训练者）。但足球“振动”案例说明接触奖励要设成“每个来球最多一次”或做成势函数差，避免高频碰拍刷分。
8. **塑形项用势函数差，量级小于终端惩罚。** 朝落点/就绪位前进的稠密奖励写成 γΦ(s′) − Φ(s)（Φ 可取负的到目标距离或剩余时间内的可达性），并检查“几步塑形奖励之和是否可能抵消跌倒惩罚”（自行车往右摔的教训）。
9. **监控与奖励共现的无关动作。** 迷信实验说明：奖励越密、越频繁，偶然伴随的动作越容易被固化，且固化后消退很慢。对抖动应 (a) 直接度量（动作变化率、关节加速度、静止指令下的关节运动），作为每一级的“不准退化”指标；(b) 用 action_rate / dof_acc / stand_still 一类正则抑制，但逐步加大并观察是否引发新的失败模式（Selfridge 的撞限位教训）；(c) 尽早抑制，不要等高级阶段再纠正。
10. **区分“被奖励强化的抖动”与“结构性抖动”。** Staddon & Simmelhag 提醒：伴随奖励出现的动作不一定由奖励造成。抖动若在去掉相关奖励后仍存在，更可能来自策略噪声、观测噪声或执行器动力学，应走控制/仿真侧的排查，而不是继续加奖励项。

### Gaps
- ADR 的 t_L、t_H、m、Δ、p_b 具体取值在已读部分（论文前 100k 字符）未出现，未核实。
- 关于“提示消退（prompt fading）”如何迁移到 RL（例如逐步撤掉辅助观测、辅助力或参考轨迹）的系统性文献，本次没有检索到可引来源。
- 2023–2026 年的新进展（如用 LLM 自动生成奖励/课程、人形机器人运动-操作课程的最新工作）不在本次检索范围内，未覆盖。
- 上述阈值（0.1/0.8/0.9）来自导航、操作、四足行走任务，是否适合人形击球的稀疏、时序敏感任务未经验证。
