# 两篇人形羽毛球论文核查：BWB（arXiv 2511.11218）与 HBL（arXiv 2609.31840）

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../分层羽毛球方案文献核查.md)。旧无状态/规则限制与 dt 补偿需按当前 08 决策记录及代码调用链重读；命令提供者已有实现。

简称沿用 `doc/调研/笔记/LATENT人形网球论文-羽毛球启示/racket_sports.md`：**BWB** = Liu 等《Humanoid Whole-Body Badminton …》；**HBL** = Cui 等《Humanoid Badminton: Learning Dynamic Racket Skills from Limited Human Motion Data》。全文于 2026-11-04（CST）直接下载 arXiv HTML 全文逐段核对，BWB 的 v1–v4 四个版本都读了，HBL 的 v1、v2 都读了。“推断”一律放在 Inferences 小节。

## 问题 1：两篇论文是否存在？设计文档的概述与原文有哪些出入？

### Takeaway
两篇都存在，arXiv 编号和项目页都对得上。设计文档的大框架基本正确，但有 6 处不准或过时：BWB 现题目已改为 “…via an Annealed Reinforcement Learning Curriculum”；“学会复杂击球”言过其实，原文自认只学到单一类正手动作，击球高度限定在 1.5–1.6 m；BWB 的“统一控制器”在部署时依赖 EKF 外挂预测器；HBL 的第一阶段建立在约 30 分钟人类羽毛球视频动作之上；HBL 第三阶段不是动作层面的风格优化，而是对“潜码–上下文”对做对抗正则；HBL 被 CoRL 2026 接收只有作者自述，没有找到 OpenReview 记录。两篇都没有公开代码。

### Cited Findings

#### BWB：书目信息与版本
- 共 4 个 arXiv 版本：v1 2025-11-14，v2 2025-12-09，v3 2026-04-27，v4 2026-09-14（当前版本）。comments 字段只写了项目页，没有会议或期刊。 — [arXiv abs](https://arxiv.org/abs/2511.11218)
- v1–v3 题为 “Humanoid Whole-Body Badminton via Multi-Stage Reinforcement Learning”，v4 改为 “Humanoid Whole-Body Badminton via an Annealed Reinforcement Learning Curriculum”。 — [v1 HTML](https://arxiv.org/html/2511.11218v1)；[v4 HTML](https://arxiv.org/html/2511.11218v4)
- 作者：arXiv 元数据为 Chenhao Liu、Leyun Jiang、Ningyuan Tian、Yibo Wang、Kairan Yao、Jinchen Fu、Xiaoyu Ren。Ningyuan Tian 从 v4 起才加入（v1 没有）。v4 正文作者栏把 Fu 写成 “Jincheng Fu”，且排在 Yao 之前，与元数据不一致。单位为北京 Phybot Technology Co., Ltd（v1–v3 写明）。 — [arXiv abs](https://arxiv.org/abs/2511.11218)；[v1 HTML](https://arxiv.org/html/2511.11218v1)；[v4 HTML](https://arxiv.org/html/2511.11218v4)
- 项目页仍用旧题目，页上的 “Code” 按钮链接回项目页本身。GitHub 账号 `humanoid-badminton` 下只有项目页仓库（内容为 index.html、static、video 等），没有训练代码或模型。 — [项目页](https://humanoid-badminton.github.io/Humanoid-Whole-Body-Badminton-via-Multi-Stage-Reinforcement-Learning/)；[GitHub 仓库](https://github.com/humanoid-badminton/Humanoid-Whole-Body-Badminton-via-Multi-Stage-Reinforcement-Learning)
- 各版本数字有变化，引用时应以 v4 为准。v1 报告真机出球速度最高 10 m/s、25 次中 24 次成功、平均落点 3.5 m；v2 起改为最高 19.1 m/s、46 次中 42 次成功、约 4 m。 — [v1 HTML §V-D3](https://arxiv.org/html/2511.11218v1)；[v2 HTML §V-D3](https://arxiv.org/html/2511.11218v2)

#### BWB：技术细节
- **平台：** 自研人形机器人 Phybot C1，身高 1.28 m、体重 30 kg、21 自由度：每腿 6（髋 3、膝 1、踝 2）、腰 1、每臂 4（肩 3、肘 1）。100 g 全尺寸球拍用 3D 打印件刚性夹在前臂远端，拍杆垂直于前臂。没有力或触觉传感器。v4 删去了 “Phybot C1” 这个名字，只保留规格。 — [v1 §III](https://arxiv.org/html/2511.11218v1)；[v3 附录 VII-A](https://arxiv.org/html/2511.11218v3)；[v4 §III](https://arxiv.org/html/2511.11218v4)
- **仿真器：** 在 Isaac Gym 中训练，单张 RTX 4090，4096 个并行环境。v1–v3 还提到 MuJoCo（CPU 运行）用于仿真评测。 — [v4 §IV-A1](https://arxiv.org/html/2511.11218v4)；[v1 §V-A](https://arxiv.org/html/2511.11218v1)
- **频率：** 策略 50 Hz，关节 PD 500 Hz，动捕 210 Hz。动捕数据经 Wi-Fi 传输，延迟“几十毫秒（约 1–2 个策略周期）”。 — [v1 §III](https://arxiv.org/html/2511.11218v1)
- **动作：** 21 个关节位置目标，统一动作缩放 0.25，由 PD 跟踪。 — [v4 §IV-A1](https://arxiv.org/html/2511.11218v4)
- **actor 观测（87 维基础观测 + 1470 维历史）：** 正文只给了维数，各项拆分在图 2 里，我从原图读出：底座线速度 3、底座 xy 相对击球点的位置误差 $p_{base,xy}-p^*_{ee,xy}$ 2、底座角速度 3、投影重力 3、底座偏航角 1、关节位置 21、关节速度 21、上一步动作 21、末端（球拍）位置误差 $p_{ee}-p^*_{ee}$ 3、末端姿态四元数 4、目标末端姿态四元数 $q^*_{ee}$ 4、距拦截时间 $t^*$ 1，以及“双历史信息” $H\in\mathbb{R}^{1470}$。前 12 项合计正好 87 维。无预测变体去掉击球目标和时间，改为当前羽毛球位置 3 维加 5 帧历史 15 维。 — [v4 图 2 原图](https://arxiv.org/html/2511.11218v4/figure2_v5.png)；[v4 §IV-A1](https://arxiv.org/html/2511.11218v4)
- **历史：** 引用 Li 等 [IJRR 2025] 的双历史结构，即短期和长期两段历史，堆叠关节位置、速度和动作。v1 写的是“5 帧 + 20 帧”。所有量都在世界坐标系下表示。 — [v1 §IV-A1](https://arxiv.org/html/2511.11218v1)
- **critic（98 维，非对称）：** 非对称 actor-critic 指 critic 能看到 actor 看不到的特权信息。这里 critic 的输入包括无噪声的底座和关节状态、球拍速度，以及“先验知识”：后续两次击球时刻、下一个击球目标、剩余目标数。critic 不用历史。 — [v4 §IV-A1](https://arxiv.org/html/2511.11218v4)；[v4 图 2](https://arxiv.org/html/2511.11218v4/figure2_v5.png)
- **网络与超参数：** actor 和 critic 都是 MLP（512-256-128，ELU），不是循环网络。PPO 超参数：γ=0.99，GAE λ=0.95，自适应学习率，KL 目标 0.01，裁剪 0.2，熵系数 0.01（v3 才列出），控制周期 0.02 s，优化器 AdamW。 — [v3 附录 Table III](https://arxiv.org/html/2511.11218v3)
- **回合设置：** 每回合 6 个挥拍目标（沿用 ETH 的 ANYmal 羽毛球工作 [Ma 等 2025]），用来学习随挥和两拍之间的恢复。 — [v4 §IV-A1](https://arxiv.org/html/2511.11218v4)
- **击球点怎么来（解析，非学习）：** 训练时，用阻力模型 $m\dot v=mg-m\lVert v\rVert v/L$（$L$ 为气动特征长度，取 3.4）积分出 200 万条轨迹，只保留拦截点落在 $x\in[-0.8,0.8]$、$y\in[-1,0.2]$、$z\in[1.5,1.6]$ m 且飞行时间 ≥0.8 s 的 19,685 条；拦截时间大多在 0.8–1.4 s。初速范围：$v_x\sim U(-25,-13)$、$v_y\sim U(-3,3)$、$v_z\sim U(9,18)$ m/s。 — [v1 §IV-B1 与附录 VII-C](https://arxiv.org/html/2511.11218v1)
- **部署时的击球点：** EKF 的状态为 $[x,y,z,v_x,v_y,v_z]$，用与训练相同的动力学向前预测。预测轨迹第一次进入预设拦截盒（v1 写法：第一次下穿 $z=z_{target}$ 平面并线性插值）时，记下位置和时刻作为击球目标，该点的预测速度换算成目标拍面姿态。预测器在发球后 0.36 s 才启动，之后滚动更新。 — [v1 §IV-B2](https://arxiv.org/html/2511.11218v1)；[v4 §IV-B2](https://arxiv.org/html/2511.11218v4)
- **时间预算：** 从发球到击球通常不足 1.0 s，其中前 0.36 s 用于轨迹预测，控制器剩下不到 0.7 s 反应（v1 写的是不到 0.6 s）。 — [v4 §I](https://arxiv.org/html/2511.11218v4)
- **人体动作数据：** 完全不用，没有运动先验，也没有专家示范。 — [v4 摘要](https://arxiv.org/html/2511.11218v4)
- **sim-to-real：** 零样本部署。DR 与观测噪声（Table IV）：摩擦 [0.5,1.0]；每 5 s 推一次，推力最大线速度 0.5、角速度 0.5；底座质心偏移 ±0.08；关节摩擦 [0.01,1.0]；附加惯量 [0.01,0.1]。噪声：关节位置 0.05、关节速度 0.2、线速度 0.2、角速度 0.1、重力 0.1。作者明说“不建模额外延迟”，也不做执行器网络或系统辨识。DR 和噪声只在 S3 打开。 — [v3 §V-C 与附录 Table IV](https://arxiv.org/html/2511.11218v3)；[v4 §IV-A1](https://arxiv.org/html/2511.11218v4)
- **算力：** 三个阶段合计 12.4 h（单张 RTX 4090）。S1 一般 1k 次迭代内收敛；S2 约 20k 次迭代后形成平滑的“引拍–挥拍–恢复”。S3 的时长未给。 — [v1 §IV-A](https://arxiv.org/html/2511.11218v1)；[v3 §IV-A2](https://arxiv.org/html/2511.11218v3)
- **仿真结果（v4 Table II，5 个种子，每种子 20 次击球）：** 成功的定义是位置误差 <0.10 m 且姿态误差 <0.2 rad。完整方法：成功率 94.0±4.9%，位置误差 0.050 m，姿态误差 0.072 rad，有效拍速 4.516 m/s；只测边界击球时成功率 85.0%。另有两台机器人对打，最多连续 21 拍。 — [v4 §V-B1](https://arxiv.org/html/2511.11218v4)
- **真机结果（v4）：** EKF 在击球前 0.6 s 的平均位置误差 <100 mm，到 0.3 s 时为 10 mm；0.6 s 时的时间误差约 20 ms。空挥 71 次：已知目标策略平均误差 2.46 cm，无预测策略 6.71 cm，击球瞬间拍速 5–8 m/s。发球机喂球 46 次：已知目标成功 42 次（91.3%，其余 4 次打在拍框上）；无预测成功 33 次（71.7%，9 次打框、4 次漏接）。出球速度：已知目标最高 19.1 m/s、平均 11.1 m/s；无预测最高 18.1 m/s、平均 8.2 m/s。平均落点距拦截区约 4 m。 — [v4 §V-C](https://arxiv.org/html/2511.11218v4)
- **作者自述的局限：** 学到的击球动作“相对刻板”，主要是单一类正手动作；可拦截区域只是一条窄带，所以长回合多拍做不到；依赖动捕场地。 — [v4 §VI-B](https://arxiv.org/html/2511.11218v4)

#### HBL：书目信息
- 作者 12 人：Jingzhi Cui、Zhexiong Wang、Bangjie Xu、Pengyu Zhao、Youyuan Li、Zhi Su、Peng Ren、Mengdi Xu、Chao Yu、Yi Wu、Luyang Wang、Zhongyu Li。单位：清华、港中文、香港具身智能实验室（Hong Kong Embodied AI Lab）、北京建筑大学、浙大、DeepCybo。v1 2026-09-25，v2 2026-10-19。comments 字段写 “Accepted at the 10th Conference on Robot Learning (CoRL 2026)”。DOI 10.48550/arXiv.2609.31840。 — [arXiv abs](https://arxiv.org/abs/2609.31840)；[v2 HTML](https://arxiv.org/html/2609.31840v2)
- 项目页确为 sunlight02.github.io/humanoid-badminton，论文脚注写明，页面写 “Accepted at CoRL 2026”。页面上只有 arXiv 链接，没有代码链接。GitHub 用户 `sunlight02` 名下的 `humanoid-badminton` 仓库只有 index.html 和 static。 — [项目页](https://sunlight02.github.io/humanoid-badminton/)；[GitHub 仓库](https://github.com/sunlight02/humanoid-badminton)
- v1 与 v2 的实验数字相同，差别只在措辞、参考文献编号和致谢；接触求解的描述从 “MuJoCo native contact solver” 改成了 “MuJoCo Warp physics backend”。 — [v1 HTML](https://arxiv.org/html/2609.31840v1)；[v2 HTML](https://arxiv.org/html/2609.31840v2)

#### HBL：技术细节
- **平台与仿真：** Unitree G1，29 自由度。用 mjlab（基于 MuJoCo Warp）训练和评测。球拍按网面、拍杆、握把分别建碰撞几何，表面摩擦随机。物理 1000 Hz，规划器和低层控制器都是 50 Hz（decimation 20）。 — [v2 §4.1、附录 A.3](https://arxiv.org/html/2609.31840v2)
- **羽毛球模型：** 碰撞时当作 5 g 的球体，飞行用 $\dot v=g-k\lVert v\rVert v$，阻力系数 $k$ 每球随机。每 1.5–2.0 s 从对方场地发一球，每回合 10 s。 — [v2 §4.1、附录 A.3](https://arxiv.org/html/2609.31840v2)
- **结构（两层网络，三个训练阶段）：** 这里的潜码是低层控制器的 8 维条件向量，规划器通过它指挥动作。Stage 1 用 PPO 联合训练技能编码器和低层控制器。编码器输入参考动作、采样的目标、距击球时间和机器人上下文 $\tilde s_t=[s_t,a_{t-1}]$，经 tanh 输出 8 维潜码 $z_t\in[-1,1]^8$。低层控制器 $a_t=\pi_\phi(z_t,\tilde s_t)$ 输出关节位置目标。Stage 2 冻结低层控制器，训练高层规划器 $z_t\sim\pi_\theta(\cdot\mid o_t)$。Stage 3 继续训练规划器，加入判别器给出的风格奖励，低层仍冻结。 — [v2 §3、附录 A.2](https://arxiv.org/html/2609.31840v2)；[方法图](https://arxiv.org/html/2609.31840v2/figures/method_overview_v10.png)
- **网络规模：** 只给了“技能编码器为三层 MLP”。低层控制器、规划器、判别器的结构和尺寸都没给，也没提循环网络。 — [v2 附录 A.2](https://arxiv.org/html/2609.31840v2)
- **规划器观测（没有显式击球点）：** 机器人上下文 $[s_t,a_{t-1}]$；最近 $H=5$ 个羽毛球位置，全局球场系和机器人偏航对齐系各一份；底座位置 3 维；底座朝向（2 维单位向量）。距击球时间只是 Stage 1 编码器的输入，部署时不用。 — [v2 §3.2、附录 A.3](https://arxiv.org/html/2609.31840v2)
- **人体动作数据：** 约 30 分钟人类羽毛球视频，切成不超过 10 s 的片段。先用 GVHMR 从单目视频重建 SMPL 人体，再用 GMR 重定向到 G1，得到参考关节轨迹。每个击球事件人工标注击球帧 $t_k^*$，击球窗口取前后各 2 帧，共 5 帧。 — [v2 §3.1、附录 A.1](https://arxiv.org/html/2609.31840v2)
- **任务随机化的目标采样：** 接触位置在参考球拍位置附近均匀采样，偏移 Δp 为 ±0.10/±0.10/±0.05 m；拍速 3.0–6.0 m/s，偏航在球场前向 ±30° 内；名义俯仰角从接触高度 1.0 m 处的 45° 线性过渡到 2.2 m 处的 0°，再叠加 ±30° 扰动；拍面方向与速度方向的夹角在 30° 以内。参考轨迹本身不改。 — [v2 附录 A.1](https://arxiv.org/html/2609.31840v2)
- **sim-to-real：** 直接部署。动捕提供羽毛球和底座位置，机载传感器提供本体感觉；为安全和动捕可见性撤掉了真球网。DR 范围、延迟、PD 增益、训练时长和算力都没报告。 — [v2 §4.5](https://arxiv.org/html/2609.31840v2)
- **仿真结果（约 1000 次发球；SR = 回到对方有效场区的比例，SR-F/B/J 分别为正手、反手、起跳回球）：** 本文方法 SR 88.3%（F 34.6 / B 32.9 / J 20.8），平均连击 AC 5.98（仿真上限 10）。Direct PPO（关节空间直接学，不用先验）SR 79.0%（F 0.0 / B 25.1 / J 53.9），AC 4.14。AMP SR 84.6%（F 38.4 / B 0.0 / J 46.2），AC 5.06。动作质量（关节加速度 / jerk / 力矩 / JFID）：Direct PPO 59.63 / 26743.64 / 8.09 / 1226.88；AMP 35.48 / 13420.18 / 6.55 / 295.96；本文 34.28 / 19318.24 / 6.13 / 42.61。jerk 是关节加速度的变化率；JFID 是与 Stage 1 rollout 分布的 FID 距离，作者自承只作参考指标。 — [v2 §4.2 Table 1、§4.1](https://arxiv.org/html/2609.31840v2)
- **真机结果：** 20 次人机对打。SR 89.4%（F 60.2 / B 14.2 / J 15.0），平均连击 8.42，最长 23 拍。成功与否由人工看录像标注。 — [v2 §4.5 Table 5](https://arxiv.org/html/2609.31840v2)

#### 设计文档描述逐条对照
- 文档说 BWB 是“三阶段课程（步法、精确挥拍、任务精调）”：**基本正确。** 原文三个阶段为 S1 footwork acquisition、S2 precision-guided swing generation、S3 task-focused refinement。但 v4 把核心思想改称“退火”：课程的目的不是逐步加大难度，而是逐步撤掉辅助塑形目标，让最终的击球目标占主导。S3 也不只是“精调”：撤掉接近奖励和多项步态塑形项，并首次打开 DR 和观测噪声。 — [v4 §I、§IV-A1](https://arxiv.org/html/2511.11218v4)
- 文档说 BWB“单一统一全身控制器能学会复杂击球”：**部分夸大。** 网络确实只有一个 MLP，但部署时需要 EKF 加动捕在外部算出击球目标 $\{p^*,q^*,t^*\}$。去掉 EKF 的无预测变体，成功率在仿真中从 94% 降到 73%，在真机上从 91.3% 降到 71.7%。v4 摘要把这称为“comparable”，与数据不符。“复杂击球”也与作者自述的“单一类正手、相对刻板”以及 1.5–1.6 m 的击球高度带矛盾。 — [v4 §V-B、§V-C、§VI-B](https://arxiv.org/html/2511.11218v4)
- BWB 题目：文档用的是 v1–v3 的旧题目，现题目为 “…via an Annealed Reinforcement Learning Curriculum”，v4 还新增了作者 Ningyuan Tian。 — [arXiv abs](https://arxiv.org/abs/2511.11218)
- 文档说 HBL“先学目标条件技能，再由高层规划网络组合技能，最后做动作风格优化”：**结构正确，但两处不准。** (a) 技能来自约 30 分钟视频重建并重定向的人类动作，用跟踪奖励学成，文档没提这一前提；(b) 第三阶段的判别器输入是“潜码–上下文”对 $(z_t,[s_t,a_{t-1}])$，正样本是 Stage 1 自己的约 1000 万对 rollout，奖励为 $r^{style}=-\log(1-D)$，规划器继续训练而低层冻结。它约束的是规划器怎么用潜码，不是直接在关节轨迹上做 AMP 式风格优化；作者另把 AMP 当作基线做了比较。 — [v2 §3.3、附录 A.4、§4.2](https://arxiv.org/html/2609.31840v2)
- “组合技能”的方式：规划器每个 50 Hz 步输出连续潜码，不是从离散技能库中挑选。PCA 显示正手、反手、起跳三类潜码在触球前 400 ms 还大量重叠，越接近触球分得越开。 — [v2 附录 C.2](https://arxiv.org/html/2609.31840v2)
- 文档说 HBL 为 CoRL 2026：作者在 arXiv comments 和项目页上自述，未找到独立的 OpenReview 记录。 — [arXiv abs](https://arxiv.org/abs/2609.31840)；[项目页](https://sunlight02.github.io/humanoid-badminton/)
- 本地笔记有一处需要更正：`doc/调研/笔记/LATENT人形网球论文-羽毛球启示/racket_sports.md` 推断 BWB“很可能用的是 Booster T1”，但 BWB v1–v3 明写平台为自研的 Phybot C1。 — [v1 §III](https://arxiv.org/html/2511.11218v1)；[v3 附录 VII-A](https://arxiv.org/html/2511.11218v3)

#### 文献条目（供 BibTeX）
- `liu2025humanoid`：Chenhao Liu, Leyun Jiang, Ningyuan Tian, Yibo Wang, Kairan Yao, Jinchen Fu, Xiaoyu Ren（v4 作者栏写作 “Jincheng Fu”）。“Humanoid Whole-Body Badminton via an Annealed Reinforcement Learning Curriculum”，arXiv:2511.11218 [cs.RO]，v1 2025-11-14 / v4 2026-09-14，无正式发表信息。v1–v3 题为 “…via Multi-Stage Reinforcement Learning”。URL https://arxiv.org/abs/2511.11218。`/home/hw/badminton-research/references.bib` 里已有此条，题目与作者和 v4 一致。 — [arXiv abs](https://arxiv.org/abs/2511.11218)
- `cui2026humanoid`：Jingzhi Cui, Zhexiong Wang, Bangjie Xu, Pengyu Zhao, Youyuan Li, Zhi Su, Peng Ren, Mengdi Xu, Chao Yu, Yi Wu, Luyang Wang, Zhongyu Li。“Humanoid Badminton: Learning Dynamic Racket Skills from Limited Human Motion Data”，CoRL 2026（作者自述接收，未见正式论文集），arXiv:2609.31840，DOI 10.48550/arXiv.2609.31840。references.bib 已有此条，用的是 `@inproceedings`；建议在 note 里注明“接收信息未独立核实”。 — [arXiv abs](https://arxiv.org/abs/2609.31840)
- 两文引用的相关工作。以下书目信息照抄自两文的参考文献列表，我没有逐条核对原始出处：
  - Y. Ma, A. Cramariuc, F. Farshidian, M. Hutter, “Learning coordinated badminton skills for legged manipulators”, *Science Robotics* 10(102): eadu3922, 2025（BWB 的羽毛球仿真和击球奖励都来自这篇） — [BWB v4 参考文献 [10]](https://arxiv.org/html/2511.11218v4)
  - Z. Su 等, “HITTER: A humanoid table tennis robot via hierarchical planning and learning”, arXiv:2508.21043, 2025 — [BWB v4 [8]](https://arxiv.org/html/2511.11218v4)
  - M. Hu 等, “Towards versatile humanoid table tennis: unified reinforcement learning with prediction augmentation”, arXiv:2509.21690, 2025 — [BWB v4 [9]](https://arxiv.org/html/2511.11218v4)
  - C. Cohen, B. D. Texier, D. Quéré, C. Clanet, “The physics of badminton”, *New Journal of Physics* 17(6): 063001, 2015 — [BWB v4 [28]](https://arxiv.org/html/2511.11218v4)
  - Z. Li, X. B. Peng, P. Abbeel, S. Levine, G. Berseth, K. Sreenath, “Reinforcement learning for versatile, dynamic, and robust bipedal locomotion control”, *IJRR* 44(5): 840–888, 2025（双历史结构） — [BWB v4 [23]](https://arxiv.org/html/2511.11218v4)
  - L. Pinto 等, “Asymmetric actor critic for image-based robot learning”, RSS 2018 — [BWB v4 [24]](https://arxiv.org/html/2511.11218v4)
  - N. Rudin, D. Hoeller, P. Reist, M. Hutter, “Learning to walk in minutes using massively parallel deep reinforcement learning”, CoRL 2022, pp. 91–100 — [BWB v4 [27]](https://arxiv.org/html/2511.11218v4)
  - Y. Chen 等, “Learning human-like badminton skills for humanoid robots”, arXiv:2602.08370, 2026 — [HBL v2 [14]](https://arxiv.org/html/2609.31840v2)
  - Z. Zhang 等, “Learning athletic humanoid tennis skills from imperfect human motion data”, arXiv:2603.12686, 2026 — [HBL v2 [11]](https://arxiv.org/html/2609.31840v2)
  - K. Zakka, Q. Liao, B. Yi, L. L. Lay, K. Sreenath, P. Abbeel, “mjlab: A lightweight framework for GPU-accelerated robot learning”, arXiv:2601.22074, 2026 — [HBL v2 [24]](https://arxiv.org/html/2609.31840v2)
  - Z. Shen 等, “World-grounded human motion recovery via gravity-view coordinates”（GVHMR）, SIGGRAPH Asia 2024 — [HBL v2 [22]](https://arxiv.org/html/2609.31840v2)
  - J. P. Araujo, Y. Ze, P. Xu, J. Wu, C. K. Liu, “Retargeting matters: General motion retargeting for humanoid motion tracking”（GMR）, ICRA 2026, pp. 6097–6104 — [HBL v2 [16]](https://arxiv.org/html/2609.31840v2)
  - X. B. Peng, Z. Ma, P. Abbeel, S. Levine, A. Kanazawa, “AMP: adversarial motion priors for stylized physics-based character control”, *ACM TOG* 40(4), 2021, doi:10.1145/3450626.3459670 — [HBL v2 [26]](https://arxiv.org/html/2609.31840v2)
  - H. Zhang 等, “Natural humanoid robot locomotion with generative motion prior”（JFID 指标）, IROS 2025, pp. 6622–6629 — [HBL v2 [25]](https://arxiv.org/html/2609.31840v2)

### Inferences
- 设计文档对 HBL 的三阶段描述（目标条件技能 → 规划 → 风格）与 Chen 等 I2I（arXiv 2602.08370：教师跟踪动捕 → 目标条件学生蒸馏 → AMP → 交互精调，见 `racket_sports.md`）也很像，写文档时可能把两篇混在了一起。这只是猜测，但两篇都依赖人体动作数据，这一点不受影响。
- BWB 的机器人构型（每腿 6、腰 1、每臂 4、30 kg）与 Booster T1 去掉两个头部关节后相同，但机器人本身不是 T1。把它的结论迁移到 T1，靠的是构型相似，不是同一台机器人。

### Gaps
- HBL 是否被 CoRL 2026 正式收录：只有作者自述。我用论文题目加 “CoRL 2026”“OpenReview” 搜索网页，结果里没有 OpenReview 条目，也没有 CoRL 2026 的录用名单；也没有直接打开 OpenReview 站内检索。
- BWB 的 1470 维历史如何构成：按“21 关节 ×（位置、速度、动作）×（5+20 帧）”算是 1575，不是 1470，原文没有解释。critic 98 维的逐项拆分也未列出。
- HBL 低层控制器、规划器、判别器的网络尺寸，$w_{reg}$、$w_{style}$ 和各奖励组权重，训练时长和算力，DR 与延迟设置，都没有报告。

## 问题 2：两篇的课程和奖励具体是什么？步法和挥拍靠什么共存？

### Takeaway
BWB 只训练一个策略，分三步走：S1 只练走到目标附近，S2 加上权重 4000、只在击球时刻生效的稀疏击球奖励，并把容差从宽逐步收紧，S3 撤掉步态塑形项。跳过 S1，训练完全失败（成功率 0%）。HBL 把动作质量放进低层技能（人体动作跟踪），把任务放进规划器，风格正则等任务能力形成后才加；一开始就加，成功率从 88.3% 掉到 55.9%。两篇的共同经验：彼此冲突的目标要按时间分开引入，先学会一个再加另一个。

### Cited Findings
- **BWB S1（只练步法）：** 主奖励 $r_{track}=\exp(-4\max(d-0.3,0))$，其中 $d$ 是底座到击球点 $p^*_{ee}$ 的水平距离，进入 0.3 m 以内即满分。另加双足行走的风格塑形：底座高度与姿态、腾空/触地时间、触地速度、抬脚高度、足部姿态、禁止双脚同时腾空、步态对称，以及面朝球网。 — [v4 §IV-A2](https://arxiv.org/html/2511.11218v4)
- **BWB 各阶段奖励权重（v3 附录 Table V，最后一个带附录的版本）：**
  - S1 的 $r_{loco}$：base_height 5，base_ang_vel_xy −10，base_orientation −50，contact_no_vel −10，feet_orientation 10，feet_no_fly −2，feet_height 10，feet_distance 2，air_time & land_time −500，sym_contact_forces 1，sym_step −5，face_the_net 8，target_approach 30。
  - S1 的 $r_{global}$：action_rate −0.8，dof_pos_limit −30，dof_vel_limit −0.1，dof_torque_limit −0.1，dof_acc −5e-5，dof_vel −1e-3，dof_torque −1e-4，momentum_positive 5。
  - S2：face_the_net 降到 5，target_approach 降到 15；新增 $r_{swing}$ 4000、$r_{y\text{-align}}$ 5、$r_{hold}$ 10、energy −0.01、collision −10。
  - S3：删去 feet_height、feet_distance、sym_contact_forces、sym_step、target_approach，dof_torque_limit 从 −0.1 改为 −0.5，击球项和其余正则项不变。
  - 原文没有说明各项的函数形式和符号约定，比如 air_time 一项为何是 −500。

  — [v3 附录 Table V](https://arxiv.org/html/2511.11218v3)
- v1 的表与 v3 有差异：v1 还有 base_acc 1；把 no_fly 记为 +2；momentum_positive 归在 $r_{loco}$；S2 的 joint_torque_limit 已是 −0.5；S3 的 face_the_net 是 8。 — [v1 附录 Table V](https://arxiv.org/html/2511.11218v1)
- **BWB 击球奖励（只在 $t=t^*$ 时刻生效，每回合触发 6 次）：** $r_{swing}=\exp(-e_{pos}^2/\sigma_p)\exp(-e_{ori}/\sigma_r)+0.3\,r_v$，其中 $r_v=1-\exp(-\max(0,v_{ee}\cdot n^*)/\sigma_v)$。位置与姿态误差相乘耦合，作者称这比把两项分开（Ma 等的做法）更准。$\sigma_p$ 从 2.0 收紧到 0.1，$\sigma_r$ 从 8.0 收紧到 1.0；$\sigma_v=3.0$ 固定，此时 5 m/s 的挥拍能拿到速度项的 80% 以上。$n^*$ 的方向在 v1 是目标姿态的负 z 轴，在 v4 是 z 轴。 — [v4 §IV-A2](https://arxiv.org/html/2511.11218v4)；[v1 §IV-A2](https://arxiv.org/html/2511.11218v1)
- **BWB 风格项：** $r_{y\text{-align}}=(\hat y_{ee}^\top\hat y_{world})^2$，让球拍短边对齐世界 y 轴，作者称这会引出“先引拍、再沿引拍反方向挥出”的完整动力链。$r_{hold}=-\sum_{j\in arm}(q_j-q_j^{hold})^2$，在没有发球时奖励手臂保持持拍姿态。 — [v1 §IV-A2 Eq.(3)(4)](https://arxiv.org/html/2511.11218v1)
- **BWB 阶段切换：** 观测和动作空间在各阶段保持不变；当前阶段的主目标收敛后，从检查点接着训下一阶段。 — [v4 §IV-A1](https://arxiv.org/html/2511.11218v4)
- **BWB 课程消融（v4 Table II）：**
  - 去掉 S1：在第一次击球之前就终止，成功率 0%。
  - 去掉 S1 并降低熵系数：能学会击球，但成功率只有 61.0%，拍速 3.34 m/s，平滑度指标（关节加速度）12.78。
  - 去掉 S2：成功率 95.0%、拍速 5.02 m/s，看似更好，但关节加速度 9.94、能量 2.73，都高于完整方法；边界击球只有 82%（完整方法 85%）。
  - 去掉 S3：成功率 94.0%，但关节加速度 10.96、力矩 4.48、能量 3.28，完整方法分别为 8.34、3.86、2.39。

  — [v4 §V-B2](https://arxiv.org/html/2511.11218v4)
- **BWB 自己对步法与挥拍冲突的解释：** 从零同时优化步法和击球，探索空间过大，而且两个目标的梯度互相冲突。撤掉步态塑形项是为了减少它对击球目标的梯度干扰。 — [v4 §V-B2、§IV-A2](https://arxiv.org/html/2511.11218v4)
- **BWB 不给底座位置指令：** 策略只收到拦截目标，自己协调全身。近目标时先小步修正再引拍；远目标或时间紧时，大跨步和引拍同时开始。这些不是手写规则，是训练中自发出现的。 — [v4 §I、§VI-A](https://arxiv.org/html/2511.11218v4)
- **HBL Stage 1 奖励：** $r_t=\mathbb{I}[t\notin\mathcal{W}]r^{track}+\mathbb{I}[t\in\mathcal{W}]r^{target}+w_{reg}r^{reg}$，$\mathcal{W}$ 为击球窗口。窗口外跟踪全身参考动作（根位置与姿态、根线速度、关节位置、相对刚体位姿、刚体线速度与角速度）；窗口内匹配采样目标的球拍位置、线速度和拍面方向；正则项惩罚动作突变、关节超限、自碰撞和过快踏步。 — [v2 附录 A.2](https://arxiv.org/html/2609.31840v2)
- **HBL 规划器奖励（只有定性描述，没有权重）：**
  - 击球前：与来球横向对齐，缩小球拍到羽毛球的距离，使球拍速度方向对准可行的击球方向。
  - 击球瞬间：第一次触球时，拍速足够、拍面对准期望的回球方向。
  - 击球后：回球飞向对方场地且前向速度足够。
  - 起跳：高球时鼓励高点空中击球，惩罚不必要的起跳。
  - 正则：躯干直立、身体高度，惩罚触球时间过长、动作突变、关节超限、自碰撞和过快踏步。

  — [v2 附录 A.3 Table 6](https://arxiv.org/html/2609.31840v2)
- **HBL 分阶段消融：** 规划器从一开始就同时用任务奖励和风格奖励，SR 只有 55.9%（F 55.1 / B 0.0 / J 0.8），AC 2.42；分阶段为 88.3%。去掉任务随机化增广（只跟踪原始参考），SR 57.0%，反手 0%。 — [v2 §4.3 Table 2、§4.4 Table 3](https://arxiv.org/html/2609.31840v2)

### Inferences
- BWB 中让步法和挥拍共存的具体做法：(1) 同一网络、同一观测，从检查点接着训；(2) S2 不撤步法项，只把接近奖励减半（30→15），避免遗忘；(3) 击球奖励权重（4000）远大于其他项，但只在 6 个击球时刻触发；(4) 等击球学会以后（S3）再撤掉与击球冲突的步态项。我们现在的步法课程相当于 S1，下一步按 S2、S3 的顺序加击球、再撤塑形项，与 BWB 的证据一致。
- BWB 的“容差退火”（$\sigma$ 从宽到严）和“奖励退火”（撤塑形项）是两条独立的机制，可以分开移植。

### Gaps
- BWB 的 $\sigma$ 收紧按迭代数还是按成功率调度、S3 训多久，原文都没有给。
- BWB 各 $r_{loco}$ 项的公式（如 air_time & land_time、momentum_positive、contact_no_vel）没有定义，只能按名字猜是 legged_gym 的常见项。
- HBL 所有奖励权重都未公开。

## 问题 3：两篇怎样让机器人在球到之前就位，又不抖？

### Takeaway
两篇都**没有**“击球前若干秒必须到位且静止”这类奖励。BWB 的就位靠 S1、S2 的稠密接近奖励（水平距离 0.3 m 内满分）加上击球时刻的稀疏奖励；待机时机器人**原地踏步**、球拍举在身前，并不站定。抑制抖动在 BWB 中靠 action_rate、关节加速度、力矩、能量等惩罚，以及 S3 撤掉塑形项（关节加速度降了 30% 以上）；在 HBL 中靠人体动作潜空间和判别器正则。HBL 的数据也显示，不用任何先验的 Direct PPO 抖动最严重（jerk 最高）。

### Cited Findings
- BWB 待机时“持续原地踏步，球拍举在身前”。一旦发球，就一边迈接近步一边引拍；击球后做恢复动作。 — [v2 附录 VII-F](https://arxiv.org/html/2511.11218v2)；[v3 同节](https://arxiv.org/html/2511.11218v3)
- BWB 在没有发球时用 $r_{hold}$（权重 10）把手臂拉回持拍姿态，作者称这提高了部署时的稳定性和可恢复性。 — [v1 §IV-A2](https://arxiv.org/html/2511.11218v1)；[v3 Table V](https://arxiv.org/html/2511.11218v3)
- BWB 击球前的动作时序：击球前约 0.1 s，支撑腿的髋俯仰、膝、踝俯仰力矩出现明显峰值，比无来球时原地踏步大得多，即策略学会了击球前蹬地。快速挥拍时，不持拍的手臂向反方向摆动，抵消角动量。 — [v4 §VI-A](https://arxiv.org/html/2511.11218v4)
- BWB 在两拍之间会回到场地中右侧附近，作者认为这反映了目标采样的分布。 — [v1 §VI-A](https://arxiv.org/html/2511.11218v1)
- BWB 去掉 S3 后，平滑度（关节加速度）从 8.343 升到 10.956，能量从 2.392 升到 3.281。作者称 S3 让关节加速度和能量下降 30% 以上、力矩下降 16%。 — [v4 §V-B2 Table II](https://arxiv.org/html/2511.11218v4)
- BWB 全程使用的正则项：action_rate −0.8、dof_acc −5e-5、dof_vel −1e-3、dof_torque −1e-4；S2 起另加 energy −0.01、collision −10。 — [v3 Table V](https://arxiv.org/html/2511.11218v3)
- HBL 的出发点之一：纯任务驱动的 RL“可能产生抖动或不自然的动作”。 — [v2 §1](https://arxiv.org/html/2609.31840v2)
- HBL 的 jerk 对比：Direct PPO 26743.64，Stage 2 规划器 23125.80，加 Stage 3 判别器正则后 19318.24，AMP 13420.18（四者中最低）。 — [v2 Table 1、Table 4](https://arxiv.org/html/2609.31840v2)
- HBL 规划器的击球前奖励是“与来球横向对齐、缩小球拍到羽毛球的距离”，正则组惩罚“过快踏步”，Stage 1 也有同样的惩罚项。 — [v2 附录 A.2、A.3](https://arxiv.org/html/2609.31840v2)

### Inferences
- 我们的“准备窗口”（击球前 0.25 s 起要求在目标内、静止、着地、直立）在两篇里都找不到对应。BWB 的做法相反：待机时原地踏步，击球前 0.1 s 主动蹬地。如果“静止”定义得太严（比如要求脚速接近零），可能与击球前蹬地、迈步加引拍同步进行的动作冲突。建议核对准备窗口的“静止”项是否与击球所需的蹬地互相矛盾。这一点没有实验验证。
- BWB 在 S3 撤掉接近奖励后性能没有下降（成功率 94% → 94%）。可以推测：击球学会以后，就位行为由击球奖励维持。我们的准备窗口也可以作为辅助目标，在击球奖励成熟后逐步退火，而不是一直保留。
- 抖动方面，BWB 的经验是“正则项保持不变，撤掉相互冲突的塑形项”反而更平滑：S3 中能量、加速度都下降。这说明部分抖动来自塑形项之间的冲突，不只是正则不够。

### Gaps
- 两篇都没有报告击球前机器人到位的时间分布，也没有站稳指标。
- BWB 原地踏步源于哪一项奖励（air_time 一类），原文没有分析。

## 问题 4：不用人体动作数据，我们能直接复用什么？哪些与比赛约束冲突？

### Takeaway
BWB 几乎可以整体借鉴：它不用人体数据，单一 MLP 输出关节位置目标，50 Hz，构型与 T1 接近；其“目标已知”观测与我们在 player_cfg 里算解析预报的做法同构，而且有消融支持（目标已知 94%，无预测 73%）。它与我们约束冲突的地方只有两处：作者不建模延迟，我们的 10–40 ms 延迟是比赛固定的；1470 维历史需要观测管线支持堆叠。HBL 的分层结构本身（规划器 + 冻结的低层控制器，都是神经网络）可以合成一个 TorchScript，但它的低层技能来自人类视频，与“不用人体数据”冲突，不能直接用；能借用的是目标随机化的采样分布、分阶段加正则的经验，以及“用自己 rollout 当正样本”的判别器思路。

### Cited Findings
- BWB 不用运动先验或专家示范，策略只输入拦截目标，不输入底座目标。 — [v4 摘要、§I](https://arxiv.org/html/2511.11218v4)
- BWB 的目标已知策略与无预测策略只在观测上不同。无预测版的仿真成功率 73.0%、真机 71.7%，目标已知版分别为 94.0% 和 91.3%。作者把差距主要归因于“击球时刻的模糊性”。 — [v4 §V-B3、§V-C3](https://arxiv.org/html/2511.11218v4)
- BWB 的 critic 能看到后续两次击球时刻、下一个击球目标和剩余目标数，actor 只用可部署的观测。 — [v4 §IV-A1](https://arxiv.org/html/2511.11218v4)
- BWB 不建模额外延迟，而动捕链路的实际延迟约 1–2 个策略周期。 — [v1 §III、§V-C](https://arxiv.org/html/2511.11218v1)
- BWB 的拦截高度带是 $z\in[1.5,1.6]$ m（机器人身高 1.28 m），作者把“可拦截区域窄”列为不能长回合对打的主要原因。 — [v4 §IV-B1、§VI-B](https://arxiv.org/html/2511.11218v4)
- BWB v1 的未来工作：在全身控制器之上用自我对弈训练高层策略，决定拦截点、挥拍时机和拍面朝向，把全身控制器当作运动原语调用。 — [v1 §VI-B](https://arxiv.org/html/2511.11218v1)
- HBL 部署时运行的只有规划器加冻结的低层控制器（输入为潜码和机器人上下文）。技能编码器要用参考动作，只在 Stage 1 用；判别器只在 Stage 3 训练时用。 — [v2 §3](https://arxiv.org/html/2609.31840v2)；[方法图](https://arxiv.org/html/2609.31840v2/figures/method_overview_v10.png)
- HBL Stage 1 的技能来自约 30 分钟视频，经 GVHMR 重建、GMR 重定向得到的人类动作，并用全身跟踪奖励训练。 — [v2 附录 A.1、A.2](https://arxiv.org/html/2609.31840v2)
- HBL 中不用人体数据的 Direct PPO 基线：仿真 SR 79.0%，正手 0%，jerk 和力矩最高。 — [v2 Table 1](https://arxiv.org/html/2609.31840v2)
- HBL Stage 3 判别器的正样本来自 Stage 1 自己的 rollout（约 1000 万对潜码–上下文），用二元交叉熵训练（正标签目标 0.9），并对正样本加系数 1.0 的梯度惩罚。 — [v2 附录 A.4](https://arxiv.org/html/2609.31840v2)
- HBL 规划器同时看全局球场系和机器人偏航对齐系的 5 帧羽毛球位置。 — [v2 附录 A.3](https://arxiv.org/html/2609.31840v2)
- HBL 目标随机化范围的敏感性：范围从 0.5× 增到 2×，击球位置误差从 7.1 cm 增到 8.3 cm，速度误差从 0.89 m/s 增到 1.94 m/s，窗口外的跟踪误差几乎不变（0.89–0.90，单位未注明）。 — [v2 附录 C.1](https://arxiv.org/html/2609.31840v2)

### Inferences
**可以直接复用（不需要人体数据，也不违反“端到端、无手写决策”的约束）：**
1. BWB 的三阶段退火课程和奖励骨架：S2 的击球时刻稀疏奖励（位置、姿态相乘耦合，加 0.3 倍拍速项）、$\sigma$ 收紧（2.0→0.1，8.0→1.0）、y 轴对齐项、无来球时的持拍姿态项、S3 撤塑形项并加 DR。这些都只作用于训练期。
2. BWB 的每回合 6 个目标，加上带“先验知识”的非对称 critic（下两次击球时刻、下一个目标、剩余目标数）。critic 不导出，所以不受 player_cfg 同步约束。
3. 观测设计：BWB 把“目标位置误差 $p_{ee}-p^*$、底座 xy 相对击球点的误差、目标拍面四元数、距拦截时间”都放进观测。我们已经有 RK4 预报的击球点和剩余时间，可以对照补上拍面目标（BWB 由预测的来球速度方向构造）和“球拍到击球点的误差”。这些都在 player_cfg 里计算，属于观测特征，不算模型内的手写逻辑。改观测时要同步训练环境和 player_cfg（doc/09）。
4. 从 HBL 借的：目标采样分布（附录 A.1：拍速 3–6 m/s，俯仰随高度插值）可以给我们自己的目标条件击球训练用，与参考动作无关；“先拿到任务能力，再加风格或平滑正则”的顺序也可以借，HBL 的消融显示过早正则会让 SR 从 88.3% 掉到 55.9%。

**冲突或需要改造的地方：**
1. HBL 的 Stage 1 依赖人类视频动作，用户不接受。不用人体数据时，可以改为“纯 RL、任务随机化的目标条件低层控制器”（本质上就是 BWB 式控制器），再在上面训规划器，两个网络合成一个 TorchScript（比赛允许）。但 HBL 没有做这个对照，Direct PPO 和去掉增广的消融都不等于这个配置，效果未知。
2. HBL 的判别器正则在机制上不需要人体数据（正样本是自己的 rollout），但它的价值来自 Stage 1 的人体先验分布。换成我们自己某个平滑策略的 rollout 当正样本，是否还能降低抖动，没有证据。
3. BWB 的 EKF 是部署时网络外部的有状态模块。我们对应的解析预报写在 player_cfg 的观测函数里：如果比赛给的是真实羽毛球状态，就不需要滤波器；需要的话，滤波器的状态放在观测管线里，不放进模型。这一点要按比赛接口确认。
4. 1470 维双历史（BWB）和 5 帧羽毛球历史（HBL）都要求观测里带历史帧。我们的模型必须无状态，历史只能由 player_cfg 的观测管线堆叠提供，需要确认比赛调用方式允许观测项自带历史缓存。
5. 延迟：BWB 不建模延迟仍能零样本迁移，但我们的评测环境固定有 10–40 ms 随机延迟，训练中必须保留，不能照搬 BWB 的“不建模”。BWB 的 PD 频率（500 Hz）和增益是它自己的硬件，比赛 PD 固定，不能迁移。
6. 拦截高度带：BWB 的 1.5–1.6 m 是为 1.28 m 的机器人选的。T1 更矮（本地笔记记为 1.18 m，来源 T1-Striker），而单打需要覆盖全场，照搬窄带会重现 BWB 自承的“可拦截区域太窄”问题。

### Gaps
- BWB 和 HBL 都没有在“执行器延迟随机化”条件下训练或评测，延迟对击球时刻精度的影响没有数据。
- HBL 没有给出“纯 RL 低层技能 + 规划器”的对照，所以“去掉人体数据的分层方案”是否优于 BWB 式单一策略，没有直接证据。
- 我们的比赛接口能否在 player_cfg 观测里保留多帧历史（无状态模型的前提），要查 doc/09 和比赛评测代码确认，本次没有核查。
