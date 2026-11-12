# 用强化学习训练的球拍运动机器人：预测、击球点、时机、步法、奖励、课程与架构（不含 arXiv 2511.11218 与 2609.31840）

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../分层羽毛球方案文献核查.md)。旧无状态/规则限制与 dt 补偿需按当前 08 决策记录及代码调用链重读；命令提供者已有实现。

> 检索时间：2026-11-04（服务器时间 CST）。核查了 9 个系统 + 3 份框架源码。标"未核实"的条目只来自二手摘要或检索摘要，没有在原文里看到。
> 名词：**端到端**指部署时只有一个（或多个串起来的）神经网络从观测直接出关节动作；**分层**指部署时有"高层决定击球点/技能 + 低层执行"两级；**特权观测（privileged）**指只在仿真里能拿到、只喂给 critic 或教师网络的真值；**蒸馏（distillation）/DAgger**指用教师网络的动作监督学生网络。

## 问题 1：成功的球拍机器人怎样拆分"预测 / 决策 / 控制"，部署时哪些是神经网络？

### Takeaway
所有已核查系统都把**球的轨迹预测做成解析模型（EKF / 带空气阻力的积分）或一个小 MLP 预测器**，再把"击球点 + 剩余时间"作为观测喂给一个**目标条件的全身 RL 策略**；差别只在"选哪个击球点/技能"这一层：ANYmal、PACE、HKU/EngineAI、WATonomous 用解析规则或一个物理定义的目标（固定高度平面、弹起后最高点），HITTER 用解析规划器，DeepMind 和 LATENT 才有真正的高层决策器（DeepMind 是手写策略 + 在线 bandit，LATENT 是神经网络）。和我们最接近的是 **PACE（同为 Booster T1、Isaac Lab、端到端策略 + 小 MLP 预测器，代码开源）**。

### Cited Findings

#### ANYmal-D + DynaArm 羽毛球（ETH，Science Robotics 2025）
- 架构：**一个统一 RL 策略控制全部 18 个驱动（底座腿 + 机械臂）**，非对称 actor-critic；羽毛球预测用带阻力的动力学模型 + EKF（解析）；"A set of configurable rules determines the swing height, velocity, and orientation"（挥拍高度、速度、朝向由可配置规则给出）— [arXiv 2505.22974 HTML](https://arxiv.org/html/2505.22974)
- 击球点与时机：拦截位置和时间来自 EKF 轨迹预测，**挥拍时刻取轨迹穿过某个可配置高度的时刻**；部署时还要求轨迹同时穿过 1.55 m 高的矩形和地面上覆盖发球区的矩形才接受 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- actor 观测含：到拦截的剩余时间、球拍拦截指令、末端到目标的相对位置（底座系）、感知误差；只给 critic 的：距羽毛球发射的时间、距下一球的时间、球拍速度和朝向、剩余目标数 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- 感知：ZED X 双目 60 fps、HSV 颜色分割、Jetson AGX Orin 上 60 Hz；延迟 60–160 ms；EKF 过程噪声 std 2e-3、测量噪声 4e-2、重置时间阈值 0.2 s；训练时用线性回归拟合的"检测概率与位置误差 vs. 距离和角速度"模型模拟感知噪声 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- 频率：策略 100 Hz（dt 0.01 s），状态估计 400 Hz，感知 60 Hz — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- 训练：IsaacGym + legged_gym，N-P3O（带约束的 PPO）；4096 环境；actor/critic MLP (512,256,128) ELU；γ=0.995、λ=0.975；约 7500 轮收敛（单卡 2080Ti 4.81 h），部署用策略训练了 11–22 天；腿部用 actuator network，臂的摩擦/阻尼/armature 用 CMA-ES 辨识；臂电流 8 A 熔断作为约束 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- 结果：真机最长连续 10 拍；指令 19 m/s 时实际峰值挥拍 12.06 m/s；指令 12 m/s 时平均 10.8 m/s、位置误差 0.117 m、时机偏差 0.0108 s；感知回路平均 0.357 s（正文）/0.375 s（附录），最快一次在拦截点算出后 0.367 s 击中；分区域成功率只在图 3A，正文无数字；Unitree G1 人形版只在仿真 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- 代码：论文只提供 Zenodo 数据（DOI 10.5281/zenodo.15242151）和视频，未提代码 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)

#### HITTER 人形乒乓球（UC Berkeley，2025）
- 架构：**分层**——模型化规划器（高层，部署时解析：最小二乘拟合 + 逐步积分的物理模型 + 启发式正/反手选择）+ RL 全身控制器（低层 MLP 512/256/128，PPO，Isaac Lab，零样本上真机）；50 Hz 输出 29 个关节位置目标给 PD — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- 预测：用最近 31 个位置样本二阶多项式最小二乘估速度，每次桌面弹跳清空缓存；飞行模型 a = −k‖v‖v + g（忽略旋转/马格努斯）；弹跳用 diag(Ch, Ch, −Cv)；k、Ch、Cv 用 15 条实录轨迹拟合；在 x = −1.37 m 的虚拟击球平面求击球状态 — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- 击球点/速度：目标出球速度 v_o = (p̂_l − p̂_racket)/Δt + ½gΔt，落点固定为对方半台中心；球拍目标速度由碰撞恢复系数 Cr 解析反推 — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- 低层观测：目标球拍位置与速度、**击球剩余时间 t_strike**、目标底座位置（相对当前底座）、上一步动作；critic 另有身体位姿、底座线速度、剩余时间、参考关节状态 — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- 使用人类动作参考：两段视频录制的正/反手挥拍，经 GVHMR→SMPL、GMR 重定向到机器人，只跟踪上身；不是 AMP，沿用 BeyondMimic/DeepMimic 式跟踪奖励 — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- 结果：真机 26 球回 24 球（回球率 92.3%，击中率 96.2%）；与人对打最长 106 拍；对人类扣杀从对方击球到己方回球 0.42 s；仿真 1000 次中 943 次（94.3%）到达目标 1 cm 内；规划器在击球前 0.5 s 位置误差 < 7.5 cm、击球前 0.3 s 时机误差 < 20 ms — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- 代码：论文未声明，有项目页 humanoid-table-tennis.github.io — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)

#### Google DeepMind "Achieving Human Level Competitive Robot Table Tennis"（2024/2025）
- 硬件：ABB IRB 1100 六轴臂 + 两轴 Festo 龙门（x 4 m、y 2 m）；两台 125 Hz Ximea 相机 + 神经网络感知；MuJoCo 训练 — [arXiv 2408.03906](https://arxiv.org/html/2408.03906)
- 低层：17 个技能策略（LLC：4 发球 + 13 对打，其中正手 11、反手 6；原文数字如此，未自洽核对），每个是约 10k 参数的 dilated-gated CNN（可选 2.8k 参数 FiLM 适配器），输入 8 个时间步的球位置/速度、关节位置和风格 one-hot，**50 Hz 输出 8 个关节速度**，CPU 推理约 3 ms — [arXiv 2408.03906](https://arxiv.org/html/2408.03906)
- 高层（HLC）：学习的正反手风格策略（约 4.5k 参数，冻结 LLC 后训练以最大化落台率）+ 学习的旋转分类器（2 层 MLP，下旋需连续 5 次中 4 次判正）+ 由约 28k 仿真球状态建的 KD 树技能描述表 + 比赛统计 + **5 条手写策略**各提一个候选 + 在线梯度 bandit 更新的 H 值；softmax 后采样一个 LLC — [arXiv 2408.03906](https://arxiv.org/html/2408.03906)
- 训练算法：Blackbox Gradient Sensing（进化策略），**作者说选它而不是 PPO/SAC 是因为动作更平滑、迁移更好**；基础策略约 24 亿仿真步、6000 worker — [arXiv 2408.03906](https://arxiv.org/html/2408.03906)
- 结果：29 名人类，赢 45% 场次（13/29）；对初学者 100%、中级 55%、高级及以上 0% — [arXiv 2408.03906](https://arxiv.org/html/2408.03906)
- 代码：已读的前 100k 字符未提代码，只有项目页 sites.google.com/view/competitive-robot-table-tennis（后 63k 字符未读，**未核实**）— [arXiv 2408.03906](https://arxiv.org/html/2408.03906)

#### PACE：Booster T1 人形乒乓球（Purdue，ICRA 2026）——与我们同一机器人
- 架构：**一个端到端 RL 策略**（actor/critic MLP [512,512,128]，PPO，4096 环境）+ **一个小的学习型击球预测器**（MLP，2 层各 64），预测器输出（弹起后最高点作为目标击球点 p̃_ball）和"预测底座位移"作为 actor 输入；**基于物理的预测器只在训练中用**，提供预测器监督标签和奖励 — [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)
- 预测器训练：训练策略时在线训练，用物理预测器真值做 RMSE 回归，训练轨迹加高斯噪声；约 10 小时仿真球轨迹后 RMSE 约 3 cm — [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)
- actor 观测：底座角速度、底座位置、投影重力、关节位置/速度（各 21）、上一步动作、球位置、朝向向量 (xy)、预测的最高点、预测底座位移；**历史长度 H = 5**；critic 另含物理预测与位移、球线速度、末端位置、**到球时间**、发球与回合进度、触球标志 — [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)
- 动作：21 维残差 q_target = q_nom + α·a（头部 2 自由度不用），q_nom 是右手抬起的站姿；PD 跟踪 — [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)
- 结果：仿真混合发球击中率 97.6%、成功率 94.1%（共 25 万球）；真机 31 球击中 29（93.5%），有效回球 19（61.3%），出球平均 6.9 m/s；消融：actor 去掉预测器几乎回不了球 — [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)
- 代码：https://github.com/purdue-tracelab/TTRL-ICRA2026，MIT 许可，基于 Isaac Lab + LeggedLab + 定制 RSL_RL；README 写测试于 IsaacSim 4.5.0 / Isaac Lab 2.1.0，**IsaacSim 5.0+ 性能显著下降**；预测器权重存在训练 checkpoint 里，play 时用 `--predictor` 加载；README 没说导出是否合成一个 TorchScript — [GitHub README](https://github.com/purdue-tracelab/TTRL-ICRA2026)；会议名称 ICRA 2026 — [项目页](https://engineering.purdue.edu/cdesign/wp/pace/)

#### HKU ArcLab + EngineAI "Learning Human-Like Badminton Skills for Humanoid Robots"（2026）
- 架构：部署时**单个学生策略**（从特权教师用 DAgger 蒸馏），输入本体感受 + 目标（Time-to-Hit、目标击球状态、目标恢复状态）；EKF（解析）从动捕估计羽毛球状态并预测轨迹和最佳击球点；对比基线 E2E-AMP（端到端）、ASE、VQ（分层）都更差 — [arXiv 2602.08370](https://arxiv.org/html/2602.08370)
- 目标信号：**TTH 截断到 [−2, 2] s，正值=准备阶段，负值=恢复阶段**；恢复阶段屏蔽击球目标、接近阶段屏蔽恢复目标（phase masking）；用预生成的不同高度/时刻轨迹把稀疏的动捕击球点扩展成稠密目标体积 — [arXiv 2602.08370](https://arxiv.org/html/2602.08370)
- 使用专家羽毛球动捕 + AMP 判别器（与我们"无额外人类动作数据"约束冲突）— [arXiv 2602.08370](https://arxiv.org/html/2602.08370)
- 频率：物理 200 Hz、策略 50 Hz（与我们一致）；域随机化含 PD 增益 0.9–1.1、**控制延迟 5–30 ms** — [arXiv 2602.08370](https://arxiv.org/html/2602.08370)
- 结果：仿真挑球成功率 easy 0.9516 / hard 0.9153（E2E-AMP 为 0.8586 / 0.7391）；真机 EngineAI PM01，零样本，正手挑球 90%、反手 70%（各 10 次）；真机步法出现**高频碎步**，作者归因于延迟和未建模摩擦；未提代码 — [arXiv 2602.08370](https://arxiv.org/html/2602.08370)

#### LATENT 人形网球（清华/北大/银河通用等，2026）
- 架构：**分层但全是网络**——阶段 1 动作跟踪器（Any2Track）模仿动捕片段；阶段 2 用条件变分信息瓶颈在线蒸馏出隐空间学生（后验编码器、解码到关节动作的解码器、状态条件的可学习先验）；阶段 3 高层策略输出隐动作（围绕先验均值的残差，受 Latent Action Barrier 约束）+ 右手腕直接修正；论文没说部署时是否合成一个网络 — [arXiv 2603.12686](https://arxiv.org/html/2603.12686)
- 观测：机器人状态、全局根位姿、球状态；球速由位置差分 4 帧滑窗平均；**无显式轨迹预测/击球点模块** — [arXiv 2603.12686](https://arxiv.org/html/2603.12686)
- 用约 5 小时网球动作片段动捕（与我们约束冲突）— [arXiv 2603.12686](https://arxiv.org/html/2603.12686)
- 频率：高层与低层 50 Hz，仿真 2000 Hz — [arXiv 2603.12686](https://arxiv.org/html/2603.12686)
- 结果：仿真正手成功率 96.52%（1 万次）；真机 Unitree G1 正手 90.90%、反手 77.78%；去掉球动力学随机化真机正手降到 16.67%，去掉观测噪声正手 50%、反手 0%；纯 PPO 基线不收敛 — [arXiv 2603.12686](https://arxiv.org/html/2603.12686)
- 代码：https://github.com/GalaxyGeneralRobotics/LATENT — [arXiv 2603.12686](https://arxiv.org/html/2603.12686)

#### SMASH 人形乒乓球（2026，只读了摘要）
- 自称第一个**只用机载自我中心视觉**完成连续击球的人形乒乓系统；"modular"、全身协调、用生成模型扩充击球动作作为运动先验；摘要无数字，机器人型号和是否端到端**未核实** — [arXiv 2604.01158](https://arxiv.org/abs/2604.01158)

#### DTG-IRRL 机械臂羽毛球（浙大，Frontiers in Neurorobotics 2025）
- 4 自由度 KirinArm，500 Hz 控制、MuJoCo 1000 Hz；策略 MLP 2×512，PPO（Stable Baselines3），18 维状态；**预测 MLP（2×256）用前 10 帧羽毛球观测预测击球平面 y = 0.25 上的击球点和击球时间** — [PMC12436432](https://pmc.ncbi.nlm.nih.gov/articles/PMC12436432/)
- **动态轨迹生成（DTG）只在训练用**：由 IK 目标角 + 预测击球时间生成 C2 连续的 sigmoid 关节参考轨迹，先模仿（高斯核跟踪奖励），再"松弛"加入稀疏任务奖励（250×击中 + 250×落点）；即**参考动作是解析合成的，不是人类数据** — [PMC12436432](https://pmc.ncbi.nlm.nih.gov/articles/PMC12436432/)
- 结果：真机 60 次击中 90%、落点准确 70%；与 3 名新手平均连续 6 拍；预测在 206 条真实轨迹上位置误差 0.040 m (X) / 0.078 m (Z)、时间误差 0.024 s — [PMC12436432](https://pmc.ncbi.nlm.nih.gov/articles/PMC12436432/)

#### WATonomous（滑铁卢大学）双臂羽毛球接发球博客（2026-10-28）
- 场景：固定底座的双臂（每臂 6 自由度），**MuJoCo Warp + mjlab，1024 环境，rsl_rl PPO**，不是 Isaac Lab；羽毛球为带二次阻力的质点（终端速度 6.75 m/s）；发球 0.9–1.4 s 后到达 — [WATonomous 博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)
- 网络：单臂策略 MLP 61→512→256→128→6，左臂观测镜像共享权重；**50 Hz（20 × 1 ms 物理步）**；观测含 EKF 估计的羽毛球位置/速度、**EKF 状态经阻力模型前推的 8 个点（间隔 0.1 s）的轨迹先验**和不确定度；输出关节位置目标再经限速和低通，"exactly as `joint_command` does on the hardware" — [WATonomous 博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)
- 训练四阶段：特权教师（真值羽毛球状态、拦截点、到拦截时间）6000 轮 → MSE 蒸馏 1500 轮 → 学生 PPO + 特权 critic 6000 轮（部署这个 actor）→ 学生 PPO + 非特权 critic（这个 critic 用来选手臂）— [WATonomous 博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)
- 结果：评测 8192 球击中 97.9%，过网 94.3%，落点中位误差 1.00 m；代码在 humanoid 仓库 `src/simulation/badminton` — [WATonomous 博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)；该 GitHub 页面显示的仓库名为 `WATonomous/pioneer_humanoid`（可能是重命名后的跳转，未核实）— [GitHub](https://github.com/WATonomous/humanoid)

#### 范围外但已定位
- arXiv 2609.31840 的项目页（作者 Jingzhi Cui 等，标"Accepted at CoRL 2026"，三阶段分层 RL，高层输出隐技能码）由另一位研究者负责，这里不展开 — [项目页](https://sunlight02.github.io/humanoid-badminton/)

#### 文献信息（供 BibTeX；作者列表取自 arXiv HTML，标注者需二次核对）
1. Yuntao Ma, Andrei Cramariuc, Farbod Farshidian, Marco Hutter. "Learning coordinated badminton skills for legged manipulators." *Science Robotics* 10(102): eadu3922, 2025. DOI 10.1126/scirobotics.adu3922. arXiv:2505.22974。卷/期/文章号来自检索摘要，**未在期刊页面核实**。项目页 https://sites.google.com/view/legged-racket-sport/home — [arXiv](https://arxiv.org/abs/2505.22974)
2. Zhi Su, Bike Zhang, Nima Rahmanian, Yuman Gao, Qiayuan Liao, Caitlin Regan, Koushil Sreenath, S. Shankar Sastry. "HITTER: A HumanoId Table TEnnis Robot via Hierarchical Planning and Learning." arXiv:2508.21043, 2025（v2 2025-09-04）。发表会议**未核实**（论文页只写 arXiv）— [arXiv](https://arxiv.org/html/2508.21043v2)
3. David B. D'Ambrosio, Saminda Abeyruwan, Laura Graesser, Atil Iscen, Heni Ben Amor, Alex Bewley, Barney J. Reed, Krista Reymann, Leila Takayama, Yuval Tassa, …, Pannag R. Sanketi. "Achieving Human Level Competitive Robot Table Tennis." arXiv:2408.03906, 2024（v3 2025-05-01）。完整作者列表和正式发表会议**未核实** — [arXiv](https://arxiv.org/html/2408.03906)
4. Muqun Hu, Wenxi Chen, Wenjing Li, Falak Mandali, Zijian He, Renhong Zhang, Praveen Krisna, Katherine Christian, Leo Benaharon, Dizhi Ma, Karthik Ramani, Yan Gu. "PACE: Physics Augmentation for Coordinated End-to-end Reinforcement Learning toward Versatile Humanoid Table Tennis." ICRA 2026. arXiv:2509.21690（arXiv 标题为 "Towards Versatile Humanoid Table Tennis: Unified Reinforcement Learning with Prediction Augmentation"）。代码 https://github.com/purdue-tracelab/TTRL-ICRA2026 — [项目页](https://engineering.purdue.edu/cdesign/wp/pace/)
5. Yeke Chen, Shihao Dong, Xiaoyu Ji, Jingkai Sun, Zeren Luo, Liu Zhao, Jiahui Zhang, Wanyue Li, Ji Ma, Bowen Xu, Yimin Han, Xuanyi Li, Yudong Zhao, Liyun Li, Peng Lu. "Learning Human-Like Badminton Skills for Humanoid Robots." arXiv:2602.08370, 2026 — [arXiv](https://arxiv.org/html/2602.08370)
6. Zhikai Zhang, Haofei Lu, Yunrui Lian, Ziqing Chen, Yun Liu, Chenghuai Lin, Han Xue, Zicheng Zeng, Zekun Qi, Shaolin Zheng, Qing Luan, Jingbo Wang, Junliang Xing, He Wang, Li Yi. "Learning Athletic Humanoid Tennis Skills from Imperfect Human Motion Data"（LATENT）. arXiv:2603.12686, 2026 — [arXiv](https://arxiv.org/html/2603.12686)
7. Junli Ren, Yinghui Li, Kai Zhang, Penglin Fu, Haoran Jiang, Yixuan Pan, Guangjun Zeng, Tao Huang, Weizhong Guo, Peng Lu, Tianyu Li, Jingbo Wang, Li Chen, Hongyang Li, Ping Luo. "SMASH: Mastering Scalable Whole-Body Skills for Humanoid Ping-Pong with Egocentric Vision." arXiv:2604.01158, 2026 — [arXiv](https://arxiv.org/abs/2604.01158)
8. Yanyan Yuan, Yucheng Tao, Shaowen Cheng, Yanhong Liang, Yongbin Jin, Hongtao Wang. "Imitation-relaxation reinforcement learning for sparse badminton strikes via dynamic trajectory generation." *Frontiers in Neurorobotics* 19: 1649870, 2025. DOI 10.3389/fnbot.2025.1649870 — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12436432/)
9. Sean（WATonomous Humanoid Team，只署名名字）. "Critic-Oriented Bimanual Badminton Receive in Simulation." 博客，2026-10-28. https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl（BibTeX 用 @misc）— [博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)

### Inferences
- "预测"在部署时可以是解析的（ANYmal、HITTER、HKU、WATonomous 的 EKF），也可以是神经网络（PACE、DTG-IRRL 的小 MLP）；PACE 的消融（去掉预测器几乎回不了球）说明**即使是端到端策略，也需要显式的"预测击球点"输入**，让策略自己从原始球位置历史里推不出来。
- "决策"（选哪一拍、打到哪）在羽毛球系统里几乎都是**弱化的**：ANYmal 用固定高度平面 + 规则，PACE 固定用弹起最高点，HITTER 落点固定对方半台中心。只有 DeepMind 把决策做成复杂的分层系统，而那部分大量手写、带在线状态。
- "控制"全部是神经网络，且全部是**目标条件**的：目标 = 击球点（或球拍位姿/速度）+ 剩余时间（+ 底座目标）。这正对应设计文档里 M1 + M4 的组合；M2/M3 在文献里没有对应的、在部署时运行的独立模块（除 DeepMind）。

### Gaps
- Booster / Unitree 官方乒乓球或羽毛球演示（非论文）没有检索到可核实的技术细节，未覆盖。
- 人形网球除 LATENT 外没有找到其他 RL 工作；SMASH 只读了摘要。
- DeepMind 论文后 63k 字符未读，代码是否开源、HLC 每个子模块的更细节**未核实**。
- 没有找到其他 2024–2026 年四足/人形羽毛球 RL 系统（"Kinetic"、"legged racket" 检索无果），除上述和范围外的 2511.11218、2609.31840。

## 问题 2：它们怎样保持意图稳定（避免目标来回切换）——靠学习、靠规则，还是靠目标信号的设计？

### Takeaway
大多数系统**靠目标信号本身的设计**：目标是球轨迹的确定性函数（穿过固定高度平面的点、弹起后最高点、固定击球平面），随着预测收敛自然稳定；需要"选一个"的地方才用**规则锁存**——DeepMind 每球只决策一次、挥拍中绝不切换技能；WATonomous 用带回差（hysteresis）的阈值 + 0.2 s 截止锁定手臂。没有一个系统靠"学出来的意图保持"。

### Cited Findings
- DeepMind：HLC **事件驱动**，每次对方击球后只决策一次，在触球后 1 个时间步决策（0 步速度估计太差，3 步反应时间不够）；决策前机器人不动；**挥拍中途从不切换 LLC，作者发现切换会导致手臂进入分布外状态**；每一分被切成与单球训练一致的子回合，每个子回合后重置机器人和内部状态 — [arXiv 2408.03906](https://arxiv.org/html/2408.03906)
- DeepMind：旋转分类器判下旋需要连续 5 次中 4 次为正（时间上的多数表决去抖）— [arXiv 2408.03906](https://arxiv.org/html/2408.03906)
- WATonomous：每个 tick 分别构建左右臂观测，用 critic 打分 Δ = V(R) − V(L)；**Δ > m 锁右臂、Δ < −m 锁左臂，m = 1.0；0.2 s 内都没锁就选值高的**；m = 0.5 时中位锁定时间 0.04 s 且击中率不变；把截止改成训练窗口外的 0.3 s 时击中率掉到 85%；训练时每回合随机激活一只手臂并随机延迟 0–0.2 s 才允许动 — [WATonomous 博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)
- ANYmal：击球点由 EKF 预测给出，羽毛球离开视野时**保持最后一次预测的拦截点最多 2 s**；部署时只接受同时穿过 1.55 m 高矩形和地面矩形的轨迹（过滤异常预测）；EKF 重置时间阈值 0.2 s — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- HITTER：规划器每个时间步都用新球位置重算（不锁定），论文没有描述目标锁存或防切换逻辑；但预测误差在击球前 0.5 s 降到 7.5 cm 以下、时机误差在击球前 0.3 s 降到 20 ms 以下（即目标自己收敛）；训练时每次挥拍结束后才重新采样指令（训练中一拍内目标固定）— [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- HKU/EngineAI：用 TTH 符号做相位屏蔽（TTH > 0 只给击球目标，TTH < 0 只给恢复目标），相位由时间信号决定而非状态机 — [arXiv 2602.08370](https://arxiv.org/html/2602.08370)
- PACE：目标击球点定义为"弹起后最高点"，由小 MLP 预测，预测器输入是近期球位置（训练时加噪声）；论文未讨论目标切换 — [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)

### Inferences
- 对羽毛球单打（每球只有一个合理拦截区域、没有左右臂之分），**"目标 = 预测轨迹与某个几何约束的交点"** 已足够稳定；目标切换主要出现在两种情况：(a) 预测器刚开始、球速估计噪声大；(b) 存在多个离散选项（正/反手、头顶/低手、左/右臂）而选择准则在两个选项分数接近时抖动。DeepMind 和 WATonomous 都用"只选一次 / 带回差锁存"解决 (b)。
- DeepMind 的"一拍内绝不切换，否则手臂进入分布外状态"是对 M3"目标保持"需求最直接的经验支持；但它是运行时有状态的规则。
- 在"模型无状态、规则只能放在观测里"的约束下，可以把锁存做进**观测特征**（例如"本球首次稳定的预测击球点"、"上一次锁定的正反手标志"），前提是比赛评测环境会运行我们的观测配置并保留跨步状态——这一点需要对照仓库 `doc/09` 和 `player_cfg.py` 核实，本次没有核实。

### Gaps
- 没有找到任何系统**用学习方法**（例如对目标变化加惩罚）来保持意图的定量证据。
- PACE 是否在部署时对预测器输出做平滑/锁存，论文和 README 都没写，需读代码确认。

## 问题 3：关于"球到之前先就位"、步法、恢复与平滑的奖励/课程细节

### Takeaway
"就位"几乎都用**两类奖励**实现：一是**只在击球时刻（或其附近窗口）给的球拍位姿/速度奖励**（ANYmal 用 δ(t − T) 冲激奖励，HITTER 用短窗口），二是**击球前持续给的"底座/末端接近目标"稠密奖励**（PACE 的底座位置 + 伪速度指令、HITTER 的击球前底座跟踪、WATonomous 的宽窄两档接近奖励、LATENT 的接近奖励）。步法普遍是"涌现"的，没人写专门的步法奖励；恢复只有 HKU/EngineAI 用 TTH < 0 的根位姿跟踪显式处理。课程都很简单：ANYmal 明确不用课程，PACE 不用，HKU 和 WATonomous 用"教师→蒸馏→学生"分阶段。

### Cited Findings
- ANYmal 奖励表（Table S2 系数）：末端位置跟踪 6400、末端朝向跟踪 1200、末端挥拍速度 1200、感知误差 3、面向球网 0.5、**无目标时站立不动 16**、碰撞 −2、关节位置限位 −1、动作变化率 −0.03、关节力矩限位 −1e-3、关节加速度 −1e-6、力矩 −1e-5 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- ANYmal 位置奖励 r_p = δ(t_k − T)·1/(1 + ‖p*_EE − p_EE‖₂/σ_p)，**只在挥拍那一步生效**；感知奖励 r_ε = 1/(1 + ‖p_i − p*_i‖₂) 每步都给；冲击（防跺脚）项为各连杆 z 向加速度平方和 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- ANYmal：**没有专门的步法或就位奖励**，就位来自"到拦截剩余时间"观测 + 位置奖励；FOV 奖励只作为基线 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- ANYmal 回合结构：每回合 6 个挥拍目标、间隔 2 s；**站立环境比例 10%**；平地带 ≤ 0.06 m 起伏；"we did not implement advanced terrain types or curriculum during the training" — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- ANYmal 步法涌现：目标 2.2 m、1.6 s 时出现奔跑（gallop）；0.5 m 时几乎不抬脚；把腿部正则两项缩到 1/3 后近距离目标时底座位移增大 — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- ANYmal 平滑：动作变化率 −0.03；状态相关的动作标准差（N-P3O），**挥拍前熵下降** — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- HITTER：总奖励 = 上身模仿 + 目标跟踪 + 正则，权重未报告；**球拍位置/速度/朝向奖励只在击球附近短窗口生效；底座位置跟踪只在击球前生效**；没有就位、恢复的显式公式；回合 10 s，连续多拍，每拍后均匀采样下一拍类型；无课程；上一步动作放进观测，没有专门的抖动处理 — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- HITTER：仿真中初始距离 0.75 m 以内时平均 0.8 s 内收敛到目标 — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- PACE 接近奖励：末端到预测击球点距离 ‖p_ee − p̂_ball‖；**底座位置相对"预测击球点减去手臂可达偏置"的误差；底座速度相对"与位置误差成正比的伪速度指令"的误差**；这些项在容差内截断，**球飞行末段关闭**；回球奖励：预测落点到对方目标的距离惩罚 + 过网高度奖励；权重论文未给 — [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)
- PACE README：用"仅正手的启发式目标身体位置"作为奖励鼓励提前移动；预测击球点在球到达前引导步法 — [GitHub README](https://github.com/purdue-tracelab/TTRL-ICRA2026)
- PACE 回合：每回合最多 5 次连续发球，摔倒提前终止，机器人从随机位置开始；无课程（列为未来工作）；消融：击球引导奖励在前 4000 次更新加快击中率上升，去掉回球引导奖励则学不会合适的回球速度和朝向 — [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)
- HKU/EngineAI：阶段 2 击球奖励 = exp(−|TTH|/·) 衰减 × 球拍误差加权和（越接近击球时刻权重越大）；阶段 4 改成仅在 |TTH| < ε 时生效的指示函数，并加 r_hit = r_dir·r_speed；**恢复奖励：TTH < 0 时跟踪根位姿，不随时间衰减**；没有专门步法/就位奖励，步法来自教师的接触跟踪项；**发球间隔在阶段 4 随机取 [1, 6] s**，间接鼓励空闲时保持就绪；权重、σ、ε 未报告 — [arXiv 2602.08370](https://arxiv.org/html/2602.08370)
- HKU/EngineAI 课程四阶段：(1) 教师动作跟踪 + 强域随机化 + 外力扰动；(2) DAgger + RL 损失蒸馏学生；(3) RL + AMP 稳定化；(4) 接入物理羽毛球、扩展目标流形、随机发球间隔 — [arXiv 2602.08370](https://arxiv.org/html/2602.08370)
- WATonomous 奖励：触拍面（首次接触一次）+100；**宽接近 σ = 0.8 m 每 tick 到拦截前 +1；窄接近 σ = 0.15 m 每 tick 到拦截前 +5**；回球飞行（击球后每 tick，下限 0）+2；**回球落点在击球瞬间用阻力模型预测、一次性给 +100（预测不过网则 0）**；双臂碰撞 −50/tick；动作变化率 −0.05；关节限位 −5；关节速度 −0.002；作者解释"一个宽度干不了两件事"：宽项从静止拉过来，窄项奖励精确到位 — [WATonomous 博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)
- LATENT 奖励权重：接近球 10.0、落点 30.0、击中 200.0、过网 100.0、球速约束 50.0、球拍速度约束 50.0、骨盆朝前 1.0；正则：下身动作变化率 −1.0、全身动作变化率 −0.5、关节平滑 −2e-6、自碰撞 −10.0 等；终止惩罚：摔倒 −200、漏球 −200、触网 −50、出界 −50、动作风格违规 −50；无步法/就位/恢复专项；去掉 Latent Action Barrier 后成功率 93.12% 但平滑度指标从 25.61 恶化到 37.64 — [arXiv 2603.12686](https://arxiv.org/html/2603.12686)
- DeepMind：基础策略有"在击球开始时朝参考姿态移动"的奖励；初始球状态直接从真实数据集采样，按回球率反比采样各类别（快、慢、上旋、下旋、高吊等）——这是一种按难度自适应的任务分布 — [arXiv 2408.03906](https://arxiv.org/html/2408.03906)
- DTG-IRRL：模仿阶段约 0–15000 回合，松弛阶段约 15000–35000 回合（读图）；权重 ω = [0.4, 0.4, 0.1, 0.1]，原文对应项的顺序有歧义 — [PMC12436432](https://pmc.ncbi.nlm.nih.gov/articles/PMC12436432/)

### Inferences
- "球到之前先就位"在文献里最具体的实现是 **PACE 的"底座位置 + 伪速度指令"**：把"到达击球点下方合适位置"拆成位置误差和"按误差比例给出的期望速度"两项，并在球飞行末段关掉（避免最后时刻为了站位破坏挥拍）。对我们的步法任务可以直接借用，且不需要任何参考动作。
- "击球时刻冲激奖励 + 击球前稠密接近奖励"是共同结构；ANYmal 只靠冲激奖励 + 剩余时间观测也学出了步法，但它的位置奖励系数（6400）比其他项大 2–3 个数量级。
- 恢复/回位：只有 HKU 用"TTH < 0 时跟踪恢复根位姿"显式做；ANYmal 用"无目标时站立不动"（系数 16，10% 站立环境）。设计文档的 RECOVER 段可以用"负 TTH 时的回位奖励"在训练中实现，而不需要部署时的状态机。
- 平滑：PPO 系统都靠动作变化率惩罚（ANYmal −0.03、WATonomous −0.05、LATENT −0.5/−1.0）；WATonomous 在网络外加了限速 + 低通（我们模型内不能加手写滤波，只能靠训练惩罚，或者看比赛的执行器链路是否本身有滤波）；DeepMind 干脆换成 ES 算法求平滑。HKU 在真机上出现高频碎步，说明 50 Hz + 延迟下光靠这些惩罚不一定够。

### Gaps
- PACE、HITTER、HKU 的奖励权重论文里都没给；PACE 代码开源，可从 `t1_tt_config` 读出具体权重（本次未读）。
- 没有找到"球到达前 X ms 必须站定"这类显式时间约束奖励的任何文献。

## 问题 4：WATonomous 关于"事件奖励被乘以控制周期 dt"的说法是否准确，他们用了什么修正？

### Takeaway
**数值上准确、归因不准确**：博客写"rsl_rl multiplies each term by the control period (0.02 s), so a weight of 100 on a one-off event is worth 2.0"，但 rsl_rl 的 PPO 代码根本不乘 dt，真正乘 dt 的是环境侧的奖励管理器（他们用的 mjlab 默认如此，我们用的 Isaac Lab 2.3.2 也如此且没有开关）。博客**没有把它当成问题、也没给修正**，只是把一次性事件的权重设成 +100，并把"落点奖励"提前到击球瞬间用预测结果发放。

### Cited Findings
- 博客原话："rsl_rl multiplies each term by the control period (0.02 s), so a weight of 100 on a one-off event is worth 2.0"；博客未称其为问题，未描述修正；相关设计是"落点奖励在击球瞬间用阻力模型预测发放"，使挥拍立即获得信用而不是几秒后 — [WATonomous 博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)
- rsl_rl `ppo.py` 的 `process_env_step` 只做：复制环境奖励、（启用 RND 时）加内在奖励、超时自举 `rewards += gamma * values * time_outs`；**全文件没有乘 dt** — [rsl_rl ppo.py](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py)
- mjlab `RewardManager.compute()`：`scale = dt if self._scale_by_dt else 1.0`，`value = value * term_cfg.weight * scale`；类文档："By default, rewards are scaled by the environment step duration (dt)."——**mjlab 有 `scale_by_dt` 开关可以关掉** — [mjlab reward_manager.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/managers/reward_manager.py)
- Isaac Lab（main 分支）`RewardManager`：类文档 "The reward manager multiplies the reward term's ``weight`` with the time-step interval ``dt``"；`torch.sum(self._step_reward, dim=1, out=self._reward_buf).mul_(dt)` — [Isaac Lab reward_manager.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/managers/reward_manager.py)
- **本项目服务器上的 Isaac Lab 2.3.2**（`.venv/lib/python3.11/site-packages/isaaclab/source/isaaclab/isaaclab/managers/reward_manager.py`，2026-11-04 用 grep 核实）：第 150 行 `value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * dt`；第 157 行 `self._step_reward[:, term_idx] = value / dt`（逐步日志里再除回 dt）；**grep 结果里没有任何关闭 dt 缩放的开关** — 服务器本地源码（无公开 URL；对应 [Isaac Lab 仓库](https://github.com/isaac-sim/IsaacLab)）

### Inferences
- 在我们的设置（策略 50 Hz，step_dt = 0.02 s）里，一个权重 w 的事件奖励每次发生只贡献 0.02·w；而一个权重 w_d 的稠密项持续 T 秒共贡献 w_d·T。所以 dt 缩放**不改变"事件 vs. 单步稠密项"的比例**，但会让事件奖励相当于"只持续一步的稠密项"——想让一次击中抵得上 1 秒的接近奖励，事件权重要约为稠密权重的 50 倍。WATonomous 的 +100 事件 vs. +1/+5 稠密、LATENT 的击中 200 vs. 接近 10、ANYmal 的 6400 vs. 个位数，量级上都符合这个规律（ANYmal 用的 legged_gym 也按 dt 缩放奖励系数，这一点**本次未在源码中核实**）。
- PPO 对奖励整体缩放基本不敏感（优势通常会归一化），真正要关心的是**各项之间的相对比例**和**值函数的数值范围**；所以"修正"不是必须的，只要在设计权重时把 dt 算进去。若想按"每次事件的真实大小"写权重，Isaac Lab 2.3.2 里只能在奖励函数里自己除以 `env.step_dt`（Isaac Lab 没有 mjlab 那样的开关）——这是推断，未在本项目中试验。
- 因为第 157 行把逐步日志除回了 dt，TensorBoard 里看到的某些奖励曲线可能是"未乘 dt"的数值，而 `Episode_Reward/*`（episode sums）是乘过 dt 的——需要对照本项目实际日志确认，这里**未核实**。

### Gaps
- 没有读 WATonomous `src/simulation/badminton` 代码，无法确认他们是否显式设置 mjlab 的 `scale_by_dt`（博客说法暗示用的是默认值 True）。

## 问题 5：哪些架构模式与我们"无状态、端到端 obs → 23 关节动作、模型内不含手写决策逻辑、不用额外人类动作数据"的约束兼容？

### Takeaway
兼容的主干模式是 **PACE / ANYmal 式"解析或学习的轨迹预测 → 击球点 + 剩余时间作为观测 → 一个目标条件全身策略"**，其中学习型预测器可以和 actor 合进同一个 TorchScript；训练期可以随意使用特权 critic、教师-学生蒸馏、物理预测器给的稠密奖励、解析合成的参考轨迹。不兼容的是 **DeepMind 式运行时高层控制器（手写策略、在线 bandit、比赛统计、事件驱动锁存）**、WATonomous 式带回差的手臂锁存规则（若放在模型内）、以及 HITTER/LATENT/HKU 依赖的人类动作参考数据。设计文档的 M3 状态机（最小保持 80–200 ms、事件触发重规划）在文献里**没有任何一个 PPO 系统在部署时使用**；文献普遍用连续的"剩余时间（带符号）"代替离散相位。

### Cited Findings
- 端到端 + 学习预测器作为 actor 输入、物理预测器只用于训练奖励与监督：PACE（Booster T1，零样本真机）— [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)；预测器权重存在同一 checkpoint 中，导出形式未说明 — [GitHub README](https://github.com/purdue-tracelab/TTRL-ICRA2026)
- 单一统一策略 + 解析 EKF 预测作为观测（剩余时间、拦截指令、相对位置）：ANYmal — [arXiv 2505.22974](https://arxiv.org/html/2505.22974)
- 用带符号的 TTH ∈ [−2, 2] s 编码"准备/恢复"相位，并按符号屏蔽目标：HKU/EngineAI — [arXiv 2602.08370](https://arxiv.org/html/2602.08370)
- 教师（特权观测：真值羽毛球状态、拦截点、拦截时间）→ 蒸馏 → 学生 PPO 只用机器人观测；轨迹先验（EKF 前推 8 点）作为观测：WATonomous — [WATonomous 博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)
- 训练期用解析合成的参考轨迹（IK + sigmoid，按预测击球时刻定时）做模仿，再松弛到稀疏奖励；部署时不用 DTG：DTG-IRRL — [PMC12436432](https://pmc.ncbi.nlm.nih.gov/articles/PMC12436432/)
- 全网络的分层（高层输出隐动作 + 解码器）：LATENT；但需要约 5 小时动捕片段 — [arXiv 2603.12686](https://arxiv.org/html/2603.12686)
- 运行时高层含手写策略、在线更新的 H 值、跨局持久的比赛统计、事件驱动只决策一次：DeepMind — [arXiv 2408.03906](https://arxiv.org/html/2408.03906)
- 运行时用 critic 值差 + 回差阈值 + 截止时间锁定手臂：WATonomous — [WATonomous 博客](https://watonomous.github.io/humanoid-docs/blog/badminton-bimanual-rl)
- 规划器每步解析重算 + 启发式正反手选择 + 人类挥拍参考：HITTER — [arXiv 2508.21043v2](https://arxiv.org/html/2508.21043v2)
- PACE 观测历史长度 H = 5、DeepMind LLC 输入 8 个时间步：这类"历史"在 Isaac Lab 里通常由环境侧观测管理器拼接，不在网络内部 — [arXiv 2509.21690v2](https://arxiv.org/html/2509.21690v2)；[arXiv 2408.03906](https://arxiv.org/html/2408.03906)

### Inferences
以下分类基于上面的证据和本任务给出的约束，是推断：

**直接兼容（模型内全是网络、无状态）**
1. **M1 解析预测作为观测特征**（ANYmal、HITTER、HKU、WATonomous 的做法）：在观测配置里算"预测击球点、剩余时间、预测落点"等，策略只看结果。若需要 EKF 这类跨步状态，要确认比赛评测时我们的观测配置会被执行并保留状态（对照 `doc/09`，**未核实**）；如果不能保留状态，就只能用观测历史（多帧球位置）+ 无状态的解析拟合，或者 PACE 式小 MLP 预测器。
2. **PACE 式"预测器 MLP + actor MLP"合成一个 TorchScript**：两者都是前馈网络，`forward(obs)` 里先算预测再拼接进 actor 输入，符合"复合网络允许"。PACE 是同一机器人、同一框架家族、开源 MIT，是最该先读代码的参照。
3. **M4 目标条件全身策略**：所有系统都是这种形式；目标 = 击球点 + 剩余时间 (+ 底座目标 / 恢复目标)。
4. **训练期规则**：特权 critic、教师-学生蒸馏（WATonomous、HKU）、物理预测器提供的稠密奖励（PACE）、解析合成参考轨迹（DTG-IRRL，不算人类数据）、按回球率反比采样球的分布（DeepMind）、随机发球间隔（HKU）、站立环境比例（ANYmal 10%）。
5. **用连续相位变量代替状态机**：带符号剩余时间 TTH（HKU）、t_strike（HITTER）、time until interception（ANYmal）。把 READY/MOVE/PREPARE/STRIKE/FOLLOW/RECOVER 的划分改成"TTH 区间"并在训练奖励里按区间切换权重，就能保留设计文档的相位语义而不需要部署时状态机。

**有条件兼容（灰色地带，需对照规则确认）**
6. **观测侧锁存**（例如"本球首次稳定的击球点"、"本球选定的正/反手"）：功能上等价于 DeepMind 的"每球只决策一次"和 WATonomous 的锁存，但它本身是手写决策逻辑，只有在"规则可以作为观测配置里的特征"被解释为允许有状态特征时才可行。
7. **M2 学习型战术网络**（输出击球点/落点）：可以作为无状态网络与 M4 合成一个 TorchScript（类似 LATENT 的"高层 + 解码器"结构）；但没有状态就无法实现"最小保持时间"，目标稳定只能来自训练（例如惩罚相邻步目标变化——文献里**没有找到先例**）或目标定义本身的连续性。

**不兼容**
8. DeepMind 式运行时 HLC：手写策略、在线 bandit H 值、跨局比赛统计、KD 树查表——都是模型内（或部署时）的有状态手写决策。
9. 设计文档 M3 的运行时调度器（最小保持 80–200 ms、事件触发重规划）若放在模型里：需要内部计时器和状态，违反"无状态 policy(obs)"。
10. HITTER、LATENT、HKU/EngineAI 的人类动作参考（视频/动捕重定向、AMP）：违反"无额外人类动作参考数据"；但它们的**目标信号设计和奖励门控方式**（击球窗口内才给球拍奖励、击球前才给底座奖励、TTH < 0 给恢复奖励）不依赖人类数据，可以单独借用。
11. 网络外的限速/低通滤波（WATonomous 的 `joint_command`）：若是我们自己写的就不能放进模型；平滑只能靠训练惩罚。

### Gaps
- 比赛评测环境是否运行我们的观测配置、是否允许有状态的观测项（EKF、锁存），需要查仓库 `doc/09` 和比赛规则，本次未查。
- 没有找到任何把"高层 + 低层"两个 PPO 策略合进一个 TorchScript 并在比赛/真机上部署的球拍运动先例；LATENT 的部署形式论文未说明。
- 没有找到"目标保持通过学习实现"的先例，这一点设计文档若采用需自行验证。
