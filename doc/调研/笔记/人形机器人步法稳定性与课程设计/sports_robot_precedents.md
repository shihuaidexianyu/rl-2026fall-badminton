# 体育类机器人先例：移动、时机、站位与稳定性怎么训练（面向人形羽毛球步法）

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../人形机器人步法稳定性与课程设计.md)。人体经验律和 LIP/刚腿模型只在各自假设下成立，不能作为 T1 的硬速度或稳定边界。

说明：每条事实后附来源。结果都注明是仿真还是真机。只见于搜索摘要、新闻稿或二手摘要的说法标"未核实"。权重照原文抄录。legged_gym / Isaac Lab 一般会把 reward scale 再乘 dt，原文没说的我没有换算。多数论文没公开完整权重表，缺的放在各节 Gaps 里。调研时间 2026-11-04。

## 1. ANYmal 羽毛球（Ma, Cramariuc, Farshidian, Hutter；ETH；Science Robotics 2025）：移动和站位怎么训练

### Takeaway
ANYmal 没有显式的基座位置或速度命令。actor 观测"预测的球拍拦截指令（位置、速度、姿态）+ 距拦截的剩余时间"；主任务奖励只在击球那一步发，而且很大（6400/1200/1200）。步法完全是涌现的：距离近就不迈步，远就高频小步，时间紧就跨一大步，够不到就不乱动。稳定性和"准备姿态"靠三样东西："无目标时站定"（权重 16）、各种正则、约束 RL（机械臂总电流 < 8 A）。结果是真机：最长 10 连击。

### Cited Findings
- 论文 arXiv 2505.22974，期刊版 Science Robotics 10, eadu3922 (2025)。一个 RL 策略控制全部驱动，包括视觉追球和挥拍。真机完全靠机载感知和计算 — [arXiv abs](https://arxiv.org/abs/2505.22974)
- 动作：一个策略输出全部 18 个驱动的关节位置指令。训练 dt = 0.01 s，部署 100 Hz；状态估计 400 Hz，感知异步 60 Hz — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- actor 观测：相机坐标系下的球位置、检测标志、预测的拦截指令（球拍位置、速度、姿态），以及 "time until the interception"（距拦截的剩余时间，即 time-to-go）；还有末端到目标的相对位置（基座系）和上一步动作。critic 额外看到"下一个球的剩余时间"和下一个目标的位置、速度、姿态（asymmetric actor-critic，即 critic 可以看 actor 看不到的特权信息）— [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 击球点选择：预测轨迹必须穿过两个矩形（地面高度的发球区，以及 1.55 m 高的同一区域）才算有效；轨迹穿过一个可配置高度的时刻定为挥拍时刻。训练中拦截高度取 0.9–1.4 m，真机评测取基座以上 1.25 m — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 每个 episode 有 6 个击球目标，相隔 2 s。训练轨迹初值：x∈U(6,7)，y∈U(−2,2)，z∈U(−0.5,2.5) m；vx∈U(−19,−13)，vy∈U(−3,3)，vz∈U(9,15) m/s，设计目的是让来球起点在对方场地中心附近 — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 球的动力学：m dv/dt = mg − m‖v‖v/L，气动长度 L = 4.1 m。训练和部署用同一个 EKF（过程噪声 std 2e-3，测量噪声 4e-2）。球出视野后，最后一次拦截估计最多保留 2 s — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 奖励（Table S2）：EE position tracking 6400、EE orientation tracking 1200、EE swing velocity 1200。这三项只在挥拍时刻发，形式为 δ(t_k−T)·1/(1+误差/σ)。其余各项：perception error 3（稠密，r = 1/(1+‖p_i−p_i*‖)，即 EKF 估计误差越小越好）；face the net 0.5；torques −1e-5；joint acceleration −1e-6；action rate −0.03；collision −2；joint position limit −1；joint torque limit −1e-3；**stand still if no target 16**，r_stand = exp(−|q−q*|/(σ·N_joints))，只在没有来球的环境里用，σ 未给 — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 冲击（stomping）惩罚 r_impact = Σ_links ‖a_z,link‖²，惩罚各连杆的竖直加速度；Table S2 没给它的权重。论文没有单独的 upright、基座姿态、足部接触或"停住"奖励 — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 约束 RL 用 N-P3O（带约束的 PPO 变体），约束是机械臂总电流 |I_total| < 8 A；力矩和速度限位只用软惩罚。不加这个约束的基线"即使有软的过流惩罚，仍然违反约束" — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 主动感知：主策略用 EKF 误差奖励，不用显式的视野（FOV）奖励。FOV 奖励基线的机械功率更高。一个例子中，主动感知让机器人多看到 0.10 s 的球 — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 感知噪声模型：检测概率和位置误差按球距、角速度做线性回归，以是否在视野内为条件。数据来自动捕跟踪的相机拍摄固定的球 — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 域随机化（DR）：摩擦、基座质量、偶发推搡、机械臂动力学。地面接近平地（最大高差 0.06 m），**没有课程**。关节摩擦、阻尼、armature 用 CMA-ES 辨识 — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 训练规模：IsaacGym + legged_gym，4096 个环境；actor/critic 都是 MLP (512,256,128)，ELU；γ=0.995，λ=0.975。约 7500 iterations 接近最大奖励（单张 RTX 2080Ti 约 4.81 h）。但原文又写 "For deployment, the policy was usually trained for 11 - 22 days for better convergence." — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 涌现的步法（按图描述）：
  - 0.5 m：不迈步，只抬腿调整朝向；
  - 1.5 m：不规则步态；
  - 2.2 m：挥拍前出现类似 gallop 的高频步态，右腿有一段长腾空；
  - 时间紧（0.8 s）：高频踏步加右后腿一大步；
  - 不可达（0.4 s）：够不到，但"避免过度的基座运动"；
  - 每次击球后自己回到场地中心附近，回到 stance posture；挥拍后约 1 s 四足全部着地。

  — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 真机结果：
  - 挥拍速度：指令 19 m/s 时最高执行末端速度 12.06 m/s；指令 12 m/s 时平均 10.8 m/s，平均位置误差 0.117 m（约 0.0108 s 的时间偏差）；
  - 最长 10 连击；
  - 时间线：对方击球后感知平均 0.357 s 才出结果，此时离球到拦截高度约剩 0.654 s；最快一次击球距拦截位置算出只有 0.367 s；感知回路平均 0.375 s（0.217–0.517 s）。

  — [arXiv HTML](https://arxiv.org/html/2505.22974v2)
- 命中率只有 Fig. 3A 的热图，没有表格数值；带感知误差时，场边和机器人身后的成功率更低。落点离场地中心横向或斜向超过 2.5 m、纵向超过 2.0 m 时，挥拍速度跟踪变差 — [arXiv HTML](https://arxiv.org/html/2505.22974v2)

### Inferences
- 只要观测里有"目标 + time-to-go"，稀疏奖励又在拦截那一刻判定，步态就会按距离和时间自己调整（不迈步 / 高频小步 / 跨大步 / 放弃）。不过这是四足；人形支撑面小，大概率要额外的稳定项。（推断）
- "stand still if no target" 的权重（16）比正则项高几个数量级，再加 "face the net"（0.5），这是"准备姿态 + 朝向球网"最直接的先例。可以改成"无球或击球后回到准备关节姿态并面向球网"。（推断）
- 他们的训练分布里有不可达的时间（0.4 s），策略学会了"放弃但不乱动"。我们要把时间预算压到约 0.5 s，这一点很关键：可以接受一部分样本不可达，但稳定项要保证够不到时不摔。（推断）
- 量级上是"任务第一、动作质量第二"：稀疏任务奖励 6400，正则只有 1e-5 到 1e-2 量级。这与第 5 节 Rudin et al. 的"层级式奖励"结论一致。（推断）

### Gaps
- 没报告基座移动速度；冲击惩罚的权重缺失；命中率没有数值；"约 7500 iterations / 4.81 h"和"部署策略训练 11–22 天"是什么关系，原文没解释。
- 没找到针对急停或步法的专门奖励；步法完全靠涌现。

## 2. DeepMind OP3 人形足球（Haarnoja et al., Science Robotics 2024）：直立、稳定、起身、正则化、teacher-student 蒸馏

### Takeaway
做法分两阶段。先分别训练 soccer teacher 和 get-up teacher，再用自适应权重的 KL 正则把两者蒸馏进一个 agent，并做 self-play。保持直立主要靠四样东西：很小权重、带死区的 upright 奖励（倾角 < 0.2 rad 拿满分，> 0.4 rad 为 0）；膝关节力矩惩罚；有针对性的动力学随机化；每 1–3 s 一次的冲击扰动。真机比脚本基线步行快 181%、转身快 302%、起身时间少 63%、（带助跑）踢球快 34%。

### Cited Findings
- 论文：用 deep RL 训练 20 个驱动关节的小型人形（Robotis OP3）打 1v1 足球。仿真训练，零样本迁移真机。摘要的说法是"高频控制 + 有针对性的动力学随机化 + 扰动"保证迁移，"基本的行为正则化让机器人学到安全有效的动作"。DOI 10.1126/scirobotics.adi8022 — [arXiv abs](https://arxiv.org/abs/2304.13653)
- 蒸馏：stage 2 的目标把 critic 的 Q 换成"Q + 到 teacher 的 KL"的加权和；机器人直立时用 soccer teacher，倒地时用 get-up teacher。权重 λ_s、λ_g 用 SGD 自适应并截断到 [0,1]：预测 Q 低于阈值时 λ→1（等于行为克隆），高于阈值时 λ→0（纯 RL）；性能超过阈值后停止蒸馏。阈值数值没给 — [arXiv HTML](https://arxiv.org/html/2304.13653v2)
- get-up teacher：从 Robotis 预编程的起身动作里取 3 个关键姿态，策略以关键姿态之间的插值为目标（关节角 + 躯干重力方向）。平均每 1.5 s 换一次目标，间隔服从指数分布。奖励 r_pose = −p̃_t·g̃_t（关节误差与重力方向误差的乘积取负）— [arXiv HTML](https://arxiv.org/html/2304.13653v2)
- 奖励权重（Table S3）：

  | 项 | Soccer teacher | Get-up teacher | Full agent |
  |---|---|---|---|
  | Scoring | 1000 | — | 1000 |
  | Conceding | 0 | — | 1000 |
  | Velocity to ball | 0.05 | — | 0.05 |
  | Velocity | 0.1 | — | 0.1 |
  | Interference | 1 | — | 1 |
  | Termination（倒地/出界/进禁区时每步 −1） | — | — | 0.5 |
  | Sim-to-real Upright | 0.015 | — | 0.02 |
  | Joint torque（膝关节力矩大小） | 0.01 | — | 0.01 |
  | Target pose | — | 1 | — |

  — [arXiv HTML（offset 100000 之后的附录）](https://arxiv.org/html/2304.13653v2)
- Upright 的定义：倒置或倾角 > 0.4 rad 时为 0，随倾角减小线性上升，< 0.2 rad（11.5°）时为 1，目的是限制前倾和真机摔倒。膝关节力矩惩罚是为了减少齿轮损坏 — [arXiv HTML](https://arxiv.org/html/2304.13653v2)
- 终止与起始：soccer teacher 摔倒即终止；full agent 摔倒不终止，而是每步固定惩罚、同时忽略所有正奖励。episode 以等概率从趴、仰、站三种状态开始 — [arXiv HTML](https://arxiv.org/html/2304.13653v2)
- DR 与扰动：
  - DR（每个 episode 重新采样）：地面摩擦 0.5–1.0，关节角偏置 ±2.9°，IMU 姿态 2°、位置 5 mm，躯干随机位置附加 ≤ 0.5 kg 质量，观测延迟 10–50 ms；
  - 冲击扰动：每 1–3 s 在躯干随机点施加一次，幅值 5–15（抽取结果的单位是 Nm，未核对原文），持续 0.05–0.15 s；
  - 不加 DR 和扰动训练的策略"每一两步就摔"。

  — [arXiv HTML](https://arxiv.org/html/2304.13653v2)
- 控制：40 Hz（名义控制周期 25 ms，真机上经常赶不上）。动作先过滤波 u_t = 0.8·u_{t−1} + 0.2·a_t，再送 PID — [arXiv HTML](https://arxiv.org/html/2304.13653v2)
- 观测：
  - 本体：关节位置、线加速度、角速度、重力方向、动作滤波器状态，堆叠 5 帧；
  - 比赛状态：自身速度，以及球、对手、球门的位置和速度，用 2D 自我中心坐标，不堆叠；
  - 真机由动捕提供比赛状态。

  — [arXiv HTML](https://arxiv.org/html/2304.13653v2)
- 训练规模（Table S5）：get-up 2.4e8 步（约 70 天仿真时间，墙钟 14 h）；soccer teacher 2.0e9 步（约 580 天，158 h）；full agent 9.0e8 步（约 262 天，68 h）— [arXiv HTML 附录](https://arxiv.org/html/2304.13653v2)
- 结果（Table 1，括号内为标准误）：

  | 指标 | 脚本基线 | 学到的策略（真机） | 学到的策略（仿真） |
  |---|---|---|---|
  | 步行速度 (m/s) | 0.20 | 0.57 | 0.51 |
  | 转身速度 (rad/s) | 0.71 | 2.85 | 3.19 |
  | 起身时间 (s) | 2.52 | 0.93 | 0.73 |
  | 踢球速度 (m/s) | 2.07 | 2.02 | 2.12 |
  | 带助跑踢球 (m/s) | — | 2.77 | — |

  带助跑踢球最高 3.4 m/s。真机 get-up-and-shoot 定位球 29/50 进球（58%），仿真 35/50（70%）— [arXiv HTML](https://arxiv.org/html/2304.13653v2)；摘要里的百分比（181%/302%/63%/34%）见 [arXiv abs](https://arxiv.org/abs/2304.13653)

### Inferences
- 摘要的"踢球快 34%"对应带助跑 2.77 m/s 对基线 2.07 m/s（2.77/2.07 ≈ 1.34）；原地踢（2.02）并不比基线快。按表格算步行是 +185%，摘要写 181%，差别应是四舍五入。（推断，由表格数值计算）
- upright 的权重相对 scoring 很小（0.015–0.02 对 1000），而且形状是"死区 + 线性"：倾角 < 0.2 rad 时拿满分，不压制正常动作。需要前倾起跑、急停的步法可以借这种分段形状，代替全程二次惩罚。（推断）
- "倒地不终止，但冻结正奖励并每步扣分"：避免策略为了躲开终止而过度保守，同时练到起身。我们暂时不需要起身，但"冻结正奖励"这个思路可以借来处理"失衡状态"。（推断）
- 动作低通滤波（0.8/0.2）能提高平稳性，但会拖慢急停和反向起动，不适合追求 0.5 s 级反应的步法。（推断）

### Gaps
- 真机摔倒次数没报告；没有专门针对急停或变向的奖励；"Velocity to ball / Velocity / Interference"的具体公式在补充材料里，本次没有逐项核对。
- 冲击扰动的单位（Nm 还是 N）没核对原文。

## 3. Booster T1：RoboCup 足球、Booster Gym 及其他 T1 RL 工作

### Takeaway
T1 上已发表的 RL 工作（Booster Gym 行走、带约束 RL 的射门 striker、视觉驱动的单策略足球拿下 RoboCup 2025 AdultSize 冠军、PACE 乒乓球）给出了一套在 T1 上验证过 sim2real 的稳定性权重（base height −20、orientation −5、lin vel z −2、ang vel xy −0.2、action rate −1，以及各项 feet 惩罚）。用约束 RL 管正则化，比单纯调大惩罚效果更好：成功率 79.5% 对 64.8%，能量减半。这些工作里 T1 的最大线速度只有约 1.05–1.41 m/s（仿真消融表），没有找到 T1 上 RL 跑步或羽毛球步法的公开数据。

### Cited Findings
#### Booster Gym（arXiv 2506.15132，T1 行走框架）
- 奖励表：
  - 正奖励：Survival +0.025；Velocity tracking x +1.0、y +1.0、yaw +0.5（指数核）；Feet swing +3.0（按 gait clock 奖励摆动相）；
  - 基座：Base height −20.0（与期望高度的平方误差）；Orientation −5.0（基座系重力向量 xy 分量的平方范数）；Lin. velocity z −2.0；Ang. velocity xy −0.2；Base acceleration −1e-4；
  - 力矩与关节：Torque −2e-4；Torque tiredness −1e-2（‖τ/τ_max‖²）；Power −2e-4；Joint velocity −1e-4；Joint acceleration −1e-7；Action rate −1.0；Joint position limit −1.0；Collision −1.0；
  - 足部：Feet slip −0.1；Feet yaw −1.0；Feet roll −0.1；Feet distance −1.0（两脚过近时）；
  - 每帧总奖励截断到 ≥ 0。

  — [arXiv HTML](https://arxiv.org/html/2506.15132v1)
- 没有单独的 feet air time，由 Feet swing 代替。抬脚用足端离地高度判断，不用接触力，原因是 Isaac Gym 的碰撞估计太粗。没有专门的 stand still 奖励：以一定概率把命令设为"站立"，同时把 gait clock 观测置零，策略就能在站和走之间切换 — [arXiv HTML](https://arxiv.org/html/2506.15132v1)
- actor 观测 47 维：命令 3、gait clock 2、重力 3、角速度 3、腿关节位置/速度/上一动作各 12。critic 60 维，在此基础上加质量、质心、线速度、基座高度、推力和推力矩。动作是 12 个腿关节的位置偏置；50 Hz；episode 30 s。训练用 Isaac Gym，在 MuJoCo/Webots 里交叉测试 — [arXiv HTML](https://arxiv.org/html/2506.15132v1)
- DR：质量与质心、观测噪声、关节刚度/阻尼/摩擦、延迟 0–20 ms、地形与接触参数、推和踢。课程只有一条：逐步增大速度命令幅值。基座太低或基座速度超过阈值时提前终止 — [arXiv HTML](https://arxiv.org/html/2506.15132v1)
- T1 特有：并联踝在训练里用虚拟串联踝建模，部署时由 SDK 的串并联转换模块映射。真机：原地踏步时从 1 m 高处落下 10 kg 重物砸到机器人身上，几步内恢复；能走 10° 坡；往返延迟 9–12 ms — [arXiv HTML](https://arxiv.org/html/2506.15132v1)

#### Learning Agile Striker Skills（arXiv 2512.06571，T1 射门）
- T1 参数：1.18 m，23 DoF，ZED 2i 双目，AGX Orin，50 Hz。四个阶段：长距离追球（teacher）→ 定向射门（teacher）→ 用 DAgger 蒸馏成看带噪感知的 student → 用 N-P3O 在线约束 RL 精修 — [arXiv HTML](https://arxiv.org/html/2512.06571v2)
- 追球命令：v_target = v_x·r̂_rb（始终沿机器人到球的方向），ω_target = ω_z·sign(θ)（往近的一侧转）。起始位置在球周围 0.5–4.0 m 的圆环内 — [arXiv HTML](https://arxiv.org/html/2512.06571v2)
- 奖励表与 Booster Gym 基本一致（base height −20、orientation −5、action rate −1、feet slip −0.1 等）。区别在于：
  - Survival +1.0；
  - Chase lin/ang vel 追球阶段 2.0，射门阶段 0.5；
  - **Feet swing 追球阶段 3.0，射门阶段 0.0**，Arm swing 1.0 → 0.0，Feet yaw −1.0 → 0.0；
  - Head tracking ball 1.0；Ball velocity min(6, v_b·d̂) 射门阶段 4.0；Upper body symmetry −0.5。

  — [arXiv HTML](https://arxiv.org/html/2512.06571v2)
- 约束 RL：最大化 J_task，约束为 r_regu ≤ h，h 取正常行走步态每步平均正则代价的 1.5 倍。

  | 方法 | 成功率 | 最大线速度 | 最大角速度 | 能量 |
  |---|---|---|---|---|
  | N-P3O | 79.5% | 1.05 m/s | 2.13 rad/s | 108.6 J/s |
  | PPO-1.0 | 64.8% | 1.41 m/s | 3.21 rad/s | 255.8 J/s |
  | PPO-1.5 | 43.4% | 1.21 m/s | 2.86 rad/s | 185.7 J/s |

  — [arXiv HTML](https://arxiv.org/html/2512.06571v2)
- 结果：仿真成功率 79.5%（9×9 球位网格，每点 50 次），踢球方向余弦 0.956，最大球速 4.13 m/s；真机 10/15（66.7%）。student 在线适应前 52.3%，适应后 79.5%，能量从 256.2 降到 110.8 J/s。teacher 的成功率在表里是 81.1%，正文写 82.3%，原文自相矛盾 — [arXiv HTML](https://arxiv.org/html/2512.06571v2)
- student 观测：50 帧历史经 1D conv 编码成 64 维。噪声 Δp = (‖v_h‖/c_vel + c_min)·N(0, I)，即随物体在头部坐标系的速度增大；球观测约 10 Hz 更新，看不见时置零 — [arXiv HTML](https://arxiv.org/html/2512.06571v2)

#### Learning Vision-Driven Reactive Soccer Skills（arXiv 2511.03996；据 Booster 新闻稿已发表于 Science Robotics 2026）
- 一个 RL 策略从视觉检测直接映射到关节指令，搜索、接近、射门都是涌现的，头部也由策略驱动；T1 约 1.2 m、30 kg；50 Hz — [arXiv HTML](https://arxiv.org/html/2511.03996v1)
- 奖励（Table 3）：
  - Survival +3；Termination（摔倒）−1000；**Stagnation（近乎静止 1 s）−100**；
  - Goal +15；Ball approach（机器人到球距离的减少量）+50；Goal progress（球到球门距离的减少量）+500；
  - AMP style +0.3；Sideways kick +20；Forward kick −20；
  - Foot proximity −5；Head action rate −15；Leg action rate −1；Joint position limit −100；Base acceleration −0.001；Collision（非足部）−100；
  - 没有显式的 upright 或 base height 项；
  - 两个 critic 做优势加权：目标相关 critic 权重 2，辅助 critic 权重 1。

  — [arXiv HTML](https://arxiv.org/html/2511.03996v1)
- 训练：Isaac Gym，16,384 个环境，20,000 epochs，8×V100 约 1 天；AMP 数据为 ACCAD 的 76.28 s 全向行走加 30 s 动捕踢球；对称性损失系数 10。感知噪声模型：σ = 0.124·d + 0.149 m，延迟 N(116 ms, 18 ms²)，7 m 内检测概率 90% — [arXiv HTML](https://arxiv.org/html/2511.03996v1)
- 结果（真机）：RoboCup 2025 AdultSize 和 2025 世界人形机器人运动会冠军，进 76 球、失 11 球；各区域 10 次连续真机试验无摔倒。规则基线面向球门时约 2 s 完成射门、背对时约 5 s，学到的策略在所有朝向都更快（具体数值只在图里）— [arXiv HTML](https://arxiv.org/html/2511.03996v1)
- 期刊信息（Science Robotics，2026-08-19，DOI 10.1126/scirobotics.aed1152）来自公司新闻稿，未核实 — [Booster 新闻稿](https://www.newsfilecorp.com/release/310622/Booster-Robotics-Powers-Science-Robotics-Research-Article-on-VisionDriven-Humanoid-Soccer-Skills)

#### 其他 T1 工作
- PACE：T1 上的乒乓球，策略输出 21 个动作（不用头部 2 个关节），前臂换成装球拍的 3D 打印管。真机成功率下降归因于串并联踝映射、执行器跟踪误差、未建模的电机动力学和接触建模。细节见第 4 节 — [arXiv HTML](https://arxiv.org/html/2509.21690v2)
- HierKick（T1 视觉射门，两层分层 RL，低层输出 12 维腿关节目标，50 Hz，端到端延迟约 20 ms）和 Vision-Based Dribbling（T1 深度图带球）只看了搜索摘要，未核实 — [HierKick](https://arxiv.org/html/2603.00948)；[Dribbling](https://arxiv.org/abs/2607.12702)

### Inferences
- T1 文献里能查到的最大线速度只有约 1.05–1.41 m/s（射门任务的仿真消融表），没有看到 T1 RL 跑步超过 1.5 m/s 的公开数据。0.5–2 s 内移动 3.5 m 需要平均 1.75–7 m/s，远端的距离和时间组合很可能物理上不可达，课程应按距离设最短时间。（推断）
- Booster Gym 和 striker 的稳定性权重组是现成的 T1 起点。但 Feet swing（gait clock，+3）会强制周期性迈步，与"一步跨出 / 急停站住"冲突。striker 在射门阶段把它设为 0，Booster Gym 站立时把 gait clock 置零，说明"按阶段关掉步态时钟"在 T1 上有先例。（推断，依据上面的事实）
- T1 soccer 的 Stagnation −100 和 Rudin 的 stall penalty（第 5 节）是同一个思路：远离目标时不许干等。（推断）
- 约束 RL 在 T1 上比调大惩罚权重效果好（成功率更高、能量减半）。RSL-RL 默认没有 N-P3O，要自己实现。（推断，RSL-RL 是否自带未在本次核实）

### Gaps
- 没找到 T1 上做羽毛球或专门步法的已发表工作（第 4 节那台 21-DoF 匿名人形可能是 T1，但论文没写型号）。
- T1 官方最大速度、Booster Gym 的命令范围和 gait 频率都没查到；RoboCup 的队伍技术报告（TDP）本次没有检索。

## 4. 人形球拍类运动（乒乓、羽毛球、网球，2025–2026）：步法时机、弓步、急停、准备姿态、击球时的稳定

### Takeaway
做得好的系统都把"击球目标（位置/速度/姿态）+ 剩余时间"直接给 actor。击球奖励只在击球时刻或其前后一个极短窗口内发放。步法有两种给法：显式的基座目标位置（HITTER，比速度命令快，可以"一步"横移），或者靠稠密的基座定位奖励引导（PACE、whole-body badminton）。分阶段训练（先步法、再挥拍、最后精修并退火掉辅助项）有消融支持：去掉步法阶段，成功率从 94% 降到 61%，或者根本训不出来。没有一篇写到 split-step 或专门的急停奖励。

### Cited Findings
#### HITTER（Unitree G1 乒乓，arXiv 2508.21043，真机）
- 两层结构：基于模型的规划器预测球轨迹（每轴用最近 31 个点做二次多项式拟合，加飞行和反弹模型），在 x = −1.37 m 的虚拟击球平面上选击球点；RL 全身控制器执行。规划器在击球前 0.5 s 位置误差低于球拍半径 7.5 cm，0.3 s 前时间误差低于 20 ms — [arXiv HTML](https://arxiv.org/html/2508.21043v2)
- 发给控制器的命令：基座目标位置（世界系 xy）、球拍目标位置（相对基座）、球拍目标速度、**time to strike**。基座朝向始终向前。actor 观测：基座角速度、projected gravity、基座前向向量、"目标基座位置 − 当前位置"、球拍目标位置和速度、time to strike、29 个关节的位置/速度/上一动作；critic 另加基座线速度、身体位姿、episode 剩余时间、参考关节状态 — [arXiv HTML](https://arxiv.org/html/2508.21043v2)
- 步法：基座目标用位置命令而不是速度命令。论文说这样能"一步"完成横移，而速度命令的基线"更慢、要多步"（定性比较）。基座位置跟踪奖励只在击球前有效。仿真：1000 次中 943 次到达基座目标（抽取结果说阈值 1 cm，未核对）；初始距离 < 0.75 m 时 0.8 s 内到达，而击球时刻是 0.86 s — [arXiv HTML](https://arxiv.org/html/2508.21043v2)
- 奖励：r = w_i·r_imitation（上身参考，稠密）+ w_g·r_goal（球拍位置/速度/姿态，几项稀疏、高权重，只在击球时刻附近有效）+ w_r·r_reg；结构沿用 DeepMimic，权重未公开。参考动作只有正手、反手两段，每段 94 帧（1.88 s），击球在第 43 帧（0.86 s）；只跟踪上身（骨盆、躯干、手臂）。训练用 Isaac Lab + PPO，50 Hz，每个 episode 10 s — [arXiv HTML](https://arxiv.org/html/2508.21043v2)
- 真机：26 球击中 25（96.2%），回球 24（92.3%）；对人最多 106 连击；对人类扣杀从对方击球到己方回球 0.42 s — [arXiv HTML](https://arxiv.org/html/2508.21043v2)

#### PACE / Towards Versatile Humanoid Table Tennis（**Booster T1**，arXiv 2509.21690，仿真 + 真机）
- 不设虚拟击球平面，端到端学习，涌现出横向和前后步法。目标击球点是反弹后的球最高点。轻量 MLP 预测器（[64,64]，在线训练，RMSE 约 3 cm）输出 p̃_ball，并据此给出基座偏移 Δp̃_base,xy = p̃_ball,xy − p_base,xy，两者都进 actor 观测；**time to arrival 只给 critic** — [arXiv HTML](https://arxiv.org/html/2509.21690v2)
- 基于预测的稠密奖励（权重未公开）：
  - 末端到达：惩罚 ‖p_ee − p̂_ball‖；
  - 基座定位：惩罚 ‖p_base,xy − p̂_ball,xy + p_arm,xy‖（p_arm 是手臂够取的偏置）；
  - 速度项：基座速度对一个与基座位置误差成正比的伪速度目标的偏差；
  - 以上各项在容差带内截断，**在球飞行末段关闭**；
  - 另有回球引导：预测落点与目标的距离，加过网高度余量。

  — [arXiv HTML](https://arxiv.org/html/2509.21690v2)
- 训练：IsaacLab（LeggedLab），4096 个环境，MLP [512,512,128]，RTX 4090；没有课程（列为未来工作）；每个 episode 最多 5 次发球，摔倒提前终止，机器人起始位置随机。球横跨球台不到 0.5 s — [arXiv HTML](https://arxiv.org/html/2509.21690v2)
- 结果：仿真混合发球击中率 97.6%、成功率 94.1%（共 26 万多次发球）；真机 31 球击中 29（93.5%），有效回球 19（61.3%），出球平均 6.9 m/s。消融：去掉预测器几乎没有成功回球，"会朝球移动，但稳不住也打不准" — [arXiv HTML](https://arxiv.org/html/2509.21690v2)

#### SMASH（Unitree G1 乒乓，机载视觉，arXiv 2604.01158）
- 击球命令 y_hit = (p_hit, v_hit, τ)，τ 是距击球的时间。动作数据为 400 段动捕击球片段（每段 1.08 s），用 motion-VAE 扩增到 5k–10k 段。任务奖励在击球时刻附近用门控指数项：位置窗口 0.02 s，姿态和速度窗口 0.1 s — [arXiv HTML](https://arxiv.org/html/2604.01158)
- 训练技巧：
  - **adaptive region sampling**：成功率最低的工作空间区域被采样得更多；
  - **adaptive task tracking**：奖励容差 σ 随跟踪变好而缩小；
  - 任务命令的噪声随球接近击球点而减小。
  - 消融：去掉 adaptive σ，成功率从 86.38% 掉到 22.60%；去掉 region sampling 为 82.72%。

  — [arXiv HTML](https://arxiv.org/html/2604.01158)
- 真机：动捕感知 20 球击中 20、回球 18；机载相机 20 球击中 19、回球 12；50 分钟 642 次连续发球，触球率 93.7% — [arXiv HTML](https://arxiv.org/html/2604.01158)

#### Humanoid Whole-Body Badminton（arXiv 2511.11218，Liu et al.，仿真 + 真机）
- 机器人"1.28 m、30 kg、21 DoF（每腿 6、腰 1、每臂 4）"，论文没写型号；100 g 球拍固定在前臂上。不用动作先验，也不用专家示范 — [arXiv HTML](https://arxiv.org/html/2511.11218)；[arXiv abs](https://arxiv.org/abs/2511.11218)
- 三阶段课程，观测和动作空间全程不变，上一阶段主目标收敛后从其 checkpoint 接着训：
  - **S1 步法**：每个 episode 依次去 6 个击球位置；主奖励 r_track = exp(−4·max(d − 0.3, 0))，d 是击球目标到基座的水平距离，**0.3 m 以内为死区**。辅助项沿用 Rudin et al. 2022 的 locomotion shaping：基座高度与姿态、加速度、feet air-time（隐式编码步频）、touchdown speed、step height、foot posture、**no-double-flight**（不许双脚同时腾空）、步态对称、朝前。
  - **S2 挥拍**：调低区域跟踪权重；只在击球时刻 t* 发很大的稀疏击球奖励 r_swing = exp(−e_pos²/σp)·exp(−e_ori/σr) + 0.3·r_v，σp 从 2.0 收紧到 0.1，σr 从 8.0 收紧到 1.0，σv = 3.0；另加挥拍风格对齐 (ŷ_ee·ŷ_world)²、默认持拍姿态奖励、碰撞惩罚，加大能量和力矩惩罚。
  - **S3 精修**：把趋近目标的奖励和脚距、接触/步态对称、步高等项退火掉；保留击球项和全局安全项；打开 DR 和观测噪声。

  — [arXiv HTML](https://arxiv.org/html/2511.11218)
- 目标与时间：拦截区 x∈[−0.8,0.8]，y∈[−1,0.2]，z∈[1.5,1.6] m（y 不对称是因为右手持拍）；轨迹飞行时间 ≥ 0.8 s；约 2 万条仿真轨迹，阻力模型 L = 3.4。target-known 策略收 (t*, p*_ee, q*_ee)；critic 额外看"之后两个击球时刻、下一个目标、剩余目标数"。真机 EKF 在发球后 0.36 s 才启动，从发球到击球通常不到 1.0 s，留给控制的不到 0.7 s — [arXiv HTML](https://arxiv.org/html/2511.11218)
- 训练：Isaac Gym，PPO，4096 个环境，单张 RTX 4090，三阶段共 12.4 h；MLP 512-256-128；50 Hz 策略，500 Hz PD；动作是 21 个关节位置目标乘 0.25 — [arXiv HTML](https://arxiv.org/html/2511.11218)
- 结果：
  - 仿真（5 个种子）：成功率 94.0 ± 4.9%，位置误差 0.050 m；边界球 85%；不给预测、只给球历史（prediction-free）为 73%；两台人形最多 21 次连续回合；
  - 真机发球机供球：target-known 42/46（91.3%）回球，prediction-free 33/46（71.7%）；出球速度峰值 19.1 m/s，平均 11.1 m/s。

  — [arXiv HTML](https://arxiv.org/html/2511.11218)
- 消融（仿真）：
  - 去掉 S1：在第一次击球之前 episode 就终止了；降低 entropy 系数后成功率 61%，动作更不平顺；
  - 去掉 S2：成功率相近（95%），但加速度和能量变差，边界球 82%；
  - 去掉 S3：加速度、能量、力矩分别高约 24%、37%、16%（按表格计算；正文写的"超过 30%"与表格不完全一致）。
  - 真机硬件上的摔倒、绊脚、冲过目标都没报告。

  — [arXiv HTML](https://arxiv.org/html/2511.11218)

#### Learning Human-Like Badminton Skills / Imitation-to-Interaction（EngineAI PM01，arXiv 2602.08370）
- 四个阶段：动捕跟踪 teacher → 以目标为条件、用 DAgger 蒸馏出 student → 加 AMP 稳定动作 → 与物理仿真的球交互精修 — [arXiv HTML](https://arxiv.org/html/2602.08370v1)
- 时间表示：**Time-to-Hit（TTH）截断到 [−2, 2] s**，准备阶段为正，恢复阶段为负；用相位掩码，恢复阶段清零击球目标，接近阶段清零恢复目标。击球奖励 exp(−|TTH|/σ_time)·Σ_i w_i·exp(−‖Δ_i‖²/σ_i)，越接近击球时刻越重；**恢复奖励 1(TTH<0)·Σ_j w_j·exp(−‖Δ_j^rec‖²/σ_j)**；stage 4 把时间衰减换成指示函数 1(|TTH|<ε)。唯一显式的步法项是足部接触时序跟踪；真机表现出接近和恢复时的高频小碎步 — [arXiv HTML](https://arxiv.org/html/2602.08370v1)
- 训练与 DR：Isaac Lab，物理 200 Hz，策略 50 Hz；发球间隔 U[1, 6] s；episode 80 s。DR：基座质量 [−3, 5] kg、控制延迟 5–30 ms、摩擦 0.5–1.0、基座速度扰动 ±0.4 m/s、地形高度噪声 0–0.05 m 等 — [arXiv HTML](https://arxiv.org/html/2602.08370v1)
- 结果：仿真成功率 0.95（easy）/ 0.915（hard）；真机正手挑球 9/10，反手 7/10。去掉交互阶段，成功率降到 0.38 左右 — [arXiv HTML](https://arxiv.org/html/2602.08370v1)

#### Humanoid Badminton: Learning Dynamic Racket Skills from Limited Human Motion Data（Unitree G1，arXiv 2609.31840；搜索摘要称已被 CoRL 2026 接收，未核实）
- 动作数据：约 30 分钟羽毛球视频，经 GVHMR 重建、GMR 重定向。三阶段：
  - 低层控制器 + 8 维技能隐空间，编码器输入含 time-to-hit；击球窗口为 t* 前后各 2 帧，窗口外跟踪参考，窗口内匹配目标；
  - 冻结低层，训练规划器；
  - 用潜空间判别器做风格正则。

  — [arXiv HTML](https://arxiv.org/html/2609.31840v1)
- 规划器的正则化组里有 upright、身高、长时间接触、动作突变、关节限位、自碰撞、过快踏步（"overly rapid stepping"）等惩罚，没给权重。训练用 MJLab（MuJoCo），物理 1000 Hz，策略 50 Hz — [arXiv HTML](https://arxiv.org/html/2609.31840v1)
- 结果：仿真成功率 88.3%；真机 89.4%，平均 8.42 连击，最多 23。消融：不做任务随机化扩增 57.0%，不分阶段 55.9% — [arXiv HTML](https://arxiv.org/html/2609.31840v1)

#### LATENT（Unitree G1 网球，arXiv 2603.12686）
- 动作数据：5 名业余球员在 3 m × 5 m 动捕区录了 5 小时基本动作片段，包括 lateral shuffle 和 crossover step。先压成隐动作空间，高层策略输出隐动作加右手腕修正 — [arXiv HTML](https://arxiv.org/html/2603.12686)
- 奖励表：
  - 任务：Approach to ball 10.0；ball landing 30.0；hit success 200.0；pelvis facing forward 1.0；
  - 正则：lower-body action rate −1.0；whole-body action rate −0.5；joint position limit −10；self-collision −10 等；
  - 终止类：fall −200、miss ball −200。
  - 每个 episode 8 个球，每 2 s 一个。

  — [arXiv HTML](https://arxiv.org/html/2603.12686)
- 结果：仿真正手成功率 96.52%；真机正手 90.90%、反手 77.78%。真机消融：不做 DR 时成功率只有 14–29%，说明 DR 对真机很关键 — [arXiv HTML](https://arxiv.org/html/2603.12686)

#### 其他
- "How to Teach Your Humanoid to Hit a Backhand in Minutes"（arXiv 2606.26215）：搜索摘要称一条示范就能零样本泛化到新目标位置、单 GPU 一小时内训完；没读全文，未核实 — [arXiv HTML](https://arxiv.org/html/2606.26215v1)

### Inferences
- 显式给 actor"目标 + 剩余时间"，在所有比较里都明显更好：whole-body badminton 的 target-known 94% 对 prediction-free 73%；PACE 去掉预测器几乎打不中。我们的步法环境本来就能在仿真里算出准确的站位点和到达时间，应该直接给 actor。（推断）
- 我们的步法环境相当于 HITTER 的"基座目标位置 + time to strike"接口。HITTER 认为位置命令比速度命令更快、步数更少，这支持保留位置目标形式，而不是换成速度命令。（推断）
- whole-body badminton S1 的主奖励正好用 0.3 m 死区，和我们的成功半径一样。它的辅助项里有 "no-double-flight"（禁止双脚同时腾空），这会直接压掉带腾空期的跑步；如果想要跑步，要去掉或放宽这一项。（推断）
- 时间预算参考：whole-body badminton 的飞行时间 ≥ 0.8 s，拦截区只有约 ±0.8 m × 1.2 m；HITTER 横移 < 0.75 m 用 < 0.8 s。现有人形工作里，1 s 以下的预算只配很小的位移。我们要的"0.5–2 s 内最远 3.5 m"在位移上比所有找到的人形先例都难。（推断）
- 数据量：这些工作用 30 分钟视频、5 小时动捕或 400 段片段；只有 HITTER 只用两段 1.88 s 的上身参考，与我们 27.6 s 的量级相当。用户已排除模仿方案，这里只作记录。（推断）

### Gaps
- 没有一篇写到 split-step 或专门的急停奖励。
- whole-body badminton、HITTER、PACE、SMASH 的大部分奖励权重都没公开；步法移动速度和距离几乎没人报告。
- 机器人跑动过程中的稳定性指标（摔倒率、足部滑移）基本没人报告。

## 5. 其他敏捷人形 / 足式任务里的 time-to-go 与拦截形式（守门员、按时到点导航等）

### Takeaway
"在规定时间内到达目标位置"有一个最干净的先例：Rudin et al. 2022（ANYmal，IROS）。目标位置和剩余时间都作为观测；任务奖励只在 episode 最后 T_r 秒发放；T_r 必须足够长，否则策略学会在最后一刻扑向或倾向目标。另有两项配套：训练初期的方向偏置奖励，达到一定水平后撤掉；"离目标远还不动就罚"的 stall penalty，用来对抗折扣因子造成的拖延。人形守门员（G1）给出了"远处用预测落点、近处用真实球位"的目标切换，以及"事件结束后的稳定奖励"。

### Cited Findings
#### Rudin, Hoeller, Bjelonic, Hutter, "Advanced Skills by Learning Locomotion and Local Navigation End-to-End"（IROS 2022，arXiv 2209.12827，四足，仿真 + 真机）
- 命令是"目标的三维位置（基座系）和到达该位置的剩余时间"；任务只在 episode 结束时评判，路径和步态由策略自己选 — [arXiv PDF](https://arxiv.org/pdf/2209.12827)
- 任务奖励：r_task = (1/T_r)·1/(1 + ‖x_b − x_b*‖²)，仅当 t > T − T_r 时发放，否则为 0。原文："T_r needs to be long enough to force the policy to stop at the target in a stable configuration. Otherwise, the policy learns to jump or lean towards the target at the last moment"。设置为 T = 6 s，最后 T_r = 1 s 发奖；目标在 1–5 m 的极坐标范围内均匀采样；结束时距目标 0.5 m 以内算成功，并据此更新地形课程 — [arXiv PDF](https://arxiv.org/pdf/2209.12827)
- 惩罚：r_penalties = −c1‖q̈‖² − c2‖τ‖² − c3·N_collisions − c4‖a − a_{−1}‖² − c5·Σ_feet‖ẍ_f‖²，最后一项是新加的**足端加速度惩罚**，用来减轻落地冲击。作者认为，只要按时到点，策略就能自由地压低惩罚而不影响主任务，所以奖励天然是层级的，调参更容易 — [arXiv PDF](https://arxiv.org/pdf/2209.12827)
- 探索偏置：r_bias = ẋ_b·(x_b* − x_b)/(‖ẋ_b‖·‖x_b* − x_b‖)，奖励朝目标方向的速度；r_task 达到最大值的 50% 时撤掉 — [arXiv PDF](https://arxiv.org/pdf/2209.12827)
- 防拖延：折扣因子 < 1 时，把负惩罚推到未来更划算，于是策略"等到最后一刻才突然冲向目标"。为此加 r_stall = −1（当 ‖ẋ_b‖ < 0.1 m/s 且 ‖x_b − x_b*‖ > 0.5 m）— [arXiv PDF](https://arxiv.org/pdf/2209.12827)
- 训练稳定性：时间上稀疏的任务奖励让价值函数难学，换个随机种子都可能训崩。对策有三条：4096 个机器人 × 48 步（每批约 20 万样本）；episode 从 20 s 缩到 6 s；剩余时间同时给 actor 和 critic，**去掉 time-out 时的价值自举（bootstrapping）**。2000 iterations，约 1 h — [arXiv PDF](https://arxiv.org/pdf/2209.12827)
- 结果（95% 成功率下能通过的最大地形难度，速度跟踪 → 末端位置跟踪）：台阶 0.22 → 0.4 m；坡 35° → 48°；沟 0.15 → 1.2 m；坑 0.1 → 0.95 m。全程连续给位置奖励（T_r = T）在所有地形上都不如只在末端给 — [arXiv PDF](https://arxiv.org/pdf/2209.12827)

#### Humanoid Goalkeeper（Unitree G1，arXiv 2510.18002，仿真 + 真机）
- 目标切换：p_target = p_land·1[d_x > d_th] + p_ball·1[d_x ≤ d_th]，球远时去预测落点，球近时去真实球位。任务奖励是 sigmoid 形的手部到达项乘 (1 + ν^(R))，ν 按区域鼓励横移（ν_y）或跳起（ν_z）— [arXiv HTML](https://arxiv.org/html/2510.18002v2)
- **事件后稳定奖励**：r_post = exp(−σ_stable·‖Err_stable‖)·1[ball stopped]，Err 包含基座高度、角速度、姿态与名义值的偏差；只在接住或球飞过之后生效。episode 3 s，比飞行时间长，留出稳定的时间 — [arXiv HTML](https://arxiv.org/html/2510.18002v2)
- 时间预算：3.0–5.0 m 距离上飞行 0.5–1.0 s；Speed-Easy 0.7–1.0 s，Speed-Hard 0.4–0.7 s。为模拟遮挡，球飞行 0.4 s 后观测清零。**部分环境从其他正在运行的环境里拷贝关节状态来重置，让新试次从动作中途开始** — [arXiv HTML](https://arxiv.org/html/2510.18002v2)
- 结果：
  - 仿真成功率：默认 80.92%，Speed-Hard 64.25%，Range-Hard 63.91%；
  - 消融：去掉任务约束 29.44%，去掉动作（AMP）约束 31.69%；
  - 真机：动捕 21/30，机载相机 14/30；不分区域的基线偏向左侧，右侧球漏掉早期横移步。

  — [arXiv HTML](https://arxiv.org/html/2510.18002v2)

### Inferences
- 我们现在的判定是"球下降穿过 1.0 m 那一刻躯干在站位点 0.3 m 内"，只看一个瞬间，正是 Rudin 所说的"最后一刻扑过去或倾过去"会钻的空子：躯干一倾就进 0.3 m，但人并没有站稳。改法：把判定和奖励做成到达前后的一个窗口（T_r），或者额外要求到达时基座速度低、姿态正。（推断）
- 我们的时间预算是 0.5–2 s，T_r = 1 s 太长，可能需要按预算比例设，例如最后 0.2–0.4 s；再配合 TTH < 0 的"保持 / 恢复"奖励（Imitation-to-Interaction、goalkeeper 的 r_post），让策略学会"到点、停住、站稳"。（推断）
- 当前 1.2–2.4 s 的预算对近距离目标偏宽松，正是 Rudin 观察到"先等再冲"的情形。可以加 stall penalty，或者在任务真正结束（球到达）时按终止处理、不做 time-out 自举。RSL-RL 默认会对 time_outs 做自举，本次未核实，需要看我们的终止和 time-out 是怎么设的。（推断）
- 守门员"从其他环境的中途状态重置"适合我们"急停后马上去下一个点"的训练：初始状态不再总是静止站立，能覆盖带速度的起步。（推断）

### Gaps
- 人形拳击、接球（catching）方向本次没有检索到使用 time-to-go 形式的人形工作；四足守门员（Mini Cheetah）等较早工作没有覆盖。
- Rudin 的惩罚系数 c1–c5 原文没给数值。

## 6. 能迁移到我们步法环境的东西（预测拦截点 + time-to-go、准备姿态、split-step 类比、急停/弓步、击球时的稳定项）

### Takeaway
最值得照搬的是 Rudin 式的"目标 + 剩余时间观测 + 末端时间窗奖励 + 撤掉的偏置奖励 + stall penalty"。在此基础上：
- 稳定性用在 T1 上验证过的 Booster Gym 权重组，加 OP3 式带死区的 upright 和冲击惩罚；
- 准备姿态用 ANYmal 的"无目标时站定 + 面向球网"和 TTH < 0 时的恢复奖励；
- 课程用 SMASH 的"失败区域多采样 + 容差逐步收紧"，并按距离设最短可行时间；
- 分阶段（先步法、后挥拍、最后退火掉辅助项）有消融支持。

### Cited Findings
- 目标和时间放进观测：ANYmal 的拦截指令 + time until interception [ANYmal](https://arxiv.org/html/2505.22974v2)；HITTER 的"目标基座位置 − 当前位置" + time to strike [HITTER](https://arxiv.org/html/2508.21043v2)；Rudin 的目标位置 + 剩余时间（actor 和 critic 都有）[Rudin](https://arxiv.org/pdf/2209.12827)；Imitation-to-Interaction 的 TTH 截断到 [−2, 2] s 并带正负号 [I2I](https://arxiv.org/html/2602.08370v1)；whole-body badminton 的 critic 看之后两个击球时刻 [WBB](https://arxiv.org/html/2511.11218)
- 不给预测或时间的代价：whole-body badminton prediction-free 73% 对 94%（仿真），真机 71.7% 对 91.3% [WBB](https://arxiv.org/html/2511.11218)；PACE 去掉预测器几乎没有成功回球 [PACE](https://arxiv.org/html/2509.21690v2)
- 只在最后一刻判定会被钻空子：T_r 太短时策略最后一刻扑向或倾向目标 [Rudin](https://arxiv.org/pdf/2209.12827)
- 稠密引导的三种写法：带 0.3 m 死区的 exp(−4·max(d−0.3,0)) [WBB](https://arxiv.org/html/2511.11218)；朝向目标的速度偏置，到 50% 时撤掉 [Rudin](https://arxiv.org/pdf/2209.12827)；与位置误差成正比的伪速度目标，容差带截断，飞行末段关闭 [PACE](https://arxiv.org/html/2509.21690v2)
- 防拖延：r_stall = −1（速度 < 0.1 m/s 且距离 > 0.5 m）[Rudin](https://arxiv.org/pdf/2209.12827)；Stagnation（近乎静止 1 s）−100 [T1 soccer](https://arxiv.org/html/2511.03996v1)
- 在 T1 上验证过的稳定项权重：base height −20、orientation −5、lin vel z −2、ang vel xy −0.2、base acc −1e-4、action rate −1、torque −2e-4、torque tiredness −1e-2、power −2e-4、feet slip −0.1、feet yaw −1、feet roll −0.1、feet distance −1、collision −1 [Booster Gym](https://arxiv.org/html/2506.15132v1)；[T1 striker](https://arxiv.org/html/2512.06571v2)
- 直立项的形状：倾角 < 0.2 rad 时满分，> 0.4 rad 时为 0，权重 0.015–0.02 [OP3](https://arxiv.org/html/2304.13653v2)
- 冲击或落地惩罚（急停、大步时有用）：ANYmal 的 Σ‖a_z,link‖² [ANYmal](https://arxiv.org/html/2505.22974v2)；Rudin 的足端加速度 Σ‖ẍ_f‖² [Rudin](https://arxiv.org/pdf/2209.12827)；whole-body badminton S1 的 touchdown speed / step height / foot posture / no-double-flight [WBB](https://arxiv.org/html/2511.11218)
- 步态时钟按阶段关掉：Feet swing 追球阶段 3.0、射门阶段 0.0 [T1 striker](https://arxiv.org/html/2512.06571v2)；站立命令时把 gait clock 观测置零 [Booster Gym](https://arxiv.org/html/2506.15132v1)
- 准备姿态和回位：stand still if no target 16 + face the net 0.5，击球后涌现回到中心 [ANYmal](https://arxiv.org/html/2505.22974v2)；恢复阶段（TTH < 0）的恢复目标奖励 [I2I](https://arxiv.org/html/2602.08370v1)；事件后的 r_post 稳定奖励 [Goalkeeper](https://arxiv.org/html/2510.18002v2)；S2 的默认持拍姿态奖励 [WBB](https://arxiv.org/html/2511.11218)；pelvis facing forward 1.0 [LATENT](https://arxiv.org/html/2603.12686)
- 课程和采样：成功率最低的区域多采样，奖励容差 σ 随表现收紧（去掉后 86% → 23%）[SMASH](https://arxiv.org/html/2604.01158)；σp 2.0 → 0.1、σr 8.0 → 1.0 [WBB](https://arxiv.org/html/2511.11218)；按"0.5 m 内到达"更新地形课程 [Rudin](https://arxiv.org/pdf/2209.12827)；速度命令幅值逐步加大 [Booster Gym](https://arxiv.org/html/2506.15132v1)；把 0.4–0.7 s 与 0.7–1.0 s 的飞行时间分档评测 [Goalkeeper](https://arxiv.org/html/2510.18002v2)
- 不可达样本：0.4 s 的不可达情况下，策略放弃但避免过度运动 [ANYmal](https://arxiv.org/html/2505.22974v2)
- 一个 episode 多个目标、起点多样：每个 episode 6 个目标，相隔 2 s [ANYmal](https://arxiv.org/html/2505.22974v2)；每个 episode 6 个击球点 [WBB](https://arxiv.org/html/2511.11218)；每 2 s 一个球、共 8 个 [LATENT](https://arxiv.org/html/2603.12686)；从其他环境的中途状态重置 [Goalkeeper](https://arxiv.org/html/2510.18002v2)；从趴、仰、站等概率开始 [OP3](https://arxiv.org/html/2304.13653v2)
- 分阶段的证据：去掉步法阶段 S1，要么训练失败，要么成功率只有 61%；S3 退火掉辅助项后能量和加速度明显下降 [WBB](https://arxiv.org/html/2511.11218)
- 约束 RL：把正则代价约束在正常行走的 1.5 倍以内，成功率 79.5% 对 64.8%/43.4%，能量 108.6 对 255.8 J/s [T1 striker](https://arxiv.org/html/2512.06571v2)；臂电流 < 8 A [ANYmal](https://arxiv.org/html/2505.22974v2)
- 摔倒处理：soccer teacher 摔倒即终止；full agent 不终止，但冻结正奖励并每步扣分 [OP3](https://arxiv.org/html/2304.13653v2)；Termination −1000 [T1 soccer](https://arxiv.org/html/2511.03996v1)；fall −200 [LATENT](https://arxiv.org/html/2603.12686)；基座过低或速度过大时提前终止 [Booster Gym](https://arxiv.org/html/2506.15132v1)
- 训练规模参照：同样是 4096 个环境的有 ANYmal、whole-body badminton（三阶段共 12.4 h，单张 4090）、PACE、Rudin（2000 iterations 约 1 h）[WBB](https://arxiv.org/html/2511.11218)；[Rudin](https://arxiv.org/pdf/2209.12827)。T1 soccer 用了 16,384 个环境，8×V100 约 1 天 [T1 soccer](https://arxiv.org/html/2511.03996v1)

### Inferences
以下全部是基于上面事实的推断，没有在我们的环境里验证过。
1. **观测**：actor 加两样，一是站位点相对躯干的 xy（躯干系），二是 time-to-go（球下降到 1.0 m 的剩余时间），截断到大约 [−1, 2.5] s，到达后变为负值。critic 额外给下一个站位点和下一次的 time-to-go。前提是比赛评测环境里也能算出这两个量；训练环境和提交配置必须同步。
2. **把"瞬间判定"改成"时间窗判定"**：奖励在最后 T_r 发放，T_r 取预算的 15–25% 或固定 0.2–0.3 s；成功条件加上"到达时躯干水平速度低于阈值、倾角小于阈值"，或者"到达后保持 0.2–0.3 s"。这样直接惩罚"倾过去够到 0.3 m"的伪成功，逼出急停。
3. **稠密引导要能撤**：训练前期用 Rudin 的方向偏置或 WBB 的死区跟踪，任务成功率到 50% 左右时撤掉或减弱，避免它压过"省力、稳定"的偏好。PACE 的伪速度目标（v* = k·位置误差，限幅）适合用来教"减速到点"，并在 time-to-go 很小时关掉。
4. **防拖延**：长预算样本加 stall penalty，同时检查 time-out 是否被自举。Rudin 在剩余时间可观测的前提下去掉自举后训练更稳。
5. **稳定项**：以 Booster Gym 的权重为底；upright 改成 OP3 式死区形状，避免压制起跑前倾；加足端加速度或连杆竖直加速度惩罚，专门压急停时的砸地；去掉 no-double-flight，允许跑动；gait clock 只在 time-to-go 较大时开启，或者干脆不用（ANYmal 和 WBB 都没用时钟，步态是涌现的）。
6. **准备姿态 / split-step 类比**：到达后（TTH < 0）给"准备关节姿态 + 面向球网 + 双脚间距 + 低基座速度"的保持奖励（ANYmal stand-still、goalkeeper r_post、I2I recovery）。split-step 本身没有先例。可以试的类比是"对方击球时刻（新目标出现时）双脚着地、膝弯、基座速度低"，作为低权重的事件奖励，效果未知。
7. **课程**：在（距离、方向、time-to-go）网格上做失败区域多采样（SMASH）。按 T1 已知的约 1.0–1.4 m/s 最大线速度给每个距离设下限时间，再逐步收紧到 0.5 s 级。保留约 10% 的不可达样本，只奖励"不摔、不乱动"（ANYmal）。成功半径从 0.5 m 收紧到 0.3 m（SMASH/WBB 的 σ 收紧）。
8. **episode 结构**：一个 episode 连续 4–8 个站位点（参照 ANYmal、WBB、LATENT），部分环境从中途状态重置（goalkeeper），让"急停后再起动"成为常规训练内容。
9. **阶段规划**：按 WBB 的顺序，先步法（带全部 shaping），再上挥拍，最后退火掉步法辅助项。保留的全局安全项可以考虑改成约束 RL（T1 striker 的 1.5 倍正则预算），但需要自己实现 N-P3O 或类似算法。

### Gaps
- 没有任何先例做过 split-step 或"对方击球时刻"的事件奖励；"0.5 s 级预算 + 3 m 级位移"的人形先例也没有。
- 急停没有专门的奖励先例，只有 Rudin 的 T_r 窗口和冲击惩罚这两种间接手段。
- T1 跑步（带腾空期）的可行速度上限没有公开数据。
- 多数论文没有公开的完整奖励权重（WBB、HITTER、PACE、SMASH、I2I），上面的权重建议只能以 Booster Gym / T1 striker / OP3 / ANYmal 公开的数值为准。
