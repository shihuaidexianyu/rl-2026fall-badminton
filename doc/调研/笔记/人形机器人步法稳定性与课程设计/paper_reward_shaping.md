# 无动捕模仿条件下，让双足/人形 RL 步态稳定、成形的奖励塑形与约束：文献笔记

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../人形机器人步法稳定性与课程设计.md)。人体经验律和 LIP/刚腿模型只在各自假设下成立，不能作为 T1 的硬速度或稳定边界。

> 写作约定：先结论后细节；公式和参数尽量按原文抄录，符号沿用原文；"[较早]"标记 2022 年以前的结果；"未核实"表示只在二手摘要或推断中出现、没在原文里看到。除特别说明，所有 PDF 均于 2026-11-04 从 arXiv 下载后在本地抽取文本核对。
> 术语速查：**ZMP**（zero moment point，地面上接触力水平力矩为零的点，平足不翻转要求它落在支撑多边形内）；**support polygon**（支撑多边形，接触点的凸包）；**capture point / DCM / XCoM**（在线性倒立摆 LIP 模型下三者等价：x + ẋ·√(z/g)，即"踩到这里就能停下"的点；XCoM 到支撑多边形边缘的距离叫 margin of stability，MoS）；**CAM**（centroidal angular momentum，绕质心的整体角动量）；**duty / swing ratio**（一个步态周期内支撑/摆动所占比例，摆动比 > 0.5 才可能出现腾空相即"跑"）。

## 1. 时钟/相位类步态奖励：Siekmann 2021 的周期奖励组合、后续人形工作的步态时钟/相位观测、随速度切换步态的做法

### Takeaway
相位类奖励的通用骨架是：每只脚有一个周期相位，用平滑的"期望接触概率" C(φ) 把周期切成摆动/支撑两段，摆动段罚足底力、支撑段罚足速度；改变摆动比 r（或 duty）、左右相位差 θ、步频 f 就能指定站、走、跑、单/双脚跳。它在 Cassie、Mini Cheetah、Unitree H1/G1、Booster T1 上都训练稳定并上了实机，但会牺牲一部分最优性（WTW 报告高线速度+高角速度组合下跟踪变差），多步态同训还需要"过渡惩罚"或"按步态 ID 路由奖励"，否则会混成四不像或训练崩掉。速度到步态参数的映射，多数工作是手工给的；Crowley 等在 Cassie 上用仿真搜索后发现，高速时最优的是**更低步频 + 更长腾空**，和"跑得快就要步频高"的直觉相反。

### Cited Findings

#### Siekmann et al. 2021（Cassie，ICRA 2021，实机）[较早]
- 奖励写成 n 个分量之和：R(s,φ) = β + Σ_i R_i(s,φ)，R_i = c_i · I_i(φ) · q_i(s)。c_i 是系数（符号决定奖/罚），I_i 是"该相位是否激活"的二值随机变量，q_i 是测量量（如足底力范数）。I_i 的起止时刻 A_i、B_i 服从 Von Mises 分布 A_i~Φ(2πa_i, κ)、B_i~Φ(2πb_i, κ)，P(I_i=1) = P(A_i<φ)(1−P(B_i<φ))；训练时直接用期望 E[R] = Σ c_i·E[I_i(φ)]·q_i(s) + β。作者说边界处的这种平滑"usefully encourage[s] more stable and consistent learning" — [Siekmann 2021](https://arxiv.org/abs/2011.01387)
- 单脚的基本单元：摆动段 c_frc = −1、c_spd = 0（罚力不管速度）；支撑段 c_spd = −1、c_frc = 0（罚速度不管力）；摆动占比 r ∈ (0,1)，支撑占 1−r 紧随其后。双足：E[R_bipedal] = E[C_frc(φ+θ_left)]·q_left_frc + E[C_frc(φ+θ_right)]·q_right_frc + E[C_spd(φ+θ_left)]·q_left_spd + E[C_spd(φ+θ_right)]·q_right_spd。双脚跳 |θ_left−θ_right| ≈ 0；走和跑 ≈ 0.5；介于二者之间得到 galloping；skipping 需要 4 个相位且相位差 ≈ 0.5 — [Siekmann 2021](https://arxiv.org/abs/2011.01387)
- 附录表 II 的测量量（全部用 1−exp(·) 核，取值在 [0,1]）：q_frc = 1−exp(−ω‖foot frc‖²/100)；q_spd = 1−exp(−2ω‖foot spd‖²)；q_ẋ = 1−exp(−2ω|ẋ_des−ẋ|)，q_ẏ 同理；q_orientation = 1−exp(−3(1−(q_actᵀq_des)²))；q_action_diff = 1−exp(−5‖a_t−a_{t−1}‖)；q_torque = 1−exp(−0.05‖τ‖)；q_pelvis_acc = 1−exp(−0.10(‖pelvis_rot‖+‖pelvis_acc‖)) — [Siekmann 2021](https://arxiv.org/abs/2011.01387)
- 多步态（含站立）总奖励：E[R_multi] = 0.400·E[R_bipedal] + 0.300·E[R_cmd] + 0.100·E[R_smooth] + 0.100·(ω−1)·q_standing_cost + 0.100·(−1)·q_hop_sym + 1。其中 ω = (1+exp(−50(r_swing−0.15)))⁻¹，正常行走（摆动比 0.35–0.7）时 ≈1、站立（摆动比≈0）时 ≈0，用来在站立时关掉速度/力项；hop 对称项 q_hop_sym = 1−exp(−err_sym·exp(−5|sin(2π(θ_left−θ_right))|))（两脚相位接近时才生效，惩罚两脚前后/左右距离）；站立代价 q_standing_cost = 1−exp(−(err_sym + 20·q_action_diff)) — [Siekmann 2021](https://arxiv.org/abs/2011.01387)
- 策略输入：时钟 p = {sin(2π(φ+θ_left)/L), sin(2π(φ+θ_right)/L)}（L 为周期步数）加上各相位占比 r；2×128 LSTM，40 Hz 输出 10 个关节目标 + 10 组 PD 增益增量，PD 2 kHz；PPO 中加了 mirror loss；每个策略 1.5 亿样本、24–36 小时 — [Siekmann 2021](https://arxiv.org/abs/2011.01387)
- 步态切换经验：固定相位差、只在训练中改变摆动比，就能学会"从走过渡到跑"和"不同腾空时间的跳"；同时改变相位差和摆动比"appears to be a challenging learning problem"，会学成不对称行走而不是双脚跳、或各步态的混合，因此引入只在特定步态被命令时生效的 transition penalties（hop 时惩罚两脚距离、站立时加站立代价） — [Siekmann 2021](https://arxiv.org/abs/2011.01387)
- 实机只有定性展示（户外上下马路牙子的 hop、跑过小凸起、跑下 5 级台阶），没有报告摔倒率等定量指标 — [Siekmann 2021](https://arxiv.org/abs/2011.01387)

#### Walk These Ways（Margolis & Agrawal，CoRL 2022，Mini Cheetah 四足实机）——相位平滑公式被后续人形工作沿用
- 期望接触状态：C_cmd(t_foot) = Φ(t,σ)(1−Φ(t−0.5,σ)) + Φ(t−1,σ)(1−Φ(t−1.5,σ))，Φ 为正态 CDF，作为 Siekmann 的 Von Mises 的近似 — [WTW](https://arxiv.org/abs/2212.03238)；官方代码中 σ 对应 `kappa_gait_probs = 0.07`，`gait_force_sigma = 50.`，`gait_vel_sigma = 0.5` — [WTW 代码 legged_robot_config.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot_config.py)
- 摆动期力跟踪在代码中为 reward = Σ_foot −(1−C_foot)·(1−exp(−‖f_foot‖²/σ_cf))（再除以 4），论文表中权重 −0.08；支撑期速度跟踪同构，权重 −0.08 — [WTW 代码 corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)；[WTW](https://arxiv.org/abs/2212.03238)
- 总奖励形式 r_task·exp(c_aux·r_aux)（c_aux = 0.02），保证总奖励是任务奖励的正线性函数，防止辅助惩罚压过任务奖励时学会"提前结束回合" — [WTW](https://arxiv.org/abs/2212.03238)
- 代价：加入步态/行为参数（MoB）后，"can come at a cost to in-distribution task performance, specifically limiting the robot's flat-ground sprinting performance"；不受步态约束的基线在高线速度+高角速度组合下跟踪更好 — [WTW](https://arxiv.org/abs/2212.03238)
- 附录 C：更高的步频是高速奔跑获得良好跟踪的必要条件（四足） — [WTW](https://arxiv.org/abs/2212.03238)

#### HugWBC（Xue et al.，RSS 2025，Unitree H1 实机）
- 行为命令 b_t = [f, l, h, p, w, ψ, φ_1, φ_2, φ_stance]：步频、最大抬脚高度、躯干高度、俯仰、腰部偏航、左右相位差、两脚相位、duty。φ_{t+1,1} = φ_{t,1} + f·dt，φ_2 = φ_1 + ψ；走 ψ = 0.5，双脚跳 ψ = 0；站立时两脚相位固定 0.25；单脚跳时腾空腿相位固定 0.75 — [HugWBC](https://arxiv.org/abs/2502.03206)
- C(φ) = Φ(φ̄/σ)[1−Φ((φ̄−0.5)/σ)] + Φ((φ̄−1)/σ)[1−Φ((φ̄−1.5)/σ)]，φ̄ 是按 duty 把支撑段映射到 [0,0.5]、摆动段映射到 [0.5,1] 的"均一化相位"；但论文对所有步态都固定 φ_stance = 0.5。脚注说"跑"可以由高速度 + 小 duty 命令得到，但正文并未训练小 duty — [HugWBC](https://arxiv.org/abs/2502.03206)
- 接触—摆动奖励 r_contact = −Σ_i[1−C(φ_i)][1−exp(−‖f_i‖²/σ_cf)] − Σ_i C(φ_i)[1−exp(−‖v_i,xy‖²/σ_cv)]，σ_cf = 50、σ_cv = 5，权重 −2；抬脚轨迹奖励 `Σ_i[1−C(φ_i)](l_target − l_foot)²`，目标高度由五次多项式生成（保证摆动起止速度/加速度为零），权重 −30；躯干高度 −40；髋关节偏离 −2；"feet symmetry"（两脚相位相同时惩罚两脚 xz 位置差）−5；终止 −200；线速度跟踪 exp(−‖·‖²/0.2) 权重 2 — [HugWBC](https://arxiv.org/abs/2502.03206)
- 命令范围：vx 课程从 [−0.6, 0.6] 扩到 [−0.6, 2.0] m/s；f ∈ [1.5, 3.5] Hz；l ∈ [0.1, 0.35] m。作者观察到高速时跟踪误差更大，"dynamic stability of the robot decreases at high speeds"；单脚跳需单独策略 — [HugWBC](https://arxiv.org/abs/2502.03206)

#### Booster Gym（2025，Booster T1 实机）——与本项目同一机器人
- 观测里加入步态时钟 (cos(2πft), sin(2πft))；**站立时把时钟置零**，使同一策略能在站立和行走间切换。奖励里的 "Feet swing = 1_feet_swing·1_swing_period" 权重 3.0；因为 Isaac Gym 碰撞估计简化，用脚到地面的高度差而非接触力判断是否抬脚 — [Booster Gym](https://arxiv.org/abs/2506.15132)
- 其余权重：存活 0.025；x/y 速度跟踪 1.0，偏航 0.5；base height (h_des−h)² −20；orientation ‖g‖² −5；torque −2e−4；torque tiredness ‖τ/τ_max‖² −1e−2；power max(τ·q̇,0) −2e−4；v_z² −2；‖ω_xy‖² −0.2；action rate −1.0；feet slip −0.1；feet yaw −1.0；feet roll −0.1；feet distance max(d_ref−d,0) −1.0。每帧总奖励裁剪到 ≥ 0，避免负奖励诱导提前终止；回合 30 s、50 Hz；速度命令有课程，并以一定概率命令"站着不动" — [Booster Gym](https://arxiv.org/abs/2506.15132)

#### 其他开源人形实现
- unitree_rl_gym（G1）：周期 0.8 s、左右相位差 0.5，leg_phase < 0.55 视为支撑；奖励 Σ ¬(contact XOR is_stance)，抬脚高度目标 0.08 m — [unitree_rl_gym g1_env.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_env.py)
- Humanoid-Gym（XBot）：cycle_time 0.64 s；sin(2πφ) ≥ 0 左脚支撑、< 0 右脚支撑、|sin| < 0.1 时双支撑；摆动腿给一个正弦形关节参考（髋俯仰幅值 0.17 rad、膝 2 倍）——这是手写的运动学参考，不是动捕；feet_contact_number 匹配 +1、不匹配 −0.3（权重 1.2）；joint_pos 1.6；抬脚目标 0.06 m；`only_positive_rewards = True` — [Humanoid-Gym 代码](https://github.com/roboterax/humanoid-gym/blob/main/humanoid/envs/custom/humanoid_env.py)；[配置](https://github.com/roboterax/humanoid-gym/blob/main/humanoid/envs/custom/humanoid_config.py)；[Humanoid-Gym 论文](https://arxiv.org/abs/2404.05695)

#### 不用时钟的替代：van Marum et al. 2024（Digit 实机）
- 只用速度+朝向奖励训练会学成双脚蹦跳；可修正的办法有 base height 奖励、时钟奖励+输入、调探索噪声、接触切换奖励、单脚接触奖励，作者认为"most reliable and unconstrained"的是单脚接触奖励：非站立命令下，若过去 0.2 s 内出现过单脚着地则给 1，否则 0；站立命令下恒为 1（不显式奖励双脚着地，因为那会惩罚抗扰所需的恢复步、并让走→停时选最近而非最稳的站姿）— [van Marum 2024](https://arxiv.org/abs/2404.19173)
- 奖励表：x/y 速度 e^{−5·(·)²} 权重 0.15+0.15；偏航朝向 e^{−300·qd} 0.1；roll/pitch e^{−30·qd} 0.2；单脚接触 0.1；base height e^{−20|p_z−c_h|} 0.05；feet airtime Σ(t_air,f − 0.4)·1_touchdown 1.0（去掉它步频会偏高）；脚朝向、脚位置、手臂位置、base 加速度若干小权重 — [van Marum 2024](https://arxiv.org/abs/2404.19173)
- 实机对比：加强训练推力分布后的 "Single Contact++" 在其 [79, 214] N × [200, 500] ms 的推扰测试中全部成功，最大测到拉力装置上限 258 N@500 ms；作者把时钟控制器的一类异常脚步归因于站立↔行走切换时时钟信号突变 — [van Marum 2024](https://arxiv.org/abs/2404.19173)
- Isaac Lab 内置的 `feet_air_time_positive_biped`：仅单脚支撑时，取两脚"当前模式持续时间"（着地则为触地时长，腾空则为腾空时长）的最小值，截断到 threshold，命令速度 ‖v_xy‖ ≤ 0.1 时置零；G1 配置 threshold 0.4 s、权重 0.25 — [Isaac Lab v2.3.2 rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py)；[G1 rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py)

#### 随速度切换步态
- Crowley et al.（ICRA 2023，Cassie）：步态由摆动比 ratio 和步频 freq 决定；以往工作 [11] 用手调的分段线性映射（ratio 0.4–0.8、freq 1.25–1.875）。作者在 0–5 m/s 上围绕该映射分别加 ±0.2、±0.625 的均匀扰动训练单一策略，再在仿真里逐速度搜索，评分 = 速度误差、cost of transport、平均扭矩、平均电机速度四项等权（摔倒记 0 分）。结果：最优步频"much lower ... than anticipated"，偏好长步幅和明显腾空，即使只按速度跟踪打分也如此；Cassie 步态的步长/步频随速度变化趋势与人类跑步文献高度相似 — [Crowley 2023](https://arxiv.org/abs/2508.03070)（引用 [11] 应指 Siekmann 系工作，编号未核对）
- Peng, Bao & Zhou 2025（Unitree G1）：观测加 sin/cos 相位和 one-hot 步态 ID（站、走、跑、走→停 W2S、跑→走 R2W）；"reward routing" 用步态掩码只激活当前步态的奖励项；三阶段课程（先走 → 加站立和 W2S → 加跑和 R2W，速度上限扩到 4.0 m/s）；文中按命令速度带滞回地自动切换 ID（命令低于 0.1 m/s 进入 W2S、持续约 1.5 s 进入站立；R2W 有 2.5 s 稳定时长，细节仅部分核对）。消融（同等预算）：完整方法平均回合长 972.6、回报 89.3；去掉课程 31.26 / 2.45；去掉路由 11.59 / 0.00 — [Peng 2025](https://arxiv.org/abs/2505.20619)
- Fu et al. 2021（A1 四足）：多速度朴素联合训练只学出 walk 和 trot 两种模式（高速仍在 trot，不省能）；改为先在 0.375/0.9/1.5 m/s 三个速度各训专家，再把专家蒸馏进速度条件策略，监督损失线性退火 — [Fu 2021](https://arxiv.org/abs/2111.01674) [较早]

### Inferences
- 对"限时赶到站位点"的任务，时钟的好处是起步快、步态规整、可直接命令"站立"（Booster 的时钟置零）；坏处是固定周期会强迫最后一步按节拍落地，难以做"不规则的刹车步"。van Marum 的单脚接触奖励或 Isaac Lab 的 biped air-time 奖励是不强加节拍的替代，二者都已有现成实现。
- 要出现真正的"跑"（腾空相），需要摆动比 > 0.5（或 duty < 0.5）；HugWBC 固定 duty = 0.5，所以它并没有演示带腾空的跑。若用相位奖励学跑，应把 duty/摆动比作为命令或课程变量，并参照 Crowley：高速段未必要提高步频。
- WTW 论文表中摆动力项印成 exp{−|f|²/σ}，与负权重组合在语义上相反（会惩罚"不受力"）；公开代码是 −(1−C)(1−exp(−f²/σ))，复现时应以代码为准。WTW 附录称 Φ 为正态 CDF，但印刷式是 PDF 的写法，应按 CDF 理解。
- 多步态同训时奖励互相打架是普遍问题（Siekmann 的过渡惩罚、Peng 的路由消融都证明了这一点），给"加速/跑/刹车/站定"分别配奖励时，按模式掩码比全部常开更稳。

### Gaps
- Siekmann 2021 没给出 Von Mises 的 κ 取值；HugWBC 的 σ 取值没在正文找到；Booster Gym 的步频 f 取值没提取到。
- 没找到在同一人形平台、同等算力下"时钟奖励 vs 无时钟奖励"在仿真任务成功率上的严格对比；van Marum 的对比是实机抗扰，基线是早先的时钟奖励设计。
- Peng 2025 的跑步只在仿真里展示，实机只验证了站、走、走→停。

## 2. 基于稳定性理论的项：ZMP、capture point/DCM、XCoM/margin of stability、支撑多边形、质心角动量

### Takeaway
显式使用这些量的 RL 工作主要有四类：(a) 站立推扰恢复（Valkyrie、iCub，仿真）用 capture point 推出的 CoM 速度目标、"CoM 投影在支撑多边形内"的布尔奖励、整体动量最小化；(b) 2025 年的 LIPM 引导奖励（点足双足 TRON1，实机），消融显示成功率明显提升（台阶 41.4% → 80.3%）；(c) 用 CAM 跟踪/阻尼奖励塑造手臂摆动（MIT 人形，实机，可恢复的扰动范围比固定手臂大约 23%）；(d) CLF-RL 用 H-LIP 参考 + Lyapunov 奖励（G1 实机，CoM 速度跟踪误差比单纯跟踪奖励低 24.4%）。但没有找到"在同等预算下，ZMP/CP 项优于简单的朝向/高度项"的干净对比；主流人形训练配置（Isaac Lab G1、Booster Gym、HugWBC）都只用朝向、高度、速度等简单项。XCoM/MoS 作为奖励的人形 RL 论文没有找到。

### Cited Findings
- Yang et al.（Humanoids 2018，Valkyrie，仿真）[较早]：capture point x_CP = x_CoM + ẋ_CoM·√(z_c/g)；不迈步可承受的最大冲量 J_reject = m·√(g/z_c)·Δ_COP（Δ_COP 为 CoM 到推力方向支撑多边形边界的距离）；Valkyrie 137 kg、CoM 高 1.1 m、支撑多边形 0.26 × 0.38 m，算得矢状面约 53 N·s、侧向约 78 N·s。奖励 r = r_pose + r_CoMpos + r_CoMvel + r_GRF + r_contact + r_power，每项 r̃ = exp(−α(x_target − x)²)：水平 CoM 位置目标是支撑多边形中心；水平 CoM 速度目标由 capture point 推出（腾空时 CP 无效，该项置 0）；竖直 CoM 速度目标为 0；每只脚 GRF 目标 671.3 N（体重均分） — [Yang 2018/2020](https://arxiv.org/abs/2002.02991)
- Ferigo et al. 2021（iCub，仿真）：奖励分正则项、稳态项（仅双支撑时激活）、瞬态项。稳态项含 "CoM 地面投影是否在支撑多边形内"的布尔奖励（多边形每边内缩 2.5 cm 留裕度）、水平 CoM 速度目标"从 CoM 投影指向支撑多边形中心、幅值乘以 LIP 的 ω₀ = √(g/z)"；瞬态项含整体质心动量（线+角）范数最小化、两脚 CoP 处竖直力各为体重一半、CoP 位于脚底中心、脚底平行地面等。每次试验训练 2000 万步，约合真实机器人 7 天经验；作者指出策略倾向用小跳代替完整迈步 — [Ferigo 2021](https://arxiv.org/abs/2104.14534)
- LIPM 引导 RL（Su et al. 2025，LimX TRON1 点足双足，仿真+实机）：期望 CoM p̂_com = p_ZMP + (z/g)·k_p·(v_cmd − v_xy)；稳定奖励 r_stable = exp(−‖p̂_com − p_com‖² − |z_c − z| − (|θ̇_roll| + |θ̇_pitch|))（后一项对应 LIP 的"质心角动量为零"假设）；奖励融合 r = r_stable + r_stable·r_vel，使速度奖励只在稳定时才起作用；稳定奖励单独一个 critic — [LIPM-Guided RL](https://arxiv.org/abs/2509.09106)
- 同文消融（3 个种子、1024 个环境、每次 10 s，取训练中最难地形）成功率：台阶 去掉稳定奖励 41.43±5.14% / 去掉稳定 critic 52.72±4.65% / 完整 80.30±4.43%；斜坡 66.05 / 69.76 / 75.2%；离散块 76.56 / 79.26 / 82.81%；粗糙地面 78.94 / 81.71 / 85.03%；朝向误差也从 0.10–0.12 降到 0.05–0.06 — [LIPM-Guided RL](https://arxiv.org/abs/2509.09106)
- CAM 正则的手臂多智能体 RL（Lee, Jeon & Kim 2025，MIT 的人形平台，腿 10 + 臂 8 个驱动关节，仿真+实机）：手臂和腿各一个 actor，只通过基座状态和 CAM 观测耦合。手臂奖励：竖直 CAM 跟踪 r_CAM = exp(−((k̂_zG − k_zG)/(1+|k̂_zG|))²/σ)，参考 CAM 由 A_G(q)·q̇_ref（把速度命令嵌入广义速度）算出；水平 CAM 阻尼 r_dCAM = −min(0, Σ_{i∈{x,y}} k_iG·k̇_iG)（惩罚水平角动量继续增长） — [CAM-MARL 2025](https://arxiv.org/abs/2507.04140)
- 同文结果：竖直地面反力矩 M_z 分布更窄、峰值最低；不加 CAM 奖励的"被动摆臂"峰值更高、分布更宽；在 x/y 方向 [−15, 15] N·m 随机扭矩扰动下，可恢复区域比固定手臂基线大约 23%；3 N·m 三轴扭矩扰动后约 1 s 恢复稳定行走 — [CAM-MARL 2025](https://arxiv.org/abs/2507.04140)
- Peng 2025（G1）用整体角动量奖励促成反相摆臂：R_momentum = −(L²_total,z − 0.4(L_la,z − L_ra,z)²)，权重 "Arm–leg momentum balance" 5.0 — [Peng 2025](https://arxiv.org/abs/2505.20619)
- CLF-RL（Olkin 等，IEEE RA-L 2025 年 12 月接收，G1 实机）：用 H-LIP（在线、速度条件）或 HZD 步态库生成参考；V = ηᵀPη 为跟踪误差 η 的 Lyapunov 函数；r_v = w_v·exp(−V_t/σ_v)，衰减奖励 r_V̇ = −w_V̇·clip((V̇_t + λV_t)/σ_V̇, 0, 1)（V 衰减不够快才罚，V̇ 用有限差分）。对比"只有跟踪奖励"：CoM x 向速度误差均值 7.3 vs 9.6 cm/s（−24.4%），摆动脚踝 x 向 17.2 vs 21.1 cm/s（−18.4%），roll/pitch/yaw 误差均值降 4.7–8.5% — [CLF-RL](https://arxiv.org/abs/2508.09354)
- Kim et al. 2024 把"COM 高度在合理范围、COM 坐标系倾斜不过大"写成概率约束（违反概率阈值 0.025），而不是奖励 — [Kim 2024](https://arxiv.org/abs/2308.12517)
- 作为对照，Isaac Lab G1 的默认奖励只有速度跟踪、`flat_orientation_l2`（−1.0）、终止 −200、biped air time、feet slide、关节偏离/限位、action rate、力矩、加速度等，没有任何 ZMP/CP 项 — [Isaac Lab G1 rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py)

### Inferences
- "在截止时刻停在站位点 0.3 m 内"在 LIP 意义上就是"到点时 capture point/DCM 落在支撑多边形内且接近目标"。把 ξ = p_CoM + v_CoM·√(z/g) 与目标点的距离做成到点时刻附近的奖励或终止约束，比只看 base 位置更能区分"刚好冲过去"和"真的刹住了"。这是推断，文献里没有在类似任务上验证过。
- LIPM 论文的乘法融合 r_stable·r_vel 是"速度奖励只在稳的时候才给"的一种简单写法，可以直接迁移到"移动速度 × 稳定度"。
- T1 右手持拍，右臂不能自由做反相摆臂；CAM 类奖励只能靠左臂、腰部偏航来补偿，而挥拍本身会产生很大的偏航角动量，因此 CAM 阻尼项可能对"挥拍 + 步法"组合更有意义（推断）。
- 现有证据只说明"在已有奖励上加稳定性项有帮助"（LIPM、CAM、CLF 的消融），不能说明它们优于调好的朝向/高度项；值得做 A/B 实验，不应直接假设更好。

### Gaps
- 没找到把 XCoM/margin of stability 当作奖励的人形 RL 论文；搜索只出现外骨骼/简化双足模型的相关结果，未核实。
- 没找到近年大规模并行人形 RL 中以 ZMP 误差为奖励的工作（搜索摘要里只有 2008 年 IFAC 的早期工作，未核实）。
- 所有稳定性项的消融都没有与"仔细调过的朝向/高度/角速度项"做同等预算对比。

## 3. 落脚点类项：Raibert 启发式奖励（Walk These Ways）及人形对应物；抬脚高度、足底打滑、接触力平滑

### Takeaway
WTW 的 Raibert 奖励是"脚在机体坐标系下的 xy 位置"与"名义站位 ± 相位·速度·(0.5/f)"之差的平方和，权重 −0.2（四足）。人形工作里很少直接照搬，更多是：脚间距/脚位置/脚朝向项（Booster Gym、van Marum）、用 H-LIP 步长生成参考（CLF-RL）、抬脚高度跟踪（WTW、HugWBC 五次多项式、Kim 2024 的平均约束）、打滑罚（几乎所有工作）、落地冲击罚（Li 2024 的 r(F_z, 0)、Humanoid-Gym 的接触力上限、足球论文的膝关节扭矩峰值罚）。抬脚高度可以按场景调（WTW：抬高能过台阶/平台，但会影响其他指标）。

### Cited Findings
- WTW Raibert 奖励（代码）：phases = |1 − 2·foot_index| − 0.5（∈ [−0.5, 0.5]）；desired_xs_offset = phases·v_x,des·(0.5/f)；desired_ys_offset = phases·(ω_z,des·stance_length/2)·(0.5/f)（后腿取反）；名义 ys = ±stance_width/2、xs = ±stance_length/2（默认 0.3 m、0.45 m，或由命令给出）；reward = Σ (desired − actual)²；论文权重 −0.2 — [WTW 代码](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)；[WTW](https://arxiv.org/abs/2212.03238)
- WTW 解释为什么用 Raibert 而不是"固定两脚间距"：后者会在快速转弯时惩罚两脚必须的相对横移 — [WTW](https://arxiv.org/abs/2212.03238)
- WTW 抬脚高度（代码）：摆动相位 phases_swing 从 0 升到 1 再降回 0，target = h_cmd·phases_swing + 0.02（脚半径），奖励 Σ(target − foot_z)²·(1 − C)，权重 −0.6；命令范围 0.03–0.25 m — [WTW 代码](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)；[WTW](https://arxiv.org/abs/2212.03238)
- WTW 其他固定辅助项：v_z² −4e−4；‖ω_xy‖² −2e−5；foot slip |v_foot,xy|² −8e−4；大腿/小腿碰撞 −0.02；关节限位 −0.2；|τ|² −2e−5；|q̇|² −2e−5；|q̈|² −5e−9；一阶/二阶动作平滑各 −2e−3 — [WTW](https://arxiv.org/abs/2212.03238)
- WTW 定量：更高抬脚提升平台地形通过率并优于无步态约束基线；不同步态的功率（J/s）在 3.0 m/s 时 trotting 98±9、pronking 112±5、bounding 127±35、无步态基线 102±14 — [WTW](https://arxiv.org/abs/2212.03238)
- HugWBC 抬脚：`Σ_i[1−C(φ_i)](l_target − l_foot)²`，l_target 由五次多项式给出，满足"支撑期速度/加速度为零、摆动结束时速度/加速度为零、相位切换处速度和加速度连续"，作者认为这有利于稳定和省能；权重 −30 — [HugWBC](https://arxiv.org/abs/2502.03206)
- Booster Gym（T1）：feet slip 1_stance·‖v_feet‖² −0.1；feet yaw ‖ψ_feet − ψ_base‖² −1.0；feet roll −0.1；feet distance max(d_ref − d_feet, 0) −1.0（只罚两脚太近） — [Booster Gym](https://arxiv.org/abs/2506.15132)
- Isaac Lab `feet_slide`（G1 权重 −0.1）罚接触状态下脚的水平速度 — [Isaac Lab rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py)
- Kim 2024 把落脚类目标写成平均约束：接触点平均水平速度（防滑）阈值四足 0.2 m/s、Atlas 0.5 m/s；摆动顶点处的抬脚高度 c_fc = −Σ D_leg/n_leg，阈值四足 −0.05 至 −0.07 m、Atlas −0.15 m；脚高上限（防抬太高）Atlas 0.2 m；步态模式用相位 sin(Φ) < 0 判摆动的概率约束，阈值 0.25 — [Kim 2024](https://arxiv.org/abs/2308.12517)
- Li 2024（Cassie）：落地冲击 r(F_z, 0)（标称权重 10，跑步阶段按表调整）；"脚高跟踪容差"提前终止：|e_z − e_z^r(t) − δz| 超阈值就结束回合，作者称这对学会腾空相特别有效，否则早期训练"robot tends to remain mostly on the ground" — [Li 2024](https://arxiv.org/abs/2401.16889)
- Humanoid-Gym：接触力超过 max_contact_force = 700 N 的部分受罚（权重 −0.01）；foot_slip −0.05；feet_distance、knee_distance 各 0.2 — [Humanoid-Gym 配置](https://github.com/roboterax/humanoid-gym/blob/main/humanoid/envs/custom/humanoid_config.py)
- 足球论文（OP3）：高动态步态和踢球会因脚与地面/球的冲击损坏膝关节齿轮；罚"超过 5 N·m 的扭矩峰值的时间积分"，并加直立奖励（11.5° 阈值）后，策略"rarely broke knee gears" — [Haarnoja 2024](https://arxiv.org/abs/2304.13653)
- van Marum：站立时脚位置 e^{−3|p_feet − c_feet|}（权重 0.05），脚朝向项（非转向时脚尖朝前） — [van Marum 2024](https://arxiv.org/abs/2404.19173)
- CLF-RL 的 H-LIP 参考：给定目标速度先求 H-LIP 步到步（S2S）动力学的不动点 x* = Ax* + Bu*，得到期望步长 u，再通过参考跟踪进入奖励——相当于人形上的模型化落脚点目标 — [CLF-RL](https://arxiv.org/abs/2508.09354)

### Inferences
- 对"急停"，模型化的落脚点项比 Raibert 的"名义站位 ± 速度偏移"更对口：刹车步应落在约 capture point 处（脚在 CoM 前 v·√(z/g)）。一个可行做法是在到点前最后 1–2 步给出 capture-point 落脚目标；这是推断，需实验。
- 纯仿真评测下，打滑罚仍有必要：没有它，策略可能利用接触模型的漏洞"滑过去"刹车。
- 快速小碎步时抬脚过低容易绊脚，但抬脚高度奖励过强会拖慢步频；HugWBC 用相位加权 + 五次多项式目标，比固定高度更不容易与快速步频冲突（推断）。

### Gaps
- 没找到直接照搬 WTW Raibert 奖励并做消融的人形论文。
- Cassie 的落脚点约束行走（Duan et al. 2022）和"在规划落脚点上行走"（Singh et al. 2022）这次没有下载核对，公式未核实。

## 4. 对称：mirror symmetry loss（Yu, Turk & Liu 2018）、对称数据增强与等变策略（Mittal 2024、Su 2024），对步态质量和样本效率的影响

### Takeaway
三种做法：在优化目标里加 mirror loss（Yu 2018，权重 w = 4）；对称数据增强（Mittal 2024，在 ANYmal 任务上最好，mirror loss 会和 RL 梯度互相竞争）；网络结构上强制等变（Su 2024，样本效率和任务表现最好，实机零样本迁移）。效果包括更对称的步态、更低力矩、更快收敛（Yu 2018 仿真）和更少"错步/跛行"（Su 2024）。对本项目最直接的证据是 Yu 2018：给人形右手加 10 kg 负载、仍用对称动作损失训练，学出的是"左侧更用力"的不对称补偿步态。Isaac Lab 2.3.2 + RSL-RL 自带 `RslRlSymmetryCfg`（增强和/或 mirror loss）。

### Cited Findings
- Yu, Turk & Liu 2018（ACM TOG 37(4) Article 144，仿真，DART）[较早]：基础奖励 r = w_v·E_v + E_u + w_l·E_l + E_a + w_e·E_e，E_v = −|v̄ − v̂|（最近 2 s 平均速度），E_u 为躯干/头部直立，E_l = −|c_z|（侧向偏离），E_a 存活奖励，E_e = −‖a‖（a 为关节力矩）。人形 0–5 m/s 跑：w_v = 3、w_ux = 1、w_uy = 1.5、w_uz = 1、w_l = 3、E_a = 9、w_e = 0.15 — [Yu 2018](https://arxiv.org/abs/1801.08093)
- mirror loss：L_sym(θ) = Σ_{i=0}^{B} ‖π_θ(s_i) − Ψ_a(π_θ(Ψ_o(s_i)))‖²（B = 20,000 样本/迭代，作用于策略均值），总目标 L_PPO + w·L_sym，w = 4；作者强调它放在策略优化目标里而不是奖励里，因为它直接依赖 θ，放进奖励会违背 policy gradient 定理的假设 — [Yu 2018](https://arxiv.org/abs/1801.08093)
- 课程：在骨盆处加"虚拟助手"（stable PD 控制器），侧向平衡力（刚度 k_p）和推进力（阻尼 k_d）逐步撤掉；环境中心课程每 p = 3 s 把助力降 k = 25%；学习者中心课程用线搜索找"仍能拿到原回报 60%"的最大步长。没有课程时策略"fail to move forward or/and maintain balance" — [Yu 2018](https://arxiv.org/abs/1801.08093)
- 定量（表 2，Ee 为平均力矩幅值，SI = 2|X_L − X_R|/(X_L + X_R) 越小越对称）：人形走 ECL+MSL 6.2 / SI 0.0082，仅 ECL 7.84 / 0.0685；人形跑 17.10 / 0.0144 vs 18.56 / 0.0391；简化双足走 2.01 / 0.0153 vs 2.98 / 0.1126，降低力矩惩罚的纯 PPO 5.96 / 0.0416（动作发抖）。四个任务上都比基线学得快 — [Yu 2018](https://arxiv.org/abs/1801.08093)
- 不对称任务：人形右手提 10 kg 重物行走，对称动作损失下学到的步态"moves more vigorously on the left side to compensate"；作者指出对称的是动作而非状态，所以允许外观不对称 — [Yu 2018](https://arxiv.org/abs/1801.08093)
- Mittal et al. 2024（ETH/NVIDIA）：mirror loss 写成 L = L_PPO + w·Σ_g E‖K_g[π_θ(s)] − π_θ(L_g[s])‖²，实现中 K_g[π_θ(s)] 当作标签、不回传梯度（Yu 2018 未明说）；数据增强时保留原样本的动作概率作分母（式 6），避免对不完全对称的策略算出极小概率导致不稳定；在随机初始化权重较小时可忽略状态分布比 — [Mittal 2024](https://arxiv.org/abs/2403.04359)
- 同文结论："symmetry augmentation yields the best performance consistently over all the tasks"；加大 w 能降对称损失但"hinders learning"；增强 + 损失并不比只增强更好；初始化权重大时增强效果变差，加一个小的对称损失能恢复对称性但不提升性能。等价目标的回报与差异（越小越对称）：ANYmal-Climb 15.544/1.022 → 17.462/0.124；ANYmal-Push 16.331/2.255 → 18.373/0.424；ANYmal 实机行为接近对称 — [Mittal 2024](https://arxiv.org/abs/2403.04359)
- Su et al. 2024（IROS 2024，Go1 四足用两条后腿"双足"行走等任务）：硬约束等变网络 PPOeqic（等变 actor + 不变 critic）在 4 个任务上样本效率和训练回报都优于数据增强 PPOaug 和普通 PPO；PPOaug 回报更高但样本效率与 PPO 相近。普通 PPO 的 SI 是 PPOaug 的 4 倍、PPOeqic 的 8 倍；双足转向任务里 PPO 反复学出"一只脚在前"的错步站姿并抖动，且"fails to transfer on hardware unless the reward terms are carefully tuned"；对称方法可零样本上实机。转向误差 0.254（eqic）vs 0.265 rad（PPO），CoT 2026 vs 2223 — [Su 2024](https://arxiv.org/abs/2403.17320)
- HugWBC：L = L_AAC + β·L_sym，β = 0.5；作者指出 mirror loss 也适用于本身不对称的步态（左脚单跳与右脚单跳互为镜像） — [HugWBC](https://arxiv.org/abs/2502.03206)
- Kim 2024：把对称写成平均约束 E‖μ_θ(s) − Ψ_a(μ_θ(Ψ_s(s)))‖₁ ≤ d_sym（阈值 0.1，训练后约 0.07–0.08） — [Kim 2024](https://arxiv.org/abs/2308.12517)
- Siekmann 2021 的 PPO 中也加了 mirror loss（引用 Abdolhosseini et al., MIG 2019 "On learning symmetric locomotion"） — [Siekmann 2021](https://arxiv.org/abs/2011.01387)
- 工具链：Isaac Lab v2.3.2 的 `RslRlSymmetryCfg` 字段为 `use_data_augmentation`（默认 False）、`use_mirror_loss`（默认 False）、`data_augmentation_func`、`mirror_loss_coeff`（默认 0.0），并附 ANYmal 的镜像函数示例 — [symmetry_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/symmetry_cfg.py)；[ANYmal 示例](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/symmetry/anymal.py)。RSL-RL 主分支（2026-11-04 抓取）的 PPO 对循环网络策略会报错 "Symmetry augmentation is not supported for recurrent policies" — [rsl_rl ppo.py](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py)

### Inferences
- T1 右手持拍，质量分布和任务（正手/反手站位）都不左右对称。数据增强的前提是 MDP 真对称（转移不变），持拍会破坏这一点，增强会引入"动力学不对"的样本；mirror loss 是软约束，可只作用于腿部动作、或用小系数，更稳妥。Yu 2018 的 10 kg 负载实验说明"对称动作损失 + 不对称负载"仍能学出合理的补偿步态，但那是 2018 年的仿真结果，且右臂没有任务。
- 羽毛球步法里左右横移的需求大致对称，若站位命令按场地镜像，腿部对称约束可能同时提升样本效率和左右两侧的成功率一致性（推断，需实验）。
- 若项目的 RSL-RL 版本也限制循环网络，使用对称功能前要先确认策略是 MLP。

### Gaps
- 没找到在"手持不对称负载 + 限时步法"条件下量化对称方法效果的人形工作；Abdolhosseini 2019 对四种对称做法的比较这次没核对原文。
- Mittal 2024 的会议出处（据记忆为 ICRA 2024）未核实。

## 5. 能耗与约束：能量/力矩/CoT 最小化促成步态（Fu 2021）、Constraints as Terminations（CaT 2024）、约束 RL 表达风格（Kim 2024）、正则权重课程

### Takeaway
能耗：Fu 2021 只用"速度跟踪 + α·(−τᵀq̇) + 存活奖励"，就让 A1 在低/中/高速分别出现 walk/trot/bounce，并在实机上复现；去掉能耗项会出现高频"点地"步态。约束：CaT 把约束违反变成"按违反程度随机终止未来奖励"，在 PPO 上只改几行，Solo-12 上奖励比 N-P3O 高、力矩违反从 8% 降到 0.5%，实机跑酷成功率 79.4–90.6%（风格约束一直开着时只有 34.4%）；Kim 2024 用基于 IPO 的约束 RL，11 个约束、每个机器人只调一个奖励系数（含 Atlas 双足仿真）；Lee 2023 评测认为 N-P3O 最实用。正则权重课程：Hwangbo 2019 的 k_c 课程（k₀ = 0.3、k_d = 0.997）专门用来避免"一开始惩罚太重就学会站着不动"。

### Cited Findings
- Fu et al. 2021（CoRL 2021，A1 实机）[较早]：r = r_forward + α₁·r_energy + r_alive，r_forward = −α₂|v_x − v_x^target| − |v_y|² − |ω_yaw|²，r_energy = −τᵀq̇（12 个电机瞬时功率之和），存活奖励 = 20·v_x^target，α₁ = 0.04，α₂ = 20 — [Fu 2021](https://arxiv.org/abs/2111.01674)
- 结果：目标 0.375 / 0.9 / 1.5 m/s 分别出现 walk / trot / bounce（高速有约半个周期的腾空）；实机平均速度 0.396 / 0.914 / 1.714 m/s；仿真中每米能耗 30.7 / 41.2 / 90.7，对比 convex MPC 87.0 / 77.2 / 93.9；Froude 数与羊最接近（walk 0.059、trot 0.316） — [Fu 2021](https://arxiv.org/abs/2111.01674)
- 消融：不加能耗项时"All policies show high-frequency tapping behaviors"，且不能上实机；有能耗项但在平地（无分形地形）训练会收敛到"unnatural and unstable gaits"；训练中未显式优化的力矩、力矩变化、打滑、关节速度等"人为惩罚"都随能耗下降而下降；训练时先学会以最小能耗站着（约第 500 轮），再开始向前走 — [Fu 2021](https://arxiv.org/abs/2111.01674)
- WTW 用 Σ max(τ_i·q̇_i, 0) 作为未参与训练的功率评测指标 — [WTW](https://arxiv.org/abs/2212.03238)；Booster Gym 在 T1 上同时用 torque ‖τ‖²、torque tiredness ‖τ/τ_max‖²、power max(τ·q̇, 0) 三种能耗相关项 — [Booster Gym](https://arxiv.org/abs/2506.15132)
- CaT（Chane-Sane et al. 2024，Solo-12 四足实机）：终止概率 δ = max_i p_i^max · clip(c_i⁺/c_i^max, 0, 1)，c_i⁺ = max(0, c_i(s,a))；c_i^max ← τ_c·c_i^max + (1−τ_c)·max_batch c_i⁺（批内最大违反量的指数滑动平均，τ_c 取值文中未给）；PPO 实现：rewards ← rewards·(1−δ)，dones ← δ，"just a few lines of codes"。前提假设奖励非负 r ≥ 0 — [CaT](https://arxiv.org/abs/2403.18765)
- CaT 的 p_max：硬约束 1.0（膝/机身触地、足底力 > 50 N）；软约束在训练中从 0.05 逐步增到 0.25（增长方式原文未细说；力矩、关节速度 16 rad/s、关节加速度 800 rad/s²、动作变化率 80 rad/s，以及只在平地启用的风格约束：机身倾斜 0.1 rad、髋关节 0.2 rad、单脚腾空时间目标 0.25 s、同时着地脚数 2、零速命令时保持默认姿态）。总约束数 > 60。奖励 Option A 为 exp(−‖v_des − v‖²/0.25) + ½·exp(−|ω_des − ω_z|²/0.25)；Option B 奖励恒为 1，把速度跟踪也写成 0.2 m/s（rad/s）容差的软约束 — [CaT](https://arxiv.org/abs/2403.18765)（Table VI 中力矩上限为 3 N·m，与正文其他处描述可能不一致，未完全核实）
- CaT 定量：仿真平地（4 种子）奖励 682.9±5.8、力矩违反 0.5%±0.3%，对比 N-P3O 593.2±49.5 / 8%±1%；"只有硬约束"和 ET-MDP（违反即终止）都学不出来。实机跑酷平均成功率：风格约束一直开着 34.4%，CaT（跟踪用奖励）79.4%，CaT（跟踪用约束）90.6%（后者力矩违反 1.7%，探索更激进）。1 小时（盲走平地，V100）到 10 小时（带高度扫描）训练 — [CaT](https://arxiv.org/abs/2403.18765)
- Kim et al. 2024（IEEE T-RO 2024）：两类约束——概率约束（代价为指示函数，限制坏事件发生概率 ≤ D_k）和平均约束（代价为物理量，限制其期望 ≤ D_k）；折扣化后 d_k = D_k/(1−γ)。用 IPO（对数障碍 log(d_k − J_Ck)/t）求解，优化器用 TRPO（作者也试过 PPO，更易实现但稳定性稍差）；两处改造：自适应阈值 d_k^i = max(d_k, J_Ck(π_i) + α·d_k)（让随机初始化的策略也处于可行域内），以及多头代价价值网络 — [Kim 2024](https://arxiv.org/abs/2308.12517)
- Kim 2024 的 11 个约束：概率约束 6 个（关节位置/速度/力矩、机身非足部触地、COM 高度与倾斜、步态相位匹配），平均约束 5 个（正交方向速度 (v_z, ω_x, ω_y)、接触点速度、抬脚高度、脚高上限、对称）。奖励只有 3 项：速度跟踪（k_c = 10）、力矩（k_τ 按质量缩放，Atlas 0.001）、动作平滑（k_s = 0.06）。7 种机器人（6 四足 + Atlas）均训练成功，实机只上了 Raibo 和 Mini Cheetah；把在 Raibo 上调好的 12 项纯奖励方案直接搬到重一倍的 ANYmal C，跟踪变差、关节角偏离名义姿态，而约束方案能迁移 — [Kim 2024](https://arxiv.org/abs/2308.12517)
- Lee et al. 2023（ANYmal C）：比较 P3O、PPO-Lagrangian、IPO 等一阶约束算法，结论是归一化版本 N-P3O 最有效；实机把关节速度约束在 6.0 rad/s（物理极限约 8.0）、腿部力矩 75 N·m（物理约 100），约束与奖励解耦后违反更少 — [Lee 2023](https://arxiv.org/abs/2309.15430)
- Hwangbo et al. 2019（Science Robotics，ANYmal）[较早]：重惩罚下策略会停在"站着不动"的局部最优；课程因子 k_c 乘到所有代价项上（不乘目标相关项，如速度误差、恢复任务中的姿态代价），k_{c,j+1} ← (k_{c,j})^{k_d}，k₀ = 0.3、k_d = 0.997；k₀ 靠观察前 100 轮是否站着不动来调，k_d 让训练结束时 k_c 接近 1（约 0.9） — [Hwangbo 2019](https://arxiv.org/abs/1901.08652)
- 其他课程化的"约束强度"：CaT 的软约束 p_max 0.05 → 0.25；Yu 2018 的辅助外力逐步撤除；Kim 2024 的自适应阈值 — [CaT](https://arxiv.org/abs/2403.18765)；[Yu 2018](https://arxiv.org/abs/1801.08093)；[Kim 2024](https://arxiv.org/abs/2308.12517)
- 保持奖励为正以免诱导提前终止的写法：WTW 的 r_task·exp(c_aux·r_aux)；Booster Gym 每帧奖励裁剪到 ≥ 0；Humanoid-Gym `only_positive_rewards = True` — [WTW](https://arxiv.org/abs/2212.03238)；[Booster Gym](https://arxiv.org/abs/2506.15132)；[Humanoid-Gym 配置](https://github.com/roboterax/humanoid-gym/blob/main/humanoid/envs/custom/humanoid_config.py)

### Inferences
- 本项目"下落到 1.0 m 时在站位点 0.3 m 内"本身就是一个约束，可以写成 CaT 式的软终止（按到点时距离违反量给终止概率）或 Kim 式的概率约束，而不是再加一个与稳定项相互拉扯的奖励；风格项（躯干倾斜、base 高度、着地脚数）也可放进 CaT 软约束并用 p_max 课程。注意 CaT 假设奖励非负。
- 能耗项会和"限时冲刺"直接冲突：Fu 的结果说明能耗会挑选"该速度下最省"的步态，在必须加速/急停的片段，能耗权重宜随剩余时间降低或按模式门控（推断）。
- 时间预算收紧后，固定的重正则可能让策略选择"不动"（Hwangbo 描述的局部最优）；k_c 式的正则权重课程与时间预算课程可以错开推进（推断）。

### Gaps
- 没找到 CaT 在人形上的公开结果（原文只有 Solo-12）；Kim 2024 的 Atlas 只在仿真。
- 能耗最小化促成步态的证据在双足/人形上只有 Yu 2018（仿真，较早）；人形实机或大规模并行仿真的同类研究没找到。

## 6. 快速敏捷双足运动：高速跑（Cassie 400 m、Unitree H1/G1、Booster T1）、急停与变向——高速下靠什么奖励/训练选择保持稳定

### Takeaway
已发表的高速双足结果，稳定性主要来自：(1) 为高速选对步态参数（Crowley：低步频 + 长腾空）；(2) 参考运动——Li 2024 的跑步参考是**人体动捕重定向**，Chasing Autonomy 用单段人类示范经轨迹优化得到周期参考库（G1 实机 3.3 m/s），这条路本项目已排除；(3) 任务随机化与长短双历史输入；(4) 提前终止（脚高跟踪容差、累计位姿跟踪容差）；(5) 起停用专门策略并在特定相位切换（Crowley）；(6) 速度和步态课程（HugWBC H1 到 2.0 m/s；Peng 2025 仿真到 4.0 m/s）；(7) 防前倾摔倒、防膝关节过载的正则（足球）。急停方面，可借鉴的做法有显式的过渡模式及"平滑减速"奖励、从跑步轨迹中采样动态姿态来训练站定策略、站立时不强制双脚着地。没找到 Booster T1 跑步的公开结果。

### Cited Findings
- Li et al. 2024（Cassie，期刊版据记忆为 IJRR，未核实；实机）：奖励 r_t = (w/‖w‖₁)ᵀ·r，每项 r(u,v) = exp(−α‖u−v‖²)；标称权重：电机位置跟踪 15、骨盆高度 5、脚高 10、骨盆位置 7.5、骨盆速度 15、骨盆朝向 10、骨盆角速度 3、落地冲击 F_z 10、力矩 3、电机速度 0、关节加速度 3、动作变化 3；跨技能/阶段 72 个权重里只有 24 个需要改 — [Li 2024](https://arxiv.org/abs/2401.16889)
- 同文的跑步参考来自人体动捕重定向（单段，平均 3 m/s、腾空期抬脚约 0.1 m，无侧移/转向），跑→站的过渡也用一段重定向的人体动作 — [Li 2024](https://arxiv.org/abs/2401.16889)
- 同文提前终止：骨盆高度 < 0.55 m、tarsus 关节触地，以及两个额外条件——脚高跟踪容差（对学腾空相"particularly effective"）和任务完成容差 |q_{x,y,ψ} − q^d_{x,y,ψ}| > E_t（期望位姿由速度命令随时间积分得到，走/跑时持续检查，促使策略消除累积跟踪误差） — [Li 2024](https://arxiv.org/abs/2401.16889)
- 同文实机：400 m 用时 2 分 34 秒（按距离/时间平均 2.6 m/s，估计平均 2.15 m/s、峰值 3.54 m/s，平均侧向速度 0.05 m/s）；100 m 表中 27.06 s（另一次试验文中称 28 s 内完成、平均 3.57 m/s、100 m 中峰值 4.2 m/s）；可从静止 2 s 内加速到 3 m/s；跑步中可做未训练过的急转 — [Li 2024](https://arxiv.org/abs/2401.16889)
- Crowley et al.（ICRA 2023，Cassie，吉尼斯双足机器人 100 m 纪录 24.73 s）：比赛规则要求从静止站立起跑并在终点后停回站立。做法：只训练非负前向速度（0–5 m/s），去掉侧移和转向命令让策略专精；专精后的跑步策略在 0 m/s 时只能原地踏步、无法静止站立，所以用两个策略——起跑和停止阶段用预训练的站立策略、中间用跑步策略；起跑切换时把时钟相位设为两脚 GRF 曲线交叉的相位（取约 30 步仿真里双峰分布的中位数）；停止时在原地踏步的脚高顶点相位切回站立策略，站立策略用"从跑步轨迹中采样的各种动态姿态"作初始状态训练"plant its feet and balance" — [Crowley 2023](https://arxiv.org/abs/2508.03070)；100 m 用时来自 [Li 2024 的对比表](https://arxiv.org/abs/2401.16889)
- Chasing Autonomy（Olkin et al. 2026，Unitree G1 实机）：把单段人类示范通过带硬约束的优化动态重定向成周期参考库，比较模仿式奖励与 CLF 引导奖励后认为"goal-conditioned and control-guided reward"最好；实机最高 3.3 m/s，可跑数百米并接入感知规划做户外避障 — [Chasing Autonomy](https://arxiv.org/abs/2603.25902)
- Peng 2025（G1）：无动捕，仿真中实现站、走、跑（到 4.0 m/s）及过渡；跑步专属奖励：接触 1.0、拖脚罚 −1.0、短触地 0.2、抬脚高度罚 −25、push-off 1.0（奖励蹬地时竖直和前向速度）、前向速度 0.2；跑→走模式："smooth slowdown" 1.0、"transition to walk speed" 0.5；走→停：smooth slowdown 0.1。实机只验证了站、走、走→停 — [Peng 2025](https://arxiv.org/abs/2505.20619)
- Haarnoja et al. 2024（Science Robotics，Robotis OP3 小型人形，足球；无动捕，起身技能用脚本轨迹做正则）：相比专门设计的脚本控制器，学到的策略走得快 181%（0.57 vs 0.20 m/s）、转得快 302%（2.85 vs 0.71 rad/s）、起身时间少 63%（0.93 vs 2.52 s）、带助跑踢球快 34%（2.77 vs 2.07 m/s）；转向时会"pivots on the corner of a foot and spins"。塑形项很少：前向速度 0.1、朝球速度 0.05、直立（倾角 < 0.2 rad 得 1、> 0.4 rad 得 0，线性过渡）0.015–0.02、膝关节力矩 0.01；前倾能让步态更快但实机易向前摔，靠直立奖励抑制；去掉前向速度奖励时足球技能完全学不出来 — [Haarnoja 2024](https://arxiv.org/abs/2304.13653)
- HugWBC（H1）：速度课程把 vx 从 0.6 扩到 2.0 m/s；高速下"dynamic stability ... decreases ..., leading to a trade-off with tracking accuracy" — [HugWBC](https://arxiv.org/abs/2502.03206)
- van Marum 2024：从走到停时若奖励双脚着地，策略会选"最近的站姿而不是最稳的站姿"，并惩罚必要的恢复步；因此站立只隐式奖励 — [van Marum 2024](https://arxiv.org/abs/2404.19173)
- Booster Gym（T1）：以一定概率命令"站着不动"并在命令切换时截断序列，用于学习站立↔行走和不同速度间的过渡；论文展示的是行走，没有跑步 — [Booster Gym](https://arxiv.org/abs/2506.15132)
- 另有 2026 年 G1 上用状态相关 AMP 统一走、跑、摔倒恢复的工作，依赖对抗运动先验（AMP），与本项目限制不符，仅作记录 — [SD-AMP 2026](https://arxiv.org/abs/2605.18611)

### Inferences
- 羽毛球步法距离短（几米以内），时间主要花在加速和减速上，与 100 m/400 m 的"稳态高速"不同；Crowley 的"高速用低步频长腾空"结论未必适用，更相关的是起步相位选择、刹车步和站定。
- 不用动捕学到腾空跑，文献里可借的杠杆是：摆动比 > 0.5 的相位奖励或 push-off/短触地奖励（Peng 2025）、脚高跟踪容差式的提前终止（Li 2024，防止"一直贴地"）、速度课程。
- 急停可借鉴三点：显式的"到达/站定"模式（Booster 的时钟置零、Peng 的 W2S/R2W）；站定阶段不强制双脚着地（van Marum）；用快速移动中的动态姿态作初始状态专门训练"刹住"（Crowley）。Li 2024 的"按速度命令积分出期望位姿并设容差终止"，与本项目"按时到达站位点"在结构上同构。

### Gaps
- 没找到 Booster T1 跑步或急停的公开论文结果。
- 人形在仿真中"高速下的摔倒率"很少被系统报告；HugWBC、Peng 2025 只给跟踪误差或回合长度。
- 没找到专门研究人形"急停/急变向"奖励设计的论文；以上急停相关内容都来自更一般的工作。
