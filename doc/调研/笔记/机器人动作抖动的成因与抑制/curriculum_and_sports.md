# 多阶段技能课程与球类运动机器人：如何在不牺牲敏捷性的前提下压住抖动、待机晃动和甩臂

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../机器人动作抖动的成因与抑制.md)。旧 5 ms 参数不代表当前 1 ms 配置；带宽计算、翻转率和局部雅可比不能单独排除闭环或数值因素。

> 调研范围：2019–2026 年的腿足/人形机器人（重点 2022–2026）。日期按 2026-11-05。
> 下文"sim"表示仅仿真，"real"表示实机。权重都按原文或开源代码照抄。原文没给数的写"未给出"。凡是我自己的推算或解读，都放在 Inferences 里，或标了"（推断）"。
> 术语：action rate = 相邻两步动作差的 L2 惩罚；dof_acc/joint acc = 关节加速度惩罚；N-P3O = 一种约束强化学习算法，把某项代价写成"不超过上限 h"的约束，而不是加权惩罚；CaT = constraints as terminations；DAgger = 学生策略在线模仿教师的蒸馏方法；AMP = adversarial motion prior。

## Q1：ANYmal 羽毛球（Ma et al., Science Robotics 2025）怎么正则化腿和臂、处理"没目标时站着不动"、约束电流和力矩，平滑效果如何？

### Takeaway
ANYmal 羽毛球**没有用任何课程**。正则化从第一步起就一直加，权重固定：action rate −0.03，torque −1e-5，joint acc −1e-6，全身所有关节用同一组权重。另外它把 10% 的环境设成"没有来球"，在这些环境里用权重 16 的指数奖励把关节拉回默认姿态。电池保险丝的 8 A 电流上限用约束 RL（N-P3O）硬约束，不靠软惩罚。任务奖励只在挥拍那一步触发，两次击球之间只剩正则化项、感知奖励和"面向球网"奖励在起作用。

### Cited Findings
- 论文：Yuntao Ma, Andrei Cramariuc, Farbod Farshidian, Marco Hutter, "Learning coordinated badminton skills for legged manipulators", Science Robotics 2025, DOI 10.1126/scirobotics.adu3922；arXiv 2505.22974 — [arXiv abs](https://arxiv.org/abs/2505.22974)
- 奖励表（Table S2）。任务项：EE position tracking 6400，EE orientation 1200，EE swing velocity 1200，三项都**只在挥拍那一步**触发（δ(t_k−T)）。Perception error 3（每步）。Face the net 0.5。正则化项：Torques −1e-5，Joint acceleration −1e-6，Action rate −0.03，Collision −2，Joint position limit −1，Joint torque limit −1e-3（软惩罚），**Stand still if no target +16** — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
- Standing 奖励：r_stand = exp(−|q − q*| / (σ·N_joints))，只在"没有分配羽毛球轨迹"的环境里给，把关节拉向默认构型。Table S4 写的 standing environment ratio = 10%。论文说这项是为了让实机在看不到球时表现更好 — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
- 还有一项 impact 正则：r_impact = Σ_links ‖a_z,link‖²，用来减少在场地上"跺脚"（stomping）。论文没给它的权重，也没给 joint velocity limit 的权重 — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
- 默认训练"对所有关节用统一的 joint torque 和 acceleration 惩罚尺度"，腿和臂不分开设。消融实验里把这两项正则降到原值的 1/3，结果近距离目标的机身位移明显变大，远距离目标基本不受影响（Fig. S7） — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
- 电流约束：|I_total| < 8 A，来自 ANYmal 上的保险丝。I_total 由铜损 (τ/K_m)²/V 加机械功率 τ·ω/V 算出。用 N-P3O 约束 RL 实现。无约束的 baseline **即使加了软的过流惩罚也会超限**，N-P3O 策略在实机部署中从未超限。关节力矩和速度上限只用软惩罚，理由是超限只加速磨损、不会立刻出故障 — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
- 论文明确说"没有用复杂地形，也没有用课程"（"we did not implement advanced terrain types or curriculum during the training"）。正则权重也没有分阶段调度，唯一的衰减是 entropy coefficient 衰减（0.99993） — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
- 击球之间：策略学会了挥拍后的随挥（follow-through），然后回到场地中央附近，恢复站姿（Fig. 4D）。每个 episode 6 个击球目标，间隔约 2 s。球离开视野后，系统沿用最后一次预测的拦截点，最多 2 s — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
- 训练设置：控制周期 0.01 s（100 Hz），4096 个环境，discount 0.995，约 7500 iterations（单张 2080Ti 跑 4.81 h）。抓取到的文本还说部署用的策略"通常训练 11–22 天以求更好收敛"。这句与 4.81 h 的说法差距很大，我没有回原文核对 — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
- 定量结果（real）：
  - 挥拍速度：指令 19 m/s 时峰值 12.06 m/s。10 m/s 以下执行速度能跟住指令。指令 12 m/s 时平均执行 10.8 m/s，平均位置误差 0.117 m，相当于约 0.0108 s 的时间偏差。
  - 落点超出离中心横向/斜向 2.5 m、纵向 2.0 m 后，速度跟踪变差。
  - 录到 10 拍连续对打。
  - 论文没有给"抖动"类的定量指标，机械功率只有图（Fig. 4C）。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2505.22974v2)

### Inferences
- ANYmal 的思路是"一套固定的正则化加稀疏的击球瞬间奖励"。击球之间没有任务奖励，策略在击球间隙的行为，只由正则化项和感知奖励塑形（感知奖励会诱导主动转身看球）。"站着不动"不是按时间段开启的，而是专门留出 10% 不发球的环境来教。这对我们 L3 的"等球窗口"有启发：可以留一部分环境或时间段不发球，在里面专门奖励回到准备姿态。
- 把腿的正则降到 1/3，机身就会为近距离球多走动。可见腿部正则的强弱直接决定"该不该迈步"。我们 L2 的"不无谓地动脚"和 L3 的到位效率之间存在这种取舍，需要调权重时实测。
- 电流约束对我们只做仿真的项目不是必需的，但"软惩罚压不住、改成约束才压住"这个现象，可以推广到"抖动指标要硬上限"的情形。

### Gaps
- 论文没有给 impact 和 joint velocity limit 的权重，也没给 σ 的数值，更没给"待机时关节速度/加速度"之类的抖动定量指标。
- "统一权重"在消融里到底改的是腿还是全身，原文表述有歧义。

## Q2：2024–2026 年人形乒乓、羽毛球、网球工作（Phybot 全身羽毛球、HITTER、PACE（Booster T1）、SMASH、LATENT、Imitation-to-Interaction）怎么处理待机姿态、挥拍臂和非持拍臂，用了哪些平滑项和权重？

### Takeaway
没有一篇论文专门讨论"待机抖动"，处理方式分两类：

- **纯 RL、不用人类动作。** 代表是 Phybot 羽毛球和 PACE（Booster T1）。待机姿态和手臂都靠"姿态保持/关节偏差"项管：Phybot 的 r_hold 权重 10，只在没发球时生效；PACE 对左臂的偏差惩罚是持拍右臂的 4 倍。action rate 从第一阶段起固定不变。
- **用动作先验或潜空间。** 代表是 HITTER、SMASH、LATENT。手臂轨迹由参考动作约束，平滑性主要来自先验本身。LATENT 的消融显示，不限制潜动作时策略会钻空子产生抖动：平滑指标从 25.61 恶化到 37.64，平均力矩从 7.40 升到 12.53。

### Cited Findings
**Phybot C1 全身羽毛球（Liu et al., arXiv 2511.11218，Beijing Phybot）**
- 机器人与控制：Phybot C1，1.28 m，30 kg，21 DoF（每臂 3 肩 + 1 肘，1 腰）。policy 50 Hz，PD 500 Hz。动作是 21 个关节位置目标，action scale 0.25。不用 motion prior，也不用专家示范 — [arXiv HTML v2](https://arxiv.org/html/2511.11218v2)
- 三阶段课程：
  - S1 步法：走到 6 个采样的击球区域，容差 0.3 m，"1k iterations 内收敛"。
  - S2 精确挥拍：从 S1 checkpoint 继续。稀疏击球奖励只在击球时刻触发。位姿容差从 σp=2.0、σr=8.0 逐步收紧到 σp=0.1、σr=1.0。新增 r_y-align 和 r_hold。约 20k iterations 达到效果。
  - S3 精修：去掉 target_approach 和步态塑形项（feet_height、feet_distance、sym_contact_forces、sym_step），保留全局正则和击球奖励，打开 domain randomization 和观测噪声。论文称这一阶段 swing reward 提高 3–5%，**能耗/力矩代价下降约 20%**。
  - 消融：跳过 S1 训练会发散；S1 直接跳到 S3 无法稳定收敛。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2511.11218v2)
- 全局正则在三个阶段的权重（Table V）：
  - 三阶段相同：action_rate −0.8，dof_pos_limit −30，dof_vel_limit −0.1，dof_acc −5e-5，dof_vel −1e-3，dof_torque −1e-4，momentum_positive +5。
  - 分阶段变化：dof_torque_limit S1/S2 为 −0.1，**S3 收紧到 −0.5**；energy −0.01 和 collision −10 **从 S2 才加入**。
  - 机身稳定项三阶段都在：base_ang_vel_xy −10，base_orientation −50，contact_no_vel −10，air_time & land_time −500。
  - face_the_net 从 8 降到 5，target_approach 从 30 降到 15，S3 去掉。
  - 击球项：r_swing 4000，r_y-align 5，r_hold 10。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2511.11218v2)
- 待机与手臂：
  - r_hold 惩罚手臂关节偏离"持拍姿态"的平方误差，**只在没发球时生效**。
  - 发球前机器人"keeps stepping in place with the racket held in front of the body"：原地踏步，球拍举在身前。
  - 挥拍时"the non-racket arm swings in the opposite direction"，用来抵消角动量。
  - 击球后有随挥和"recovery motion"，回到场地中右侧。论文没有定义固定的 home pose。
  - 论文没有提到 jitter、shaking 或 oscillation。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2511.11218v2)
- 结果：
  - sim：21 拍连续回球。
  - real：46 次击球成功率 91.3%，4 次打在拍框上。出球速度最高 19.1 m/s，平均 11.1 m/s。挥拍速度约 5.3 m/s。虚拟目标挥拍 71 次，平均误差 24.29 mm。
  - 训练：单张 4090 跑 12.4 h。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2511.11218v2)

**HITTER（Su et al., arXiv 2508.21043，Unitree G1 29 关节，人形乒乓）**
- 结构：模型规划器预测球的轨迹，选出球拍目标；RL 全身控制器去跟踪这个目标。policy 50 Hz，输出 29 个关节位置。总奖励 r = w_i·r_i + w_g·r_g + w_r·r_r，**三项的权重都没给数值**，也没有奖励表。
  - r_i：模仿上半身参考动作。
  - r_g：球拍的位置、速度、朝向奖励只在击球前后一个短窗口内生效；机身位置奖励只在击球前生效。
  - r_r：贯穿全 episode 的稠密正则，没列出具体项。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2508.21043v2)
- 参考动作：正手、反手各一段，从视频经 GVHMR 重建成 SMPL，再用 GMR retarget 到机器人。只跟踪上半身。每段 94 帧（1.88 s），击球在第 43 帧（0.86 s）。论文没讲待机姿态、非持拍臂和抖动，也没有课程，是端到端 PPO，10 s 的 episode 里连续击球 — [arXiv HTML v2](https://arxiv.org/html/2508.21043v2)
- 结果：
  - real：与人对打最多连续 106 拍；26 球击中 24 个（96.2% hit），回球率 92.3%。
  - sim：机身到位成功率 94.3%（1000 次中 943 次）。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2508.21043v2)

**PACE（Purdue，arXiv 2509.21690，ICRA 2026，Booster T1，与我们同一款机器人）**
- 机器人：Booster T1，23 DoF，头部 2 个不用，策略输出 21 个关节目标。q_target = q_nom + α·a，其中 q_nom 是"右手举起"的站立姿态，α 数值未给。右前臂换成 3D 打印管来安装球拍。
  - 论文没有给正则项和权重，没有课程（列为 future work），也没提到抖动。
  - 接近类奖励在一定容差内被截断，并在球飞行末段关闭。
  - 来源：[arXiv HTML](https://arxiv.org/html/2509.21690)
- 结果：
  - sim：各种发球范围下 hit ≥96%、success ≥92%（Table II；混合发球为 97.6% 和 94.1%）。
  - real（零样本迁移）：31 球，hit 93.5%，success 61.3%，出球 6.9 m/s。
  - 作者把 real 的落差归因于串并联踝关节映射、电机动力学和接触建模。
  - 来源：[arXiv HTML](https://arxiv.org/html/2509.21690)
- 开源代码中的权重。仓库是 PACE-ICRA2026，文件 `legged_lab/envs/t1_tt/t1_tt_config.py`；控制频率 50 Hz（sim dt 0.002，decimation 10）：
  - 平滑类：action_rate_l2 −0.025，dof_acc_l2 −1.25e-7，energy −1.5e-3，energy_ankle −2e-3。**没有单独的 torque 项**。
  - 姿态偏差类：joint_deviation_left_arms −0.2，left_shoulder_roll 另加 −0.1，joint_deviation_right_arms −0.05，torso（腰）−0.2，hip yaw/roll −0.2。
  - 脚和机身类：feet_slide −1.5，fly −2.5，feet_stumble −2.0，flat_orientation −1.5，undesired_contacts −80，termination −1000，hit_unstable_support −10。
  - 任务类：reward_contact +150，pass_net +100，landing_dis +60 等。
  - CurriculumCfg 被 import 了，但没有使用。
  - 来源：[GitHub 配置](https://raw.githubusercontent.com/purdue-tracelab/PACE-ICRA2026/main/legged_lab/envs/t1_tt/t1_tt_config.py)、[仓库](https://github.com/purdue-tracelab/TTRL-ICRA2026)
  - 注意：README 里的 clone 地址（TTRL-ICRA2026）和仓库名（PACE-ICRA2026）不一致。代码权重是否就是论文实机所用版本，没有核实。

**SMASH（Ren et al., arXiv 2604.01158，2026-04，Unitree G1，第一视角视觉乒乓）**
- 训练流程：
  - 先训练一个条件自回归 Motion-VAE 生成击球动作，训练损失里**含 smoothness loss**；
  - 再用仿真里训练好的 tracker 过滤，只留下能稳定跟踪、时机合适的动作；
  - 最后用 PPO 训练全身策略，任务奖励由匹配到的参考动作正则化。
  - 任务奖励按 time-to-strike 开窗：位置窗口 0.02 s，朝向和速度窗口 0.1 s。
  - **腕关节不参与动作跟踪项**，避免参考动作把球拍约束死。
  - 权重未给数值。论文没讲待机姿态和非持拍臂。
  - 来源：[arXiv HTML](https://arxiv.org/html/2604.01158v1)
- 平滑指标：E_smoothness = 每步平均关节加速度，越低越好（sim，Table IV）。
  - SMASH：SR 86.38%，E_smooth 20.99，E_torque 5.58。
  - 纯任务 PPO：75.28%，24.25，5.83。
  - HITTER：86.63%，20.77，5.79。
  - 纯模仿（Mimic）：没有任务成功率，E_smooth 16.60。
  - 来源：[arXiv HTML](https://arxiv.org/html/2604.01158v1)
- real：
  - MoCap 模式 20 球回 18。
  - 第一视角模式 20 球回 12。
  - 长测 642 次发球：触球率 93.7%，成功回球 59.7%。
  - 来源：[arXiv HTML](https://arxiv.org/html/2604.01158v1)

**LATENT（Zhang et al., arXiv 2603.12686，2026-03，Unitree G1，人形网球）**
- 结构：
  - 用不完美的人类动作片段训练 tracker（基于 Any2Track），蒸馏出带状态条件先验的潜动作空间；
  - 高层策略输出潜动作，外加右腕的直接修正量。
  - 高低层都是 50 Hz，仿真 2000 Hz（MuJoCo JAX）。
  - 每个 episode 每 2 s 发一个球，共 8 个。
  - 来源：[arXiv HTML](https://arxiv.org/html/2603.12686)
- 正则权重（Table 1）：
  - 动作类：High-level action −5e-3；**Lower body action rate −1.0**；**Whole body action rate −0.5**；Correction action −5.0；Correction action rate −1.0。
  - 力矩与平滑类：Torque −2e-5；Racket acceleration −1e-6；Joint smoothness −2e-6；Wrist torque −4e-5；Wrist joint smoothness −4e-6。
  - 限位、碰撞与姿态类：Joint position limit −10；Joint velocity limit −5；Self-collision −10；Pelvis facing forward +1。
  - 终止惩罚：Stroke style violation −50；Fall −200；Miss −200。
  - 来源：[arXiv HTML](https://arxiv.org/html/2603.12686)
- 抖动来源与修复：去掉 Latent Action Barrier（LAB，即把潜动作限制在 μp + λ·σp·tanh(a)）后，"策略会利用潜空间，产生抖动"（jittery motion）。正手的数字如下：
  - 平滑指标 Smth：25.61 → 37.64；
  - 力矩：7.40 → 12.53；
  - 成功率 SR：96.52% → 93.12%。
  - 来源：[arXiv HTML](https://arxiv.org/html/2603.12686)
- 基线比较（sim，正手，每种设置 10,000 次）：
  - LATENT：SR 96.52%，Smth 25.61；PULSE：71.85%，32.44；ASE：63.47%，38.91；AMP：41.32%，46.52。
  - 纯 PPO 和 MotionVAE 不收敛（N/A）。
  - real：正手成功率 90.90%，反手 77.78%。
  - 待机：每个 episode 从随机位置的 ready pose 开始；击球之间的姿态没有专门描述，也没有课程。
  - 来源：[arXiv HTML](https://arxiv.org/html/2603.12686)

**Imitation-to-Interaction 人形羽毛球（arXiv 2602.08370，2026-02，EngineAI PM01）**
- 四阶段流程：
  1. 教师模仿：跟踪 retarget 过来的 MoCap 动作，**正则（energy、joint limit）从这一阶段就加上**；
  2. DAgger 学生蒸馏；
  3. 稳定化阶段：RL 加 AMP；
  4. 交互阶段：加入羽毛球，发球间隔在 1–6 s 内随机。论文说长间隔让机器人"maintain stable idling behaviors"。
  - 权重都没给数值。
  - 来源：[arXiv HTML](https://arxiv.org/html/2602.08370v1)
- 分阶段的抖动：实机在**接近和恢复阶段**出现"高频快速碎步"（rapid shuffling steps）。作者归因于延迟和未建模的关节摩擦，把它解释为策略在用纠正步把质心维持在支撑多边形内。论文没有给专门的平滑修复，只在 domain randomization 里覆盖了 5–30 ms 延迟、PD 增益 0.9–1.1 倍和摩擦 — [arXiv HTML](https://arxiv.org/html/2602.08370v1)
- 结果：
  - sim：SR easy 0.9516，hard 0.9153。
  - 消融：去掉稳定化阶段 SR 0.9501；端到端 AMP 0.8586；去掉交互阶段 0.3787。
  - real：正手挑球 90%，反手 70%（各 10 次）。
  - 来源：[arXiv HTML](https://arxiv.org/html/2602.08370v1)

### Inferences
- 在不用人类动作的两篇里（Phybot、PACE），**待机/挥拍间隙的手臂都是靠"偏离默认姿态"类惩罚管住的**，而且**非持拍臂管得比持拍臂紧**：PACE 左臂 −0.2 加肩 roll −0.1，右臂只有 −0.05。Phybot 的 r_hold 只在没发球时生效，等于按阶段开关。这对我们 L4（球拍预置）和"甩臂"问题最有参考价值。
- Phybot 接受的待机行为是"原地踏步"，没有要求双脚完全静止。它的 air_time & land_time 权重 −500，feet_no_fly −2，S3 去掉了 feet_height 和 sym_step。可见"脚静止"和"随时能启动"之间有取舍，论文选择了随时能启动。
- LATENT 下肢的 action rate 两项叠加，合计约 −1.5（−1.0 + −0.5），手臂只有 −0.5（推断：两项相加）。这是"腿管得比臂紧"的一个具体数值例子，符合"腿的抖动影响平衡，臂需要爆发"的直觉。
- 各工作的 action rate 权重从 −0.025（PACE）到 −1.0（Booster T1 striker、LATENT 下肢）不等，差了约 40 倍。这些数值依赖动作缩放（action scale）和是否乘 dt 等实现细节，**不能直接照搬**，只能看相对比例和变化趋势。
- 用动作先验的方法（HITTER、SMASH、LATENT）平滑性更好，但我们没有 MoCap。和我们能做的最接近的是：①LATENT 的"限制探索范围"思路（对动作或残差设上限）；②SMASH 把"每步平均关节加速度"用作评估指标。

### Gaps
- HITTER、SMASH、Imitation-to-Interaction 都没给数值权重，PACE 论文本身也没给。
- 没有任何一篇报告**仿真里**待机阶段的关节速度、加速度或脚部位移等定量指标，也没有一篇把"待机抖动"当作研究问题。
- 我没找到 2024–2026 年人形羽毛球/网球里专门讨论"甩臂"（arm flailing）的定量消融。

## Q3：DeepMind OP3 足球和 Booster T1 足球/踢球工作怎么避免抖动？惩罚何时引入？教师-学生蒸馏能否去抖？

### Takeaway
- **OP3**：主要靠结构性手段压抖动，没有 action-rate 惩罚。手段包括 40 Hz 控制、指数动作滤波 u_t = 0.8·u_{t−1} + 0.2·a_t、P-only 位置控制、动作裁剪，奖励里只有膝关节力矩和 upright 两项"sim-to-real"正则。全 1v1 阶段把 upright 从 0.015 略提到 0.02。
- **Booster T1 踢球（UT Austin，2512.06571）**：明确报告固定系数的 PPO 会出现"jittery leg motions and unsafe sharp turning"。修法是把正则改成约束（N-P3O），上限取"行走步态每步平均正则代价的 1.5 倍"。并且**蒸馏得到的学生在约束 RL 在线微调之前能耗是 256 J/s，微调后降到 111 J/s**。也就是说，蒸馏本身没有去抖，去抖靠的是蒸馏后的 RL 微调。

### Cited Findings
**OP3 足球（Haarnoja et al., Science Robotics 2024，arXiv 2304.13653）**
- 两阶段训练：
  - 阶段 1：分别训练 soccer 教师（对手是一个几乎立刻摔倒的对手）和 get-up 教师（跟踪关键姿态插值出的目标）。
  - 阶段 2：蒸馏加 self-play。KL 正则把策略拉向对应的教师（站着时用 soccer 教师，倒地时用 get-up 教师）。KL 权重 λ 由梯度自适应：预测 Q 低于阈值时接近 1（等于行为克隆），超过阈值后降到 0（纯 RL）。性能超过阈值后停止蒸馏。
  - 来源：[arXiv HTML](https://arxiv.org/html/2304.13653)
- 去抖手段：
  - 指数滤波 𝒖_t = 0.8𝒖_{t−1} + 0.2𝒂_t，用来"remove high frequency components"，后面接 PID；
  - 动作裁剪到人工选定的范围；
  - 舵机只用 P 位置控制，作者说这样能"hides model mismatch"；
  - 控制频率 40 Hz（25 ms），作者称这是一个折中。
  - 来源：[arXiv HTML](https://arxiv.org/html/2304.13653)
- 奖励表 Table S3。
  - Soccer 教师：upright 0.015，joint torque（膝关节力矩幅值）0.01。
  - 完整 1v1 agent：upright **0.02**，joint torque 0.01。
  - **没有 action smoothness 项**，也没有"站着不动"惩罚。
  - upright 的计算：倾斜超过 0.4 rad 或翻转时为 0，倾斜小于 0.2 rad 时为 1，中间线性。
  - 正文还提到对"膝关节力矩峰值超过 5 Nm 的时间积分"加惩罚，以免齿轮损坏；以及在 11.5° 内保持直立的奖励，用来限制导致摔倒的前倾。
  - 来源：[arXiv HTML（含附录）](https://arxiv.org/html/2304.13653)
- 结果（real，相对脚本控制器）：
  - 行走 0.57 vs 0.20 m/s；转身 2.85 vs 0.71 rad/s；起身 0.93 vs 2.52 s；踢球 2.02 vs 2.07 m/s；助跑踢球 2.77 m/s（最大 3.4 m/s）。
  - 没有随机化和扰动的 agent"每一两步就摔倒"。
  - 来源：[arXiv HTML](https://arxiv.org/html/2304.13653)

**Booster T1 前锋踢球（Xu et al., UT Austin，arXiv 2512.06571）**
- 基本设置：50 Hz。两阶段任务课程：先远距离追球，再定向踢球。
- 正则表（Table II）：
  - 动作与关节类：Action rate −1.0，Joint acceleration −1e-7，Joint velocity −1e-4。
  - 力矩与功率类：Torque −2e-4，Torque tiredness −1e-2，Power −2e-4。
  - 机身类：Base height −20，Orientation −5，Lin vel z −2，Ang vel xy −0.2，Base acceleration −1e-4。
  - 脚部类：Feet slip −0.1，Feet yaw −1.0（踢球阶段为 0），Feet roll −0.1，Feet distance −1.0。
  - 其他：Upper body symmetry −0.5，Joint position limit −1.0，Collision −1.0。
  - 任务里另有 Arm swing **+1.0**（追球阶段；踢球阶段为 0）和 Feet swing +3.0（追球阶段；踢球阶段为 0）。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2512.06571v2)
- 抖动现象与修复：作者报告用固定正则系数时出现"jittery leg motions and unsafe sharp turning"，在找球/转身阶段尤其明显，正则奖励曲线上有大幅下陷（Fig. 5）。修复是改成约束 RL（N-P3O），约束上限 h = **行走步态每步平均正则代价的 1.5 倍**。作者说明这个约束是为了平滑，不是为了硬件安全 — [arXiv HTML v2](https://arxiv.org/html/2512.06571v2)
- 约束 RL 消融（Table IV，sim）：
  - N-P3O：成功率 79.5%，最大角速度 2.13 rad/s，能耗 108.6 J/s。
  - PPO-1.0：64.8%，3.21 rad/s，255.8 J/s。
  - PPO-1.5：43.4%，2.86 rad/s，185.7 J/s。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2512.06571v2)
- 教师-学生流程：特权教师 → DAgger 学生（50 步历史，1D conv 编码器）→ 学生用 N-P3O 在线 RL 适应。Table V：
  - 适应前学生：成功率 52.3%，准确率 0.807，能耗 256.2 J/s；
  - 适应后学生：79.5%，0.956，**110.8 J/s**；
  - 教师（无传感器噪声）：81.1%，240.1 J/s。
  - 正文和表中的教师数字不一致（正文写 82.3%、0.962），原文如此。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2512.06571v2)
- real：5 个球位置 × 3 次，成功率 66.7% — [arXiv HTML v2](https://arxiv.org/html/2512.06571v2)
- 其他 Booster T1 足球工作："Learning Vision-Driven Reactive Soccer Skills for Humanoid Robots"（arXiv 2511.03996）用单一 RL 控制器统一视觉、行走和踢球，二手资料称它助力了 RoboCup 2025 夺冠。我**没有读全文**，平滑细节未知 — [arXiv PDF](https://arxiv.org/pdf/2511.03996)

### Inferences
- PPO-1.0 和 PPO-1.5 的含义我理解为"正则权重 ×1.0 和 ×1.5"（推断，未核实）。如果成立，说明**单纯调大固定惩罚会显著伤害任务**：成功率从 64.8% 掉到 43.4%，而角速度和能耗下降有限。把正则写成"相对某个参考行为代价的约束"（1.5 倍行走代价），任务和平滑两头都更好。这条对我们 L3–L9 很有用：上限可以取"L2 平稳行走时的每步正则代价"的若干倍。
- 蒸馏本身不去抖：Booster T1 的学生能耗和教师一样高（256 vs 240 J/s）。蒸馏后带约束的 RL 微调才是去抖的关键一步。OP3 的蒸馏目的是合并技能，不是去抖。
- OP3 的经验是：低频（40 Hz）加一阶低通滤波，可以在**不加 action rate 惩罚**的情况下得到可用的动作。代价是滤波会引入相位滞后，0.8 的系数对应约 4 个控制步的时间常数（推断：1/(1−0.8)=5 步左右的有效记忆）。对羽毛球这种需要 0.3–0.6 s 内爆发挥拍的任务，滤波系数要谨慎，或者只滤腿、不滤持拍臂（推断）。

### Gaps
- OP3 没有公开 upright 等 shaping 项的退火时间表。论文只说"根据学生表现调节对教师的正则强度"。
- RoboCup Booster T1 队伍（Team Sweaty、HTWK、UT AustinVilla 的 TDP）提到用 IsaacLab 和 RL 做踢球，但我没有读到具体的平滑做法。

## Q4：多阶段/课程类工作关于"平滑惩罚早加还是晚加"的证据，以及蒸馏或精修阶段去抖的证据

### Takeaway
证据分三类：

- **只支持"先学会任务、再收紧约束"。** Hwangbo 2019 的代价课程：k_c 从 0.3 起，按 k ← k^0.997 增长到约 1，理由是"惩罚一开始就大，策略会停在'站着不动'这个局部最优"。Isaac Lab 官方的 reach 任务也在训练中把 action_rate 从 −1e-4 提到 −5e-3。Phybot 羽毛球在精修阶段收紧 torque limit、加入 energy，能耗约降 20%。
- **"从头就加"同样常见。** legged_gym、ANYmal 羽毛球、PACE、LATENT 都用固定权重。共性是 **action rate 这种低层平滑项从第一阶段就以中等权重加上、之后不再大改**，而 energy、torque limit、约束上限这类代价才在后期加入或收紧。
- **没找到同任务、同设置下"早加 vs 晚加"的定量对比。**

### Cited Findings
- **Hwangbo et al. 2019（ANYmal，Science Robotics，arXiv 1901.08652）的代价课程：**
  - 曲线因子 k_c：k_0 = 0.3，按 k_{c,j+1} ← (k_{c,j})^{k_d} 更新，j 是 RL 迭代次数，k_d = 0.997。作者选这组数，是为了让 k_c 在训练结束时接近 1（或约 0.9）。
  - 作用范围：除目标项（速度误差、恢复任务中的朝向）外，**所有代价项都乘 k_c**，外加扰动也按 k_c 调制。
  - 原文理由："high penalty on them results in a standing behavior"，"such a behavior is already a good local minimum"，"the robot first learns how to achieve the objective and then how to respect various constraints"。
  - 来源：[ar5iv](https://ar5iv.labs.arxiv.org/html/1901.08652)
- Hwangbo 2019 行走任务的代价系数：torque 0.005Δt，joint speed 0.03Δt，foot clearance 0.1Δt，foot slip 2.0Δt，orientation 0.4Δt，smoothness 0.5Δt。起身恢复任务里 smoothness 只有 0.0025Δt，joint acc 5e-7Δt — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.08652)
- **Rudin et al. 2022, "Learning to Walk in Minutes"（arXiv 2109.11978）：**
  - 奖励权重：action rate 0.25·dt，joint motion（q̈² + q̇²）0.001·dt，torques 2e-5·dt，collisions 0.001·dt，feet air time 2·dt。
  - **课程只用于地形难度，没有对惩罚权重做课程**。
  - 论文提到仍会出现伪影，如"dragging leg"（拖腿）。
  - 来源：[ar5iv](https://ar5iv.labs.arxiv.org/html/2109.11978)
- **legged_gym 默认配置（开源代码）：**
  - 权重：action_rate −0.01，dof_acc −2.5e-7，torques −1e-5，stand_still −0（默认关闭），feet_stumble −0。
  - `only_positive_rewards = True # if true negative total rewards are clipped at zero (avoids early termination problems)`：总奖励小于 0 时截为 0，防止训练早期惩罚主导、策略学会"尽早结束"。
  - 地形课程 True，指令课程 False。
  - 来源：[legged_gym config](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot_config.py)
  - 注意：代码默认值（−0.01）和论文表（0.25·dt）不一致，各机器人的子配置会覆盖默认值。
- **Isaac Lab v2.3.2 官方 reach 任务（manipulation/reach/reach_env_cfg.py）：**
  - 初始：action_rate −0.0001，joint_vel −0.0001。
  - CurriculumCfg 用 `mdp.modify_reward_weight` 在 `num_steps: 4500` 后，把 action_rate 改到 **−0.005（×50）**、joint_vel 改到 **−0.001（×10）**。
  - 这是 Isaac Lab 官方自带的"先学任务、后加平滑"写法。
  - 来源：[IsaacLab v2.3.2 源码](https://raw.githubusercontent.com/isaac-sim/IsaacLab/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/reach_env_cfg.py)
- **Rudin et al. 2022 IROS, "Advanced Skills by Learning Locomotion and Local Navigation End-to-End"（arXiv 2209.12827）：**
  - 探索用的 bias reward（速度与目标方向的余弦）在 r_task 达到最大值 50% 后**移除**，"以免约束最终解"。
  - 正则项（joint acc、torque、collision、action change、foot acc）全程都加，权重未给。
  - 引言里有"先学会任务、再优化动作质量"的层级表述，但没有做成调度。
  - 来源：[arXiv HTML](https://arxiv.org/html/2209.12827v1)
- **Phybot 羽毛球三阶段：**
  - action_rate −0.8 和 dof_acc −5e-5 从 S1 起就固定；
  - energy −0.01 和 collision −10 在 S2 加入；
  - dof_torque_limit 在 S3 从 −0.1 收紧到 −0.5，同时去掉步态塑形项；
  - S3 能耗/力矩代价降约 20%，swing reward 升 3–5%。
  - 来源：[arXiv HTML v2](https://arxiv.org/html/2511.11218v2)
- **van Marum et al. 2024, "Revisiting Reward Design and Evaluation for Robust Humanoid Standing and Walking"（arXiv 2404.19173）：**
  - 奖励项是"根据中间策略的观察逐步加入的"（progressively added），但最终给的是固定权重。
  - 平滑类：base acceleration 0.1，action difference 0.02，形式为 exp(−0.02·Σ|a_t−a_{t−1}|)；torque 0.02。
  - 来源：[arXiv HTML](https://arxiv.org/html/2404.19173)
- **蒸馏或精修阶段去抖的证据：**
  - Booster T1 踢球：蒸馏后学生能耗 256.2 J/s，约束 RL 微调后降到 110.8 J/s，成功率从 52.3% 升到 79.5% — [arXiv HTML v2](https://arxiv.org/html/2512.06571v2)
  - Phybot：S3 精修能耗约降 20% — [arXiv HTML v2](https://arxiv.org/html/2511.11218v2)
  - Imitation-to-Interaction：有专门的"Stabilization"阶段（RL 加 AMP），但去掉它 SR 只从 0.9516 降到 0.9501，论文没给平滑指标 — [arXiv HTML](https://arxiv.org/html/2602.08370v1)
- **约束代替权重：**
  - ANYmal 羽毛球：电流用 N-P3O，软惩罚压不住 — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
  - Booster T1 踢球：平滑性用 N-P3O，上限 = 1.5 × 行走步态正则代价 — [arXiv HTML v2](https://arxiv.org/html/2512.06571v2)

### Inferences
- Hwangbo 的课程速度（我按 k_{j} = 0.3^(0.997^j) 推算）：j=200 时 k≈0.52，j=500 时 ≈0.77，j=1000 时 ≈0.94，j=1500 时 ≈0.99。也就是说，前约 500 次迭代惩罚只有 30–75%，约 1000 次迭代后基本全额。
- Isaac Lab 的 `num_steps` 按 `env.common_step_counter`（向量化环境的步数）计数。若 rsl_rl 每次迭代 24 步，4500 步约等于第 187 次迭代时切换（推断，没有核对 reach 的 runner 配置）。这个切换是**一次性跳变**，不是平滑过渡。
- 综合各家做法，"何时加平滑"的共识大致是三条：
  1. **低层动作平滑（action rate、少量 joint acc）从第一阶段就加**，权重中等，跨阶段不再大改。证据：Phybot、legged_gym、ANYmal、PACE、LATENT。
  2. **会和任务冲突的代价（能耗、力矩上限、硬件约束、站姿偏差）后加或后收紧**。证据：Hwangbo、Phybot S2/S3、Isaac Lab reach。
  3. **会限制最终解的探索性 shaping 要后撤**。证据：Rudin 的 bias reward、Phybot S3 去掉 target_approach 和步态塑形。
- "惩罚一开始太大就会停在站着不动"（Hwangbo）对我们 L3–L5 是个现实风险：如果 L2 的"无谓抖动"惩罚太重，L3 的及时到位和 L5 的触球可能学不出来。Booster T1 PPO-1.5 的成功率骤降支持这一点。
- 蒸馏和精修阶段的作用是"在已会任务的策略上压代价"。对我们来说，可以在 L6–L9 之后加一个精修阶段：收紧 torque limit 或 energy，或者用约束 RL 设平滑上限。Phybot 和 Booster T1 都报告这样做以后任务表现不降，甚至提升。

### Gaps
- 没找到在同一任务上直接对比"平滑惩罚从头加"与"后期加/课程加"的定量消融（包括 Hwangbo 原文，它只给了定性理由）。
- Isaac Lab reach 任务没有公开"加不加该课程"的对比数字。
- "learning to walk in minutes"原文没有讨论待机抖动和零指令站立。

## Q5：有没有工作报告抖动只出现在特定阶段（等球待机、到位之后、减速阶段），以及针对阶段的修复？

### Takeaway
有零散报告，但没有系统研究。已知的阶段性问题有六类：

- 找球/转身阶段的腿部抖动和急转（Booster T1 踢球）→ 改成约束 RL；
- 接近和恢复阶段的高频碎步（PM01 羽毛球实机）→ 只靠随机化；
- 到达截止时刻前"最后一刻跳或倾"（Rudin 2022）→ 把奖励窗口拉长到 1 s，并加 stall 惩罚；
- 没有目标时的姿态（ANYmal）→ 10% 无球环境加站姿奖励；
- 没发球时的手臂（Phybot）→ 只在无球时生效的 r_hold；
- 零指令站立 → 社区做法是"只在零指令时启用的姿态项"，但证据较弱。

### Cited Findings
- **到位阶段与截止时刻：**
  - Rudin 2022 用定时到达奖励 r = 1/T_r · 1/(1+‖x_b − x_b*‖²)，只在 t > T − T_r 时给（T = 6 s，T_r = 1 s）。论文说 T_r 必须足够长，才能逼出稳定停止；否则策略"learns to jump or lean towards the target at the last moment"。
  - Stall penalty：机身速度 < 0.1 m/s 且离目标 > 0.5 m 时给 −1。目的是让机器人"either use all of the provided time or wait at the target"，防止折扣因子让策略拖到最后一刻才动。
  - 来源：[arXiv HTML](https://arxiv.org/html/2209.12827v1)
- **找球、转身阶段：** Booster T1 踢球报告固定系数 PPO 在找球和转身时出现"jittery leg motions and unsafe sharp turning"，改成约束 RL 后 max ang vel 从 3.21 降到 2.13 rad/s — [arXiv HTML v2](https://arxiv.org/html/2512.06571v2)
- **接近与恢复阶段：** PM01 羽毛球在实机接近和恢复阶段出现"rapid shuffling steps"，作者归因于延迟和关节摩擦，只用随机化（延迟 5–30 ms、PD 增益 0.9–1.1 倍）处理 — [arXiv HTML](https://arxiv.org/html/2602.08370v1)
- **无目标/无球阶段：**
  - ANYmal：10% 环境不发球，用 exp(−|q−q*|/(σN)) 站姿奖励（权重 16），并加 impact 项抑制"跺脚"（stomping） — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
  - Phybot：r_hold（权重 10）只在没发球时生效，结果是原地踏步、拍举在身前 — [arXiv HTML v2](https://arxiv.org/html/2511.11218v2)
- **击球窗口：**
  - ANYmal 的任务奖励只在挥拍那一步（δ 函数）给 — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
  - HITTER：球拍奖励只在击球前后的短窗口生效，机身位置奖励只在击球前生效 — [arXiv HTML v2](https://arxiv.org/html/2508.21043v2)
  - SMASH：位置窗口 0.02 s，朝向和速度窗口 0.1 s — [arXiv HTML](https://arxiv.org/html/2604.01158v1)
  - PACE：接近类奖励在容差内截断，并在飞行末段关闭 — [arXiv HTML](https://arxiv.org/html/2509.21690)
- **零指令站立：**
  - 一篇 2024 年人形行走论文只在归一化速度指令 < 0.1 时启用躯干 roll/pitch 惩罚。**仅来自搜索摘要，未读全文** — [arXiv 2407.05148](https://arxiv.org/html/2407.05148v1)
  - Reddit 讨论（非同行评审）称，单靠 action rate 压不住静止时的抖动，建议加二阶差分（动作的"加速度"）惩罚和功率惩罚 — [Reddit 讨论](https://redlib.hbubli.cc/r/reinforcementlearning/comments/1fsouk4/prevent_jittery_motions_on_robot)
  - van Marum 2024 反对用时钟类奖励在站立模式下压脚速，认为这会"directly impedes disturbance rejection"。作者通过让大多数项在双脚着地静止时更高，来**隐式**奖励站立 — [arXiv HTML](https://arxiv.org/html/2404.19173)
- **动作空间被钻空子：** LATENT 去掉潜动作限制（LAB）后整体出现抖动（Smth 25.61 → 37.64），说明"动作空间过宽、策略钻空子"本身就是一种抖动来源 — [arXiv HTML](https://arxiv.org/html/2603.12686)

### Inferences
- 两类阶段性奖励各有分工：
  - **时间窗**任务奖励（只在击球时刻或到达窗口给）会让窗口外"没有任务梯度"，窗口外的行为完全由正则决定。所以窗口外的待机最容易出现无目的的小动作或抖动，需要给窗口外配上**专门的阶段性项**，比如只在等球时生效的姿态保持或速度惩罚。
  - 反过来，Rudin 的经验说明，**到达窗口必须足够长**（他们用 1 s / 6 s），才能逼出"到了就停稳"，而不是在截止前一刻冲刺或倾倒。这直接对应我们 L3"击球前留出准备窗口"的设计。
- van Marum 的提醒对我们有用：待机时压脚速太狠会损害快速启动和抗扰。羽毛球要求随时能启动，所以等球阶段宜压"关节加速度、动作变化、上身晃动"，而不是硬性要求脚速为零。Phybot 允许原地踏步也是这个选择。

### Gaps
- 没有论文给出"按阶段统计的抖动指标"，例如等球阶段与移动阶段各自的 action rate 或关节加速度均值。
- 减速/刹车阶段的抖动和对应修复，在球类机器人文献里没找到专门报告。

## Q6：对我们 L1–L10 课程的含义：平滑要求放在哪、怎么放（综合推断）

### Takeaway
各家共同的做法可以落成三层：

1. **全程不变的底层平滑**：action rate、少量 joint acc，从 L1 起就加，中等权重。
2. **按阶段开关的姿态/静止项**：只在等球窗口和无球时生效，管非持拍臂、球拍预置姿态、上身晃动。
3. **后期才收紧的代价或约束**：energy、torque limit、平滑上限。在 L6–L9 之后加一个"精修"阶段，或改用约束 RL。

这一节全部是推断，依据列在 Cited Findings 里。

### Cited Findings
- "先任务后约束"：Hwangbo 的代价课程 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.08652)；Isaac Lab reach 的 `modify_reward_weight` — [IsaacLab v2.3.2](https://raw.githubusercontent.com/isaac-sim/IsaacLab/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/reach_env_cfg.py)
- 底层平滑从头固定、精修阶段收紧 torque limit 并去掉 shaping：Phybot 羽毛球 — [arXiv HTML v2](https://arxiv.org/html/2511.11218v2)
- 非持拍臂比持拍臂管得紧，同为 Booster T1：PACE 代码中左臂 −0.2 加 −0.1，右臂 −0.05 — [GitHub 配置](https://raw.githubusercontent.com/purdue-tracelab/PACE-ICRA2026/main/legged_lab/envs/t1_tt/t1_tt_config.py)
- 无球时的站姿奖励和"不发球环境"：ANYmal — [arXiv HTML v2](https://arxiv.org/html/2505.22974v2)
- 平滑约束上限取参考步态代价的倍数，而不是调大固定惩罚：Booster T1 踢球 — [arXiv HTML v2](https://arxiv.org/html/2512.06571v2)
- 到达奖励窗口需足够长，配合 stall 惩罚：Rudin 2022 — [arXiv HTML](https://arxiv.org/html/2209.12827v1)

### Inferences
- **L1 站立、L2 行走：**
  - 从这里开始加 action rate 和 joint acc，并在后续各级**保持权重不变**；Phybot 在 50 Hz、action scale 0.25 下用 −0.8，可作为量级参考，但要按我们的动作缩放折算。
  - L2 的"无谓抖动"惩罚不宜过重，以免 L3 以后出现 Hwangbo 说的"站着不动"局部最优。
  - 可以用 Hwangbo 式的 k_c 渐进，或 Isaac Lab 的 `modify_reward_weight` 在 L2 后期再提高。
- **L3 定时到位加准备窗口：**
  - 用 Rudin 式的窗口奖励，只在击球前最后一段时间计分，窗口要足够长，才能逼出"到了就停稳"。
  - 在准备窗口里加**阶段性**的静止/姿态项，例如关节速度、加速度惩罚和上身角速度惩罚。窗口外不加，以免拖慢启动。
  - 参考 ANYmal，保留一部分"不发球"的环境或时间段，在里面专门奖励回到准备姿态。
- **L4 球拍预置：**
  - 用 Phybot 的 r_hold 或 PACE 的关节偏差项管手臂，只在无球或等球时生效。
  - 非持拍臂（左臂）权重约为持拍臂的 3–4 倍。
  - 挥拍时允许左臂反向摆动，以抵消角动量（Phybot 的观察）。所以左臂的约束应在击球窗口内放松或关闭。
- **L5 触球、L6 合法回球：** 不收紧平滑，以免压掉爆发挥拍。Phybot 在挥拍阶段只新增了 energy（−0.01）和 collision，没有加重 action rate。
- **L7–L9 落点、飞行时间、多样来球：** 学会之后加一个精修阶段：收紧 torque limit 或 energy（Phybot S3 收紧到 5 倍），或者把平滑写成约束，上限取 L2 平稳行走时的每步正则代价的若干倍（Booster T1 用 1.5 倍）。
- **监测指标：** 参考 SMASH 和 LATENT 的平滑指标（每步平均关节加速度），**分阶段统计**：等球、移动、挥拍、恢复四段分开算。这样能判断抖动出在哪一段，而不是只看全程均值。
- **我们只在仿真里评测：** 硬件动机的项（电流、膝关节力矩、跺脚冲击）不是必需的。但抖动可能通过两条途径影响胜率：一是破坏平衡，二是降低球拍到位精度。这一点在我们的设置下需要实测确认。

### Gaps
- 上面这些放置建议都是从不同任务、不同机器人的做法拼出来的，**没有一篇论文在同一任务上验证这种分层放置**。需要我们在 Booster T1 上做消融，例如"L2 起固定平滑"对比"L6 后再收紧"。
- Booster T1 上合适的 action rate 绝对量级，需要结合我们自己的 action scale 实测。PACE 用 −0.025，Booster T1 踢球用 −1.0，两者差 40 倍，无法直接借用。
