# 限时到达与大范围变速步法：课程与任务设计调研笔记（legged robots，含人形）

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../人形机器人步法稳定性与课程设计.md)。人体经验律和 LIP/刚腿模型只在各自假设下成立，不能作为 T1 的硬速度或稳定边界。

说明：本笔记的事实都来自原文（arXiv PDF 全文、官方代码）。"Inferences" 是我基于这些事实的推断和对本项目（Booster T1、Isaac Lab 2.3.2、RSL-RL PPO、4096 envs、50 Hz、步法环境）的建议，未经实验验证。凡是原文没给出的数字都放在 "Gaps"。调研时间 2026-11-04。

---

## Q1. Rudin et al. 2022 "Advanced Skills…"（带时间预算的位置目标）的确切任务形式，以及后续 position-goal 工作

### Takeaway
Rudin 2022 的核心是：观测给出"目标位置 + 剩余时间"，task reward 只在 episode 最后 T_r 秒发放（T=6 s，T_r=1 s），再加两个辅助项：exploration bias（任务奖励到 50% 后去掉）和 stall penalty（速度 <0.1 m/s 且离目标 >0.5 m 时扣 1）。后续 ETH 系工作（ANYmal Parkour、Risky Terrains）和 ABS 都沿用"时间窗口内的位置奖励 + Don't-wait/Move-in-direction + 到点后 Stand-still"这一套；ABS 另加 agile 项来主动鼓励跑快。

### Cited Findings
**Rudin, Hoeller, Bjelonic, Hutter, IROS 2022 (arXiv 2209.12827)**
- 任务定义：机器人必须"在给定时间内"到达目标位置，成功与否只在 episode 结束时评估，"policy does not need to reach the target as fast as possible"，路径和步态都由 policy 自己选。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- 观测：关节位置/速度、base 线/角速度、commands、上一步动作、周围地形高度采样。commands = 目标在 base frame 下的 3D 位置 + 到达该位置的剩余时间。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- Task reward（式 1）：`r_task = (1/T_r) · 1/(1+‖x_b − x_b*‖²)`，当 `t > T − T_r` 时发放，否则为 0。原文强调 "T_r needs to be long enough to force the policy to stop at the target in a stable configuration. Otherwise, the policy learns to jump or lean towards the target at the last moment"，这样在没有 reset 的真机上会摔。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- 惩罚项（式 2）：`r_pen = −c1‖q̈‖² − c2‖τ‖² − c3·N_collisions − c4‖a − a_prev‖² − c5·Σ_feet‖ẍ_f‖²`（新加了 feet acceleration 项以减小落地冲击）。论文没给 c1–c5 的数值。论文认为只要准时到达，policy 就能自由地降低这些惩罚而不牺牲主任务，形成"先解决任务、再优化动作质量"的分层结构。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- Exploration reward（式 3）：`r_bias = ẋ_b·(x_b* − x_b) / (‖ẋ_b‖‖x_b* − x_b‖)`（base 速度方向与目标方向的余弦）。"r_bias is removed once r_task reaches 50 % of its maximum value"。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- Stall penalty（式 4）及其理由：因为 discount γ<1，而运动时惩罚更大，policy 会把负惩罚往后推，"learns to wait until the last moment when it suddenly runs fast towards the target"。为此加 `r_stall = −1`，条件是 `‖ẋ_b‖ < 0.1 m/s` 且 `‖x_b − x_b*‖ > 0.5 m`。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- Episode：目标在初始位置周围按极坐标均匀采样，半径 1–5 m，高度为地面以上 0.5 m；落在洞或高障碍上的目标重新采样。T = 6 s，task reward 从第 5 s 开始发，持续 T_r = 1 s。结束时离目标 0.5 m 以内即算"通过该地形"，用于 terrain curriculum。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- 训练稳定性：时间上稀疏的 task reward 让 critic 难以预测，换随机种子就可能训练失败。他们做了三处改动：每次迭代步数加倍（4096 robots × 48 steps ≈ 200k samples）；episode 从 20 s 缩到 6 s；**去掉 time-out bootstrapping**，因为剩余时间已经输入给 actor 和 critic，问题是有限时域的。共训练 2000 iterations，约 1 小时。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- 结果（Table I，95% 成功率下能解决的最高地形难度；V=速度跟踪 / Pc=连续位置跟踪 / Pf=末端位置跟踪，即本文方法）：stairs 0.22 / 0.2 / 0.4 m；slope 35 / 21 / 48°；random steps ±0.14 / ±0.16 / ±0.2 m；obstacles 0.35 / – / 0.85 m；gap 0.15 / 0.65 / 1.2 m；pit 0.1 / 0.65 / 0.95 m。评测方式：8 s 内穿越 4 m；Pf 的目标设在前方 5 m，最终在 0.5 m 内且未摔倒才算成功。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- 连续位置跟踪（每步都给 r_task，即 T_r = T）：最优解接近 "bang-bang"，动作过激；所有地形都不如 Pf，障碍地形完全失败；因为动作太激进，没有上真机。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- "时间即速度旋钮"：把目标固定在前方 3 m、给一个常数剩余时间，就能得到伪速度控制。"When the policy believes it has a lot of time … it will adopt a slow and safe gait. As that time is reduced, it will try to close the gap faster"。部署时用摇杆的幅值去缩放剩余时间。训练中的速度大多在 1 m/s 左右（5 s 走 5 m）。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- 已知缺陷：policy 只朝一个方向走（每次训练随机固定一个方向），偏好转身而不是侧走或倒走。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- 真机：跳过 0.6 m 的 gap，爬上 0.55 m 的箱子，以及在障碍间绕行。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)

**ABS: Agile But Safe（He et al., RSS 2024, arXiv 2401.17583），Go1 高速到点**
- `r_task = 60·r_possoft + 60·r_postight + 30·r_heading − 10·r_stand + 10·r_agile − 20·r_stall`。 — [ABS](https://arxiv.org/abs/2401.17583)
- 跟踪项的通式：`r_track = 1/(1+‖e/σ‖²) · 1(t > T − T_r)/T_r`。soft position：σ = 2 m，T_r = 2 s；tight position：σ = 0.5 m，T_r = 1 s（用来让机器人停在目标点）；heading：σ = 1 rad，T_r = 2 s，离目标超过 σ_soft 时关闭。 — [ABS](https://arxiv.org/abs/2401.17583)
- `r_stand = ‖q − q̄‖₁ · 1(t > T − 1 s)/1 s · 1(d_goal < σ_tight)`：到点后保持标称站姿。 — [ABS](https://arxiv.org/abs/2401.17583)
- `r_agile = max{ReLU(v_x / v_max)·1(朝向正确), 1(d_goal < σ_tight)}`，v_max = 4.5 m/s（原文说这是"an upper bound of v_x that cannot be reached"）；"朝向正确"指机身朝向与机器人到目标连线的夹角 < 105°。到达目标后该项直接取满分 1，相当于"尽早到达并停住"。r_stall：静止、d > σ_soft 且朝向不正确时为 1。 — [ABS](https://arxiv.org/abs/2401.17583)
- 观测包含 episode 剩余时间 `T − t`。Episode 长度 U(7, 9) s；目标 x ~ U(1.5, 7.5) m，y ~ U(−2, 2) m；目标朝向 = atan2(y, x) + U(−0.3, 0.3)。 — [ABS](https://arxiv.org/abs/2401.17583)
- Curriculum：地形难度 0–9 级。episode 结束时 d_goal < σ_tight 则升级，d_goal > σ_soft 则降级，最高级"毕业"后随机分配到某一级。ERFI 力矩扰动也随等级放大。 — [ABS](https://arxiv.org/abs/2401.17583)
- 结果：π^Agile（仿真，10k episodes）成功率 77.3%，碰撞 21.7%，超时 1.0%，成功 episode 的峰值速度 3.55 m/s、平均 2.39 m/s。真机峰值 3.1 m/s，对比 Rapid Locomotion 的 2.5 m/s；仿真峰值 4.0 vs 4.1 m/s。步态是 gallop，Rapid 接近 trot。 — [ABS](https://arxiv.org/abs/2401.17583)

**ANYmal Parkour（Hoeller et al., Science Robotics 2024, arXiv 2306.14874）**
- 各技能（walk、jump、climb up/down、crouch）都"must reach a target position within a given time"，额外加一个末端 heading 目标；用 symmetry augmentation 解决了 Rudin 2022 的单方向问题。 — [ANYmal Parkour](https://arxiv.org/abs/2306.14874)
- 运动层奖励（Table S2，t* = 到局部目标的剩余时间）：position tracking `1(t*<1)·(1 − 0.5‖r_xy − r*_xy‖)`，权重 10；heading `1(t*<1)·(1 − 0.5‖ψ − ψ*‖)`，权重 5；Don't wait `1(‖v_b‖ < 0.2)`，权重 −1；Move in direction `cos⟨v_b, r* − r⟩`，权重 1；Stand at target `S_L·‖q − q_d‖`，权重 −0.5，其中 `S_L = 1(‖r_xy − r*_xy‖ < 0.25)·1(‖ψ − ψ*‖ < 0.5)`；termination −200。 — [ANYmal Parkour](https://arxiv.org/abs/2306.14874)
- 导航层（5 Hz，下面是 50 Hz 的运动层）观测"the remaining time to accomplish the task"，输出技能选择和局部的位置/heading/时间指令。奖励 `1(t*=0)·(40·S_N − ‖r − r*_G‖)`，权重 0.15，只在最后一步给。Curriculum："first place the global targets close to the robots' starting positions and then move them further away … as the reward increases"。 — [ANYmal Parkour](https://arxiv.org/abs/2306.14874)
- 训练分布里混入简单地形：walk 用 60% 楼梯、20% 斜坡、20% 随机障碍；其他技能都是 80% 专项障碍 + 20% 随机粗糙地形，原文称"This leads to more natural gaits and better performance upon deployment"。速度最高 2 m/s。 — [ANYmal Parkour](https://arxiv.org/abs/2306.14874)

**Learning Agile Locomotion on Risky Terrains（Zhang, Rudin, Hoeller, Hutter, arXiv 2311.10484）**
- Task reward 同 Rudin：`r_task = (c_task/T_r)·1/(1+‖χ − χ*‖²)`，当 t > T − T_r 时发放（χ 可以是位置或 heading）。 — [Risky Terrains](https://arxiv.org/abs/2311.10484)
- Table IV（δ_T(t0) = (1/t0)·1(t > T − t0)，δ_p(d0) = 1(‖p − p*‖ < d0)，δ_ψ 同理）：Position tracking `1/(1+‖p − p*‖²)`，权重 10·δ_T(2)（Stones-2Rows / Balance-Beams 上为 25·δ_T(4)）；Heading `5·δ_p(2)·δ_T(4)`；Don't wait `1(‖v‖ < 0.2)`，权重 −(1 − δ_p(1))；Move in direction `cos⟨v, p* − p⟩`，权重 1，**只在前 150 iterations 使用**；Stand Still `2.5‖v‖ + 1‖ω‖`，权重 `−δ_p(0.25)·δ_ψ(0.5)·δ_T(1)`；Aggressive motion `(|v_H| − 1)²·1(|v_H| > 1)`，S2/BB 上权重 −5；termination −200。 — [Risky Terrains](https://arxiv.org/abs/2311.10484)
- 时间预算与距离的联合随机化（Table III）：Stones-Everywhere episode [5, 7] s、目标距离 [1.5, 4.9] m；Stones-2Rows [6, 8] s、[3.5, 4.5] m；Balance-Beams [8, 10] s、[3.5, 4.5] m；Stepping-Beams [5, 7] s、[2.5, 4.0] m。"We slightly extend the episode length to slow down the aggressive motions"，即用时间预算控制动作激进程度。 — [Risky Terrains](https://arxiv.org/abs/2311.10484)
- 权衡（原文）：短的奖励窗口有利于自主发现路径，但奖励更稀疏、探索更难；长 episode 让动作不那么激进，但同样让奖励更稀疏。他们部分靠 pre-train + finetune 绕开这个矛盾。 — [Risky Terrains](https://arxiv.org/abs/2311.10484)
- 结果：真机 ANYmal-D 在稀疏踏石和窄平衡木上峰值前向速度 ≥ 2.5 m/s（踏石上 2.7 m/s）。 — [Risky Terrains](https://arxiv.org/abs/2311.10484)

**稠密奖励的对照与人形 position-goal 工作**
- Extreme Parkour 用稠密、限速的进度奖励：`r_tracking = min(⟨v, d̂_w⟩, v_cmd)`（速度在 waypoint 方向上的投影，以指令速度封顶）；走过的距离小于期望距离 v_cmd·T 的一半就降级。 — [Extreme Parkour](https://arxiv.org/abs/2309.14341)
- No More Marching（Digit 人形，短距离 SE(2) 目标）：用 constellation reward `d_con = (1/N)·Σ‖p_i − p_i*‖²`，即固连在机身上的一组点与目标位姿下对应点的距离，把位置和朝向误差合在一起。评测指标为 final pose error、energy、time to target、footstep count。指令每 4–8 s 重新采样，episode 8 s。 — [No More Marching](https://arxiv.org/abs/2508.14098)

### Inferences
- 对 0.5–2 s 的短预算，Rudin 式的 T_r 必须按比例缩短。但原文警告 T_r 太短会导致"最后一刻扑/倾向目标"，这正好就是"急停"失败的表现。一个折中是让 episode（或对单个球的评估）在 deadline 之后继续若干百毫秒，在 deadline 前后的窗口内同时奖励"位置在容差内"和"速度/角速度小"（参考 Risky 的 Stand Still `−(2.5‖v‖ + ‖ω‖)·δ_p·δ_ψ·δ_T`、ABS 的 r_stand）。这样"刹住"本身就成了任务的一部分，而不是事后的正则。
- 本项目目前的成功判据是"球下落穿过 1.0 m 时 torso 在站位 0.3 m 内"，并不要求停住，所以 policy 可能学会冲过站位时恰好经过 0.3 m 圆。若希望出现真正的急停，评测和奖励都应加上 deadline 时刻的速度上限，或者 deadline 之后一小段时间内的位置保持。
- ABS 的 `r_agile` 在到达后给满分 1，等于"越早到越好、到了就停"。这比 Rudin 的"时间够就慢慢走"更接近羽毛球（提前到位、等球）。Rudin 的 stall penalty 解决"晚出发"，ABS 的 agile 项解决"不够快"，两者针对的是同一个 γ<1 导致的拖延问题。

### Gaps
- Rudin 2022 没给 c1–c5 的数值、PPO 的 discount、网络结构细节（本次读到的 PDF 正文中没有）。
- 没找到 Rudin 2022 式"末端奖励"在 <2 s 这种极短时间预算上的直接实验，引用的 position-goal 工作的预算都在 5–10 s。

---

## Q2. 速度指令课程：Rudin 2021 的 game-inspired curriculum、Rapid Locomotion 与 Walk These Ways 的 grid adaptive curriculum

### Takeaway
legged_gym 的 command curriculum 是全局的：所有环境共用一个速度范围，平均跟踪奖励 >0.8×scale 时左右各扩 0.5 m/s。terrain curriculum 才是按环境的：走够远就升级，走不到一半就降级，最高级毕业后随机分配。Rapid Locomotion / Walk These Ways 把指令空间离散成网格，每个格子独立记录成功与否，成功后把邻格也加入采样分布，而且格子权重只增不减。这样能自动找到"跑得快"与"转得急"之间的可行边界（ω ~ 1/v）。Mini Cheetah 用 grid curriculum 加 system ID 模块跑到 3.9 m/s。

### Cited Findings
**legged_gym（Rudin et al. 2021 "Learning to Walk in Minutes…"，[arXiv 2109.11978](https://arxiv.org/abs/2109.11978)）的官方实现**
- Terrain（game-inspired）curriculum：`move_up = distance > env_length/2`；`move_down = (distance < ‖cmd_xy‖·max_episode_length_s·0.5) & ~move_up`；`level += move_up − move_down`；到达最高级的机器人被送到随机等级（`randint(max_terrain_level)`），最低为 0。 — [legged_gym legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- Command curriculum：当 `mean(episode_sum[tracking_lin_vel]) / max_episode_length > 0.8·reward_scale[tracking_lin_vel]` 时，`lin_vel_x` 的上下界各外扩 0.5，并 clip 到 `±max_curriculum`。该函数只在 `common_step_counter % max_episode_length == 0` 时调用，注释说明"the maximum command is common to all envs"，也就是全局范围，而不是按环境。默认 `max_curriculum = 1.0`，`curriculum = False`，`resampling_time = 10 s`，`episode_length_s = 20`，`lin_vel_x = [−1, 1]`。 — [legged_gym legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)、[legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)
- Isaac Lab 2.3.2 的 `terrain_levels_vel` 与上面的逻辑一致：走过超过 terrain 尺寸一半就升级，少于指令速度 × episode 时长 × 0.5 就降级。默认 velocity 环境：`resampling_time_range = (10, 10)`，**`rel_standing_envs = 0.02`**（2% 的环境收到零速度指令，用来学站立），`rel_heading_envs = 1.0`，速度范围 ±1，episode 20 s；CurriculumCfg 里只有 terrain_levels 一项。 — [Isaac Lab curriculums.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/curriculums.py)、[velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)

**Rapid Locomotion via RL（Margolis et al., RSS 2022, arXiv 2205.02824）**
- 直接从大范围均匀采样（v_x ∈ [−4, 4]，ω_z ∈ [−5, 5]）时学习失败："if most of the commands are high-velocity, the agent fails to gather enough reward"。 — [Rapid Locomotion](https://arxiv.org/abs/2205.02824)
- 两种自适应课程。初始化都是 (v_x, ω_z) ∈ [−1, 1]² 上的均匀分布，离散成分辨率 [0.5 m/s, 0.5 rad/s]、以 0 为中心的网格，并设成功阈值 γ ∈ (0, 1)。**Box Adaptive**：两个维度的边缘分布各自独立扩展。**Grid Adaptive**：在联合网格上，若某个 episode 的指令 (v_x, ω_z) 满足 `r_vx ≥ γ` 且 `r_ωz ≥ γ`，就把它 4-连通邻居的概率置 1（式 11）。 — [Rapid Locomotion](https://arxiv.org/abs/2205.02824)
- 为什么要联合建模：高速时离心力使最大可行转速与线速度约成反比（ω_z ~ 1/v_x），"most high-speed commands are infeasible"。Box 课程会频繁生成不可行的组合，"hinder learning"；Grid 课程"can limit itself to sampling combinations … that are jointly feasible"。 — [Rapid Locomotion](https://arxiv.org/abs/2205.02824)
- 评测指标 "command area"：把 v_x–ω_z 平面按 0.5 × 0.5 分格，每格跟踪误差为 5 次 trial 的 RMS；画出误差低于阈值 ε0 的格子面积随 ε0 变化的曲线。Grid > Box > 无课程（无课程的 policy 只会原地抖）。 — [Rapid Locomotion](https://arxiv.org/abs/2205.02824)
- 结果：真机指令斜坡升到 6.0 m/s，带 system ID 模块 + grid curriculum 的 policy 多个种子平均持续速度 3.8 m/s，最高 3.9 m/s；户外 10 m 冲刺平均 3.4 m/s。PPO：4096 envs，每次 rollout 21 步，共 400M timesteps，discount 0.99，GAE 0.95。跟踪奖励为 `exp(−|v_xy − v_xy^cmd|²/σ)`（权重 0.02）和 yaw 项（权重 0.01）。 — [Rapid Locomotion](https://arxiv.org/abs/2205.02824)

**Walk These Ways（Margolis & Agrawal, CoRL 2022, arXiv 2212.03238）的官方代码，即 RewardThresholdCurriculum 的确切逻辑**
- 每个指令维度按 `(low, high, n_bins)` 均匀分箱，所有维度做 meshgrid。权重初始为 0，按 `weights / sum` 采样一个 bin，再在 bin 内均匀采样。`set_to(low, high)` 把初始框内所有 bin 的权重设为 1。 — [walk-these-ways curriculum.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/curriculum.py)
- `update()`：若某个 bin 上**所有**跟踪奖励都超过阈值，该 bin 以及中心落在其 `±local_range` 内的所有 bin 权重 +0.2，上限 1。没有任何降权操作，所以采样分布永远不会丢掉已解锁的区域。 — [walk-these-ways curriculum.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/curriculum.py)
- 成功判据：用 resampling 窗口内（`min(max_episode_length, resampling_time/dt)` 步）的每步平均奖励，与 `curriculum_thresholds[key] × reward_scale[key]` 比较。`local_range` 在速度维度上取 0.55（相当于相邻一格，含对角）。 — [walk-these-ways legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)
- 实际训练配置：阈值 `tracking_lin_vel = 0.8`、`tracking_ang_vel = 0.7`、`tracking_contacts_shaped_force/vel = 0.90`；`limit_vel_x = [−5, 5]`、`limit_vel_yaw = [−5, 5]`，各 21 个 bin（约 0.48 m/s 一格）；初始区域 `lin_vel_x = [−1, 1]`、`ang_vel_yaw = [−1, 1]`；`resampling_time = 10 s`；每个 gait 类别各有一个 curriculum（`gaitwise_curricula = True`）。 — [walk-these-ways train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)

### Inferences
- "范围如何按环境扩展"有三种模式：(a) 全局范围、按平均奖励扩（legged_gym command curriculum）；(b) 每个环境自己的等级（terrain curriculum、ABS，也是本项目当前的 5 级方案）；(c) 共享的离散分布，由每个环境的 episode 结果逐格更新（Rapid/WTW）。(c) 权重单调，不存在"整体等级来回震荡"的问题。本项目记忆里提到的 level_mean 周期性摆动是 (b) 类方案的特征，(c) 在结构上能避免。
- 把 Rapid 的 (v_x, ω_z) 换成本项目的 (距离 d, 时间预算 T)，二者的耦合方式相同：可行的 T 随 d 增大而增大，且边界未知。用 2D grid 让课程自己找到可行边界，比 5 个手工等级更合适。阈值可以参照 WTW 的 0.8 成功率，并要求每格最少样本数（见 Q5）。

### Gaps
- Rapid Locomotion 论文正文没有给出 γ 的具体数值（只说"constant value between 0 and 1"）；WTW 代码中线速度用 0.8、角速度用 0.7，可作参考。
- 没有找到 grid curriculum 在人形机器人上的公开实现或数值结果。

---

## Q3. 自动课程 / teacher 算法（ALP-GMM、PLR、成功率区间、learning progress），在 locomotion 上的应用，以及防止遗忘

### Takeaway
这类方法基本可归为两种：按"中等难度"选任务（成功率或可通行度落在 [0.1, 0.9] 或 [0.5, 0.9]），或者按"学习进度"选任务（成功率变化的绝对值）。防遗忘几乎都靠显式回放：Goal-GAN 有 1/3 的样本来自回放池，Lee 2020 以 5% 概率从回放内存采样，ALP-GMM 有 20% 随机采样，PLR 混入按 staleness 的分布，WTW 的格子权重只增不减。用"双向"（绝对值）learning progress 时，被遗忘的任务会被重新采到。

### Cited Findings
- **Lee et al. 2020（Science Robotics，ANYmal 盲走）的自适应地形课程**：transition 级指标 `ν = 1(v_pr > 0.2 m/s)`，其中 v_pr 是 base 速度在指令方向上的投影；traversability `Tr(c_T, π) = E[ν] ∈ [0, 1]`；目标是 `Tr ∈ [0.5, 0.9]` 的地形参数（"neither too easy nor too difficult"），desirability 定义为 `Td = Pr(Tr ∈ [0.5, 0.9])`。用 SIR particle filter 维护高 desirability 参数的分布，并且"leverage replay memory to prevent degeneration of the particle filter and to avoid catastrophic forgetting"，从回放内存采样的概率 P_replay = 0.05。 — [Lee et al. 2020](https://arxiv.org/abs/2010.11251)
- **Goal-GAN（Florensa et al., ICML 2018）**：中等难度目标集合 `GOID = {g : R_min ≤ R_g(π) ≤ R_max}`，取 R_min = 0.1、R_max = 0.9（原文称 R_min ∈ (0, 0.25)、R_max ∈ (0.75, 1) 的结果基本相同）。防遗忘：2/3 的目标来自 GAN，1/3 从回放池均匀采样；只有与池中已有目标距离大于 ε 的新目标才会被加入池，以免回放池集中在一小片区域。 — [Goal-GAN](https://arxiv.org/abs/1705.06366)
- **ALP-GMM（Portelas et al., CoRL 2019）**：对新采样的任务参数 p_new，用 KD-tree 找最近的历史参数 p_old，`ALP = |r_new − r_old|`。在最近 250 个 (参数, ALP) 对的窗口上周期性拟合 GMM，k ∈ [2, k_max = 10]，用 AIC 选 k；按各高斯分量的平均 ALP 成比例地选分量再采样；另有 p_rnd = 20% 的随机采样。用绝对值是为了让已掌握区域退化时也能被检测到（"preventing catastrophic forgetting"），最近邻查找用的是包含全部历史的数据库。 — [ALP-GMM](https://arxiv.org/abs/1910.07224)
- **Prioritized Level Replay（Jiang et al., ICML 2021）**：`P_replay = (1 − ρ)·P_S + ρ·P_C`。P_S 用 rank prioritization：`h(S_i) = 1/rank(S_i)`，`P_S ∝ h(S_i)^(1/β)`；staleness 分布 `P_C(l_i) ∝ c − C_i`（c 为总 episode 数，C_i 为该 level 上次被采样时的计数）。分数用 L1 value loss（GAE 的平均绝对值）。Procgen 上最优约为 β = 0.1、ρ = 0.1，部分设置下 ρ = 0.3 更好。 — [PLR](https://arxiv.org/abs/2010.03934)
- **双向 learning progress（Kanitscheider et al. 2021, Minecraft）**：对每个任务维护两个 EMA，p_fast 是成功率的 EMA，p_slow 是对 p_fast 再做一次同样的 EMA；`LP = p_fast − p_slow`，bidirectional 取绝对值，unidirectional 取 ReLU。unidirectional "undergoes cycles where it forgets and rediscovers"，bidirectional 则会采样"tasks that are being forgotten"。另外对低成功率任务加额外权重。 — [Kanitscheider et al. 2021](https://arxiv.org/abs/2106.14876)
- **locomotion 中的"放宽降级"**：Risky Terrains 指出，标准的"好就升、差就降、最高级随机"课程在高风险地形上存在级间难度鸿沟。他们改为"only gets demoted when the policy cannot outperform random actions in the remaining distance to the target"，让机器人留在当前级直到攻克。 — [Risky Terrains](https://arxiv.org/abs/2311.10484)
- **混入简单任务**：ANYmal Parkour 的每个专项技能固定混入 20% 随机粗糙地形（见 Q1）；legged_gym、ABS 把最高级毕业的机器人随机分配到各级，持续覆盖低难度。 — [ANYmal Parkour](https://arxiv.org/abs/2306.14874)、[legged_gym](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)、[ABS](https://arxiv.org/abs/2401.17583)

### Inferences
- 本项目已有"25% 概率采样更低等级"，作用相当于 Goal-GAN 的 1/3 回放、Lee 的 5% 回放。改成 2D grid 后可以保留同样的机制：例如 80% 按 grid 权重采样（或进一步按 |ΔSR| 加权），20% 从"已掌握格子"均匀采样。这些比例来自上面文献的取值范围，本项目的最优值未验证。
- 若采用 learning-progress 加权，用每格成功率的快/慢 EMA 差的绝对值即可（Kanitscheider），实现成本低于 ALP-GMM 或 PLR。每格的样本数要足够：本项目 8 球窗口的升降判据噪声很大，按二项分布估算，p = 0.8 时 8 个样本的标准差约 0.14。这是我的计算，不是文献结论。
- 对 4096 并行环境，Lee 2020 的"成功率区间 [0.5, 0.9]"或 Goal-GAN 的 [0.1, 0.9]，可以直接作为 grid 格子的"活跃"判据：只在活跃格子上集中采样，掌握的格子（>0.9）按回放比例保留。

### Gaps
- 没有找到把 PLR 或 ALP-GMM 直接用于 Isaac Gym / Isaac Lab 大规模 locomotion 训练并报告数值的论文（本次检索范围内）；locomotion 上有据可查的是 Lee 2020 的 particle filter 和 Rapid/WTW 的 grid。
- 没有找到关于"easy case 遗忘"在 locomotion 中的定量研究（例如掌握短距离后再练长距离，短距离精度是否下降）。

---

## Q4. 人形机器人：走到跑的课程、跑与急停、敏捷变向；以及使用 deadline/time-to-go 观测的人形工作

### Takeaway
人形跑步的工作主要靠速度指令和逐步扩大的速度范围（G1 上 0–2.5 m/s、1.1–3.7 m/s，预印本声称最高 6 m/s），常配参考动作或 AMP。显式急停几乎没有专门研究，只靠一定比例的零速度指令（Isaac Lab 默认 2%）。真正使用"time-to-go"观测并要求"在时刻 T 到达"的人形工作集中在球类任务：HITTER（G1 乒乓）、PACE（**Booster T1** 乒乓，23 关节）、两篇人形羽毛球，以及 ANYmal+机械臂羽毛球。它们的共同做法是：actor 观测击球时间和击球点，critic 额外得到剩余目标数或下一个球的时间，位置奖励只在击球前或击球时刻附近有效。

### Cited Findings
**跑步与走跑过渡（多为 Unitree G1）**
- RuN（G1）：0–2.5 m/s 连续速度范围，平滑地从走过渡到跑。训练指令 `v_x ∈ [0, 2.5]`、`v_y ∈ [−0.3, 0.3]`、`ω_z ∈ [−0.5, 0.5]`；参考数据集大多集中在 0.5–1.5 m/s，因此按目标速度直方图做加权采样。 — [RuN](https://arxiv.org/abs/2509.20696)
- Chasing Autonomy（G1）：真机跑到 3.3 m/s。跑步 policy 训练速度 1.1–3.7 m/s；40% 的环境从"最快的走路参考姿态（1 m/s）"初始化，以学会从走到跑；走路 policy 也学跑到走的过渡。另注：原文说不用人类数据的轨迹优化器在 3 m/s 以上不收敛（这是参考轨迹的生成问题，不是 RL 训练的问题）。 — [Chasing Autonomy](https://arxiv.org/abs/2603.25902)
- SPRINT（G1，2026-05 预印本）：progressive curriculum "gradually expands the velocity command sampling space from static standing to sprints"，最终 `v_x^cmd ∈ [0, 6] m/s`、`ω_z ∈ [−0.7, 0.7]`，声称户外真机峰值 6 m/s。 — [SPRINT](https://arxiv.org/abs/2605.28549)（单一预印本，未独立核实）
- 统一走、跑、起身的 state-dependent AMP（G1）：普通模式指令 [−0.5, 1.0] m/s，快速模式 [−1.5, 3.0] m/s。 — [Unified Walk/Run/Recovery](https://arxiv.org/abs/2605.18611)
- Booster Gym（**Booster T1** 官方训练框架）："curriculum learning to progressively increase the magnitude of velocity commands"；按一定概率把指令设为 stand still，以学站立与行走之间的切换；指令改变时截断序列。论文正文没有给出具体概率和速度上限。 — [Booster Gym](https://arxiv.org/abs/2506.15132)
- Isaac Lab 默认速度环境中有 2% 的站立指令环境（`rel_standing_envs = 0.02`）。 — [Isaac Lab velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)

**带 deadline / time-to-go 的人形（及腿足+臂）球类工作**
- **HITTER（G1 乒乓，Su et al. 2025）**：actor 观测 time to strike `t_strike`、目标 base 位置、目标拍位置/速度。拍的位置/速度/姿态奖励"only activated during a short window around the hitting time"；base 位置奖励"activated only before the strike, enabling the policy to prepare for transitioning to the next target"。由于稀疏项使回报依赖剩余击球次数，critic 额外得到 `t_left`。对人类对手最多连续 106 拍。 — [HITTER](https://arxiv.org/abs/2508.21043)
- **PACE（Booster T1，23 个旋转关节，乒乓）**：球过台时间 <0.5 s，机器人必须提前移动。到位奖励是稠密的：惩罚拍与预测击球点的距离，以及 base 与"击球点减去手臂偏移"的距离；另外生成一个与 base 位置误差成正比的伪速度指令并惩罚速度偏差；误差进入容差后奖励封顶，并"disable the prediction-based reward near the end of the ball's flight"。真机上出现了横向和前后协调的步法。 — [PACE](https://arxiv.org/abs/2509.21690)
- **人形全身羽毛球（Liu et al., arXiv 2511.11218 v4，标题改为 "…via an Annealed RL Curriculum"）**：actor 得到目标元组（hit time、intercept position、目标拍姿态）；critic 额外得到后续两次击球时间、下一个击球目标和剩余目标数。每个 episode 6 个击球目标。三阶段退火课程：S1 步法 `r_track = exp(−4·max(d − 0.3, 0))`，d 为 base 到击球点的水平距离，0.3 m 内给满分；S2 加入只在 t = t* 时刻生效的稀疏击球奖励，容差从 σ_p = 2.0、σ_r = 8.0 逐步收紧到 0.1、1.0；S3 去掉靠近目标的奖励和若干步态 shaping。训练用的击球点过滤条件：x ∈ [−0.8, 0.8]、y ∈ [−1, 0.2]、z ∈ [1.5, 1.6] m，且 traversal time ≥ 0.8 s。发球到击球通常 <1.0 s，其中 0.36 s 用于轨迹预测，控制器剩下不到 0.7 s。4096 envs，单张 4090 训练 12.4 h。真机 target-known policy 回球 42/46（91.3%），出球速度最高 19.1 m/s。 — [Liu et al.](https://arxiv.org/abs/2511.11218)
- **类人羽毛球技能（Chen et al., arXiv 2602.08370）**：Time-to-Hit（TTH）为标量，"clipped to the range [−2, 2] seconds"，TTH > 0 为准备阶段，TTH < 0 为恢复阶段，并按阶段把另一阶段的目标置零。跟踪奖励先按 |TTH| 指数衰减加权，最后一阶段换成稀疏指示 `1(|TTH| < ε)`。真机零样本迁移，正手挑球成功率 90%。 — [Chen et al. 2026](https://arxiv.org/abs/2602.08370)
- **ANYmal + 机械臂羽毛球（Ma et al., Science Robotics 2025）**：在指定时刻跟踪末端目标状态，直接沿用 Rudin 2022 的 time-based rewards；actor 观测"Time until the interception"；critic 额外得到距发球和距下一次发球的时间；每个 episode 6 个击球目标，间隔 2 s。真机：固定 1.6 s，距离 0.5 m 时不迈步、只调机身；1.5 m 时用不规则步态；2.2 m 时用类 gallop 的高频步态。固定距离 2 m 时，给 0.8 s 能靠高频小步加伸臂成功；给 0.4 s 时"physically impossible"，机器人没够到，但"managed to avoid excessive base limb motion … demonstrating awareness of its current physical limitations"。 — [Ma et al. 2025](https://arxiv.org/abs/2505.22974)
- **Humanoid Goalkeeper（2510.18002）**：原文写球的飞行时间"typically 0.4– seconds"（PDF 抽取残缺，上限缺失），episode 设为 3 s，留出"post-task stabilization"时间；球被挡住后才启用 `r_post = exp(−σ·‖Err_stable‖)·1(ball stopped)`，奖励回到标称姿态；目标点在"预测落点"和"真实球位置"之间按距离切换。 — [Humanoid Goalkeeper](https://arxiv.org/abs/2510.18002)

### Inferences
- 与本项目最接近的先例是 PACE（同一款 T1）和 Liu 的人形羽毛球。两者对步法都用**稠密的"区域到达"奖励**（误差进入容差后封顶），再在击球时刻叠加稀疏项，而不是 Rudin 式的纯末端奖励。时间预算都在 1 s 量级甚至更短，说明纯末端稀疏奖励在亚秒级预算下可能难以探索。这是推断，没有直接对照实验。
- "急停"在这些工作中主要靠两种机制实现：deadline 之后的姿态/静止奖励（Goalkeeper 的 r_post、Chen 的 TTH<0 恢复阶段、ABS/Risky 的 stand-still），以及多目标 episode（Ma 和 Liu 每个 episode 6 个目标，HITTER 的 base 奖励只在击球前有效）迫使 policy 在下一个目标出现时能迅速变向。
- 观测设计可以照搬：time-to-go 截断到 [−2, 2] s 并允许为负，表示 deadline 之后的保持或恢复阶段；critic 加特权信息（下一个球的时间、剩余球数），避免多球 episode 的价值估计含糊。

### Gaps
- 没有找到专门研究人形"高速跑动中急停"（例如从 ≥2 m/s 在 0.5 s 内停住）的 RL 论文；也没有找到 Booster T1 的公开最大跑速或最大加减速数据。
- 没有找到人形"walk→run"课程与"time budget"课程结合的工作。
- SPRINT 的 6 m/s 来自单一预印本，未见第三方复现。

---

## Q5. Deadline 任务的设计选择：奖励放在 deadline、稠密进度还是提前到达并保持；时间预算与距离的联合采样（含不可行预算）；可行性估计；评测

### Takeaway
三种奖励各有代价。纯 deadline 奖励给 policy 最大自由度，效果最好（Rudin Table I），但稀疏、训练不稳，窗口太短会学出"最后一刻扑过去"。稠密进度奖励好学，但会逼出 bang-bang 式的激进动作（Rudin 的 Pc），除非限速（Extreme Parkour 的 min(·, v_cmd)）。"提前到达并保持"（ABS 的 r_agile 到点即满分，加 stand 项）最贴近击球前就位。时间预算和距离都应联合采样，并让课程自己学出可行边界（Rapid 的结论）。不可行的预算可以少量出现，但奖励应该是"尽量靠近且不摔"，并且不计入升级统计。

### Cited Findings
- **末端奖励 vs 连续奖励**：Rudin 2022 中，末端窗口奖励（Pf）在所有地形上都优于连续位置奖励（Pc）和速度跟踪（V）；Pc 接近 bang-bang、动作过激，没有上真机。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)
- **多窗口组合**：ABS 同时用 soft 窗口（σ = 2 m，最后 2 s）、tight 窗口（σ = 0.5 m，最后 1 s）、到点后的 stand 项和 agile 速度项，权重分别为 60 / 60 / −10 / 10。 — [ABS](https://arxiv.org/abs/2401.17583)
- **线性末端奖励**：ANYmal Parkour 用 `1(t* < 1)·(1 − 0.5‖e‖)`（最后 1 s，线性衰减），配合 Don't wait 和 Move in direction。 — [ANYmal Parkour](https://arxiv.org/abs/2306.14874)
- **探索辅助项的生命周期**：Rudin 在 task reward 达到最大值的 50% 后去掉 r_bias；Risky 只在前 150 iterations 使用 Move-in-direction；Liu 在 S3 阶段退火去掉目标接近奖励。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)、[Risky Terrains](https://arxiv.org/abs/2311.10484)、[Liu et al.](https://arxiv.org/abs/2511.11218)
- **稠密但封顶**：Extreme Parkour 用 `min(⟨v, d̂⟩, v_cmd)`；PACE 的误差进入容差后奖励封顶，飞行末段关闭。 — [Extreme Parkour](https://arxiv.org/abs/2309.14341)、[PACE](https://arxiv.org/abs/2509.21690)
- **时间预算与距离的联合采样（已发表的取值）**：Rudin 为 T = 6 s、半径 1–5 m；ABS 为 T ~ U(7, 9) s、x ~ U(1.5, 7.5) m、y ~ U(−2, 2) m；Risky 为 [5, 7] s 配 [1.5, 4.9] m 等（见 Q1）。Ma 和 Liu 不直接采样 T，而是从物理仿真的球轨迹中得到 (击球点, 击球时间)，Liu 还过滤掉 traversal time < 0.8 s 的轨迹。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)、[ABS](https://arxiv.org/abs/2401.17583)、[Risky Terrains](https://arxiv.org/abs/2311.10484)、[Ma et al. 2025](https://arxiv.org/abs/2505.22974)、[Liu et al.](https://arxiv.org/abs/2511.11218)
- **时间预算作为"激进程度"旋钮**：Risky 延长 episode 来降低动作激进程度；Rudin 用剩余时间实现伪速度控制。 — [Risky Terrains](https://arxiv.org/abs/2311.10484)、[Rudin 2022](https://arxiv.org/abs/2209.12827)
- **不可行任务对学习的影响**：Rapid 的 Box 课程"frequently generate infeasible high-speed tasks that hinder learning"，Grid 课程能把采样限制在联合可行区域内。 — [Rapid Locomotion](https://arxiv.org/abs/2205.02824)
- **不可行预算下的期望行为（真机证据）**：Ma 等在 2 m / 0.4 s 的不可行条件下，机器人没够到，但没有出现过度的机身动作，原文称体现了"awareness of its current physical limitations"。 — [Ma et al. 2025](https://arxiv.org/abs/2505.22974)
- **评测**：Rudin 用"95% 成功率下的最高难度"；Rapid 用"command area vs 误差阈值"曲线；ABS 报告 success / collision / timeout 以及成功 episode 的峰值和平均速度；Ma 在固定时间下扫距离、在固定距离下扫时间；No More Marching 报告 time to target、footstep count、energy。 — [Rudin 2022](https://arxiv.org/abs/2209.12827)、[Rapid Locomotion](https://arxiv.org/abs/2205.02824)、[ABS](https://arxiv.org/abs/2401.17583)、[Ma et al. 2025](https://arxiv.org/abs/2505.22974)、[No More Marching](https://arxiv.org/abs/2508.14098)
- **基于时间的打分（Barkour）**：`R_agility = 1.0 − max(t_run − t_allotted, 0)·0.01 − penalties`，每个失败或跳过的障碍扣 0.1；`t_allotted = Σ d_obstacle / 目标平均速度`，目标速度取自小型犬新手组敏捷赛（约 1.7 m/s）。 — [Barkour](https://arxiv.org/abs/2305.14654)

### Inferences
**1）可行性估计（运动学推导，非文献结论）**
- 静止出发、静止到达，加减速度上限 a，速度上限 v，有效距离 `d_eff = max(d − r_tol, 0)`（本项目 r_tol = 0.3 m）：
  - 若 `d_eff ≥ v²/a`：`t_min = d_eff/v + v/a`（梯形速度曲线）；
  - 否则：`t_min = 2·√(d_eff/a)`（三角形速度曲线）；
  - 再加反应/转身延迟 t_react。
- 示例（**参数是假设值，不是 T1 的实测**）：v = 2.5 m/s，a = 3 m/s²，t_react = 0。d = 0.5 m → 0.52 s；d = 1.5 m → 1.26 s；d = 3.5 m → 2.11 s。反过来，T = 1 s 时最远约 1.05 m，T = 2 s 时最远约 3.2 m。按这组假设，"0.5–2 s 预算 + 0–3.5 m 距离"的组合里有相当一部分是不可行的，必须联合采样，不能独立采样。
- v 和 a 应该从当前 policy 实测：给远目标和短预算，记录 base 的峰值速度和峰值加减速。Rapid 的经验是不必精确建模可行边界，让 grid 课程自己学出来。

**2）建议的采样方案**
- 在 (d, T) 或 (d, ρ = T/t_min(d)) 上建 2D grid，按 WTW 的方式逐格统计成功率、单调解锁邻格；初始区域等于本项目目前已掌握的范围（距离 0–3.5 m，预算 1.2–2.4 s）。
- 每格的成功判据可以沿用"球下落时 0.3 m 内"，再加速度上限或位置保持，以真正练出急停。
- 不可行格子（ρ < 1）只在边界附近以小比例出现（比如 ≤ 5–10%，数值未验证）。它们的奖励应该是分级的距离奖励（例如 Rudin 的 `1/(1 + d²)`）加稳定性，而不是二值成功；它们不参与升级统计。这样 policy 学到的是"够不着时尽量靠近、不摔倒"，即 Ma 观察到的行为。

**3）奖励结构**
- 保留步法的稠密"区域到达"奖励（PACE、Liu 的 `exp(−4·max(d − 0.3, 0))`），再叠加 deadline 窗口内的位置项与低速项（T_r 按预算比例取值，例如预算的 20–30%，未验证）。
- 加 deadline 之后的保持/恢复奖励（参照 Goalkeeper 的 r_post、Chen 的 TTH<0 阶段）。
- 早期加 stall 或 Don't-wait 惩罚和方向 bias，等 task reward 达到一定水平后去掉（Rudin 的 50%、Risky 的 150 iterations）。

**4）评测**
- 主图：(d, T) 网格上的成功率热图。
- 衍生指标：每个距离的 T₅₀(d) 和 T₈₀(d)（成功率达 50% / 80% 所需的最短预算），以及与 t_min(d) 的比值。
- 稳定性指标：deadline 时刻的 base 速度、deadline 后 0.3–0.5 s 内的摔倒率，用于检查"冲过去"和"扑过去"。
- 回归检查：在原来 5 级考卷上的成功率，确认没有遗忘。

### Gaps
- 没有找到在训练中显式按"可行性比 ρ = T/t_min"采样，或专门研究不可行预算比例的论文。
- 没有找到"末端稀疏 vs 稠密进度 vs 提前到达并保持"在亚秒级预算上的对照实验；上述比较来自 5–10 s 预算的四足工作。
- Booster T1 的最大速度和加减速能力没有公开数据，可行性边界只能在本项目里实测。
