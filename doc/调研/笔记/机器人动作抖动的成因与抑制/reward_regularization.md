# 用奖励项、正则化与约束抑制腿式/人形机器人 RL 策略的抖动

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../机器人动作抖动的成因与抑制.md)。旧 5 ms 参数不代表当前 1 ms 配置；带宽计算、翻转率和局部雅可比不能单独排除闭环或数值因素。

> 调研时间：2026-11-04（CST）。代码引用尽量钉在具体版本：Isaac Lab 用 `v2.3.2` 标签；mjlab 用 main 分支 commit `dcdf6ce`（2026-11-01）；其余仓库用默认分支在 2026-11-04 的状态。所有代码数值都是直接从源文件读出的；论文数值来自 arXiv 原文（PDF 用 mutool 抽取文本，或读 arXiv HTML 版）。
> 记号：`a_t` 为策略输出（未乘 action_scale），`s` 为 action_scale，`q*` 为 PD 目标角 = `q_default + s·a`，`Δt` 为控制周期。**下文所有框架（legged_gym、unitree_rl_gym、Humanoid-Gym、Booster Gym、HumanoidVerse、Isaac Lab、mjlab）都在内部把权重再乘以控制周期 dt**，所以在同为 50 Hz 时权重可以直接比较。

## 问题 1：action rate / 二阶差分 / 关节加速度 / 关节速度 / 力矩 / 力矩变化率 / 功率惩罚：公式、典型权重、哪些对抖动最关键

### Takeaway
所有主流框架都把 **action_rate**（相邻两步动作差的平方和）当作抑制控制频率级抖动的主力项，再配上很小的 joint_acc（1e-7 量级）和 torque（1e-5 量级）惩罚。各框架的 action_rate 权重差了两个数量级以上：换算成"每 rad² 的目标角变化"后约在 0.02 到 1.0 之间。其中最强的正是 Booster Gym 的 T1：权重 −1.0，action_scale 为 1，但它只控制 12 个腿关节。量化证据方面，LCP 论文显示"平滑奖励"能把动作 jitter 降低约 86%，代价是任务回报下降约 8%；平滑约束过强（λ=0.01）时动作会迟缓，回报降到原来的 56%。没有找到能说明"哪一项最关键"的逐项消融。

### Cited Findings

#### A. 公式（代码原文）
- **legged_gym**：`action_rate = Σ(a_{t-1} − a_t)²`，`dof_acc = Σ((q̇_{t-1} − q̇_t)/dt)²`，`torques = Στ²`，`dof_vel = Σq̇²`，`dof_pos_limits` 只对超出软限位的部分做线性惩罚，`torque_limits` 只惩罚超出 `soft_torque_limit·τ_lim` 的部分。`_prepare_reward_function` 里执行 `self.reward_scales[key] *= self.dt`。`only_positive_rewards = True` 会把每步的负总奖励截断为 0 —— [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)、[legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)
- **Isaac Lab**：`action_rate_l2 = Σ(action − prev_action)²`，作用在 action manager 的原始动作上（乘 scale 之前）。`joint_acc_l2` 和 `joint_torques_l2` 都是 L2²。`joint_deviation_l1 = Σ|q − q_default|`。RewardManager 计算 `value = func(...) * weight * dt` —— [isaaclab/envs/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/mdp/rewards.py)、[reward_manager.py L150](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/managers/reward_manager.py)
- **Isaac Lab Spot（不同写法）**：`action_smoothness_penalty = ‖a_t − a_{t−1}‖₂`，是 **L2 范数而不是平方**，权重 −1.0。`joint_acceleration_penalty`、`joint_velocity_penalty`、`joint_torques_penalty` 的权重分别是 −1e-4（只作用于髋关节 `.*_h[xy]`）、−1e-2（髋）、−5e-4 —— [spot/flat_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/flat_env_cfg.py)、[spot/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/mdp/rewards.py)
- **Humanoid-Gym（一阶 + 二阶差分 + L1 合在一项里）**：`action_smoothness = Σ(a_{t-1} − a_t)² + Σ(a_t + a_{t-2} − 2a_{t-1})² + 0.05·Σ|a_t|`，权重 −0.002。docstring 写的是 "important for achieving fluid motion and reducing mechanical stress"；`dof_acc` 的 docstring 写的是 "important for ensuring smooth and stable motion" —— [humanoid_env.py](https://github.com/roboterax/humanoid-gym/blob/main/humanoid/envs/custom/humanoid_env.py)、[humanoid_config.py](https://github.com/roboterax/humanoid-gym/blob/main/humanoid/envs/custom/humanoid_config.py)
- **Walk These Ways（作用在 PD 目标角上，单位是 rad）**：`action_smoothness_1 = Σ(q*_t − q*_{t−1})²`，`action_smoothness_2 = Σ(q*_t − 2q*_{t−1} + q*_{t−2})²`，前一两步不算。两项权重都是 −0.1，`dof_vel` 为 −1e-4 —— [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)、[scripts/train.py L118-120](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)
- **Booster Gym（T1）**：`action_rate = Σ(Δa)²`；`torque_tiredness = Σ clip((τ/τ_lim)², max=1)`；`power = Σ clip(τ·q̇, min=0)`，只惩罚正的机械功率；`root_acc = Σ((v_root,{t-1} − v_root,t)/dt)²`，包含线速度和角速度；`dof_acc` 同 legged_gym —— [envs/t1.py](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/t1.py)
- **unitree_rl_lab（Isaac Lab 版 G1）**：`energy = Σ|q̇|·|τ|`，权重 −2e-5 —— [locomotion/mdp/rewards.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/rewards.py)
- **Hwangbo et al. 2019（ANYmal，Science Robotics）**：平滑项惩罚的是**力矩变化率**，`k_c·c_s·‖τ_{t−1} − τ_t‖²`，`c_s = 0.5Δt`。同时有 torque cost `c_τ = 0.005Δt`、joint speed `c_js = 0.03Δt`、foot clearance `0.1Δt`、foot slip `2.0Δt`、orientation `0.4Δt`。摔倒恢复任务里改为 `c_τ = 0.0005Δt`、`c_js = 0.2Δt`、`c_s = 0.0025Δt`。作者对平滑项的解释是：策略输入只有 t、t−0.01、t−0.02 三帧历史，"might not effectively capture the dynamics at high frequency (>100 Hz). This issue is partially mitigated by introducing a smoothness cost term, which penalizes abrupt changes in the output of the policy" —— [arXiv 1901.08652, Supplementary S3/S4 与 Methods](https://arxiv.org/abs/1901.08652)
- **Solo12（Aractingi et al. 2023）**：`r_smooth = c_a1‖q*_t − q*_{t−1}‖² + c_a2‖q*_t − 2q*_{t−1} + q*_{t−2}‖²`，原文的动机是 "To generate joint trajectories without vibrations and jitter"。权重 `c_a1 = 2.5`、`c_a2 = 1.5`；另有功率损耗 `c_E = 2.0`（铜损加摩擦模型）、关节姿态 `c_q = 0.5`。策略 100 Hz，仿真 1 kHz —— [arXiv 2309.16683, Table 3](https://arxiv.org/abs/2309.16683)
- **van Marum et al. 2024（Digit，"Revisiting Reward Design…"）**：所有项都写成有界的 exp 形式。action difference `exp(−0.02·Σ|a_t − a_{t−1}|)` 权重 0.02；torque `exp(−0.02·mean|τ|/τ_max)` 权重 0.02；base acceleration `exp(−0.01·Σ|b̈|)` 权重 0.1 —— [arXiv 2404.19173, Table I](https://arxiv.org/abs/2404.19173)

#### B. 典型权重对照表（全部是 50 Hz 控制，另有注明的除外；权重都会再乘 dt）

| 框架 / 任务 | action_scale s | action_rate | 二阶差分 | joint_acc | joint_vel | torque | 功率/能量/其他 | 来源 |
|---|---|---|---|---|---|---|---|---|
| legged_gym 基类（ANYmal） | 0.5 | −0.01 | — | −2.5e-7 | 0 | −1e-5 | — | [cfg](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py) |
| Isaac Lab 速度任务基类 | 0.5 | −0.01 | — | −2.5e-7 | — | −1e-5 | flat_orientation 0, dof_pos_limits 0 | [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py) |
| Isaac Lab H1 rough | 0.5 | −0.005 | — | −1.25e-7 | — | 0 | flat_orientation −1；joint_deviation 髋 yaw/roll −0.2、手臂 −0.2、躯干 −0.1；踝限位 −1；feet_slide −0.25 | [h1/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/h1/rough_env_cfg.py) |
| Isaac Lab G1 rough | 0.5 | −0.005 | — | −1.25e-7（仅髋膝） | — | −1.5e-7（仅髋膝） | flat_orientation −1；joint_deviation 髋 −0.1、手臂 −0.1、手指 −0.05、躯干 −0.1；feet_slide −0.1 | [g1/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py) |
| Isaac Lab G1 flat | 0.5 | −0.005 | — | −1.0e-7 | — | −2.0e-6 | lin_vel_z −0.2；feet_air_time 0.75 | [g1/flat_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/flat_env_cfg.py) |
| Isaac Lab Digit | 未核实 | −0.008 | — | −2e-7 | — | −1e-6 | stand_still −0.4（见问题 2）；flat_orientation −2.5 | [digit/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/digit/rough_env_cfg.py) |
| Isaac Lab Spot | 未核实 | −1.0（L2 范数，**不平方**） | — | −1e-4（髋） | −1e-2（髋） | −5e-4 | joint_pos −0.7，站立时 ×5；air_time_variance −1；foot_slip −0.5 | [spot/flat_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/flat_env_cfg.py) |
| unitree_rl_gym G1（12 自由度） | 0.25 | −0.01 | — | −2.5e-7 | −1e-3 | −1e-5（继承基类） | dof_pos_limits −5；hip_pos −1；contact_no_vel −0.2；alive 0.15 | [g1_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_config.py) |
| unitree_rl_gym H1 | 0.25 | −0.01 | — | −2.5e-7 | 0 | 0 | 同上 | [h1_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/h1/h1_config.py) |
| unitree_rl_lab G1-29dof | 0.25 | **−0.05** | — | −2.5e-7 | −1e-3 | — | energy −2e-5；joint_deviation 髋 roll/yaw −1、腰 −1、手臂 −0.1；flat_orientation −5；base_height −10 | [velocity_env_cfg.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py) |
| Humanoid-Gym XBot-L（**100 Hz**） | 0.25 | −0.002 × [一阶² + 二阶² + 0.05·L1] | 含在左边一项里 | −1e-7 | −5e-4 | −1e-5 | base_acc +0.2（exp 奖励） | [humanoid_config.py](https://github.com/roboterax/humanoid-gym/blob/main/humanoid/envs/custom/humanoid_config.py) |
| **Booster Gym T1**（12 个腿关节） | **1.0** | **−1.0** | — | −1e-7 | −1e-4 | −2e-4 | torque_tiredness −1e-2；power −2e-3；root_acc −1e-4；ang_vel_xy −0.2；orientation −5；feet_slip −0.1 | [envs/T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml) |
| mjlab G1 velocity（0.005 s × 4 = 50 Hz） | 逐关节 `G1_ACTION_SCALE`（数值未核实） | −0.1 | — | — | — | — | body_ang_vel −0.05；angular_momentum −0.02；variable_posture +1.0；soft_landing −1e-5；self_collisions −1 | [velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)、[g1/env_cfgs.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/g1/env_cfgs.py) |
| HumanoidVerse G1-23dof 步行 | 未核实 | −0.01 | — | −3.5e-8 | — | −1e-5 | upperbody_joint_angle_freeze −0.2；limits_dof_pos −10 | [reward_g1_23dof_locomotion.yaml](https://github.com/LeCAR-Lab/HumanoidVerse/blob/master/humanoidverse/config/rewards/loco/reward_g1_23dof_locomotion.yaml) |
| ASAP 动作跟踪（准备上真机） | 未核实 | **−0.5**，注释为 "need to be tuned up to -0.5 for real robot" | — | — | limits_dof_vel −5 | −1e-6 | — | [reward_motion_tracking_dm_2real.yaml](https://github.com/LeCAR-Lab/ASAP/blob/main/humanoidverse/config/rewards/motion_tracking/reward_motion_tracking_dm_2real.yaml) |
| booster_train T1 动作跟踪（BeyondMimic 式） | 未核实 | −0.1 | — | — | — | — | joint_limit −10 | [tracking_env_cfg.py](https://github.com/BoosterRobotics/booster_train/blob/main/source/booster_train/booster_train/tasks/manager_based/beyond_mimic/robots/t1/motion_tracking/tracking_env_cfg.py) |
| Walk These Ways（Go1） | 0.25 | −0.1（作用在 q* 上） | −0.1（作用在 q* 上） | — | −1e-4 | — | — | [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py) |
| WoCoCo（不同量纲） | — | −250 | — | −5e-6 | −0.003 | −0.5·Σ(τ/τ_lim)² | torque overlimit −500 | [arXiv 2406.06005, Table 2](https://arxiv.org/abs/2406.06005) |

- Booster Gym 的论文和代码有出入：论文 Table II 写 survival 0.025、power −2×10⁻⁴，代码 `T1.yaml` 写 survival 0.25、power −2e-3；其余项一致（action rate −1.0、torque −2e-4、torque tiredness −1e-2、dof_acc −1e-7 等）。论文没有解释为什么选这些正则项，也没有提到 jitter —— [arXiv 2506.15132](https://arxiv.org/abs/2506.15132)；对照 [T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml)
- Booster Gym 的 T1 只输出 12 维动作（`num_actions: 12`，腿部），`dof_targets = default_dof_pos + action_scale * actions`，action_scale 为 1.0；仿真 dt 0.002 s，decimation 10，控制 50 Hz；PD 增益 Hip/Knee 200/5、Ankle 50/1 —— [T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml)、[t1.py L439-446](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/t1.py)
- Kim et al. 2024（T-RO）在约束框架下只保留 3 个奖励项：tracking（k_c = 10）、torque（k̂_τ 在 0.001 到 0.03 之间，按机器人调）、action smoothness（k_s = 0.06）—— [arXiv 2308.12517, Table III](https://arxiv.org/abs/2308.12517)

#### C. 量化效果
- **LCP 论文 Table I(a)**（仿真消融，IsaacGym，1000 个环境 × 500 步；具体是哪台人形在抓取内容里没有写明；mean±std）：
  - 无平滑：Action Jitter 42.19±4.72，DoF Pos Jitter 0.41，Energy 42.68，Task Return 28.87
  - Smoothness Reward：5.74±0.08 / 0.19 / 25.92 / 26.56
  - Low-pass Filter：7.86±3.00 / 0.23 / 32.83 / 24.98
  - LCP（λ_gp = 0.002）：3.21±0.11 / 0.17 / 24.57 / 26.03

  jitter 定义为对应量的**三阶导数**，单位 rad/s³。由此可算出：平滑奖励把 action jitter 降了约 86%，能耗降了约 39%，任务回报下降约 8% —— [arXiv 2410.11825](https://arxiv.org/abs/2410.11825)
- 同一论文的 λ_gp 扫描说明正则过强会让动作迟缓：λ = 0.01 时 Action Jitter 只有 0.17，DoF 速度 2.75（λ=0 时为 12.92），但 Task Return 降到 16.11（λ=0 时为 28.87），论文称之为 "overly smooth and sluggish"；λ = 0.005 时回报 23.92 —— [arXiv 2410.11825, Table I(b)](https://arxiv.org/abs/2410.11825)
- LCP 论文对平滑奖励的评价："smoothness rewards require careful tuning of weights to balance smooth behavior with task completion"；对低通滤波的评价："low-pass filters often dampen or limit exploration"。论文没有写出平滑奖励基线到底包含哪些项、权重多少 —— [arXiv 2410.11825](https://arxiv.org/abs/2410.11825)
- **HoST（RSS 2025，G1 起身）**：用 L2C2 平滑正则 `L = λ_π·D(π(s_t), π(s̄_t)) + λ_V·Σ D(V(s_t), V(s̄_t))`，其中 s̄ 是 s_t 与 s_{t+1} 之间的随机插值，λ_π = 1、λ_V = 0.1。真机 Table IV 中，去掉 L2C2 时总成功率 11/20、平滑度指标 E_smth = 6.54；完整方法 20/20、E_smth = 4.01。论文原文是 "smooth regularization of L2C2 is important to avoid oscillation and improve stability" —— [arXiv 2502.08378](https://arxiv.org/abs/2502.08378)
- **WoCoCo**：第三阶段把正则奖励权重每 2000 次迭代提高 20%，直到翻倍。附录 K 说去掉这一阶段后真机行为 "jerky"，在悬崖攀爬任务里机器人常从边缘踩空 —— [arXiv 2406.06005](https://arxiv.org/abs/2406.06005)
- Isaac Lab issue #1078：用 skrl 训练的机械臂在 play 时抖得很厉害，原因是 play 脚本从高斯分布**采样**动作，而不是取均值；维护者 Mayankm96 回复 "we should always do 'inference' with the mean of the distribution"。这种抖动不是奖励设计造成的 —— [IsaacLab #1078](https://github.com/isaac-sim/IsaacLab/issues/1078)
- unitree_rl_gym issue #89（2026-03）：官方预训练的 G1 策略上真机后躯干/腰部抖动并伴有 "rattling sound"；用户用同一代码库自己训练的策略没有这个问题。帖子里没有找到根因 —— [unitree_rl_gym #89](https://github.com/unitreerobotics/unitree_rl_gym/issues/89)

#### D. 作者对"哪项最重要"的说法
- Hwangbo 2019 明确把平滑项（力矩变化率）用来弥补高频动态信息不足（见 A）—— [arXiv 1901.08652](https://arxiv.org/abs/1901.08652)
- Solo12 论文明确用一阶和二阶差分惩罚来防 "vibrations and jitter" —— [arXiv 2309.16683](https://arxiv.org/abs/2309.16683)
- ASAP 的上真机配置把 action_rate 设为 −0.5，注释为 "need to be tuned up to -0.5 for real robot"。同仓库 delta_a 配置的同一项是 −0.001，注释里保留了旧值 −0.01。可见作者把 action_rate 当作上真机前最需要加强的一项 —— [ASAP dm_2real.yaml](https://github.com/LeCAR-Lab/ASAP/blob/main/humanoidverse/config/rewards/motion_tracking/reward_motion_tracking_dm_2real.yaml)、[ASAP delta_a 配置](https://github.com/LeCAR-Lab/ASAP/blob/main/humanoidverse/config/rewards/motion_tracking/delta_a/reward_motion_tracking_use_deltaA_to_train_2real.yaml)
- Isaac Lab issue #458 中有用户（KyleM73）建议 "turn down the weight of l2 acceleration, it should never be that large"，背景是机器人学会了原地站着不动 —— [IsaacLab #458](https://github.com/isaac-sim/IsaacLab/issues/458)

### Inferences
- **单位换算**（推断）：action_rate 作用在 `a` 上，`q*` 的变化量是 `s·Δa`，所以"每 rad² 目标角变化"的等效权重是 `w/s²`。按此换算：Isaac Lab H1/G1 为 0.005/0.25 = 0.02，legged_gym 基类为 0.04，unitree_rl_gym G1 为 0.16，unitree_rl_lab G1 为 0.05/0.0625 = 0.8，Booster Gym T1 为 1.0。我们项目的 −0.05 要除以自己的 s² 才能放进这个序列；s 的值不在本次调研范围内，需要自查。
- **action_rate 天然更重地惩罚高频**（数学推断）：对幅值 A、频率 f 的正弦动作，一阶差分的幅值是 `2A·sin(πfΔt)`。50 Hz 控制下，25 Hz 抖动（奈奎斯特频率）的惩罚约 4A²，1 Hz 摆动约 0.0158A²，相差约 250 倍。二阶差分（以及 joint_acc，它是速度的一阶差分）的幅值是 `4A·sin²(πfΔt)`，两者之比约 6.4×10⁴ 倍。所以二阶差分项几乎不碰任务动作，却能精准打击控制频率级的抖动，而我们目前没有这一项。Humanoid-Gym、Solo12、Walk These Ways 都同时用一阶和二阶差分。
- **平方惩罚对小幅颤动无力**（推断）：L2² 项的梯度随幅值趋零，所以站立时的毫弧度级颤动几乎不受惩罚。Spot 用的是不平方的 L2 范数，van Marum 用 `exp(−0.02Σ|Δa|)`，legged_gym 的 stand_still 和 Isaac Lab 的 joint_deviation 用的是 L1，这些写法在零点附近仍有非零梯度，更适合压制站立颤动。
- Booster Gym 的手臂不由策略控制，所以它的正则项没有处理"手臂乱甩"。处理手臂可参考 Isaac Lab H1/G1 的 `joint_deviation_arms`（−0.1 到 −0.2，L1），或 mjlab 按速度分档的姿态 std（手臂步行时 0.1 到 0.15 rad）。持拍的右臂到击球阶段必须放开，左臂和躯干可以一直约束。
- 多个框架都是 action_rate 加很小的 joint_acc（1e-7 量级，因为 rad/s² 数值很大），力矩项常常设为 0 或 1e-7 量级（如 Isaac Lab H1 为 0）。这说明社区普遍把 action_rate 当主力项、joint_acc 当辅助项。

### Gaps
- 没有找到人形机器人上逐项消融（action_rate、joint_acc、torque、power 分别去掉）对 jitter 指标影响的公开数据；LCP 的"平滑奖励"基线没有公开具体项和权重。
- mjlab 的 `G1_ACTION_SCALE` 具体数值、Spot/Digit/HumanoidVerse/ASAP 的 action_scale 没有逐一核实，所以表中这些行无法换算到 rad 单位。
- 没有找到 Booster 官方解释 action_rate 为什么取 −1.0，以及 T1 加入手臂控制后该如何调整。

## 问题 2：站立（零指令）时的处理：只在零指令时生效的项、"不许踏步"的项、已报告的原地踏步/摇晃问题及修复

### Takeaway
抑制站立抖动和原地踏步的做法分三类：（1）把"站立"做成训练中明确存在的模式：一定比例的环境指令为零，步态时钟也同时归零；（2）把所有鼓励迈步的奖励按 `‖cmd‖ > 阈值` 门控；（3）只在站立时启用更严的姿态约束或"脚贴地"奖励。unitree_rl_gym 的 G1/H1 步态时钟一直在走，接触奖励也不看指令，所以零指令时仍在奖励踏步。issue #73（H1 站立时摇晃）至今没有官方修复；它的后继仓库 unitree_rl_lab 已经给步态奖励加了指令门控。

### Cited Findings
- **legged_gym**：重采样指令时 `commands[:, :2] *= (‖cmd_xy‖ > 0.2)`，所以小于 0.2 m/s 的平移指令被置零，相当于有一部分环境在练站立。`feet_air_time` 乘了 `(‖cmd_xy‖ > 0.1)`，注释写 "no reward for zero command"。`stand_still = Σ|q − q_default| × (‖cmd_xy‖ < 0.1)`，即只在零指令时生效的 L1 姿态惩罚，但默认权重是 0 —— [legged_robot.py L351, L882-902](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)、[legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)
- **Isaac Lab**：速度指令 `rel_standing_envs = 0.02`，即 2% 的环境指令为零。`feet_air_time` 和 `feet_air_time_positive_biped` 都乘了 `(‖cmd_xy‖ > 0.1)`。另有 `stand_still_joint_deviation_l1(command_threshold=0.06)`，等于 `joint_deviation_l1 × (‖cmd_xy‖ < 0.06)`，v2.3.2 里只有 Digit 用它（腿部关节，权重 −0.4）。H1/G1 不用它，而是用一直生效的 `joint_deviation_l1`（髋、手臂、躯干）—— [velocity_env_cfg.py L97](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)、[velocity/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py)、[digit/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/digit/rough_env_cfg.py)
- **Isaac Lab Spot（最完整的"站立模式"写法）**：
  - `joint_position_penalty = ‖q − q_default‖₂`。当指令为 0 且机身水平速度 < 0.5 m/s 时乘 `stand_still_scale = 5.0`，基础权重 −0.7。
  - `air_time_reward` 在走路时奖励腾空/着地时间达到 mode_time（0.3 s）。**站立时切换成** `clip(t_contact − t_air, −0.3, 0.3)`，按脚求和，等于奖励"四脚一直着地"，直接针对点脚和踏步。权重 5.0。
  - `GaitReward`（对角步态同步）用 `velocity_threshold 0.5` 门控。
  - 来源：[spot/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/mdp/rewards.py)、[spot/flat_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/flat_env_cfg.py)
- **mjlab**：
  - `variable_posture` 奖励为 `exp(−mean(err²/std²))`，按指令速度分三档 std。G1 站立档（总指令速度 < 0.05）**所有关节 std = 0.05 rad**；步行档较宽，如 knee 0.35、hip_pitch 0.3、ankle_roll 0.1、waist_roll 0.08、手臂 0.1 到 0.15；跑步档（≥ 1.5）再放宽 1.5 到 2 倍。权重 +1.0。
  - foot_clearance、foot_swing_height、foot_slip、soft_landing 都按 `command_threshold = 0.05` 门控；`rel_standing_envs = 0.1`。
  - 来源：[velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)、[g1/env_cfgs.py L107-145](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/g1/env_cfgs.py)、[mdp/rewards.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/mdp/rewards.py)
- **Booster Gym（T1）**：
  - `still_proportion: 0.1`：重采样时 10% 的环境指令全置零，**同时 `gait_frequency = 0`**。
  - 观测里的步态时钟 `cos/sin(2π·gait_process)` 乘了 `(gait_frequency > 1e-8)`，站立时为 0。
  - `feet_swing` 奖励（+3.0，在摆动相窗口内脚离地才给）也乘了同一条件，所以站立时不奖励抬脚。
  - 论文说步态周期 "set to zero" 用于站立，使策略能在站和走之间切换。
  - 来源：[T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml)、[t1.py L378-383, L585-586, L728-729](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/t1.py)、[arXiv 2506.15132](https://arxiv.org/abs/2506.15132)
- **unitree_rl_gym G1/H1（问题的来源）**：
  - 步态相位 `phase = (t mod 0.8)/0.8`，与指令无关。
  - `contact` 奖励（+0.18）要求脚接触与相位一致（phase < 0.55 为支撑相）。
  - `feet_swing_height`（−20）惩罚摆动脚高度偏离 0.08 m。
  - 这些都不看指令，相位也作为 sin/cos 观测输入。
  - 来源：[g1_env.py L58-104](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_env.py)、[g1_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_config.py)
- **unitree_rl_gym issue #73**（2025-09-03，至今 open）：标题"H1身体在一定幅度的摇晃而不是稳定的站立"。提问者说 "我尝试修改了stand still，以及修改了很多方式，都不能解决……在训练G1的时候依旧如此"。3 条回复里没有技术修复，其中一条（2025-12-04）说 "没用他们这个开源方案，我自己找了点开源的算法然后重构了个，效果很好能部署" —— [unitree_rl_gym #73](https://github.com/unitreerobotics/unitree_rl_gym/issues/73)
- **unitree_rl_gym issue #100**（2026-10-12）：官方 G1 `motion.pt` 在零指令下 MuJoCo 中以 44 cm/s、PhysX 中以 11 cm/s 漂走。提问者认为 "legged_gym zeroes planar commands under 0.2 m/s during training, so a policy that never practised standing still is plausible"，也怀疑观测不一致。注意：小于 0.2 的指令被置零意味着训练里**有**零指令样本，但步态奖励仍在奖励迈步，见下方推断 —— [unitree_rl_gym #100](https://github.com/unitreerobotics/unitree_rl_gym/issues/100)
- **unitree_rl_lab（Unitree 的 Isaac Lab 新仓库）已修正**：`feet_gait` 奖励在函数末尾 `reward *= cmd_norm > 0.1`；G1-29dof 配置 `rel_standing_envs = 0.02`，gait 权重 0.5、period 0.8、threshold 0.55 —— [locomotion/mdp/rewards.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/rewards.py)、[g1/29dof/velocity_env_cfg.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py)
- **Humanoid-Gym**：`_get_gait_phase` 由时钟决定支撑掩码，`|sin| < 0.1` 时双支撑。`feet_contact_number` 奖励（+1.2）在接触与掩码一致时给 1，否则 −0.3，不看指令。只有 `low_speed` 按 `|cmd_x| > 0.1` 门控 —— [humanoid_env.py](https://github.com/roboterax/humanoid-gym/blob/main/humanoid/envs/custom/humanoid_env.py)
- **van Marum et al. 2024（Digit）**：站立模式下 feet-contact 项恒为 1，feet airtime 项"is a constant when standing"，另启用 feet position 项 `exp(−3·|p_feet − c_feet|)`。作者**有意不奖励双脚着地**，原文 "Intuitively, we might expect standing to involve rewarding double foot contact"，但这会惩罚抗扰动所需的恢复步。论文没有报告站立踏步问题 —— [arXiv 2404.19173](https://arxiv.org/abs/2404.19173)
- **CaT** 把 "stand still" 作为一条软"风格约束"，阈值记作 ε_still，但表中没有给出数值 —— [arXiv 2403.18765](https://arxiv.org/abs/2403.18765)

### Inferences
- unitree_rl_gym G1/H1 在零指令时摇晃或漂移，最直接的解释是**相位时钟和 contact/swing 奖励一直在要求迈步**，而零指令下的速度跟踪奖励只要求平均速度为零，于是"原地踏步加身体晃"是一个合理的最优解。这是推断，issue 里没有维护者确认。对照 Booster Gym 和 unitree_rl_lab 的修法（时钟归零或奖励门控）可以支持这一判断。
- 站立模式的三要素：①训练中有足够比例的零指令环境，比例从 Isaac Lab 的 2% 到 Booster/mjlab 的 10% 不等；②所有"迈步类"奖励（air time、swing、gait contact、clearance）按指令门控，带时钟的话时钟也归零；③站立时收紧姿态，如 mjlab 的 std 0.05，或 Spot 的 ×5，或换成 Spot 那种"四脚贴地"的 stance 奖励。
- 门控阈值要和指令采样匹配。legged_gym 把指令在 0.2 处截断，但 stand_still 用 0.1 门控；Isaac Lab 的 stand_still 阈值 0.06。若指令采样里有 0 到 0.1 的小速度，策略会在"要不要迈步"的边界附近来回切换，可能表现为点脚。这是推断。
- 羽毛球场景里"准备姿态"等价于站立模式，但需要随时启动。van Marum 的观点（奖励双脚着地会惩罚恢复步）提示：站立时惩罚**无目的的脚部运动**（脚速度、离地）比强制双脚接触更好。

### Gaps
- 没有找到 Isaac Lab H1/G1 官方配置在零指令下抖动或踏步的公开 issue，也没有找到 Booster Gym 仓库里的同类 issue。
- issue #73 没有给出视频或根因确认，上面关于相位时钟的解释是推断。

## 问题 3：用约束代替奖励惩罚：CaT、N-P3O/约束 PPO、Kim et al. 2024；约束是否让动作更平滑

### Takeaway
三条路线都已在四足真机上验证，平滑相关的量（action rate、关节加速度、命令的一阶和二阶导数）都可以写成约束。CaT 实现最简单：约束违反量换成随机终止概率，PPO 本身不用改。N-P3O 和 IPO 需要额外的 cost critic。但"约束比惩罚更平滑"的证据很薄：三篇论文都主要报告约束违反率和调参工作量的下降，**都没有给出与奖励惩罚基线对比的 jitter 或平滑度量化数据**。唯一相关的数字是 IPO 与 P3O 之间的平滑度对比（0.093 对 0.101）。

### Cited Findings
- **CaT（Chane-Sane et al. 2024，Constraints as Terminations）**：
  - 终止概率 `δ = max_i p_i^max · clip(c_i⁺ / c_i^max, 0, 1)`，`c_i⁺ = max(0, c_i)`；`c_i^max` 是批内最大违反量的指数滑动平均，衰减率 τ^c 没有给数值。
  - 硬约束（机身或膝盖碰撞、足端接触力）`p^max = 1.0`。软约束的 `p^max` "increases from 0.05 to 0.25 throughout the course of training"，即对约束强度做了课程。
  - 软约束及其限值（Table I/VI）：torque 3 Nm（正文写 "33Nm"，与表不一致）、joint velocity 16 rad/s、joint acceleration 800 rad/s²、**action rate 80 rad/s**、foot contact force 50 N、base orientation 0.1 rad、hip angle 0.2 rad、foot air time 0.25 s、foot contacts 2、stand still。风格约束只在平地启用，用高度扫描的方差判断。
  - 奖励只剩速度跟踪：`exp(−‖v_xy^des − v_xy‖²/0.25) + ½·exp(−|ω_z^des − ω_z|²/0.25)`；另一变体把跟踪也写成约束，奖励恒为 1。
  - 策略 50 Hz，仿真步长 5 ms。
  - 来源：[arXiv 2403.18765](https://arxiv.org/abs/2403.18765)
- **CaT 的对比结果**：
  - 平地仿真 4 个种子：CaT 回报 682.9±5.8、力矩约束违反时间占比 0.5%±0.3%；N-P3O 为 593.2±49.5、8%±1%；只用硬约束和 ET-MDP 都完全学不会。
  - 真机跑酷：CaT（跟踪奖励）平均成功率 79.4%、违反 0.5%；CaT（跟踪约束）90.6%、1.7%；"风格约束一直开"只有 34.4%、3.7%。最后一组说明风格/平滑约束全程强加会损害任务表现。
  - **论文没有给出与奖励惩罚基线对比的平滑度、action rate 或能耗数据。**
  - 来源：[arXiv 2403.18765](https://arxiv.org/abs/2403.18765)
- **N-P3O（Lee et al. 2023，ETH/RSL）**：
  - 在 P3O（把约束违反作为罚项加进 PPO 目标）的基础上对 reward advantage 和 cost advantage 都做标准化，使 κ = 1 时两者等权，并"prevents the cost advantages from vanishing when cost violation is low"。
  - 约束中**直接包含平滑**："command smoothness"，即对关节命令的一阶、二阶导数设上限：q̇ 上限取关节速度上限的一半，q̈ 上限 = q̇/dt，ε = 0。其余约束有关节速度（仿真 6.0 rad/s）、力矩（真机腿 75 Nm）、髋关节位置、非足端接触。
  - 仿真 Table II：PPO 无约束时回报 24.96、违反 533.44 次/回合；N-P3O 回报 24.13、违反 0.49 次。P3O、PPO-Lagrangian、N-IPO、CRPO、FOCOPS 也在对比之列。
  - 作者选 N-P3O 的理由是要调的参数最少，并认为每个奖励系数的影响 "non-intuitive, often demanding numerous trial-and-errors"，独立的 cost critic 让这部分工作 "removed by design"。
  - 真机上与"把约束写成奖励罚项的 PPO"相比，两者都会违反速度和力矩约束；N-P3O 下台阶前会减速，PPO 会加速。**论文没有报告平滑度指标。**
  - 来源：[arXiv 2309.15430](https://arxiv.org/abs/2309.15430)
- **Kim et al. 2024，"Not Only Rewards But Also Constraints"（T-RO，Hwangbo 组）**：
  - 两类约束：概率型（指示函数，限制坏事件概率）和平均型（限制物理量均值）。
  - 共 11 条约束：关节位置/速度/力矩、身体接触、COM 坐标系、步态模式，阈值多为 0.025，步态 0.25；正交速度 0.35，对称性 0.1，以及接触速度、足端离地高度等。
  - 算法是修改版 IPO（对数障碍函数、TRPO 风格线搜索、自适应阈值、多头 cost value 网络）。
  - 只用 3 个奖励项，跨机器人只调一个力矩系数。奖励项数量对比：本文 3 个，其他工作 6 到 14 个，纯奖励基线 12 个。
  - IPO 与 P3O 对比（Table V）：平滑度 0.093 对 0.101（越小越好；这是动作平滑**奖励项的值**，不是直接测的 jitter），力矩 24.769 对 26.186。作者称 IPO "smaller motor vibration"。
  - 与纯奖励基线的跨机器人迁移只有定性描述：纯奖励控制器迁移到 Anymal C 后步态变差、关节角偏离标称位姿，没有 jitter 数字。
  - 来源：[arXiv 2308.12517](https://arxiv.org/abs/2308.12517)
- **策略层面的"约束"**（不是奖励，但常被拿来与平滑奖励对比）：
  - LCP 用梯度惩罚约束策略的 Lipschitz 常数，jitter 低于平滑奖励（3.21 对 5.74），任务回报相当（26.03 对 26.56）—— [arXiv 2410.11825](https://arxiv.org/abs/2410.11825)
  - HoST 用 L2C2 加动作幅度上限 β 抑制振荡，β 过小（Bound 0.25）时动作 "less natural due to restricted exploration" —— [arXiv 2502.08378](https://arxiv.org/abs/2502.08378)

### Inferences
- 在 Isaac Lab + RSL-RL 里，CaT 是代价最小的约束方案（推断）：只需在环境里计算 δ，并让 PPO 把下一步的折扣乘以 (1 − δ)，或等效地当作概率终止。不需要额外的 critic。CaT 的 action rate 80 rad/s 在 50 Hz 下相当于每步 1.6 rad，是很宽松的"硬上限"，说明 CaT 用约束来**截掉极端值**，日常的平滑仍靠奖励塑形和课程。
- 以现有证据，"约束比惩罚更平滑"不能当作结论。能确认的是：约束让违反率可控、调参更少、可解释性更好。对我们项目的意义主要在于避免惩罚权重太大、机器人学不会任务（CaT 只惩罚违反部分，且有 p_max 课程）。

### Gaps
- 没有找到在人形机器人上把平滑类约束（action rate、关节加速度）与等价的奖励惩罚做对照、并报告 jitter 或功率谱的工作。
- CaT 的 τ^c、ε_still 等参数没有数值。CaT 正文 33 Nm 与表中 3 Nm 的矛盾没有核实；表 III 标题写 "44 random training seeds"，可能是 4 的笔误。
- 本次没有核实 SoloParkour 等后续 CaT 应用的具体约束设置。

## 问题 4：正则项权重课程：Hwangbo 的 k_c 课程、逐步加大平滑惩罚、任务学会后再开启惩罚；避免"站着不动"陷阱的证据

### Takeaway
"惩罚太强会让机器人学会原地不动"在原始文献里有明确表述（Hwangbo 2019）。标准解法是给所有非目标类代价乘一个从小到大的课程因子：Hwangbo 用 k₀ = 0.3、k_d = 0.997，Solo12 从 0 线性增长到 1。Solo12 的消融显示不用课程时学得更慢、种子间方差更大、最终表现更低。人形方面的对应做法有：WoCoCo 最后阶段把正则权重提高一倍（不提高则真机动作 jerky）；HumanoidVerse/ASAP 代码里有按平均回合长度自适应缩放惩罚的课程，但发布的配置里默认关闭。Isaac Lab 自带 `modify_reward_weight`，可以在第 N 个环境步把权重切换到新值。

### Cited Findings
- **Hwangbo et al. 2019**：
  - 问题的表述："Low penalty on joint torque and velocity results in unnatural motions whereas high penalty on them results in a standing behavior. The main reason for the standing behavior is that such a behavior is already a good local minimum when there is high penalty associated with motion."
  - 课程定义：`k_{c,j+1} ← (k_{c,j})^{k_d}`，k_c 从 k₀ ∈ (0,1) 单调升向 1。除目标类代价外（速度跟踪；摔倒恢复任务里是姿态），**所有代价都乘 k_c**，扰动也乘 k_c。"This way, the robot first learns how to achieve the objective and then how to respect various constraints."
  - 取值 k₀ = 0.3、k_d = 0.997。"k0 should be chosen to prevent the initial tendency to stand still. It can be easily tuned by observing the first one hundred iterations"；k_d 选成训练结束时 k_c 约达到 1（或约 0.9）。
  - 作者强调只看代价之间的比例：终止代价固定为 1，其余代价围绕它调。
  - 来源：[arXiv 1901.08652, Methods "Policy training details"](https://arxiv.org/abs/1901.08652)
- **Solo12（Aractingi et al. 2023）**：
  - 观察："the agent may learn to neglect the positive reinforcement signal from following the command velocity and learn to stand still, since this optimizes several penalty terms"。
  - 做法：`r_total = r_vel − k_c·r_pen`，k_c 从 0 线性增长到 1。噪声/随机化另有一个课程因子 k_c,noise，增长得更慢；作者说两者解耦效果更好。
  - 消融（3 个种子）：不用奖励课程时 "slower learning, higher variance between runs and an asymptotically lower performance"；不用课程的实验"optimize penalties but do not get a good performance over the main velocity tracking reward"；只用跟踪奖励时跟踪最好，但 "doesn't respect any penalty terms"。
  - 来源：[arXiv 2309.16683](https://arxiv.org/abs/2309.16683)
- **HumanoidVerse / ASAP 的自适应惩罚课程**：
  - 机制：`reward_penalty_curriculum` 为真时，列入 `reward_penalty_reward_names` 的项（action_rate、dof_acc、torques、limits 等）都乘 `penalty_scale`。每次更新时，平均回合长度低于下限就 `scale *= (1 − degree)`，高于上限就 `scale *= (1 + degree)`，并裁剪到 [min, max]。
  - G1-23dof 步行配置：关闭；init 1.0、down 400、up 700、degree 1e-5。
  - ASAP dm_2real 动作跟踪配置：关闭；init 0.10、down 40、up 42、degree 3e-6；同文件对软关节位置/速度/力矩限位另有开着的课程（degree 2.5e-7）。
  - 来源：[legged_robot_base.py `_update_reward_penalty_curriculum`](https://github.com/LeCAR-Lab/HumanoidVerse/blob/master/humanoidverse/envs/legged_base_task/legged_robot_base.py)、[reward_g1_23dof_locomotion.yaml](https://github.com/LeCAR-Lab/HumanoidVerse/blob/master/humanoidverse/config/rewards/loco/reward_g1_23dof_locomotion.yaml)、[ASAP reward_motion_tracking_dm_2real.yaml](https://github.com/LeCAR-Lab/ASAP/blob/main/humanoidverse/config/rewards/motion_tracking/reward_motion_tracking_dm_2real.yaml)
- **WoCoCo（人形全身控制，2024）**：
  - 三阶段：①不加域随机化训练到收敛（好奇心奖励只在此阶段）；②加域随机化继续训练到收敛；③"increase the regularization reward weights by 20% every 2000 iterations until they double"，以诱导 "more conservative behaviors"。论文称沿用 Li et al. 的做法。
  - 消融：合并①②会学不好（跑酷跳跃进度低于 0.6，对照组高于 0.75）；去掉③真机动作 jerky。
  - 来源：[arXiv 2406.06005, Sec 3.2 / App. K](https://arxiv.org/abs/2406.06005)
- **Isaac Lab 内置的权重切换**：
  - `modify_reward_weight` 在 `env.common_step_counter > num_steps` 时把某项权重改成新值，是一次性跳变。
  - 官方 lift 任务：action_rate 和 joint_vel 从 −1e-4 在 10000 步后跳到 −1e-1。reach 任务：action_rate 从 −1e-4 在 4500 步后跳到 −0.005，joint_vel 跳到 −0.001。
  - 来源：[envs/mdp/curriculums.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/mdp/curriculums.py)、[lift_env_cfg.py L155-184](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/lift/lift_env_cfg.py)、[reach_env_cfg.py L155-179](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/reach_env_cfg.py)
- **CaT 的约束强度课程**：软约束 p_max 从 0.05 增至 0.25（见问题 3）—— [arXiv 2403.18765](https://arxiv.org/abs/2403.18765)
- **社区经验（Isaac Lab issue #458，Solo12 在平地上学成原地不动）**：
  - 维护者 Mayankm96："The robot may learn to stay still if the penalty for moving is too high compared to the reward for the task."
  - 用户 KyleM73："even for standard robots like Go1 ive seen it learn to stand still and it wasn't until iteration ~2000 that it started learning to walk"，并建议调低 L2 加速度权重、训练中录像。
  - 来源：[IsaacLab #458](https://github.com/isaac-sim/IsaacLab/issues/458)
- **仅从搜索摘要获知、未读原文核实的同类做法**：
  - CLOT（arXiv 2602.15060，2026）：惩罚、噪声、随机化按动作完成率阈值乘固定增长因子，惩罚范围 0.05 到 1.0 —— [arXiv 2602.15060](https://arxiv.org/abs/2602.15060)
  - OmniH2O：奖励课程从低惩罚过渡到高惩罚 —— [arXiv 2406.08858](https://arxiv.org/abs/2406.08858)
  - GeCCo（2025）：部分惩罚按课程等级缩放，足端速度屏障代价在达到某等级后才加入 —— [arXiv 2509.17582](https://arxiv.org/abs/2509.17582)
  - **以上三条都未核实。**

### Inferences
- **Hwangbo 课程的实际进度**（按公式计算）：k_c 在第 100、200、300、500、1000、1500、2000 次迭代分别约为 0.41、0.52、0.61、0.77、0.94、0.987、0.997。也就是说约 1000 次迭代后惩罚基本到位，适合几千次迭代的训练。迭代次数不同时要重新选 k_d：k_c(j) = k₀^(k_d^j)。
- **legged_gym 和 Booster Gym 的 `only_positive_rewards=True` 相当于隐式的惩罚课程**（推断）：任务奖励还小的时候，总奖励常为负并被截到 0，惩罚的梯度信号随之消失；任务学会、正奖励变大后，惩罚才完整生效。Isaac Lab 和 mjlab 的奖励管理器没有这个截断，所以在 Isaac Lab 里直接搬 legged_gym 的权重，早期惩罚会比原框架更强。
- 对逐步逼近式课程（站立 → 平稳行走 → 定时步法 → 击球），已验证可行的三种写法：①Hwangbo/Solo12 式按迭代平滑增长（需要知道总迭代数）；②HumanoidVerse 式按任务指标（回合长度，或换成到达率、命中率）自适应升降，这比固定时间表更能避免"站着不动"，因为任务一退化惩罚就自动减弱；③WoCoCo/Isaac Lab 式在阶段切换时跳变或按步加倍。新阶段开始时把平滑惩罚先降下来，待新技能出现后再升回，是这些做法的直接推广，但没有找到专门验证这一点的文献。
- 加强正则时，建议优先加那些对任务频段几乎无影响的项：二阶差分、joint_acc，以及只在站立时生效的姿态和接触项（见问题 1 的频率分析）。全局性的 joint_vel 和 torque 惩罚更容易把策略推向"不动"。

### Gaps
- 没有找到在人形机器人上直接比较"有课程 vs 无课程"的平滑正则、并报告 jitter 指标的论文。Solo12 的消融是四足，指标是奖励曲线而不是 jitter。
- HumanoidVerse/ASAP 发布的配置都关闭了惩罚课程，没有找到它们开启时的效果数据。
- CLOT、OmniH2O、GeCCo 的具体课程参数只看到搜索摘要，没有核实。
