# 仿真、执行器与控制回路导致的抖动（jitter / chattering）：成因、诊断与在执行器固定时的策略侧对策

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../机器人动作抖动的成因与抑制.md)。旧 5 ms 参数不代表当前 1 ms 配置；带宽计算、翻转率和局部雅可比不能单独排除闭环或数值因素。

> 调研范围：Isaac Lab / Isaac Sim (PhysX) 与 MuJoCo 中腿足/人形机器人的抖动。资料截至 2026-11-05。
> 标记约定：**[已核实]** = 本人直接读到原文或源码；**[未核实]** = 来自搜索摘要或记忆，未读到原文；**[推导]** = 本人按公式推算，非文献结论。
> 版本说明：Isaac Lab 源码数值以服务器上安装的 Isaac Lab 2.3.2 为准（`.venv/.../site-packages/isaaclab/source/...`），与 GitHub main 分支核对过一致；Isaac Lab `develop` 文档描述的是 3.x，与 2.3.2 有 API 差异。

---

## Q1. PD 增益（stiffness/damping）如何影响振荡？经验规则（临界阻尼、自然频率与控制频率之比）与证据

### Takeaway
PD 位置控制本质上是"关节惯量 + 弹簧 Kp + 阻尼 Kd"的二阶系统：自然频率 ω_n = √(Kp/I)，阻尼比 ζ = Kd / (2√(Kp·I))。常见 RL 配置（Kp 100–200、Kd 2–5）相对整条腿的惯量是**明显欠阻尼**（ζ≈0.2–0.4，推导值），目标一跳就会过冲、振铃；而 BeyondMimic 那派用"只按电机反射惯量 armature 定增益、ω_n=10 Hz、ζ=2"的规则得到的 Kp 只有 14–99。对**显式 PD**（在 Python 里算力矩），还有数值稳定上限 h·ω ≲ 2（MuJoCo 文档）以及 h·Kd/I < 2（推导），小惯量关节（脚踝、手腕）最容易越界；**隐式 PD**（PhysX drive）对增益/步长宽容得多。

### Cited Findings
**具体配置（Isaac Lab 2.3.2 `isaaclab_assets/robots/unitree.py`，已在服务器安装包和 GitHub main 核对）[已核实]**
- H1_CFG：全部 `ImplicitActuatorCfg`；legs（hip_yaw/roll/pitch、knee、torso）Kp=150/150/200/200/200，Kd=5；feet（ankle）Kp=20，Kd=4，effort 100；arms Kp=40，Kd=10；无 armature；solver 位置/速度迭代 4/4；`max_depenetration_velocity=1.0`；关闭自碰撞 — [unitree.py (main)](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_assets/isaaclab_assets/robots/unitree.py)
- G1_CFG：Implicit；legs Kp=150/150/200/200/200，Kd=5，armature 0.01；feet（ankle_pitch/roll）Kp=20，Kd=2，effort 20，armature 0.01；arms Kp=40，Kd=10，armature 0.01（手指 0.001）；solver 迭代 8/4 — [unitree.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_assets/isaaclab_assets/robots/unitree.py)
- G1_29DOF_CFG：legs 用 **`DCMotorCfg`（显式）**：hip Kp=100/Kd=2.5，knee Kp=200/Kd=5，effort hip 88/knee 139，velocity hip 32/knee 20 rad/s，armature 0.03，`saturation_effort=180`；feet DCMotor Kp=20，Kd 0.2(pitch)/0.1(roll)，effort 50，vel 37，armature 0.03，saturation 80；waist/arms 用 Implicit 且 Kp=5000/3000（近似刚性锁住）。G1_INSPIRE 变体注释："Increased damping improves stability of arm movements"（arms Kd 10→100）— [unitree.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_assets/isaaclab_assets/robots/unitree.py)
- ANYmal 的 `ANYDRIVE_3_SIMPLE_ACTUATOR_CFG = DCMotorCfg(saturation_effort=120, effort_limit=80, velocity_limit=7.5, stiffness=40, damping=5)` [已核实，服务器 2.3.2 源码 `isaaclab_assets/robots/anymal.py`] — [anymal.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_assets/isaaclab_assets/robots/anymal.py)
- **Isaac Lab 2.3.2 不自带 Booster T1 资产配置**：`isaaclab_assets/robots/` 下只有 agibot、agility、anymal、cassie、fourier、unitree 等，没有 booster [已核实，服务器安装目录列表]；GitHub main 的 `robots/booster.py` 返回 404 — [404 链接](https://raw.githubusercontent.com/isaac-sim/IsaacLab/main/source/isaaclab_assets/isaaclab_assets/robots/booster.py)
- **Booster Gym 的 T1**（Isaac Gym，显式 effort 模式 `default_dof_drive_mode: 3`）：Kp Hip=200、Knee=200、Ankle=50；Kd Hip=5、Knee=5、Ankle=1；`action_scale=1.0`；`dt=0.002`、`decimation=10`（即 500 Hz 物理/PD、50 Hz 策略）；`armature: 0.`；随机化 dof_stiffness/dof_damping ×[0.95,1.05]、**dof_friction 加性 [0, 2.0]**、地面 friction [0.1, 2.0]、compliance [0.5, 1.5] — [booster_gym envs/T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml)
- Booster Gym 论文：策略 50 Hz 输出关节位置偏移，PD 跑在"更高频率"以提升实机稳定性；实测往返延迟 9–12 ms，推理 <1 ms；训练中随机化 0–20 ms 传感-执行延迟；没有动作滤波，平滑靠 action_rate −1.0、dof_vel −1e-4、dof_acc −1e-7、base_acc −1e-4 — [arXiv 2506.15132 (HTML)](https://arxiv.org/html/2506.15132v1)
- unitree_rl_gym G1（legged_gym）：Kp hip 100/knee 150/ankle 40，Kd hip 2/knee 4/ankle 2，`action_scale=0.25`，`decimation=4`；action_rate −0.01，dof_acc −2.5e-7，dof_vel −1e-3 — [g1_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_config.py)。sim dt 继承自 LeggedRobotCfg，通常为 0.005 s **[未核实]**。
- **BeyondMimic（whole_body_tracking）的"按 armature 定增益"规则**：`NATURAL_FREQ = 10 Hz × 2π`，`DAMPING_RATIO = 2.0`，`STIFFNESS = ARMATURE × ω²`，`DAMPING = 2·ζ·ARMATURE·ω`；armature 取值 5020 电机 0.003609725、7520_14 0.01017752、7520_22 0.025101925、4010 0.00425 kg·m²；全部 Implicit；`action_scale = 0.25 × effort_limit / stiffness` — [whole_body_tracking g1.py](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/robots/g1.py)。代入得 Kp/Kd ≈ 14.25/0.91、40.18/2.56、99.10/6.31、16.78/1.07 **[推导]**。
- MuJoCo 计算文档：显式积分的稳定上限约为 **h ≲ 2/ω_max**；新的 `discrete` 积分器把位置刚度隐式处理，"joint, tendon and flex stiffness and actuator position feedback are stable at timesteps far beyond the explicit stability limit" — [MuJoCo Computation](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- legged_gym 相关 NVIDIA 论坛：legged_gym 示例用 effort 模式自写 PD；"higher friction/damping should drive the velocity closer to zero and will reduce oscillation, at the expense of increasing the positional error" — [DOF Velocity Offset at Rest (NVIDIA forum)](https://forums.developer.nvidia.com/t/dof-velocity-offset-at-rest/205799)（经搜索摘要转述，**[未核实全文]**）

### Inferences
- **[推导] 阻尼比估算**：以 T1 膝关节 Kp=200、Kd=5 为例，ζ = 5/(2√(200·I))：I=0.05 kg·m² → ζ≈0.79、f_n≈10 Hz；I=0.2 → ζ≈0.40、f_n≈5 Hz；I=1.0 → ζ≈0.18、f_n≈2.3 Hz。腿在支撑相时承载整机，等效惯量很大，ζ 可能低到 0.2 以下 → 目标阶跃后会振铃。这正是"策略每步改目标 → 关节来回过冲"型抖动的物理基础。（I 为假设值，T1 实际反射惯量/连杆惯量未查到。）
- **[推导] 显式 PD 的离散稳定条件**（单自由度、半隐式欧拉，忽略耦合与接触）：令 a²=h²Kp/I，b=h·Kd/I，稳定需 **b < 2 且 a² + 2b < 4**。T1 踝关节 Kp=50、Kd=1、h=0.005 s：I=0.01 → a²+2b≈1.1（安全）；I=0.004 → ≈2.8（接近边界）；I=0.002 → b=2.5（**不稳定**，表现为物理步频的高频抖动/发散）。这解释了为何 Booster Gym 显式 PD 选 dt=0.002（500 Hz），以及 Isaac Lab 文档建议在显式执行器不收敛时增大 armature（armature 直接加在 I 上）。
- 隐式 PD（PhysX drive）在求解器里对 Kp/Kd 做隐式处理，单看驱动本身对 h 几乎无条件稳定，所以"不管怎么调增益都稳"（论坛提问者的现象）；但它不消除"欠阻尼 + 策略高频改目标"型振荡，因为那是闭环动力学的问题，不是数值问题。
- 对增益固定的情形（本项目）：可以从配置算出各关节 ω_n、ζ，找出 ζ 最低、ω_n 最接近 25 Hz（50 Hz 策略的 Nyquist）的关节——这些关节最容易被策略激发出可见抖动，应在奖励/诊断中重点看。
- BeyondMimic 的 ζ=2 是相对 armature 而言；把真实连杆惯量算进去后实际 ζ 更小（但仍偏"软"）。低 Kp 软关节更不易抖但跟踪差，需要大 action_scale 才能出力。

### Gaps
- 没找到 Booster T1 官方 URDF/MJCF 中的 armature、关节摩擦、电机反射惯量数值；Booster Gym 设 armature=0。T1 各关节等效惯量需在仿真中实测（如对单关节施加阶跃目标看响应）。
- 没找到系统研究"ζ 或 ω_n/控制频率比 与 RL 策略抖动"的定量论文；上面的阈值全是控制理论推导，不是文献报告的经验阈值。
- 比赛评测环境实际用的是 Implicit 还是 DCMotor/IdealPD，需看比赛方配置（不在本调研范围）。

---

## Q2. Isaac Lab / PhysX 具体机制：隐式 vs 显式执行器、armature、求解器迭代、contact/rest offset，以及 GitHub/论坛上"站立抖动"的报告与修复

### Takeaway
Isaac Lab 官方说法：隐式执行器由 PhysX 求解器做连续时间 PD 积分并"加数值阻尼"，更稳；显式执行器（IdealPD/DCMotor/Delayed）每个物理步算一次 PD，"可能导致数值不稳定"，并且在隐式环境训练的策略迁移到显式执行器可能不工作。armature 被定位为"稳定性参数"（加到关节空间惯量上）。PhysX 层面的抖动主要来自 contact/rest offset 间隙相对步长太小、速度限制太紧导致不收敛、迭代次数不足；但官方调参指南明确说"more iterations cannot repair ... a controller that injects instability"。专门针对"人形站立抖动"的权威 issue/修复帖我没有找到。

### Cited Findings
**执行器（Isaac Lab 源码与文档）**
- `ImplicitActuator` 文档字符串：PD 由仿真"performs continuous-time integration of the PD control law. This is generally more accurate than the explicit PD control law used in IdealPDActuator when the simulation time-step is large"；PhysX 不暴露实际关节力矩，Isaac Lab 只给"近似力矩" [已核实，2.3.2 `actuators/actuator_pd.py`] — [actuator_pd.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/actuators/actuator_pd.py)
- `armature` 文档字符串："directly added to the corresponding joint-space inertia. It helps improve the simulation stability by reducing the joint velocities." [已核实，2.3.2 `actuator_base_cfg.py`] — [actuator_base_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/actuators/actuator_base_cfg.py)
- `velocity_limit_sim` tip："If the velocity limit is too tight, the physics engine may have trouble converging to a solution"，建议保持足够大或调 Kp/Kd；`velocity_limit` 对隐式执行器**不生效**（仅显式模型用来裁剪力矩）；显式执行器的 `effort_limit_sim` 默认 1e9（由模型自己裁剪）[已核实] — [actuator_base_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/actuators/actuator_base_cfg.py)
- `DCMotor`：在 IdealPD 力矩上叠加四象限线性力矩-转速包络：τ_max(q̇)=clip(τ_stall·(1−q̇/q̇_max), −∞, τ_con)，τ_min(q̇)=clip(τ_stall·(−1−q̇/q̇_max), −τ_con, ∞)，τ_stall=`saturation_effort`、q̇_max=`velocity_limit`、τ_con=`effort_limit` [已核实] — [actuator_pd.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/actuators/actuator_pd.py)
- `DelayedPDActuatorCfg`：`min_delay`/`max_delay` 以**物理步**为单位（默认 0），复位时均匀采样 [已核实，2.3.2 `actuator_pd_cfg.py`；3.x 文档同] — [Isaac Lab actuators (develop)](https://isaac-sim.github.io/IsaacLab/develop/source/concepts/actuators.html)
- Isaac Lab v2.3.0 文档：显式执行器"While this provides more flexibility, it can also lead to some numerical instabilities"；"In PhysX, the PD controller adds numerical damping to the desired effort, which results in more stable behavior"；armature "is used to dampen the joint response and helps improve the numerical stability"，显式执行器训练不收敛时可增大 armature；隐式训练的策略迁移到显式可能失效 — [Isaac Lab v2.3.0 Actuators](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/core-concepts/actuators.html)
- Isaac Lab 3.x 文档：隐式 drive "may tolerate higher gains or a larger time step"，但"contacts, mimic joints, joint limits, large target changes, and weak solver convergence can still cause instability"；显式发散时检查质量惯量、目标更新率、力矩限制、增益、步长和求解器收敛；**friction 用来模拟齿轮静摩擦/拖拽，"not to stabilize a controller"** — [Isaac Lab Actuators (develop)](https://isaac-sim.github.io/IsaacLab/develop/source/concepts/actuators.html)

**PhysX 求解器与接触**
- Isaac Lab 2.3.2 `PhysxCfg` 默认：`solver_type=1`（TGS）、`enable_stabilization=False`、`bounce_threshold_velocity=0.5`、`friction_offset_threshold=0.04`、`friction_correlation_distance=0.025` [已核实，服务器 `sim/simulation_cfg.py`] — [simulation_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/sim/simulation_cfg.py)
- Isaac Lab "Tune the PhysX Solver"：关节机器人首选 TGS；穿透/关节约束漂移先加**位置**迭代，速度迭代只在弹性/速度级收敛问题时加；示例基线 pos 8–64、vel 1–4、dt=1/120（"not a universal recommendation"）；`enable_stabilization` 仅用于 dt > ~1/30 s 的低频仿真且会让接触力传感器数值失真；方法论："reproduce with a fixed seed and action sequence, change one setting at a time"，"more iterations cannot repair invalid collision geometry, reset overlap, or a controller that injects instability" — [Tune the PhysX Solver](https://isaac-sim.github.io/IsaacLab/main/source/how-to/solver_tuning_physx.html)
- PhysX 5.4 文档（contact/rest offset）：contactOffset 默认 0.02 m（接触距离 4 cm）；restOffset 为 0 时"would make the simulation jitter unless the simulation time step is selected to be tiny"；经验法则"make the difference between the two as small as possible that still effectively avoids jitter"，"A larger time step will need the difference to be larger"；contactOffset 太大会过早生成接触、违背"接触点靠近表面"的假设 — [PhysX Advanced Collision Detection](https://nvidia-omniverse.github.io/PhysX/physx/5.4.0/docs/AdvancedCollisionDetection.html)
- Booster Gym 的 PhysX：TGS、pos 4、vel 1、`contact_offset=0.02`、`rest_offset=0.0`、`bounce_threshold_velocity=0.2`、`max_depenetration_velocity=100.0` — [T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml)；对比 Isaac Lab Unitree 资产用 `max_depenetration_velocity=1.0` — [unitree.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_assets/isaaclab_assets/robots/unitree.py)
- 旧 Isaac Gym 调参笔记："usually only position iterations number should be increased, since velocity iterations can negatively impact solver convergence" — [Isaac Gym Simulation Tuning（镜像）](https://lequn-f.github.io/isaacgym/programming/tuning.html)（**[未核实全文]**，经搜索摘要）
- 搜索摘要称 Isaac Lab 文档提到 1/60 s 步长"can introduce contact jitter or instabilities"、1/120 s 更能处理刚性接触 — **[未核实]**，未定位到原页面。

**GitHub / 论坛报告**
- NVIDIA 论坛 2026-02 帖"Implicit vs. Explicit Actuators in Isaac Lab: Why does the model remain stable regardless of Gains?"（Isaac Sim 5.1，双足，Implicit）——只有提问，官方仅回复"请到 GitHub 提"，**无技术答案** — [NVIDIA forum](https://forums.developer.nvidia.com/t/implicit-vs-explicit-actuators-in-isaac-lab-why-does-the-model-remain-stable-regardless-of-gains/359697)
- Isaac Lab Discussion #2682 "Unitree G1 not stable"：无策略时 G1 前倒，维护者称"expected if there's no motion"（与抖动无直接关系）— [Discussion #2682](https://github.com/isaac-sim/IsaacLab/discussions/2682)
- Reddit：legged_gym 风格四足站起后关节快速小幅振荡（双足站立时尤甚），作者怀疑平滑惩罚不足或奖励冲突——只是提问，无确认答案 — [Reddit snapshot](https://reddit.sentinel-team.org/posts/1s9g7a9/snapshots/2026-04-03T23%3A55%3A03.168115Z)（**[未核实全文]**）
- 2025 四足 loco-manip 部署论文：Isaac Gym 中出现 yaw 振荡、MuJoCo 中脚滑移，调摩擦能减漂移但可能掩盖策略弱点 — [arXiv 2512.18938](https://arxiv.org/pdf/2512.18938)（**[未核实全文]**，经搜索摘要）

### Inferences
- 在执行器固定的前提下，Q2 中能"修"的物理参数基本都不归我们管；但这些知识用于**判断抖动是谁造成的**：若把策略输出冻结成常数目标、机器人仍在物理步频抖（100 Hz Nyquist 附近），是仿真/执行器问题；若冻结后静止，则是策略问题（见 Q5 诊断流程）。
- 若评测环境用显式执行器（IdealPD/DCMotor）且某些关节 armature=0、惯量小，则在 dt=0.005 下可能出现物理步频的数值振荡（Q1 推导），策略无法根治，只能避免让这些关节承受大误差（小动作幅度、平滑目标）。
- DCMotor 的力矩-转速包络会在高速时削弱可用力矩，等效于速度相关的非线性阻尼；策略若靠大幅快速摆动关节，会撞上包络、产生力矩饱和-释放循环（bang-bang 型），看起来像抖。
- 训练与评测执行器类型不一致（隐式↔显式）本身就会引入抖动（官方明确警告）；所以训练环境必须用与评测完全相同的执行器类和参数（与项目 AGENTS.md "训练环境和 player_cfg.py 必须同步"一致）。

### Gaps
- 没有找到 Isaac Lab/Isaac Gym 官方 issue 中"人形站立抖动"有明确根因和修复的案例；现有线索多为提问帖。
- 没找到 PhysX TGS 隐式 drive 的精确离散化公式（用于定量比较隐式/显式稳定域）。
- `max_depenetration_velocity`（1.0 vs 100）对脚底抖动的定量影响没有找到文献。

---

## Q3. 控制频率与 decimation：50 Hz 策略 + 200 Hz 物理、动作重复与零阶保持；降低策略频率能否减少抖动

### Takeaway
主流设定是策略 50 Hz、物理 200 Hz（Isaac Lab velocity 任务 dt=0.005、decimation=4），目标在 4 个物理步内零阶保持（ZOH），PD（隐式时由 PhysX）每个物理步追踪同一目标。文献证据：控制频率"过高或过低都有害"（Reda 2020），PD 目标动作空间比力矩更能容忍低查询频率、力矩策略显得"jittery"（Peng 2017）；Cassie 工作用 33 Hz 策略 + 2 kHz PD + 4 Hz Butterworth 低通，去掉低通会因"jittering motion"导致回报变差，但低通不能代替平滑奖励。没有找到"直接降低策略频率就能减抖"的系统性证据；降低频率只是把最高可激发频率（Nyquist）降下来。

### Cited Findings
- Isaac Lab 2.3.2 locomotion velocity 基础环境：`decimation = 4`、`sim.dt = 0.005`（50 Hz 策略/200 Hz 物理）、接触传感器 `update_period = sim.dt`（每物理步更新）[已核实，服务器 `velocity_env_cfg.py`] — [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- Booster Gym T1：dt=0.002、decimation=10（50 Hz/500 Hz），显式 PD — [T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml)；论文称 PD 跑更高频是为了稳定 — [arXiv 2506.15132](https://arxiv.org/html/2506.15132v1)
- Reda et al. 2020 "Learning to Locomote"（PyBullet）：系统扫 action repeat（AR）；Walker/Hopper AR=1 最好，Humanoid AR=3–4 最好，Ant AR=2，HalfCheetah 不敏感；结论"Controlling the actions at frequencies that are too high or too low is usually harmful"。其 PD 实现：仿真 1200 Hz、PD 300 Hz、策略 60 Hz — [arXiv 2010.04304](https://arxiv.org/abs/2010.04304)
- Peng & van de Panne 2017（SCA 最佳学生论文）：训练 15/30/60/120 Hz 查询频率；PD 目标与速度目标"appear to cope more effectively to lower query rates"，力矩"degrades more rapidly at lower query rates"；狗的力矩策略被描述为"unnatural jittery behavior" — [ar5iv 1611.01055](https://ar5iv.labs.arxiv.org/html/1611.01055)
- Li et al. 2024 (IJRR, Cassie)："The policy is queried at a rate of 33 Hz, whereas the PD controllers operate at a higher frequency of 2 kHz"；动作经 "Butterworth low pass filter with a cut-off frequency of 4 Hz"；无 LPF 训练跳跃"still results in jumping but with worse learning performance (converged return) due to the resulting jittering motion"；"having the smoothing reward is still necessary to smooth the entire closed-loop system"；去掉 LPF 需更大平滑奖励权重，有学成原地不动的风险 — [arXiv 2401.16889](https://arxiv.org/html/2401.16889)
- RL-augmented MPC 2026：action repeat 设置不当"often lead to convergence to poor local minima, where the robot remains stationary" — [arXiv 2603.10878](https://arxiv.org/pdf/2603.10878)（**[未核实全文]**，经搜索摘要）
- 延迟：Booster T1 实测往返 9–12 ms，训练随机 0–20 ms — [arXiv 2506.15132](https://arxiv.org/html/2506.15132v1)；Isaac Lab 用 `DelayedPDActuator` 以物理步为单位模拟（dt=0.005 时 1 步=5 ms）— [Isaac Lab actuators](https://isaac-sim.github.io/IsaacLab/develop/source/concepts/actuators.html)

### Inferences
- **[推导] 频率尺度对照**（50 Hz 策略、200 Hz 物理）：动作序列最高可表示频率 25 Hz（逐步正负交替就是 25 Hz）；物理/PD/接触求解层面的振荡最高可达 100 Hz，**只按 50 Hz 记录观测会把 25–100 Hz 的物理抖动混叠到低频**，诊断时要按物理步记录。人形步态基频约 1–2 Hz（每脚），挥拍动作主能量也在几 Hz 以内；所以 >8–10 Hz 的能量基本都是"不想要的"。
- ZOH 的意义：目标在 20 ms 内恒定，PD 对一个阶跃响应；若关节 ω_n 在 5–10 Hz、ζ<0.5（Q1 推导），20 ms 内会出现明显过冲，下个控制步策略再纠正 → 形成 25 Hz 附近或 ω_n 附近的极限环。降低 Kp 或提高 ζ 能缓解，但本项目改不了；策略侧能做的是让目标变化平滑（目标轨迹的带宽 << ω_n）。
- **[推导] 延迟的相位代价**：纯延迟 τ 在频率 f 处引入 360°·f·τ 相位滞后；τ=5 ms（1 物理步）在 10 Hz 处为 18°，τ=20 ms 在 10 Hz 处为 72°。若评测环境含延迟而训练没有，高增益反馈型策略（对关节速度反应强烈）最容易因相位裕度不足而振荡。
- 策略侧"降低有效控制频率"的做法（在固定 decimation 下）：① 策略内部对输出做一阶低通/EMA 或 Butterworth（如 4 Hz）；② 每 k 个控制步才更新一次目标（action repeat 内化进策略）；两者都需要在训练时就存在，否则训练与部署不一致。若评测接口把"上一步动作"作为观测输入，需确认它喂进去的是滤波前还是滤波后的值，训练要与之一致（需查比赛接口，这里未验证）。
- 是否降低策略频率能减抖：间接证据（Peng 2017、Reda 2020、Li 2024）支持"PD 目标 + 中等频率 + 平滑"组合；但都不是直接对比抖动指标的实验。

### Gaps
- 没找到在 Isaac Lab 人形上直接对比 25/50/100 Hz 策略频率下抖动指标（Sm、action jitter）的研究。
- Li 2024 中 Cassie 的 PD 增益和延迟随机范围未在读到的部分出现。

---

## Q4. 脚底接触抖动（foot contact chattering）：成因、测量（每秒接触切换次数）与修复

### Takeaway
脚底抖动有三类来源：① 仿真接触模型（contact/rest offset 间隙相对步长过小、刚性接触+小穿透反复弹出、`max_depenetration_velocity`/bounce threshold、摩擦锚点）；② 执行器（踝关节小惯量/低 armature + 显式 PD 的数值振荡，见 Q1）；③ 策略（在支撑/摆动边界反复切换、脚尖/脚跟来回点地）。可以用 Isaac Lab `ContactSensor`（`track_air_time=True`、`force_threshold` 默认 1 N、`compute_first_contact()`）按物理步统计每只脚每秒的接触建立次数，并与步态频率比较；但**文献里没有标准的"接触切换率"阈值**。Booster Gym 甚至因为 PhysX 接触力不准而在步态奖励里改用脚高。

### Cited Findings
- Isaac Lab 2.3.2 `ContactSensorCfg`：`track_air_time: bool = False`、`force_threshold: float = 1.0`（N，判定接触的力阈值）、`history_length`；`ContactSensor.compute_first_contact(dt)` / `compute_first_air(dt)` 返回本步刚建立/刚离开接触的布尔量（需开 `track_air_time`）[已核实，服务器源码] — [contact_sensor.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/sensors/contact_sensor/contact_sensor.py)
- Isaac Lab G1 速度任务奖励：`feet_air_time_positive_biped` 0.25、`feet_slide` −0.1、`action_rate_l2` −0.005、`dof_acc_l2` −1.25e-7、`dof_torques_l2` −1.5e-7 [已核实] — [g1/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py)
- PhysX：restOffset=0 且 contact/rest 间隙太小会 jitter，除非步长很小；步长越大间隙应越大 — [PhysX Advanced Collision Detection](https://nvidia-omniverse.github.io/PhysX/physx/5.4.0/docs/AdvancedCollisionDetection.html)
- Booster Gym：Isaac Gym PhysX "less accurate contact force estimation"，因此步态奖励用脚高而非接触力 — [arXiv 2506.15132](https://arxiv.org/html/2506.15132v1)
- Isaac Lab issue #2074：人形脚接触传感器几乎只报 z 向力、几乎无 x/y 力，脚碰撞体是细长圆柱 — [Issue #2074](https://github.com/isaac-sim/IsaacLab/issues/2074)（**[未核实全文]**）；Discussion #139：在平脚底上用点式接触 "gives wrong result for humanoid foot" — [Discussion #139](https://github.com/isaac-sim/IsaacLab/discussions/139)（**[未核实全文]**）
- MuJoCo：solref 的 timeconst "should be at least two times larger than the simulation time step"，否则相对积分器太硬、可能不稳定（默认由 refsafe 强制）；完全光滑接触需 solimp[0]=0；默认 solimp "0.9 0.95 0.001 0.5 2"；抑制滑移用 elliptic cones + 大 impratio + Newton 求解器小容差（如 1e-10），必要时 NoSlip — [MuJoCo Modeling](https://mujoco.readthedocs.io/en/stable/modeling.html)
- MuJoCo `discrete` 积分器（2026-09 新增，标注可能变动）：比步长更硬的接触/限位弹簧（timeconst×dampratio < h）"rebounds on impact"，`refsafe` 会替换此类约束行 — [MuJoCo Computation](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- ADAPT（2026）：用"scaled leg disturbance residual envelope"度量落脚冲击，并用 light-step 奖励降低 — [arXiv 2606.16542](https://arxiv.org/pdf/2606.16542)（**[未核实全文]**）；TactileStep（2026，G1 足底压力鞋垫）：峰值着地力最多降 48.8% — [arXiv 2609.28959](https://arxiv.org/pdf/2609.28959)（**[未核实全文]**）

### Inferences
- **测量方案 [推导，非文献标准]**：每物理步（200 Hz）记录每只脚 `net_forces_w` 的法向分量与 `compute_first_contact`；指标：
  - 每脚每秒"接触建立"次数 N_td；正常行走约等于每脚步频（~1–2 Hz）；静止站立应为 0。站立时 N_td > 0、或 N_td 明显高于步频，即为 chattering。
  - "短接触/短腾空"比例：持续时间 < 2–4 个物理步（10–20 ms）的接触或腾空段所占比例。
  - 法向力的高频能量占比（>20 Hz）——静止站立时法向力应近似恒定。
  - 用 2–3 个不同的 `force_threshold`（如 1 N、5 N、10 N）重算，若切换率对阈值极敏感，说明是"擦边"接触（力在阈值附近抖动），不一定是真的离地。
- 区分来源：冻结动作（持续发送固定站姿目标）后若脚力仍高频抖动 → 仿真/执行器源；若平稳 → 策略源。策略源可加奖励：惩罚接触状态翻转次数、惩罚着地瞬间脚速度/冲击力（类似 `feet_slide`、ADAPT 的 light-step 思路）、站立指令下奖励双脚持续接触。
- 本项目可控的"自身初始状态"：初始化时让脚底恰好贴地（不要嵌入地面，也不要悬空几毫米落下），可避免开局的穿透弹出与落地振荡——这类初始化瞬态常被误当成策略抖动。

### Gaps
- **没有找到文献给出"每秒接触切换次数"的标准阈值或基准**；该指标在论文中通常各自定义。
- 没找到 PhysX contact_offset/rest_offset 对脚底抖动的定量实验（只有 PhysX 文档的定性规则）。
- 羽毛球场景特有的快速侧步/急停中的接触抖动没有专门研究。

---

## Q5. 论文如何度量抖动/平滑性：动作变化率 RMS、FFT 高频能量占比（CAPS Sm）、jerk、力矩振荡、接触切换；有无标准阈值；以及执行器固定时的策略侧对策

### Takeaway
最常用的三类指标：① **CAPS 平滑度 Sm**（FFT 频谱按幅值加权的平均归一化频率，越低越平滑）；② **动作变化率**（一阶差分）与 **jitter = 三阶导数**（LCP 论文对动作和关节位置都算）；③ 奖励项里的 action_rate L2、关节加速度、力矩、功率。**没有跨任务的通用阈值**——CAPS 作者明确说不同问题之间的 Sm 不可直接比较；只能在同一环境内做相对比较。策略侧最有证据的手段是：action-rate 类惩罚、CAPS 的时间/空间平滑正则、Lipschitz 梯度惩罚（λ_gp≈0.002）和动作低通（4 Hz Butterworth 一例），其中低通会压抑探索、降低回报。

### Cited Findings
**CAPS（Mysore et al., ICRA 2021）[已核实，PDF 原文]**
- 定义：**Sm = (2 / (n·f_s)) · Σ_{i=1..n} M_i·f_i**，M_i 为第 i 个频率分量幅值、f_i 其频率、f_s 采样频率（最高可分辨频率为 f_s/2）；"mean weighted normalized frequency"；"comparing smoothness numbers between different problems is not necessarily meaningful" — [arXiv 2012.06644](https://arxiv.org/abs/2012.06644)
- 正则：J = J_π − λ_T·L_T − λ_S·L_S；L_T = D_T(π(s_t), π(s_{t+1}))（时间平滑），L_S = D_S(π(s_t), π(s̄))，s̄ ~ N(s_t, σ)，σ 按测量噪声/容差选；距离用 ‖a1−a2‖₂ — [arXiv 2012.06644](https://arxiv.org/abs/2012.06644)
- 结果示例（Table I，Sm×10³）：DDPG 在 Pendulum 47.6、LunarLanderContinuous 34.9、Reacher 4.56、Ant 2.73（加 CAPS 后均下降）；实机四旋翼功耗降约 80% — [arXiv 2012.06644](https://arxiv.org/abs/2012.06644)；[CAPS 项目页](https://ai.bu.edu/caps/index.html)

**LCP（Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies, Chen et al.）**
- "The jitter metrics represent the third derivative of their respective quantities"（rad/s³）；"Action rate is the first derivative of output actions over time"；另记录 DoF 速度、能量、基座加速度 — [arXiv 2410.11825 HTML](https://arxiv.org/html/2410.11825v3)
- IsaacGym 仿真（3 seeds）Table I：Action Jitter / DoF Pos Jitter / Energy / Task Return：
  - LCP (λ_gp=0.002)：3.21 / 0.17 / 24.57 / 26.03
  - Smoothness Reward：5.74 / 0.19 / 25.92 / 26.56
  - Low-pass Filter：7.86 / 0.23 / 32.83 / 24.98
  - No Smoothness：**42.19** / 0.41 / 42.68 / 28.87 — [arXiv 2410.11825](https://arxiv.org/html/2410.11825v3)
- λ_gp 消融：0.001→action jitter 3.69；0.005→2.10（return 23.92）；0.01→0.17（return 16.11，明显牺牲任务）— [arXiv 2410.11825](https://arxiv.org/html/2410.11825v3)
- 定性："susceptible to developing jittery behaviors akin to bang-bang control"；无平滑的策略"exhibit highly jittery behaviors unsuitable for real-world deployment"；低通"often dampen or limit exploration" — [arXiv 2410.11825](https://arxiv.org/abs/2410.11825)。机器人：Fourier GR1T1/GR1T2、Unitree H1、Berkeley Humanoid。
- 实机（Table III）各机器人/地形的 action jitter 约 1.11–1.66 — [arXiv 2410.11825](https://arxiv.org/html/2410.11825v3)

**Bang-bang 倾向**
- Seyde et al. (NeurIPS 2021)：连续控制 RL 常收敛到动作边界的 bang-bang 解，并从最优控制角度解释其出现；把高斯策略换成只取两端的 Bernoulli 策略在多个基准上仍达 SOTA — [arXiv 2111.02552](https://arxiv.org/abs/2111.02552)

**奖励项与权重（实际在用的平滑惩罚）**
- Isaac Lab velocity 基础：`action_rate_l2` −0.01、`dof_acc_l2` −2.5e-7、`dof_torques_l2` −1e-5；H1/G1 覆盖为 action_rate −0.005、dof_acc −1.25e-7（G1 torques −1.5e-7，H1 torques 0）[已核实] — [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- Booster Gym T1：action_rate −1.0、torques −2e-4、torque_tiredness −1e-2、power −2e-3、dof_vel −1e-4、dof_acc −1e-7、root_acc −1e-4、feet_slip −0.1 — [T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml)
- unitree_rl_gym G1：action_rate −0.01、dof_acc −2.5e-7、dof_vel −1e-3、contact_no_vel −0.2 — [g1_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_config.py)
- Li 2024 Cassie：Foot impact 10、torque 3、joint acceleration 3、change of action 3（归一化后的权重，各项 r=exp(−α‖u−v‖)）+ 4 Hz Butterworth 动作低通 — [arXiv 2401.16889](https://arxiv.org/html/2401.16889)

### Inferences
- **推荐的诊断流程 [推导/工程实践，非单一文献]**
  1. **固定复现**：固定随机种子与指令序列跑评测（Isaac Lab 调参指南的同一原则）。
  2. **分频记录**：动作 a_t（50 Hz）+ 关节位置/速度/施加力矩、脚接触力（200 Hz，每物理步）。
  3. **频谱**：对每个关节做 Welch PSD；算高频能量占比 HFR = E(f > f_c)/E_total，f_c 取步态/挥拍主频的数倍（如 5 Hz 或 10 Hz）；同时算 CAPS Sm（同一环境内做相对比较）。
  4. **时域**：动作变化率 RMS（‖a_t − a_{t−1}‖ 的均方根）、"交替指数"（Δa_t 符号翻转的频率，接近 25 次/秒即逐步来回）、关节三阶差分（LCP jitter）、力矩变化率。
  5. **归因**：(a) 冻结动作为常数站姿目标 → 若仍抖，是仿真/执行器；(b) 用低通过滤后的动作重放 → 若抖动消失且任务不坏，是策略高频分量；(c) 对比动作谱和关节谱：关节谱峰在 ω_n（Q1 估算）附近且动作谱平坦 → 欠阻尼执行器被宽带输入激发；动作谱在 25 Hz 有峰 → 策略逐步翻转。
  6. 站立/静止指令下单独统计（此时任何 >1 Hz 的能量都是抖动），比全程统计更敏感。
- **执行器固定时的策略侧对策（按证据强度排序）**：
  - action-rate L2（一阶）+ 可选二阶差分惩罚（‖a_t − 2a_{t−1} + a_{t−2}‖²，直接针对 25 Hz 交替）；关节加速度/力矩变化率惩罚。证据：所有主流框架都用一阶项，LCP 表中"Smoothness Reward"把 action jitter 从 42 降到 5.7。
  - Lipschitz/梯度惩罚（LCP，λ_gp≈0.002 起步，过大如 0.01 会损失任务）或 CAPS 时间+空间正则；可直接加在 RSL-RL PPO 的 actor loss 上，不改环境。
  - 动作低通/EMA（例：4 Hz Butterworth）：有效但压抑探索、在 LCP 表中回报最低；且必须训练期就存在。
  - 缩小 `action_scale` 或在策略输出端对残差做 tanh 限幅，减少每步目标跳变上限；代价是降低最大爆发力（羽毛球需要快速移动/挥拍，要权衡）。
  - 观测噪声 + 空间平滑（CAPS L_S）让相近状态给出相近动作，降低"观测噪声 → 动作抖"的通道。
  - 评测时用确定性动作（高斯均值）而非采样；训练末期熵/标准差过大也会放大抖动（推断，RSL-RL 推理默认用均值，需自行确认导出路径）。
  - 若评测含延迟/执行器随机化而训练没有，策略在评测里更易振荡 → 训练中加入同等延迟（`DelayedPDActuator` 风格的 ZOH 延迟）和 Kp/Kd/摩擦随机化（Booster Gym 做法）；但前提是不改评测环境本身，只改训练环境（需与比赛规则核对）。
  - 初始化：从静力平衡站姿、脚底恰好触地、关节速度为 0 开始，避免开局瞬态。
- 抖动指标应与任务指标（击球成功率、到位率、摔倒率）一起看；LCP 消融显示过度平滑会明显降回报（λ_gp=0.01 时 return 从 26 降到 16）。

### Gaps
- **没有找到公认的抖动阈值**（如"Sm < X 才可接受"或"动作变化率 RMS < Y rad/step"）；各论文单位、信号、采样率都不同，CAPS 作者明确反对跨任务比较。
- LCP 论文未给出 action jitter 计算时的采样频率与是否归一化，表中数值不能直接与我们的数据对比。
- 没找到把"接触切换率"作为标准平滑指标的论文（Q4 同）。
- 力矩振荡（torque oscillation）的标准度量方式也未找到统一定义；Isaac Lab 隐式执行器下 `applied_torque` 只是近似值（ImplicitActuator 文档说明），用它做力矩谱分析要谨慎。
