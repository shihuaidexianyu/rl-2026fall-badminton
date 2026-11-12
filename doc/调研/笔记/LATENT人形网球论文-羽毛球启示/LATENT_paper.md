# LATENT：银河通用 × 清华的人形机器人网球论文（资料卷，截至 2026-11-03）

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../LATENT-人形网球论文-羽毛球启示.md)。数据时长不是可行性的充分判据；当前项目不采用人类动作先验。

> 说明：每条「Cited Findings」都附出处。论文原文用英文直接引用；一手来源是 arXiv 论文、项目页、GitHub 仓库与代码，以及作者在 GitHub issue 里的回复；二手来源是媒体报道，均单独注明。「Inferences」是本资料卷作者自己的推断，不是论文的说法。

## 1. 身份：是哪一篇论文（标题、缩写、作者与单位、arXiv、版本、发表状态、项目页、开源情况）

### Takeaway
这篇论文是 arXiv:2603.12686，题为 *Learning Athletic Humanoid Tennis Skills from Imperfect Human Motion Data*（缩写 LATENT），由清华、北大、银河通用（Galbot）、上海期智研究院、上海人工智能实验室合作完成。截至 2026-11-03，arXiv 上只有 2026-03-13 的 v1，仍是未标注录用会议或期刊的预印本。GitHub 仓库只开源了第一阶段的动作追踪器代码和一小部分动作数据。作者 2026-06 表示，因为公司政策，近期不会再开源其余部分。

### Cited Findings
- **标题与缩写**：*Learning Athletic Humanoid Tennis Skills from Imperfect Human Motion Data*。缩写的原文是 "LATENT, a system that Learns Athletic humanoid TEnnis skills from imperfect human motioN daTa"。 — [arXiv abs](https://arxiv.org/abs/2603.12686)；[arXiv API 记录](http://export.arxiv.org/api/query?id_list=2603.12686)
- **作者（共 15 人，按顺序）**：Zhikai Zhang（张智楷）、Haofei Lu、Yunrui Lian、Ziqing Chen、Yun Liu、Chenghuai Lin、Han Xue、Zicheng Zeng、Zekun Qi、Shaolin Zheng、Qing Luan、Jingbo Wang、Junliang Xing、He Wang（王鹤）、Li Yi（弋力）。 — [arXiv abs](https://arxiv.org/abs/2603.12686)
- **单位编号与标记**（取自 PDF 首页）：Zhikai Zhang¹·³\*、Haofei Lu¹·³\*、Yunrui Lian¹·³\*、Ziqing Chen¹·³、Yun Liu¹·³、Chenghuai Lin³、Han Xue¹·³、Zicheng Zeng³、Zekun Qi¹·³、Shaolin Zheng³、Qing Luan³、Jingbo Wang⁵、Junliang Xing¹、He Wang²·³、Li Yi¹·⁴†。¹Tsinghua University，²Peking University，³Galbot Inc.，⁴Shanghai Qi Zhi Institute，⁵Shanghai AI Laboratory。\* 表示共同一作，† 表示通讯作者。因此**共同一作是张智楷、Haofei Lu、Yunrui Lian，通讯作者是弋力**。 — [arXiv PDF v1](https://arxiv.org/pdf/2603.12686v1)；[项目页](https://zzk273.github.io/LATENT/)
- **第一作者背景**：张智楷是清华交叉信息研究院（IIIS）二年级博士生，导师弋力，目前在银河通用做人形机器人学习研究。 — [张智楷主页](https://zzk273.github.io/)
- **王鹤的身份**：银河通用创始人兼 CTO（二手）。 — [新京报](https://www.bjnews.com.cn/detail/1787747365129348.html)
- **arXiv 编号与版本**：arXiv:2603.12686 [cs.RO]。提交历史里只有 "[v1] Fri, 13 Mar 2026 06:02:30 UTC (9,503 KB)"。2026-11-03 查询 arXiv API，仍只返回 v1，没有 journal reference，也没有 comments 字段。DOI 是 arXiv 分配的 10.48550/arXiv.2603.12686。 — [arXiv abs](https://arxiv.org/abs/2603.12686)；[arXiv API 记录](http://export.arxiv.org/api/query?id_list=2603.12686)
- **许可**：arXiv HTML 版页眉标注 "License: CC BY 4.0"。 — [arXiv HTML v1](https://arxiv.org/html/2603.12686v1)
- **发表状态**：张智楷主页把 LATENT 列为 arXiv preprint 2026，没有录用信息。同一主页上，Any2Track/OpenTrack（追踪框架）标为 ICRA 2026，R2S2 标为 RA-L 2025。仓库 README 的 BibTeX 是 `@misc`，没有写会议。没有检索到任何录用消息。 — [张智楷主页](https://zzk273.github.io/)；[GitHub README](https://github.com/GalaxyGeneralRobotics/LATENT)
- **项目页**：https://zzk273.github.io/LATENT/ 。页面有四组视频：Multi-shot Rallies（Rally 1–4）、Reactive footwork（Footwork 1–4）、Try to beat different human players（Human Player 1–3）、Self play (simulation)。视频没有文字说明，页面上也没有任何数值。 — [项目页](https://zzk273.github.io/LATENT/)
- **代码仓库**：GitHub `GalaxyGeneralRobotics/LATENT`，README 标题副行写 "Tsinghua | Galbot"。仓库 2026-03-11 创建，最后一次 push 在 2026-04-30（提交说明 "align with OpenTrack"），共 11 个提交。2026-11-03 抓取时有 730 star、50 fork；GitHub API 的 license 字段为 null，即仓库没有 LICENSE 文件。 — [GitHub API](https://api.github.com/repos/GalaxyGeneralRobotics/LATENT)；[提交记录](https://github.com/GalaxyGeneralRobotics/LATENT/commits/master)
- **已开源的部分**：README 的 News 写道："[March 13, 2026] Tracking codebase and a small subset of human tennis motion data released"。TODO 里只勾选了这两项。未勾选的有：全部动作数据、追踪全部数据的预训练追踪器、DAgger 在线蒸馏代码、预训练的潜在动作模型、高层打网球策略的训练代码、高层策略的 sim2real 设计、更多预训练权重。 — [GitHub README](https://github.com/GalaxyGeneralRobotics/LATENT)
- **作者表态不会继续开源**：2026-06-11，作者 zzk273 在 issue #6 回复："I'm afraid we won't be able to open-source any further in the near term, as company policy does not allow it. For the DAgger part, you may refer to the OpenTrack repository." — [GitHub issue #6](https://github.com/GalaxyGeneralRobotics/LATENT/issues/6)
- **开源代码就是论文用的追踪器**：作者在 issue #4 回复："The currently open-sourced code is exactly the tracker used in our work, and it can be deployed on real hardware without requiring online distillation."（2026-04-12） — [GitHub issue #4](https://github.com/GalaxyGeneralRobotics/LATENT/issues/4)
- **代码依赖**：Python 3.12.9、jax 0.4.38（cuda12）、brax 0.12.3、playground 0.0.4（MuJoCo Playground）、mujoco 3.3.1，用 uv 管理环境。README 致谢 jax、brax、loco-mujoco、mujoco_playground 和 OpenTrack。 — [pyproject.toml](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/pyproject.toml)；[GitHub README](https://github.com/GalaxyGeneralRobotics/LATENT)
- **同名辨析**：检索没有发现其他以 "LATENT" 为缩写的机器人论文。标题里带 latent 的 2026 年人形机器人论文另有 ω-0（arXiv 2608.06375，潜在预测世界动作模型）和 arXiv 2601.15419（跨本体统一潜空间）。两者都不是本文。 — [ω-0 PDF](https://arxiv.org/pdf/2608.06375)；[arXiv 2601.15419](https://arxiv.org/abs/2601.15419v1)

### Inferences
- 作者把论文挂在清华与银河通用合作名下，但主要作者在两边都有挂靠（多人标 ¹·³）。工程实现与真机实验应由银河通用团队承担：作者回复中提到的 "company policy"、银河通用的官方宣传都指向这一点。
- 代码内容停在第一阶段，作者又明确表示近期不再开源。因此潜空间蒸馏、高层策略、奖励的具体公式只能依据论文的文字和表格来复现，没有参考实现可查。

### Gaps
- 没有找到正式录用信息。若之后被 CoRL、ICRA、RA-L 等录用，需要再查 arXiv 的 comments 字段和作者主页。
- 仓库没有 LICENSE 文件，代码的使用许可不明。部分源文件保留了从 MuJoCo Playground 继承的 DeepMind Apache-2.0 文件头，但这不等于整个仓库的许可。
- README 里训练命令调用的模块 `latent_mj.learning.train.train_ppo_track_tennis`，我在 2026-11-03 的 master 文件树（共 109 个文件）里没有找到，只有 `latent_mj/learning/policy/ppo/train_tracking.py`。这是我自己核对文件树得到的结果，没有实际运行验证。 — [GitHub 文件树 API](https://api.github.com/repos/GalaxyGeneralRobotics/LATENT/git/trees/master?recursive=1)

## 2. 机器人与实验设置（本体、仿真器、RL 框架、控制频率、动作空间、真机部署与感知）

### Takeaway
LATENT 使用 29 自由度的宇树 Unitree G1，在 MuJoCo JAX（MJX）里用 PPO 训练，用 8 张 GPU 并行。高层规划器和低层控制器都以 50 Hz 运行，网球任务的仿真频率是 2000 Hz。输出给电机的是 PD 关节目标。真机上，网球拍用 3D 打印件装在右腕处（取下了右手），机器人和球的全局状态都靠场地里的光学动作捕捉系统获取（50 多台相机，120 Hz），没有使用机载视觉。

### Cited Findings
- **本体**："We choose the 29-DoF Unitree G1 humanoid robot for all our experiments." — [arXiv HTML v1 §5](https://arxiv.org/html/2603.12686v1)
- **训练框架、仿真器与算力**："We use PPO [26] as our reinforcement learning framework and MuJoCo JAX [29, 43] for simulation in training. We train our policy in parallel on 8 GPUs." 参考文献 [43] 是 MuJoCo Playground。 — [arXiv HTML v1 §3](https://arxiv.org/html/2603.12686v1)
- **频率**："Our high-level planner and low-level controller run at 50 Hz, and the simulation frequency is set to 2000 Hz to accurately model ball-racket and ball-ground contact." — [arXiv HTML v1 §3](https://arxiv.org/html/2603.12686v1)
- **动作形式**：追踪器输出关节动作 $\hat a^{\text{body}}_t$，"which is further fed into a PD controller to compute actuator torques"。论文把式 (4) 的输出称为 "The final PD target action"。 — [arXiv HTML v1 §3.2.1、§3.3.3](https://arxiv.org/html/2603.12686v1)
- **开源追踪器代码中的控制细节**（代码事实）：
  - 控制周期 `ctrl_dt=0.02`（50 Hz），追踪器训练的仿真步长 `sim_dt=0.002`（500 Hz）；`action_scale=1.0`。
  - 动作是**相对参考动作的关节位置偏移**。代码注释写 "action is defined as the deviation from reference motion"，实现为 `active_motor_targets = traj_data.qpos[7:][active_ids] + action * action_scale`。
  - 代码里写死的 PD 增益：腿部 Kp 为 100/100/100/200/80/20，腰部 300×3，手臂 90/60/20/60/20/20/20；腿部 Kd 为 2/2/2/4/2/1，腰部 10，手臂 2/2/1/1/1/1/1。
  - 力矩上限：腿 88/139/88/139/50/50，腰 88/50/50，手臂 25×5，腕部 pitch 与 yaw 为 5。

  — [g1_env_tracking_tennis.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/envs/g1_tracking/train/g1_env_tracking_tennis.py)；[g1_tracking_constants_tennis.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/envs/g1_tracking/g1_tracking_constants_tennis.py)
- **球拍安装**："we attach a tennis racket to the humanoid's right wrist using a 3D-printed connector and replace the right hand." 附录又写："A standard tennis racket is mounted to the robot's right end-effector using a 3D-printed adapter… the end-effector joint connectors are redesigned to improve structural stability during dynamic motions." — [arXiv HTML v1 §4.3、附录 B.2](https://arxiv.org/html/2603.12686v1)
- **真机感知**："we utilize an optical motion capture system. We attach multiple reflective markers to the robot base and model them as a rigid body to estimate its global 6D pose. The ball is covered with reflective tape and modeled as a passive reflective marker." 他们还在机身上加了漫反射表面："Light-diffuse surfaces are added to the robot body to improve motion capture system stability and eliminate spurious reflective areas." — [arXiv HTML v1 §4.3、附录 B.2](https://arxiv.org/html/2603.12686v1)
- **动捕规格与成本**（README 给复现者的说明）："A total of 50+ motion capture cameras"，"Camera resolution: 2048 × 2048, at 120 Hz"，"Motion capture area: 19 × 15 meters"。场地、相机、灯光等由第三方动捕服务商提供，"The experiment period lasted approximately 3 weeks, with a total rental cost of around 350k RMB (approximately 50k USD)." — [GitHub README](https://github.com/GalaxyGeneralRobotics/LATENT)
- **球速状态的估计**：球位置由动捕给出，速度用有限差分计算。为了抑制噪声，"we maintain a four-frame sliding window in both simulation and the real world, and use the averaged velocity within this window as the ball observation." — [arXiv HTML v1 §4.2](https://arxiv.org/html/2603.12686v1)
- **来球速度**：Figure 1(b) 的图注写机器人击打 "an incoming ball traveling at high speed (peak velocities > 15 m/s)"。 — [arXiv PDF v1](https://arxiv.org/pdf/2603.12686v1)

### Inferences
- 动捕以 120 Hz 输出，策略以 50 Hz 运行；4 帧滑窗如果按策略帧计算，大约是 80 ms 的平均窗口。论文没有说明滑窗按哪一种帧率计。
- 开源追踪器用 500 Hz 仿真，论文说网球任务用 2000 Hz。两个阶段的仿真频率看来不同：只有高层阶段要模拟球与拍、球与地的接触，才需要更细的步长。
- 高层策略依赖全局量：根节点全局位姿 $g_t$、球状态 $b_t$。真机上这些量完全来自外部动捕，所以论文的真机系统不是机载感知系统。

### Gaps
- 论文没有给出系统延迟的具体数值（只说在仿真里建模了 latency），也没有给出动捕到策略的链路延迟和掉帧率。
- GPU 型号没有写明。
- 真机上的推理硬件（机载算力还是外部电脑）没有说明。

## 3. 数据：「不完美的人类动作数据」具体指什么

### Takeaway
数据来自 5 名业余网球爱好者，在一块只有 3 m × 5 m 的光学动捕区里录制正手、反手、侧滑步、交叉步等基本动作片段，总共 5 小时，没有做任何剪辑或标注，再用 LocoMuJoCo 重定向到 G1。所谓「不完美」，论文给出两层含义。一是**不精确**：挥拍时手腕的动作采不准，跨本体重定向又把误差放大。二是**不完整**：数据只是一个个技能片段，不包含任何「如何用这些技能把球打回去」的任务知识。作者后来补充说，5 小时并不是最低需求，大约 1 小时可能就够。

### Cited Findings
- **来源与人数**："We invited five amateur tennis players to collect primitive skills commonly used in tennis, including forehand stroke, backhand stroke, lateral shuffle, crossover step and so on, within an optical motion capture system." — [arXiv HTML v1 §3.1](https://arxiv.org/html/2603.12686v1)
- **采集区域**："the system covers an effective area of only 3m×5m, which is more than 17× smaller than a full-size tennis court"。 — [arXiv HTML v1 §3.1](https://arxiv.org/html/2603.12686v1)
- **数据量与处理**："In total, we collect five hours of motion data, without performing any editing or annotation. After collection, we retarget the human motion to humanoid motion with LocoMuJoCo [1]." — [arXiv HTML v1 §3.1](https://arxiv.org/html/2603.12686v1)
- **「不完美」的两层定义**："❶ Imprecise. Due to the motion capture difficulty and cross-embodiment gap, the wrist motions during racket swinging are often imprecise. ❷ Incomplete. The motion data only provide priors about natural motor skills and do not contain any knowledge about how to utilize them for the tennis task." — [arXiv HTML v1 §1](https://arxiv.org/html/2603.12686v1)
- **为什么不直接采整场比赛**：网球涉及 "(i) large-scale human movements that span the half court, (ii) sustained multi-rally interactions, and (iii) subtle and highly precise wrist motions during ball striking"，动捕系统很难完整、精确地采下来。论文也提到从广播视频提取动作的 Vid2Player3D 管线太复杂，还需要外加残差力。 — [arXiv HTML v1 §1](https://arxiv.org/html/2603.12686v1)
- **重定向后的手腕数据不可用**："the retargeted wrist motions are highly inaccurate and cannot be directly utilized." — [arXiv HTML v1 §3.3.2](https://arxiv.org/html/2603.12686v1)
- **按人训练专家**：作者在 issue #5 回复："Our action dataset contains motion data from different players. We train a specialist for each player and distill their behaviors into a shared latent space."（2026-05-13） — [GitHub issue #5](https://github.com/GalaxyGeneralRobotics/LATENT/issues/5)
- **数据量下限**：作者在 issue #7 回复："I think five hours is not the minimum feasible amount of data; in fact, the data volume could be much smaller than that, for example, around one hour."（2026-07-01） — [GitHub issue #7](https://github.com/GalaxyGeneralRobotics/LATENT/issues/7)
- **已公开的数据**：仓库通过 Google Drive 发布了一小部分重定向后的 `.npz` 数据，目录结构为 `storage/data/mocap/Tennis/p1/…`，README 的示例文件名是 `High-Hit02_Tennis 001.npz`。追踪器的默认配置只用了 `Tennis/p1` 的 4 段动作：`Random_001_Tennis 001` 到 `Random_004_Tennis 001`。预处理脚本把动作重采样到 50 Hz 并重算速度；可选的 `--smooth_start_end` 用 OSQP 求解的 QP 逆运动学（带足部位姿约束和质心平衡约束）生成从默认姿态出发、走一到两步的过渡动作。 — [GitHub README](https://github.com/GalaxyGeneralRobotics/LATENT)；[g1_tracking_constants_tennis.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/envs/g1_tracking/g1_tracking_constants_tennis.py)

### Inferences
- 3 m × 5 m 的区域放不下真实的来回对打，录制时大概率没有真实来球，或者只是原地挥拍。论文没有写明录制时是否有球。
- 「不完美」在这里并不指动作物理不可行，或者需要人工清洗。论文的处理方式是先训练一个 RL 追踪器，把原始动作变成机器人可执行的技能（原文 "To transform noisy humanoid motion data to executable humanoid primitive skills"），物理可行性交给追踪器在仿真里消化。

### Gaps
- 片段数量、每类技能的时长分布、各球员的数据量都没有给出。
- 录制时球员是否持拍、拍子是否带标记点，论文没有说明。
- LocoMuJoCo 重定向的具体设置（比例缩放、手腕映射方式）没有说明。

## 4. 方法：潜在动作空间怎么构建、上下层如何分工、最终部署的是什么

### Takeaway
方法分三步。第一步，先用 Any2Track/OpenTrack 训练动作追踪器，训练时去掉右腕三个关节的控制信号，并对右腕施加随机扰动。第二步，用 DAgger 在线蒸馏，把追踪器压进一个条件 VAE 式的学生网络：后验编码器、解码器，以及一个可学习的、依赖状态的条件先验。第三步，冻结解码器和先验，训练高层策略。高层每步输出两部分：一部分是潜在残差动作，经过「潜在动作屏障」（LAB，用先验标准差做马氏距离式缩放，再接 tanh 限幅）后交给解码器，得到身体其余关节的 PD 目标；另一部分是右腕的直接修正指令。部署时这三个网络串联，都按 50 Hz 运行。

### Cited Findings
- **整体流程**：Figure 2 的图注是 "(a) We pre-train a motion tracker on collected imperfect human motion data. (b) We construct a correctable latent action space via online distillation. (c) We train a high-level policy to correct and compose latent actions for tennis task. (d) We transfer the policy to the real world via dynamics randomization and observation noise." — [arXiv PDF v1 Figure 2](https://arxiv.org/pdf/2603.12686v1)
- **追踪器**：沿用 Any2Track 的追踪框架。追踪器可以写成 $\pi_{\text{tracker}}(\hat a^{\text{body}}_t \mid s_t, \tilde s_{t+1})$。其中当前状态 $s_t$ 包括 "angular velocity, projected gravity, per-joint position, per-joint velocity, and last-frame action"，$\tilde s_{t+1}$ 是动作数据中下一帧的目标状态，$\hat a^{\text{body}}_t$ 是追踪器输出、送进 PD 控制器的关节动作。 — [arXiv HTML v1 §3.2.1](https://arxiv.org/html/2603.12686v1)
- **右腕做法**："we remove the control signals about right wrists (racket-holding) in $\hat a^{\text{body}}_t$ during training and apply additional random perturbations on the right wrist joints. The tracker needs to imitate the motions of the remaining joints against the unknown wrist disturbances." — [arXiv HTML v1 §3.2.1](https://arxiv.org/html/2603.12686v1)
- **右腕做法在代码中的实现**：被排除的关节是 `right_wrist_roll_joint`、`right_wrist_pitch_joint`、`right_wrist_yaw_joint` 三个。这三个关节的 PD 目标在**整个关节行程内均匀随机**采样（`target_range_scale=1.0`），每隔 U(0.5, 2.0) 秒重新采样一次。追踪奖励也排除了这三节 link。 — [g1_tracking_constants_tennis.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/envs/g1_tracking/g1_tracking_constants_tennis.py)；[g1_env_tracking_tennis.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/envs/g1_tracking/train/g1_env_tracking_tennis.py)
- **在线蒸馏的结构**：学生网络是带条件变分信息瓶颈的编码器–解码器。后验编码器 $\mathcal E(z^q_t \mid s_t, \tilde s_{t+1}) = \mathcal N(z^q_t; \mu^e, \sigma^e)$ 根据当前状态和目标给出潜变量 $z^q_t$ 的分布；解码器 $\mathcal D(\hat a^{\text{body}}_t \mid s_t, z^q_t)$ 把潜变量和状态映射回关节动作。 — [arXiv HTML v1 §3.2.2](https://arxiv.org/html/2603.12686v1)
- **蒸馏损失**：$\lambda_1, \lambda_2$ 是两项损失的权重，$\mathcal D_{\text{agg}}$ 是 DAgger 的聚合缓冲区（存学生访问到的状态 $s_t$ 与教师动作 $\hat a^{\text{body}}_t$），$a^{\text{body}}_t$ 是学生的输出。三个式子是：$\mathcal L = \lambda_1 \mathcal L_{\text{action}} + \lambda_2 \mathcal L_{\text{KL}}$ (1)；$\mathcal L_{\text{action}} = \mathbb E_{(s_t, \hat a^{\text{body}}_t) \sim \mathcal D_{\text{agg}}} \|\hat a^{\text{body}}_t - a^{\text{body}}_t\|^2$ (2)；$\mathcal L_{\text{KL}} = D_{\text{KL}}(\mathcal E(z^q_t \mid s_t, \tilde s_{t+1}) \,\|\, \mathcal P(z^p_t \mid s_t))$ (3)。蒸馏阶段仍保留右腕扰动，"so that the latent space becomes robust to such perturbations"。 — [arXiv HTML v1 §3.2.2](https://arxiv.org/html/2603.12686v1)
- **可学习的条件先验**：先验 $\mathcal P(z^p_t \mid s_t) = \mathcal N(\mu^p(s_t), \sigma^p(s_t))$ 只依赖当前状态，用来取代固定的单位高斯，"since the action distributions of different robot states differ significantly (e.g., lateral shuffle versus racket-swinging for ball striking)"。 — [arXiv HTML v1 §3.2.2](https://arxiv.org/html/2603.12686v1)
- **高层输入**：高层策略 $\pi_{\text{planner}}$ 的输入是当前机器人状态 $s_t$、根节点全局位姿 $g_t$ 和球状态 $b_t$。 — [arXiv HTML v1 §3.3](https://arxiv.org/html/2603.12686v1)
- **高层输出与修正机制**："we adopt a hybrid control approach [44]. The high-level policy simultaneously outputs $a^{\text{planner}}_t = [a^{\text{latent}}_t, a^{\text{correct}}_t]$, including latent actions and direct control commands for the right wrist." — [arXiv HTML v1 §3.3.2](https://arxiv.org/html/2603.12686v1)
- **潜在动作屏障（LAB）**：$\mu^p_t, \sigma^p_t$ 是先验在当前状态下的均值和标准差，$\lambda$ 是控制探索范围的缩放超参。最终的 PD 目标动作是 $a^{\text{full}}_t = [\mathcal D(s_t, \mu^p_t + \lambda \sigma^p_t \cdot \tanh(a^{\text{latent}}_t)), a^{\text{correct}}_t]$ (4)。论文的理由是："we observe that the prior's standard deviation $\sigma^p_t$ varies significantly across different states, as well as across different dimensions of the latent space. Thus, we design the barrier based on the Mahalanobis distance rather than the Euclidean distance"。 — [arXiv HTML v1 §3.3.3](https://arxiv.org/html/2603.12686v1)
- **要解决的失败模式**："the high-level policy may switch back and forth between different locomotion primitives while running toward the incoming ball, resulting in low-quality motions that nevertheless succeed in completing the task." — [arXiv HTML v1 §3.3.3](https://arxiv.org/html/2603.12686v1)
- **冻结**：Figure 2(c) 把高层策略框标为 "Learnable"，把 Prior、LAB、Decoder 所在的框标为 "Frozen"。Figure 2(b) 显示右腕扰动作用在 Roll、Pitch、Yaw 三个轴上。 — [arXiv PDF v1 Figure 2](https://arxiv.org/pdf/2603.12686v1)
- **Figure 4 的示意**：四个面板依次是 "(a) PPO (b) Residual Prior (c) AMP (d) LAB (Ours)"，图中文字标签依次为 "Hacking"、"Out-of-Distribution"、"Mode Collapse"、"Fit"，图例为 Latent Space、Skill Manifold、Exploration Area、Converged Area。 — [arXiv PDF v1 Figure 4](https://arxiv.org/pdf/2603.12686v1)

### Inferences
- 按标签顺序读，Figure 4 的意思是：纯 PPO 会钻奖励漏洞；无约束的「先验均值残差」会跑出技能流形；AMP 会模式坍缩；LAB 正好贴合技能流形。这是我根据 PDF 抽出的文字顺序做的对应，图本身没有逐一标注。
- 由式 (4) 和代码可推出维度划分：解码器输出 26 个关节（29 减去右腕 3 个），$a^{\text{correct}}_t$ 是 3 维的右腕指令。论文没有直接写出维度。
- 部署时是「高层 MLP + 冻结的先验网络 + 冻结的解码器」串联：先验只吃 $s_t$，解码器吃 $s_t$ 和潜变量。只要高层取确定性的均值动作，整条链就是确定性函数，可以导出成一个计算图。论文没有说明真机上是否合并成一个模型；开源的追踪器是用 `brax2onnx` 导出 ONNX 的。
- 「High-level action」的正则项（−5·10⁻³）惩罚 $a^{\text{latent}}_t$ 的大小，作用应与 LAB 相同，都是把采样压在先验均值附近。这是根据项名推断的。

### Gaps
- 潜变量维度、编码器、解码器、先验、高层网络的结构与宽度，$\lambda_1, \lambda_2$ 与 LAB 缩放系数 $\lambda$ 的取值，论文都没有给出。作者说先验的训练方法会和 DAgger 代码一起发布（issue #3），但之后又表示不再开源。 — [GitHub issue #3](https://github.com/GalaxyGeneralRobotics/LATENT/issues/3)
- $a^{\text{correct}}_t$ 是绝对关节目标，还是相对某个基准的偏移，论文没有说明。
- 高层策略的完整观测清单没有列出。Figure 2(d) 的观测噪声框列有 Joint Pos & Vel、Root Rotation、Ball Pos & Vel、Racket Position、Root Pos & Vel 和省略号，暗示观测里包含球拍位置和根节点速度，但这只是图上的标签。

## 5. 任务学习：奖励、回合设定、课程、域随机化、训练阶段与算力

### Takeaway
高层任务的设定是：机器人在场地上随机位置以准备姿态出生，每个回合要连续回击 8 个球，每 2 秒发一个，初始位置和速度各不相同。奖励分三类。任务奖励有接近来球（+10，作者说明是球拍中心靠近来球）、击球成功（+200）、落点（+30）。正则项里除了各种惩罚，还有几个正向的塑形项：过网高度（+100）、球速约束（+50）、拍速约束（+50）、骨盆朝前（+1.0）。终止项有摔倒与漏球（各 −200）、触网、出界、击球方式违规（各 −50）。论文没有描述课程学习。域随机化覆盖机器人与网球两方面，观测加了均匀噪声、掉帧和延迟。高层阶段的训练时长和样本量没有公开；开源追踪器的默认配置是 32768 个并行环境、30 亿环境步。

### Cited Findings
- **回合设定**："At the beginning of each episode, the humanoid robot is randomly initialized at a position on the court in a ready pose. In each episode, the robot is required to consecutively return eight tennis balls to the target location, each initialized with different positions and velocities… The incoming balls are launched every 2 seconds." Figure 3 画出了生成的来球轨迹，以及发球点与落点的俯视分布。 — [arXiv HTML v1 §3.3.1](https://arxiv.org/html/2603.12686v1)；[arXiv PDF v1 Figure 3](https://arxiv.org/pdf/2603.12686v1)
- **奖励表 Table 1**（按 HTML 表格结构逐行还原，分组照原表）：
  - **Task**：Approach to ball 10.0；Ball landing 30.0；Hit success 200.0
  - **Regularization**：High-level action −5·10⁻³；Torque penalty −2·10⁻⁵；Lower body action rate −1.0；Whole body action rate −0.5；Racket acceleration −1·10⁻⁶；Joint smoothness −2·10⁻⁶；Correction action −5.0；Correction action rate −1.0；Wrist torque −4·10⁻⁵；Wrist joint smoothness −4·10⁻⁶；Joint position limit −10.0；Joint velocity limit −5.0；Self-collision −10.0；Net clearance 100.0；Ball velocity constraint 50.0；Racket velocity constraint 50.0；Pelvis facing forward 1.0
  - **Termination**：Fall −200.0；Miss ball −200.0；Ball-net collision −50.0；Ball out of bounds −50.0；Stroke style violation −50.0

  — [arXiv HTML v1 Table 1](https://arxiv.org/html/2603.12686v1)
- **作者对两个奖励项的补充说明**：
  - Approach to ball："This reward encourages the center of the robot's racket to move closer to the incoming tennis ball."（issue #7，2026-06-30） — [GitHub issue #7](https://github.com/GalaxyGeneralRobotics/LATENT/issues/7)
  - Stroke style violation：提问者问它是否指「根据球的位置，规定机器人只能用拍子的某一面击球」，作者答「是的，非常正确」（issue #8，2026-08-01）。 — [GitHub issue #8](https://github.com/GalaxyGeneralRobotics/LATENT/issues/8)
- **动力学随机化 Table 2**：
  - **机器人**：足底摩擦 U(1.0, 2.5)；关节摩擦 ×U(0.75, 1.25)；电枢惯量 ×U(1.0, 1.05)；本体质量 ×U(0.75, 1.25)；本体质心 U(−0.05, 0.05)；球拍质心 U(−0.1, 0.1)；球拍质量 ×U(0.8, 1.2)
  - **网球**：质量 ×U(0.95, 1.05)；球地恢复系数 U(0.71, 0.79)；球地切向阻尼 U(0.4, 0.7)；空气阻力系数 U(0.01, 0.04)
  - **空气阻力模型**：$\boldsymbol f_{air} = -k\, m\, \boldsymbol v\, \|\boldsymbol v\|$，其中 $k$ 是阻力系数，$m$ 是物体质量，$\boldsymbol v$ 是物体速度。论文说："we found that sufficient domain randomization in dynamics enables effective sim-to-real transfer"，不依赖精确的系统辨识。

  — [arXiv HTML v1 §4.1、Table 2](https://arxiv.org/html/2603.12686v1)
- **观测噪声**："We add uniform noise, frame-level dropouts, and latency in the policy observations." 球速取 4 帧滑窗平均（见第 2 节）。 — [arXiv HTML v1 §4.2](https://arxiv.org/html/2603.12686v1)
- **开源追踪器的训练配置**（代码事实，属于第一阶段，不是高层阶段）：
  - PPO 参数：`num_timesteps=3_000_000_000`，`num_envs=32768`，`learning_rate=3e-4`，`entropy_cost=0.01`，`discounting=0.97`，`unroll_length=20`，`batch_size=1024`，`num_minibatches=32`，`num_updates_per_batch=4`，`clipping_epsilon=0.2`，`gae_lambda=0.95`，`max_grad_norm=1.0`。
  - 网络：actor 与 critic 都是 MLP (512, 512, 256, 256, 128)，critic 用特权观测（非对称 actor-critic）。
  - 回合与终止：回合长 1000 步；根节点高度低于 0.3 或刚体位置偏差超过 0.5 时终止。
  - 推搡扰动：间隔 5–10 s，幅值范围 0.1–1.0。
  - 观测噪声：关节位置 ±0.03，关节速度 ±1.5，重力 ±0.05，陀螺仪 ±0.2。
  - 奖励计算：`reward = clip(sum(weighted terms) * dt, max=10000)`，即加权和要乘以控制周期 dt。

  — [g1_env_tracking_tennis.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/envs/g1_tracking/train/g1_env_tracking_tennis.py)
- **追踪器奖励权重**（代码）：追踪项有 rigid_body_pos_tracking_upper 1.0 / lower 0.5、rot 0.5、linvel 0.5、angvel 0.5、joint_pos 0.75、joint_vel 0.5、roll_pitch 1.0、root_linvel 1.0、root_angvel 1.0、root_height 1.0、feet_height 1.0、feet_pos 2.1、feet_rot 1.0。正则与终止项有 action_rate −0.5、torque −2e-5、smoothness −1e-6、dof_pos_limit −10、dof_vel_limit −5、collision −10、termination −200。 — [g1_env_tracking_tennis.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/envs/g1_tracking/train/g1_env_tracking_tennis.py)
- **追踪器的域随机化**（代码）：
  - 地面摩擦 U(0.4, 1.5)；关节摩擦 ×U(0.75, 1.25)；电枢 ×U(1.0, 1.05)。
  - 质心平移 U(−0.15, 0.15)（代码注释写 ±0.05）；各 link 质量 ×U(0.75, 1.25)（注释写 0.9–1.1）；躯干加减质量 U(−1, 1)。
  - 初始关节位置偏移 ±0.05；Kp、Kd 各 ×U(0.75, 1.25)。
  - 随机力注入（RFI）：力矩噪声为力矩上限的 0.1 倍，再乘 U(0.5, 1.5)。

  — [domain_randomize_tracking.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/dr/domain_randomize_tracking.py)
- **阶段二的验收**：作者说 "Evaluating whether the Stage-2 training is truly qualified is indeed a relatively difficult question… the evaluation may mainly depend on the performance of the Stage-3 high-level policy."（issue #7） — [GitHub issue #7](https://github.com/GalaxyGeneralRobotics/LATENT/issues/7)

### Inferences
- 一个回合 8 个球、间隔 2 秒，回合长度大约 16 秒，在 50 Hz 下约 800 个控制步。这是根据回合设定计算的，论文没有写回合步数。
- 奖励结构是「稠密塑形 + 大额事件奖励 + 终止重罚」：接近来球是逐步的稠密项，击球成功和落点是事件奖励，过网高度、球速与拍速约束是强塑形项。它不是只看输赢的稀疏奖励。
- 追踪器里的正则权重（力矩 −2e-5、关节限位 −10/−5、碰撞 −10、终止 −200）和 Table 1 的对应项数值完全相同，说明高层阶段很可能沿用同一套代码约定。若高层奖励也乘 dt=0.02，Table 1 的数值就是「每秒」量级，例如每次击球成功实得约 4。这一点是推断，论文没有写。
- 「Termination」一类的五项（摔倒、漏球、触网、出界、击球方式违规）很可能会直接结束回合。论文只说是 "Termination" 类型，没有写明。
- $\boldsymbol f_{air} = -k m \boldsymbol v \|\boldsymbol v\|$ 的量纲要求 $k$ 的单位是 1/m。论文没有给单位。

### Gaps
- 每个奖励项的公式、核函数宽度和触发条件（例如 Ball velocity constraint 约束的是回球速度的什么范围）都没有给出。
- 来球分布的数值范围（发球点、速度、落点区域）和目标落点如何选取都没有给出，只有 Figure 3 的可视化。
- 论文没有提到课程学习或难度调度；作者回复里也没有涉及。
- 高层阶段的环境数、样本数、训练时长和 GPU 小时都没有公开。issue #8 有人追问计算资源，截至抓取时作者没有回答。
- 观测噪声的幅值、掉帧概率和延迟分布都没有给出。

## 6. 结果：指标、基线、消融

### Takeaway
仿真里做了 10,000 次试验。LATENT 的成功率（回球落点距目标 2.5 m 以内）在正手、反手、前场、后场四个场景分别是 96.52%、82.10%、86.35%、89.80%，明显高于 PULSE（71.85%/63.38%/74.52%/72.94%）、ASE 和 AMP（41.32%/36.81%/49.48%/41.73%）。纯 PPO 和 MotionVAE 都没有收敛。消融中，去掉右腕修正让成功率下降 11–14 个百分点；去掉 LAB 后成功率只下降 1.6–5.1 个百分点，但动作抖动和力矩明显上升。真机上做了 20 回合人机对拉，成功判据放宽为「落在对方场内」：正手 90.90%、反手 77.78%。去掉球的动力学随机化后成功率只剩 14–29%，去掉球的观测噪声后反手为 0%。

### Cited Findings
- **仿真指标定义**：
  - "Success Rate (SR) records the percentage of trials that humanoids successfully return an incoming tennis ball to within 2.5 meters of the target location."
  - DE 是落点与目标之间的平均距离。
  - Smth 是各关节加速度的平均值，衡量动作是否自然、平稳。
  - Torque 是各关节力矩的平均值。
  - 结果取 10,000 次试验的平均。

  — [arXiv HTML v1 §5.1](https://arxiv.org/html/2603.12686v1)
- **基线定义**：
  - PPO："without any human motion prior"。
  - MotionVAE：Vid2Player3D 的做法，训练运动学 VAE，再接一个解耦的追踪器。
  - AMP：对抗式动作先验。
  - ASE：对抗式技能嵌入。
  - PULSE："we strictly follow the original paper's procedure to construct and sample from the latent space and do not apply any wrist corrections"。

  — [arXiv HTML v1 §5.1.3](https://arxiv.org/html/2603.12686v1)
- **Table 3（仿真，各格为 SR↑ / DE↓ / Smth↓ / Torque↓）**：

  | 方法 | 正手 | 反手 | 前场 | 后场 |
  |---|---|---|---|---|
  | PPO | N/A | N/A | N/A | N/A |
  | MotionVAE | N/A | N/A | N/A | N/A |
  | AMP | 41.32 / 4.71 / 46.52 / 13.79 | 36.81 / 5.22 / 37.68 / 15.74 | 49.48 / 4.20 / 36.16 / 18.26 | 41.73 / 4.85 / 41.77 / 19.20 |
  | ASE | 63.47 / 3.62 / 38.91 / 11.84 | 55.22 / 4.01 / 31.75 / 12.92 | 71.36 / 3.28 / 30.84 / 14.05 | 68.59 / 3.90 / 35.12 / 15.27 |
  | PULSE | 71.85 / 3.01 / 32.44 / 9.76 | 63.38 / 3.15 / 29.60 / 10.83 | 74.52 / 2.97 / 28.11 / 12.01 | 72.94 / 3.02 / 31.27 / 13.44 |
  | LATENT | 96.52 / 1.32 / 25.61 / 7.40 | 82.10 / 1.89 / 27.76 / 7.71 | 86.35 / 1.73 / 25.51 / 7.47 | 89.80 / 1.55 / 27.20 / 7.60 |

  "N/A" 的含义是 "indicates that the method fails to converge"。 — [arXiv HTML v1 Table 3](https://arxiv.org/html/2603.12686v1)
- **Table 4（消融，指标同上）**：

  | 方法 | 正手 | 反手 | 前场 | 后场 |
  |---|---|---|---|---|
  | w/o Corr. | 82.36 / 3.41 / 26.72 / 8.85 | 68.94 / 3.03 / 29.55 / 8.92 | 74.21 / 3.18 / 26.86 / 9.64 | 79.05 / 3.52 / 29.94 / 9.38 |
  | w/o LAB | 93.12 / 2.17 / 37.64 / 12.53 | 76.96 / 2.21 / 31.77 / 12.11 | 84.73 / 1.96 / 30.59 / 10.94 | 87.44 / 2.05 / 32.08 / 13.62 |
  | LATENT | 96.52 / 1.32 / 25.61 / 7.40 | 82.10 / 1.89 / 27.76 / 7.71 | 86.35 / 1.73 / 25.51 / 7.47 | 89.80 / 1.55 / 27.20 / 7.60 |

  两种消融的定义：w/o Corr. 是 "We train a whole-body motion tracker, including the right wrist joints, and then distill it to a latent space for all joints. The high-level policy is not allowed to correct the right wrist actions"；w/o LAB 是 "allow the high-level policy to output residual latent actions in an unconstrained manner"。 — [arXiv HTML v1 Table 4、§5.2](https://arxiv.org/html/2603.12686v1)
- **真机设置**："We conduct 20 consecutive human-robot rally matches… with randomized initial positions and velocities of the ball." 成功判据："due to the sim-to-real gap, we observe that the landing accuracy on the real-world performance is relatively low. Therefore, we consider a trial successful if the robot successfully returns the ball within the opponent's court boundaries." 真机对照组只针对球：w/o DR 去掉球的全部动力学随机化，w/o ON 去掉球的全部观测噪声。 — [arXiv HTML v1 §5.3](https://arxiv.org/html/2603.12686v1)
- **Table 5（真机，各格为 SR↑ / DE↓）**：

  | 方法 | 正手 | 反手 | 前场 | 后场 |
  |---|---|---|---|---|
  | w/o DR | 16.67% / 5.60 | 25.00% / 4.57 | 28.57% / 3.59 | 14.29% / 6.23 |
  | w/o ON | 50.00% / 3.28 | 0.00% / N/A | 28.57% / 3.69 | 37.50% / 3.97 |
  | LATENT | 90.90% / 3.15 | 77.78% / 3.89 | 88.89% / 3.57 | 81.82% / 3.80 |

  — [arXiv HTML v1 Table 5](https://arxiv.org/html/2603.12686v1)
- **附录补充**：
  - 仿真中两台机器人自对弈，"able achieve up to 25 consecutive rallies"，统计了 50 局随机比赛中连续回合数的分布（Figure 6）。
  - 骨盆位置热力图分别累计了 8、16、80、400 次连续回球，显示机器人能覆盖大片场地、主动回位。

  — [arXiv HTML v1 附录 A](https://arxiv.org/html/2603.12686v1)

### Inferences
- **消融的量级**：
  - 去掉右腕修正：成功率分别下降 14.16、13.16、12.14、10.75 个百分点，DE 大约从 1.3–1.9 m 升到 3.0–3.5 m。这是对任务表现影响最大的设计。
  - 去掉 LAB：成功率只下降 1.6–5.1 个百分点；正手的 Smth 从 25.61 升到 37.64（约 +47%），Torque 从 7.40 升到 12.53（约 +69%）。LAB 主要改善动作质量和硬件安全。
- **两种成功率不能直接比较**：仿真 SR 是「距目标 2.5 m 以内」，真机 SR 是「落在对方场内」，判据不同。媒体常引用的「96.5%」是仿真正手 SR，「90.9%」是真机正手 SR。
- **真机样本量**：LATENT 的四个真机百分比与小分母吻合：正手 90.90% ≈ 10/11，反手 77.78% = 7/9，合计 17/20；前场 88.89% = 8/9，后场 81.82% = 9/11，合计也是 17/20。这与「20 回合」一致，总体成功率约 85%。这是我对百分比反推的结果，论文没有给出次数。照此推算，每个格子只有 9–11 次试验，统计不确定性很大。
- **AMP 的位置**：AMP 在这个任务上并不是零，SR 有 37–49%，但明显不如 latent 方法。纯 PPO 则完全不收敛。

### Gaps
- 论文没有给出真机试验的总球数、每格的分母，也没有置信区间。
- 没有报告摔倒率、平均连续拍数、人机对拉的最长回合等指标；只有仿真自对弈的「最多 25 拍」。
- 基线的调参力度（例如 AMP、ASE 的权重搜索）没有说明。
- 论文没有报告各方法的训练曲线和样本效率对比。

## 7. 局限、失败模式，以及作者对「从零训练为何失败」的说法

### Takeaway
论文自己承认三点局限：真机依赖外部动捕，需要主动视觉替代；任务只是把随机来球打到目标点，和真正的双人比赛不同，要达到职业水平可能需要多智能体或自对弈训练；真机落点精度较低，所以把成功判据放宽为「落在场内」。至于从零训练为何失败，论文的解释是：人形机器人自由度高，从零学习样本效率低、动作不自然；在这个任务上 PPO 根本不收敛。运动学 VAE 加追踪器的方案会累积误差、导致摔倒；对抗式方法（AMP、ASE）难以平衡任务完成与先验约束。

### Cited Findings
- **局限一，依赖动捕**："the proposed method relies on a motion capture system for real-world deployment. Incorporating active vision could help alleviate this limitation." — [arXiv HTML v1 §6](https://arxiv.org/html/2603.12686v1)
- **局限二，任务不是真实比赛**："the current task formulation focuses on returning randomly initialized incoming balls to target locations, which still differs from a real two-player tennis match. Achieving a level of performance comparable to professional human players may require introducing a multi-agent training framework." 附录又提出可以用 NFSP 等自对弈或多智能体 RL 继续迭代。 — [arXiv HTML v1 §6、附录 A.2](https://arxiv.org/html/2603.12686v1)
- **局限三，真机落点精度低**："due to the sim-to-real gap, we observe that the landing accuracy on the real-world performance is relatively low." — [arXiv HTML v1 §5.3.2](https://arxiv.org/html/2603.12686v1)
- **从零训练为何失败**：
  - 相关工作部分："Due to the high degrees of freedom (DoFs) of humanoid robots, learning skills from scratch often leads to low RL sampling efficiency and unnatural motions."
  - 实验部分："For vanilla PPO, it is extremely difficult to learn tennis skills from scratch without any motion prior." PPO 在 Table 3 中为 N/A，即没有收敛。

  — [arXiv HTML v1 §2.1、§5.1.4](https://arxiv.org/html/2603.12686v1)
- **MotionVAE 为何失败**："Low-quality motions generated by the motion generator can make accurate tracking difficult, which in turn further degrades the quality of the autoregressively generated kinematic motions. Such accumulated errors can quickly cause the robot to lose balance and fall." Vid2Player3D 靠残差力和不现实的物理假设才绕开这个问题，"the requirement of real-robot deployment prevents us from adopting such assumptions." — [arXiv HTML v1 §5.1.4](https://arxiv.org/html/2603.12686v1)
- **AMP、ASE、PULSE 为何较差**："For AMP and ASE, we found that these adversarial learning-based methods struggle to strike a balance between task completion and adherence to the motion prior. For PULSE… its approach to constructing and utilizing the latent action space leads to lower-quality sampled actions. Moreover, the absence of wrist-level correction further degrades its task completion performance." — [arXiv HTML v1 §5.1.4](https://arxiv.org/html/2603.12686v1)
- **高层策略钻空子**：没有约束时，"the high-level policy can easily exploit this space during RL training, sampling suboptimal actions and composing them into unnatural, jittery motion sequences." — [arXiv HTML v1 §3.3.3](https://arxiv.org/html/2603.12686v1)
- **真机对照组的失败**：去掉球的动力学随机化后，四个场景的成功率只有 14.29%–28.57%；去掉球的观测噪声后，反手成功率为 0.00%。 — [arXiv HTML v1 Table 5](https://arxiv.org/html/2603.12686v1)
- **公开演示中的摔倒（二手）**：2026-08-22 第二届世界人形机器人运动会开幕式的网球表演中，机器人「中途摔倒后，又迅速起身继续比赛」。 — [新京报](https://www.bjnews.com.cn/detail/1787747365129348.html)

### Inferences
- 论文把「为什么从零失败」主要归因于探索：高维动作空间里，没有先验很难偶然碰到击球所需的协调动作。论文没有专门做奖励稀疏性的对比实验；它的奖励本身已经相当稠密（见第 5 节），PPO 仍然失败，说明光靠奖励塑形不足以替代动作先验。这是推断，论文只报告了 PPO 不收敛，没有单独分析原因。

### Gaps
- 论文没有系统列出失败案例（漏球类型、摔倒场景）；项目页也没有失败视频。
- 没有报告更换球员、更换球速时的泛化边界。

## 8. 二手报道与作者渠道补充的信息（并标出与论文冲突之处）

### Takeaway
媒体报道的数字多数能在论文里找到对应：90.9% 是真机正手成功率，96.5% 是仿真正手成功率。但有几条说法与论文冲突或属于误读：「机器人只用 5 小时学会打网球」把 5 小时动捕数据误读成训练时间；「双目视觉 0.1 秒锁定时速 50 公里的来球」「身高约 1.75 米」与论文不符，论文用的是外部光学动捕和 Unitree G1。作者渠道（GitHub issue 回复）提供了论文里没有的关键细节。2026-08 银河通用在世界人形机器人运动会开幕式上做了公开网球表演，但表演用的是哪台机器人、是否就是论文里的策略，报道并不清楚。

### Cited Findings
- **银河通用官方发布（经 IT之家转述）**：IT之家 2026-03-17 报道："银河通用 3 月 15 日推出全球首个面向复杂网球对抗的人形机器人全身实时智能规控算法"；"该机器人身高约 1.75 米，搭载 LATENT 智能规控算法"；"双目视觉系统可在 0.1 秒内锁定时速超 50 公里的来球"；"实测正手击球成功率达 90.9%，可稳定完成 20 轮以上连续对拉"。 — [IT之家](https://www.ithome.com/0/929/741.htm)
- **北京青年报（清华新闻网转载，2026-03-18/19）**：报道说银河通用在官方微博发布了这项成果，称这是与清华联合提出的研究；机器人可与不同水平的对手完成「长达数分钟的多回合对拉」，「毫秒级内完成判断、调整和响应」。文中有「全球首个」的说法，没有给出任何论文数字。 — [清华新闻（转北京青年报）](https://www.tsinghua.edu.cn/info/1182/124748.htm)
- **Interesting Engineering（2026-03-20，Jijo Malayil）**：标题是 "Humanoid robot masters tennis with 96.5% accuracy using simplified human motion"。正文正确指出系统依赖动捕，主动视觉是未来工作。 — [Interesting Engineering](https://interestingengineering.com/ai-robotics/china-ai-framework-humanoid-robot-tennis)
- **IEEE Spectrum Video Friday（转载页日期 2026-03-21）**：收录了 LATENT，只有摘要式介绍。 — [Robotics Center 转载](https://www.roboticscenter.ai/news/digest/2026-03-21-video-friday-humanoid-learns-tennis-skills-playing-humans/)
- **「5 小时学会打网球」类误读**：西班牙语、葡萄牙语媒体的标题有 "aprendió a jugar tenis en 5 horas"（metro.pr，2026-04-13）和「5 小时学会、回击 96.5% 的球」（canal26，2026-09-13）。 — [metro.pr](https://www.metro.pr/tecnologia/2026/04/13/el-nuevo-federer-el-robot-chino-que-aprendio-a-jugar-tenis-en-5-horas-y-no-comete-errores/)；[canal26](https://www.canal26.com/tecnologia/2026/09/13/un-robot-humanoide-chino-aprendio-a-jugar-al-tenis-en-solo-5-horas-logro-devolver-el-965-de-las-pelotas/)；论文原文是 "we collect five hours of motion data"（[arXiv HTML v1 §3.1](https://arxiv.org/html/2603.12686v1)）
- **RoboPapers 播客 Ep#80（2026-05-14）**：嘉宾是共同一作 Haofei Lu 和 Yunrui Lian，主持人 Chris Paxton，描述中还列了 Jiafei Duan。文字版节目说明没有超出论文的技术细节。 — [RoboPapers](https://robopapers.substack.com/p/ep80-latent-learning-athletic-humanoid)
- **世界人形机器人运动会开幕式表演（2026-08-22，国家速滑馆「冰丝带」）**：凤凰网大风号文章写道："现场三轮对拉中，「银河·星仔」每轮一来一回都超过20次；在与郑洁的单打展示里，正手、反手、底线移动和连续回球都被放进了一个不断变化的真实对抗过程"，并称背后是 LATENT。新京报报道，银河星仔与郑洁进行了单打，还参与了人机混双，中途摔倒后起身继续；同一篇报道称这些能力由「银河星脑（AstraBrain）」驱动。 — [凤凰网（大风号自媒体）](https://tech.ifeng.com/c/8vp1uy378Q1)；[新京报](https://www.bjnews.com.cn/detail/1787747365129348.html)
- **银河通用的双足机器人 ET-1**：2026-08-19 世界机器人大会上首次发布，新京报称它「目前正在学习打网球等复杂运动」，支撑能力的是基础模型 AstraBrain WBC。 — [新京报](https://m.bjnews.com.cn/detail/1787138055129525.html)
- **作者在 GitHub 补充的细节**（一手、非论文）：每名球员训练一个专家追踪器，再蒸馏进共享潜空间（#5）；Approach to ball 是球拍中心靠近来球（#7）；数据量约 1 小时也可能够用（#7）；Stroke style violation 指按球的位置规定用拍子的哪一面击球（#8）；开源的追踪器可以不经蒸馏直接上真机（#4）；近期不再开源（#6）。 — [issue #4](https://github.com/GalaxyGeneralRobotics/LATENT/issues/4)；[issue #5](https://github.com/GalaxyGeneralRobotics/LATENT/issues/5)；[issue #6](https://github.com/GalaxyGeneralRobotics/LATENT/issues/6)；[issue #7](https://github.com/GalaxyGeneralRobotics/LATENT/issues/7)；[issue #8](https://github.com/GalaxyGeneralRobotics/LATENT/issues/8)

### Inferences
- IT之家的「双目视觉 0.1 秒锁定来球」「身高约 1.75 米」与论文直接矛盾：论文的真机感知是外部光学动捕，并把依赖动捕列为局限；本体是 Unitree G1，论文没写身高。G1 通常标称约 1.3 m，但本资料卷没有核实这一点。这两条可能来自银河通用宣传稿里关于其他机型或未来版本的描述，也可能是媒体混淆。引用时应以论文为准。
- 「20 轮以上连续对拉」出自官方宣传和 8 月的表演，论文里能对应的只有「仿真自对弈最多 25 拍」，以及真机 20 回合中每球的成功率。论文没有报告真机最长连续拍数。
- 8 月表演的「银河星仔」是不是 G1，用的是不是论文版策略，现有报道无法确认。不应把表演当作论文结果的复现。

### Gaps
- 没有直接读到银河通用的官方微博、微信公众号原文，所以「1.75 米」「双目视觉」的原始出处无法确认。
- 没有检索到机器之心、量子位的专门报道，也没有找到知乎上有实质技术内容的讨论。
- RoboPapers 的视频与音频内容没有看，可能包含训练时长、算力等口头信息。

## 9. 与 T1 羽毛球课程项目相关的论文细节（只摘录事实，不展开适用性分析）

### Takeaway
与项目最相关的几点是：LATENT 的最终控制器是「高层策略 + 冻结先验 + 冻结解码器」的串联，输出 50 Hz 的 PD 关节目标，可以写成确定性函数。它在任务层用的是稠密、多项塑形的奖励，不是输赢稀疏奖励，每个回合给 8 次击球机会。它的数据量（5 小时，作者认为 1 小时也可能够）比项目的 52 秒多两个数量级。最影响任务成功率的设计是「把持拍腕从先验里剥离、交给高层直接修正」。

### Cited Findings
- **控制接口**：高层与低层都是 50 Hz，输出 PD 目标，形式为式 (4)：$a^{\text{full}}_t = [\mathcal D(s_t, \mu^p_t + \lambda\sigma^p_t \tanh(a^{\text{latent}}_t)), a^{\text{correct}}_t]$。 — [arXiv HTML v1 §3、§3.3.3](https://arxiv.org/html/2603.12686v1)
- **持拍腕的处理**：追踪器和潜空间都不控制右腕 roll/pitch/yaw，训练时这三个关节在整个行程内随机扰动，由高层直接输出修正。去掉这一设计（w/o Corr.）后，仿真成功率下降 10.75–14.16 个百分点。 — [arXiv HTML v1 §3.2.1、Table 4](https://arxiv.org/html/2603.12686v1)；[g1_env_tracking_tennis.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/envs/g1_tracking/train/g1_env_tracking_tennis.py)
- **奖励与回合设计**：每个回合 8 个球、每 2 秒一个；接近来球是稠密奖励（球拍中心靠近球）；击球成功 +200、落点 +30、过网高度 +100、球速与拍速约束各 +50；摔倒、漏球 −200；击球方式违规 −50（按球的位置规定拍面）。 — [arXiv HTML v1 §3.3.1、Table 1](https://arxiv.org/html/2603.12686v1)；[issue #7](https://github.com/GalaxyGeneralRobotics/LATENT/issues/7)；[issue #8](https://github.com/GalaxyGeneralRobotics/LATENT/issues/8)
- **AMP 基线的成绩**：在同样的网球任务上，AMP 的仿真 SR 为 36.81–49.48%，LATENT 为 82.10–96.52%，纯 PPO 不收敛。 — [arXiv HTML v1 Table 3](https://arxiv.org/html/2603.12686v1)
- **数据规模**：论文用了 5 小时、5 名球员的数据，按球员分别训练专家追踪器后再蒸馏；作者认为约 1 小时也可能够用。 — [arXiv HTML v1 §3.1](https://arxiv.org/html/2603.12686v1)；[issue #5](https://github.com/GalaxyGeneralRobotics/LATENT/issues/5)；[issue #7](https://github.com/GalaxyGeneralRobotics/LATENT/issues/7)
- **追踪器的动作参数化**：输出是相对参考动作关节角的偏移，`action_scale=1.0`；回合长 1000 步；带推搡扰动和观测噪声。 — [g1_env_tracking_tennis.py](https://github.com/GalaxyGeneralRobotics/LATENT/blob/master/latent_mj/envs/g1_tracking/train/g1_env_tracking_tennis.py)
- **球状态观测**：球速取 4 帧滑窗平均，仿真和真机做法一致；球的动力学随机化包括质量、恢复系数、切向阻尼和空气阻力系数。真机上去掉球的随机化或球的观测噪声，成功率都会大幅下降。 — [arXiv HTML v1 §4.1–4.2、Table 5](https://arxiv.org/html/2603.12686v1)
- **对称对打**：同一策略的两个实例在仿真里自对弈，最多 25 拍。 — [arXiv HTML v1 附录 A.2](https://arxiv.org/html/2603.12686v1)
- **论文引用的两篇人形羽毛球工作**：[14] Liu et al. 2025 "Humanoid whole-body badminton via multi-stage reinforcement learning"（arXiv 2511.11218）；[3] Chen et al. 2026 "Learning human-like badminton skills for humanoid robots"（arXiv 2602.08370）。论文认为这类工作 "often lack highly dynamic motions, agile body coordination, or rapid reaction"。 — [arXiv HTML v1 §2.2、参考文献](https://arxiv.org/html/2603.12686v1)

### Inferences
- 项目要求提交一个 TorchScript 模型、做确定性推理。这与 LATENT 的结构不冲突：高层取均值动作，先验取 $\mu^p_t$ 和 $\sigma^p_t$，经 tanh 缩放后进解码器，整条链没有采样，可以合并成一个前向图。这是推断，论文没有讨论导出方式。
- 规模对比：52 秒约为 1 小时的 1/69，约为 5 小时的 1/346。LATENT 的潜空间只能覆盖追踪器学会的动作范围，LAB 又把探索限制在先验附近。数据很少时，可组合的技能流形会很窄。这只是规模上的提示，没有实验证据。
- 项目基线只用 ±10 的输赢稀疏奖励。LATENT 的奖励表在每一个击球环节都给了中间信号（靠近、击中、过网、落点、拍速与球速），在这一点上与项目基线差别最大。论文没有做奖励稀疏性的消融，所以「稠密奖励对它有多重要」无法从论文得出定量结论。

### Gaps
- 论文没有涉及低自由度手腕、轻量羽毛球（空气阻力占主导）或更高来球频率的情形，这些需要另行研究，超出本资料卷范围。
- 高层策略的网络规模、观测维度、训练样本量都没有公开，无法直接估算在课程算力下复现的成本。
