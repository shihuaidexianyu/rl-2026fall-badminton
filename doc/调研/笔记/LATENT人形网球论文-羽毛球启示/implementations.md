# 可复用的开源实现：动作先验（AMP 系）、潜空间技能与动作跟踪——面向 Isaac Lab 2.3.2 / Isaac Sim 5.1.0 / RSL-RL 3.1.2

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../LATENT-人形网球论文-羽毛球启示.md)。数据时长不是可行性的充分判据；当前项目不采用人类动作先验。

核对时间 2026-11-03。版本、许可证、日期取自 GitHub API、按 tag 读取的源码和发布说明；「最近提交」指默认分支最新 commit 的提交日期；GitHub 许可证字段显示 `NOASSERTION` 表示 GitHub 没能识别出标准许可证，不等于没有许可证文件。

## 问题 1：各仓库的地址、许可、活跃度、支持版本、开箱机器人、动作数据格式与已知移植问题

### Takeaway
Isaac Lab 2.3.2 + RSL-RL 3.x 这条栈上**没有官方 AMP**：Isaac Lab 自带的 humanoid_amp 只配 skrl，而且要求逐 body 的姿态和速度；在 RSL-RL 上跑 AMP 的现成代码是社区的（`zitongbai/legged_lab` 已适配 Isaac Lab 2.3.2，配套 RSL-RL fork 版本号 3.2.0；`gbionics/amp-rsl-rl` 要求 rsl-rl-lib>=3.0.0）。动作跟踪方面，BeyondMimic（Isaac Lab 2.1.0）已于 2026-10-16 归档，后续维护转到不基于 Isaac Sim 的 mjlab。ProtoMotions 只有 v3.1 标注测试过 Isaac Lab 2.3.0，main 已转向 Isaac Lab 3.0。LATENT 只放出了基于 MuJoCo/MJX + Brax 的跟踪代码和部分数据，分层部分尚未发布，且仓库没有声明许可证。开箱支持 Booster T1 的只找到基于 mjlab（MuJoCo）的社区仓库 `66Leslie/booster-mjlab`。

### Cited Findings

#### 总表（事实部分；「能否直接用我们的数据」放在 Inferences）

| 仓库 | 许可（GitHub 识别） | 最近提交 / 最新发布 | 仿真器与版本 | RL 实现 | 开箱机器人 | 输入动作格式 |
|---|---|---|---|---|---|---|
| Isaac Lab `direct/humanoid_amp`（[树](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/direct/humanoid_amp)） | 文件头 SPDX: BSD-3-Clause（[motion_loader.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/direct/humanoid_amp/motions/motion_loader.py)） | 随 Isaac Lab v2.3.2（2026-02-02）发布（[releases](https://github.com/isaac-sim/IsaacLab/releases)） | Isaac Lab 2.3.2，基于 Isaac Sim 5.1（[v2.3.0 说明](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.0)） | 只有 skrl AMP 配置（`skrl_{dance,run,walk}_amp_cfg.yaml`）；setup.py 要求 `skrl>=1.4.3`（[setup.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/setup.py)） | `HUMANOID_28_CFG`（28 动作维的 MJCF 人形）（[env cfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/direct/humanoid_amp/humanoid_amp_env_cfg.py)） | npz：`fps`、`dof_names`、`body_names`、`dof_positions`、`dof_velocities`、`body_positions`、`body_rotations`（wxyz）、`body_linear_velocities`、`body_angular_velocities`（[motions/README](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/direct/humanoid_amp/motions/README.md)） |
| [escontra/AMP_for_hardware](https://github.com/escontra/AMP_for_hardware)（旧地址 Alescontrela/AMP_for_hardware 现已 404） | NOASSERTION | 2022-04-27 | Isaac Gym Preview 3（Preview 2 不行），Python 3.6–3.8 | 仓库自带改版 rsl_rl | A1（任务 `a1_amp`） | 未核对 |
| [gbionics/amp-rsl-rl](https://github.com/gbionics/amp-rsl-rl)（原 ami-iit/amp-rsl-rl，API 自动重定向） | BSD-3-Clause | 2026-10-15（#77 多帧判别器）；最新发布 v2.2.3（2026-06-23）（[releases](https://github.com/gbionics/amp-rsl-rl/releases)） | 不绑定仿真器的库 | 扩展 RSL-RL 的 PPO；依赖 `rsl-rl-lib>=3.0.0`、`torch>=2.6.0`、Python>=3.9（[pyproject](https://github.com/gbionics/amp-rsl-rl/blob/main/pyproject.toml)） | —— | `.npy` 字典：`joints_list`、`joint_positions`、`root_position`、`root_quaternion`（**xyzw**）、`fps`（按仿真步长重采样）（[README](https://github.com/gbionics/amp-rsl-rl)） |
| [zitongbai/legged_lab](https://github.com/zitongbai/legged_lab) | Apache-2.0 | 2026-07-01 | Isaac Lab 2.3.2（2026-06-30 适配） | fork [zitongbai/rsl_rl `feature/amp`](https://github.com/zitongbai/rsl_rl/tree/feature/amp)，pyproject 版本号 3.2.0 | G1（DeepMimic、AMP） | GMR 重定向结果 → `scripts/tools/retarget/dataset_retarget.py` 转换（[README](https://github.com/zitongbai/legged_lab)） |
| [Jiarui-Xie/AMP_Running_baseline](https://github.com/Jiarui-Xie/AMP_Running_baseline) | Apache-2.0 | 2026-05-06 | Isaac Lab 2.3.1 | 同上 fork（RSL-RL 3.2.0） | G1 | GMR |
| [66Leslie/booster-mjlab](https://github.com/66Leslie/booster-mjlab) | Apache-2.0 | 最后推送 2026-09-23（创建于 2026-08-27） | mjlab（MuJoCo Warp），不是 Isaac Lab | 仓库自带 AMP（`amp/rl/amp_ppo.py`、`discriminator.py`、`runner.py`） | **Booster T1**、Booster K1、Go1 | AMP pkl：`dof_pos [T,ndof]`、`root_pos [T,3]`、`root_rot [T,4]`（xyzw）、`local_body_pos [T,B,3]`（GMR 正运动学）、`link_body_list`（[motion_data.md](https://github.com/66Leslie/booster-mjlab/blob/HEAD/docs/motion_data.md)） |
| [NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions) | 代码 Apache-2.0；NVIDIA 预训练模型用 NVIDIA Open Model License | 2026-11-02；tag v2.3（2025-10-10）、v3.0（2026-01-12）、v3.1（2026-02-18）、v3.2（2026-08-11）（[tags](https://github.com/NVlabs/ProtoMotions/tags)） | main：IsaacGym Preview 4、IsaacLab「3.0」（commit 4ecd0b0）、Newton 1.0.0、MuJoCo 3.0+；v3.1 文档标注 IsaacLab 2.3.0（[main 安装文档](https://github.com/NVlabs/ProtoMotions/blob/main/docs/source/getting_started/installation.rst)、[v3.1 安装文档](https://github.com/NVlabs/ProtoMotions/blob/v3.1/docs/source/getting_started/installation.rst)） | 自有 agents（不是 RSL-RL） | main：`smpl`、`smplx`、`g1`、`h1_2`、`amp`、`soma23`（[robot_configs](https://github.com/NVlabs/ProtoMotions/tree/main/protomotions/robot_configs)） | `.motion`；G1 CSV（角度制、120 fps）经 `convert_g1_csv_to_proto.py` 转成 30 fps 的 `.motion`（[SEED G1 CSV 文档](https://github.com/NVlabs/ProtoMotions/blob/main/docs/source/getting_started/seed_g1_csv_preparation.rst)） |
| [xbpeng/MimicKit](https://github.com/xbpeng/MimicKit) | Apache-2.0 | 2026-10-17；发布 v0（2026-01-11） | Isaac Gym；Isaac Lab（测试于 commit `2ed331a`）；Newton v1.0.0 | 自有（DeepMimic、AMP、ASE、ADD） | `data/assets` 下只有 `humanoid` | `.pkl`，每帧 `[根位置 3, 根旋转 3D 指数映射, 关节旋转]`，1 自由度关节存角度；提供 GMR→MimicKit 转换脚本 |
| [HybridRobotics/whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)（BeyondMimic） | MIT | **已归档**；最后提交 2026-10-16「标记为退役并指向 mjlab」；发布 v1.0.0（2026-07-24） | Isaac Lab v2.1.0（README）；该 tag 的 isaaclab_rl 锁定 `rsl-rl-lib==2.3.1`（[v2.1.0 setup.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_rl/setup.py)） | RSL-RL PPO | G1（`Tracking-Flat-G1-v0`） | CSV：`motion[:, :3]` 根位置、`motion[:, 3:7]` 根四元数 xyzw（代码转为 wxyz）、`motion[:, 7:]` 关节角；`--input_fps` 默认 30、`--output_fps` 默认 50，在仿真中回放并做正运动学（[csv_to_npz.py](https://github.com/HybridRobotics/whole_body_tracking/blob/main/scripts/csv_to_npz.py)） |
| [mujocolab/mjlab](https://github.com/mujocolab/mjlab) | Apache-2.0 | 2026-11-01；v1.6.0（2026-08-09） | MuJoCo Warp（API 仿 Isaac Lab） | 锁定 `rsl-rl-lib==5.5.2`；`torch>=2.14.0`；Python 3.11–3.14（[pyproject](https://github.com/mujocolab/mjlab/blob/main/pyproject.toml)） | `unitree_g1`、`unitree_go1`、`i2rt_yam`；tracking 配置只有 g1（[tracking 任务](https://github.com/mujocolab/mjlab/tree/main/src/mjlab/tasks/tracking)） | CSV（根位置、根四元数 xyzw、关节角），`csv_to_npz` 带 `--input-fps/--output-fps`（[文档](https://mujocolab.github.io/mjlab/main/source/training/motion_imitation.html)） |
| [unitreerobotics/unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) | Apache-2.0 | 2025-11-19 | 徽章：Isaac Lab 2.3.0、Isaac Sim 5.1.0 | RSL-RL | Unitree；`tasks/mimic/robots/g1_29dof/` 下有 `dance_102`、`gangnanm_style` | mimic 任务训练前需先生成 npz（最近 commit 说明） |
| [HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion) | Apache-2.0 | 2026-10-26；v2.0.0、`holoboxing`、`supermimic` 发布于 2026-10-24 | Isaac Lab conda 环境（`environment_train_isaaclab_cu118/cu128.yaml`）（[环境文档](https://github.com/HorizonRobotics/HoloMotion/blob/master/docs/environment_setup.md)）；SuperMimic 的 Isaac PhysX 路线用「Isaac Sim 5.0 and Isaac Lab 2.2」环境，另有 MuJoCo Warp 路线（[supermimic.md](https://github.com/HorizonRobotics/HoloMotion/blob/master/docs/supermimic.md)） | 自有 | G1 29-DoF | 训练用 HDF5；sim2sim 用 robot NPZ 片段 |
| [zixuan417/humanoid-general-motion-tracking](https://github.com/zixuan417/humanoid-general-motion-tracking)（GMT） | NOASSERTION | 2025-08-08 | 只有 MuJoCo sim2sim（`sim2sim.py`） | ——（未放训练代码） | G1 | `.pkl` |
| [YanjieZe/TWIST](https://github.com/YanjieZe/TWIST) | MIT | 2025-11-01 | Isaac Gym | 仓库自带 rsl_rl | G1 | GMR 重定向的 pkl |
| [NVlabs/HOVER](https://github.com/NVlabs/HOVER) | Apache-2.0 | 2025-07-30（修复 Isaac Sim 5.0 在 conda 中的 GLIBCXX 错误） | 「tested with Isaac Lab versions 2.0.0」 | 自定义 rsl_rl | H1 | AMASS 重定向 pkl（数据集不随仓库提供） |
| [GalaxyGeneralRobotics/LATENT](https://github.com/GalaxyGeneralRobotics/LATENT) | **未声明**（GitHub license 字段为空） | 2026-04-30（「align with OpenTrack」）；创建于 2026-03-11 | MuJoCo/MJX + Brax（`mujoco_playground`），不是 Isaac | Brax PPO | G1 + 球拍（`g1_mjx_w_racket_wo_ball.xml`） | npz，放在 `storage/data/mocap/<dataset>/UnitreeG1`；预处理脚本把频率对齐到 50 Hz 并重算速度 |

#### Isaac Lab 自带 humanoid_amp
- v2.3.2 中 humanoid_amp 的 `agents/` 只有三个 skrl yaml，没有 rsl_rl 配置；默认 4096 个环境，`dt=1/60`，`decimation=2`，单回合 10 s，`num_amp_observations=2`，观测 81 维，动作 28 维 —— [env cfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/direct/humanoid_amp/humanoid_amp_env_cfg.py)
- skrl AMP 配置：`rollouts: 16`、`learning_epochs: 6`、`mini_batches: 2`、`learning_rate: 5.0e-05`；策略、价值、判别器都是 [1024, 512] relu；固定 `initial_log_std: -2.9`；状态、价值、AMP 状态都用 `RunningStandardScaler` 预处理 —— [skrl_walk_amp_cfg.yaml](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/direct/humanoid_amp/agents/skrl_walk_amp_cfg.yaml)
- 从 v2.2.1 到 v2.3.2，humanoid_amp 只有小改动（10 个文件，+46/−40 行，主要在 `motion_loader.py`）—— [compare v2.2.1...v2.3.2](https://github.com/isaac-sim/IsaacLab/compare/v2.2.1...v2.3.2)
- 维护者在 2026-08-27 的答复：Isaac Lab 没有官方的「Isaac Sim → AMP `.npz`」导出器，要先用 GMR 或 NVIDIA soma-retargeter 重定向，再自行转换成 README 里的格式 —— [Issue #3870](https://github.com/isaac-sim/IsaacLab/issues/3870)
- 社区的 [TheoCUC/minimal_g1_amp](https://github.com/TheoCUC/minimal_g1_amp)（BSD-3-Clause，最后提交 2025-09-19）在 manager-based 环境里包装了 skrl 的 AMP，用于 G1 行走，基于 Isaac Lab 的 Humanoid-28-AMP，附 GMR→npz 说明 —— [Issue #3870 评论](https://github.com/isaac-sim/IsaacLab/issues/3870)、[仓库](https://github.com/TheoCUC/minimal_g1_amp)
- Isaac Lab 3.0（v3.0.0 于 2026-10-20 发布）把全库四元数从 WXYZ 改成 XYZW，AMP 任务移到 contrib（`IsaacContrib-Humanoid-AMP-Walk-Direct`）；截至 2026-11-03 还有一个未关闭的 bug：动作文件里的 wxyz 被直接传给 xyzw 接口，人形倒着生成（修复 PR #8708 待合并）—— [Issue #8534](https://github.com/isaac-sim/IsaacLab/issues/8534)
- 早期背景：2024-09 有人问 AMP 支持；2025-01 社区贡献者 OliEfr 说自己在 manager-based 环境 + rsl_rl 里实现了 AMP，官方随后发布的是 skrl 版 direct 环境 —— [Issue #1004](https://github.com/isaac-sim/IsaacLab/issues/1004)

#### RSL-RL 系 AMP 实现
- AMP_for_hardware：需要 Isaac Gym Preview 3，任务 `a1_amp`，AMP 奖励参数在 `LeggedRobotCfgPPO` 里；README 的已知问题：GPU 上用三角网格地形时，`net_contact_force_tensor` 报告的接触力不可靠 —— [README](https://github.com/escontra/AMP_for_hardware)
- amp-rsl-rl 已经接入 RSL-RL 的对称性数据增强和镜像损失钩子，判别器和专家/策略动作缓冲区也按同一配置做镜像；配套数据集在 Hugging Face `ami-iit/amp-dataset` —— [README](https://github.com/gbionics/amp-rsl-rl)
- legged_lab 的更新记录：2025-08-22 兼容 Isaac Lab 2.2.0；2025-10-14 支持 rsl_rl v3.1.1；2025-11-22 重写 AMP；2025-11-23 AMP 训练加入对称性增强；2025-12-16 在 Isaac Lab 2.3.1 + RSL-RL 3.2.0 上测试；2026-06-30 适配 Isaac Lab v2.3.2，并把 `pretrained_checkpoint` 的导入路径从 `isaaclab.utils` 改为 `isaaclab_rl.utils` —— [README](https://github.com/zitongbai/legged_lab)
- legged_lab 依赖的 fork 分支 `feature/amp` 有 `rsl_rl/algorithms/ppo_amp.py`、`rsl_rl/modules/amp.py`、`rsl_rl/runners/amp_runner.py`、`rsl_rl/utils/amp_logger.py`；另有 `feature/amp_new`、`feature/amp_3` 分支；fork 的主分支已同步到 5.4.1（2026-06-04）—— [zitongbai/rsl_rl](https://github.com/zitongbai/rsl_rl/tree/feature/amp)
- [yoosunkyum/isaaclab_amp_rsl_rl](https://github.com/yoosunkyum/isaaclab_amp_rsl_rl)：Apache-2.0，5 星，最后提交 2025-06-29，README 仍是 Isaac Lab 扩展模板原文。

#### ProtoMotions 及 ASE / CALM / PULSE 的原始实现
- ProtoMotions 3 的 README：MaskedMimic 生成式策略；在 4 张 A100 上 12 小时内学完 AMASS（40+ 小时）；用 PyRoki 一条命令重定向 AMASS（v3 起替代 Mink）；`--simulator=isaacgym → newton → mujoco` 一键 sim2sim；部署时导出**单个 ONNX，观测计算烘焙在里面**；加新机器人只需 MJCF + 一个 `RobotConfig` 子类文件 —— [README](https://github.com/NVlabs/ProtoMotions)
- 2026-10-28：main 做了大重构，并发布 G1 生成式全身策略 Metatron —— [README](https://github.com/NVlabs/ProtoMotions)
- agents 目录：v2.3 为 `amp ase masked_mimic mimic ppo`，v3.0/v3.1 相同（多了 `base_agent`、`evaluators`），main 为 `amp ase mimic ppo peft fine_tuning supervised …`（MaskedMimic、Metatron、ADD 在 `examples/experiments`）；这些 tag 都没有 CALM 或 PULSE 目录 —— [main agents](https://github.com/NVlabs/ProtoMotions/tree/main/protomotions/agents)、[v3.1 agents](https://github.com/NVlabs/ProtoMotions/tree/v3.1/protomotions/agents)
- 仿真后端目录（main）：`isaacgym isaaclab mujoco newton`；安装文档称支持 IsaacGym、IsaacLab、Newton、MuJoCo 四个后端，其中 MuJoCo 只能 CPU 单环境，并写着「IsaacLab 12.0.0 with Isaac Sim 6.0 requires Python 3.12 and Linux x86_64」（原文如此）—— [simulator](https://github.com/NVlabs/ProtoMotions/tree/main/protomotions/simulator)、[安装文档](https://github.com/NVlabs/ProtoMotions/blob/main/docs/source/getting_started/installation.rst)
- v3.0/v3.1 的机器人配置：`amp g1 h1_2 rigv1 smpl smplx`，没有 T1 —— [v3.1 robot_configs](https://github.com/NVlabs/ProtoMotions/tree/v3.1/protomotions/robot_configs)
- 原始实现只核对了元数据：[nv-tlabs/ASE](https://github.com/nv-tlabs/ASE)（NOASSERTION，最后提交 2025-12-07）；[NVlabs/CALM](https://github.com/NVlabs/CALM)（NOASSERTION，最后提交 2023-07-16）；[ZhengyiLuo/PULSE](https://github.com/ZhengyiLuo/PULSE)（未声明许可证，最后提交 2025-02-08，ICLR 2024 spotlight 的官方实现）。

#### 基于 Isaac Lab 或类 Isaac Lab API 的动作跟踪框架
- BeyondMimic：README 写明「The reference motion should be retargeted and use generalized coordinates only」，CSV 沿用 Unitree LAFAN1 重定向数据集的约定；`csv_to_npz.py` 通过正运动学补出最大坐标信息（body 位姿、速度、加速度），并上传到 WandB registry；训练命令为 `--task=Tracking-Flat-G1-v0 --registry_name …` —— [README](https://github.com/HybridRobotics/whole_body_tracking)
- BeyondMimic 自带 ONNX 导出：`export_motion_policy_as_onnx(env, actor_critic, normalizer)`，`forward(x, time_step)` 内部是 `self.actor(self.normalizer(x))`，opset 11；`attach_onnx_metadata` 写入 `joint_names`、`joint_stiffness`、`joint_damping`、`default_joint_pos`、`command_names`、`observation_names`、`action_scale`、`anchor_body_name`、`body_names` —— [exporter.py](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/utils/exporter.py)
- BeyondMimic 论文：参考动作是逐帧广义坐标 $q_{ref}=(p_{ref}, R_{ref}, \theta_{ref})$ 加速度项，人类重定向数据共约 2.5 小时；观测包括锚点位姿误差（9 维，含 Rot6D）、IMU 角/线速度、相对默认值的关节角、关节速度、上一步动作；跟踪策略 50 Hz，推理 <1.0 ms，在机器人 CPU 上用 ONNX Runtime 运行，部署代码为 C++ —— [arXiv 2508.08241v4](https://arxiv.org/html/2508.08241v4)
- mjlab 的跟踪流程：输入 CSV「(base position, base quaternion in xyzw, then joint angles)」，`csv_to_npz` 在 MuJoCo Warp 中回放并计算各 body 的正运动学；文档的训练示例用 4096 个环境 —— [mjlab 动作模仿文档](https://mujocolab.github.io/mjlab/main/source/training/motion_imitation.html)
- HoloMotion：v1 是参考条件化 MoE Transformer，最大 0.4B 参数，训练数据 2000+ 小时；v2 用一个策略覆盖 Pelvis-1 / Keypoint-5 等稀疏到全身的指令；部署形式是 ONNX/config 包 —— [README](https://github.com/HorizonRobotics/HoloMotion)
- GMT README：「This codebase supports Mujoco simulation of motion tracking on Unitree G1 robot. We provide a pretrained checkpoint and several example motions.」仓库树中只有 `sim2sim.py`、`assets`、`utils` —— [GMT](https://github.com/zixuan417/humanoid-general-motion-tracking)
- TWIST：Isaac Gym + 仓库自带 rsl_rl；用 `to_jit.sh` 导出学生策略（日志显示保存的是 `traced_actor`）—— [README](https://github.com/YanjieZe/TWIST)
- HOVER：Isaac Lab 扩展，README 写「Currently HOVER has been tested with Isaac Lab versions 2.0.0」，自带定制 rsl_rl —— [README](https://github.com/NVlabs/HOVER)
- [fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab) 的版本对照表：`v2.3.2` ↔ Isaac Lab v2.3.2（Isaac Sim 4.5/5.0/5.1），`main` ↔ Isaac Lab v3.0.0（表中写「Isaac Sim 6.2 (optional for Newton)」）；最新发布 v3.0.0（2026-10-20），v2.3.2 发布于 2026-02-03。可作为 Isaac Lab 2.3.2 外部扩展的参考模板，README 中没有找到 AMP/跟踪任务。
- 只核对了元数据：[NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)（SONIC；NOASSERTION；最后提交 2026-11-03）；[LeCAR-Lab/HumanoidVerse](https://github.com/LeCAR-Lab/HumanoidVerse)（MIT；2025-06-12）；[LeCAR-Lab/ASAP](https://github.com/LeCAR-Lab/ASAP)（MIT；2026-01-06）；[Roboparty/MimicLite](https://github.com/Roboparty/MimicLite)（GPL-3.0；2026-10-15）。

#### LATENT（清华 · Galbot）的代码
- README 列出：已发布「motion tracking codebase」和「a small subset of human tennis motion data」（2026-03-13）；**未发布**：全部网球动作数据、预训练跟踪器、DAgger 在线蒸馏代码、预训练的潜动作模型、高层打网球策略训练代码、高层策略的 sim2real 设计、更多 checkpoint —— [README](https://github.com/GalaxyGeneralRobotics/LATENT)
- 跟踪训练流程基于同组的 [OpenTrack](https://github.com/GalaxyGeneralRobotics/OpenTrack)（Apache-2.0，最后提交 2026-06-04）；依赖 jax、brax、loco-mujoco、mujoco_playground；评估前先把 Brax checkpoint 转成 ONNX（`brax2onnx_tracking`），再在 MuJoCo 里用 ONNX 评估 —— [README](https://github.com/GalaxyGeneralRobotics/LATENT)
- 预处理脚本把动作「对齐到期望的控制频率（默认 50Hz）」并重算角速度、线速度、关节速度，可选用 IK（OSQP 求解 QP）从默认姿态生成平滑起步；**会覆盖原文件** —— [README](https://github.com/GalaxyGeneralRobotics/LATENT)
- 论文（arXiv 2603.12686，2026-03-13 提交）：跟踪器建在 Any2Track 框架上，训练时去掉右腕控制、对右腕施加随机扰动；用 DAgger 监督蒸馏成带条件变分信息瓶颈的编码器-解码器（后验编码器 $E(z\mid s_t,\tilde s_{t+1})$、解码器 $D(a^{body}\mid s_t,z)$、可学习的状态条件先验 $P(z\mid s_t)$）；高层策略输入机器人状态、根位姿和球状态，输出 $[a^{latent}, a^{correct}]$，最终动作 $a^{full}=[D(s_t,\ \mu^p+\lambda\sigma^p\tanh(a^{latent})),\ a^{correct}]$，其中 $a^{correct}$ 是直接的右腕指令；仿真用 MuJoCo JAX，「8 GPUs」并行训练；高低层都是 50 Hz，仿真 2000 Hz；动作是 PD 目标；G1 29-DoF，右手换成 3D 打印的球拍转接件；AMP 和 ASE 只作为对比基线出现 —— [arXiv HTML](https://arxiv.org/html/2603.12686v1)
- 真机实验：50+ 台动捕相机（2048×2048，120 Hz），场地 19×15 m，约 3 周，租金约 35 万元（约 5 万美元）—— [README](https://github.com/GalaxyGeneralRobotics/LATENT)
- 相邻的网球项目：[HazinTihoa/athlete-humanoid-tennis](https://github.com/HazinTihoa/athlete-humanoid-tennis)（ATHLETE，基于 mjlab + RSL-RL 的 G1 网球；提供学生策略 ONNX；需要 Python 3.13.14、CUDA 12.8；TPPO 部分改自 Instinct-RL，许可证另计）。

#### Booster T1 相关
- booster-mjlab 的任务列表含 `Mjlab-Tracking-Flat-Booster-T1`（跟踪参考动作）、`Mjlab-Velocity-Flat-Booster-T1`、T1/K1 的 target-location AMP 和 get-up；基于 mujocolab/mjlab_playground commit `b036472`；T1 速度任务改编自 KaydenKnapik/BoosterT1mjlab —— [README](https://github.com/66Leslie/booster-mjlab)
- booster-mjlab 出于授权考虑不在 Git 中提交动作数据（LAFAN1 为 CC BY-NC-ND 4.0；AMASS 有自己的条款）—— [motion_data.md](https://github.com/66Leslie/booster-mjlab/blob/HEAD/docs/motion_data.md)
- 官方 [BoosterRobotics/booster_gym](https://github.com/BoosterRobotics/booster_gym)：NOASSERTION，最后提交 2025-12-23（README 补充了新的 RL 流程信息），内容未细查。
- 上述 Isaac Lab 生态仓库（humanoid_amp、legged_lab、BeyondMimic、unitree_rl_lab、ProtoMotions、HoloMotion、HOVER）没有一个开箱配置 T1（见总表的「开箱机器人」列）。

### Inferences
- **数据格式适配（我们的数据：`dof_pos (T,23)`、`base_pos (T,3)`、`root_rot (T,4)`，50 fps）：**
  - BeyondMimic 和 mjlab 的 CSV 格式**正好是**「根位置 + 根四元数 xyzw + 关节角」，设 `--input_fps 50 --output_fps 50` 即可，body 位姿由仿真回放补出。前提是确认 `root_rot` 的四元数顺序，并让关节顺序与 T1 资产一致。
  - amp-rsl-rl 的 `.npy` 字典与我们的数据一一对应，字段改名即可，四元数要求 xyzw。
  - Isaac Lab humanoid_amp、booster-mjlab 的 AMP pkl 都需要逐 body 的位置（以及前者的旋转和速度），要先做一遍正运动学，比如照 BeyondMimic 的 `csv_to_npz.py` 在 Isaac Sim 里回放 T1，再做差分。
  - MimicKit 要把根四元数转成指数映射；T1 是 1 自由度铰链关节，可直接存角度。
  - ProtoMotions、LATENT、HoloMotion 都要新增机器人描述并改写各自的转换脚本。
- **最贴近我们栈的 AMP 参考**是 legged_lab + `zitongbai/rsl_rl feature/amp`：Isaac Lab 2.3.2，RSL-RL 3.2.0 fork，带对称性增强。但它只配了 G1；fork 的版本号 3.2.0 高于 Isaac Lab 2.3.2 锁定的 3.1.2，3.2.0 又重构了 rollout storage 和日志（见问题 2）。用来对照、移植课程的 AMP-PPO 比直接整套替换更稳。
- **Isaac Lab 2.2.1 官方锁定的是 rsl-rl-lib 2.3.3**（3.0.1 的官方适配从 2.3.0 才有），所以课程提供的「RSL-RL 3.0.1 / Isaac Lab 2.2.1」AMP-PPO 很可能自带或打过补丁的 RSL-RL wrapper。迁到 2.3.2 后，官方 wrapper 已经返回 TensorDict 并要求 `obs_groups`，课程代码里的自制 wrapper 可能和它重复或冲突，需要逐项比对。
- 动作跟踪若要留在 Isaac Lab 2.3.2 上，比较现实的路线是：以 BeyondMimic 的 MDP 和导出器为蓝本，参考已在 Isaac Lab 2.3.0 / Isaac Sim 5.1.0 上跑通 mimic 任务的 unitree_rl_lab 做版本适配（后者是否直接派生自 BeyondMimic 我没有核实），再换成 T1 资产。T1 的关节和执行器参数可以对照 booster-mjlab 的配置。
- ProtoMotions（ASE/MaskedMimic）、HoloMotion、ASE/CALM/PULSE 这类潜空间技能框架面向数小时到上千小时的数据，自带训练栈，也不是 RSL-RL。用我们约 52 s 的 20 段动作训练潜空间技能，数据规模很可能远远不够。它们更适合拿来参考结构，不宜整套照搬。
- LATENT 仓库没有许可证，按默认著作权规则，代码复用的法律依据不清，只宜借鉴思路：先训跟踪器 → 蒸馏成带状态先验的潜动作空间 → 高层输出潜动作加右腕残差。这个分解和我们「右手持拍」的结构天然对应。

### Gaps
- legged_lab 的 `gmr_to_lab.py` 输出了哪些字段、是否需要逐 body 位置：没有读源码。
- amp-rsl-rl 是否附带 Isaac Lab 的环境接入示例、实际测过哪些 RSL-RL 版本：README 只写 `rsl-rl-lib>=3.0.0`，没有上限，也没有测试矩阵。
- HoloMotion 用的 RL 实现，以及它是否能在 Isaac Lab 2.3.2 上运行：文档只提到 Isaac Lab 2.2 + Isaac Sim 5.0。
- CALM、PULSE、ASE 原始仓库所用的仿真器只核对了元数据，没读 README（印象中都是 Isaac Gym，未经本次核实）。
- AMP_for_hardware 许可证文件的具体内容；ATHLETE 的许可证类型；robot_lab 是否另有 AMP/跟踪分支。
- ProtoMotions v3.1 标注测过 Isaac Lab 2.3.0，在 2.3.2 上是否可用没有找到说明。
- unitree_rl_lab 的 mimic 任务是否直接派生自 BeyondMimic、用的什么 CSV 格式：未读源码。

## 问题 2：RSL-RL 3.x 是否原生支持 AMP/判别器？有哪些对称性或其他扩展可用？3.0.1 → 3.1.2 有哪些可能破坏为 3.0.1 写的自定义 AMP-PPO 的变化？

### Takeaway
RSL-RL 从 3.x 到最新的 5.5.2 都**没有 AMP 或判别器**。3.x 自带的扩展有：对称性（数据增强 + 镜像损失）、RND、学生-教师蒸馏、循环网络策略；从 3.1.0 起还有状态相关的标准差。3.0.1 → 3.1.2 的 runner、PPO、storage 公共方法签名只是加了类型标注，真正的破坏点集中在几处改名和默认值变化：`update_distribution` 改成私有、循环网络的 `hidden_states=` 改为 `hidden_state=`、storage 属性改名、对称性配置校验变严。此外 3.1.2 用 Ruff 全库重排格式，基于文本的补丁基本无法直接打上。

### Cited Findings
- 用 `git grep` 在 v3.1.2 和当前 main 的 `rsl_rl/` 源码中搜 `discriminator` 和 `amp`，均无结果；全部发布说明（v1.0.2 至 v5.5.2）中也没有 AMP、adversarial、discriminator —— [rsl_rl releases](https://github.com/leggedrobotics/rsl_rl/releases)、[v3.1.2 源码树](https://github.com/leggedrobotics/rsl_rl/tree/v3.1.2/rsl_rl)
- rsl_rl 仓库里标题含「AMP」的 issue #203 指的是**自动混合精度**（mixed precision），与对抗动作先验无关，已于 2026-08-27 关闭 —— [Issue #203](https://github.com/leggedrobotics/rsl_rl/issues/203)
- v3.1.2 的模块：`algorithms/{ppo,distillation}.py`、`modules/{actor_critic,actor_critic_recurrent,rnd,student_teacher,student_teacher_recurrent,symmetry}.py`、`runners/{on_policy_runner,distillation_runner}.py`、`networks/{mlp,memory,normalization}.py` —— [v3.1.2 源码树](https://github.com/leggedrobotics/rsl_rl/tree/v3.1.2/rsl_rl)
- 发布日期：v3.0.0 2025-07-18，v3.0.1 2025-09-01，v3.1.0 2025-09-18，v3.1.1 2025-10-10，v3.1.2 2025-10-24，v3.1.3 2025-11-10，v3.2.0 2025-11-28，v3.3.0 2026-01-12，v4.0.0 2026-02-05，v5.0.0 2026-02-28，v5.5.2 2026-10-28 —— [releases](https://github.com/leggedrobotics/rsl_rl/releases)
- v3.0.0 引入基于 TensorDict 的观测字典，并「通过字典把观测组映射到策略的不同部分」；归一化移入策略内部，actor 和 critic 分别设置；新增蒸馏 runner。当时说明「Isaac Lab does not yet support the new observation handling」，需要用 Isaac Lab PR #2962 —— [v3.0.0](https://github.com/leggedrobotics/rsl_rl/releases/tag/v3.0.0)
- v3.0.1 只有一处修复：「Removes hardcoded policy obs group for symmetry」(#111) —— [v3.0.1](https://github.com/leggedrobotics/rsl_rl/releases/tag/v3.0.1)
- v3.1.0：「Adds state-dependent standard deviation for the PPO actor」(#112)；「Allows torch device type to be a string in VecEnv」(#109) —— [v3.1.0](https://github.com/leggedrobotics/rsl_rl/releases/tag/v3.1.0)
- v3.1.1：修复蒸馏中教师观测归一化器的输入维度 (#116)；「Make act_inference return policy mean (without std dev) at deployment time」(#118) —— [v3.1.1](https://github.com/leggedrobotics/rsl_rl/releases/tag/v3.1.1)
- v3.1.2：改用 Ruff 做 lint 和格式化、加类型标注、整理注释与 docstring (#120)；「Fix the symmetry configuration checks」(#126) —— [v3.1.2](https://github.com/leggedrobotics/rsl_rl/releases/tag/v3.1.2)
- v3.0.1..v3.1.2 的 diff 覆盖 23 个文件，+1049/−962 行，共 12 个 commit —— [compare v3.0.1...v3.1.2](https://github.com/leggedrobotics/rsl_rl/compare/v3.0.1...v3.1.2)
- 我逐个比对了 `ppo.py`、`on_policy_runner.py`、`rollout_storage.py`、`vec_env.py`、`symmetry.py`、`utils.py` 在两个 tag 下的函数签名（参数名列表），**完全一致**；`actor_critic.py` 有两处不同：`__init__` 新增参数 `state_dependent_std`；`update_distribution` 改名为 `_update_distribution` —— [v3.1.2 actor_critic.py](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/modules/actor_critic.py)
- `state_dependent_std=True` 时，actor 由 `MLP(num_actor_obs, [2, num_actions], …)` 构建，输出形状为 (…, 2, num_actions)，`act_inference` 返回 `self.actor(obs)[..., 0, :]` —— [v3.1.2 actor_critic.py](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/modules/actor_critic.py)
- `PPO.update()` 对策略的调用由 `act(obs_batch, masks=…, hidden_states=…)`、`evaluate(…, hidden_states=…)` 改为 `hidden_state=`；对称性配置校验从「`use_data_augmentation` 为真时函数必须可调用」变成「只要有 `symmetry_cfg`，`data_augmentation_func` 就必须可调用」，并新增「Symmetry augmentation is not supported for recurrent policies」—— [v3.1.2 ppo.py](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/algorithms/ppo.py)
- `RolloutStorage`：`saved_hidden_states_a/_c` 改名为 `saved_hidden_state_a/_c`；`Transition.hidden_states` 默认值由 `None` 改为 `(None, None)`；`_save_hidden_states` 的判断由 `if hidden_states is None or hidden_states == (None, None)` 改为只判断 `== (None, None)` —— [v3.1.2 rollout_storage.py](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/storage/rollout_storage.py)
- v3.1.2 的 `OnPolicyRunner` 仍用 `eval(self.policy_cfg.pop("class_name"))` 和 `eval(self.alg_cfg.pop("class_name"))` 解析类（第 416、422 行），并在初始化时调用 `resolve_obs_groups` —— [v3.1.2 on_policy_runner.py](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/runners/on_policy_runner.py)
- 「direct class passing」到 v3.3.0 才加入：「you can now define a custom actor-critic class in a different repository and directly pass it to RSL-RL」(#145) —— [v3.3.0](https://github.com/leggedrobotics/rsl_rl/releases/tag/v3.3.0)
- 3.1.2 之后的版本（不在 Isaac Lab 2.3.2 的锁定范围内）：v3.2.0 重构 rollout storage，并把日志从 runner 中拆出；v4.0.0 拆分 ActorCritic/StudentTeacher 为统一的 `MLPModel`，把 RND 和对称性移到新的 `extensions` 目录，`modules` 改名为 `models`、`networks` 改名为 `modules`，`save/load/train_mode/eval_mode/construct_algorithm` 从 Runner 移到 Algorithm，新增 `export_policy_to_jit()`、`export_policy_to_onnx()`；v5.0.0 引入 `Batch` 和 `Distribution` 类，噪声参数改为 `DistributionCfg` —— [v3.2.0](https://github.com/leggedrobotics/rsl_rl/releases/tag/v3.2.0)、[v4.0.0](https://github.com/leggedrobotics/rsl_rl/releases/tag/v4.0.0)、[v5.0.0](https://github.com/leggedrobotics/rsl_rl/releases/tag/v5.0.0)
- Isaac Lab 各版本对 RSL-RL 的锁定：v2.2.0/v2.2.1 为 `rsl-rl-lib==2.3.3`；v2.3.0/v2.3.1 为 `rsl-rl-lib==3.0.1` + `onnxscript>=0.5`；v2.3.2 为 `rsl-rl-lib==3.1.2` + `onnxscript>=0.5` —— [v2.2.1 setup.py](https://github.com/isaac-sim/IsaacLab/blob/v2.2.1/source/isaaclab_rl/setup.py)、[v2.3.0 setup.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_rl/setup.py)、[v2.3.2 setup.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/setup.py)
- Isaac Lab v2.3.0 的说明：「Adds changes for rsl_rl 3.0.1」(#2962)；v2.3.2：「Updates rsl_rl to version 3.1.2 to support state-dependent standard deviation」(#3867)；v2.2.1 新增「RSL-RL symmetry example for cartpole and ANYmal locomotion」(#3057)；v2.3.0 新增学生-教师蒸馏的配置示例 (#3100) —— [v2.3.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.0)、[v2.3.2](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.2)、[v2.2.1](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.2.1)
- 社区 AMP 实现与对称性的结合：amp-rsl-rl 把对称性增强同时用到判别器和专家/策略缓冲区 —— [README](https://github.com/gbionics/amp-rsl-rl)；legged_lab 自 2025-11-23 起在 AMP 训练中加入对称性增强 —— [README](https://github.com/zitongbai/legged_lab)

### Inferences
- 为 3.0.1 写的 AMP-PPO 迁到 3.1.2，最可能出问题的是：
  1. 子类或判别器奖励计算里调用 `self.policy.update_distribution(obs)`，会抛 AttributeError，应改为 `act()` 或 `_update_distribution`；
  2. 覆写了 `ActorCritic.act/evaluate` 并显式接收 `hidden_states` 参数的循环网络策略；
  3. 自定义 storage 子类引用 `saved_hidden_states_a`，或者把 `transition.hidden_states` 设成 `None`：新代码会跳过 `== (None, None)` 判断，再对 `None` 取下标而出错（由源码推断，未实测）；
  4. 带了 `symmetry_cfg` 但 `data_augmentation_func` 为空；
  5. 以 patch 形式分发的课程改动：Ruff 重排格式后几乎所有上下文行都变了。
- 以类名字符串注册自定义 AMP 算法时，3.1.2 仍依赖 `eval()` 在 runner 模块的命名空间里解析，所以社区实现普遍自带一个 runner（legged_lab 的 `amp_runner.py`、booster-mjlab 的 `runner.py`）。课程代码沿用自带 runner 即可，不必等 3.3.0 的 direct class passing。
- 想复用 `state_dependent_std` 时要注意：输出变成两层（均值和标准差），凡是直接拿 `policy.actor` 导出的代码都会把标准差也带出来（见问题 4）。AMP 课程任务没必要开这个选项。
- 对称性扩展：我们的 T1 右手持拍，左右不对称，镜像增强会把「左手持拍」的样本混进来，整体策略不宜直接开；只有下肢或步态这类子任务才可能用上（推断）。
- 理论上可以在 Isaac Lab 2.3.2 上手动装回 rsl-rl-lib 3.0.1，省去移植：2.3.2 wrapper 新增的 `state_dependent_std` 参数会被 3.0.1 `ActorCritic.__init__` 的 `**kwargs` 吞掉并打出警告。但这偏离官方锁定，未经测试。

### Gaps
- 没有拿到并运行课程提供的 AMP-PPO，以上破坏点是根据源码 diff 推断的，没有逐项实测。
- `zitongbai/rsl_rl feature/amp` 相对上游 3.2.0 改了哪些文件、能否降回 3.1.2，没有做 diff。
- amp-rsl-rl 在 rsl-rl-lib 3.1.2 下是否通过测试，没有找到 CI 或说明。

## 问题 3：Isaac Lab 2.2 → 2.3 常见的破坏性 API 变化（manager-based 环境、传感器、执行器、事件）

### Takeaway
官方没有专门的 2.2→2.3 迁移指南；变化散落在发布说明和各扩展的 CHANGELOG 里。2.3.x 下面换成了 Isaac Sim 5.1。最容易让任务代码出问题的有：RSL-RL 3.x 集成（TensorDict 观测，`obs_groups` 成为必填，归一化开关改名）、ContactSensor 判定接触的阈值从 1.0 改为 0.0、终止项记账方式变化、`set_external_force_and_torque` 弃用、执行器配置拆文件、未指定时 `effort_limit` 改从 USD 读取、pickle 配置工具被移除、若干工具模块挪位置（logger、`pretrained_checkpoint`、`sim.utils`），以及 Isaac Sim 5.1 URDF 导入器的 merge-joints 回归（2.3.1 已修复）。

### Cited Findings
- 版本对应：v2.2.1 = isaaclab 0.45.9 / isaaclab_rl 0.2.4 / isaaclab_tasks 0.10.47；v2.3.0 = 0.47.2 / 0.4.4 / 0.11.6；v2.3.2 = 0.54.2 / 0.4.7 / 0.11.12 —— 各 tag 的 `config/extension.toml`（[v2.3.2 isaaclab](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/config/extension.toml)）
- 发布日期：v2.2.0 2025-08-07，v2.2.1 2025-08-29，v2.3.0 2025-10-28，v2.3.1 2025-12-04，v2.3.2 2026-02-02；随后是 v3.0.0-beta 2026-03-17、v3.0.0-beta2 2026-06-17、v3.0.0-EA 2026-09-16、v3.0.0 2026-10-20 —— [releases](https://github.com/isaac-sim/IsaacLab/releases)
- v2.3.2 的说明：「This will be the final release from the current main branch」，此后开发转到 `develop` 分支，朝 3.0 推进 —— [v2.3.2](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.2)
- v2.3.2 的 `docs/source/migration/` 里只有从 IsaacGymEnvs、OmniIsaacGymEnvs、Orbit 迁移的指南，外加与 Isaac Gym 的仿真对比，没有 2.x 之间的迁移文档 —— [v2.3.2 docs/source/migration](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2/docs/source/migration)
- **RSL-RL wrapper（v2.2.1 → v2.3.2）：**
  - `RslRlVecEnvWrapper` 去掉了 `num_obs`、`num_privileged_obs` 的推导；
  - `get_observations()` 由返回 `(obs_dict["policy"], {"observations": obs_dict})` 改为返回 `TensorDict(obs_dict, batch_size=[num_envs])`；
  - `reset()` 返回 `(TensorDict, extras)`；
  - `step()` 返回的观测改为 TensorDict，不再往 `extras["observations"]` 里塞观测；
  —— [vecenv_wrapper.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py)
- **Runner 配置：** 新增 `RslRlBaseRunnerCfg`；`obs_groups: dict[str, list[str]] = MISSING` 成为必填；`empirical_normalization` 标为弃用，改用 `actor_obs_normalization`、`critic_obs_normalization`；`RslRlOnPolicyRunnerCfg` 加了 `class_name = "OnPolicyRunner"`；策略配置新增 `state_dependent_std` —— [rl_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py)
- **v2.3.0：**
  - 基于 Isaac Sim 5.1；
  - 「Removes extra calls to write simulation after reset_idx」(#3446)；
  - 修复 skrl 训练/播放脚本在用 `--agent` 时的配置，并重命名 agent 配置变量 (#3643)；
  - aarch64 上 torch 升到 2.9，ONNX opset 由 11 升到 18 (#3706)；
  - isaaclab_rl 新增 onnxscript 依赖 (#3722)；
  - 标为 Breaking 的两项：删除 nutpour/exhaust pipe 环境中未使用的 `relevant_link_name` 参数 (#3651)、IO descriptor 日志目录移到 logs 下 (#3434)；
  - 已知问题：Python 升到 3.11 后 ROS2 docker 镜像暂不可用；上一版 Isaac Sim 有物理和渲染性能回退的报告；
  —— [v2.3.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.0)
- **v2.3.1：**
  - manager-based 工作流的终止日志行为改变，`get_done_term` 现在返回当前步的值，而不是上一回合的值；
  - Isaac Sim 5.1 的 URDF 导入器不再支持 merge joints 标志，2.3.1 把导入器升到 2.4.31 恢复该功能，并计划以后弃用此标志；
  - 「Uses effort_limit from USD if not specified in actuator cfg」(#3522)；
  —— [v2.3.1](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.1)
- **v2.3.2：**
  - 执行器配置拆成多个文件以避免循环导入 (#3994)；
  - 移除配置加载/保存对 pickle 的依赖 (#3709)；
  - 用 Isaac Lab 自己的实现替换 Isaac Sim 的 `stage_utils`、`prim_utils`、`nucleus_utils` (#3921/#3923/#3924)；
  - 关节黏性摩擦和动摩擦的随机化与 Isaac Sim 5.0 对齐 (#3318)；
  - 防止刚体质量被随机化到零或负值 (#4060)；
  - 修复关节限位附近的速度噪声 (#3989)；
  - 修复激活接触传感器时的阈值处理 (#3498)；
  - ContactSensor 增加摩擦力报告 (#3563)；
  - IMU 自动寻找有效父 body (#3864)；
  - direct 环境改用字符串形式的导入注册到 Gymnasium (#3803)；
  - Gymnasium 升到 1.2.1 (#3696)；
  - 新增 wrench composer，可在同一 body 上叠加多个力/力矩 (#3287)；
  - 修复关节参数随机化的索引错误 (#4051) 和关节随机化中缺失的执行器索引 (#3447)；
  —— [v2.3.2](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.2)
- **核心 CHANGELOG（0.45.9 之后到 0.54.2 的 Changed/Removed 条目）：**
  - 0.48.0（2025-11-03）：「Detected contacts are reported with the threshold of 0.0 (instead of 1.0)」，接触检测更敏感；
  - 0.47.9（2025-11-05）：TerminationManager 把每步终止和上一回合终止分开记账；
  - 0.47.10：`rerender_on_reset` 弃用警告；
  - 0.47.0：移除 pickle 工具，配置只能用 yaml 保存和加载；
  - 0.48.2：`isaacsim.core.utils.torch.set_seed` 改为 `isaaclab.utils.seed.configure_seed`；
  - 0.48.4：重构执行器配置相关模块，修复循环导入；
  - 0.50.7：`pretrained_checkpoint.py` 移到 `isaaclab_rl.utils`；
  - 0.51.0：`isaaclab.sim.utils` 重组为 stage/prims 两部分并删掉大量未用函数，`logger.py` 移到 `isaaclab.utils`，`nucleus` 子模块挪到测试依赖目录；
  - 0.51.1：环境基类不再保存 Isaac Sim 版本，改用 `isaaclab.utils.version.get_isaac_sim_version`；
  - 0.53.0：传感器内部视图改用 `XformPrimView`，不再用 Isaac Sim 的 `XformPrim`；
  - 0.53.2：`Articulation/RigidObject/RigidObjectCollection.set_external_force_and_torque` 弃用，改用 `permanent_wrench_composer.set_forces_and_torques`；
  - 0.54.0：Camera 改用 Fabric 后端；
  - 0.46.2：修复 `randomize_actuator_gains` 缺失执行器索引；
  - 0.46.0/0.46.6：解析 instanced prim 成为默认行为；
  —— [isaaclab CHANGELOG（v2.3.2）](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/docs/CHANGELOG.rst)
- 执行器目录：v2.2.1 有 `actuator_base.py`、`actuator_cfg.py`、`actuator_net.py`、`actuator_pd.py`；v2.3.2 另有 `actuator_base_cfg.py`、`actuator_net_cfg.py`、`actuator_pd_cfg.py`，`actuator_cfg.py` 仍在 —— [v2.3.2 actuators](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2/source/isaaclab/isaaclab/actuators)
- isaaclab_rl CHANGELOG（0.2.4 之后）：0.4.7 把 `pretrained_checkpoint` 子模块放进 `isaaclab_rl.utils`（原在 `isaaclab.utils`）；0.4.6 rl_games wrapper 支持 RL 设备与仿真设备分离 —— [isaaclab_rl CHANGELOG](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/docs/CHANGELOG.rst)
- 社区遇到的实际例子：legged_lab 适配 2.3.2 时修改了 `pretrained_checkpoint` 的导入路径 —— [legged_lab README](https://github.com/zitongbai/legged_lab)

### Inferences
- 对接触类奖励和终止（足底接触、非期望接触、球拍触球判定）影响最大的是 0.48.0 的接触阈值 1.0→0.0：同样的 `threshold` 配置下，2.3.2 会报告更多接触，奖励统计会悄悄变化。迁移后建议重标定这类项。
- 如果课程任务或推扰事件直接调用 `set_external_force_and_torque`，2.3.2 只是弃用警告，不会报错；但 3.0 很可能删掉，宜趁迁移改用 wrench composer。
- 执行器配置拆分后 `actuator_cfg.py` 仍保留，`from isaaclab.actuators import ImplicitActuatorCfg` 这类包级导入大概率不受影响；直接从子模块导入私有名字的代码才可能出问题（未逐个核对 `__init__` 导出）。
- 若 T1 资产是 URDF 并依赖 merge fixed joints（比如把球拍合并到手部 link），必须用 ≥2.3.1，否则会碰到 Isaac Sim 5.1 的导入器回归。
- 若 T1 执行器配置里没写 `effort_limit`，2.3.1 起会改从 USD 读取，力矩上限可能与 2.2.1 下训练时不同。
- 训练脚本里用 `dump_pickle` 保存 env/agent 配置的旧代码会失效（0.47.0 移除了 pickle 工具），需要改用 yaml。

### Gaps
- `docs/source/refs/migration.rst` 的内容没有读；Isaac Sim 5.1 自己的发布说明没有直接查看。
- 没有逐文件 diff manager-based 环境的 MDP 函数（`isaaclab.envs.mdp.*`）在 2.2.1 与 2.3.2 之间的签名变化，只依据了 CHANGELOG。
- 课程任务实际用了哪些 API，不在本次研究范围内，无法判断哪些条目真的会触发。

## 问题 4：如何把「高层网络 + 冻结的潜空间解码器/低层策略」或「残差策略 + 基策略」连同观测归一化打包成单个 TorchScript/ONNX？script 与 trace 各有什么坑？

### Takeaway
Isaac Lab 2.3.2 和 RSL-RL 3.1.2 都没有现成的组合策略导出器。Isaac Lab 的 `export_policy_as_jit` 只会深拷贝**一个** `policy.actor` 加**一个**归一化器（外加可选的 RNN），再用 `torch.jit.script` 导出。各项目的通行做法是手写一个包装 `nn.Module`，把所有子网络、归一化器、固定的仿射变换（先验均值/方差、动作缩放、默认关节角）都放进去。只要涉及控制流，就用 `torch.jit.script` 而不是 `trace`。TorchScript 自 PyTorch 2.5 起已标为弃用，但截至 2.15.0 仍随版本发布。Isaac Lab 自己的整条流水线导出工具 LEAPP 只在 3.0 系列里有。

### Cited Findings
- Isaac Lab 2.3.2 的 `_TorchPolicyExporter`：
  - 若有 `policy.actor`，深拷贝它（否则用 `policy.student`），循环网络另外拷贝 `memory_a.rnn`；
  - 归一化器为空时用 `nn.Identity()`；`forward(x)` 就是 `self.actor(self.normalizer(x))`；
  - 循环网络把 `hidden_state`、`cell_state` 注册为 buffer，在 `forward` 里原地更新，并用 `@torch.jit.export` 暴露 `reset()`；
  - `export()` 先 `self.to("cpu")`，再 `torch.jit.script(self)` 并保存；ONNX 版结构相同，循环网络把隐状态作为显式输入输出；
  —— [exporter.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter.py)
- Isaac Lab 2.3.2 的 `play.py` 取 `runner.alg.policy`（或 `actor_critic`），依次尝试 `actor_obs_normalizer`、`student_obs_normalizer` 作为归一化器，然后调用 `export_policy_as_jit(...)` 和 `export_policy_as_onnx(...)` —— [play.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/scripts/reinforcement_learning/rsl_rl/play.py)
- RSL-RL 3.1.2 的 `EmpiricalNormalization.forward` 是 `(x - self._mean) / (self._std + self.eps)`；`update()` 和 `inverse()` 用 `@torch.jit.unused` 标注，因此整个模块可以被 script —— [normalization.py](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/networks/normalization.py)
- RSL-RL 从 v4.0.0 起提供 `runner.export_policy_to_jit()`（内部 `torch.jit.script`）和 `export_policy_to_onnx()`（内部 `torch.onnx.export`）；3.1.2 中没有 —— [v4.0.0](https://github.com/leggedrobotics/rsl_rl/releases/tag/v4.0.0)、[main on_policy_runner.py](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/runners/on_policy_runner.py)
- BeyondMimic 的做法：子类化导出器，`forward(x, time_step)`，在 ONNX 元数据里写入关节名、刚度、阻尼、默认关节角、观测名、动作缩放等，部署端据此配置 PD 并重建观测 —— [exporter.py](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/utils/exporter.py)
- ProtoMotions 的做法：G1 部署模型目录下有 `compiled_models/unified_pipeline.onnx` 和 `unified_pipeline.yaml`；README 说导出的是「a single ONNX model (with observation computation baked in)」，部署端只需提供原始传感器信号 —— [g1-bones-deploy](https://github.com/NVlabs/ProtoMotions/tree/main/data/pretrained_models/motion_tracker/g1-bones-deploy)、[README](https://github.com/NVlabs/ProtoMotions)
- Isaac Lab 的 LEAPP（「Lightweight Export Annotations for Policy Pipelines」）把策略连同观测处理、动作处理和循环状态一起导出为 `.onnx`（默认）或 `.pt`，另附元数据和 `.safetensors` 形式的反馈状态初值；它的工作方式是「traces tensor operations」，不支持依赖运行时张量值的 `if/for/while`，也不支持 Warp 操作，并建议保持 `--validation_steps` 大于 0 以比对导出结果 —— [LEAPP 文档](https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/05_leapp/exporting_policies_with_leapp.html)
- LEAPP 于 2026-05-03 合入（「Adds LEAPP export integration」#5105），只出现在 v3.0.0-beta2、v3.0.0-EA、v3.0.0 中，不在 2.3.2 里 —— [PR #5105](https://github.com/isaac-sim/IsaacLab/pull/5105)（`git tag --contains` 核对）
- PyTorch 源码中 TorchScript 相关 API 的 docstring 标注「.. deprecated:: 2.5 TorchScript is deprecated, please use ``torch.compile`` instead.」—— [torch/jit/__init__.py](https://github.com/pytorch/pytorch/blob/main/torch/jit/__init__.py)；PyTorch 文档的 TorchScript 语言参考页带有弃用提示，指向 torch.export（据搜索结果摘要）—— [TorchScript Language Reference](https://docs.pytorch.org/docs/stable/jit_language_reference.html)；PyTorch 最新发布为 v2.15.0（2026-10-28）—— [pytorch releases](https://github.com/pytorch/pytorch/releases)
- `torch.jit.trace` 的官方警告：「Tracing only correctly records functions and modules which are not data dependent (e.g., do not have conditionals on data in tensors)…」；「Tracing will not record any control-flow like if-statements or loops」；training 和 eval 下行为不同的操作，「will always behave as if it is in the mode it was in during tracing」—— [torch/jit/_trace.py](https://github.com/pytorch/pytorch/blob/main/torch/jit/_trace.py)
- TWIST 导出时用的是 trace：日志显示保存为 `traced_actor`（`…-jit.pt`）—— [README](https://github.com/YanjieZe/TWIST)
- 分层结构 sim2sim 的实际困难：有用户在 Isaac Lab（PhysX，`dt=0.005`、decimation 4 → 50 Hz，与我们的设置相同；原帖同时写着「PhysX 2000 Hz」，与 0.005 s 自相矛盾）里训了「高层切换器 → 64 维目标帧 AMP actor → **冻结**的 BeyondMimic/ProtoMotions 跟踪器（157 维观测 → 29 个关节目标）」。在 MuJoCo 里单跑跟踪器正常，组合后约 1 s 就摔倒。维护者回复称没找到这种「跟踪器 + RL actor」组合不重训就迁到 MuJoCo 的公开验证例子，并指出复现中基座线速度被转到机体系两次等差异；该 issue 于 2026-10-26 关闭，没有确认的解法 —— [Issue #7750](https://github.com/isaac-sim/IsaacLab/issues/7750)
- 社区的融合导出例子（二手来源）：SONIC X2 模型卡描述了把编码器和解码器融合成一个 ONNX 图的跟踪策略，ONNX 与 PyTorch 在 MuJoCo sim2sim 中输出一致到 1e-5 以内 —— [huggingface.co/tinkerbuggy/sonic-x2](https://huggingface.co/tinkerbuggy/sonic-x2)；《Embrace Collisions》则把低层全身策略（含 Transformer 编码器）导出为单个 ONNX，高层指令在另一台笔记本上运行，两者经 ROS2 通信 —— [arXiv 2502.01465](https://arxiv.org/pdf/2502.01465)
- LATENT 需要打包的计算（论文给出）：$a^{full}=[D(s_t,\ \mu^p+\lambda\sigma^p\tanh(a^{latent})),\ a^{correct}]$，即高层输出 → tanh → 用状态条件先验 $(\mu^p,\sigma^p)$ 做仿射 → 解码器 → 与右腕修正量拼接 —— [arXiv HTML](https://arxiv.org/html/2603.12686v1)

### Inferences
- **推荐结构**（综合以上各家做法）：写一个 `DeployPolicy(nn.Module)`，持有：
  - (a) 高层 actor 及其 `EmpiricalNormalization` 的深拷贝；
  - (b) 冻结的解码器（以及先验网络）或低层 actor，连同它们各自的归一化器；
  - (c) 用 `register_buffer` 保存的常量：先验缩放 λ、动作缩放、默认关节角、关节限位。
  - `forward(obs: Tensor) -> Tensor` 按**固定的整数切片**从扁平观测里取出各子网的输入，依次计算后输出 23 维关节目标：$q^{target} = q^{default} + s\cdot a$；若训练时用了 Isaac Lab `JointPositionAction` 的 `scale`/`use_default_offset` 语义，要照此复现。
  - 全程只取均值，不构造 `torch.distributions`，`eval()` 后在 CPU 上 `torch.jit.script`。
- **残差 + 基策略**的打包相同：`a = a_base(norm_b(o_b)) + α·a_res(norm_r(o_r))`。注意两个子策略的归一化统计量相互独立，各用各的，不能共用。
- **为什么选 script：** 这类组合常带条件分支（技能切换、是否启用修正量、按相位门控）。trace 会把记录时走的那条分支固化下来，script 才能保留。没有分支时 trace 也行，但仍需用多组输入做一致性比对。
- **script 的常见坑：**
  - TensorDict、Python dict 观测不能作为 script 函数的参数，应在包装器外部把观测拼成扁平张量；
  - 子模块里的 Python 侧方法要用 `@torch.jit.unused` 或 `@torch.jit.ignore` 排除（RSL-RL 的归一化器已经这样做）；
  - 属性类型要固定，不能在 `forward` 中改变 Python 对象。
- **`state_dependent_std` 的坑：** Isaac Lab 2.3.2 导出器直接用 `policy.actor`，没有像 `act_inference` 那样切片 `[..., 0, :]`。若开了 `state_dependent_std`，导出的模型会输出 (…, 2, A)。这是由源码推断的，未实测；自写包装器时调用 `act_inference` 的等价逻辑即可规避。
- **观测历史和动作历史：** 若低层跟踪器需要历史帧或上一步动作，应仿照 Isaac Lab 处理 RNN 的方式，用 buffer 保存状态并暴露 `reset()`。但交付要求是「确定性、观测向量 → 23 个关节目标」，更稳妥的做法是让上一步动作和历史都进入外部观测向量，模型本身保持无状态。
- **TorchScript 已弃用：** 导出时固定 torch 版本，并在评测方的运行时（一般是 `torch.jit.load` 后在 CPU 上推理）做一次加载与数值比对（同一批观测，最大误差小于 1e-5 量级）；可选用 `torch.jit.freeze` 做推理优化。ONNX 方面，Isaac Lab 2.3.0 起 opset 已从 11 升到 18，并依赖 onnxscript。
- **issue #7750 的教训：** 冻结的低层在组合后往往对输入分布非常敏感。高层输出必须落在低层训练时见过的指令分布里（LATENT 用 tanh 加先验均值/方差来约束潜动作，正是为了这一点）；观测拼接里的坐标系转换要逐项单元测试。

### Gaps
- 没有找到 Isaac Lab/RSL-RL 生态里「高层 + 冻结解码器 → 单个 TorchScript」的公开、可运行的完整示例；ASE、CALM、PULSE 的原始代码是否导出过高低层合一的模型，也没有核实。
- PyTorch 没有公布 TorchScript 的移除时间表；Isaac Sim 5.1 / Isaac Lab 2.3.2 实际自带的 torch 版本没有核对（setup.py 只写 `torch>=2.7`，使用 cu128 源）。
- PyTorch 文档的 `jit.html` 用 WebFetch 抓取为空，弃用说明以源码 docstring 为准；语言参考页的措辞来自搜索摘要。

## 问题 5：各仓库报告的实际算力（环境数、GPU、训练时长）

### Takeaway
公开的数字差别很大。轻量单动作跟踪器在单张消费级 GPU 上约需几十分钟到一天（HoloMotion SuperMimic：RTX 5090 上 30 分钟跑通 LAFAN1 40 段中的 32 段；HOVER 学生阶段 0.27 h；TWIST：RTX 4090 上 1–2 天）。大数据集通用跟踪器和潜空间技能模型需要多卡（ProtoMotions：AMASS 用 4×A100 训练 12 h；LATENT：8 GPU）。BeyondMimic、Isaac Lab humanoid_amp、amp-rsl-rl、legged_lab 都没有公布挂钟时间。

### Cited Findings
- ProtoMotions：在 4 张 A100 上 12 小时内学完 AMASS（40+ 小时）；更大规模的 BONES 数据用过 24 张 A100，每张卡分摊 13K 段动作；换机器人后学 AMASS 技能同样约 12 小时 —— [README](https://github.com/NVlabs/ProtoMotions)
- HOVER 教师阶段 100,000 次迭代：RTX 4090 每次 0.84 s，共 23.3 h；RTX A6000 每次 1.90 s，共 52.8 h；L40 每次 1.61 s，共 44.6 h。学生阶段 10,000 次迭代：RTX 4090 0.27 h，A6000 0.50 h，L40 0.49 h —— [README](https://github.com/NVlabs/HOVER)
- TWIST：「The training can be run on a single Nvidia RTX 4090 with 24G memory in 1~2 days.」—— [README](https://github.com/YanjieZe/TWIST)
- HoloMotion SuperMimic：选定的 MuJoCo 方案「achieved 80% success: 32 of 40 complete LAFAN1 training clips after 30 minutes on one RTX 5090」；验证过的 actor 约 9M 参数；实验用过 RTX 4090 和 RTX 5090；最低显存要求尚未确定 —— [supermimic.md](https://github.com/HorizonRobotics/HoloMotion/blob/master/docs/supermimic.md)
- HoloBoxing：在冻结的 HoloMotion 之上，额外单 GPU 训练约 7 分钟学会拳击 —— [README](https://github.com/HorizonRobotics/HoloMotion)
- LATENT：「We train our policy in parallel on 8 GPUs」，GPU 型号、环境数和各阶段时长均未说明；控制 50 Hz，仿真 2000 Hz —— [arXiv HTML](https://arxiv.org/html/2603.12686v1)
- BeyondMimic：跟踪的 PPO 超参为 max iterations 30,000、每个环境 24 步、actor/critic [512, 256, 128] ELU、学习率 1e-3、5 个 epoch、4 个 mini-batch、desired KL 0.01；消融中一个较易的动作在自适应采样下约 2k 次迭代、不用时约 4k 次；训练 GPU 和挂钟时间都没给 —— [arXiv 2508.08241v4](https://arxiv.org/html/2508.08241v4)
- mjlab 跟踪示例用 `--env.scene.num-envs 4096`，文档没写时长 —— [mjlab 文档](https://mujocolab.github.io/mjlab/main/source/training/motion_imitation.html)
- Isaac Lab humanoid_amp 默认 4096 个环境、30 Hz 控制（`dt=1/60`，decimation 2）、skrl 每轮 16 步，没有公布训练时长 —— [env cfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/direct/humanoid_amp/humanoid_amp_env_cfg.py)、[skrl cfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/direct/humanoid_amp/agents/skrl_walk_amp_cfg.yaml)
- 二手、未核实：搜索摘要称 realmimic（SuperMimic 复现）在一张 RTX 4090 上 10.5 h 训练 86,000 次迭代（BONES-SEED）—— [huggingface.co/kevinhenryz/realmimic](https://huggingface.co/kevinhenryz/realmimic)

### Inferences
- 我们的任务是 20 段、约 52 s 的数据，在 96 GB 的 Blackwell 单卡上跑 4096–8192 个环境。单个 AMP 或跟踪策略的量级更接近「单卡几十分钟到十几小时」的轻量区间（参照 SuperMimic、HOVER 学生阶段、TWIST），而不是 ProtoMotions、LATENT 的多卡规模。RTX 5090 也是 Blackwell 架构，SuperMimic 的 30 分钟数字最可参考，但它用的是 MuJoCo Warp 路线；Isaac PhysX 路线的时长文档里没有单独给出。
- HOVER 的 4090/A6000/L40 对比表明，同一任务在不同卡上每次迭代的耗时可差 2 倍以上，Isaac Lab 任务的耗时还强烈依赖环境数与传感器配置。以上数字只能作量级参考。

### Gaps
- BeyondMimic、Isaac Lab humanoid_amp、AMP_for_hardware、amp-rsl-rl、legged_lab 都没有找到公开的挂钟训练时间。
- LATENT 的 GPU 型号与各阶段（跟踪器、蒸馏、高层）时长，论文正文未给。
- 没有找到在 Blackwell 数据中心卡（96 GB 级）上运行 Isaac Lab 2.3.x 人形 AMP/跟踪任务的公开基准；也没有核实 MimicLite「8 张 RTX 4090 上 3 小时」这一说法（仅出现在搜索摘要，其 README 中未找到）。
