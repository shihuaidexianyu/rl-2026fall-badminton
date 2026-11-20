# T1 从零训练管线（按 TODO.md 实现）

本文件记录 `TODO.md` 各节在代码中的落点、运行命令和当前状态。全部策略从零训练，不加载任何历史检查点。

## 代码位置

| TODO 小节 | 实现 |
| --- | --- |
| §1.1 时钟与延迟 | `skill/contract.py`（`PHYSICS_DT=0.001`、`DECIMATION=20`、`delay_steps`）；`assets/robots/booster.py` 与官方 play 分支一致（`min_delay=10`、`max_delay=40` 个 1 ms 子步）。环境在每次 reset 时按秒值重采样延迟：课程早期固定 10 ms，之后 10–40 ms 均匀。`--debug_clock` 切到 5 ms × 4，只用于无球步法调试。 |
| §1.2 坐标系 | `skill/contract.py`：`world_to_heading`（H 系，只随根 yaw 旋转）、`mirror_court`。单机器人环境始终在 player-0 半场（x<0），等价于官方观测的镜像规范系。Actor 不接收绝对球场 (x, y)。 |
| §1.3 动作合约 | `skill/contract.py: ActionContract`：`q_raw → clip 到软限位 → q_target → a_sent`。PPO 存 `a_raw` 及其 log-prob（RSL-RL 在 `act()` 中采样后直接存储；env 内部裁剪，runner 设 `clip_actions=None`）。延迟队列收到 `q_target`；观测里的上一步动作和历史都是 `a_sent`。动作变化率按 `(q_target[t]-q_target[t-1])/policy_dt` 计算；软限位惩罚针对实际关节角 `q`。 |
| §2 子步锁存与 Reset | `tasks/direct/t1_skill/skill_env.py: step()`。20 个 1 ms 子步中记录拍心、拍面法线、拍速、角速度和球状态；`_latch_ball_events` 从接触传感器 20 帧历史中找出首个接触子步，冻结它**之前那一微步**的 `pre_u_contact_W = v + ω × r`、拍面局部 (y, z)、`contact_z_W`、`pre_ball_vel_W`，每个 `shot_id` 只结算一次。过网和落地用子步轨迹插值判断。中间子步发生跌倒时，记下该子步，之后的球事件不再计入。超时时先拷贝含 `obs_{t+1}` 的 `terminal_obs`，再只 reset 结束的环境（延迟队列、历史、锁存都只清该环境）。`skill/ppo.py: TerminalBootstrapPPO` 用 `V(terminal_obs)` 做截断 bootstrap。 |
| §3 观测与网络 | `skill/obs_layout.py`：Actor 203 维 = 本体 79 + 历史 92 + 球拍 15 + 命令 17；Critic 222 维 = Actor + 真实 H 系线速度 3 + 双足触地/法向力 4 + 拍角速度与落点预估 6 + 环境参数 6。历史在 reset 时用初态重复填充。网络为 MLP 512-256-128，ELU，可学习 log_std。 |
| §3.3 PPO | `tasks/direct/t1_skill/agents.py`：24 步、gamma 0.99、lam 0.95、lr 3e-4、KL 0.01、clip 0.2、5 epoch、8 minibatch、entropy 0.003、grad 1.0。 |
| Stage 0 | `scripts/skill/stage0_checks.py`（64 个环境，5 项检查加一项站立探针）。 |
| Stage 1A | 任务 `T1-Skill-Move-v0`（1A-1 速度跟踪，自动课程）、`T1-Skill-MoveStop-v0`（1A-2 巡航急停 + S1b 日程）。验收用 `scripts/skill/eval_s1b.py`。 |
| Stage 1B | `skill/swing_reference.py` 由 4 个关键帧经 FK 求解，冻结到 `skill/data/serve_reference_z095.json`。`scripts/skill/bc_serve_init.py` 做轻量 BC 热启动。任务 `T1-Skill-Serve-v0`（Phase 1）、`T1-Skill-ServeP2-v0`（Phase 2）。验收用 `scripts/skill/eval_serve.py`。 |
| Stage 2 接球 | 任务 `T1-Skill-Mixed-v0`（30/30/40 混合，`env.receive.level=2a|2b|2c`）、`T1-Skill-ReceiveEval-v0`（只有接球）。`scripts/skill/eval_receive.py --level L` 输出全样本合法回球率（漏球、犯规、摔倒都计入分母）。`scripts/skill/gate_receive.py` 读取 S1b、发球、接球三份报告，按 `skill/receive_gate.py` 判定是否晋级。 |
| 定点无球轨迹 | `T1-Skill-StaticReturn-v0`：固定站位，不发射球、不启用碰撞；`racket_trajectory.py`、`racket_state.py` 为纯 torch。以指定 `t*`、甜区位置、拍速向量和拍面法向构造完整轨迹，密集跟踪位置/速度/拍面，并在 `t*` 检查终端状态。`eval_static_return.py` 报告全样本拍态成功率、整段轨迹误差与跌倒率，不设晋级门槛。 |
| Stage 3 导出 | `scripts/skill/export_policy.py`：TorchScript，内含归一化与软限位裁剪，输出官方 23 维 `a_sent`。离线检查：1000 组随机输入 max diff、batch 无关性、5 s 混合场景闭环（导出网驱动、逐步对比训练路径动作，以及同种子轨迹与训练路径一致），以及网络本身的 CPU 延迟，全部通过时 `export_checks_passed=true`。官方 play 入口与前处理耗时未验证，所以报告里 `deployment_verified` 恒为 false。 |
| §6 诊断 | S1b：停稳前速度、到位率、截止稳定率、跌倒率、力矩/裁剪饱和率，以及按方向和距离的分组。发球：合法触球、甜区、`pre_u_contact_x`、`v_out` 三维、过网、落界、高球违例、跌倒。 |

## 固定 S1b

`skill/s1b.py` 逐字移植自原评测器（`rl-2026fall-badminton` 提交 `4b509d6` 的 `code/lessons.py`、`env.py`、`rewards.py`、`diagnose_s1b.py`），包括场景分布（6×6 分层出生点、yaw ±π、关节扰动、0.1–2.0 m 目标、时限公式与 20/40/40 分档）、稳定判据（0.2 m、0.25 m/s、0.5 rad/s、倾角 15°、有脚支撑且球拍未触地、持续 0.3 s）、种子 42、256 个环境 × 750 步和统计分母。门槛：停稳前速度 ≥ 0.55 m/s，到位 ≥ 60%，截止稳定 ≥ 60%，跌倒 ≤ 2%。

## 命令

```bash
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH=$PWD/source/badmintonlab_game   # 让本仓库优先于 .venv 里 editable 安装的 sibling 仓库

python -m pytest -q tests                              # 纯 torch 单元测试，无需 Isaac Sim
python scripts/skill/stage0_checks.py --headless       # Stage 0，结果写入 logs/stage0/stage0_report.json

python scripts/skill/train.py --task T1-Skill-Move-v0 --headless --run_name p1a1
python scripts/skill/train.py --task T1-Skill-MoveStop-v0 --headless --run_name p1a2 --init_checkpoint <p1a1 model>
python scripts/skill/eval_s1b.py --headless --checkpoint <model.pt>

python scripts/skill/bc_serve_init.py --headless
python scripts/skill/train.py --task T1-Skill-Serve-v0 --headless --run_name serve_p1 \
    --init_checkpoint logs/rsl_rl/t1_skill/bc_serve_init/model_0.pt
python scripts/skill/train.py --task T1-Skill-ServeP2-v0 --headless --run_name serve_p2 --init_checkpoint <p1 model>
python scripts/skill/eval_serve.py --headless --phase 2 --checkpoint <model.pt>

python scripts/skill/train.py --task T1-Skill-StaticReturn-v0 --headless --run_name static_return \
    --init_checkpoint logs/frozen/M_serve_pass.pt
python scripts/skill/eval_static_return.py --headless --checkpoint <model.pt>

python scripts/skill/export_policy.py --checkpoint <model.pt>
```

注意：`.venv` 里 editable 安装的 `badmintonlab_game` 指向 `rl-2026fall-badminton`，所以必须设置 `PYTHONPATH`，否则会导入错误的代码。

## 与 TODO 起始配置的偏差（均按日志调整）

- **速度跟踪加宽核**：只用 TODO 的 0.25 m/s 窄核时，第一次 1A-1 训练停在站立不动的局部最优（跟踪核均值 0.38，恰好等于站立基线 0.387）。为此加了纯加法的宽核伴随项（线速度 1.5·exp(-e²/0.6²)，偏航 0.5·exp(-e²/1.0²)），对应 Stage 0 第 3 条允许的"宽核 + 保底"写法。
- **根高度目标**：取 0.63 m，即 Stage 0 探针测得的默认姿态站立高度（低 PD 增益下比运动学高度 0.68 m 低约 5 cm）。
- **初始探索 std**：0.3（动作单位）。腿部动作尺度约 1.5 rad/单位，std 1.0 会把机器人直接甩倒。
- **M2 降低 entropy（运行 `p1a2_lowent`）**：在 `p1a2_still` 的基础上只改 `entropy_coef` 0.003→0.001，从 `p1a2_still/model_600` 续训。依据：两组 M2 训练的策略噪声 std 从 0.39 涨到 0.50–0.57，`Loss/entropy` 持续上升；训练时采样到的动作带噪声，静止判据（角速度 ≤0.5 rad/s 连续 0.3 s）几乎不可能满足，训练日志的到位率因此一直是 0，`arrive_event` 奖励也从未发放过；而确定性评测的到位率是 24–34%。entropy 在 goal 允许自主调整的范围内。
- **目标附近的停稳奖励只在脚部支撑时发放（运行 `p1a2_feet`，`env.rewards.stop_require_feet=true`）**：`stop_speed`、`stop_ang_vel`、`stop_heading` 额外要求"有脚着地且没有手、臂、膝、球拍触地"，与 S1b 稳定判据一致。依据：`p1a2_still` 从 400 轮到 600 轮，目标附近的角速度中位数从 0.96 降到 0.54 rad/s，但球拍触地的步数比例从 7% 涨到 47%，S1b 跌倒从 4% 涨到 20%，到位从 34% 降到 15%，说明策略靠拄球拍压低角速度来骗奖励。默认关闭，所以已有运行的行为不变。条件是至少一只脚着地（`support.any(-1)`），不要求双脚同时着地，与 S1b 只要求脚部支撑一致；早期记录里写的“双脚支撑”是笔误。
- **步法任务中球拍触地记为命令失败（`env.rewards.racket_fail_rule`，默认开启；`racket_fail=-2.0`）**：在 vel、cruise_stop、s1b 三类任务里，`_racket_on_ground()`（与 S1b 稳定判据同一检测、同一阈值 `s1b.FOOT_FORCE_THRESHOLD`）第一次为真时，当前命令记为失败，付一次 `racket_fail` 事件。此后到下一条命令发出前，`goto_pos`、`stop_*`、`arrive_event` 都不发放。逻辑在纯 torch 的 `skill/footwork.py`，测试在 `tests/test_footwork.py`。这条规则不终止回合，不写 `fallen`、`ready_seen`、`stable_time`、`command_scored`，所以 S1b 的场景、判定、门槛和跌倒率统计都不变；与跌倒同一步发生时只算跌倒。发球、接球不受影响。日志单独记 `Task/goto/racket_fail_rate`（每条命令）和 `Task/{vel,cruise_stop,s1b}/racket_fail_rate`（每回合）；`eval_s1b.py` 新增诊断列 24“命令期间球拍是否触地”，门槛仍只读 0–12 列。依据：`doc/reward_design_review.md` §1.2。`p1a2_still` 600–800 轮的检查点里，目标附近不稳的步数有 47–57% 是球拍触地，而 `non_foot_support` 只有 −0.2×dt，`stop_require_feet` 之后 `goto_pos` 仍在拄拍时照常发放。设为 `false` 即恢复旧奖励，便于 A/B。
- **显式站立阶段的低角速度奖励（`env.rewards.stand_ang_vel`，默认 0，A/B 时设为 1.0）**：只覆盖速度任务中速度和转向都为零的命令，以及 S1b 初始保持、命令间保持；不增加静止样本比例，也不作用于发球或接球。奖励为 `weight * exp(-|w|^2 / stop_ang_sigma^2)`，要求至少一只脚支撑、无非足触地，球拍失败命令不发放。依据：`doc/reward_design_review.md` §1.1 与 §3 第 2 项；两组 racket_fail 的 200 轮 S1b 中，进入目标区后不稳仍有 72–75% 主要卡在角速度。
- **定点任务使用无球“轨迹优化 + 密集拍面跟踪”，不是从落界奖励学习挥拍时机**：用户最终明确本训练路径不启用球或碰撞。任务直接采样固定站位附近的指定甜区接触位置、高度和 `t*`，给定终端拍速向量与拍面法向；`racket_trajectory` 将这些量作为准备/挥拍/随挥/回收整条轨迹的边界条件，批量搜索 24 组摆动参数，cost 为加速度、拍面转动速率及软工作空间约束。策略逐 20 ms 跟踪位置、速度和朝向，并在 `t*` 结算一次终端拍态；不运行喂球、球阻力、碰撞锁存、过网或落地检测，不用出球结果作奖励。该 cost 是任务空间轨迹优化，不声称已做完整关节/力矩级最优控制；关节限位、力矩和支撑仍由环境约束。发球可通过 `env.racket_trajectory.enabled_for_serve=true` 复用同一轨迹接口，默认 false，因而不改变旧发球训练/验收。真实碰撞回球只能以后另开物理评测，不能由本任务结果推断。
- **定点任务的终端拍速是一个合法区间，不是固定 12 m/s（`env.static_return.terminal_speed_range=(6.0, 10.0)`）**：用户指出不需要解运动学速度上限，只要"能打过网又不出界"的合理范围，从中取值即可。用官方阻力弹道加实测碰撞增益 `g_n=1.662`（`M=0.098 kg`、`e=0.75`）算得：发球站位（x=-2.55、z=1.00）下，拍速在 **[5.0, 24.3] m/s** 内都能过网≥0.10 m 且落在对方单打区内；位置越靠后下限越高（x=-0.6 时 3.25，x=-6.4 时 15.5）。因此 12 m/s 只是区间里的一个点，且站在底线附近时几乎压在下限上。改成本任务站位附近取 [6, 10] m/s。依据同样是代价随速度线性增长：标准 0.45 m 引拍、0.20 s 挥拍下，甜区峰值加速度 6 m/s 时 52 m/s²、12 m/s 时 172 m/s²。发球侧同一字段（`enabled_for_serve` 打开时）也改为区间取值。
- **定点/轨迹奖励核按实测误差放宽（`static_return_rewards.*_sigma`、`racket_trajectory.*_sigma`）**：`static_return/model_200` 的完整评测显示终端位置误差 0.379 m、终端拍速误差 11.56 m/s（实际拍速仅 2.84 m/s）、密集拍面误差 39.6°。按原 σ 计算，终端位置核 `exp(-0.379²/0.08²)=1.9e-10`、终端速度核 `exp(-11.56²/3²)=3.6e-7`、密集位置核 `2.9e-5`、密集拍面核 `0.020`，即四个核在策略当前误差处全部归零，没有梯度，`state_success_rate` 连续 200 轮为 0。改为终端位置 σ 0.08→0.30、终端速度 σ 3.0→6.0、密集位置 σ 0.15→0.40、密集速度 σ 4.0→5.0、密集拍面 σ 0.35→0.70；权重和容差不变，容差仍只作诊断不作门槛。
- **M2 tilt 保持项（`rewards.hold_tilt`，默认 0）**：到达后阶段 `weight·gate·near·exp(-(tilt/0.12)^2)`，与 `gravity_xy` 分开。依据是逐条款诊断（`diagnose_s1b_stages.py`）在 rf 200/400/600/800 上的唯一阻塞 `upright` 0→73→69→117。但 rf/rf400 训到 1400 轮后 tilt 自行消失（S1b 不稳主因中 tilt 0%），故此开关只保留、暂未用于训练。
- **M2 goto 引导速度上限（`rewards.guide_max_speed` 1.0→1.4，A/B 组 `p1a2_guide14`）**：rf400/1800 已满足到位 68.6%、截止稳定 71.2%、跌倒 0.58%，S1b 只剩旅行速度 0.456<0.55。理想跟踪原 P-guide（上限 1.0、0.5 m 内线性减速）在 S1b 距离分布下的旅行速度只有 0.546，即参考本身就贴着门槛；按当前各距离段 实际/理想 比（0.67/0.82/0.92）外推，1.4 约 0.59。仅改上限，不改减速距离（减速距离不变 → 0.2 m 处参考 0.56 m/s，不明显增加刹停难度）。S1b 门槛与评测不变。
- **步法测速课程（`T1-Skill-SpeedProbe-v0`，`env.speed_probe`，组 `speed_probe`；2026-11-19 用户批准）**：用户认为 S1b 门槛 0.55 m/s 太慢，要求“狠狠地加速”，并同意先实测 T1 的速度极限。实现方式：速度任务按前进/侧移/后退三个扇区设上限（中间方向取经过三轴的椭圆），起点为 1A-1 原范围 1.0/0.6/0.5 m/s；50% 的速度命令取在上限的 0.8–1.0 倍处（frontier，偏航为 0 的直线跑）。只对 frontier 命令计分：发令 1 s 后开始，统计 `|v−c|/|c|`（上限为 1）和跌倒。每个扇区攒满 1500 条计分命令为一个窗口，窗口均值误差 ≤0.25 且跌倒 ≤5% 时，该扇区上限 +0.25 m/s（最高 4.0/3.0/3.0）。命令若把机器人带出 x∈[−10,−3]、|y|≤4 的安全区（x 在 −3 以内是为了让高速冲出不撞球网碰撞体），就改指向安全区中心、保持占上限比例不变，并重新计分。任务配比 vel 65% / cruise_stop 15% / s1b 20%（保留停稳练习），`standing_fraction` 0.15→0.05。纯 torch 规则在 `skill/speed_curriculum.py`，测试在 `tests/test_speed_curriculum.py`；日志 `SpeedProbe/{cap,rel_err,fall,speed}_{forward,lateral,backward}`。达到的上限是测量结果，不是门槛；S1b 场景、判定和门槛不变。
- **观测归一化扩宽（`scripts/skill/widen_obs_norm.py`，`skill/obs_norm.py`）**：rf400/2000 的运行归一化器已见过 3.5e8 个样本，几乎不再更新；`lin_vel_h` 在 ±5 限幅下前进约 1.6、侧向约 1.1 m/s 就饱和，`cmd_vel_h` 约 1.6/0.9 m/s。更快的命令或身体速度对策略来说与限幅边缘无法区分。做法：把 `lin_vel_h`、`cmd_vel_h`（actor 与 critic）和 `true_lin_vel_h`（critic）x/y 的 `std+eps` 乘 3，同时把第一层对应权重列乘 3。原范围内输入的第一层输出不变（实测最大差 2e-6），限幅边缘外扩 3 倍（前进约 4.6、侧向约 3.2 m/s）。`cmd_target_pos_h` 不动，因为它也承载 S1b 的 goto 偏移。只改 checkpoint 的数值，不改 203/222 布局和网络结构。
- **接球晋级门槛**：TODO 只规定晋级时 S1b 必须全部达标、发球合法率下降 ≤5 个百分点，没有给接球本身的门槛。这里取全样本合法回球率 ≥ 60%（`receive_gate.DEFAULT_MIN_RETURN_RATE`，可用 `--min-return-rate` 改），与 S1b 的到位/稳定门槛一致。

- **联合训练（`T1-Skill-Joint-v0`，`T1-Skill-JointEval-v0`；组 `joint_a`；2026-11-19 用户批准）**：步法最好的检查点 `speed_probe/model_1000`（S1b 71.6% / 72.8% / 0.0%）经 `scripts/skill/init_joint.py` 适配后续训：球、击球命令和 `cmd_mode` 的 STRIKE/RECOVER 通道在步法阶段恒为常数（std≈0、样本数 4.5e8，运行归一化器无法再适应），给它们物理量级的归一化并把第一层对应列清零，`cmd_target_pos_h` 的限幅从 1.4 m 放到 2.9 m；在步法输入上第一层输出与原检查点逐位相同（脚本断言）。
  - **速度不进命令，由时间约束反推**：接球命令只有目标位置 + 剩余时间（加击球字段）。`rewards` 里的参考速度是 `distance / (deadline − now − arrive_margin_s)`（`footwork.time_constrained_speed`），时间下限 `brake_s`（0.35 s，增益 2.9/s，等于 1.4 m/s 引导的增益）使临近目标时线性减速；上限取速度探针当前分方向上限（前/侧/后椭圆），即策略已证明能跟踪的速度，晚到的机器人最多被要求这个速度。没有读取规划器的 `required_move_speed` 来构造奖励，它只用于场景排序（课程）和评测分档。
  - **场景池**（`skill/receive_pool.py`，缓存 `tmp/receive_pool/`）：131072 个候选只规划一次（规划器每次调用约 12–14 s，与批大小无关），保留 63963 个可行场景，按 `required_move_speed` 排序并切出互不重叠的训练集 57567 行 / 留出评测集 6396 行。课程是排序后的前缀：起始 1.0 m/s，每次 +0.25，门槛是上限内场景的到位率 EMA ≥0.5 且跌倒 EMA ≤0.08（至少 5000 个回合），另有 20% 全范围抽样保留梯度。
  - **挥拍轨迹**只覆盖截止时刻之后的 `move_lead_s`=0.7 s：时间零点是步法截止时刻（机器人应已到站位），此前球拍随身体。起始姿态来自默认姿态的正向运动学，轨迹参数（摆动时长、后摆距离、随挥）在建池时求解一次。接球的 `cmd_out_dir_h` 与定点回球一致（目标拍速向量 / 15），让 `static_band` 的挥拍技能可以直接复用。
  - **接球的奖励窗口**：平衡惩罚在截止时刻到击球后 0.15 s 之间按 0.15 倍计（与发球同规则），之后 `gravity_xy`/`root_height` 乘 3；`arm_ready` 在该窗口内关闭，手臂由轨迹奖励引导。
  - **PPO**：`TaskBalancedPPO` 按任务分别归一化 advantage（`extras["task_id"]`），固定学习率 1e-4、entropy 0.001（自适应调度会在冻结任务拖累下漂高）。任务配比 vel 25% / cruise_stop 10% / s1b 15% / 接球 40% / 无球定点回球 10%，步法部分沿用 speed_probe 的参数。
  - **评测**：`scripts/skill/eval_joint.py`（留出集，全样本，按所需接近速度分档）加 `eval_s1b.py`；watcher 的 `--joint_runs` 每 200 轮推送两者。初始检查点在留出集上的基线（还没训练联合）：到位 34.2%，触球 0%。

- **联合训练的后续改动（2026-11-19 至 11-20，均由 `receive_planner` 或 `T1-Skill-Joint*` 任务门控，其他任务不变）**：
  - **无球训练**（`T1-Skill-JointBallFree-v0`，`receive_planner.ball_free`）：用户决定训练关球和碰撞以省资源，评测（`T1-Skill-JointEval-v0`）开真实碰撞；无球回合在击球后 `ball_free_post_hit_s` 结束（评测对齐用 2.5 s）。策略因此看不到球，击中球全靠规划器的击球点、时刻、拍速、拍面命令。
  - **步法截止 0.3 s、边走边预备**：`move_lead_s` 0.7 → 0.3（场景池重规划），轨迹奖励起点提前 `walking_prep_s`=0.7 s，走路阶段目标由 `footwork.carry_with_body` 随身体平移/转向并在截止前 `blend_s`=0.1 s 渐变回世界系，窗口内关闭 `arm_ready`。动机是用户指出"到位后才挥拍"让时间约束不够用。**尚无评测证明有效。**
  - **行为克隆合并**（`scripts/skill/bc_joint.py`、`skill/teacher_routing.py`）：按任务和阶段路由两位老师（步法老师标注步法任务、接球截止前和击球 0.55 s 之后；挥拍老师标注接球截止到击球后 0.55 s 和无球定点回球），每位老师只看自己训练时见过的字段；支持 DAgger（`--student --beta`）。
  - **起点适配**：`scripts/skill/init_swing_joint.py`（挥拍 checkpoint：球输入清零且把常数折进偏置，步法命令字段给步法量级的归一化）、`make_ball_blind.py`、`init_joint.py`（步法 checkpoint）；均断言原输入上第一层/整网输出不变。
  - **PPO**：`TaskBalancedPPO` 的 `critic_warmup_iterations`（前若干轮优势和熵置 0）。**注意：预热期间 actor 的输入归一化器仍在更新**；诊断显示预热不能保证 actor 输出不变，且从行为克隆学生起点 PPO 在学习率 1e-4 下 2–5 轮内崩溃（见 progress.md 2026-11-20 记录）。
  - **单进程环境数**：PhysX 材质数上限 64K，约 65000 环境；`env.sim.physx.gpu_max_rigid_patch_count`/`contact_count` 需调大。

## 尚未实现（依赖 Stage 1 通过后的模型）

- **Stage 2 喂球接球**：任务、喂球机（`skill/feeder.py`）、接球评测和晋级判定都已有代码，但**只有冒烟验证，还没训练过**。
  - 规则：发球高度违例（触球高度 >1.15 m）只对发球判定，与官方 play 只限制回合第一拍一致；接球只判二次击球。
  - 观测：接球同时给出移动命令（站位目标、朝向、剩余时间、2c 末端速度）和击球命令（拦截点、出球方向、`tau_hit`），模式 one-hot 为 strike。
  - 课程：每个等级单独训练（`env.receive.level`，用 `--init_checkpoint` 续训）。在该等级的检查点上跑 `eval_s1b.py`、`eval_serve.py --phase 2`、`eval_receive.py --level L`，再用 `gate_receive.py` 判定，通过才进入下一级。`scripts/skill/bc_merge.py`（collect/fit）用于 Step 1 合体。
- **Stage 3 多拍与部署**：击后切 `recover` 模式并生成第二颗球（递增 `shot_id`、清空锁存，env 已具备 `launch_ball`/`_clear_shot`）；轻量域随机化。官方 play 的 `player_cfg.py` 适配：需要一个有状态的 ObsTerm 在评测环境内重建 203 维观测（含 20/40 ms 历史、拍心、命令规划器），**尚未实现**。`export_policy.py` 只覆盖离线检查（数值、闭环、网络延迟），通过不代表部署通过。
- **到点后关闭步态奖励**：goto 任务中，机器人进入 0.25 m 停稳半径后，`feet_air_time`、`foot_clearance`、`both_feet_air` 都置零。原实现里 P 引导速度要到离目标 5 cm 以内才低于 0.1 m/s，导致机器人在目标处原地踏步：横滚角速度约 2 rad/s，93% 的时间不满足 S1b 稳定判据的 0.5 rad/s 条件，到位率为 0。TODO 原文也要求"零速站立时自动置零防原地踏步"。
- **观测限幅 ±5**：按 T1 方案 §3.1 加入 `ClippedActorCritic`。1A-1 期间常数字段的 std≈0，S1b 的 goto 字段归一化后达到 ±250，导致 M_1a1 在 S1b 上摔倒 91%；加限幅后摔倒 0.4%。

