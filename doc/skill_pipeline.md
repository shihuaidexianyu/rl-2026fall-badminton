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

python scripts/skill/export_policy.py --checkpoint <model.pt>
```

注意：`.venv` 里 editable 安装的 `badmintonlab_game` 指向 `rl-2026fall-badminton`，所以必须设置 `PYTHONPATH`，否则会导入错误的代码。

## 与 TODO 起始配置的偏差（均按日志调整）

- **速度跟踪加宽核**：只用 TODO 的 0.25 m/s 窄核时，第一次 1A-1 训练停在站立不动的局部最优（跟踪核均值 0.38，恰好等于站立基线 0.387）。为此加了纯加法的宽核伴随项（线速度 1.5·exp(-e²/0.6²)，偏航 0.5·exp(-e²/1.0²)），对应 Stage 0 第 3 条允许的"宽核 + 保底"写法。
- **根高度目标**：取 0.63 m，即 Stage 0 探针测得的默认姿态站立高度（低 PD 增益下比运动学高度 0.68 m 低约 5 cm）。
- **初始探索 std**：0.3（动作单位）。腿部动作尺度约 1.5 rad/单位，std 1.0 会把机器人直接甩倒。
- **M2 降低 entropy（运行 `p1a2_lowent`）**：在 `p1a2_still` 的基础上只改 `entropy_coef` 0.003→0.001，从 `p1a2_still/model_600` 续训。依据：两组 M2 训练的策略噪声 std 从 0.39 涨到 0.50–0.57，`Loss/entropy` 持续上升；训练时采样到的动作带噪声，静止判据（角速度 ≤0.5 rad/s 连续 0.3 s）几乎不可能满足，训练日志的到位率因此一直是 0，`arrive_event` 奖励也从未发放过；而确定性评测的到位率是 24–34%。entropy 在 goal 允许自主调整的范围内。
- **接球晋级门槛**：TODO 只规定晋级时 S1b 必须全部达标、发球合法率下降 ≤5 个百分点，没有给接球本身的门槛。这里取全样本合法回球率 ≥ 60%（`receive_gate.DEFAULT_MIN_RETURN_RATE`，可用 `--min-return-rate` 改），与 S1b 的到位/稳定门槛一致。

## 尚未实现（依赖 Stage 1 通过后的模型）

- **Stage 2 喂球接球**：任务、喂球机（`skill/feeder.py`）、接球评测和晋级判定都已有代码，但**只有冒烟验证，还没训练过**。
  - 规则：发球高度违例（触球高度 >1.15 m）只对发球判定，与官方 play 只限制回合第一拍一致；接球只判二次击球。
  - 观测：接球同时给出移动命令（站位目标、朝向、剩余时间、2c 末端速度）和击球命令（拦截点、出球方向、`tau_hit`），模式 one-hot 为 strike。
  - 课程：每个等级单独训练（`env.receive.level`，用 `--init_checkpoint` 续训）。在该等级的检查点上跑 `eval_s1b.py`、`eval_serve.py --phase 2`、`eval_receive.py --level L`，再用 `gate_receive.py` 判定，通过才进入下一级。`scripts/skill/bc_merge.py`（collect/fit）用于 Step 1 合体。
- **Stage 3 多拍与部署**：击后切 `recover` 模式并生成第二颗球（递增 `shot_id`、清空锁存，env 已具备 `launch_ball`/`_clear_shot`）；轻量域随机化。官方 play 的 `player_cfg.py` 适配：需要一个有状态的 ObsTerm 在评测环境内重建 203 维观测（含 20/40 ms 历史、拍心、命令规划器），**尚未实现**。`export_policy.py` 只覆盖离线检查（数值、闭环、网络延迟），通过不代表部署通过。
- **到点后关闭步态奖励**：goto 任务中，机器人进入 0.25 m 停稳半径后，`feet_air_time`、`foot_clearance`、`both_feet_air` 都置零。原实现里 P 引导速度要到离目标 5 cm 以内才低于 0.1 m/s，导致机器人在目标处原地踏步：横滚角速度约 2 rad/s，93% 的时间不满足 S1b 稳定判据的 0.5 rad/s 条件，到位率为 0。TODO 原文也要求"零速站立时自动置零防原地踏步"。
- **观测限幅 ±5**：按 T1 方案 §3.1 加入 `ClippedActorCritic`。1A-1 期间常数字段的 std≈0，S1b 的 goto 字段归一化后达到 ±250，导致 M_1a1 在 S1b 上摔倒 91%；加限幅后摔倒 0.4%。

