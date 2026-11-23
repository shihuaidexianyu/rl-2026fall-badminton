# be2e 全链条奖励定义说明（Stage 1 → Stage 4）

本文逐段登记 `be2e` 链条的奖励项、权重、门控与跨阶段交接，目的是让"每一项奖励在问什么"只有一个答案。
代码位置：`tasks/direct/t1_be2e/be2e_env.py`（Stage 1）、`be2e_hit_env.py`（Stage 2）、
`be2e/selfplay_env.py` + `be2e/fast_selfplay_env.py`（Stage 3）、`be2e/rewards.py`（全部原语）、
`loco_cfg.py` / `hit_cfg.py` / `selfplay_cfg.py`（权重）。

历史教训见 `be2e_training_log.md`；旧 manager-based 链条的审查见 `reward_design_review.md`（已标注为历史文档）。

---

## 0. 坐标系与侧别：唯一口径

全场只有 **一个** 侧别定义，就在机器人朝向系 `H`（`skill/contract.py: world_to_heading`）：

- `H`：x 朝球网，y 向左，z 向上（`R_H^T v`）。
- **球在右侧** ⟺ `y_h <= forehand_y_bias`（默认 `0.0`）⟺ 用**正手面**（拍面局部 +X，因右手握拍固定关节）。
- 球在左侧 ⟺ 用反手面（局部 −X）。

四个读侧别的地方全部读 `H` 系 y，同一份数据：

| 用途 | 实现 | 数据来源 |
|---|---|---|
| 追球意图锁存 `shot_prefer_forehand` | `be2e_hit_env.py` `rel_anchor_h = world_to_heading(p_anchor_xy - root, yaw)` | 锁存时刻的 `y_h` |
| 站位锚点 | `rewards.nearest_side_stance_anchor`：`ball_xy + heading_to_world(offset_h, latch_yaw)`，偏移在 `H` 系构造、用**锁存 yaw** 转回场地系 | 同上（锁存时刻） |
| 接触侧判定 `shot_contact_on_right` | `world_to_heading(ball_p - root_pos_w, contact_yaw)[:,1] <= 0` | 接触时刻实测 |
| 姿态加分 `clean_stroke_posture_bonus` | `ball_rel_h[:,1]` | 接触时刻实测 |

`face_min_align = 0.25` 是**同一个常数、同一个含义**用在五处：追球逐步门控、接触门控、姿态加分、错拍面惩罚、L0 阶梯判定。定义：

- 错拍面 ⟺ `desired_face * nx <= -0.25`（`desired_face = +1` 正手、`-1` 反手）。
- 侧对（`|nx| < 0.25`）不算错拍面，按 `wrong_face_scale=0.0` 的线性斜坡给 0 到 1 的部分倍数。
- 错拍面**不是扣分，而是整拍收益归零**（`wrong_face_reward_scale = 0.0`），另付一次 `wrong_face = -3.0`。
- 发球不受侧别约束（没有来球可判左右），倍数恒 1.0。

**锚点绝不能用实时 yaw 旋转**：目标点是 `ball + R(yaw)·offset`，若 `yaw` 取当前姿态，机器人原地转身就能把目标拖着绕圈，而 `chase_progress` 是望远镜项——转一圈即可白拿"距离缩短"。因此 `shot_latch_yaw` 与侧别同时锁存、逐拍（`_clear_shot`）清零，一拍之内固定不动。

> 2026-11-23 修正：锚点原先把球位与偏移都算在**场地系 y**，与接触侧判定（朝向系 y）在 ±72° 斜站位下会符号相反，同一拍出现"跑向反手侧、接触时要求正手拍面"。现两者同系，`tests/test_be2e_core.py::test_side_decision_uses_heading_frame_not_court_y` 覆盖 yaw ±60° 的判定不变性。

---

## 1. 通用结算规则

- **稠密项**乘 `step_dt`（所有阶段 `step_dt = decimation * sim_dt`；Stage 1/2B′/2C-polish 为 `20 ms`，Fast 任务同为 `20 ms`：`5 ms×4` 或 `2 ms×10`）。
- **一次性事件**不乘 `step_dt`，直接相加。
- `reward = sum(terms) + sum(events)`，没有隐式缩放。
- `shot_paid` 记录触球、接近球拍、拍面与发球高度惩罚、预测与实际击球结果的有符号事件。移动过程与稠密奖励独立计算。
  1. `fault`：网下穿越、触球后未过网即落地、双触或发球过高均按 `fault_penalty - shot_paid` 一次结算。已付预测奖励包含在这次冲销中。过网出界仍按过网与落点规则计分。
  2. `smooth_fall_clawback`：跌倒按时间窗平滑追回本拍已付正收益（`clawback_cap` 封顶）。同拍已因犯规冲销的收益只回收一次。

**三条反作弊约定**（来自日志 §2.1/§3.3/§5.3）：

- 稠密正项一律是**有界正高斯**（`w·exp(-cost)`），不出现无界稠密负项主导——避免"自杀比站桩划算"。
- 过程奖励一律**单调望远镜**（只付 `max(0, Φ_t - Φ_best)`），每份收益只能拿一次，抖动无法重复收割。
- 一次性惩罚必须**压得过**同期稠密负项，否则策略学会用摔倒提前结束回合。

---

## 2. Stage 1 步法（`T1-Be2e-LocoFast-v0` → `-Loco-v0`）

目标只有两件：按指令到达、按指令停稳。不碰球。

| 项 | 权重 | 性质 / 门控 |
|---|---|---|
| `vel_track` | 4.5 窄 / 1.5 宽 / 2.0 线性 | 稠密；乘 `upright_gate`（倾角 0.18→0.42 rad 满→零） |
| `yaw_track` | 1.0 / 0.3 | 稠密 |
| `goto_pos` | +1.5 · `gauss(d², 0.35)` | 稠密，驻留塑造 |
| `stop_speed` / `stop_ang_vel` / `hold_tilt` / `stop_heading` | +2.0 / +1.5 / +1.0 / +0.5 | 稠密，仅 `still_gate`（命令本身就是"停"） |
| `foot_clearance` / `both_feet_air` / `foot_slip` | −0.4 / −0.05 / −0.05 | 稠密 |
| `gravity_xy` / `root_height` / `soft_limit` / `non_foot_support` | −2.0 / −0.5 / −0.5 / −0.3 | 稠密 |
| `action_rate_legs` / `_arms` / `torque` / `action_oob` | −0.01(×8.5) / −0.002(×15) / −0.02 / −2.0 | 稠密 |
| `arm_ready` | +0.2 | 稠密，姿态提示 |
| `progress_best` | +2.5 / m | **一次性，单调望远镜**，命令变更时重置 |
| `feet_air_time` | +1.5 | 一次性，目标 0.20–0.35 s |
| `arrive` | +2.0 + ≤6.0 速度奖励 | 一次性，驻留 `0.30 s` |
| `racket_fail` | −2.0 | 一次性，球拍触地 |
| 跌倒 | −2.5 / −5 / −8 | 一次性，随三级课程 |

**已知残余**：`goto_pos` 的零点不在目标上（`d=0` 时给 1.5/s），靠命令重采样封顶；sprint 段用 `subtract_zero_baseline=True` 关掉这条贿赂（日志 §5.7），基础任务保留。`arm_ready` 是没有验收判据的姿态项，量级小，留作提示。

---

## 3. Stage 2 击球（2A → 2B → 2B′ → 2C）

### 3.1 2A（破冰）

- 桥接（随 `bridge_scale` 1→0，约 7200 步退火）：`interval_approach 8.0`、`contact_bridge_2a 2.5`、`out_progress 2.5`。
- 结果：`contact_sweet 1.0`（2A 不区分甜区/框面）、`net_cross 2.5`、`land_in 4.0`、`land_acc 6·e^{-d/1.5} - 0.5d`。
- 惩罚：`miss -3.0`、`fault -5.0`（整拍结算）、`fall -3.0` + clawback（`c=0.3`, `cap=10`, 窗 1.5 s）。
- 侧别：`wrong_face -3.0`、`clean_stroke 3.5`、`face_net_chase -1.0`（±1.25 rad 免罚）。
- 追球：`chase_progress 1.5 / m`；`chase_vel` 在 2A 关闭。
- 弧线：0（`arc_match` 只在 `in_2b_plus` 生效）。

### 3.2 2B / 2B′（全场 + 1 ms 抛光）

`in_2b_plus = hit_stage in ("2b","2c")`，因此**新起的 2B 任务 `bridge_scale` 直接为 0**：桥接项只在"2A 跑着跑着自己晋级"的路径上退火，不存在"2B 再学一遍靠近"。这是刻意的，读 `bridge_anneal_steps` 时不要以为 2B 还有桥接。

| 项 | 2B | 2B′（1 ms 抛光） |
|---|---|---|
| `arc_match`（plain） | 2.0 | 2.0 |
| `contact_sweet` / `contact_frame_2b` | 1.0 / 0.4 | 1.0 / 0.4 |
| `net_cross` | 2.5 | **3.0** |
| `land_in` | 4.0 | **4.5** |
| `miss` | −3.0 | **−4.0** |
| `fall` | −6.0 | −6.0 |
| `joint_power` | 0 | **−1.2**（phase×group 解耦：idle ×1.35、挥拍臂 ×0.15、挥拍其他 ×0.5、追球腿 ×0.35） |

`joint_power` 的解耦是"惩罚功率但不许学会站着不动"的正确写法：腿在追球时免责、臂在挥拍时几乎免责。

### 3.3 2C（纯执行器）

| 项 | 值 | 说明 |
|---|---|---|
| `interval_approach_active` | 1.0 | 桥接退火后保留的常驻小项 |
| `contact_sweet` / `contact_frame_2b` | 5.0 / 2.0 | 甜区是唯一"打中质量"信号 |
| `net_cross` | 5.0 | 过网二值 |
| `land_acc` | **16·e^{-d} − 0.8d**（σ=1.0） | 落点精度主导项 |
| `arc_match`（tempo + smash） | 4.0 / smash 4.0 | `z = 2.60 + 1.05·arc`，`t = 0.90 + 0.45·arc` |
| `land_in` / `miss` | **0.0 / 0.0** | 规则责任交给 Stage 3 |
| `fault` | −5.0 | 只罚真实犯规（网/双触） |
| `fall` / `clawback_cap` | −8.0 / 22.0 | 防自杀 |
| `action_target_overshoot_scale` | 1.5 | 否则 `q_target` 裁剪吃掉 80–90% 力矩（日志 §5.12） |
| `head_quiet` / `foot_impact_soft` | 0.15 / 0.05 | 轻量稳定项 |

### 3.4 跨阶段交接：谁负责规则

- **2B 教"落进界内"**（`land_in 4.0/4.5`），**2C 只教"落在命令点"**（`land_in 0`、`miss 0`）。
- 所以 2C 会主动打出界——这是设计，不是回归。**不要拿 2C 的出界率当质量指标**；出界由 Stage 3 的 ±1 决定该不该打这一拍。
- 判断依据：`arc_gate` 在 `land_in > 0` 时用 `land_in_opp`，在 2C（`land_in == 0`）时改用 `net_clear`。

---

## 4. Stage 3 自对弈（`SelfPlay-v0`）

高层 6D 动作，低层冻结。奖励只有五项：

| 项 | 值 | 定义 |
|---|---|---|
| `win` | ±1.0 | 在**第一个结算子步、且在 `learner_side` 重随机之前**锁存（日志 §4.2：否则 50% 终局奖励付给对手视角） |
| `self_fall` | −0.15 | 一次性，**不终止回合**（跌倒不是判负，只是罚分） |
| `early_cross` | 0.03，≤3 次，100 轮退火 | 见下 |
| `action_smooth` | −0.02 | 相邻高层指令的动作差平方，按指令实际持续时间累计 |
| `action_sat` | −0.002 | 超出 `margin 2.2` 的平方，按指令实际持续时间累计 |

Stage 3 以 200 ms 标定折扣、GAE 和动作正则权重。每场实际经过 `Δt` 后使用 `γ^(Δt/0.20)` 和 `λ^(Δt/0.20)`，宏步内的过网、跌倒和胜负奖励也按事件所在控制步折扣。真正终局截断 GAE，外部超时用该球场结束前的观测为价值项自举。旧检查点恢复后采用新时间定义，历史权重和优化器仍可加载。

PFSP 的胜率分母包含全部已结束回合，超时计入分母且不算胜。晋级质量指标用学习方的跌倒率及学习方发球的失败率，同时记录超时比例。

**`early_cross` 的命名与语义不一致，以本文为准**：它统计的是"本回合该侧前 3 次干净过网"（`_cross_count < early_cross_cap`），**不是时间窗内的抢攻奖励**，实际作用是**对拉持续性塑形**。改名会破坏 `logs/**/params/env.yaml` 的 resume，故保留字段名。

---

## 5. 数值零点与比例（此前未记录）

- `land_acc` 的零点（该项由正转负的距离）：**2A/2B ≈ 2.41 m**，**2C ≈ 2.21 m**。超过这个误差，落点项就在扣分。
- 2C 结果项比例 `contact 5 : net_cross 5 : land_acc 16`；Stage 3 `win 1.0 : self_fall 0.15 : max(early_cross) 0.09`。
- 这些数字目前是经验值，没有推导。**改任何一项前先看零点**，只改权重不改 σ 会连带移动零点。

---

## 6. 审计中更正的误判（留档）

- **`ema_return` 不是奖励 return**：`_advance_hit_curriculum` 用的是 `rec_ok / rec_n`（回球成功率），`ema_serve`/`ema_hit_fall` 同理。所以 2A→2B 晋级门槛（`promote_2b_return 0.70` 等）与优势归一化**没有**耦合，无需修改。
- **`land_in` 原先未乘拍面倍数**：`hit_cfg.py` 注释写"wrong racket face earns ZERO shot upside"，但 2A/2B/2B′ 的 `land_in` 未乘 `shot_face_mult`，错拍面落进界内仍拿 4.0/4.5。2026-11-23 已补上（2C 因 `land_in=0` 不受影响）。

---

## 7. 验证状态

- **已验证**：`pytest -q tests` 105 通过（含新增 `test_side_decision_uses_heading_frame_not_court_y`）；`ruff check` 通过。
- **未验证（需要 Isaac Sim）**：朝向系统一后 `nx` 的真实分布与正/反手成功率变化；`land_in × shot_face_mult` 对 2B′ 回报的数值影响。两项都必须在 1 ms 任务上用固定评测对照，不能只看训练曲线。
