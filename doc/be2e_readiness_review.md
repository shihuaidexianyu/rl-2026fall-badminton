# `be2e` 端到端训练就绪性审查

- 日期：2026-11-23
- 分支：`be2e`（工作区干净，HEAD `bd4dbdf`）
- 审查范围：`source/badmintonlab_game/badmintonlab_game/be2e/`、`tasks/direct/t1_be2e/`、`scripts/be2e/`、`tests/`、`doc/`
- 审查方式：读代码 + 跑纯 torch 测试 + 核对历史评测记录；审查阶段没有启动训练，也没有改源码；随后按审查建议应用了 §12 的三处修复

---

## 0. 结论

### 0.1 能不能现在开跑

**能。** 代码、依赖、入口、日志目录和 GPU 资源都已就绪：

- `python -m pytest -q tests`：158 项通过（纯 torch，不启 Isaac Sim）
- `ruff check .`：干净
- `python scripts/be2e/pipeline.py --name <name> --plan`：14 个阶段按预期展开
- 管线自带 `fcntl` 单实例锁、原子 `state.json`、断点续训、每阶段 3 次重试、SwanLab 记录

启动只需要：

```bash
cd /personal_fast_storage/BadmintonLab-Game
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH=$PWD/source/badmintonlab_game
python scripts/be2e/pipeline.py --name full_v1
```

### 0.2 能不能“从头自动跑到最后”

**不能无条件保证。** 准确说法是：

> 管线会自动跑到**第一个过不去的硬门槛**为止；它不会自动加预算、改门槛、换超参，也不会在门槛失败后继续下一阶段。

三个必须知道的事实：

1. **门槛失败是终态。** `s1_gate`、`s2b_gate`、`s2c_gate`、`s3_gate` 任意一个失败，进程以退出码 `3` 结束；同名 pipeline 再次启动会在同一阶段立刻再次抛 `GateFailed`，不会自动重试（`source/badmintonlab_game/badmintonlab_game/be2e/pipeline.py:491-493`、`:604-612`）。
2. **预算是固定的。** Stage 1 精修 200 轮、Stage 2B 精修 200 轮、Stage 2C 精修 150 轮、Stage 3 PhysX 600 轮。预算耗尽当天仍不达标，就停。
3. **历史实测已经出现过“压线不过”。** 旧记录里 Stage 1 均速 `0.541 m/s`（门槛 `0.58`）、Stage 2B 三拍 `61.72%`（门槛 `65%`）都没过；另一个 Stage 2B checkpoint 三拍 `81.84%` 则通过。也就是说，同一套门槛的通过与否高度依赖训练预算与随机性，不能假设“这次一定行”。

### 0.3 建议

| 目标 | 选择 | 做法 |
|---|---|---|
| 先看这套代码从零能到哪 | **方案 C：分段跑** | 先跑 `s1_fast → s1_polish → s1_gate`，拿到本版本的真实数字，再决定是否放宽/加预算 |
| 睡觉时也不想停 | **方案 B：先修 3 个参数再全自动** | Stage 3 的 50 Hz 尾段调度、训练期执行器延迟下限、Stage 2C 预算/门槛；再加外部 watchdog |
| 只想尽快看到完整链路 | **方案 A：直接全自动** | 接受在某个 gate 停下；停下后按 §8 定位，再改参数续跑 |

---

## 1. 管线全貌与“自动”的真实语义

### 1.1 DAG（`DEFAULT_STAGES`，已用 `--plan` 核对）

| # | 阶段 | 类型 | 输入 | 预算 / 评测节奏 | 门槛 |
|---|---|---|---|---|---|
| 1 | `s1_fast` | train | 从零 | 3000 iter，LocoFast，49,152 envs | — |
| 2 | `s1_polish` | train | `s1_fast` | 200 iter，Loco，32,768 envs，每 50 评 | — |
| 3 | `s1_gate` | eval | `s1_polish` | S1b 冻结场景 | `stage1_gate` |
| 4 | `s2a_fast` | train | `s1_polish` + `s1_gate` | 2700 iter，Hit2AFast，32,768 envs | — |
| 5 | `s2b_polish` | train | `s2a_fast` | 200 iter，Hit2BPolish，每 50 评 | — |
| 6 | `s2b_gate` | eval | `s2b_polish` | 1 ms 评测 | `stage2_gate` |
| 7 | `s2c_pool` | pool | `s2b_polish` | 收集 2C 球池 | — |
| 8 | `s2c_fast` | train | `s2b_polish` + pool + `s2b_gate` | 400 iter，Hit2CFast | — |
| 9 | `s2c_polish` | train | `s2c_fast` + pool | 300 iter（2026-11-23 由 150 上调），Hit2C，每 50 评 | — |
| 10 | `s2c_gate` | eval | `s2c_polish` | 1 ms 评测 | `stage2_gate`（与 2B 同一套） |
| 11 | `s3_fast` | train3_fast | `s2c_gate` | 400 iter，纯 GPU 代理，65,536 courts | — |
| 12 | `s3_physx` | train3 | `s2c_polish` + `s3_fast` + `s2c_gate` | 600 iter，1 ms PhysX，16,384 courts，每 100 评 | — |
| 13 | `s3_gate` | eval | `s2c_polish` + `s3_physx` | 8 种脚本风格 + 50 Hz 镜像 | `stage3_gate` |
| 14 | `s4_export` | export | `s2c_polish` + `s3_physx` | TorchScript + 数值检查 | 导出成功 |

关键点：

- `s1_fast` 不评测；真正的 Stage 1 验收在 `s1_polish` 之后。
- `stage2_gate` 被用了两次（2B、2C）。**两处都必须过**。2C 只给 150 轮，却要重新满足 2B 的 8 项指标；2C 的动作 overshoot、`land_in`/`miss` 权重和球池都与 2B 不同，指标不一定单调。
- `s3_fast` 是纯 GPU 代理环境，**不加载低层 checkpoint**；`s3_physx` 才把 `s2c_polish` 作为冻结低层接进来。
- `s3_physx` 只从 `s3_fast` 取 **high-level 权重**（`--init_weights`），**不继承 `s3_fast` 的 PFSP 历史池**；PhysX 阶段重新 warmup。这是代码里的有意选择（`scripts/be2e/train_stage3.py:234-239` 注释写明 “fresh optimizer & real PFSP pool”），但意味着 600 轮里要重新走一遍 warmup。
- `s4_export` 用 `s3_physx` 的最新 checkpoint；如果 `s3_physx` 因预算耗尽被 `s3_gate` 挡住，`s4_export` 不会执行。

### 1.2 状态机

```
pending ──► running ──► awaiting_evaluation ──► completed
                │                │
                │                └──► needs_training ──► running（+eval_every）
                │
                └──► gate_failed（终态，exit 3）
```

- 训练阶段跑完一个 `eval_every` 块后进入 `awaiting_evaluation`；`_train_until_pass()` 立刻调 gate 评测。
- 评测通过：`completed`，进入下一阶段。
- 评测不通过且 `checkpoint_iteration + 1 < iterations`：`needs_training`，预算加一个 `eval_every`，从最新 checkpoint 续训。
- 评测不通过且已到预算：`gate_failed`，`GateFailed` 抛出，pipeline 退出码 `3`。
- `max_attempts=3` 只覆盖“进程崩溃 / 没写出 checkpoint / 没写出 report”，**不覆盖**门槛失败。
- 训练阶段崩溃后，`run_stage()` 会从上一 attempt 的最新 checkpoint 续训；如果失败发生在第一个 checkpoint 之前，它会拒绝从零重开（`pipeline.py:517-530`）。这避免了“静默重跑 3000 轮”。

### 1.3 运维上必须知道的三件事

1. **没有进程超时。** `default_executor()` 只是 `Popen(...).wait()`（`pipeline.py:355-366`）。如果 Isaac Sim 卡死、GPU 掉卡或 NCCL/PhysX hang，pipeline 会永久等待，不会自动重启。全自动运行必须配外部 watchdog。
2. **`--status` 只显示 stage 边界。** 它读 `state.json`，显示每个阶段的 `status`、attempt 数和产物路径；stage 内部的 iteration 进度、reward、胜率要去对应 SwanLab run 或 `logs/<stage>_attempt_NNN.log` 看。
3. **同名重跑是“续跑”，不是“重开”。** 已完成的阶段会跳过；`gate_failed` 的阶段会立刻再次失败。要换门槛/预算后重来，最干净的做法是换一个 `--name`，或先改 `state.json`（不推荐手工改）。

---

## 2. 可观测性审查

### 2.1 已有的观测面

| 层面 | 内容 | 位置 |
|---|---|---|
| 控制台 | 每 iter 的 reward、loss、KL、std、吞吐、ETA；每 200 iter 的 Server酱（旧脚本） | `scripts/rsl_rl/console_runner.py` |
| SwanLab simple | 中文面板：训练轮数、ETA、吞吐、平均回报、actor LR、critic EV、KL、std、跌倒率、触球率、落点误差、SP 指标 | `be2e/swanlab_metrics.py` |
| SwanLab full | 原始键：`Progress/*`、`Learning/*`、`Env/*`、`PFSP/*`、`Tactical/*`、`Reward_Transition/*` | 同上 |
| 原始归档 | simple 模式也会把**全部**字段写 `swanlab_metrics_raw.jsonl`，事后可补图 | `be2e/swanlab_logger.py:154-165` |
| 每阶段配置 | `params/env.yaml`、`params/agent.yaml`、`launch.yaml`、`params/swanlab.json` | `<run_dir>/params/` |
| 管线状态 | `state.json`（原子写）、`logs/<stage>_attempt_NNN.log`、`reports/<gate>_attempt_NNN.json`、`runs/<stage>/attempt_NNN/` | `logs/pipelines/<name>/` |
| 验收 | 每个 gate 的逐项 bool + 数值；SwanLab 画门槛线、通过项数、中文“结果摘要” | `be2e/acceptance.py`、`pipeline.py` |
| 奖励分解 | Stage 1/2：`Episode_Reward/<term>`（每项除以 episode 秒数）；Stage 3：`Reward_Transition/{action_smooth, action_saturation, net_cross, self_fall, rally_outcome, total, duration_s}` | `be2e_hit_env.py:2060`、`be2e/stage3_returns.py:13-35` |
| 快速查看 | `pipeline.py --plan`、`pipeline.py --status`、`scripts/be2e/plot_curve.py` | — |

### 2.2 分阶段关键指标与健康区间

**Stage 1（ locomotion ）**

| 指标 | 看什么 | 健康信号 |
|---|---|---|
| `Diag/move_speed_mps` | 实际移动速度 | 逐步爬向 0.6+；长期平在 0.3 以下说明速度课程或奖励有问题 |
| `Episode_Termination/fall` | 跌倒比例 | 越低越好；Stage 1 gate 要求 ≤2.5%（2026-11-24 从 1.5% 放宽） |
| `Diag/action_clip_rate` | q_target 被裁剪比例 | 长期 >几个百分点说明动作尺度/PD 饱和 |
| `Episode_Reward/vel_track`、`stop_*`、`arrive_*` | 速度跟踪、刹停、到位 | 应随课程上升；突降通常是课程推进过快 |
| `Progress/estimated_eta_s` | 本段剩余时间 | 用来判断 3000 轮要跑多久 |

**Stage 2（击球/发球/多拍）**

| 指标 | 看什么 | 健康信号 |
|---|---|---|
| `Hit/contact_rate` | 已喂球中的触球率 | 2C 目标 >60%；长期 <30% 说明追球/挥拍没学起来 |
| `Hit/net_cross_rate` | 过网率 | >50% 才有多拍可能 |
| `Hit/land_err_m` | 落点中位误差 | 2C 目标 0.4–0.9 m；>1.2 m 说明精度没收敛 |
| `Hit/serve_legal_rate` / `Hit/serve_high_fault` | 发球合法率 / 过高率 | ≥95% / ≤0.5% 是 gate 线 |
| `Hit/fall_rate` | 击球回合跌倒率 | ≤4% 是 gate 线；2C 的 `fall_2b=-8` 很重，正常应远低于此 |
| `Hit/rally_legal_shots` | 平均合法拍数 | Stage 2B gate 的三拍通过率依赖它；>1.5 才像多拍 |
| `Hit/forehand_rate`、`Hit/backhand_rate`、`Hit/left_ball_bh_rate` | 正反手使用 | 反手率长期接近 0 说明 `wrong_face_penalty=-3` + 零 upside 把反手压死了 |
| `Diag/action_clip_rate`、`Diag/mech_power_w`、`Diag/peak_speed_mps` | 动作/功率/速度 | 用来区分“策略不会”与“硬件饱和” |
| `Episode_Reward/*` | 逐项奖励 | `land_acc` 独大、`contact` 很小，说明精度项压过了触球项 |

**Stage 3（战术自对弈）**

| 指标 | 看什么 | 健康信号 |
|---|---|---|
| `SP/phase_selfplay` / `PFSP/phase_selfplay` | 是否已从 warmup 进入 self-play | 长期 0 说明 warmup 晋级条件没满足 |
| `PFSP/warmup_rally_fraction` | warmup 进度 | 到 1.0 后看晋级检查 |
| `PFSP/win_vs_base` | 对 8 种脚本的 EMA 胜率 | 应 >0.65 后晋级；长期 0.5 说明战术没学到东西 |
| `PFSP/win_vs_historical` / `win_vs_latest_self` | 对历史/最新自己的胜率 | 应在 0.4–0.6 附近波动；长期 <0.3 说明被旧快照压制 |
| `SP/timeout_rate` | 回合超时比例 | 越低越好；长期 >30% 说明双方都打不死，胜负信号稀疏 |
| `SP/mean_rally_hits` | 平均拍数 | gate 要求镜像 ≥4.0 |
| `SP/serve_fault_rate`、`SP/serve_height_fault_rate` | 发球违例 | 越低越好；gate 镜像合法率 ≥95% |
| `SP/learner_self_fall_rate` | 本方跌倒率 | **Stage 3 gate 不检查它**，但要看；`self_fall=-0.15` 相对 `win=+1.0` 偏轻 |
| `SP/pool_size`、`SP/selfplay_ramp_progress` | PFSP 快照数 / ramp | 快照长期不增说明归档条件太严 |
| `Tactical/macro_steps_last`、`decision_hz_last` | 当前决策节奏 | 训练应是 10（5 Hz）；如果一直是 10，说明 50 Hz 尾段没生效 |
| `Tactical/action_saturation/*`、`action_abs_p90` | 动作饱和 | 某一维长期饱和说明 tanh 边界或 std 太大 |

### 2.3 缺口

1. **非有限值被静默丢弃。** `SwanLabSummaryWriter.add_scalar()` 捕获 `TypeError/ValueError` 后直接 `return`（`be2e/swanlab_logger.py:149-150`）。NaN/Inf 的 reward、loss、KL 不会让 PPO 停，也不会在面板上留下痕迹；控制台仍会打印，但无人值守时等于没有告警。
2. **telemetry 异常只警告一次，然后永久关闭。** `ConsoleOnPolicyRunner` 在 `collect_live_metrics` 抛异常后打印一条 `[Telemetry] collection disabled...`，之后整段训练都没有结构化指标（`scripts/rsl_rl/console_runner.py:72-74`）。这是“看起来在跑，其实瞎了”的典型场景。
3. **没有门槛失败/崩溃推送。** `GateFailed`、`crashed`、`INTERRUPTED` 只写终端和 SwanLab 的 run 状态；不会主动发 Server酱/邮件。
4. **没有进程超时或 watchdog。** 见 §1.3。
5. **没有训练健康阈值。** 发球违例、跌倒率、动作饱和、episode 长度、reward 均值突变都不会触发告警，只能人看曲线。
6. **`--status` 粒度粗。** stage 内部的 iteration、当前 checkpoint、最近一次评测值都不在 `state.json` 的顶层摘要里；要 tail 日志或开 SwanLab。
7. **磁盘压力。** Stage 1 49k envs、Stage 3 16k courts、PFSP 最多 20 个快照、每阶段 `--keep_checkpoints 8`；长时间全自动运行前要确认持久盘余量，并定期清理旧 pipeline。
8. **simple 视图不是全量。** `Tactical/action_*` 的分维度指标、`Progress/samples_*` 等没有全部中文面板；排障时直接读 `swanlab_metrics_raw.jsonl` 或 full 视图。

### 2.4 建议的最小增强

- 在 `ConsoleOnPolicyRunner.log()` 或 `collect_live_metrics()` 之后加一个 `assert_finite`：reward/obs/action/loss 任一非有限就打印完整上下文并 `raise`，让 pipeline 的 `max_attempts` 接管。
- 在 `pipeline.py` 的 `GateFailed` / `except Exception` / `KeyboardInterrupt` 分支调用 Server酱（SendKey 只从环境变量读）。
- 外部 watchdog（不改源码）：
  ```bash
  # 每 5 分钟检查 state.json 与最新日志的 mtime；超过 15 分钟无更新且 GPU 利用率 <5% 就告警
  ```
- 记录 `torch.cuda.max_memory_allocated()` 和 `Progress/samples_per_second`，用来判断 16k courts 是否真的跑满。

---

## 3. 启发式固定策略审查

### 3.1 接口与约束

`RuleTacticalBaseline`（`be2e/tactical_baseline.py`）是一个**无参数、无状态、确定性**的 `nn.Module`：

- 只读 76D 公共战术观测：`self_hist`、`opp_hist`、`ball_hist`、`preview_court`、`semantics`
- 不读裁判私有字段（`next_hitter`、`land_in_my`、`serve_*` 等）
- 输出 6D：`(target_x, target_y, shot_arc, home_x, home_y, intercept_logit)`
- 出界处理：`clearly_out = ball_inc & ~is_serve & ~land_in_my & ((land_x < -6.90) | (|land_y| > 2.79))` → `intercept_score=-0.85`，否则 `+0.85`；经 `encode_tactical_action()` 反 tanh 后交给学习策略同样的 6D 契约
- 每回合的 `style_id`、`learner_side`、`tie_sign` 由 PFSP 池在 reset 时固定，回合中不切换（`pfsp_pool.py` 的 `_refresh_match_types` 只改传入的 court）

### 3.2 八种风格

| id | 名称 | 战术意图 |
|---|---|---|
| 0 | `corners` | 标准四角拉吊；对手在前场（`opp_x < 3.4`）就压深，对手在后场就放网前；回位 `(-3.45, 0)` |
| 1 | `aggressive_drive` | 低弧平抽快压 + 紧网前角度；站位更靠前 `home_x=-2.85` |
| 2 | `deep_lob_grind` | 高弧深底线高远，左右拉开，偶尔在对手退到 4.9 m 后放网 |
| 3 | `wrong_foot_reactive` | 用对手速度 `(opp_vx, opp_vy)` 打“回头球”，惩罚过度启动 |
| 4 | `net_rush_drop` | 连续网前搓放，把对手拉上来；对手 `opp_x < 2.65` 时平抽过顶；站位 `home_x=-2.45` |
| 5 | `backhand_pressure` | 持续压对手反手/左翼（T1 右手持拍为 `+y`），对手 `opp_y > 1.15` 时突然变线 |
| 6 | `body_jam_attack` | 低平快追身，打乱挥拍；对手偏中心时打空档 |
| 7 | `tempo_deception` | 高远/快吊大幅节奏变化 + 长短发球，专门测试预判和覆盖 |

### 3.3 在 PFSP 中的角色

- **warmup**：`frac_base=1.0`，8 种风格均匀采样；每个 court 的 `style_id` 在 reset 时随机。
- **self-play**：`frac_self=0.50`、`frac_hist=0.30`、`frac_base=0.20`（`selfplay_cfg.py`）；脚本仍占 20%，防止策略只适应自己的历史。
- **晋级**：warmup 满 `min_warmup_rallies`（PhysX 30k，fast 80k）后，看 `win_vs_base`、发球违例、跌倒率、平均拍数；满足才进入 self-play。ramp 用 `4*num_courts` 个回合平滑过渡。
- **gate**：8 种风格全测，但 `stage3_gate` **只对 `corners` 的胜率设门槛**（`acceptance.py:29-32`）。

### 3.4 审查结论与风险

**结论：** 基线实现是干净的——无状态、只读公共观测、6D 动作与学习策略完全同构、每回合身份固定、评估确定性。它适合做 warmup 对手和 anchor，不会“作弊”。

**风险：**

1. **基线没有参数随机化。** 8 种风格的目标点、弧线、站位都是硬编码常量；没有速度/误差/延迟扰动。策略在 warmup 阶段可能过拟合到脚本的固定弱点，而 self-play 后期对手池的多样性只来自自己的历史快照，不再有脚本变体。这不是 bug，但意味着“对 corners 胜率 65%”不等于“对任意对手胜率 65%”。
2. **gate 只卡 corners。** 评测会算出 8 种风格的胜率并写进 report，但 `stage3_gate` 只检查 `vs_baseline.corners.win_rate`。一个只会打四角、被 `body_jam_attack`/`net_rush_drop` 打穿的策略也能过 gate。建议在拿到第一份 Stage 3 report 后，增加 `vs_baseline` 的**均值/最小值**门槛（先测量，再定阈值，不要凭空放宽）。
3. **出界阈值与场地边界有 0.2 m buffer。** `clearly_out` 用 `|x|>6.90`、`|y|>2.79`，而 singles 边界是 `6.70/2.59`；低层追球范围是 `[-6.85, -0.60] × [-2.85, 2.85]`。这个 buffer 是有意的（避免擦线误判），但在边界球上会让基线“放弃得太晚”或“追得太深”，评估时要单独看边界样本。
4. **文档陈旧。** 模块 docstring 仍写 “bounded 5D tactical commands ... `a_raw (N, 5)`”（`tactical_baseline.py:1-4`），实际是 6D。`Be2eTacticalActorCriticCfg` 的 docstring 也写 “76 -> 256 -> 256 -> 5”（`selfplay_cfg.py:122`）。这会误导后续维护者，建议改成 6D。
5. **`intercept_logit` 的阈值行为。** 基线用 `±0.85`，离阈值 `-0.25` 很远，评估稳定；学习策略在训练初期可能围绕阈值抖动。`action_smooth` 只惩罚相邻决策的差，不惩罚“每 200 ms 切换一次”的战术振荡；如果 Stage 3 出现 `leave_rate`/`intercept` 高频翻转，需要单独加滞回或观察 `Tactical/action_std/intercept_logit`。

---

## 4. 奖励函数审查

### 4.1 记账约定

- Stage 1/2 的 `_compute_rewards()` 返回 `dense_terms` 和 `events`，最终 `reward = sum(dense_terms) * step_dt + sum(events)`。**dense 乘 dt，one-shot 不乘**。
- 每个 shot 用 `shot_paid` 防重复支付；`shot_face_mult` 在 contact 时锁定，后续 40 ms 结算沿用同一个乘子。
- 40 ms 后的 RK4 结算负责 `out_progress`、`land_acc`、`arc_match`、`net_cross`、`land_in`；球拍面错误时，这些 upside 全部乘 `shot_face_mult`（2026-11-23 已把 `land_in` 也纳入）。
- Stage 3 不使用 `RewardManager` 的 `1/step_dt` 约定；它按物理时间折扣，one-shot 事件也按发生时刻折算。

### 4.2 Stage 1（`loco_cfg.py`）

| 项 | 权重 / 形状 | 说明 |
|---|---|---|
| `vel_track` | narrow 4.5 / wide 1.5 / lin 2.0 | 窄高斯 + 宽高斯 + 有符号线性，避免“只追速度不看方向” |
| `goto_pos` | 1.5，σ=0.35 | 到位位置 |
| `stop_speed` / `stop_ang_vel` / `stop_heading` | 2.0 / 1.5 / 0.5 | 巡航-刹停课程 |
| `progress_best` | 2.5 | 望远镜式“最远距离”进展，防刷步数 |
| `feet_air_time` | 1.5 | 步态 |
| `arrive_base` / `arrive_speed_bonus` | 2.0 / 6.0 | 到位并稳住 |
| `fall` | -2.5 / -5.0 / -8.0（课程） | 跌倒重罚 |

### 4.3 Stage 2（`hit_cfg.py`）

Stage 2C 是最终接给 Stage 3 的低层执行器，重点看它：

| 项 | 2C 值 | 说明 |
|---|---|---|
| `task_weights` | `(0.12, 0.08, 0.80, 0.00)` | 恢复 locomotion / 发球 / 每环境技能梯 / 多拍（0） |
| `contact_sweet` / `contact_frame_2b` | 5.0 / 2.0 | 甜区 + 拍框接触 |
| `net_cross` | 5.0 | 过网 |
| `land_acc_exp` / `land_acc_lin` / `sigma` | 16.0 / 0.8 / 1.0 | 落点精度，零点在 2C 约 2.21 m |
| `arc_match` / `smash_bonus` | 4.0 / 4.0 | 高低弧与杀球 |
| `land_in` / `miss` | **0.0 / 0.0** | 严格分层：低层不判界、不放弃追球 |
| `wrong_face_reward_scale` / `wrong_face_penalty` | 0.0 / -3.0 | 错面零 upside + 一次性重罚 |
| `face_min_align` | 0.25 | 拍面匹配的最小对齐 |
| `clean_stroke_bonus` | 4.0 | 干净挥拍姿态 |
| `chase_progress_per_m` / `chase_vel_weight` | 1.2 / 2.8 | 追球进展与追球速度 |
| `fall_2b` / `clawback_cap` | -8.0 / 22.0 | 跌倒 + 平滑回扣 |
| `root_height_band` / `head_quiet` / `foot_impact_soft` | (0.50,0.68) / 0.15 / 0.05 | 姿态稳定 |

Stage 2A/2B 与 2C 的差异主要是：2A/2B 保留 `land_in`/`miss` 的界内/放弃逻辑，2C 把它们归零；2C 的 `action_target_overshoot_scale=1.5`，2A/2B 更低；2C 用球池和技能梯（L0–L4），2A/2B 更偏单拍精度。

### 4.4 Stage 3（`selfplay_cfg.py` + `selfplay_env.py`）

只有五项：

| 项 | 值 | 说明 |
|---|---|---|
| `win` | ±1.0 | 回合胜负；赢的一侧只有至少一次合法击球才支付 |
| `self_fall` | -0.15 | 本方跌倒一次性 |
| `early_cross` | +0.03 / cap 3 / 100 iter 退火 | **名字叫 early_cross，实际是回合连续性 shaping**，不是“过网就奖” |
| `action_smooth` | -0.02 | 相邻 200 ms 决策的 6D 差平方 |
| `action_saturation` | -0.002，margin 2.2 | 反对 tanh 边界饱和 |

再加上：

- 物理时间折扣：`gamma=0.985`、`lam=0.95`，按 `Δt/0.20` 缩放；`discount_macro_rewards()` 把子步奖励折到宏步结束。
- 变长 return：`variable_duration_returns()` 用每个 transition 的实际时长。
- timeout bootstrap：超时回合用**超时瞬间**的 `terminal_obs` 估值，不用 reset 后的观测（`_latch_timeout_obs`）。
- 跌倒**不是** terminal；只罚 -0.15，回合继续。

### 4.5 审查结论与风险

**结论：** 三阶段的奖励分工是清楚的，账面自洽；2026-11-23 的“side 帧统一”和“`land_in` 乘 `shot_face_mult`”修复已经在代码里；per-term 日志足够做归因。

**风险：**

1. **Stage 2 奖励项多、量级差大。** `land_acc=16` 远大于 `contact_sweet=5`、`net_cross=5`；如果 `land_acc` 的零点和 σ 没调好，策略会为了“落点”牺牲触球/过网。看 `Episode_Reward/land_acc` 与 `Episode_Reward/contact` 的比值，不要只看总 reward。
2. **错面惩罚可能过强。** 零 upside + `-3.0` 一次性，叠加 `face_min_align=0.25`，可能让策略只打正手、放弃反手位。监控 `Hit/backhand_rate`、`Hit/left_ball_bh_rate`；如果反手率长期接近 0，Stage 3 的战术空间会被低层执行器限死。
3. **Stage 3 的 `self_fall=-0.15` 相对 `win=+1.0` 偏轻。** 跌倒不是 terminal，理论上“摔倒但赢球”仍是 +0.85。低层是冻结的，跌倒主要来自高层给的目标是否过分；但 gate 不检查跌倒率，所以这个漏洞不会被验收挡住。建议至少在监控里设阈值，或给 gate 增加 `fall_rate` 项。
4. **Stage 3 胜负信号稀疏。** 25 s 回合、5 Hz 决策、16 步 rollout（6.4 s），一个 rollout 常常只有 0–1 个回合结束；如果 `timeout_rate` 高，`win` 信号更稀。warmup 对脚本阶段还能靠胜负学，self-play 后期要盯 `SP/timeout_rate` 和 `SP/mean_rally_hits`。
5. **`early_cross` 的命名与语义不一致。** 文档已经说明它是连续性 shaping，但代码名和指标名仍是 `early_cross`/`net_cross`，容易误读。建议在注释和文档里固定一句话说明，不要改名（会破坏 checkpoint/日志兼容）。
6. **Stage 2 跌倒 terminal，Stage 3 跌倒非 terminal。** 这是两套环境的有意差异，但同一份“fall”指标在两条曲线里含义不同；写报告时要分开引用。

---

## 5. 训练环境与规则审查

### 5.1 时钟、动作、观测

| 阶段 | 物理步长 | decimation | 控制频率 | 动作 |
|---|---|---|---|---|
| Stage 1 LocoFast | 5 ms | 4 | 50 Hz | 23D joint target，`use_default_offset`，`T1_ACTION_SCALE=0.5*effort/stiffness` |
| Stage 1 Loco / S1bEval | 1 ms | 20 | 50 Hz | 同上 |
| Stage 2A/2B Fast | 5 ms（2B Polish 1 ms） | 4 / 20 | 50 Hz | 同上；2C 额外 1.5× PD overshoot |
| Stage 2C Fast | 2 ms | 10 | 50 Hz | 同上 |
| Stage 2C Polish | 1 ms | 20 | 50 Hz | 同上 |
| Stage 3 PhysX | 1 ms | 20 | 50 Hz（低层）；高层 5 Hz（10×20 ms） | 高层 6D → 低层 23D |

- 低层观测：216D actor / 240D critic（`obs_layout.py`）。
- 高层观测：76D；动作：6D；`HL_INIT_STD=(0.45,0.45,0.45,0.35,0.35,0.55)`，下限 0.05，上限 `(1,1,1,0.85,0.85,1.2)`。
- 高层 `intercept_gate = u[:,5] >= -0.25`；低于阈值时把 `ball_incoming` 清 0，让低层回位。
- Stage 3 的 `episode_length_s=25`，`macro_steps=10`，`max_episode_length = 25/0.02/10 = 125` 个宏步。

### 5.2 规则实现

- **击球交替**：只有 `next_hitter` 的拍面接触才算；接触传感器 `history_length == decimation` 是硬断言。
- **发球**：高度上限 1.15 m；发球过高/落点不合法/未合法回球 → fault；合法回球或接发方界内落地 → 合法。
- **过网/出界**：`is_net_fault()` 用 x=0 的插值高度对比网高剖面（中心 1.524 m，边线 1.55 m）；出界按 singles 边界。
- **落地**：高度 ≤ `shuttle_landing_detection_height` 判落地，落在谁的半场谁输。
- **双打/连击**：double hit fault。
- **跌倒**：Stage 2 里 `max_tilt_rad=1.15` 触发 termination；Stage 3 里跌倒只罚 -0.15，不终止。
- **重置**：随机开球方，从该方半场上方的镜像点零速落球；`initial_hitter` 写入 env，`_reset_idx` 在 `super()._reset_idx()` 之后读取。
- **球**：质量 5.19 g，二次阻力 `k=0.00110`，`disable_gravity=True` 后由 `_apply_shuttle_forces()` 显式加重力；网柱/网带对球透明（USD `FilteredPairsAPI`），对机器人是实体。

### 5.3 评测口径

- `eval_s1b.py`：S1bEval 场景，256 envs，300 s，seed 42；输出 `travel_speed`、`arrival_rate`、`deadline_stable_rate`、`fall_rate`、`racket_touch_rate`。
- `eval_stage2.py`：1 ms 场景；按 wave 预分配 `episode_id`，只接受本 wave 首局的记录，终止/超时都给结果（`eval_stage2.py:139-199`）。这会修掉历史上“末拍跌倒漏计”的问题；本次审查确认当前代码已经按 `episode_id` 记账。
- `eval_stage3.py`：8 种脚本风格，`macro_steps=10`（5 Hz）；镜像自对弈 `macro_steps=1`（50 Hz），`max_macro_steps=4000`。gate 的 `mirror_50hz` 就来自这里。

### 5.4 风险

1. **训练期执行器延迟已与官方对齐（2026-11-23 修复）。** 旧代码在 `loco_cfg.py` 里把 `min_delay` 强制设为 0，允许 0–40 ms；现在统一走 `be2e/actuator_delay.py:apply_delay_bounds()`，按 `self.delay_s=ACTUATOR_DELAY_S=(0.010, 0.040)` 同时设置上下界。1 ms 物理下是 `(10, 40)` 步，2 ms 下 `(5, 20)`，5 ms 下 `(2, 8)`。测试见 `tests/test_be2e_actuator_delay.py`。注意：这会改变动力学，必须在一次新训练开始时生效，不能在中途 resume 时改。
2. **Stage 3 的 50 Hz 尾段已显式调度（2026-11-23 修复）。** 旧配置里 `s3_fast` 预算 400 < `fine50hz_start_iter=450`，`s3_physx` 默认 0/0，训练全程 5 Hz，而 `stage3_gate` 的镜像按 50 Hz 验收。现在 `DEFAULT_STAGES` 直接携带调度字段，`build_stage_command()` 会把它们传给两个 Stage 3 入口：
   - `s3_fast`：`--jitter_start_iter 300 --fine50hz_start_iter 350`（最后 50 轮纯 50 Hz）
   - `s3_physx`：`--jitter_start_iter 450 --fine50hz_start_iter 540`（最后 60 轮纯 50 Hz）
   测试见 `tests/test_be2e_pipeline.py::test_stage3_tail_schedule_is_explicit_and_inside_budget`。注意：如果 resume 的是旧 checkpoint，saved runtime 的 macro range 可能覆盖新调度；新 lineage 不受影响。
3. **`s2c_polish` 预算已从 150 上调到 300（2026-11-23 修复），门槛未动。** 2C 改了 overshoot、`land_in`/`miss`、球池和技能梯，150 轮不足以重新满足 2B 的全部 8 项；现在有 6 次按 50 轮粒度的评测机会。**没有**为了让管线过而调低 `stage2_gate`——那会同时放松 2B。测试见 `tests/test_be2e_pipeline.py::test_stage2c_polish_budget_covers_recalibrating_the_stage2_gate`。
4. **`s3_fast` 的代理环境按 `model_200.pt` 标定，而 `s3_physx` 的低层是 `s2c_polish`。** 代理的 `vmax=2.1–2.55`、`amax=4.8–6.4`、落点误差 0.28/0.70 m、发球过高 0.0039 都来自 `model_200.pt`（`fast_selfplay_env.py:13,46,65-66`）。2C 的动作 overshoot=1.5、峰值速度 ~2.5 m/s，行为可能不同。代理只用于初始化，PhysX 会纠正；但如果代理的战术先验偏差太大，`s3_physx` 的 warmup 胜率可能长期起不来。看 `PFSP/win_vs_base` 的前 100 轮。
5. **PFSP 历史池不跨阶段传递。** `s3_physx` 用 `--init_weights` 只拿权重，不拿 `s3_fast` 的 pool；600 轮里重新 warmup。如果时间紧，可以考虑给 `train_stage3.py` 增加 `--pool_path`（如果尚未支持）或降低 `min_warmup_rallies`；但这是设计选择，不是 bug。
6. **Stage 2 评测的样本量。** `eval_stage2.py` 已经按 `episode_id` 记账，但发球和接球的样本量在不同 run 之间可能不同；比较 2B → 2C 的收益时，要用同一批球/同一 seed，否则 61.72% vs 81.84% 这种差异可能混入采样噪声。
7. **文档陈旧。** 除 §3.4 的 5D 描述外，`fast_selfplay_env.py` 的 docstring 声称 “100% bit-identical interface”，但代理的物理是二阶约束底盘 + 概率误差，不是 bit-identical；这是“接口同构”，不是“动力学同构”。建议措辞改为 “obs/action contract-identical, dynamics statistically calibrated”。

---

## 6. 风险清单

| 级别 | 问题 | 证据 | 影响 | 建议 |
|---|---|---|---|---|
| **P1（已修复）** | Stage 3 训练从未进入 50 Hz，gate 却按 50 Hz 验收 | `pipeline.py:118-126`；`train_stage3_fast.py:127-128`；`train_stage3.py:54-63`；`eval_stage3.py:112-119` | 最终策略在 50 Hz 下可能抖动/违例，`mirror_50hz` 两项 gate 有真实失败风险 | 已给两个 Stage 3 阶段传 `--jitter_start_iter`/`--fine50hz_start_iter`：fast `300/350`，physx `450/540` |
| **P1（已修复）** | 训练期执行器延迟 0–40 ms，评测 10–40 ms | `loco_cfg.py:239-242`；`booster.py`；`skill/contract.py` | sim-to-eval 偏移；策略依赖零延迟 | 已统一走 `be2e/actuator_delay.py`，1 ms 下 `(10,40)`、2 ms 下 `(5,20)`、5 ms 下 `(2,8)` |
| **P1（已修复）** | `s2c_gate` 复用 `stage2_gate` 但只有 150 轮 | `pipeline.py:101-110`；`hit_cfg.py:278-412` | 2C 可能压线不过，管线停在 Stage 2 末尾 | 已将 `s2c_polish` 预算上调到 300 轮；门槛未动 |
| **P1** | 无进程超时 / watchdog | `pipeline.py:355-366` | hang 住会永久等待，无人值守失效 | 外部 watchdog + 告警；必要时加 `timeout` 到 executor |
| **P1** | 非有限值静默丢弃；telemetry 异常永久关闭 | `swanlab_logger.py:149-150`；`console_runner.py:72-74` | 训练可能已经坏了但面板还在“跑” | 加 finite 断言 + 失败即 raise；telemetry 异常计数而非永久关闭 |
| **P1** | Stage 3 gate 只卡 `corners` 胜率 | `acceptance.py:29-32` | 只会打四角的策略也能过验收 | 增加 8 风格均值/最小值门槛（先看第一份 report） |
| **P2** | `self_fall=-0.15` 偏轻，gate 不查跌倒 | `selfplay_cfg.py:26`；`eval_stage3.py` | 高层可能用“摔赢”换分 | 监控 `SP/learner_self_fall_rate`；考虑 gate 加 fall |
| **P2** | 代理按 `model_200` 标定，低层是 `s2c_polish` | `fast_selfplay_env.py:13,46,65-66` | 代理先验可能偏离最终低层 | 看 `PFSP/win_vs_base` 前 100 轮；必要时重标定 |
| **P2** | PFSP 池不跨 `s3_fast → s3_physx` | `train_stage3.py:234-239`；`pipeline.py:119-126` | PhysX 重新 warmup，600 轮更紧 | 时间紧时降低 `min_warmup_rallies` 或传 pool |
| **P2** | 5D 文档陈旧 | `tactical_baseline.py:1-4`；`selfplay_cfg.py:122` | 误导维护者 | 改成 6D |
| **P2** | 代理 docstring 声称 bit-identical | `fast_selfplay_env.py:1-20` | 高估代理可信度 | 改成 contract-identical / statistically calibrated |
| **P2** | 无门槛失败推送 / 无训练健康阈值 | `pipeline.py` 异常分支 | 无人值守时发现太晚 | Server酱 + 简单阈值告警 |

> 说明：没有发现“代码跑不起来”的 P0。P1 的共同点是“能跑，但无人值守的终点不可靠”。

---

## 7. 开跑前检查单

```bash
cd /personal_fast_storage/BadmintonLab-Game
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH=$PWD/source/badmintonlab_game

# 1) 代码健康
python -m pytest -q tests          # 期望 158 passed
ruff check .
ruff format --check .

# 2) 计划与资源
python scripts/be2e/pipeline.py --name full_v1 --plan
df -h /personal_fast_storage
nvidia-smi
tmux ls                            # 不要碰 train-*；只操作 bl-game-*

# 3) 可选 smoke（建议在正式全量前各跑 1 iter）
python scripts/be2e/train.py --task T1-Be2e-Loco-v0 --headless \
  --num_envs 8 --max_iterations 1 --log_dir /tmp/be2e_smoke_s1
python scripts/be2e/train.py --task T1-Be2e-Hit2C-v0 --headless \
  --num_envs 8 --max_iterations 1 --log_dir /tmp/be2e_smoke_s2
python scripts/be2e/train_stage3_fast.py --num_envs 64 --max_iterations 1 \
  --log_dir /tmp/be2e_smoke_s3f
# Stage 3 PhysX smoke 需要一个低层 checkpoint
python scripts/be2e/train_stage3.py --headless --num_envs 8 --max_iterations 1 \
  --low_level_checkpoint <path/to/model.pt> --log_dir /tmp/be2e_smoke_s3
```

> smoke 命令用于确认“入口能起来、能写出第一个 checkpoint”；它们不验证学习效果。Stage 3 PhysX 8 envs 只验证启动，不代表 16k courts 的显存/吞吐。

---

## 8. 运行与监控手册

### 8.1 启动

```bash
# 前台（适合先看 10 分钟）
python scripts/be2e/pipeline.py --name full_v1

# 后台（推荐；日志在 logs/pipelines/full_v1/logs/）
tmux new -s bl-game-full_v1 -d \
  'cd /personal_fast_storage/BadmintonLab-Game && \
   source /personal_fast_storage/badminton/activate.sh && \
   export PYTHONPATH=$PWD/source/badmintonlab_game && \
   python scripts/be2e/pipeline.py --name full_v1 2>&1 | tee logs/pipelines/full_v1/console.log'
```

启动后**先等第一条 iteration 日志**再确认“在跑”，不要只看 tmux 是否存在。

### 8.2 日常检查

```bash
python scripts/be2e/pipeline.py --name full_v1 --status
tail -f logs/pipelines/full_v1/logs/s1_fast_attempt_001.log
ls -lt logs/pipelines/full_v1/runs/s1_fast/attempt_001/ | head
cat logs/pipelines/full_v1/state.json
```

看三件事：

1. 最新日志的 mtime 是否在动（5 分钟内）。
2. `state.json` 的 `updated_at` 是否在动。
3. `nvidia-smi` 的 GPU 利用率是否 >30%（Stage 1/2）；Stage 3 fast 是纯 GPU，应更高。

### 8.3 gate 失败后

```bash
python scripts/be2e/pipeline.py --name full_v1 --status
cat logs/pipelines/full_v1/reports/s1_gate_attempt_001.json | python -m json.tool
```

- 报告里 `stage1_gate`/`stage2_gate`/`stage3_gate` 的逐项 bool 会指出失败项。
- 如果是“差一点”：改预算或门槛，换一个 `--name` 重跑该阶段之后的部分（已完成的阶段可以复用 checkpoint，但 pipeline 不会跨 name 复用；需要手工把 checkpoint 放进新 lineage，或直接跑单阶段脚本）。
- 如果是“差很多”：不要调门槛，先看训练曲线的对应指标（§2.2），定位是奖励、课程还是环境问题。

### 8.4 单阶段手动跑（调试用）

```bash
# Stage 1
python scripts/be2e/train.py --task T1-Be2e-Loco-v0 --headless --num_envs 32768 \
  --init_checkpoint <s1_fast>/model_2999.pt --max_iterations 200 --std_profile precision
python scripts/be2e/eval_s1b.py --headless --checkpoint <ckpt> --output /tmp/s1.json

# Stage 2
python scripts/be2e/train.py --task T1-Be2e-Hit2C-v0 --headless --num_envs 32768 \
  --init_checkpoint <s2c_fast>/model_399.pt --max_iterations 150 --std_profile precision
python scripts/be2e/eval_stage2.py --headless --task T1-Be2e-Hit2C-v0 \
  --checkpoint <ckpt> --output /tmp/s2.json

# Stage 3
python scripts/be2e/train_stage3_fast.py --num_envs 65536 --max_iterations 400
python scripts/be2e/train_stage3.py --headless --num_envs 16384 --max_iterations 600 \
  --low_level_checkpoint <s2c_polish>/model_149.pt --init_weights <s3_fast>/model_399.pt
python scripts/be2e/eval_stage3.py --headless \
  --low_level_checkpoint <s2c_polish>/model_149.pt \
  --high_level_checkpoint <s3_physx>/model_599.pt --output /tmp/s3.json
```

---

## 9. 三种开跑方案

### 方案 A：直接全自动（最快看到全链路）

```bash
python scripts/be2e/pipeline.py --name full_v1
```

- 优点：零改动，立刻开始。
- 缺点：大概率在 `s1_gate` 或 `s2b_gate`/`s2c_gate` 停；Stage 3 的 50 Hz 偏移仍在。
- 适合：先验证管线、SwanLab、显存、吞吐，不指望一次跑穿。

### 方案 B：修 3 个参数后全自动（推荐，若目标是无人值守）

1. **延迟下限**：`loco_cfg.py` 的 `actuator.min_delay = 0` → `delay_steps(self.sim.dt, ACTUATOR_DELAY_S)[0]`。
2. **Stage 3 调度**：在 `pipeline.py` 的 `build_stage_command()` 里给 `train3_fast` 和 `train3` 加 `--jitter_start_iter`/`--fine50hz_start_iter`，并把值放进各自预算（例如 fast `300/350`，physx `450/540`）。
3. **Stage 2C 预算**：`s2c_polish` 的 150 → 300，或给 2C 单独标定 gate。先跑一次 2C 评测，拿到真实数字再决定，不要凭空放宽。

外加：

- 外部 watchdog + Server酱（不改源码）。
- 开跑前跑 §7 的 smoke。

### 方案 C：分段跑，先拿真实数字（最稳）

1. `s1_fast → s1_polish → s1_gate`，拿到本版本的 `travel_speed` / `arrival` / `stable` / `fall` / `racket`。
2. 如果 Stage 1 过了，再跑 `s2a_fast → s2b_polish → s2b_gate`；拿到 8 项后决定 2C 预算。
3. 如果 Stage 2 过了，再跑 `s2c_pool → s2c_fast → s2c_polish → s2c_gate`。
4. Stage 3 先跑 `s3_fast`，看 `PFSP/win_vs_base` 和 `SP/timeout_rate`，再跑 `s3_physx`。

优点：每一步都有真实 gate 数字，不会在一个坏掉的初值上烧几十小时。缺点：需要人工在阶段之间决策。

---

## 10. 本次审查做了什么、没做什么

**做了：**

- 读完了 `be2e/` 的管线、调度、PFSP、奖励、评测、SwanLab、遥测代码。
- 读了 `tasks/direct/t1_be2e/` 的 Stage 1/2/3 配置与主环境。
- 读了 `scripts/be2e/` 的所有入口脚本。
- 跑了 `python -m pytest -q tests`（158 passed）和 `ruff check .`（干净）。
- 用 `pipeline.py --name plan_probe --plan` 核对了 14 阶段 DAG。
- 核对了历史评测记录中的 Stage 1 0.541、Stage 2B 61.72%/81.84% 等数字。

**没做：**

- 没有启动任何训练；没有占用 GPU；没有创建 `logs/pipelines/*` 的训练目录（`--plan` 不创建 state）。
- 审查阶段没有改源码；随后按 §12 应用了三处代码修复（延迟、Stage 3 调度、2C 预算），并补齐了对应测试。
- 没有验证 16k courts Stage 3 PhysX 的实际显存/吞吐；这需要在正式启动后用 `nvidia-smi` 和 `Progress/samples_per_second` 观察。
- 没有验证 `s3_fast` 代理与 `s2c_polish` 低层的实际一致性；这需要跑一次 `s3_physx` warmup 看 `PFSP/win_vs_base`。

---

## 11. 一页纸结论

- **现在可以开跑**：环境、测试、入口、日志、SwanLab 都就绪。
- **“从头自动跑到尾”是有条件的**：管线会自动续训、重试、按 gate 晋级，但不会自动加预算/改门槛；第一个失败 gate 就是终点。
- **已修的三件事（2026-11-23）**：Stage 3 的 50 Hz 尾段、训练期执行器延迟下限、Stage 2C 的预算（150 → 300，门槛未动）。
- **最该先看的三条曲线**：Stage 1 `Diag/move_speed_mps`、Stage 2 `Hit/contact_rate` + `Hit/land_err_m`、Stage 3 `PFSP/win_vs_base` + `SP/timeout_rate`。
- **最该补的三个运维件**：非有限值硬停、gate 失败推送、进程 hang 的 watchdog。

---

## 12. 2026-11-23 已应用的修复

| # | 修复 | 代码 | 测试 |
|---|---|---|---|
| 1 | 训练期执行器延迟统一为官方 10–40 ms（不再允许 0 ms） | `be2e/actuator_delay.py`；`tasks/direct/t1_be2e/loco_cfg.py` | `tests/test_be2e_actuator_delay.py`（1 ms→(10,40)、2 ms→(5,20)、5 ms→(2,8)、自定义窗口） |
| 2 | Stage 3 显式 50 Hz 尾段，pipeline 把调度参数传给两个入口 | `be2e/pipeline.py` 的 `Stage.jitter_start_iter` / `fine50hz_start_iter`、`DEFAULT_STAGES`、`build_stage_command()` | `tests/test_be2e_pipeline.py::test_stage3_tail_schedule_is_explicit_and_inside_budget` |
| 3 | `s2c_polish` 预算 150 → 300，保留原 `stage2_gate` 门槛 | `be2e/pipeline.py` 的 `DEFAULT_STAGES` | `tests/test_be2e_pipeline.py::test_stage2c_polish_budget_covers_recalibrating_the_stage2_gate` |
| 4 | 每次首次进入新 stage 时发 Server酱 中文简报（重试/续跑不重复） | `be2e/notify.py`；`Pipeline.on_stage_enter`；`scripts/be2e/pipeline.py --notify {auto,on,off}` | `tests/test_be2e_notify.py`；`tests/test_be2e_pipeline.py::test_stage_entry_notification_fires_once_per_stage_not_on_retry` |

应用后的 Stage 3 调度：

- `s3_fast`：400 轮，`jitter_start_iter=300`，`fine50hz_start_iter=350`
- `s3_physx`：600 轮，`jitter_start_iter=450`，`fine50hz_start_iter=540`

验证命令与结果：

```bash
python -m pytest -q tests          # 168 passed
ruff check .                       # All checks passed
ruff format --check <touched>      # 7 files already formatted
python scripts/be2e/pipeline.py --name plan_probe --plan
```

Server酱 简报用假 transport 做了单元测试（不发真实消息）；真实发送需要训练命令里注入
`SERVERCHAN_SENDKEY`。仍未应用、需要人工决策的两项：Stage 3 gate 的 8 风格覆盖（先看第一份
report 再定阈值）、以及非有限值硬停 / gate 失败推送 / 进程 watchdog 这三个运维件。它们不影响
“能不能开跑”，但影响“无人值守时能不能及时发现异常”。
