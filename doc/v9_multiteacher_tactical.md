# V9 多教师反事实修复与动态落点训练协议

> 状态：实现与验证阶段。本文记录实验协议，不把代码完成、smoke 或局部恢复率写成完整对战提升，也不代表 V9 已成为发布候选。

## 1. 动机与基座

E26 表明，所选 6 个可探索成功 case 能被现有 869,911 部署参数的 actor 拟合，但 37/48 个候选在确定性分支和 7 个随机分支中均未观察到恢复，且 retention 出现双向迁移。因此 V9 首先解决成功轨迹覆盖和能力干扰，而不是直接扩大 GRU。

- 初始完整 checkpoint：`logs/be2e_v3/v8_polish_v7/model_best.pt`，实际 iteration 1539。
- SHA-256：`d629477dcafa9e301adf32e5523b562acb5b31958cb75c10a973c71c12ac53c3`。
- 固定 KL 参考为同一 V8-best；`ref_refresh_interval=0`。
- 部署合同保持 raw observation 115D、内部 feature 140D、GRU hidden 256、action 23D。

## 2. V9-a：同状态多教师成功轨迹

候选为 E26 `case_outcomes.jsonl` 中 iteration 0、`select_train`、确定性失败且随机恢复数为 0 的 37 个 train case；另加 12 个非 miss retention case。29 个原 held-out missed-return 不进入 donor 生成或教师更新。

V2、V3、V4、V5、V6、V7、V8-final 和 V8-best 基座分别在相同保存状态上确定性重放，对手执行原 action tape。每条记录保存 donor/checkpoint 身份、raw observation、实际 previous action、140D feature、23D 执行动作、reset、alive/actionable mask 和严格结果。

限制与门槛：

1. 旧 case 没有保存任意 donor 的原始 GRU/V2 分层状态。短前缀 burn-in 统一标记为 `prefix_approximation`，不是原始 donor 状态的精确重建；缺少必要前缀的非 reset case 默认拒绝。
2. 串行恢复包含 `extra_scene_writes` 的执行器延迟队列写回边界；不能为了加速直接省略。
3. 先重放原双方 tape 验证 source case，再替换 learner 动作；source pool 只读，并在任务前后核对哈希。
4. 非 fall case 只有在真实接触、clean legal、无新增自身 fault、击后未摔倒时才可入池；fall case 需满足稳定恢复步数。到达时间上限不等于成功。
5. post-contact 物理帧用于判罚，但 actionable loss mask 排除击后动作。
6. V8-best 成功的 case 保存其自身轨迹作 retention；只有 V8-best 失败而其他 donor 成功的轨迹才作 repair。
7. 同一 case 不平均不同 donor 的动作；训练时按真实质量和 donor 身份确定性地选一条。
8. donor 动作是 off-policy 监督标签，不进入当前 Gaussian 的 PPO ratio，也不伪造 old log-probability。

## 3. 局部教师学习与 retention

`teacher_trajectory.py` 实现独立 actor-only BC 更新：

- 每次以当前 student 重新执行保存前缀的 GRU burn-in，不能复用 donor hidden state。
- repair 和 retention 的 BC 均对 21 个可动关节取均方误差。只有 retention 加入参考 actor 的动作均方误差，使用独立 burn-in。权重参数为 `--teacher_anchor_coef`。旧实验的 Gaussian KL 数值不可与此项直接比较。
- repair 与 retention 分层采样；只要两侧均非空，每轮各取约一半，不足时由另一侧补齐。
- 独立 optimizer 只包含部署 actor 参数，不包含 aux head 或 `log_std`；完整 PPO/GRPO 的原有 optimizer 与探索语义不变。
- teacher optimizer、源身份和池路径写入 V9 checkpoint，支持后续续训。

## 3A. OOD 假设与学生状态 DAgger

“接球能力锯齿化”可能同时来自状态分布、循环历史和策略自身诱导的 covariate shift，不能只凭画面或 feature z-score 下结论。`ood_diagnostics.py` 保存三类诊断：未裁剪 feature z-score/主要超限维度、同状态 donor 动作分歧、相同 observation 在不同 GRU 初始 hidden 下的动作差异。这些数值是分析证据，不是已校准的 OOD 分类器。

教师数据必须显式区分 `donor_rollout` 和 `student_rollout`：前者证明 donor 在保存状态上实际成功；后者是在学生实际访问的 raw observation / previous-action / reset 序列上重新查询成功 donor 的动作标签，属于 DAgger，不能声称学生序列本身已成功。GRU/V2 donor 的内部历史应沿学生序列重建，而不是把 donor 自己轨迹的 hidden 直接搬过来。

`build_v9_teacher_pool.py` 对同一 case 同时写出 `teacher_pool.pt`（donor-state BC）与 `student_dagger_pool.pt`（沿 V8-best 实际访问序列的匹配 DAgger 标签）。后者复用已经执行过的 V8-best raw115/last-action/reset 序列，不额外伪造成一次成功物理 rollout；`student_sequence_recovered` 与原始 donor 的 `recovered` 分开保存。两个池用于匹配 A/B，不能在同一训练中混抽后丢失归因。

后续对照按 case 比较 donor-state BC 与 student-state DAgger 的确定性恢复、held-out、retention 和 OOD 指标。若 donor 能接而学生不能，支持策略覆盖问题；若所有 donor 均失败，则不能强行解释为 observation OOD。

## 3B. 50 拍与技术强度的联合验收

目标不是单纯刷拍数，而是同一自对弈回合双方总触球数至少 50，同时保持技术强度。训练内记录 latest-self 及其他对手组的平均/最大拍数、`>=50` 回合数和比例，另记无摔倒、无发球/连击 fault 的 `>=50` 回合。最终使用独立 ready policy + player config 的 self-play 录像与 JSON，而不是训练内指标代替发布验收。

技术强度同时检查 clean/legal、自身 net/out/foul/fall、击后球速、过网余量、飞行时间、空档距离、对手所需防守速度、实际位移和下一拍回球率。若拍数提高但球速/落点质量显著下降，或靠 slow lob 形成合作式刷拍，不判为目标达成。初版先增加测量，不在 OOD 机制未验证前盲目加入长回合奖励。

## 3C. 合理出生区域内的发球鲁棒性

现有 V8 ready `player_cfg.py` 的出生范围仅为 `x[-2.74,-2.66]`、`y[0.54,0.62]`、`yaw[-0.03,0.03]`。其“1024/1024 合法发球”只证明这个极窄区域，不证明一般位置的发球能力。旧 V2/V3 full-rally reset 还将双方都放在窄黄金区，接发球出生分布也没有充分分开。这是明确的分布覆盖风险，不能靠继续缩窄提交 cfg 解决。

V9 新增 opt-in `role_aware_spawn`，旧配置默认关闭并保持原行为。官方落球点固定在 canonical `(-2.55,0,2.20)`，所以“合理位置”首先定义为落球点附近的可达区域，而不是不顾飞行时间地从全场任意点随机：首版 server 范围为 `x[-3.35,-1.75]`、`y[-0.90,0.90]`、`yaw[-0.35,0.35]`；receiver 为 `x[-5.0,-1.6]`、`y[-1.7,1.7]`、`yaw[-0.35,0.35]`。物理 side 1 使用严格 180 度镜像。robust reset 在 `reset_shuttle_pose` 抽取本回合 server 后执行，避免使用上一回合角色。

V9 启动器采用 75% 分角色宽分布和 25% 原窄分布 retention。独立 ready 评测分别运行 `spawn_profile=cfg` 与 `spawn_profile=robust`，不做混合平均。逐回合保存 server/receiver 实际 x/y/yaw、是否接触发球、开场超高/连击、ballistic clean/legal、发球球速，并按落球点前后和左右分区汇总接触率、clean 率与回合拍数。范围是否还应扩大由这些分区数据决定；未通过宽分布评测前，不得再只用窄 cfg 的 100% 发球率声称稳健。

## 4. V9-b：动态前后/左右调动

不设置机械的交替动作模板，也不让学生模仿 Coach 的人工辅助动作。学生已经能在 115D 中观察对手位置和速度；训练只评价学生真实动作产生的击后球路。

在 learner canonical frame 中：

```text
p_hat = clamp_court(p_opp + 0.30 v_opp)
d_open = ||land_xy - p_hat||
v_req = max(d_open - 0.85, 0) / max(t_land - 0.15, 0.20)
score = 0.5 clamp(d_open / 5, 0, 1) + 0.5 clamp(v_req / 2.5, 0, 1)
```

V9 启动器的 `placement_bonus=0.06`，小于既有 clean-shot bonus 0.18 的三分之一。只有合法、已预测落地、非开场发球、无即时 foul、未摔倒且未超过每回合 cap 的接触可得分；奖励还受接触高度、身体倾角、边界余量和过网余量门控。被动低球/失衡球优先保证合法过渡。

同一项接入完整 PPO 与 GRPO-CF。所有旧配置的默认 `placement_bonus=0`，保持原奖励行为。战术指标不进入 best 选模分数。

## 5. Coach、GRPO 与完整回合

保留 V7 的 VR+ Coach 压力、Saveability Critic 和向量化 GRPO-CF；Coach 只驱动对手，人工速度辅助和 aimbot 不作为学生标签。对手混合为 20% latest-self、12% history、35% V2、25% Coach、8% V1。

V9 使用新的 failure pool 文件；启动时复制 V7 pool 作为历史 case 来源，不修改原池。训练输出写入新的 `logs/be2e_v3/<run>/`，逐轮指标写入 `metrics.jsonl`，控制台写入 `train.log`。默认 `--skip_export`，不自动产生 ready 提交。

## 6. 验收与归因边界

依次执行：

1. simulator-free 单元测试和完整回归；
2. 小规模真实 PhysX source replay、V2/V3 donor 和 scene-write smoke；
3. 全量候选 donor 覆盖，保存失败结果与成功轨迹；
4. 小 run 验证 PPO、GRPO、教师更新的实际 updates、checkpoint 恢复、动作维和战术指标；
5. 通过后才启动长训；
6. 用相同 case 顺序、布局和 seed 做 train/held-out/retention 与 A/B/A；另做完整回合和独立官方评测。

局部 donor recovery、训练胜率、对手预测位移均不能单独证明 V9 更强。需同时检查自身 net/out/foul/fall、原成功 case 的逐case保持、完整回合和对手实际下一拍。未通过上述检查前，不将 V9 放入 ready submission。

## 7. 启动入口

教师池生成后：

```bash
# 小规模真实物理 smoke；具体 iteration/环境数可通过环境变量调整。
NUM_ENVS=16 MAX_ITERS=1544 RESUME_WARMUP=3 \
GRPO_CF_INTERVAL=1 TEACHER_UPDATE_INTERVAL=1 \
FAILURE_CAPTURE_COURTS=4 PRE_ROLLOUT_STEPS=20 \
DET_EVAL_INTERVAL=2 DET_EVAL_STEPS=40 SAVE_INTERVAL=2 \
bash scripts/be2e_v3/run_v9_multiteacher_tactical.sh v9_smoke_<new-suffix>

# 默认长训：512 courts，绝对终止 iteration 1740，seed 153。
bash scripts/be2e_v3/run_v9_multiteacher_tactical.sh v9_multiteacher_tactical
```

启动器拒绝非空输出目录；续训需要另写明确的 resume 配置，不能借长训入口覆盖旧结果。

## 宽出生 PPO 对照

在仓库根目录运行 `bash scripts/be2e_v3/run_v9_serve_curriculum.sh <新实验名>`。本机启动器用 64 个球场，从 V8-best1539 续训，分别与自博弈策略和冻结 V2 对战。训练从 V8 ready 的窄发球框开始，接球方采用既有宽分布。每次确定性评估只计自 reset 起观察到的 learner 发球，直到接球方触球或本回合结束。窗口累计至少 64 次、clean 比例严格超过 95% 时，每边最多外扩 10 cm，yaw 两侧各放宽最多 0.03 rad，直到覆盖 robust 目标。每个窗口结算后重新计数；阶段和未结算计数保存在 checkpoint 的 metrics 中。训练入口通过 `RESUME_CKPT` 恢复，`MAX_ITERS` 为累计迭代上限，输出使用新目录。

独立验收使用同一份站位配置、相同 seed、相同场数与双方模型互打。逐场 JSONL 保留实际姿态；比较不同导出包时应核对它们的出生框。训练内门槛用于调整采样难度，发布决策另看独立对照。

## V8 相持自博弈与对手池

在仓库根目录运行 `bash scripts/be2e_v3/run_v9_v8_rally_selfplay.sh` 会续跑 `logs/be2e_v3/v8_rally_league/`。传入另一个实验名会使用单独的联赛。初始成员为正式 V8（1559），学生从上次完成资格赛的最新 checkpoint 续训。新联赛可以用 `RESUME_CKPT` 引入一个指定的 V8 后继 checkpoint，先完成资格赛再参与采样。64 个球场中，32 个与当前学生对练，16 个从活跃池通过 PFSP 按近期交手胜率抽样，16 个用联赛榜首的身体作 Coach。Coach 在合法触球后可调整出球速度；学生只做 PPO。训练采用 V8 窄站位。

默认每 10 轮 PPO 取块末 checkpoint，比赛在独立仿真中进行。新成员与每个活跃成员各打 32 个初始条件，每个条件交换双方策略再打一场。同一组两轮必须有相同的出生姿态和发球配置，且收满 64 场。普通胜局计 1 分，超时平局各计 0.5 分。活动成员之间有完整交手记录，各对手权重相同。按得分率排位，同分优先保留现任 Coach。V8 长期作为标尺；池超过四位时移出非基准、非榜首的末位，按留池成员间的交手重新排名。移出活跃池的历史对局仍可查询。榜首只在训练块边界更新；Coach 辅助对局不计入联赛排名。

`league.json` 记录成员 SHA-256、checkpoint 路径、逐对手胜负平、种子、证据目录和排名。`blocks/*/plan.json` 记录每个训练块实际使用的成员和 Coach。资格赛结果只代表当前对手、站位及有限种子，独立分布上的远距离接球和回球质量仍需单测。`MAX_ITERS` 是累计迭代上限，`LEAGUE_BLOCK_ITERS` 控制每块轮数；已完成并核验的资格赛可以复用。
