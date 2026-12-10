# V9 验证日志

> 日期：2026-12-08。此文件记录实现验证、失败和边界，不把 smoke 写成模型性能结论。公开前仍需检查个人路径和内部实验信息。

## 1. Simulator-free 回归

- 在 donor、teacher、OOD、动态落点和 50 拍统计接入后，完整 `pytest -q tests`：**380 passed, 2 skipped**。
- 新增 role-aware spawn 后，定向运行 spawn/donor/teacher/OOD/placement：**39 passed**；随后完整回归：**383 passed, 2 skipped**。
- 最新 self-play 输出路径的少量后续修改仍需在最终提交前再跑一次完整回归和 PhysX smoke。

## 2. 独立 ready self-play 证据链

输入：现成 `outputs/submissions/ready_to_submit/v8_be2e_v3_iter1559/{player_cfg.py,policy.pt}`，双方均使用 V8 ready，未训练或修改模型。

### 失败：`outputs/v9_smoke/selfplay_cfg_v8_seed701_smoke1/`

- 1 court 默认 PhysX 预留在 8 GB GPU 上申请 256 MiB 失败，随后 PhysX 报 CUDA OOM / corrupted scene。
- 未收集到有效回合，不生成 summary，不计为性能结果。
- 修复：小场景显式降低 rigid/contact/found-lost/aggregate/collision-stack/heap 预留。

### 通过：`outputs/v9_smoke/selfplay_cfg_v8_seed701_smoke2/`

- 1 场原窄 cfg self-play，6 拍，5 个非开场 clean ballistic hits。
- 平均击后球速 13.8234 m/s；双方均未摔倒，无发球超高或连击。
- 成功写出 `selfplay_v8/rally_metrics.jsonl`、`summary.json` 和 MP4。
- 50 拍字段为 0；样本只有一场，不能评价总体强度或鲁棒性。
- 原 cfg 范围仅 `x[-2.74,-2.66]`、`y[0.54,0.62]`、`yaw[-0.03,0.03]`，所以该结果不是宽分布发球证据。

最新 `record_selfplay_cfg_showcase.py` 已加入 `spawn_profile=cfg|robust`、实际出生点、开场发球结果、分区统计和逐拍 deterministic ballistic 落点。长回合显式使用 120 秒/6000 控制步；达到目标后 timeout 的回合保留为无胜方记录，`skip_video` 不缓存逐帧姿态。

### 宽分布真实基线：`outputs/v9_smoke/selfplay_robust_v8_seed702_long8/`

- 独立 V8 final ready 双方、8 场、120 秒回合、JSON-only；robust reset 同时作用于两个 physical side。
- 发球接触 **2/8（25%）**，clean 发球 **2/8（25%）**；其余 6 场均为 0 拍的发球漏接。接触发球平均球速 17.6687 m/s。
- 最长 8 拍，未出现 20/50 拍；无摔倒、发球超高或连击。样本较小，但已经直接否定“当前 V8 在定义的宽分布上稳健发球”，不用于估计精确总体概率。
- 同 seed 原窄 cfg 对照另存于 `selfplay_cfg_v8_seed702_long8/`：**8/8 clean 发球**，接触发球平均球速 17.6168 m/s，最长 14 拍、平均 6.12 拍；同样没有达到 50 拍。该对照直接显示当前发球成功率依赖窄出生区，且延长回合本身不会产生 50 拍。两种分布分别报告，不混合平均。

## 3. 串行 donor / DAgger

### 失败与修复

1. `v9_donor_smoke_seed154_case1/`：只有 source-validation 行，进程曾以 0 退出且无 manifest。修复入口异常处理，显式打印 traceback 并返回非零状态。
2. `v9_donor_smoke_seed154_case1_trace/`：暴露 `ArticulationData.data` 属性误用；修正为直接访问 `body_link_pos_w`。失败目录没有教师池，不能用于训练。
3. `v9_donor_smoke_seed154_case1_fixed/`：source tape 在 73 个控制步内精确复现 missed-return；V8-best、V2、V3 都未接触并成功救球，因此严格结果为 **0 admitted records**。生成空池是正确结果，不把失败动作伪造成教师标签。

该 case 的 source pool 前后 SHA-256 均为 `165fd54c…b79a7`，V8-best 为 `d629477d…c53c3`。这验证了只读输入、真实 source replay 和 donor 执行路径，但没有验证成功样本入池或教师更新。

### 全量覆盖

- 已选择 49 个原 train case：37 个 E26 零成功候选 + 12 个 retention；held-out 不进入生成。
- 所有 case 都是非 reset 起点，warmup 前缀只有 4–10 步，统一保留 `prefix_approximation` 限制。
- 全量 `logs/be2e_v3/v9_donor_coverage_seed154/` 已完成：14 个 source replay 被严格拒绝，最终 **2 条 admitted records**，分别为 1 条 V2 repair 和 1 条 V8-best retention；独立验证失败数为 0。
- donor-state `teacher_pool.pt` 与沿 V8-best 实际访问序列的 `student_dagger_pool.pt` 各有匹配的 2 条记录。DAgger repair 为 85 步、retention 为 72 步；学生序列是否成功与 donor 成功分开保存。
- 源池前后 SHA-256 均为 `165fd54c…b79a7`，输入保持只读。覆盖非常稀疏，后续不能把宽泛的恢复能力提升简单归因于多教师数据。
- Codex 核心只读审查发现 robust 双方出生、长回合预热、固定 ref 续训、独立验证门槛、训练 timeout 拍数和独立落点证据六项问题；已按最小范围修正，未扩展其他重构。

## 4. 发球分布修复状态

- 已增加纯 Torch 的 role-aware 采样与镜像测试，以及训练 reset 的 opt-in 后 shuttle 事件；基础窄 reset 不再提前使用上一回合角色做宽分布采样。
- V9 启动配置为 75% 宽分布 + 25% 原窄分布；独立评测分别使用 100% cfg 或 100% robust。
- 已取得上述 V8 宽分布 2/8 与原 cfg 8/8 的真实对照；尚未验证 V9 能改善它，不得提前声称“任意合理位置均可发球”。

## 5. V9 实际训练状态

- `logs/be2e_v3/v9_dagger_actual16_seed153/` 已完成两轮真实训练。每轮均有 3 次 PPO actor updates、2 次 GRPO updates 和 1 次 DAgger teacher update；每轮 teacher batch 都包含 1 repair + 1 retention。
- 两轮 DET-EVAL 仅 40 控制步、结束回合很少，不能用于性能结论。训练内宽分布下拍数很低，说明鲁棒发球仍是实际瓶颈，而不是已被解决的问题。
- 连续 checkpoint 的固定 ref 保持一致；ref 的 V8 actor 权重/normalizer 与 best1539 精确一致，`log_std` 使用启动器统一的探索尺度。teacher optimizer 与源 SHA 已保存。
- `logs/be2e_v3/v9_dagger_tactical64/` 长训已完成 200 轮（1540–1739），使用 student-state DAgger、64 courts、75% robust + 25% legacy；共 99 次教师更新、20 轮 GRPO-CF，无 OOM。64 是本机 8 GB 显存下的工程选择，不是 512-court 吞吐结论。
- final1739 的训练内 DET-EVAL 最大 8 拍、`>=50` 为 0；规则选模为 best1619。训练指标没有证明长回合或总体技术强度目标达成。
- best1619 已独立导出到 `outputs/export_v3/v9_dagger_tactical64_best1619/`，保持 115D/140D/256/23D、869,911 参数，TorchScript 动态 batch 和隔离加载通过；未覆盖 ready 目录。
- 独立同 seed 对照中，V9 robust 仍只有 **2/8 clean 发球**，六场漏发位置与 V8 相同；最长 11 拍、无 50 拍。自身 cfg 虽为 8/8 clean，但平均 4.25 拍、最长 9 拍，低于 V8 的 6.12/14，且自身 net/out 更多。因此 best1619 不作为发布替代模型。
- 针对官方开场落球没有 opponent-hit approach event 的缺口，新增默认关闭的 `serve_approach_coef`。`v9_serve_approach64/` 从同一 V8-best 开始做 50 轮对照，仅给未触球 server 添加 dt-scaled 球拍—球距离 shaping（-0.10/s），保留 clean/fault/fall 语义。
- best1574 已导出并在相同 seed702、8 场、120 秒 robust 条件下独立评测：仍只有 **2/8 clean 发球**，六场漏发与 V8、V9-best1619 完全一致；平均仅 0.88 拍、最长 4 拍、无 50 拍，平均 clean 非开场击后球速 12.1936 m/s。该 shaping 没有解决 OOD 发球，且回合表现更差，已停止原样延长训练，启动器默认值恢复为 0；参数保留仅为复现该失败实验。
- 已在相同 seed702、相同 8 个 robust 出生条件下独立运行现成 V2 ready 双方，输出为 `outputs/v9_smoke/selfplay_robust_v2_seed702_long8/`。V2 只有 **1/8 clean 发球**，7 场没有合法 clean 开场，其中 3 场为发球超高；最长仅 1 拍。唯一成功是 V8 漏发的 `server_physical=1, x=3.3229, y=-0.6825`，而 V2 在 V8 原本成功的两场都失败。因此 V2 不具备所需的宽分布教师覆盖，不据其失败动作生成 BC 标签。
- 原失败池有 384 条记录，但 93 条 `rally_start` 全是 foul，**没有任何开场漏发**。已最小扩展现有 capture/pool/source-replay：仅当 learner 是 initial hitter 且尚无触球时，才允许 `rally_start + missed_return`；原轨迹若实际发生接触会被拒绝。`v9_serve_capture64/` 从同一 V8-best 采集一轮，新增 24 条，其中 **18 条真实开场漏发**（17 train、1 held-out），单独保存为 `opening_miss_pool.pt`。
- 串行 counterfactual 的逐步独立高斯探索在 16 个 source-valid case 上为 **0/128**。复用已有 AR(1) 采样与精确序列 log-prob 后，同一探索规模取得 **1/128 clean legal 发球**；成功来自 whole-body 相关扰动 case `18ef19d6526b9a14-i001540-s0036-c00016-missed_return`。两轮均只做 eval，不更新模型；这证明至少有少量可发现的成功轨迹，不证明宽分布泛化。
- `v9_serve_cf_ar1_single16/` 只对上述 case 做了 4 轮、每轮 16 条 whole-body AR(1) 分支的小规模更新，固定 `log_std` 并保留源策略 KL 锚。探索内成功率依次为 **1/16、1/16、3/16、4/16**，但每轮未放大 std 的独立复查均 **0/2**，当时尚未稳定复现。
- 随后从同一 V8-best 重新运行 `v9_serve_cf_ar1_single16_long12/` 的 12 轮决定性对照。探索成功率由 1/16 逐步升至最高 6/16；未放大 std 的独立 post-train 复查从 0/4 提升到最后两轮均 **3/4**，合计 **14/48**，而 baseline 为 **0/4**。这证明稀有成功轨迹经 AR(1)-counterfactual PPO 可在该真实开场 case 上被学进去；它仍是单 case 结果，不是分布泛化证据。
- 最终 checkpoint 已导出为 `outputs/export_v3/v9_serve_cf_ar1_single16_long12_final/`。相同 seed702 的 8 场独立 ready robust self-play 只有 **1/8 clean 发球**，并出现 1 次摔倒和 1 次发球超高；平均 0.38 拍、最长 3 拍、无 50 拍。单 case 学习没有泛化且伤害整体稳定性，该候选不作为发布模型，停止继续单点过拟合。
- 下一步扩展为全部 17 条 source-valid train 开场 case 的多 case PPO + AR(1) GRPO-CF；held-out 不训练，本轮关闭新增 capture，保留 75% robust + 25% legacy 和固定 V8 KL 锚。
- 首轮 `v9_serve_grpo_ar1_64/` 完成 10 轮，但默认 GRPO 扰动弱于串行成功设置，且零成功 case 被过早标记为不可恢复：每轮采样数由 8 降至 1，最后跳过；所有已执行 GRPO 的 stochastic/det recovery 都为 0。该轮不能说明 case 物理不可达，也不能作为有效多 case 训练结果。
- 受控复跑 `v9_serve_grpo_ar1x64/` 只改变已验证的 `upper×2.0 / leg×1.5` 扰动，并禁止本轮因少量零成功而剪除 case；从同一 V8-best 和原始 17-case 池重新开始，取消无必要的 critic warmup。10 轮均保持 8 个 case，但 stochastic/det recovery 仍全部为 **0**；只有一轮对单个 case 做了 distance-progress 更新，其余均因零恢复跳过。训练内平均拍数由 1.66 降至约 1.16，DET-EVAL 最长仅 7–8 拍、无 50 拍。按预定判据停止局部随机探索，不导出该候选。
- 下一诊断改为现有 Coach/弹道规划：检查其是否能在真实 robust 开场为 server 直接生成并独立复现 clean legal 发球；若也不能，就需要显式开场技能训练/规划，而不是继续 BC 或随机扰动。
- 新增 `v2-coach` donor 只调用现有 `smart_intercept`、移动 lead 和战术 override，明确禁止位置/速度辅助与击后速度改写，输出仍是实际执行的 23D 动作。首次 `v9_serve_v2coach_donor17/` 使用 `(3.5,0)` 目标：17 个 case 中 5 个因非 reset 起点缺少前缀而拒绝，其余 12 个 source replay 全通过；V2-Coach 仅 2 次触球且均非 clean legal，最终 **0 admitted**。源池前后 SHA 均为 `a24e203b…7925`。
- 第二次 `v9_serve_v2coach_rule17/` 改用代码库已有 `RuleTacticalActorV2` 的发球参数 `target=(4.85,±1.15), arc=0.45`，仍不使用物理辅助。12 个可运行 case 中 2 次触球、1 次 clean legal；case `18ef19d6526b9a14-i001540-s0100-c00015-missed_return` 的 fresh-restore 独立复现也成功，且两次动作 `max_abs_delta=0`。最终 **1 条 admitted repair + 1 条匹配的 student-state DAgger**，其余 case 仍失败，覆盖极窄。
- 已将这条新 repair 与原有 1 条 V8-best retention 配对。首次 `v9_serve_dagger_v2coach64/` 在更新前因合并 pool 缺少顶层 `source_checkpoint_sha256` 被来源校验拒绝，未发生训练；保留失败目录。修正版 `v9_serve_teacher_v2coach_rule1_v2/` 补齐原始 V8 来源哈希，随后 `v9_serve_dagger_v2coach64_fix1/` 完成 20 轮 actor-only student-state DAgger + 完整回合 PPO；每轮确有 1 repair+1 retention，共 20 次 teacher updates 和 60 次 PPO actor updates，关闭 GRPO、capture 和 serve shaping。
- repair BC 仅从 0.1221 小幅降至约 0.1195，不能声称模仿收敛。规则选模为 best1554：训练内 DET-EVAL 最长 17 拍，final1559 最长 11 拍，均无 50 拍。best1554 已独立导出到 `outputs/export_v3/v9_serve_dagger_v2coach64_best1554/`。
- best1554 的独立 seed702 robust self-play 为 **2/8 clean 发球**，与 V8 相同；六场仍是 0 拍漏发，平均 1.25 拍、最长 7 拍、无 50 拍，无摔倒或开场 fault。它消除了单 case 随机候选的额外 fault/fall，但没有改善宽分布发球，不作为发布替代模型。
- `v9_serve_dagger_best1554_casecheck/` 已确认：source replay 通过，但 best1554 在唯一有 Coach 标签的 `s0100-c00015` case 上仍 **0 接触、未恢复**。因此首要问题是 DAgger 优化未学会已有标签，而不是简单的数据数量不足。
- `v9_serve_bc_overfit500/` 复用现有 simulator-free teacher-update 入口，增加可选 checkpoint 保存后，从 V8-best 做 500 次纯 actor BC + retention（batch 2、lr 1e-4），不混入 PPO。repair MSE 仍停在约 **0.1195**，retention MSE 接近 0；第二次更新的 repair KL 达 30.1，乘当前 0.01 后已大于 BC 项，说明锚可能压住了 OOD 标签学习。
- `v9_serve_bc_overfit500_nokl/` 的单一消融确认 KL 是优化阻塞：保留 retention BC、teacher KL=0 时，repair MSE 从 **0.1220 降至 0.000162**，retention MSE 为 **4.8e-6**，actor relative L2 约 0.030。说明现有容量和标签可以拟合，原 `kl_coef=0.01` 对大幅 OOD 动作差异过强；该消融仍不是恢复证据。
- `v9_serve_bc_nokl_casecheck/` 已完成同一 `s0100-c00015` 的真实确定性 replay：source tape 再次精确复现原漏发，过拟合候选则在第 **27** 步真实触球、无摔倒、无已判自身 fault，并完成 20 步击后验证，但 `clean_shot=False`、strict return 为 **-0.5056**，因此未恢复、未做独立成功复验，也未导出 ready。原 Coach 在第 26 步 clean legal 触球且 strict return 为 **1.1745**。这说明 student-state 标签拟合已从“0 接触”推进到“接触但出球不合格”，仍不能当作恢复证据。
- `v9_serve_bc_donor500_nokl/` 完成决定性对照：同一 V8 初始化、500 次更新和 retention，仅改用 Coach 自己成功轨迹上的 donor-state BC，repair MSE 从 **0.03565 降至 2.107e-5**，retention MSE 为 **1.274e-6**，actor relative L2 为 **0.0254**。`v9_serve_bc_donor_nokl_casecheck/` 中，该候选在第 **26** 步 clean legal 发球，无自身 fault/摔倒，strict return 为 **1.1746**，20 步击后验证通过；fresh-restore 独立复验也成功且动作 `max_abs_delta=0`。入口中的 `v8-best` 只是适配器名称，manifest SHA 对应过拟合候选，不是原始 V8。与 student-state 的“接触但不 clean”相比，该对照支持“单次 DAgger 的旧 V8 状态序列不足以闭合新策略轨迹”，但仍只证明一个 case。
- `v9_serve_bc_donor500_nokl` 已导出并通过 TorchScript 隔离加载。撤销 `selfplay_robust_v9donor500_seed702_long8/` 的性能结论。对应 Kit 日志 `kit_20261208_085307.log` 在建场时报告 256 MiB 分配失败，随后 GPU 内核启动失败。这 8 个 timeout 从性能比较中排除。
- `v9_serve_multidonor17/` 已完成相同 17 个 train 开场 case 的串行筛选：5 个非 reset 起点因缺少前缀严格拒绝，其余 12 个 source replay 全通过。V2 有 4 次接触、3 次 clean legal 并全部独立复验成功；V2-Coach 有 2 次接触、1 次 clean legal 并复验成功；V3、V4、V5、V6、V7、V8-final 均无接触、无新增成功。最终 **4 条 admitted repair、3 个不同 case、validation_failed=0**，其中 V2 与 Coach 在 `s0100-c00015` 各提供一条成功轨迹。源池 SHA 前后不变，held-out 未参与。
- 合并池 `v9_serve_teacher_multidonor4_v1/teacher_pool.pt` 含 4 条 repair + 1 条原 V8 retention；监督选择仍按 case 去重，不平均不兼容 donor 动作。`v9_serve_bc_multidonor200_kl1e4/` 完成预定 200 次 donor-state BC（batch=4、lr=1e-4、KL=1e-4），repair BC 从 **0.02614 降至 0.00703**，retention BC 为 **1.96e-6**，actor relative L2 为 **0.0184**，没有因 loss 自动延长。
- `v9_serve_bc_multidonor200_kl1e4_casecheck/` 的真实 replay 为 **0/3 已标注 case 恢复**：`s0036-c00016` 和 `s0100-c00015` 能触球但均不 clean，前者新增自身 fault；`s0141-c00004` 仍漏发。全部 12 个可运行 case 也没有其他 clean 恢复，因此未导出该候选。
- 最后一次锚调整 `v9_serve_bc_multidonor200_kl1e5/` 保持数据、200 次更新和其他参数不变，KL=**1e-5**；repair BC 降至 **0.000703**，retention BC 为 **6.15e-6**，actor relative L2 为 **0.0278**。`v9_serve_bc_multidonor200_kl1e5_casecheck/` 中，3 个已标注 case 分别在第 **25、26、24** 步 clean legal 触球，strict return 分别为 **1.1745、1.1752、0.9430**，无自身 fault/摔倒，且三次 fresh-restore 均独立复验成功、动作误差为 0；其余 9 个未标注可运行 case 没有新增恢复。因此停止 KL 调参，结果支持该弱锚足以学习已有 donor 轨迹，但不证明分布泛化。
- `v9_serve_bc_multidonor200_kl1e5` 已导出并通过 TorchScript 隔离加载。`selfplay_robust_v9multi200kl1e5_seed702_long8/` 对应的 `kit_20261208_092108.log` 也记录了同一分配失败及后续物理错误，8 个 timeout 同样排除。
- 针对“直接 replay 成功、ready self-play 失败”的异常，使用 `s0100-c00015` 的 47 步真实 raw 序列逐步比较 checkpoint core 与导出 TorchScript，**所有动作逐元素一致，max_abs_delta=0**，排除该轨迹上的导出映射差异。
- 现有 `v9_dagger_tactical64/` 与 `v9_serve_approach64/` 中共筛出 **127 个 original-train rally-start 保存状态**，来源和 SHA 记录于 `v9_opening_retention_inputs/`。`v9_opening_retention_v8_127/` 已完成：1 个缺前缀拒绝，126 个 source replay 通过，但原始 V8 只有 **1 条 clean legal retention** 经 fresh-restore 独立复验成功，其余大多仍产生自身 fault。旧 fault 池不能补齐 V8 retention，源 SHA 前后不变。
- 有界覆盖实验 `v9_opening_multidonor127/` 只让已证明有成功能力的 V2 与 Coach 尝试这些 V8 失败状态，仍要求 clean legal 和独立复验。预定判据：若新增不同成功 case 少于 5 个，就停止这条 donor 扩展路线，不继续扩大相同采集。
- 尚未证明稳定 50 拍、宽分布稳健发球或相对 V8 的技术强度提升。
- 未 commit / push 本轮新增修改。

## 可靠性修复后的独立复测

原始逐场记录和 Kit 启动输出位于 `outputs/v9_smoke/repair_recheck_z49xGE/`。seed 702，每组 64 场，单回合上限 120 秒。下表每个分布内三个策略的实际 server、receiver 及其 x、y、yaw 均逐场配对成功。所有回合均已结算，零超时。

| 策略 | 出生框 | 合法发球 | 发球接触 | 平均拍数 | 最长回合 |
|---|---|---:|---:|---:|---:|
| V8 ready 1559 | V8 窄框 | 64/64 | 64/64 | 5.44 | 16 |
| v9_serve_bc_donor500_nokl | V8 窄框 | 0/64 | 0/64 | 0.00 | 0 |
| v9_serve_bc_multidonor200_kl1e5 | V8 窄框 | 52/64 | 63/64 | 2.31 | 12 |
| V8 ready 1559 | 宽框 | 8/64 | 22/64 | 0.62 | 9 |
| v9_serve_bc_donor500_nokl | 宽框 | 0/64 | 3/64 | 0.03 | 1 |
| v9_serve_bc_multidonor200_kl1e5 | 宽框 | 8/64 | 18/64 | 0.25 | 2 |

V9 两个旧导出包自身默认框较 V8 ready 更宽。各用自身 cfg 时，单教师合法发球 0/64，多教师 49/64。宽框 V8 的首次复测把超高触球漏记为无接触；改为读取物理 serve_contact 后重跑，接触数由 10 修正为 22，合法发球仍为 8。此处用修正后的接触数。所有对照均无稳定 50 拍。

故意把 rigid patch 容量设为 1 触发了 PhysX buffer overflow。该进程与仅允许 1 步的未完成评测均返回 1，未产生 all_summaries.json。

现有多教师池用新的 retention MSE 默认权重 0.01、lr=1e-4 更新 200 次，repair MSE 从 0.028634 降到 0.000474，末次 retention MSE 约 8.34e-6。此项只验证训练标签拟合。上表使用修复前已导出的策略。

独立课程入口在本机 64 球场完成两次各一轮的 PPO 冒烟运行（iteration 1540、1541，第二次从第一次 checkpoint 续训）。两次各执行 4 次 actor update。最终 checkpoint 记录 stage 0、待累计发球 22 次、clean 18 次。该测试未到扩框门槛。
