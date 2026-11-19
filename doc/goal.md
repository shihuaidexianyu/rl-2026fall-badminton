# 自主训练目标（Claude 每次唤醒先读本文件）

本文件是自主循环的唯一依据，不依赖对话记忆：每次唤醒都从本文件、`doc/progress.md` 和 `scripts/skill/status.py` 的输出重建状态。用户的新指示优先于本文件。

## 最终目标

按 `TODO.md` 从零训练 Booster T1：步法、合法发球、移动接球、多拍。最终产出能接入官方 play（`player_cfg.py` + TorchScript）、并通过全部验收的模型。

## 用户指示（2026-11-18，优先于下文）

1. **暂停扩展训练目标**：M5（接球/合体）、M6（多拍/部署）的训练和新功能代码暂停。GPU 和每次唤醒的主要动作都先给 M2。
2. **M2 移动后停稳是唯一的训练重点**：两组（`p1a2_nogait`、`p1a2_still`）用同一版 `eval_s1b.py` 评测（含 `failure_breakdown`：到位 / 摔倒 / 从未进入 0.2 m / 进入但不稳，以及不稳时卡在哪个条件），按方向、距离拆分失败原因。到位率仍为 0 时，围绕"进入目标区并降低角速度"调整训练，**直到 S1b 通过**。仍然每次只改一个变量，并记录假设与结果；每 3 次调整向用户汇报一次，但不因次数上限停下。
3. **发球要补测**：固定场景验收已过，但还要补测出球速度、落点偏差和扰动鲁棒性（`scripts/skill/eval_serve_robust.py`，诊断用，不是验收门槛，也不改门槛）。
4. **接球、多拍目前只有代码或冒烟验证**，在 progress 和汇报中不得写成训练成果。
5. **奖励修改按 `doc/reward_design_review.md` §3 的顺序**：一次只改一类信号，保留旧检查点和固定评测。球拍触地让步法命令失败，但与跌倒分开记录；不改 S1b 的场景、定义、门槛；不强制双脚同时着地。发球奖励动手前，先请用户确定目标是“合法落界”还是“指定球速和落点”。每次改动前先说明改什么、依据是什么；改动后跑测试和仿真冒烟，并在 progress 中写明假设、结果、是否需要重启训练。不擅自停止正在训练的组。
6. **每轮训练（每个 200 轮检查点）后用中文发 Server酱 通知**：`scripts/skill/watch_runs.py`（tmux 会话 `bl-game-watch`）自动评测 S1b 并推送，训练崩溃或结束也推送。换新组时用新 run 名重启 watcher。SendKey 只放在环境变量 `SERVERCHAN_SENDKEY` 里，不写进任何文件或日志。
7. **保留 rf/rf400 并新增 stand 对照（2026-11-18 18:18）**：用户认为现有两组仍可能提升，明确要求不停止它们，同时启动 `stand_ang_vel=1.0` 实验；暂时允许 3 组并行。`p1a2_stand/model_200` 与 `p1a2_rf/model_600` 是同起点 rf400 再训 200 轮的 A/B。
8. **新增定点原地拍面轨迹训练（2026-11-18 19:20；20:00 修正）**：用户明确要求加入定点任务并开训，且纠正目标不是“从球学挥拍时机”：接触时刻、接触位置、目标拍速和拍面朝向预先指定，机器人只需实现指定运动。随后明确应优化整条有位置/朝向的甜区轨迹，以轨迹 cost 和密集反馈统一发球、回球训练。最终指定：**本训练任务不启用球和碰撞**，只实现整条甜区轨迹及 `t*` 时刻的拍速向量和拍面朝向，避免碰撞计算拖慢训练。保留上述三组 M2，新任务作为额外一组；203/222 观测、动作合约、时钟和已有验收均不改。新任务没有预设晋级门槛，不能把代码、冒烟或轨迹跟踪结果称为已具备真实回球能力。
9. **未来联合策略决策（2026-11-18 20:34；暂不执行）**：当前保留各任务自己的完整单任务 checkpoint；可先按任务路由调用，作为稳定基线。若以后要求一个统一策略，不平均或硬拼完整 checkpoint 权重；优先训练带显式 `skill_id` 的 student，分别蒸馏各任务 checkpoint，再做任务均衡的联合 PPO 微调。联合阶段应按任务分别归一化 advantage，并用任务条件输入/critic；若仍互相干扰，再考虑任务专属 actor 残差分支和旧策略 KL 保护。现有 `task_weights` 只是采样配比，不构成防遗忘机制。此设计不解除 M5/M6 暂停，须待 M2 完成且用户恢复相关工作后再执行。
10. **旅行速度 A/B 与定点挥拍重启（2026-11-19 09:27，用户批准）**：最新评测显示 M2 只剩旅行速度未达标，用户选择以 `p1a2_guide14`（自 `p1a2_rf400/model_1800`，仅 `guide_max_speed=1.4`，课程进度 1.0）取代原计划的 hold_tilt 组，对照为 rf400 继续训练。同时批准停止旧 `static_return` 并以新配置（6–10 m/s 拍速区间 + 放宽核）从 `M_serve_pass` 重启为 `static_band`。rf / rf400 / stand 继续运行不停，当前共 5 组训练。
11. **停止 rf / rf400 / stand（2026-11-19 10:45，用户批准）**：三组 800 轮后旅行速度一直在 0.45–0.47，按停滞判据已停滞；在原 P-guide 上限 1.0 下参考本身只有约 0.546（估算），继续训练不能越过 0.55。rf 停于 1986 轮（最新检查点 1800），stand 停于 1446 轮（1400），rf400 写出 model_2000 后停止（作为 guide14/200 的同训练量对照）。全部检查点保留。现在只剩 `p1a2_guide14` 与 `static_band` 两组，回到“同时最多 2 个训练”。

## 里程碑与完成判据

冻结的模型复制到 `logs/frozen/<名字>.pt`，验收 JSON 放在旁边。命令前缀统一为：

```bash
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH=$PWD/source/badmintonlab_game
```

| # | 里程碑 | 训练 | 完成判据（机器可查） | 冻结为 |
| --- | --- | --- | --- | --- |
| M0 | Stage 0 自检 | `stage0_checks.py` | `logs/stage0/stage0_report.json` 中 `all_passed=true` | 已完成 |
| M1 | 1A-1 全向速度跟踪 | `T1-Skill-Move-v0` | `Curriculum/level=2`，且在 level 2 上连续 ≥200 轮满足 `ema_track` 的 20 轮均值 ≥0.60、`ema_fall` 的 20 轮均值 ≤0.10（用 20 轮均值，避免单轮噪声打断计数） | `M_1a1` |
| M2 | 1A-2 急停与固定 S1b | `T1-Skill-MoveStop-v0 --init_checkpoint M_1a1` | `eval_s1b.py` 输出 PASS（停稳前速度 ≥0.55、到位 ≥60%、截止稳定 ≥60%、跌倒 ≤2%） | `M_move_pass` |
| M3 | 1B Phase 1 破局 | `bc_serve_init.py`，然后 `T1-Skill-Serve-v0 --init_checkpoint <BC>` | 训练日志 `Serve/net_cross_rate`（20 轮均值）连续 ≥100 轮 >0.60，且 `eval_serve.py --phase 1` 过网率 >60% | `M_serve_p1` |
| M4 | 1B Phase 2 收势 | `T1-Skill-ServeP2-v0 --init_checkpoint M_serve_p1` | `Serve/prior_scale=0` 之后，`eval_serve.py --phase 2` 输出 PASS（合法 ≥90%、过网落界 ≥80%、高球 ≤1%、跌倒 ≤2%） | `M_serve_pass` |
| M5 | Stage 2 合体与接球 | `bc_merge.py` collect/fit，再混合 PPO（`T1-Skill-Mixed-v0`，lr 1e-4，30/30/40，`env.receive.level=2a`） | 每级用 `gate_receive.py` 判定（S1b PASS、发球合法率下降 ≤5 个百分点、`eval_receive.py` 全样本合法回球率 ≥60%），通过才换下一级重训；2c 通过即完成 | `M_unified` |
| M6 | Stage 3 多拍与部署 | 两拍恢复、轻量域随机化、`player_cfg.py` 适配、`export_policy.py` | `export_policy.py` 的 `export_checks_passed=true`（max diff、闭环、网络延迟），**并且**官方 `bl-play` 经 `player_cfg.py` 跑通发球、S1b 和双侧接球、前处理加推理 <20 ms。只有前者不算完成 | 提交包 |

M1 与 M3 互不依赖，可以并行。M5 的代码（接球任务）可以在 GPU 训练期间先写。

## 每次唤醒的流程

1. 读本文件和 `doc/progress.md` 的最后 3 条记录。
2. 运行 `python scripts/skill/status.py`，查看会话、指标、检查点、崩溃情况和磁盘。
3. 按下表决定**一件主要动作**：

| 情况 | 动作 |
| --- | --- |
| 运行崩溃（Traceback / 非 0 退出 / 会话消失） | 读控制台日志末尾定位原因，修复后从最新检查点用 `--init_checkpoint` 续训（换新 run_name） |
| 达到当前里程碑判据 | 跑对应评测；PASS 就冻结模型，启动下一里程碑 |
| 新检查点到了评测节奏（M2/M4：每 600 轮一次） | 后台跑评测，结果写进 progress |
| 停滞（定义见下） | 诊断后做**一处**修改，续训 |
| GPU 只有 1 个训练且有可并行的里程碑 | 启动它 |
| 训练都正常推进 | 先做 M2 诊断与发球补测；M5/M6 代码按用户指示暂停 |

4. 在 `doc/progress.md` 末尾追加一条记录（格式见文末）。
5. 安排下次唤醒：训练正常推进时 1500 s；等待评测或冒烟测试时 270 s。

## 停滞判据与调整规则

- **停滞**：当前里程碑的主指标连续 500 轮提升 <0.02（绝对值），且期间没有课程晋级。主指标：M1 为 `ema_track`，M3 为 `net_cross_rate`，M4 为 `land_in_rate`。M2 的停滞标准是连续 2 次 S1b 评测都未通过，且没有任何一项提升 ≥3 个百分点。
- **调整方式**：先看各项 `Episode_Reward/*`、跌倒率和失败分组，再做诊断。每次只改一个变量，并把假设和预期效果写进 progress。改完后用同一网络从最新检查点续训，旧 run 和检查点保留。同一处停滞最多尝试 3 次，仍无进展就上报用户。
- **可以自主修改**：
  - 奖励权重与 σ（在 TODO 起始值的 ×0.3–×3 之内）
  - 新增纯加法的引导项（必须通过 Stage 0 的 additive 检查）
  - 课程阈值、entropy、lr、初始 std、回合长度
  - 每处修改都记入 `doc/skill_pipeline.md` 的"偏差"一节。
- **禁止修改**：
  - `skill/s1b.py` 和所有验收门槛与定义
  - 1 ms × 20 时钟；验收时的 10–40 ms 延迟
  - 203/222 观测布局（改了无法合体）；动作合约
  - 不得加载 `rl-2026fall-badminton` 或任何历史检查点
  - 不得修改 sibling 仓库和 `eval-play`

## 改代码后的检查

- `python -m pytest -q tests` 和 `ruff check .` 必须通过。
- 改了 env 代码，先做 64 个环境、2 轮的冒烟测试，再起长训练。
- 改了动作合约、锁存或 reset 逻辑，重跑 `stage0_checks.py`。

## 资源与安全

- 同时最多 2 个 `bl-game-*` 训练。长训练用 `scripts/skill/launch_tmux.sh <name> <train.py 参数>` 启动。
- 只操作 `bl-game-*` 会话和自己启动的进程。不碰 `train-*` 会话、TensorBoard 或其他用户的进程（如 trellis2）。
- 持久盘剩余空间 <10 GB 时清理：每个 run 只留最近 3 个检查点，`logs/frozen/` 全部保留。根分区几乎已满，不要往仓库和持久盘以外写文件。
- **根分区（20 GB）每次唤醒都要查**：基线可用空间约 0.2 GB（大部分被会话外的文件占用，例如 11-03 的 454 MB 日志、`/root/.cache` 5.5 GB，这些都不归我管）。可用空间降到 <100 MB 或一次唤醒内下降超过 50 MB 时，清理本会话产生的 `/tmp/isaaclab/logs/isaaclab_2026-11-1[78]_*.log`。正在被训练进程打开的日志用 `: > file` 截断，不要删除；其他用户或进程的文件不碰。Isaac Lab 往这里写日志，写满会导致 `OSError: No space left on device`（2026-11-18 07:21 发生过一次）。
- 不 commit、不 push，除非用户要求。

## 何时停下来找用户

- 同一处停滞 3 次调整都无效。
- 判断需要改动 TODO 的定义或验收标准。
- 修不好的反复崩溃。
- 磁盘 <5 GB。
- 需要在仓库外操作。
- M6 完成：停止循环，写最终报告。

## progress.md 记录格式

```
## YYYY-MM-DD HH:MM  当前里程碑
- 运行：<run_name> iter=N，关键指标（与上一窗口对比）
- 动作：<做了什么 / 无>
- 判断与依据：<为什么>
- 下次检查：<看什么，约多久后>
```
