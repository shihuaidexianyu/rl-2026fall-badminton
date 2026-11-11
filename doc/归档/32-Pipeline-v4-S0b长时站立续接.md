# 32 Pipeline v4 S0b 长时站立续接

## 结论

2026-11-08 21:11 CST，Pipeline v4 的 S0b 已在 Isaac Lab 仿真中完成：两个独立 seed 的 6/20/60 秒扰动站立正式考试全部通过，两场同 seed 默认姿态回归均未退步，120/300 秒有限窗诊断分别为 720/720 完整成功且零摔倒。最终 safe checkpoint 为 `model_443.pt`。

这证明的是当前冻结考规下的站立能力和 300 秒以内有限窗表现，不是无限期稳定、实机验证或羽毛球击球能力。队列最终为 `awaiting_independent_stage_review`，`blocked_lesson=2`；S1 及后续击球课程没有启动。

## 1. 父子续接与最终存档

- 父队列：`/personal_fast_storage/badminton/results/queues/pipeline_v4_s0a_20261108`，保持只读。
- 子队列：`/personal_fast_storage/badminton/results/queues/pipeline_v4_s0b_20261108`。
- 父 safe：S0a `model_348.pt`，SHA256 `2aed98289d04b1bece1e07110876b3bb392456b9a5286cd4291e3108364125ef`。
- S0b 首块 `L1_b0`：全局 block 4、seed 44009、16384 环境、95 次 PPO 更新，从父 safe 恢复。
- 新 safe：`/personal_fast_storage/badminton/runs/badmintonlab_pipeline_v4/2026-11-08_18-36-44_v4_pipeline_v4_s0b_20261108_L1_b0/model_443.pt`。
- 新 safe SHA256：`5c3b1f0ff6a04b4705328e395f125fba1393b050c2d580878e3099ec2a801830`。
- 训练 final hook 证明恰好 95 次更新、37,355,520 环境步，Actor 确实改变，优化器恢复且未显式重置 std。

原绝对起点仍为 2026-11-08 10:32:44.918831+08:00，36 小时截止和 15 亿步总预算均未重置。

## 2. S0b 六场正式考试

每场均为 720 个唯一首试次；非摔倒行必须执行完整窗口。6/20/60 秒分别对应 300/1000/3000 个 50 Hz 控制步。以下结果均由队列按冻结 spec、实际出生 manifest 和原始行重新计算门禁，不是训练期指标或录像推断。

| seed | 窗口 | 完整成功率 | 摔倒率 | 平均保持好步率 | 最长连续失稳 | 最大保持漂移 |
|---|---:|---:|---:|---:|---:|---:|
| 71111 | 6 s | 720/720 = 100% | 0 | 99.9231% | 0.04 s | 3.41 cm |
| 71111 | 20 s | 720/720 = 100% | 0 | 99.9710% | 0.04 s | 3.41 cm |
| 71111 | 60 s | 720/720 = 100% | 0 | 99.9828% | 0.04 s | 5.39 cm |
| 72011 | 6 s | 718/720 = 99.7222% | 0 | 99.9176% | 0.04 s | 3.73 cm |
| 72011 | 20 s | 720/720 = 100% | 0 | 99.9700% | 0.04 s | 3.88 cm |
| 72011 | 60 s | 720/720 = 100% | 0 | 99.9861% | 0.04 s | 6.05 cm |

六场均满足：完整成功率至少 99%、摔倒率至多 0.5%、36 个起点格逐格覆盖及成功率门禁、平均保持好步率至少 99%、最长连续失稳至多 0.20 秒、最大漂移至多 0.30 米。唯一非满分场是独立 seed 的 6 秒场，有两个非成功试次但无摔倒。

## 3. 默认姿态防遗忘回归

候选模型在两个相同 seed 的 S0a 默认姿态 6 秒回归中均为 720/720 成功、零摔倒。相对冻结父 `model_348.pt` 基线，整体和全部 36 个起点格的成功率下降均为 0，未触发 2 个百分点阻断线。

回归证据为子队列下：

- `L1_b0_default_seed71111_hold6.exam.json` 与 `.regression.json`；
- `L1_b0_default_seed72011_hold6.exam.json` 与 `.regression.json`。

只有六场 S0b 和这两场回归全部通过后，事件流才记录 `promoted`，候选因此进入 safe 链；此前的 smoke 和训练中间存档均未进入 safe。

## 4. 120/300 秒有限窗诊断

| 窗口 | 完整成功 | 摔倒 | 真实控制步 | 平均保持好步率 | 最长连续失稳 | 最大漂移 |
|---|---:|---:|---:|---:|---:|---:|
| 120 s | 720/720 | 0 | 每行 6000 | 99.9849% | 0.04 s | 9.56 cm |
| 300 s | 720/720 | 0 | 每行 15000 | 99.9847% | 0.04 s | 17.86 cm |

两份报告均保持 `diagnostic_only=true`、`curriculum_passed=false`，不参与课程晋级。300 秒最大漂移高于 120 秒，说明长窗下漂移有所累积；这些结果不能外推为无限期稳定，也没有覆盖实机传感、延迟和接触差异。

## 5. 编排故障与安全恢复

首次 `L1_b0` 训练完成后，训练和录像共用 label `L1_b0`，导致 deterministic operation ID 冲突。协调器按防篡改设计进入 `failed_stop`，没有启动录像或重复训练。

修复仅改变受控源码中的 `scripts/rsl_rl/queue_s0b_continuation.py`：录像使用独立 `${label}_video` operation 命名空间；新操作记录启动源码/launcher；旧证据按审查批准的 legacy ID 继承旧源码身份；settled 重放核验证据哈希、身份和步数；已有 preflight 只读核验而不改写。

恢复由 `recovery_review.json` 精确绑定故障 state/journal/events、旧 launch review、旧/新源码、七个 legacy operation、原 preflight、L1_b0 final hook 和 candidate。离线结果为 29 项测试、15 个子测试通过，Ruff F/E9 通过。真实恢复没有重跑或重复结算 L1_b0。

事故快照和审查位于：

`/personal_fast_storage/badminton/results/diagnostics/pipeline_v4_s0b_continuation_20261108/`

包括 `runtime_fault_l1_b0/`、`independent_recovery_review.md`、`recovery_review.json` 及离线测试输出。

## 6. 最终账本与停止状态

19 项 operation 全部为 `settled`，`uncertain=false`，没有失败预留。分类账独立相加等于 state 总账：

| 类别 | 环境步 |
|---|---:|
| 预检（含父队列历史） | 742,992 |
| 训练（含父队列历史） | 205,258,752 |
| 考试与诊断（含父队列历史） | 31,124,432 |
| 录像（含父队列历史） | 2,000 |
| 不确定预留 | 0 |
| **合计** | **237,128,176 / 1,500,000,000** |

最终 `checkpoint`、`safe_checkpoint`、`best_checkpoint` 均为上述 `model_443.pt`。协调器、训练和考试进程均已退出，GPU 已释放；没有 S1 operation 或事件。

## 7. 录像与证据入口

- 通过录像：`/personal_fast_storage/badminton/videos/pipeline_v4_s0b_20261108/L1_b0_passed_lesson1.mp4`。
- 视频为 960×640、25 fps、200 帧、8 秒；`L1_b0_passed_lesson1_contact.png` 抽帧中机器人保持站立。录像只作视觉核查，不代替正式考试。
- 最终 state/journal/events：`results/queues/pipeline_v4_s0b_20261108/` 下对应文件。
- 最终独立证据复核已完成，结论为 `s0b_evidence_verified`、`s0b_curriculum_passed=true`、`s1_approved=false`。报告 `independent_stage_review.md` SHA256 为 `565c7a8fb3ad6435bb6b44c83e078e88a9bbb523866a9efda4c2741c2865bfed`；绑定文件 `stage_review.json` SHA256 为 `0373d395cddc1229c16f1f1a81b970fb8ff86fcff392c7ac4916f828018a28bb`。二者位于上述诊断目录。

下一步只能先审查并设计 S1 移动到位课程；本批次不构成 S1 或后续击球训练批准。本轮未 commit、未 push。
