**play-train 修复复核意见，2026-11-16**

**后续复核更新（2026-11-16）：本文下方的边界问题已处理，可以进入奖励日志与命令模式筛查。**

本次重新阅读当前代码和检查记录，并执行 `python -m pytest -q`（15项通过）、`ruff check scripts source tests`（通过）、`uv lock --check`（通过）。没有修改venv或启动训练。

- 检查脚本现位于 `tests/`：CPU检查使用pytest临时目录；Isaac检查显式记录检查数、失败与异常，环境清理异常也会导致非零。已查看真实truncation/rules均退出0、注入异常/失败均退出1的记录。本次未重复运行这些仿真。
- 续训比较包含 `kept_terms` 顺序和存档命令文件内容；命令文件变化默认抛RuntimeError，只有显式 `--allow_command_change` 才允许。相同维数的列交换已被纳入保护。
- 已查看训练正常退出0、模式不兼容退出1、训练中注入RuntimeError退出1的记录，均报告无进程残留且显存归零。当前按Python进程的实际argv精确检查，训练/Isaac检查进程为空，GPU显存0 MiB；不再把先前的退出疑虑作为下一步阻碍。
- `uv.lock`、项目依赖定义和editable包路径已恢复，锁检查通过。`uv sync --locked --dry-run` 仅提出删除13个额外包，没有提出安装或版本替换；本次没有执行sync。干净机器重建未验证，应保留这一证据边界。

**下一步决定：**保留共享venv中的13个额外包，不为清理它们执行 `uv sync`。先实现奖励分量日志，用短冒烟确认各项之和等于环境实际返回的reward，覆盖终止步缓存惩罚，并将超时价值bootstrap与环境奖励分开记录。随后可运行impulse/racket短预算筛查：同一初始化、seed、喂球集合和控制步预算，其他训练设置一致；开球和喂球分别报告样本数、触球率、合法回球率、失败原因及奖励分量。各一次只用于筛查，不能作为模式优劣的最终结论。

以下保留首次复核时点的发现和证据，状态以上述更新为准。

**奖励日志加入后的再审（2026-11-16）**

本轮只检查影响训练正确性、两模式可比性与结果解读的实际问题。当前16项pytest及ruff通过，既有边界修复仍成立。两组正在运行的筛查配置均为seed=1、24步rollout、200次更新；本次没有操作运行中的任务，也没有另开仿真。

发现一个需要修正的日志问题：[training_env.py:387](../source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/training_env.py:387) 将 `reward_terms` 的视图和 `reward_buf` 本体放入日志；RSL-RL保存这些引用到rollout结束才聚合，而环境每步原地清零并重写同一缓冲。因此历史日志被覆盖，`Reward/<part>` 和 `Reward/total` 实际变成最后一步的球场均值，不能作为完整rollout的均值。

使用当前实际 `_reward_log` 方法作两步CPU复现：奖励先1后3，应得均值2，日志聚合得到3，第一步记录也变成3。证据：[buffer_reuse_reproduction.json](/personal_fast_storage/badminton/results/diagnostics/reward_log_review_20261116/buffer_reuse_reproduction.json)。单步分量之和等于reward、残差接近0，仍无法检出这种跨步覆盖。

建议仅在生成日志时保存 `reward_terms` 和 `reward_buf` 的副本，并加一个“两步不同值、第二步不能修改第一步记录”的回归检查。PPO的奖励由包装器另行clone，本问题不改变训练奖励；按结束回合索引生成的触球率等统计也不受这个缓冲引用问题影响。现有模型和回合统计仍可用于筛查，修复前的奖励分量曲线不宜解释为rollout均值。

审查人：Codex。对象：`play-train-20261116` 当前未提交工作区；对应 [21 原始 Review](21-play-train分支训练环境与网络Review.md) 的 R1、R2、R3、R8、R9 修复。本文是独立复核，没有继续训练实验，也没有修改训练源码、参数或原有检查脚本。

核心修复方向正确。R1–R3的代码和已有实测证据支持修复成立；R8的学习率同步与存档配置导出通过CPU复核，但同维观测语义变化仍只提示。R9的路径与说明已修，依赖可重建部分尚未完成。进入两种命令模式的对照实验前，建议补下面的测试退出码与续训语义边界。

| 原意见 | 本次复核 | 状态 |
|---|---|---|
| R1 终止步惩罚 | `_reset_idx` 在父类重置前缓存正则项；`step` 对结束行使用缓存。已有超时−0.0368、33个规则结束回合零错配的日志与代码吻合 | 核心问题修复 |
| R2 真实末状态bootstrap | 重跑CPU检查：超时行使用 `r+γV(final_obs)`，非超时行不补偿；无超时分支保持父类行为 | 实现验证通过，训练收益仍未量化 |
| R3 空样本NaN | 日志跨完整rollout合并；空集合不求均值，相关指标记录Count。重读两次训练全部126+84条标量，无非有限值 | 修复确认 |
| R8 学习率 | CPU检查使用Adam保存学习率0.00033、构造学习率0.001，load后两处均为0.00033，轮数恢复为7 | 可直接证明，不需要长训才能验证同步语义 |
| R8 导出配置 | 用临时副本制造工作区/存档文件不同，确认采用存档内容且按layout替换COMMAND_MODE；真实存档重新导出通过 | 此项修复确认 |
| R8 续训一致性 | command_mode、维数/列号、部分网络设置不一致会拒绝；同维的命令文件语义变化只打印提示 | 仍有边界，见下文 |
| R9 路径和文档 | evaluate的REPO为parents[2]，README和包说明与单学习者103维接口一致 | 此部分修复 |
| R9 依赖锁定 | 根目录仍没有uv.lock，根pyproject仍只含ruff配置 | 原意见的这一部分仍未解决 |

R1物理日志属于对方已执行的检查，本次阅读了完整PASS记录并核对实现，没有再次启动相同的仿真。R2、R3和R8上表中明确写“重跑/重读/临时副本”的部分是本次独立执行的检查。此次未复跑官方对战；已有对战结果也只是接口证据。

**补查一：检查脚本会将未捕获异常变成成功退出，纳入仓库前应修复**

位置：`/tmp/play_smoke/check_terminal_step.py:109`。

脚本在 `finally` 中执行 `os._exit(1 if failures else 0)`。若异常发生在任何 `check()` 调用前，或检查过程中抛出异常而未加入failures，finally仍以0退出，并抑制异常传播和traceback。

本次不启动模拟器，在子进程中给实际脚本的AppLauncher注入轻量替身，并在导入任务时故意抛RuntimeError。实际结果：打印 `INJECTED RuntimeError before checks`、`FAILURES: []`，**returncode=0，stderr为空**。证据：[test_exit_code_reproduction.json](/personal_fast_storage/badminton/results/diagnostics/play_train_review_followup_20261116/test_exit_code_reproduction.json)。

这不否定既有日志中真实执行并打印PASS的检查，但不能以脚本退出码0单独证明整套检查成功。建议将检查主体放在显式异常处理内，默认退出码1；只有检查完整执行且无失败才设0。异常须打印traceback并保持非零。若必须强制退出绕开Kit关闭卡住，也应在记录异常后携带正确的结果码。

建议保留这两份回归检查到仓库：CPU检查默认可运行，依赖Isaac的检查作为显式集成检查。先修复退出码，并消除硬编码 `/tmp/play_smoke/lr_probe.pt` 等固定输出路径，再迁入。测试应保留断言末状态/终止步奖励等行为价值，不需要额外测试目录框架或审批层。

**补查二：R8尚未阻止同维数、同模式、不同观测顺序的续训**

位置：[train.py:118](../scripts/rsl_rl/train.py:118)、[train.py:140](../scripts/rsl_rl/train.py:140)。

当前layout只有整数列和 `observation` 这个整体term；无法描述103维term内部每列含义。代码虽然比较了保存的command_player_cfg.py，但文件不同时仅打印 `[RESUME] ... differs ...`，仍继续加载。

本次在临时目录复制真实run的params，保持mode=impulse、full_dim=103、columns和YAML均不变，只把观测拼接的 `forward(2), root(3)` 换成 `root(3), forward(2)`。调用当前check_resume通过，只给出上述提示。没有修改真实工作区或存档。证据：[same_dimension_resume_reproduction.json](/personal_fast_storage/badminton/results/diagnostics/play_train_review_followup_20261116/same_dimension_resume_reproduction.json)。

因此“impulse存档不能直接切racket”已经得到保护，“相同103维就能保证观测含义不变”尚未得到保护。建议普通续训默认使用保存的命令配置，或者遇到命令配置内容变化时拒绝普通续训，并为有意变更语义的实验明确使用新阶段；不需要引入指纹、索引或账本。若当前选择允许变化并打印提示，文档应明确这是允许的实验变更，而不是完整语义一致性保证。

**补查三：已有训练试跑有未退出进程，不能将关闭问题限定为检查脚本**

检查期间观察到PID `3941300` 仍运行，命令为 `train.py --run_name fix_e2e`，运行超过20分钟且继续消耗CPU和约2.4GiB GPU资源。关联 `/tmp/play_smoke/e2e/train1.log` 已记录三轮更新完成，随后因当时版本 `LearnerVecEnvWrapper` 缺少close而报AttributeError。当前工作区已恢复close方法，所以这条旧日志**不能证明当前代码仍存在close缺失**。

它能证明的是：当次训练命令没有干净退出，`timeout 540` 也没有让该进程在540秒内消失。现有证据不足以直接说“只影响检查，不影响训练”。应把数值检查成功、训练更新完成、进程正常退出分别验证。当前同配置续训/导出/评测的成功记录仍保留，不与这条旧失败记录混淆。

本次没有发送信号、关闭该进程或操作任何既有train会话。建议后续用当前版本验证训练成功和异常拒绝两条路径的退出码与进程消失；异常拒绝应为1。保留失败日志，避免给训练入口普遍添加无条件os._exit来掩盖清理错误。

**R4–R7实验的下一步建议**

先加奖励分量日志，再做impulse/racket短预算对照是合适的顺序。日志至少区分触球、击球质量、接近目标、赢/输、动作变化、姿态正则，并记录各项总和与总reward的一致性；开球和喂球分别记录样本量、命令生成率、触球率、合法回球率、规划余量和失败原因。

两组应从相同初始化/训练预算开始，保持物理、奖励、网络、seed及喂球集合一致，仅改变命令模式。统一“控制步数/样本预算”比仅统一墙钟时间更合适；评测分别报告开球和接球表现，不能按对zero总胜率选优。各一次短训可用来发现完全没触球、奖励主导或数值不稳定，不能据此宣布一种命令模式更优；有有效击球差异后再复测seed。

这次没有实施奖励日志或运行两组实验。建议先处理上述退出码和续训语义边界，再按这个顺序继续。

**本次证据**

- [独立复核结果目录](/personal_fast_storage/badminton/results/diagnostics/play_train_review_followup_20261116)
- [两次训练全部TensorBoard标量扫描](/personal_fast_storage/badminton/results/diagnostics/play_train_review_followup_20261116/tensorboard_checks.json)
- [存档配置优先来源检查](/personal_fast_storage/badminton/results/diagnostics/play_train_review_followup_20261116/export_config_source_check.json)
- [重新导出自检](/personal_fast_storage/badminton/results/diagnostics/play_train_review_followup_20261116/reexport_policy_2.json)

CPU检查仍采用 `/tmp/play_smoke/check_learner_ppo.py`，本次所有打印的断言通过，未修改该脚本；它的既有输出路径问题在上文已说明。当前 `ruff check scripts source` 通过。
