# 30 Codex项目工作记忆

**更新时间：2026-11-10 01:07 CST。** 当前直接续训仍在后台运行：从 `model_443.pt` 载入，8192 环境、600 次新增更新，日志在工作区 `logs/`，存档在 `runs/`。当前代码已移除队列、审批、指纹、账本、考试和诊断包装器；本次清理后的源码只会在下一次启动时载入。实时状态以进程、日志和存档为准。

## 清理后的目录规则

工作区根目录是`/personal_fast_storage/badminton/`，唯一可写主仓库是其下`rl-2026fall-badminton/`。Claude Code的整理提交为`8ac4fa6`与`c3f2745`，详细依据见[00-目录与数据地图](00-目录与数据地图.md)。

|产物|工作区下的位置|
|---|---|
|训练存档、TensorBoard、完整参数、导出策略|`runs/<实验>/<时间_运行名>/`|
|队列状态、事件、考试与启动命令|`results/queues/<队列名>/`|
|诊断与一次性分析|`results/diagnostics/<主题_日期>/`|
|对战评测、技能体检|`results/eval/`、`results/skill/`|
|视频、该视频的封面/截帧/参数/渲染日志|`videos/<主题_日期>/`|
|独立截图|`screenshots/<主题_日期>/`|
|后台控制台日志与启动脚本|`logs/`|
|结论、方案、文档证据|仓库`doc/`、`doc/方案/`、`doc/进度/`|

`tmp/`只放锁文件、索引缓存和临时草稿；新成果不再放工作区根目录或仓库`outputs/`。Hydra自动参数快照经`outputs`兼容链接进入`runs/_hydra/repo/`。仓库`tmp/usd/`是机器人转换缓存，不能误删；队列运行时不能删除`tmp/ground_revised_training.lock`。

四个兼容链接已实测存在且目标有效，必须保留：

- 仓库`logs/rsl_rl` → 工作区`runs/`。
- 仓库`logs/eval` → 工作区`results/eval/`。
- 仓库`logs/skill` → 工作区`results/skill/`。
- 仓库`outputs` → 工作区`runs/_hydra/repo/`。

迁移表含70条移动、4个兼容链接、2个多余硬链接名清理；逐条核对的新目标全部存在。不是所有旧`tmp/...`路径都有兼容链接：旧JSON中的路径应查[路径迁移对照](索引/路径迁移对照-2026-11-08.tsv)，不能因旧路径失效就认定数据丢失。历史JSON与启动脚本是原始证据，不为美化路径而改写；人写的文档与适用脚本使用新路径。

## 查找历史与更新索引

先查[训练运行索引](索引/训练运行索引.md)及其CSV，再查[结果与媒体索引](索引/结果与媒体索引.md)。当前索引有111条训练：步法67、步法开发20、对战基线1、地面指令19、持续保持4。

追溯顺序是运行名→`logs/train-*.log`完整命令/报错→`runs/.../params/*.yaml`与存档→队列的考试JSON和事件→编号文档。索引中的训练期成功率不等于独立考试；标“有改动”的git版本也不能单独还原当时全部代码。

索引生成、迁移和路径重写脚本已在 2026-11-10 的代码精简中删除。现有索引保留为历史快照；新训练直接查看 `runs/` 下的存档、参数和 TensorBoard，以及 `logs/` 下的控制台日志。

## tmux与训练现场

Claude Code关闭了115个已结束且无子进程的历史tmux会话；115份屏幕日志仍在`/personal_fast_storage/badminton/logs/tmux_closed_20261108/`。关闭空会话不等于删除模型或训练日志。

本次实查仍有`tb`、`racket-m1`及3个其他项目的`ltm-*`会话；没有羽毛球`train.py`或`queue_ground_persistent.py`进程。`tb`有TensorBoard服务，`racket-m1`还有旧监视脚本，不能仅凭会话名称认定空闲，更不能干扰其他项目的会话。

**用户于01:28要求停止持续保持队列。** 协调器在01:28:14中断，训练在01:28:22退出。队列`state.json`的`phase=failed_stop`来自`KeyboardInterrupt`，同时有明确`user_requested_stop`记录；不要误报为新崩溃或自动重启。状态目录为`/personal_fast_storage/badminton/results/queues/persistent_ground_1ms_20261108_0055/`。

最新正式存档位于`/personal_fast_storage/badminton/runs/badmintonlab_persistent_ground/2026-11-08_01-06-08_persistent_scratch_b2_S0_default_persistent_ground_1ms_20261108_0055/model_274.pt`：第2块25轮价值预热结束，尚未完成该块或独立考试。该存档记录第2块19,660,800环境步，旧队列累计字段尚未包含这部分；以后核算预算应连同第1块196,608,000步及两次预检一起保留，不能只抄队列总数或重新归零。

训练配置仍为1ms物理、50Hz策略、10–40ms执行器延迟；持续保持Actor203维、Critic238维，仅实现S0/S1。S0没有验收通过，S1及后续全场击球课程不能宣称已开始。

## 审查结论与待处理事项

七项跨训练路线的发现已集中记录在[31-训练发现与后续验证](31-训练发现与后续验证.md)，后续设计先查该篇的数据出处和适用范围。尤其不能把旧5ms路线的成功、新随机初始化路线的失败，以及零动作功能预检合并成同一套模型的考试结果。

[29-代码与训练课程审查报告](29-代码与训练课程审查报告.md)是本轮关键后续依据。第1块训练期全程0成功，但没有独立模型考试；自动文档里的“最近考试0%”实际取自64环境零动作功能预检，不能混用。

报告将“把微调使用的0.06探索标准差及0.15上限沿用到随机初始化”列为严重候选原因；这是审查推断，尚无只改变探索噪声的受控实验，不能写成已证实的唯一根因。另需处理1ms下时间预算与课程容量、Critic持续任务语义及无界特征、60秒考试超时风险、S1_mixed考题覆盖、模型考试/功能预检分栏及其余审查条目。

这些修订尚未实施。本轮任务是阅读、核对和保存记忆，没有修训练参数或恢复训练；之后按用户新的修订/开训指令推进，不能用更早的持续训练授权覆盖这次明确停止。日常仍先激活环境、只用uv、用中文和CST记录；长任务进tmux，保护其他项目进程，提交与推送按会话已有授权范围执行。

































<!-- PIPELINE_V4_CURRENT_START -->
新版v4队列：awaiting_independent_stage_review；课程1；本轮采样177,381,840/1,500,000,000；存档/personal_fast_storage/badminton/rl-2026fall-badminton/logs/rsl_rl/badmintonlab_pipeline_v4/2026-11-08_15-41-35_v4_pipeline_v4_s0a_20261108_L0_b2/model_348.pt。独立考试：/personal_fast_storage/badminton/results/queues/pipeline_v4_s0a_20261108/L0_b2_hold6.exam.json；功能预检单独记录。状态：`/personal_fast_storage/badminton/results/queues/pipeline_v4_s0a_20261108`。
旧停训记录是历史，不适用于本次Goal授权的新队列。
<!-- PIPELINE_V4_CURRENT_END -->


































### 2026-11-09 底层训练性能优化已接入

用户授权参考公开Isaac资料深入优化。当前训练现场pipeline-v4-next及主仓库公共底层均已接入快速延迟缓冲、Warp融合PD/限矩、Pipeline观测复用、足部按需读力和线程配置。Pipeline系列默认Warp；train默认按容器配额Kit/TBB至多16、PhysX至多4，显式参数可覆盖。其他任务保持自己的Torch数学后端，1ms/20子步/10–40ms延迟、课程奖励和门槛保留。

同16384环境短PPO对照38121→42692步/秒（+12.0%，等样本计算时间−10.7%）；32768为56800（+49.0%），尚未验证学习效果、未改正式环境数。65536初始化遇PhysX 64K材质上限，只结束本轮该诊断，失败保留。256×600步、双方152次终止/reset，511值逐位一致；同规模6次PPO损失一致；整合回归105测试和146子测试通过。当前训练树StrictHold和主仓库Pipeline的train.py均完成512环境×2次更新短跑、退出0。这些是性能/入口验证，不是课程通过。

方案和证据见[36](36-Isaac底层训练性能优化.md)及`results/diagnostics/training_efficiency_20261109/optimization_final/README.md`。前一轮诊断README的“PPO仍排队”已撤销，旧等待脚本已被替代。所有本轮诊断结束，没有恢复正式课程、没有safe晋级、未commit/push。已有源哈希签名队列不得套用旧发布签名续跑新源码；需要使用新代码时记录新revision和成本，保留旧证据。


### 2026-11-09 性能优化GitHub发布

用户随后明确要求优化完成后提交到GitHub。本轮14个性能相关文件已提交并推送独立分支`perf/isaac-training-20261109`，提交`cf791d77b8ed0c0e4e7eb66914ecd2ec04296260`；已用ls-remote核对远端SHA一致。干净发布树83项测试及138子测试通过，注册表版本的benchmark完成512环境×2次PPO更新，退出0且源哈希稳定。远端main未合并，原有未提交课程修改保留；前文“未commit/push”为发布前历史状态。提交链接：https://github.com/shihuaidexianyu/rl-2026fall-badminton/commit/cf791d77b8ed0c0e4e7eb66914ecd2ec04296260 。完整发布清单见`results/diagnostics/training_efficiency_20261109/publication.json`；原integration_manifest记录的是初次接入时点。


### 2026-11-09 性能优化已合入main

用户明确要求合入主分支。13个共同性能文件已移植到main并推送GitHub，提交`da45d48070f495317b990e378d61b5aef4f609fb`，远端main SHA已核对一致；30项回归通过。保留main现有课程版本，没有引入课程分支的RecoveryEnv及其前置提交。已有6份未提交文档/索引在合并前后逐文件SHA核对保留；此前本地main已有4条历史提交随此次推送同步。报告见doc/36，发布核验见`results/diagnostics/training_efficiency_20261109/merge_main/completion.json`。未启动训练或修改safe。
