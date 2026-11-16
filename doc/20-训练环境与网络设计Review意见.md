**训练环境与网络设计 Review 意见**

适用范围更正（2026-11-16）：本文检查的是此前根目录中的 Pipeline/GaitGoal 代码，不适用于后来切换的 `play-train-20261116` 分支。当前分支请读 [21 当前 play-train 分支 Review](21-play-train分支训练环境与网络Review.md)。本文保留为旧版本记录。

审查人：Codex。日期：2026-11-15。本文面向后续接手、特别是 Claude 的独立复核；意见、实测结果和尚待验证的假设分别标注。

检查了当前代码、最近 GaitGoal/GaitTracking 的保存配置、模型权重、TensorBoard，以及最新 GaitGoal 存档的独立仿真评测。此次没有修改项目源码、训练参数或旧结果，没有启动训练、提交或推送。结论主要针对最近实际使用的 `BadmintonLab-GaitGoal-v0`；主 Pipeline 的默认配置与它不同。

当前依赖和仿真运行正常。最新策略在短距离到位任务上已有较好的确定性表现；继续工作的重点应是动作先验、奖励与时间语义、步态验收和导出接口。尚无证据表明扩大 Actor/Critic 能解决这些问题。

本文件记录现有实现的审查意见，不把继续修补旧训练路线作为既定决策。已记录的重写方向见 [19 训练经验与存档清理记录](19-训练经验与存档清理记录.md)，既有完整审计见 [18 目标步法训练完整审计与重建方案](18-目标步法训练完整审计与重建方案.md)。本次新增证据是最新 3225 的独立评测、连续末 20 轮日志复查，以及 Tracking 导出错误复现。

| 编号 | 性质 | Review 意见 | 建议优先级 |
|---|---|---|---|
| R1 | 已复现实现缺陷 | 导出器混淆相同维数、不同语义的观测；自检未覆盖此错误 | 优先修复；直接影响 Tracking 导出的正确性 |
| R2 | 已测现象；成因尚未完全隔离 | AMP 奖励接近零，参考数据少且未完成物理验证 | 继续依赖 AMP 训练前先解决 |
| R3 | 已确认数学事实与奖励结构；是否冲突取决于任务目标 | 长期限折扣强，早到/固定速度/时间进度的偏好未统一 | 下一轮训练设计前明确 |
| R4 | 已确认代码行为；对策略损害仍需对照 | holding 锁存并清除期限，但多处仍使用不同的移动定义 | 修改任务状态时统一处理 |
| R5 | 建模待定项，不能直接定性为普遍实现错误 | 完整单目标回合结束仍 bootstrap，需明确有限任务或持续任务 | 选择折扣与成功标准前明确 |
| R6 | 已测结果与证据覆盖范围 | 到位成功不等于步态自然，训练采样与确定性指标也不同 | 扩大训练分布前补验收 |

环境正常只表示本次依赖、CUDA、小规模仿真与测试通过。本文没有完成大规模吞吐基准、实机验证、官方对战或多随机种子能力验收。


**环境与验证**

| 检查项 | 本次结果 |
|---|---|
| 激活 | 使用 `/personal_fast_storage/badminton/activate.sh` |
| Python | 项目 `.venv`，3.11.18 |
| 核心版本 | Isaac Lab 2.3.2、Isaac Sim 5.1.0.0、RSL-RL 3.1.2、PyTorch 2.7.0+cu128 |
| GPU | NVIDIA GPU，约 96 GiB；计算能力 12.0，PyTorch 包含 sm_120；CUDA 矩阵运算有限值检查通过 |
| 依赖 | `uv pip check`：217 个包兼容 |
| 测试 | `python -m pytest -q`：204 passed、45 subtests passed；另外 unittest 62 项通过，两者有重叠，不相加 |
| 磁盘 | 检查时持久盘约 47 GB 已用、54 GB 可用 |
| 进程 | 检查开始时 GPU 空闲，未发现活动训练进程；保留全部 `train-*` tmux 会话 |
| 存档位置 | 仓库 `logs/rsl_rl` 指向 `/personal_fast_storage/badminton/runs`；仓库根目录没有 `runs/` 子目录 |

仿真评测正常退出。headless 日志有 GLFW/无窗口等警告，未妨碍环境创建、策略推理和完整回合统计。此次小规模评测不能验证 8192/更大规模的 PhysX 容量与吞吐。

**最新策略的实际表现**

存档：[model_3225.pt](/personal_fast_storage/badminton/runs/badmintonlab_gait_goal/2026-11-15_15-20-17_gait_goal_slow12_from2999_20261115/model_3225.pt)。使用保存配置、seed 73、32 个环境、每环境 2 个完整回合，确定性策略均值推理，共 64 个回合，1370 个控制步。目标距离 0.4–1.0 m、各方向随机，期限 12 s、后续保持 1 s。

| 指标 | 本次结果 |
|---|---:|
| 命令成功率 | 100% |
| 严格整回合成功率 | 93.75%（60/64） |
| 摔倒率 | 0% |
| 最终目标误差均值 | 0.0893 m |
| 移动窗口时长均值 | 0.931 s |
| 移动步数加权根水平速度 | 0.550 m/s |
| 接地样本加权脚中心水平速度 | 0.151 m/s |
| 移动采样无脚满足 >3 N 对地支撑阈值 | 23.67% |

这里的脚速度取脚碰撞几何中心，不能直接等同于真实接触点滑速；无支撑采样也不能单独证明整个区间都在腾空。需要结合录像、脚姿态和更细接触数据判断。评测说明该分布内的到位能力较好，不代表步态自然、全场移动、运动中改目标或击球能力通过。

本次评测见 [latest3225_seed73.json](/personal_fast_storage/badminton/results/diagnostics/environment_network_review_20261115/latest3225_seed73.json)、[加权汇总](/personal_fast_storage/badminton/results/diagnostics/environment_network_review_20261115/latest3225_summary.json)，控制台日志见 [check-environment-network-review-20261115.log](/personal_fast_storage/badminton/logs/check-environment-network-review-20261115.log)。

**网络设计判断**

| 网络 | 实际结构 | 参数数 |
|---|---|---:|
| Actor | 206 → 512 → 512 → 256 → 128 → 23，ELU | 535,831 |
| Critic | 238 → 1024 → 512 → 256 → 1，ELU | 901,121 |
| 动作判别器 | 两帧各 34 维拼接：68 → 128 → 128 → 1，ELU | 25,473 |

Actor 输出 23 个关节位置目标偏移的均值，经过动作尺度、10–40 ms 延迟 PD 和限矩执行；训练时另有可学习的每关节高斯标准差。它不是直接输出根位移或参考关节角。模型权重均为有限值。

Actor 有目标相对位置、剩余期限、本体状态，以及当前/前 1 步/前 5 步的关节位置与动作历史。Critic 增加真实任务状态和脚支撑等 32 维信息。这种不对称 Actor/Critic 与历史 MLP 可以作为当前任务的基线。控制频率 50 Hz，历史跨度 100 ms；没有必要仅因执行器有延迟就立即替换为 RNN 或 Transformer。

当前 Goal 使用固定尺度版本 2，关闭经验归一化；主 Pipeline 默认版本 1。比较实验和部署时应按各自保存的配置恢复。Goal 没有参考相位或未来参考输入；GaitTracking 虽然同为 206/238 维，实际观测含参考与未来帧，语义完全不同，权重和输入不能按维数互换。

**R1：GaitTracking 导出会套错缩放，自检未发现，优先修复**

[export.py:251](/personal_fast_storage/badminton/rl-2026fall-badminton/code/export.py:251) 仅依据输入维数为 206/208 就判定为 Pipeline 输入，并在第 269 行包装 Pipeline 仿射缩放。但 [gait_tracking.py:28](/personal_fast_storage/badminton/rl-2026fall-badminton/code/gait_tracking.py:28) 已经构造另一套有自身尺度的 206 维观测。

本次对真实 GaitTracking `model_2999` 在临时目录执行现有导出器：CPU/GPU 自检通过；对同一批 8 个合成 tracking 形状输入，将导出输出与训练网络直接接收这些输入的输出比较，最大动作差 0.87849、平均绝对差 0.21481。此输入用于接口反例，不是物理回放。

自检参考在 [export.py:285](/personal_fast_storage/badminton/rl-2026fall-badminton/code/export.py:285) 也套用了相同的错误缩放，所以只能证明两份计算一致。应根据保存任务的观测函数/接口区分导出语义；对于不能由比赛配置生成参考输入的 Tracking 老师，应明确拒绝按比赛主策略导出。无需增加额外的索引或指纹系统。

该缺陷已在 Tracking 上复现；本文没有发现或证明当前 Goal 导出也发生同一种语义错配。对主策略采用原始物理输入并打包正确尺度本身是合理设计，修复时应保留。

复现数据：[tracking_export_reproduction.json](/personal_fast_storage/badminton/results/diagnostics/environment_network_review_20261115/tracking_export_reproduction.json)。临时导出模型已随临时目录释放，原存档和既有导出没有改动。

**R2：动作先验奖励已基本消失，应先验证数据与判别器**

最新日志连续第 3214–3233 轮均值：专家判别分 +0.999997、策略分 −1.000009、每控制步 AMP 奖励约 4.14×10⁻⁷。gate 非零比例 5.883%，gate 均值 0.04583。按同一 gate 计算，实际先验奖励约为可得上限的 0.0904%，所以现象不能只解释成 gate 全部关闭。

目前专家只有 60 帧、1.18 s、59 个相邻转移；数据 metadata 明确是 `physical_execution_validated=False`。专家数量少、静态特征差异和未验证的动作适配都是需要检查的成因假设，本次没有通过消融证明哪一项占主导。应先验证参考动作在携拍机器人上的闭环可执行性，扩展可信的起步/停步/不同方向数据，并检查静止、倒序、重复帧等反例，再考虑增加先验权重。

[gait_goal_features.py:56](/personal_fast_storage/badminton/rl-2026fall-badminton/code/gait_goal_features.py:56) 的 34 维特征没有根水平速度、足端世界速度或接触。整体匀速水平平移可以保持相同局部特征，因此它不能直接约束这种平移对应的脚地运动。若补足这些量，必须先确保参考数据中的对应量可信；不能直接把拟合根轨迹当真实速度标签。

“奖励接近零”是实测结论，“AMP 对策略完全没有影响”则尚未被证明；还需检查真实策略转移上的奖励分布、方差与任务奖励占比。

AMP 向 PPO 提供标量奖励、没有把判别器梯度直接反传 Actor，是正常机制。本次发现的是奖励缺少有效区分，而不是缺少这种直接反传。证据见 [measurements.json](/personal_fast_storage/badminton/results/diagnostics/environment_network_review_20261115/measurements.json)。

**R3：长期限与奖励的时间偏好没有统一**

最近 Goal 的实际 γ=0.99、λ=0.95、rollout 24 步=0.48 s。50 Hz 下，1/5/12 秒后奖励的折扣分别约 0.605、0.0811、0.002405，折扣半衰期约 1.38 s。Critic 可以跨更新传播价值，不能由此断言长任务绝对学不会，但 12 秒截止结算的相对权重已经很弱。

即使 slow 分支关闭 `early_arrival_weight` 和 `settle_weight`，[rewards.py:144](/personal_fast_storage/badminton/rl-2026fall-badminton/code/rewards.py:144) 仍在首次 ready 后累计保持反馈，另有首次 ready +2、固定 0.3 m/s 的速度参考和按时间进度的偏差惩罚。速度参考不看剩余期限。这些项同时偏好早到、某个固定速度和接近线性时间进度。

这不意味着“尽早到位”一定错误：如果任务就是截止前越快越好，它可以是合理目标；但放宽 deadline 本身并不能表达“走慢且自然”。本次评测的移动速度仍约 0.55 m/s，不能将 0.3 的软奖励参考解释成实际速度上限。

应先明确截止前完成、准时到达和指定速度三者的任务关系，再围绕时域统一奖励与 γ。接近奖励目前为 `6×(Φ_next−Φ_prev)`，不是与 γ 一致的 `γΦ_next−Φ_prev`，不具备潜势塑形保持最优策略的保证。若保留应明确它是任务偏好，并进行反例检查。

**R4：holding 同时承担历史与当前状态，掩盖期限信息**

[rewards.py:81](/personal_fast_storage/badminton/rl-2026fall-badminton/code/rewards.py:81) 在首次 ready 后锁存 holding；随后漂移不会撤回。[observations.py:86](/personal_fast_storage/badminton/rl-2026fall-badminton/code/observations.py:86) 将倒计时清零；Goal 的先验与移动诊断也按 holding 关闭，但部分移动奖励仍按 `~command_scored` 生效。首次到过目标与当前仍在保持被混用。

应区分“曾到位”和“当前稳定保持”，在任务结算前保留必要的真实剩余时间，并统一奖励、先验和统计窗口。现有严格保持指标主要统计结算后的窗口，不能读成从首次 ready 到 deadline 的全过程稳定率。

**R5：单目标回合结束的终止语义需要确定**

[observations.py:148](/personal_fast_storage/badminton/rl-2026fall-badminton/code/observations.py:148) 将目标和保持窗口结束作为 timeout，[env.py:835](/personal_fast_storage/badminton/rl-2026fall-badminton/code/env.py:835) 与 [policy.py:180](/personal_fast_storage/badminton/rl-2026fall-badminton/code/policy.py:180) 对 reset 前末状态做价值 bootstrap。

使用 reset 前末观测本身比使用 reset 后观测正确。但如果 Goal 定义为有限的单目标任务，完整任务结束应以真实终止建模；如果定义为持续控制，则需要明确后续目标的生成与状态演化。当前实现的 bootstrap 数值测试通过，不能代替这项任务定义。应在改 γ 或继续长训前确定，不能机械地对所有 Pipeline 课程一律切换终止类型。

**R6：训练指标、确定性能力和步态质量需要分别验收**

最新日志连续末 20 轮的逐轮命令成功率均值约 72.72%，严格整回合成功率均值约 4.82%；本次均值动作评测则为 100% / 93.75%。前者是第 3214–3233 轮训练采样策略的逐轮均值，后者是第 3225 轮存档的确定性评测；二者既不是同一采样机制，也不是严格相同的一组权重。不能将差距全部归因于噪声，更不能将两者混称为同一实验的成功率。存档平均动作标准差约 0.1956，探索噪声是值得检验的因素，应通过相同存档和分布下的均值/采样对照检查其对到位后保持的影响，报告两类表现；不能用降低探索噪声后的评测成绩替代训练稳定性证明。这里逐轮均值不是按回合数合并的总体成功率。

最新 Goal 只覆盖固定起点和初始朝向附近的单条短距离命令。5 秒与 12 秒先后训练不等于联合多期限覆盖。当前成功率不能推广到全场、运动中换目标、连续起停、不同初始朝向和击球。下一步验收应至少按方向、距离、期限分组，并同时记录整回合成功、摔倒、移动窗口脚地运动与录像；扩展课程应建立在这些证据之上。

建议保留当前网络作为对照：先处理导出语义和任务状态/终止定义，再验证动作数据与 AMP，统一奖励时间目标，最后用短实验检验，满足行为指标后再长训。此次没有因审计而改变这些有任务取舍的设置。


**补充：当前成功标准究竟检查什么**

当前到位稳定条件见 [rewards.py:65](/personal_fast_storage/badminton/rl-2026fall-badminton/code/rewards.py:65)：目标误差 ≤0.2 m、根水平速度 ≤0.25 m/s、根角速度 ≤0.5 rad/s、倾角 ≤15°、至少一只脚对地接触力 >3 N、球拍不撑地，连续满足 0.3 s。它没有要求双脚支撑，也没有检查步态是否接近专家。物理摔倒终止则是根高 <0.45 m 或倾斜超过约45°，与15°的到位标准不同。

64 回合零摔倒表示本次样本中 0/64，不意味着任意初态和命令下摔倒概率为零。严格成功率与命令成功率差异也不应通过放宽保持阈值来消除。

**供 Claude 逐条复核的问题与验证建议**

1. **R1 导出：**独立检查 `pipeline_input = num_obs in PIPELINE_DIMS` 的判定，以及 selfcheck 参考输入是否复用了错误假设。修复后的有效检查应让 Tracking 的原生观测直接送入训练网络与对应导出模型，比较输出；同时验证 Pipeline/Goal 的原始物理观测只缩放一次。若 Tracking 不应支持比赛导出，明确拒绝比错误地产生可用外观的模型更清楚。这里不建议新增配置账本或指纹层。
2. **R2 先验：**检查59个专家pair和策略pair的尺度、静态偏差、时序差异；区分gate关闭与D分数饱和。先用真实策略转移及静止/倒序/重复帧反例检验，不只看分类损失。加入根速度、脚地速度、接触特征之前，先核对数据中这些量的可信度。
3. **R3 奖励与期限：**先明确“截止前越早越好”“只需截止前完成”“准时到达”“指定速度”中的实际目标。对相同起终点、不同完成时间的轨迹，用真实奖励函数比较折扣与未折扣回报。规定状态轨迹的检查可以揭示奖励偏好，但不能当作物理可执行轨迹。选择γ时应结合终止语义，本文没有验证某一个替代γ已经更好。
4. **R4 holding：**检查首次ready、随后漂移、重新到位、deadline前后、结算后保持的完整状态序列。逐步对照actor倒计时、reward门控、AMP gate和统计窗口；将历史标志与当前控制阶段分开后，确认同一状态在各模块含义一致。
5. **R5 终止：**先声明Goal是有限单目标任务，还是持续命令任务。前者检查任务完成时无后续价值；后者检查后续命令与末状态的连续语义。已有reset前末观测bootstrap实现不应因这项讨论被误改成reset后观测。
6. **R6 行为与网络：**以相同存档、方向/距离/期限分层、多seed复测，并分开报告确定性和训练采样策略。核对步态录像、接地脚中心速度与真实接触点运动的差异。若以后比较MLP/RNN/更大网络，应保持奖励、任务分布和训练预算一致，才能判断架构贡献。

建议复核反馈逐项标明“同意／部分同意／不同意”，给出代码或原始数据依据、影响范围和处理优先级；对建模待定项先写清采用的任务定义。当前证据支持的修复与尚待实验验证的方案应分别列出。

**复现入口与原始证据**

评测可使用以下命令；`--metrics` 请填新的输出文件名以保留本次结果。该命令仅回放推理，不进行PPO更新：

```bash
source /personal_fast_storage/badminton/activate.sh
python code/play.py \
  --task BadmintonLab-GaitGoal-v0 \
  --checkpoint /personal_fast_storage/badminton/runs/badmintonlab_gait_goal/2026-11-15_15-20-17_gait_goal_slow12_from2999_20261115/model_3225.pt \
  --num_envs 32 --episodes 2 --max_steps 1600 --seed 73 --headless \
  --metrics /tmp/claude_review_latest3225_seed73.json
```

| 证据 | 用途 |
|---|---|
| [实际 env.yaml](/personal_fast_storage/badminton/runs/badmintonlab_gait_goal/2026-11-15_15-20-17_gait_goal_slow12_from2999_20261115/params/env.yaml) | 12秒期限、速度参考、奖励权重、物理与数据路径 |
| [实际 agent.yaml](/personal_fast_storage/badminton/runs/badmintonlab_gait_goal/2026-11-15_15-20-17_gait_goal_slow12_from2999_20261115/params/agent.yaml) | 网络、γ/λ、rollout、PPO与先验参数 |
| [原始逐回合评测](/personal_fast_storage/badminton/results/diagnostics/environment_network_review_20261115/latest3225_seed73.json) | 64个完整回合记录与成功/摔倒统计 |
| [评测加权汇总](/personal_fast_storage/badminton/results/diagnostics/environment_network_review_20261115/latest3225_summary.json) | 步数加权根速度、接地样本加权脚速度及支撑比例 |
| [日志与环境测量](/personal_fast_storage/badminton/results/diagnostics/environment_network_review_20261115/measurements.json) | 明确记录连续3214–3233轮及末20轮均值；参考metadata、折扣与测试结果 |
| [导出错误复现](/personal_fast_storage/badminton/results/diagnostics/environment_network_review_20261115/tracking_export_reproduction.json) | 真实Tracking存档、自检通过、同输入输出偏差；输入为合成夹具 |
| [最新训练目录](/personal_fast_storage/badminton/runs/badmintonlab_gait_goal/2026-11-15_15-20-17_gait_goal_slow12_from2999_20261115) | TensorBoard事件和保留的3175、3225存档；日志末轮为3233，与最后存档轮数不同 |

检查训练日志时应读取全部标量后取连续末20轮。TensorBoard `EventAccumulator` 若给标量设置有限采样容量，会保留抽样点；其末20个保留点未必是连续末20轮。本次最终 `measurements.json` 使用 `size_guidance={"scalars": 0}` 读取后计算，并记录了范围3214–3233。

本次文档整理没有重新训练、改变源码或参数，也没有删除旧日志、存档和失败记录。以上测试与仿真结果来自前一轮实际审查；文档整理只检查文字、路径及数据引用，不将其表述成再次运行过训练或评测。
