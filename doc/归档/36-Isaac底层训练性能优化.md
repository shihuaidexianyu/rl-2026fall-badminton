# 36 Isaac底层训练性能优化（2026-11-09，CST）

已实现并接入当前训练目录及主仓库。相同16384环境、模型、种子和PPO设置的短测，完整采样加更新吞吐从38121提升到42692环境步/秒，提升12.0%，相同样本的计算时间减少10.7%。32768环境测得56800步/秒，比原16384环境高49.0%；它改变了每轮样本量，尚不能证明到达同一考试成绩也快49%。

本轮按用户授权参考Isaac公开资料深入优化底层。课程、奖励、206/238维观测契约、1ms物理、20子步、10–40ms执行器延迟、碰撞形状及PhysX求解精度保留。没有恢复正式课程队列，也没有提升safe模型。费用按用户提供的8元/小时计算。

## 原因与实测收益

已有真实训练约93%的时间用在采样、7%用在PPO更新；采样包含策略前向、环境仿真及记账。即使完全消除网络更新成本，整体收益也只有约7%，所以首先处理仿真内循环的调度与同步。显存空余不等于网络太小，也不代表加大网络能提高有效吞吐。

旧延迟缓冲在Python里从GPU读取恒定容量、判断首次写入和空状态：5组执行器×3个缓冲×4次标量读取×20个物理子步，每个控制步约1200次标量读取。PD和速度相关限矩还发射大量独立小算子；Actor与Critic重复计算公共观测；足部传感器记录了Pipeline不消费的历史和腾空时间。

最终PPO对照均为StrictHold现场、model491、seed45997、rollout24、5个epoch、32个minibatch、TF32、4个Torch线程、Kit/TBB16和PhysX4；各自独立Isaac进程。每项6次更新，首轮预热，后5轮全部计时。吞吐为总样本/总墙钟，不取每轮速度的算术平均；构建、profiler、考试、录像与模型写盘另计。

|设置|吞吐，环境步/秒|相对原16384|每亿步计算时间|每亿步费用|进程采样峰值显存|
|---|---:|---:|---:|---:|---:|
|原实现，16384环境|38121|基准|43.72分钟|5.83元|11.2 GiB|
|优化，16384环境|42692|+12.0%|39.04分钟|5.21元|11.2 GiB|
|优化，32768环境|56800|+49.0%|29.34分钟|3.91元|18.3 GiB|
|优化，65536环境|无有效结果|初始化失败|不适用|不适用|不适用|

65536环境初始化触发`PxPhysics::createMaterial: limit of 64K materials reached`，没有产生PPO样本。本轮只结束了这个卡在原生初始化中的诊断进程；退出-9和失败日志保留，不把它列为成功。当前配置不能靠继续增加环境数用满96GB显存。

GPU每500ms采样，采样区间含预热和诊断：利用率均值约59.3%→64.2%→78.6%，功耗均值约208→217→250W。nvidia-smi的利用率是内核活跃时间指标，不能等同于峰值浮点算力利用率。构建分别约64.8/64.3/130.9秒；短作业必须将这些成本一起考虑。

同规模每10亿步约少46.8分钟、6.24元计算费；上述费用均不含启动、考试、视频和空闲。达到同一独立验收成绩的总费用仍需后续学习实验核实。数据是同种子的短对照，未做多次重复的统计置信估计。

## 已落地的代码

1. `assets/robots/delay_buffer.py`：用CPU整数保存恒定容量，在reset时登记待填充环境组，数据与延迟索引继续驻留GPU。保留原CircularBuffer历史视图、首次填充、环绕、局部/完整reset、最长lag及空缓冲行为。稳态不再读取GPU标量决定Python分支。
2. `assets/robots/fused_pd.py`和`actuator.py`：使用已安装Warp融合PD与速度限矩；原DelayBuffer决定目标的实际延迟。关闭近似数学和FMA重排，保留NaN/Inf及零/负速度限值语义；使用Torch当前CUDA流，缓存常量/输出共享视图，增益原地修改仍可见。Torch参考后端保留，CPU运行继续走Torch。
3. `pipeline_terms.py`：只在同一次ObservationManager调用内复用Actor观测，退出即清空，reset前bootstrap和reset后观测不能串用。缓存固定归一化尺度，以固定形状where替代四处动态布尔索引。策略输入含义和排列不变，player_cfg契约没有变化。
4. `pipeline_cfg.py`：Pipeline足部传感器关闭未消费的三帧力历史和腾空计时，由Isaac按访问懒更新，读取的仍是最新1ms力。球拍撑地奖励消费的接触历史保留；普通步法环境的足部历史保留。Pipeline系列默认Warp，其他任务沿用其Torch后端。
5. `scripts/rsl_rl/performance.py`与`train.py`：依据容器CPU配额默认Kit/TBB至多16、PhysX至多4线程，支持`--sim_threads`、`--physics_threads`、`--actuator_backend torch|warp`。用户显式`--kit_args`中的对应设置优先；打印实际配置，后端进入env.yaml。20核容器不会再仅按可见180线程选调度规模。
6. `benchmark_training.py`：真实PPO计时与固定模型轨迹对照，记录源文件、物理、存档哈希和GPU采样；baseline显式恢复旧缓冲、Torch力矩、旧观测与旧足部传感器配置。诊断不写训练模型。

单控制步Torch profiler记录：

|调用|原实现|优化|
|---|---:|---:|
|aten::item|1324|81|
|cudaStreamSynchronize|1936|607|
|cudaLaunchKernel|10385|5964|
|cuLaunchKernel|4670|4757|

这些是相应API的调用计数，不能把单项减少比例当作整机提速。最终CPU profiler中PhysX `fetch_results`累计约0.921/1.486秒，仍占大头；此处包含原生计算及等待GPU结果，不代表全是CPU算术。延迟缓冲微基准约12倍只适用于该模块，整机采用上表完整PPO结果。

## 数值与入口验证

底层11项测试覆盖CPU/CUDA缓冲重置与环绕、输入步幅、特殊限值/NaN、非默认CUDA流、持久视图读取新增益、CUDA Graph重放读取更新输入，以及显式线程设置优先与后端覆盖。这里只捕获融合kernel作验证，没有声称PhysX整体进入CUDA Graph。

固定模型的独立进程对照：256环境×600控制步（12秒），双方各152次终止/自动重置。每步比较206维Actor、238维Critic、奖励、done、根状态13、关节位置23、力矩23、双足力6，共511值。全部600×256×511逐位相同，最大绝对误差0；先前512×100对照也一致。16384环境的6次PPO更新中，全部value/surrogate/entropy损失字典也逐项完全相同。这些证据支持当前版本与场景下的等价性，不外推到任意新课程、任意时长或引擎升级。

整合后的离线回归：`integrated_tests.log`记录105项测试、146个子测试通过，含原课程/奖励/考试测试；主仓库可用的底层及课程回归另有30项通过，见`main_integrated_tests.log`。当前训练目录以`train.py`默认后端/线程设置加载model491，512环境运行2次更新、24576环境步，退出0、引擎检查通过、完成hook及独立存档正常。该短跑只验证入口，未覆盖120秒任务窗口，不能视作课程考试。主仓库另做其Pipeline入口短跑，最终结果见同目录`main_integration_smoke_r2.json`及整合报告。

## 使用与整合范围

当前训练现场：`/personal_fast_storage/badminton/worktrees/pipeline-v4-next`。隔离开发与测试树：`/personal_fast_storage/badminton/worktrees/training-perf`。共同执行器、Pipeline优化和训练线程入口也移植到`/personal_fast_storage/badminton/rl-2026fall-badminton`，没有把主仓库尚不存在的Recovery/StrictHold类或新课程实现覆盖过去。

原环境数及PPO批量默认保留。后续正常Pipeline训练自动使用本轮默认优化；要作Torch对照可加`--actuator_backend torch`，此选项只切执行器数学，不等于完整旧版baseline。完整原版对照应使用诊断脚本的baseline模式。

精确重放本轮32768测试需沿用rollout24和32个minibatch，这会将每轮样本从393216加到786432、小批次从12288加到24576。未验证学习效果前，不将其默认为课程训练设置，不按原16384的每轮成本结算，也不能缩短rollout冒充同算法比较。

已有带源哈希签名的正式队列继续保留原签名和结果；未来使用新代码应记录新的revision及成本，不用修改旧签名绕过核验。用户随后明确授权提交到GitHub，本次性能优化发布在独立分支`perf/isaac-training-20261109`。未将短跑权重写为safe。

## 公开依据与版本边界

|官方资料|采用的建议|适用边界|
|---|---|---|
|[Isaac Lab 2.3 Simulation Performance](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/how-to/simulation_performance.html)|无头运行、GPU批量仿真、核对碰撞回退|headless与GPU仿真原本已启用，不能重复计为本轮收益；有效case未见CPU碰撞回退告警|
|[Isaac Sim 5.1 Performance Handbook](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html)|限制Kit/TBB/PhysX线程，减少未用传感器开销|与安装版本对应，按20核容器实测；未改宿主机governor|
|[Omni Physics 107.3 Simulation Performance](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/physics-performance.html)|GPU Tensor API/Fabric、关闭未用scene query、审查碰撞成本|use_fabric=true及scene_query=false原本已启用；不降低碰撞保真度|
|[Isaac Lab 3.0 EA Warp迁移指南](https://isaac-sim.github.io/IsaacLab/v3.0.0-EA/source/concepts/warp_environment_migration.html)|融合、预分配、稳定指针及parity后再捕获|实验版完整Warp环境依赖Newton；本轮仅在现有Warp1.19运行执行器数学，仍用Lab2.3.2/Sim5.1/PhysX|

## GitHub发布验证

用户明确要求优化后提交到GitHub。性能改动在基于`pipeline-v4-next@1e9ea5a`的干净工作树中单独应用，原有未提交课程修改保留在原工作树；不自动合并远端main。发布分支`perf/isaac-training-20261109`包含本轮执行器/传感器/观测/线程优化、回归测试、基准脚本及小型结果摘要`doc/进度/2026-11-09/training_performance.json`。模型、原始轨迹、缓存和大型日志不进入Git。

发布脚本新增`--task`，通过Isaac任务注册表加载环境及PPO配置，默认`BadmintonLab-Pipeline-v4`，不硬导入尚未提交的StrictHold类。历史表格仍来自原StrictHold测量版本，其准确源码保留在本地`validated_source/`；要在具备StrictHold实现的工作树复测，应显式指定`--task BadmintonLab-Pipeline-v4-StrictHold`。

干净发布树83项测试及138个子测试通过；新CLI对已提交的Pipeline-v4完成512环境、两次PPO更新，退出0、源哈希稳定、未见物理引擎错误。该入口短跑不替代上述大规模性能测量或课程验收。

## 可追溯产物

证据根目录：`/personal_fast_storage/badminton/results/diagnostics/training_efficiency_20261109/`。

- `optimization_final/README.md`、`summary.json`：最终数据、费用和限制；`suite.json`保留65536失败。
- 各case的`command.json`、`measurements.json`、`console.log`、`gpu.csv`、profiler：真实命令、源哈希、计时与日志。
- `optimization_final/trajectory_parity.json`：跨reset逐位一致报告；两份trajectory.npy为原始轨迹。
- `optimization_final/validated_source/`：10份优化源码的测量版本，逐文件SHA256与最终测量记录一致；发布默认设置的后续改动另由整合清单记录。
- `source_snapshot/`：20:46复制的优化前source/scripts/tests现场；`preintegration/`保存两个接入目标原件。
- `training_optimization.patch`与`integration_manifest.json`：只含本任务修改的可审阅补丁和接入前后SHA256，不混入原有未提交课程开发。
- `integration_smoke.json`、`main_integration_smoke_r2.json`与`integrated_tests.log`：两个训练入口及回归结果。第一项主仓库短跑误用了新课入口才支持的两个CLI参数，在建环境前退出2，原失败hook和日志保留，按主仓库现有CLI重跑。
- 初轮`optimization/`用于模块拆分，最终比较以`optimization_final/`为准。旧`run_when_idle.py`诊断已被替代，不再排队等待。

## 合入主分支（2026-11-09，CST）

用户明确要求将已验证的优化合入main。此次从`cf791d7`移植13个共同性能文件到现有main，保留主分支已有课程版本；RecoveryEnv专用的一行调用在main没有对应类，因此不引入该类或课程开发分支。优化代码、测试、基准及性能摘要均随本次主分支提交发布。原工作区尚未提交的其他文档/训练记录保留，不纳入性能提交。前文“尚未合并main”描述发布分支时点，由本节接续。
