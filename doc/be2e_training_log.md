# Booster T1 羽毛球强化学习（`be2e` 分支）全流程训练日志与核心 Insights

> **分支**：`be2e`（基于 `doc/plan_ac.md` 的 Clean-Sheet 单脉络渐进式端到端训练管线）  
> **硬件环境**：NVIDIA 98 GB 显存 / 600 W GPU + Intel Xeon Platinum 8558P（180 逻辑核，容器配额 20 核）  
> **物理与部署对齐目标**：50 Hz 控制频率（20 ms 控制步）、官方 `eval-play` 1 ms 物理步长（`dt = 0.001 s, decimation = 20`）、固定 216 维 Actor / 240 维 Critic 物理标度观测（零 `EmpiricalNormalization`）、统一 `0.5 rad` 物理动作映射。

---

## 目录
1. [Stage 0：GPU-CPU 同步消除与 1 ms 官方物理对齐](#1-stage-0gpu-cpu-同步消除与-1-ms-官方物理对齐)
2. [Phase 1（Stage 1 全向敏捷移动与抗挥拍反冲底盘）](#2-phase-1stage-1-全向敏捷移动与抗挥拍反冲底盘)
   - [2.1 早期步态死锁（iter 699 `feet_air_time = 0`）与四维根因拆解](#21-早期步态死锁iter-699-feet_air_time--0与四维根因拆解)
   - [2.2 `5 ms × 4` 高吞吐预训练与 L0 → L1 → L2 自动课程通关](#22-5-ms--4-高吞吐预训练与-l0--l1--l2-自动课程通关)
   - [2.3 `5 ms → 1 ms` Sim2Sim 步长鸿沟与 200 轮官方 1 ms 精修（`model_3200.pt`）](#23-5-ms--1-ms-sim2sim-步长鸿沟与-200-轮官方-1-ms-精修model_3200pt)
   - [2.4 速度冲刺平台期与 Booster T1 4 Hz 过阻尼 PD 物理带宽极限分析](#24-速度冲刺平台期与-booster-t1-4-hz-过阻尼-pd-物理带宽极限分析)
3. [Phase 2（Stage 2A–2B 真实物理击球、官方下落发球与连续多拍）](#3-phase-2stage-2a2b-真实物理击球官方下落发球与连续多拍)
   - [3.1 跨阶段迁移首轮崩溃（65.2% 跌倒 & Critic 卡死 & KL 爆炸）与三项机制修复](#31-跨阶段迁移首轮崩溃652-跌倒--critic-卡死--kl-爆炸与三项机制修复)
   - [3.2 第一轮训练吞吐优化（66.5 s/iter → 13.7 s/iter：Newton 向量化 + RK4 缓存 + 2 ms 防隧穿验证）](#32-第一轮训练吞吐优化665-siter--137-siternewton-向量化--rk4-缓存--2-ms-防隧穿验证)
   - [3.3 Stage 2A 有效触球率爬坡过慢（~1%）与“跨 Rollout 信用断链”根因突破](#33-stage-2a-有效触球率爬坡过慢1与跨-rollout-信用断链根因突破)
   - [3.4 Stage 2A → 2B 自动课程晋级（iter 1091：触球 98%、发球 97.8%、接球 70.1%）](#34-stage-2a--2b-自动课程晋级iter-1091触球-98发球-978接球-701)
   - [3.5 视频抽帧抓出 Isaac Lab 2.3.2 `permanent_wrench_composer(is_global=True)` 旋转反重力引擎 Bug](#35-视频抽帧抓出-isaac-lab-232-permanent_wrench_composeris_globaltrue-旋转反重力引擎-bug)
   - [3.6 第二轮极致算力榨取：Triton 单核 RK4 融合（2,124× 提速）+ 零同步 + 大并行（21k → 99.3k steps/s）](#36-第二轮极致算力榨取triton-单核-rk4-融合2124-提速-零同步--大并行21k--993k-stepss)
   - [3.7 全局一刀切课程 vs Per-Env 自适应难度课程（0.45 m → 2.80 m 丝滑扩距）](#37-全局一刀切课程-vs-per-env-自适应难度课程045-m--280-m-丝滑扩距)
   - [3.8 Isaac Lab / PhysX 5 超大并行环境的材质上限（65,535）与底层缓冲区解锁备忘](#38-isaac-lab--physx-5-超大并行环境的材质上限65535与底层缓冲区解锁备忘)
4. [关键里程碑 Checkpoint 与演示视频汇总](#4-关键里程碑-checkpoint-与演示视频汇总)

---

## 1. Stage 0：GPU-CPU 同步消除与 1 ms 官方物理对齐

### 遇到了什么
- 早期直接环境在每个 1 ms 物理子步和重置循环中存在大量 `.any()`、`.item()`、CPU 端 `grounded_root_height` 前向运动学计算、以及逐环境循环设置延迟缓冲，导致 8,192 环境在 1 ms 步长下大量时间耗在 CPU-GPU 往返同步上。
- `eval-play` 官方双打/单打评测环境使用 `dt = 0.001 s, decimation = 20`、二次空气阻力 `k = 0.00110, m = 0.00519 kg`、1 ms 接触传感器边沿检测二次击球与 `1.15 m` 发球超高违例。

### 做了什么
1. **全设备化足底着地高度计算**：在 `badmintonlab_game/skill/kinematics.py` 中实现 `grounded_root_height_fast`，将足底包围盒 4 角点 FK 链矩阵常驻 GPU，重置时零 CPU 往返。
2. **自定义 `Be2eContactSensor`**（`tasks/direct/t1_be2e/contact_sensor.py`）：当 `update_period == 0.0` 且所有环境同步采样时，跳过 CUDA 索引发现直接全量更新历史接触力矩阵。
3. **固定物理标度 216/240 维观测与统一 `0.5 rad` 动作契约**（`be2e/obs_layout.py`、`be2e/action_contract.py`、`be2e/network.py`）：
   - 彻底废除 `EmpiricalNormalization`（改用固定物理常数缩放 + `LayerNorm` MLP），从根源上杜绝跨阶段迁移时因观测均值/方差漂移导致的策略崩溃；
   - 训练策略统一输出 `0.5 rad/unit` 物理弧度增量（解决官方 `T1_ACTION_SCALE` 在踝关节 `1.77 rad` 放大失真），送入执行器和导出 TorchScript 时精确换算回官方 `a_sent`。
4. **零 TensorBoard 依赖的中文曲线仪表盘**（`scripts/be2e/plot_curve.py`）：支持终端 Unicode 盲文高清曲线（`--watch 10`）、PNG 与离线 HTML 导出，自动识别当前所处阶段/课程等级并绘制金色虚线升级门槛。

### 核心 Insight
- **Insight 1（禁止 EmpiricalNormalization 跨阶段迁移）**：在多阶段强化学习（先学走、再学打球、再做自我博弈）中，新阶段才激活的观测维（如来球位置/速度）在第一阶段恒为 `0`，运行期归一化器会把方差压到 `1e-8`，一进第二阶段立刻产生百倍数值爆炸。**固定物理标度 + LayerNorm** 是单脉络跨阶段迁移最稳的架构组合。

---

## 2. Phase 1（Stage 1 全向敏捷移动与抗挥拍反冲底盘）

### 2.1 早期步态死锁（iter 699 `feet_air_time = 0`）与四维根因拆解

#### 遇到了什么
- 第一版 Stage 1 训练跑到 **iter 699** 时，机器人依然双脚焊死在原地轻微晃躯干，`Episode_Reward/feet_air_time = 0.0000`，无法涌现双足迈步。

#### 定位与做了什么（提交 `ac74aef`）
逐项排查代码与奖励数值后，定位到 **4 个叠加在一起的死锁机制**：
1. **`stepped_gate` 先有鸡还是先有蛋死锁**：旧逻辑要求机器人水平净位移 `net_travel > 0.15 m` 才给抬脚腾空奖励 `feet_air_time`；但机器人还没学会抬脚时根本走不出 `0.15 m`，导致首次探索抬脚得分为 `0`。
   - **修复**：改为 `air_time_floor = 0.40` 保底门控（原地初次抬脚立即可拿 40% 腾空分，向前走起来后平滑升到 100%），打破死锁。
2. **负存活基线 + `-10.0` 重摔惩罚诱导“原地装死”**：`subtract_zero_baseline = True` 加上 `stall_penalty = -0.4` 使每步存活得分为负，而一旦尝试迈步摔倒立刻扣 `-10.0`，价值函数算出来“站着不动挨小罚”比“迈步冒摔倒风险”更划算。
   - **修复**：对齐 `main` 分支验证过的 `p1a1_step` 动力学，设 `subtract_zero_baseline = False, stall_penalty = 0.0` 提供正存活基线，并用**有符号前向速度线性投影项** `w_lin * clip((v_h · u_ref) / |v_ref|, -1, 1)` 在 `v = 0` 处提供陡峭的前进梯度（且原地前后晃动积分为 `0`，无法刷分）；L0 冷启动摔倒惩罚放缓为 `-2.5`。
3. **物理探索噪声 `init_std` 小了 4 倍**：在统一 `0.5 rad` 动作契约下，旧 `init_std = 0.26` 折算成物理角度仅 `0.13 rad (7.4°)`，而 Booster T1 克服地面静摩擦抬腿至少需要 `0.25–0.45 rad` 的髋膝探索包络。
   - **修复**：在 `action_contract.py` 中按关节组设置物理探索包络：髋/膝/腰 `init_std = 0.55 (0.275 rad)`、踝/臂 `0.35`、头 `0.12`，并将 `entropy_coef` 从 `0.001` 提至 `0.003`。
4. **L0 冷启动任务混入原地站立单**：L0 改为 100% 前向扇区（`±45°`，`1.2–3.5 m`）行走指令，学会迈步升入 L1 后再放开全向移动与急停。

#### 核心 Insight
- **Insight 2（双足冷启动铁律）**：双足机器人从零学走路必须同时满足三件事——**① 初次抬脚必须有即时无条件正反馈**（不能被位移门槛卡死）、**② `v = 0` 处的存活基线必须为正且前向一阶梯度不能为零**（高斯核在远端梯度太扁，必须配线性有符号投影）、**③ 关节空间探索标准差必须换算成真实物理弧度（髋膝 ≥ 0.25 rad）核验**。

---

### 2.2 `5 ms × 4` 高吞吐预训练与 L0 → L1 → L2 自动课程通关

#### 做了什么
- 新增 `T1-Be2e-LocoFast-v0`（`dt = 0.005 s, decimation = 4`，200 Hz 物理 + `4 pos / 1 vel / self_collisions=False` 标准人形预训练求解器），将单轮耗时压到 **`2.3–2.6 s/iter`**。
- 训练曲线（`2026-11-20_21-04-20_s1_fast`）：
  - **iter 100**：打破步态死锁，`feet_air_time` 快速攀升；
  - **iter 298**：自动晋级 **L0 → L1**（`track = 0.504 ≥ 0.50, fall = 0.008 ≤ 0.12`），开启全向移动 + `10–40 ms` 随机执行器延迟 + 50% 上肢虚拟挥拍反冲力矩；
  - **iter ~1990**：自动晋级 **L1 → L2**（`ready = 0.500 ≥ 0.50, fall = 0.005 ≤ 0.06`），开启最高速度上限与 `-8.0` 严苛防摔；
  - **iter 2999**（耗时 2 小时 11 分）：保存 `model_2999.pt`。

---

### 2.3 `5 ms → 1 ms` Sim2Sim 步长鸿沟与 200 轮官方 1 ms 精修（`model_3200.pt`）

#### 遇到了什么
- 把 `5 ms × 4` 预训练好的 `model_2999.pt` 直接零样本拿到官方 `1 ms × 20 + 8/4/self_collisions=True` 的冻结 S1b 考场测试，跌倒率从训练时的 `0.5%` 暴涨到 **`16.7%`**（切换初期在新环境中甚至高达 `63.7%`）；录制的 6 组极限步法视频中有 5 组因双腿轻微擦碰或足底接触刚度差异摔倒。

#### 做了什么
- 从 `model_2999.pt` 启动官方 `1 ms × 20` 物理环境 `T1-Be2e-Loco-v0` 精修（`entropy_coef = 0.0005` 收敛策略噪声）。
- 仅用 **~88 轮** 跌倒率就从 `63.7%` 崩塌式降到 **`1.0%`**；在 iter 3200 保存最终底盘里程碑 **`logs/rsl_rl/t1_be2e/2026-11-20_23-51-05_s1_polish/model_3200.pt`**。
- **官方冻结 S1b 权威评测结果**：
  - 标准 S1b（`s1b_model_3200.json`，496 条指令）：平均移动速度 **`0.541 m/s`**（比 `main` 分支历史最快 `0.468 m/s` 快 **+16%**）、到位率 **`76.61%`**（门槛 ≥70%）、截止稳定率 **`79.90%`**（门槛 ≥70%）、跌倒率 **`0.20%`**（496 次仅 1 次，门槛 ≤1.5%）、球拍触地率 **`0.00%`**。
  - 开启上肢虚拟挥拍反冲 S1b（`--recoil`，505 条指令）：移动速度 **`0.533 m/s`**、到位率 **`76.63%`**、稳定率 **`74.56%`**、跌倒率 **`0.20%`**、球拍触地 **`0.00%`**。
  - 录制 6 组步法展示视频 `outputs/videos/be2e_s1_polish3200_1ms.mp4`：**6/6 全程零跌倒**，峰值速度 `1.44–1.69 m/s`，急停误差 `2.3–8.3 cm`。

#### 核心 Insight
- **Insight 3（快步长预训练 + 1 ms 官方精修范式）**：`5 ms × 4` 预训练能省下 80% 的探索时间，但足底碰撞脉冲宽度和自碰撞在 `5 ms` 与 `1 ms` 之间存在不可忽略的 Sim2Sim gap。**“粗步长快训 + 150～200 轮 1 ms 官方物理低熵精修”** 兼具 5 倍速度与 100% 官方评测对齐。

---

### 2.4 速度冲刺平台期与 Booster T1 4 Hz 过阻尼 PD 物理带宽极限分析

#### 遇到了什么
- 尝试进一步拉高奖励推更高移动速度时，发现平均旅行速度在 `~0.55 m/s`（瞬时峰值 `1.6–1.7 m/s`）附近进入平台期，继续强推速度会导致急停来不及刹住或跌倒率抬头。

#### 物理根因分析与决策
- 检查官方不可修改的机器人资产定义 `booster.py`：Booster T1（身高 1.18 m，腿长仅 0.55 m）底层采用的是 **`natural_freq = 4.0 Hz (25 rad/s), damping_ratio = 1.5` 的软过阻尼 PD 控制器**（髋膝 `Kp ≈ 33–40 N·m/rad`，踝 `Kp ≈ 12.5 N·m/rad`），且叠加了 `10–40 ms` 随机通信延迟。
- 4 Hz 过阻尼执行器的闭环响应时间常数约 `~100 ms`，决定了腿部摆动频率和急停减速度的硬物理天花板；在要求 **0.20 m 半径内 0.30 s 完全刹停稳住且跌倒率 ≤ 0.2%** 的严苛约束下，峰值 `1.5–1.7 m/s`、S1b 全程均速 `0.541 m/s` 已逼近该 PD 刚度下的物理极限。
- **决策**：果断停止 Phase 1，封存 `model_3200.pt` 作为超稳健底盘，全面转入 Phase 2 击球训练。

---

## 3. Phase 2（Stage 2A–2B 真实物理击球、官方下落发球与连续多拍）

### 3.1 跨阶段迁移首轮崩溃（65.2% 跌倒 & Critic 卡死 & KL 爆炸）与三项机制修复

#### 遇到了什么
从 Stage 1 的 `model_3200.pt` 迁移到 Stage 2A 时，初期遇到了三个典型的跨阶段迁移顽疾：
1. **首轮接球跌倒率高达 `65.2%`**：虽然在行走任务中跌倒率是 `0.2%`，但球一飞过来机器人就失去平衡摔倒。
2. **新 Critic 的 `Explained Variance (EV)` 卡在 `0.057` 无法达到 `0.85` 解冻线**，一旦强制解冻 Actor，首轮 `KL` 直接炸到 `0.45`，把走路本领冲垮。
3. **20% 防遗忘行走任务（`HIT_LOCO`）回报方差淹没了 80% 击球梯度**。

#### 定位与做了什么（提交 `ac74aef`）
1. **`--zero_stage2_obs_weights` 零初始化新激活观测列**（`scripts/be2e/train.py`、`be2e/obs_layout.py`）：
   - **根因**：216 维 Actor 观测中有 **29 列**（`STAGE2_NEW_ACTOR_FIELDS`：来球位置/速度、3 高度 RK4 弹道预览、目标落点、弧度、`ball_incoming`、`is_serve`）在 Stage 1 恒为 `0`。因此 Actor 第一层 `Linear(216, 512)` 对应这 29 列的权重在 Stage 1 从未受过梯度约束，保持着随机 Kaiming 初始噪声！一进 Stage 2 这 29 列突然变成非零值，随机权重直接向双腿输出巨大噪声力矩。
   - **修复**：加载 Stage 1 Actor 权重后，将 `actor[0].weight[:, STAGE2_NEW_ACTOR_FIELDS]` 精确置零。**效果：Stage 2 首轮接球跌倒率从 `65.2%` 当场降为 `0.00%`！**
2. **冻结期关闭 Critic Value Clipping + 热身期紧急 KL 回退**（`be2e/ppo.py`）：
   - **根因**：`use_clipped_value_loss = True` 将新 Critic 每轮的价值更新死死限制在 `target_value ± 0.2` 以内，面对 `20–40` 的真实回合总回报需要上百轮才能爬到位；同时 `in_warmup` 期间禁用了自适应学习率下调。
   - **修复**：在 Actor 冻结热身期（`not actor_active`）关闭 Critic value clipping，用无截断 MSE 让新 Critic 自由拟合新阶段回报尺度；并在 Actor 线性升温期保留 `kl > 2 * desired_kl` 时的紧急 LR 回退。**效果：新 Critic 仅需 4～5 轮 `EV` 就从 `-0.5` 飙升到 `0.92+` 并平稳解冻 Actor！**
3. **跨任务回报尺度 1:1 对齐**（`be2e_env_cfg.py`）：将 Stage 2 中 20% `HIT_LOCO` 的行走奖励权重缩放 `0.25×`，使防遗忘行走单局总分（`~18–22`）与一次合法回球总分严格处在同量级，防止全局 Advantage 归一化时行走方差淹没击球信号。

#### 核心 Insight
- **Insight 4（预留全维观测接口的零初始化法则）**：凡是在早期阶段恒为 0、后期阶段才激活的神经网络输入列，**在阶段切换时必须将其第一层输入权重显式清零**。这样策略在新阶段第 0 步的行为与上一阶段 100% 等价，随后再沿真实任务梯度平滑长出对新观测的响应。
- **Insight 5（新 Critic 热身严禁开 Value Clipping）**：PPO 的 Value Clipping 是为了防止已收敛的 Critic 在策略微调时剧烈抖动；对于刚重置的全新 Critic，开 Value Clipping 等于把学习步幅锁死在 `±0.2`，必须等 Actor 解冻后再开启。

---

### 3.2 第一轮训练吞吐优化（66.5 s/iter → 13.7 s/iter：Newton 向量化 + RK4 缓存 + 2 ms 防隧穿验证）

#### 遇到了什么
- 初版 Stage 2A（16,384 环境，`1 ms × 20`）每轮耗时高达 **`66.5 s/iter`**（仅 `~5,900 steps/s`），训练进度极慢。

#### 定位与做了什么（提交 `ac74aef`、`8a4f4f9`、`2d28280`）
1. **发球机 `solve_launch` 4× 堆叠雅可比批处理**（`be2e/ball_feeder.py`）：将原本每次迭代串行跑 4 次 `flight_position(dt=0.01)` 合并为单次 `(4*N, 3)` 批处理，并将积分步长设为 `dt = 0.04 s, iters = 4`（残差仍仅 `0.01 mm`，发球机提速 25 倍）。
2. **自由飞行 RK4 弹道预览缓存 + 惰性四元数转旋转矩阵**（`be2e_hit_env.py`）：
   - 羽毛球在空中无接触自由飞行时，弹道预测无需每步重算，只需在发球、触球后 40 ms 内、穿过 1.40/1.05/0.75 m 高度层或每 0.20 s 刷新一次，其余步直接将倒计时 `t14/t105/t075/t_land` 减去 `step_dt`；
   - 子步记录只存四元数 `racket_quat`，仅在触发 `contact_new` 的环境上才调用 `matrix_from_quat`。
3. **`2 ms × 10`（500 Hz）防穿模实测验证与 `T1-Be2e-Hit2AFast/2BFast-v0`**：
   - 由于 PhysX GPU 不支持 CCD（连续碰撞检测），专门编写了正入射高速碰撞基准测试，对比 `1 ms × 20`、`2 ms × 10`、`2.5 ms × 8` 在 `6–18 m/s` 球速下的检出率：
   - **实测结论**：`2.5 ms × 8` 在 `12–18 m/s` 会漏检 21% 的碰撞（发生隧穿），而 **`2 ms × 10`（500 Hz）在 `6–18 m/s` 全速域与 `1 ms × 20` 检出率 100.0% 完全一致**！
   - 据此建立 `2 ms × 10` 快速预训练任务，将 16,384 环境单轮耗时从 `66.5 s` 压到 **`12.8–14.5 s/iter`**。

---

### 3.3 Stage 2A 有效触球率爬坡过慢（~1%）与“跨 Rollout 信用断链”根因突破

#### 遇到了什么
- 在 `be2e_s2a_fast` 跑到 **iter 57～88**（约 20 分钟）时，虽然跌倒率保持 `0.0%–0.1%`，但有效触球率 `Hit/contact_rate` 一直在 **`0.5%～1.9%`** 徘徊，`Episode_Reward/interval_approach` 从 `0.101` 缓慢爬到 `0.187`（折算拍球最小距离从 `0.93 m` 缩到 `0.63 m`，每轮仅缩短 `4 mm`）。

#### 定位与做了什么（提交 `f8b106a`）
深入剖析时间线与 GAE 信用分配，发现了 **3 个决定性的强化学习信号瓶颈**：
1. **核心瓶颈：`interval_approach` 事后延迟结算导致跨 Rollout 梯度断链**：
   - 原逻辑在球飞过机器人后、继续下落 **10～15 步（0.2–0.3 s）撞击地面触发 `miss_event` 时**，才一次性结算整球的 `interval_approach`（基于历史最小拍球距 `min_racket_ball_dist`）。
   - 但 PPO 每次 Rollout 只有 `24` 步，且 Critic 的 240 维观测中**并不包含历史状态 `min_racket_ball_dist`**！
   - 结果：约 **50% 的挥拍动作**在“拍面最接近球的时刻 $t_{\text{closest}}$”和“球落地发钱时刻 $t_{\text{miss}}$”之间被 24 步 Rollout 边界截断——截断处的 bootstrap 价值 $V(s_{24})$ 根本不知道刚才拍子有没有靠近过球，**挥拍动作的 Advantage 梯度直接归零**！剩下未跨边界的 50% 经过 12 步 $(\gamma \lambda)^{12} = (0.99 \times 0.95)^{12} \approx 0.47$ 衰减也丢了一半信噪比。
   - **根治方案（单调望远镜级数即时发放 `interval_approach_progress` + 2 ms 子步精确最近距）**：
     - 在 `be2e/rewards.py` 与 `be2e_hit_env.py` 中，用每步已记录的 10 个 2 ms 子步轨迹直接求连续时间拍球最小距离 `step_min_rb_dist`（消除 20 ms 步末采样漏检）；
     - 每球维护单调历史最大核值 `best_approach_kern`（初值 `0`），每步只要创造了更近距离（或触球记 `1.0`），**当步 0 延迟立刻发放增量** $w \cdot \max(0, k(d_t) - k_{\text{best}})$；
     - **数学性质**：整球累加和 $\sum_t \Delta k_t \equiv k(\min_t d_t)$ 与原版一次性事件奖**严格相等**（往回引拍增量为 0 绝不罚分，来回晃拍增量为 0 绝不能刷分），但**挥拍靠近球的那一帧 0 步延迟拿到 100% 信用**！同时将发球窗口上限卡在 `1.45 m` 防止诱导发球超高，权重 `6.0 → 8.0`。
2. **2A 破冰期叠加可退火触球奖 `contact_bridge_2a = 2.5`**：
   - 原 `contact_sweet = 1.0` 相对于接近奖偏小；在 2A 叠加 `2.5 * bridge_scale`（破冰期合法触球立拿 `+3.5`，升入 2B 后随 `bridge_scale` 自动线性退火归零），大幅拉开“真撞到球”与“只伸拍不碰球”的回报差距。
3. **`--boost_arm_std 0.50` 仅唤醒右肩与腰部探索（保护双腿底盘）**：
   - 检查 `model_3200.pt` 各关节 `std` 发现：Stage 1 走路把 `Right_Shoulder_Pitch` 压到了 `0.279 (±8°)`、`Waist` 压到了 `0.144 (±4.1°)`，而默认站姿球拍甜区垂在 `z = 0.26 m`（比来球低 **79 cm**）。
   - 在 `train.py` 中新增 `--boost_arm_std 0.50`，迁移时仅把 `Right_Shoulder_*`、`Right_Elbow_*`、`Waist` 的初始 `std` 抬回 `0.50 (±14.3°)`，12 个腿部关节保持 Stage 1 稳健噪声不变。

#### 效果验证（立竿见影的火箭式起飞）
重开 `s2a_fast16k_v2` 后：
- **iter 100**：触球率 `7.9%`；
- **iter 300**：触球率 `32.9%`，发球合法率 `14.3%`；
- **iter 500**：触球率 `81.8%`，发球合法率 `76.9%`；
- **iter 600**：触球率 `89.3%`，**官方发球合法率 `94.8%`**（率先突破 92% 门槛！）；
- **iter 739**：**有效触球率飙至 `98.0%`**，甜区率 `57.3%`，接球合法率 `46.0%`，击球跌倒率仅 `1.2%`！

#### 核心 Insight
- **Insight 6（短 Rollout PPO 的非马尔可夫事件奖陷阱与望远镜级数解法）**：在 `num_steps_per_env = 24` 的高速并行 PPO 中，任何依赖“历史极值”（如 $\min_{t} d_t$）且延迟到回合末/球落地才结算的一次性奖励，只要该历史极值不在 Critic 观测里，跨 Rollout 边界就会发生 **100% 信用截断**。将其改写为**单调历史最优增量 $\max(0, \Phi(s_t) - \Phi_{\text{best}})$**，既保留了“零引拍惩罚 + 零震荡刷分 + 总分严格守恒”的全部优点，又把信用分配延迟从 15 步降为 **0 步**。

---

### 3.4 Stage 2A → 2B 自动课程晋级（iter 1091：触球 98%、发球 97.8%、接球 70.1%）

#### 发生了什么
- 在 **iter 1091 → 1092**（累计训练 `4h 47m`），策略全面跨过 Stage 2A 四项硬门槛，触发自动晋级：
  > `[be2e_hit] Auto-promoted 2A -> 2B! (return=0.701, serve=0.978, high_fault=0.0038, fall=0.003)`
- 进入 2B 后难度一次性切换为：来球高度 `0.55–1.65 m`、30% 跑动中突袭来球、32% 2～4 拍连续多拍、全场目标落点 + 弧度控球 `arc_match`、跌倒惩罚翻倍（`-3 → -6`）、2A 破冰桥在 300 轮内线性退火归零。
- 切换瞬间跌倒率短暂跳到 `10.8%`（iter 1100），随后 **140 轮内迅速压回 `1.15%`**，触球率回升到 `93.8%`，发球合法率 `98.2%`，连续多拍合法拍数涨至 `1.16` 拍，并在 iter 1300 保存 `model_1300.pt`。

---

### 3.5 视频抽帧抓出 Isaac Lab 2.3.2 `permanent_wrench_composer(is_global=True)` 旋转反重力引擎 Bug

#### 遇到了什么（极其关键的排雷！）
- 编写 `scripts/be2e/record_hit.py` 对 `model_1200.pt` 录制 6 组展示视频并抽帧目视检查时，发现一个诡异现象：虽然机器人 6/6 全部精准挥拍击中了球且 0 跌倒，但球被击出后在画面里竟然**越飞越高、越飞越快（飞到 13.3 米高、53.75 米远）**！
- 单步打印球体状态（`task-1184`）抓到了铁证：
  - `s = 30`（刚触球）：`pos = [-2.43, 0.01, 0.85]`, `vel = [10.5, 1.1, 8.2]`, `quat = [0.98, -0.02, 0.21, 0.0]`
  - `s = 35`（球旋转 120°）：`vel` 的竖直分量 `vz` **不但没被重力和阻力减速，反而从 `8.2` 加速到了 `9.3 m/s`**！
  - `s = 40`（球翻转）：**`vx` 从 `7.2` 加速到 `8.8 m/s`，`vz` 从 `9.3` 加速到 `13.0 m/s`**！

#### 根因定位（Isaac Lab 2.3.2 源码级 Bug）
追查 Isaac Lab 源码 `isaaclab/utils/wrench_composer.py` 第 292–297 行与 `rigid_object.py` 第 162–166 行：
```python
# wrench_composer.py:292
if not self._link_poses_updated:
    self._link_positions = wp.from_torch(self._get_link_position_fn().clone(), dtype=wp.vec3f)
    self._link_quaternions = wp.from_torch(
        convert_quat(self._get_link_quaternion_fn().clone(), to="xyzw"), dtype=wp.quatf
    )
    self._link_poses_updated = True
```
- `permanent_wrench_composer` 在第 0 步首次调用时把球体初始四元数 `(1, 0, 0, 0)` 缓存进 `self._link_quaternions` 并置 `_link_poses_updated = True`，**此后在每个物理步中永不重置该标志位**！
- 当传入 `is_global = True` 时，Warp 内核用**第 0 步过期的静止四元数**把世界系重力和空气阻力“转”进局部系（实际等于没转），然后 `rigid_object.py` 以 `is_global = False`（局部体坐标系）施加给 PhysX！
- **后果**：球在被击中前不旋转（`quat == (1,0,0,0)`），阻力完全正常；**一旦球拍擦击使球体高速旋转翻面（180°），施加在局部系的重力 `-mg` 和阻力 `-k|v|v` 在世界系里直接反转成了 `+mg` 反重力和 `+k|v|v` 火箭推力**！
- 这也解释了为什么官方评测环境 `dual_agent_env.py`（第 129–132 行）专门手动在 PyTorch 里算 `force_b = quat_apply_inverse(root_quat_w, force)` 再以 `is_global = False` 传入！

#### 修复与惊人实测效果
1. 在 `be2e_hit_env.py` 的 `_apply_shuttle_forces` 和 `be2e_env.py` 的 `_apply_disturbances` 中，全面改为手动 `quat_apply_inverse` 转体坐标系 + `is_global = False`，与官方 `eval-play` 100% 物理一致。
2. **零额外训练直接重测现有 `model_1200.pt` / `model_1300.pt`**：
   - 因为我们的 40 ms RK4 弹道结算奖励（`out_progress`, `land_acc`, `arc_match`）一直按真实空气阻力公式计算，策略其实早就学会了正确的出球速度，只是被引擎的旋转反重力 Bug 毁掉了旋转球的实际落点！
   - 修复这一行后，**`model_1200.pt` 确定性评测直接跳到：官方发球合法进界率 `100.0%`（跌倒 `0.0%`），中场接球触球 `100.0%`、过网 `97.1%`、合法进界 `73.5%`（跌倒 `0.0%`）**！
   - 重新录制的 `outputs/videos/be2e_s2b_iter1300_2ms_fixed.mp4` 中，第 6 组**连续 3 拍多拍回合 3/3 拍 100% 全部合法落入对方界内且全程零跌倒**！

#### 核心 Insight
- **Insight 7（必看视频抽帧 & 警惕 Isaac Lab `permanent_wrench_composer(is_global=True)`）**：在 Isaac Lab 2.3.2 中，凡是对会旋转的刚体/关节连杆每步调用 `permanent_wrench_composer.set_forces_and_torques`，**严禁使用 `is_global=True`**（其内部四元数缓存永不自动刷新），必须手动用 `quat_apply_inverse(quat_w, force_w)` 转到局部系并传 `is_global=False`。此外，**数值指标不能替代视频抽帧检查**——一个物理引擎底层 Bug 可以被 RL 策略用奇怪的不旋转击球姿势部分绕过，只有看一眼视频画面和单步轨迹才能抓出这种隐患。

---

### 3.6 第二轮极致算力榨取：Triton 单核 RK4 融合（2,124× 提速）+ 零同步 + 大并行（21k → 99.3k steps/s）

#### 遇到了什么
- 98 GB 显存 / 600 W 显卡在 `16,384` 环境下只占了 `13.3 GB` 显存（13.6%）、功耗仅 `137 W`（23%），而 CPU 单核主线程却占满 `127%`，单轮耗时 `18.7 s/iter`（`~21,000 steps/s`）。

#### 定位与做了什么
1. **剖析 `18.7 s/iter` 的真实去向**：
   - `BS.preview_ball_trajectory`（100 步 Python `for` 循环，单次派发 ~8,500 个微小 PyTorch 算子）在单次 `N = 4,096` 调用上耗时高达 **`138.09 ms`**；
   - `BF.solve_launch` + `_net_clear_incoming`（4 轮 Newton × 40 步 RK4 循环 + 50 步过网检查）单次耗时 **`77.64 ms`**；
   - 两者在每轮 24 个控制步中被调用近 48 次，**纯 Python 循环派发吃掉了每轮 `~12.3 秒`（占整个训练时间的 67%！）**，显卡绝大部分时间在空等 CPU 发 kernel。
2. **编写 `@triton.jit` 单核寄存器级 RK4 融合内核**（新增 `be2e/ball_triton.py`）：
   - 将 100 步 RK4 积分、顶点追踪、3 层下降高度（`1.40 / 1.05 / 0.75 m`）线性插值、过网高度插值、落地插值**全部放进单个 Triton GPU 内核的线程寄存器中完成**（零全局显存中间读写，8,500 次 kernel 启动缩为 **1 次**！）；
   - 同样将发球机的 `triton_flight_position` 和 `triton_net_clear_incoming` 写成零 `.item()` 同步的单核 Triton 内核；
   - CPU 与 TorchScript 导出自动回退纯 PyTorch，保证 `eval-play` 100% 兼容且通过 `test_triton_rk4_exact_parity_and_per_env_feeder` 单测。
3. **消除 `_log_hit_episodes` 每步 GPU→CPU 同步**：将原本每步重置时的 5 次 `.item()` 同步改为 GPU 向量累加器 `self._hit_cur_buf`，每 24 步（1 轮）仅读取一次；并在 `inflight_push_prob == 0` 和 `SUBTASK_STAND == 0` 时直接跳过空 `.any()` 检查。

#### 实测微基准与整环境吞吐飙升对比

| 测试项 | 优化前（Eager Python 循环） | 优化后（Triton 寄存器单核 + 零同步） | 提速倍数 / 精度 |
|---|---:|---:|---|
| `preview_ball_trajectory` (`N=4,096`) | `138.09 ms` | **`0.065 ms`** | **2,124× 提速**（最大误差 `1.9e-6`） |
| `preview_ball_trajectory` (`N=65,536`) | `~1,100 ms` | **`0.070 ms`** | **15,700× 提速**（误差 `2.8e-6`） |
| `flight_position` (`N=4,096`) | `19.00 ms` | **`0.025 ms`** | **760× 提速**（误差 `2.4e-7`） |
| **Stage 2B 整环境 (`16,384 envs`, `8/4/True`)** | `18.74 s/iter` (`20,977 steps/s`) | **`5.51 s/iter` (`71,418 steps/s`)** | **单轮快 3.4 倍！** |
| **Stage 2B 整环境 (`32,768 envs`, `8/4/True`)** | — | **`8.17 s/iter` (`96,205 steps/s`)** | **吞吐提升 4.6 倍（单轮仍比旧 16k 快 2.3 倍）！** |
| **Stage 2B 整环境 (`49,152 envs`, `8/4/True`)** | — | **`11.88 s/iter` (`99,337 steps/s`)** | **逼近 10 万控制步/秒（每秒近 100 万个 500Hz 物理子步）！** |

#### 核心 Insight
- **Insight 8（识别“假 GPU 满载、真 Python 派发瓶颈”）**：当显卡显存占用很低、功耗只有 TDP 的 20%～30%，而 Python 单进程 CPU 接近 100%+ 时，绝对不是 PhysX 慢，而是环境里有 **Python `for` 循环包着小张量算子** 或 **每步 `.any()/.item()` 同步**。对于几十步的常微分方程积分（如 RK4 弹道），`torch.compile` 仍会展开成上百个子 kernel（实测 `6.8 ms`），而手写 **1 个 `@triton.jit` 寄存器循环内核** 只需 **`0.065 ms`**（比 `torch.compile` 还快 100 倍，比 Eager 快 2,000 倍）。

---

### 3.7 全局一刀切课程 vs Per-Env 自适应难度课程（0.45 m → 2.80 m 丝滑扩距）

#### 思考与讨论
- **问题**：全局课程在 `ema_return ≥ 72%` 时把所有环境同时从 `0.45 m` 扩到 `0.80 m`，每次扩距都会造成全员难度突变和回报断崖震荡；既然是并行环境，能不能让打得好的环境自己先升级，还没掌握的环境留在简单难度继续练？
- **机制澄清（1 个共享大脑 + N 个自适应题槽）**：
  - Per-Env 课程**不是**每个环境各自训练一个神经网络（不需要任何多网络汇总合并），而是 **所有并行环境始终共享同一个策略网络**；
  - 每个环境 `i` 独立维护自己的来球距离难度等级 `env_dist_level[i] ∈ {0..7}`，对应 `(0.45, 0.80, 1.15, 1.50, 1.85, 2.20, 2.55, 2.80) m`；
  - 环境 `i` 完成一次接球/多拍时：若**合法落进对方界内且未摔倒**，该环境的等级 `level[i] = min(7, level[i] + 1)`；若**漏球、下网、出界、违例或摔倒**，则 `level[i] = max(0, level[i] - 1)`。

#### 核心 Insight
- **Insight 9（Per-Env 课程的自适应动态钟形分布）**：因为所有题槽考的都是同一个策略网络，各个环境的难度等级不会无序发散，而是会自动聚拢在策略当前真实能力边界附近（“跳一跳够得着”的最近发展区），随着策略变强平滑右移到 `2.80 m` 全场，**同时兼具“零断崖震荡 + 更快探索上限 + 低星题天然防遗忘”三大优势**。

---

### 3.8 Isaac Lab / PhysX 5 超大并行环境的材质上限（65,535）与底层缓冲区解锁备忘

当并行环境数继续向 `49,152` ～ `65,536+` 扩展时，需注意两类底层限制：
1. **PhysX `PxMaterial` 数量硬上限（`uint16 = 65,535`）**：
   - Isaac Lab 的 `SphereCfg / CuboidCfg`（见 `isaaclab/sim/spawners/shapes/shapes.py:308-317`）在 `physics_material_path` 为相对路径（默认 `"material"`）时，会在每个 `/World/envs/env_i/` 下克隆一份独立物理材质；当 `环境数 × 每环境独立材质数 > 65,535` 时即报错。
   - **解锁方式**：将 `physics_material_path` 设为以 `/` 开头的全局路径（如 `/World/PhysicsMaterials/shuttle_mat`，与本项目 `mdp/events.py` 中球拍共享 `/World/PhysicsMaterials/robot0_racket` 相同），即可让数万个环境共享 1 个材质 ID。
2. **`PhysxCfg` GPU 碰撞贴片与接触缓冲区（`isaaclab/sim/simulation_cfg.py:153-185`）**：
   - `gpu_max_rigid_patch_count`（默认仅 `5 * 2**15 = 163,840`，大并行最先溢出）→ 在 `scripts/be2e/train.py` 中对 `>= 32,768` 环境已自动放大至 `2**23 (8,388,608)`；
   - `gpu_max_rigid_contact_count`（默认 `2**23`）→ 已自动放大至 `2**24 (16,777,216)`；
   - 若冲 `65,536+` 环境，可同步翻倍 `gpu_found_lost_pairs_capacity (2**21)`、`gpu_found_lost_aggregate_pairs_capacity (2**25)`、`gpu_collision_stack_size (2**26)` 与 `gpu_heap_capacity (2**26)`。

---

## 4. 关键里程碑 Checkpoint 与演示视频汇总

| 阶段 | 路径 | 核心指标与说明 |
|---|---|---|
| **Stage 1（5 ms 预训练）** | `logs/rsl_rl/t1_be2e/2026-11-20_21-04-20_s1_fast/model_2999.pt` | L0→L1→L2 全向移动通关（3000 轮，2h 11m） |
| **Stage 1（1 ms 官方精修底盘）** | `logs/rsl_rl/t1_be2e/2026-11-20_23-51-05_s1_polish/model_3200.pt` | **S1b 权威评测全面通关**：均速 `0.541 m/s`、到位 `76.6%`、稳定 `79.9%`、跌倒 **`0.20%`**、球拍触地 **`0.00%`**（含 `--recoil` 评测同样全过） |
| **Stage 1 步法演示视频** | `outputs/videos/be2e_s1_polish3200_1ms.mp4` | 1 ms 官方物理下 6 组极限步法（前冲/侧滑/斜撤/后退/斜冲/120°转身）**6/6 零跌倒**，峰值 `1.69 m/s` |
| **Stage 2B（自动晋级 + 退火完成）** | `logs/rsl_rl/t1_be2e_hit/2026-11-21_02-25-36_s2a_fast16k_v2/model_1300.pt` | iter 1091 自动从 2A 晋级 2B；修复旋转阻力 Bug 后确定性发球进界 **`100%`**、近身接球进界 **`73.5%`**、3 拍连续多拍 **`3/3` 全进界**、跌倒 **`0%`** |
| **Stage 2B 击球/多拍演示视频** | `outputs/videos/be2e_s2b_iter1300_2ms_fixed.mp4` | 修复旋转阻力物理后的 6 组发球 + 高低球回击 + 连续 3 拍多拍实录视频 |
