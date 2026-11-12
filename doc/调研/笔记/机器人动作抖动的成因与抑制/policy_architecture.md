# 策略侧与网络结构侧的动作平滑方法（不靠奖励塑形）

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../机器人动作抖动的成因与抑制.md)。旧 5 ms 参数不代表当前 1 ms 配置；带宽计算、翻转率和局部雅可比不能单独排除闭环或数值因素。

> 范围：只看 policy 训练损失、网络结构、动作后处理、探索噪声、观测侧因素。奖励项（action rate 等）只作为对照出现。
> 记号：Sm 指 CAPS 提出的 FFT 平滑度指标，越低越平滑，定义为 Sm = (2/(n·f_s)) Σ M_i f_i，M_i、f_i 分别是第 i 个频率分量的幅值和频率，f_s 是采样频率（[CAPS, arXiv 2012.06644](https://arxiv.org/abs/2012.06644)）。不同任务之间的 Sm 不能直接比较。
> 标注"推断"的内容是笔者根据引文推出的，没有文献直接验证。

## 1. 策略上的平滑损失：CAPS 及其后续变体

### Takeaway
CAPS 类方法只在训练时多加一个损失项，导出的 MLP 结构完全不变，所以能直接放进 TorchScript。在 Gym 和无人机任务上它们能明显降低高频成分，但在 Isaac Gym 的足式速度跟踪任务上，用公开超参时 CAPS 几乎没有效果。后续变体中，L2C2、Grad-CAPS、ASAP（2026）在平滑度和回报的折中上一般好于原版 CAPS，代价通常不超过几个百分点的回报。

### Cited Findings
**CAPS（Mysore et al., ICRA 2021）**
- 目标函数：J_CAPS = J_π − λ_T L_T − λ_S L_S。其中 L_T = D_T(π(s_t), π(s_{t+1}))，惩罚相邻两步动作的差异；L_S = D_S(π(s_t), π(s̄))，s̄ ~ φ(s_t) = N(s_t, σ)，惩罚相近状态给出不同动作。论文中 D 取欧氏距离 ‖a1 − a2‖₂，σ 按"预期测量噪声或容差"选取。两项加在一起，相当于在关心的区域内压低策略的时间 Lipschitz 常数和空间 Lipschitz 常数。— [CAPS arXiv 2012.06644](https://arxiv.org/abs/2012.06644)
- Gym 结果（11 个种子）：PPO 在 Ant 上 Sm 从 6.09e-3 降到 1.60e-3（−74%），回报从 3735 升到 4257；PPO 在 LunarLander 上回报从 169 降到 141（−17%），Sm 从 11.4e-3 降到 10.0e-3；TD3 在 Pendulum 上 Sm 从 43.9e-3 降到 5.92e-3，回报从 −153 降到 −173。作者把回报下降解释为"为了平滑，到达目标变慢"。另一个观察是：PPO、SAC 这类随机策略本身就比 DDPG、TD3 平滑，作者推测原因在策略的随机性。— [CAPS](https://arxiv.org/abs/2012.06644)
- 真实四旋翼（PPO，10 个种子）：只用跟踪误差奖励时，普通 PPO 的 Sm = 375.61e-3，加 CAPS 后为 2.11e-3。实飞时，Neuroflight（大量奖励工程）电流 22.87 A、Sm 4.3e-3、MAE 5.19 deg/s；PPO+CAPS 电流 4.86 A（即摘要所说"近 80% 功耗下降"）、Sm 0.16e-3、MAE 9.28 deg/s，跟踪误差变大。消融：只用时间项时 Sm 1.10e-3、MAE 7.82；只用空间项时 Sm 0.37e-3、MAE 14.85，控制信号被压成几个离散档位。两项合用最好。— [CAPS](https://arxiv.org/abs/2012.06644)
- 作者观察到：神经网络的执行频率远高于系统动力学带宽时，"更容易学出不平滑的行为"。— [CAPS](https://arxiv.org/abs/2012.06644)
- 项目页和代码：http://ai.bu.edu/caps — [CAPS](https://arxiv.org/abs/2012.06644)

**L2C2（Kobayashi, 2022）**
- 只有空间项。扰动状态在 s_t 与 s_{t+1} 之间均匀采样（邻域大小随实际状态变化自适应），同时正则化 actor（λ_π）和 value（λ_V）。下文的基准论文认为 CAPS 的时间项基本是多余的。原论文 [arXiv 2202.07152](https://arxiv.org/abs/2202.07152) 本次未直接打开，以上描述转引自 [Christmann et al. arXiv 2410.16632](https://arxiv.org/html/2410.16632)。

**基准对比（Christmann et al., arXiv 2410.16632，基于 PPO，每组 9 个种子）**
- 足式任务（Isaac Gym 的 Imitation、Velocity、Handstand，rl_games PPO）所用超参：CAPS 取 σ=0.2、λ_T=0.01、λ_S=0.05；L2C2 取 σ=1.0、λ 在 [0.01, 1.0] 之间、β=0.1。— [arXiv 2410.16632](https://arxiv.org/html/2410.16632)
- Isaac Gym 的 Sm（越低越好）：Velocity 任务上 Vanilla 0.40、CAPS 0.40、L2C2 0.52±0.15、LipsNet+L2C2 0.26；Handstand 任务上 Vanilla 0.64、CAPS 0.63、L2C2 0.56、LipsNet+L2C2 0.46。对应回报：Velocity 上 Vanilla 5.98、CAPS 5.99、LipsNet+L2C2 5.83；ShadowHand 上 CAPS 回报从 5025 降到 4421（−12%）。— [arXiv 2410.16632](https://arxiv.org/html/2410.16632)
- 总结（不计 Ant 和 Lunar）：LipsNet+CAPS 平均平滑度提升 28.4%，最坏回报损失 21.9%（ShadowHand）；LipsNet+L2C2 平滑度提升 26.8%，最坏回报损失 2.8%。真实四足机器人上，L2C2 与 LipsNet+L2C2 的折中最好，作者推荐给关心振荡的实践者。— [arXiv 2410.16632](https://arxiv.org/html/2410.16632)

**Grad-CAPS（Lee, Cao et al., arXiv 2407.04315，IROS 2024）**
- 时间项改成惩罚"相邻两次动作变化量之差"（即二阶差分）：L = ‖(a_t − a_{t−1}) − (a_{t+1} − a_t)‖₂ · tanh(‖1/(δ_t + ε)‖₂)，其中 δ_t = a_{t+1} − a_{t−1}。乘上的位移归一化因子会放大"位移小但来回折返"的锯齿动作。论文用 λ_T = 1，没有空间项，没给 ε 的取值，只在 SAC、TD3、DDPG、D4PG 上测试，没有 PPO。— [arXiv 2407.04315](https://arxiv.org/html/2407.04315v1)
- SAC 结果（fluctuation 单位 1e-2）：Humanoid 上 Vanilla 回报 7530、波动 1.13；CAPS 7076、0.69；Grad-CAPS 8014、0.75。HalfCheetah 上 CAPS 回报从 13060 降到 10126（−22%），Grad-CAPS 为 13092。Grad-CAPS 主要好处是保住回报，平滑度不总比 CAPS 好。— [arXiv 2407.04315](https://arxiv.org/html/2407.04315v1)
- 设计动机：直接惩罚一阶动作变化（CAPS 时间项、action rate 惩罚）会削弱表达能力，在方波跟踪中把快速跳变也一起压掉了；二阶项保留"持续快速运动"，只惩罚来回折返。— [arXiv 2407.04315](https://arxiv.org/html/2407.04315v1)

**ASAP（Kwak & Hwang, arXiv 2601.18479，2026-01，预印本；与 He et al. 2025 的 sim2real 方法 ASAP 同名，不是一回事）**
- J = J_π + λ_S L_S + λ_P L_P + λ_T L_T。其中 L_S = ‖π(s_t) − sg(π_P(s_{t−1}))‖²，用一个预测头 π_P 根据前一状态预测当前动作，再把当前动作往预测值上拉；L_P 训练这个预测头；L_T 沿用 Grad-CAPS 的二阶项。"相近状态"取自真实转移，不再人工加扰动。代码：github.com/AIRLABkhu/ASAP。— [arXiv 2601.18479](https://arxiv.org/html/2601.18479)
- 在 Isaac Lab 上用 PPO（rl_games）：Anymal-Velocity-Rough 的 Sm 从 3.502 降到 2.861（−18%），回报从 16.69 降到 16.09（−3.6%）；Lift-Cube 的 Sm 从 2.315 降到 0.926，回报 136.1 vs 134.0。Gymnasium + PPO：Walker 上 Base 回报 2654、Sm 1.764；CAPS 2179、0.565；Grad 1967、0.342；ASAP 3128、0.345。— [arXiv 2601.18479](https://arxiv.org/html/2601.18479)
- 需要注意：Isaac Lab 自带的速度跟踪任务奖励中已经有 action_rate_l2（权重 −0.01），所以 ASAP 的结果是"在已有 action-rate 惩罚的基础上"再加的。— [Isaac Lab v2.3.2 velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)

### Inferences
- **在 RSL-RL 3.1.2 里怎么接入（推断）**：PPO.update 只有 surrogate、value、entropy 三项，外加 symmetry 和 RND 两个钩子，没有通用的辅助损失接口（[ppo.py v3.1.2](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/algorithms/ppo.py)），所以要继承 PPO 并改 update。
  - 空间项（CAPS 的 L_S、L2C2）只需要当前 minibatch 的 obs，加扰动后再前向一次，开销小。
  - 时间项（CAPS 的 L_T、Grad-CAPS、ASAP）需要 s_{t−1}、s_t、s_{t+1} 成对出现。RSL-RL 的 minibatch 是打乱抽取的，所以要么在 rollout 张量 [T, N, obs] 上直接算，要么改 storage 让它额外保存 next obs，并在 episode 边界处 mask 掉跨回合的样本对。
- **TorchScript**：这几种方法都只是训练损失，导出时仍是 actor(normalizer(obs))（Isaac Lab exporter 的 forward 就是这一行，见 [exporter.py v2.3.2](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter.py)），没有兼容性问题。
- **强度**：Christmann 在足式任务上给的 CAPS 权重（λ_T=0.01、λ_S=0.05）几乎没有效果。直接套用到 T1 上可能同样不起作用，需要扫参。σ 应当在归一化后的观测空间里理解：RSL-RL 的 EmpiricalNormalization 在 actor 输入前做归一化，σ=0.2 相当于 0.2 个标准差。
- **对敏捷性的影响**：一阶时间项（CAPS 的 L_T 或 action-rate）对"快速但持续"的动作（例如挥拍）也会惩罚；二阶项（Grad-CAPS、ASAP 的 L_T）只惩罚来回折返，理论上更适合需要爆发动作的羽毛球任务。这一点在人形或挥拍任务上还没有直接证据。

### Gaps
- L2C2 原文的精确公式（λ 在 [λ_lower, λ_upper] 之间如何自适应、β 的含义）本次没有打开原文核对。
- Christmann 的 Isaac Gym 足式任务里，Vanilla 的奖励中是否已经有 action-rate 项，fetch 结果没有提到。这会影响"CAPS 在 Velocity 上无效"该怎么解读。
- CAPS 在人形机器人上的结果：没有找到直接报告。
- ASAP 的 λ 取值在附录 B，本次没拿到。

## 2. Lipschitz 约束策略（LCP、谱归一化、LipsNet），以及它们和低通滤波、action-rate 惩罚的对比

### Takeaway
LCP（对 log π 关于观测求梯度，加梯度惩罚）是目前唯一在多款人形机器人上直接和"平滑奖励"、"低通滤波"做过对比的策略侧方法：λ_gp=0.002 时动作抖动降约 92%，回报降约 10%。它比低通滤波更平滑、回报也更高，与平滑奖励回报相近但抖动低约 44%。LCP 只是训练损失，可以直接导出为 TorchScript。谱归一化（SN）在基准中回报损失很大。LipsNet 推理时要算雅可比，不适合当前的导出方式。

### Cited Findings
**LCP（Chen, He, Wang, Liao, …, Peng；arXiv 2410.11825；会议版本据记忆为 ICRA 2025，未核实）**
- 约束形式：max_s ‖∇_s log π(a|s)‖² ≤ K²，用 rollout 上的期望近似最大值，再用固定的拉格朗日系数改写成惩罚项：max J(π) − λ_gp · E[‖∇_s log π(a|s)‖²]。梯度对**整个策略输入**（包括观测历史）求。— [LCP arXiv 2410.11825](https://arxiv.org/html/2410.11825)
- 设置：IsaacGym，4096 个并行环境，PPO + ROA（regularized online adaptation）；动作是关节位置目标经 PD 控制；观测包括 gait clock、指令、关节位置和速度、上一步动作、观测历史，并做 running mean/std 归一化。机器人：Fourier GR1T1/T2（19 个受控关节）、Unitree H1（19 个）、Berkeley Humanoid（12 个）。所有结果都用 λ_gp = 0.002。— [LCP](https://arxiv.org/html/2410.11825)
- 消融（仿真，3 个种子；action jitter 指动作三阶导数，单位 rad/s³）：

  | 方法 | Action jitter | DoF pos jitter | Energy | Task return |
  |---|---|---|---|---|
  | LCP（λ=0.002） | 3.21 | 0.17 | 24.57 | 26.03 |
  | 平滑奖励 | 5.74 | 0.19 | 25.92 | 26.56 |
  | 低通滤波 | 7.86 ± 3.00 | 0.23 | 32.83 | 24.98 |
  | 不做平滑 | 42.19 | 0.41 | 42.68 | 28.87 |

  — [LCP](https://arxiv.org/html/2410.11825)
- λ_gp 扫参：0.001 时 jitter 3.69、回报 26.32；0.005 时 2.10、23.92；0.01 时 0.17、16.11（回报降 44%，几乎不动）。作者说法：λ 太小会留下抖动，太大会拖慢学习、降低回报。— [LCP](https://arxiv.org/html/2410.11825)
- 只对当前观测施加梯度惩罚、不包括历史时：jitter 7.16，而施加到全部观测时为 3.21。— [LCP](https://arxiv.org/html/2410.11825)
- 作者认为低通滤波回报较低，可能是因为它压低了探索。论文正文没有给出低通滤波的截止频率。— [LCP](https://arxiv.org/html/2410.11825)
- 实机 zero-shot：三款人形在光滑、松软、粗糙地面上 action jitter 为 1.1 到 1.7（Table III）。实机上没有和其他平滑方法做对比。代码：github.com/zixuan417/smooth-humanoid-locomotion。— [LCP](https://arxiv.org/html/2410.11825)

**谱归一化（SN）与其他结构性 Lipschitz 方法（来自 Christmann 的基准）**
- Local SN 只对输出层做 W ← δ·W/σ(W)（δ=1）。Isaac Gym 上的回报：ShadowHand 从 5025 崩到 166，Imitation 从 697 降到 522，Velocity 从 5.98 降到 5.71。Liu-Lipschitz（每层一个可学习 Lipschitz 常数，损失为 λ∏softplus(c_i)）在 ShadowHand 上回报只有 1213。作者因此认为这两种方法训练不稳、性能差，没有把它们放进混合方法。— [arXiv 2410.16632](https://arxiv.org/html/2410.16632)
- 该基准没有测试梯度惩罚（LCP 一类），也没有测试低通滤波。作者只是论述：低通滤波给系统引入了记忆，而且可能让策略的原始输出振荡得更厉害。— [arXiv 2410.16632](https://arxiv.org/html/2410.16632)

**LipsNet（Song et al., ICML 2023）与 LipsNet++（ICML 2025）**
- LipsNet-L：y = K(x) · f(x) / (‖∇f(x)‖ + ε)，K 是一个小网络，给出随状态变化的 Lipschitz 值，并加 λ·K² 正则。在基准中，单独使用 LipsNet 结果不稳定；LipsNet+L2C2 最好。— [arXiv 2410.16632](https://arxiv.org/html/2410.16632)
- 官方实现在 **forward 里每次都调用 `vmap(jacrev(self.f_net))(x)` 计算雅可比**，推理时（no_grad）也要算，然后 `action = k_out * f_out / (jac_norm + eps)`，默认还会套一层 tanh。— [LipsNet 代码 lipsnet.py](https://github.com/xjsong99/LipsNet/blob/main/lipsnet.py)
- LipsNet++ 把动作波动归因于两个来源：**观测噪声**和**策略本身不平滑**。对应的结构是"对观测历史做 Fourier filter（可学习的频率矩阵）"加上"雅可比正则的 Lipschitz 控制层"，可用于 PPO 等 actor-critic 算法。代码：github.com/xjsong99/LipsNet_v2。项目页没有给数值结果。— [LipsNet++ PMLR](https://proceedings.mlr.press/v267/song25a.html)；[项目页](https://xjsong99.github.io/LipsNet_v2)

### Inferences
- **LCP 惩罚与 learned std 的耦合（推断，自行推导）**：RSL-RL 的高斯策略在 state_dependent_std=False 时，std 与状态无关，∇_s log π(a|s) = Σ_i (a_i − μ_i(s))/σ_i² · ∇_s μ_i(s)。对 a 取期望得 E_a‖∇_s log π‖² = Σ_i ‖∇_s μ_i(s)‖² / σ_i²。所以 LCP 实际上是对均值网络 Jacobian 的 Frobenius 范数加惩罚，权重为 1/σ_i²。由此有两个后果：
  - 随着训练中 log_std 下降（例如从 init_noise_std=1.0 降到 0.2），有效惩罚放大约 25 倍，λ_gp 不能脱离 std 的变化来调。
  - 也可以把 σ 拿掉，直接惩罚 ‖∇_s μ(s)‖²，强度就与 std 无关（这是一种变体，没有文献验证）。
- **在 RSL-RL 中怎么实现（推断）**：在 minibatch 里对归一化后的 obs 调用 `requires_grad_()`，用当前策略算已存储动作的 log_prob，再 `torch.autograd.grad(..., create_graph=True)` 求梯度，取平方范数的均值乘以 λ_gp，加到总损失上。额外开销大约是 actor 多做一次反向传播。导出时 actor 不变。
- **我们的观测含历史动作（t、t−1、t−5）**，所以按 LCP 的消融，梯度惩罚应施加在整个 obs 上，而不只是当前帧。
- **谱归一化**：导出前可以用 `torch.nn.utils.parametrize.remove_parametrizations` 把归一化后的权重固化，导出没有障碍。但它的回报损失证据很差，不推荐作为首选。
- **LipsNet**：推理时依赖 torch.func（vmap/jacrev）。笔者判断 `torch.jit.script` 不支持这些函数变换（未实测）。如果要用，需要在 forward 里手写 MLP 的解析雅可比（逐层乘 W 和激活函数导数的对角阵），对 23 维输出、几百维输入，每次推理的开销会明显增加。综合看不划算。
- **LipsNet++ 的 Fourier filter** 需要一段连续的观测历史窗口。我们的历史只有 t、t−1、t−5 三个不连续的帧，没法直接用。

### Gaps
- LCP 低通滤波基线的截止频率、平滑奖励基线的具体权重，正文和附录都没有给出，不能据此判断"滤波器调好之后是否仍不如 LCP"。
- LCP 汇报的 jitter 是在确定性均值动作下测的还是在采样动作下测的，fetch 结果中没有说明。
- LipsNet++ 的定量结果（AFR）：PMLR 的 PDF 链接 404，OpenReview 需要人机验证，本次没拿到。
- 没有找到"梯度惩罚加在人形机器人挥臂或击球这类高敏捷任务上"的证据。

## 3. 动作滤波与动作参数化（低通/EMA、插值、降低频率/动作重复、残差动作、动作缩放、裁剪）

### Takeaway
对训练好的策略事后再加滤波器有风险。网络没见过这种动力学，可能出现过冲、振荡，FIR 滤波甚至导致失控；把滤波放进训练环境里又会带来延迟、压低探索。在 LCP 的人形对比中，低通滤波在抖动和回报两方面都不如策略侧的梯度惩罚。降低策略频率有证据显示更平滑也更鲁棒，但我们的评测频率是固定的。动作缩放和残差参数化对抖动的影响缺少直接证据。

### Cited Findings
- **CAPS 的"为什么不直接用滤波器"实验**：把中值滤波、EMA、FIR 滤波器（按 PID 控制器调成临界阻尼）加到一个训练好的神经网络控制器上。中值和 EMA 造成轻微过冲和振荡，FIR 导致"完全且灾难性的失控"。原因是网络对系统动力学过拟合，会去补偿它不熟悉的滤波响应。— [CAPS](https://arxiv.org/abs/2012.06644)
- **gSDE 论文的肌腱驱动机器人**：低通滤波策略的 continuity cost 为 0.38 ± 0.07，gSDE 为 0.20 ± 0.04，基于模型的控制器为 0.16。即使加了低通滤波，策略仍然比用 gSDE 训练的策略抖得多。— [gSDE arXiv 2005.05719](https://arxiv.org/html/2005.05719v2)
- **LCP**：低通滤波基线的 jitter 为 7.86 ± 3.00（方差大），LCP 为 3.21；回报 24.98，低于 LCP 的 26.03，也低于不做平滑的 28.87。— [LCP](https://arxiv.org/html/2410.11825)
- **Isaac Lab 自带的 EMA 动作项**：`EMAJointPositionToLimitsActionCfg(alpha=...)`，alpha=1.0 表示不平滑。这个滤波状态保存在环境的 action term 里，不在策略里。— [Isaac Lab v2.3.2 actions_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/mdp/actions/actions_cfg.py)
- **Isaac Lab 速度跟踪任务的默认参数**：`JointPositionActionCfg(scale=0.5, use_default_offset=True)`，即动作是围绕默认姿态的残差，乘 0.5 后作为关节目标；decimation=4，sim.dt=0.005，也就是物理 200 Hz、策略 50 Hz；奖励中 action_rate_l2 权重为 −0.01。— [velocity_env_cfg.py v2.3.2](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- **Booster Gym（同为 Booster T1，Wang et al., arXiv 2506.15132）**：策略 50 Hz，q_des = q₀ + a_t（没写缩放系数），**不用低通滤波**，平滑全部靠奖励：action rate −1.0、关节速度 −1e-4、关节加速度 −1e-7、基座加速度 −1e-4。actor 观测含上一步动作，没有多步历史。— [Booster Gym arXiv 2506.15132](https://arxiv.org/html/2506.15132v1)
- **降低策略频率（Gangapurwala, Campanaro, Havoutis；arXiv 2209.14887，ICRA 2023）**：ANYmal C 上的策略只跑约 8 Hz，对比了 5 到 200 Hz 的策略，认为低频策略对执行延迟和动力学变化更鲁棒，不做动力学随机化也能 sim2real；实机可达 1.5 m/s。以上信息来自摘要和检索摘要，正文数字未核对。— [arXiv 2209.14887](https://arxiv.org/abs/2209.14887)；[项目页](https://ori-drs.github.io/lfmc)
- CAPS 的作者也观察到：执行频率远高于系统动力学带宽时，网络更容易学出不平滑的策略。— [CAPS](https://arxiv.org/abs/2012.06644)
- Christmann 认为：低通滤波引入了记忆，还可能让策略的原始输出振荡更厉害（策略学会"过度驱动"滤波器）。— [arXiv 2410.16632](https://arxiv.org/html/2410.16632)

### Inferences
- **无状态导出下的滤波（推断）**：评测环境只调用 forward(obs)，Isaac Lab 的 EMA action term 不会存在于评测环境，所以任何滤波都必须写进 TorchScript 的 forward，并且只能用 obs 里已有的历史：
  1. 若 obs 里存的"上一步动作"是**实际下发的（滤波后）动作** a_{t−1}，就可以在 forward 内做 IIR/EMA：a_t = α·π(o_t) + (1−α)·a_{t−1}。这时训练环境必须用同一公式，并且把滤波后的动作写进 obs，否则训练和评测不一致。
  2. 若 obs 存的是网络原始输出，就只能做 FIR，比如 a_t = β·raw_t + (1−β)·raw_{t−1}。
  3. 两种情况下滤波都必须**在训练时就存在**（作为策略的一部分或环境的一部分），不能训练完再加，否则会出现 CAPS 图 5 那种过冲或失控。
  4. 改 obs 中"上一步动作"的语义时，训练环境与 player_cfg.py 要同步。
- **EMA 的延迟（推断，自行计算）**：50 Hz（Δt = 20 ms）下，EMA 的等效时间常数 τ = −Δt/ln(1−α)。α=0.8 时 τ≈12 ms，−3 dB 截止频率约 13 Hz；α=0.5 时 τ≈29 ms，约 5.5 Hz；α=0.3 时 τ≈56 ms，约 2.8 Hz。羽毛球步法和挥拍的有效运动频率估计在几 Hz 量级（未查证），α ≤ 0.5 很可能明显拖慢挥拍。
- **降频或动作重复**：评测环境固定 50 Hz，而且没有隐藏状态，"每 k 步才换一次动作"这种保持逻辑没法写进无状态的 forward。只能在训练环境里试，评测时不可用。
- **动作缩放（推断）**：在 Isaac Lab 默认的 init_noise_std=1.0、scale=0.5 下，训练初期每个关节每步的目标都叠加约 0.5 rad 的白噪声。缩放越大，网络输出同样的变化对应越大的目标跳变，均值策略的抖动也会被同比放大。没有找到量化研究。
- **动作裁剪**：本次没有找到裁剪与抖动关系的文献。按 Seyde 的结论（见第 4 节），若策略输出经常顶在裁剪边界上，就会表现为 bang-bang 式的来回切换。这是推断。

### Gaps
- 没有找到在人形机器人上对比"不同 EMA α 或截止频率"对敏捷性（最大速度、反应时间）影响的定量研究。
- Peng et al. 2020（模仿动物、Laikago）等工作在实机上用了低通滤波，本次没核对原文参数。
- 动作缩放、残差参数化对抖动的影响没有直接实验证据。Peng & van de Panne 2017（arXiv 1611.01055，"动作空间的选择是否重要"）讨论的是学习效率，本次没有打开。
- Gangapurwala 论文中各频率下的平滑度、速度数字未核对。

## 4. 探索噪声是不是抖动的来源：learned 与 annealed std、gSDE、有色/粉红噪声、确定性与随机评测

### Takeaway
训练时 PPO 的逐步独立高斯噪声本身就是白噪声，会让 rollout 抖动。但评测导出的是均值 μ(s)，噪声并不直接出现在评测中。在 LCP 等研究里，即使不考虑采样噪声，未加约束的均值策略也有很大抖动，所以**均值策略本身会抖**。RL 有学出 bang-bang 式激进控制的倾向，这是均值抖动的主要来源之一。相关噪声（gSDE、有色噪声）能降低训练时的 rollout 抖动，常常还能提高回报，但需要改 RSL-RL；它们对评测时均值策略平滑度的影响没有直接证据。

### Cited Findings
- **RSL-RL 3.1.2 的噪声实现**：`noise_std_type` 可取 "scalar"（直接学习 std）或 "log"（学习 log_std），`init_noise_std` 默认 1.0。默认情况下 std 是与状态无关的逐维参数。3.1.2 新增了 `state_dependent_std` 选项，由网络头输出 std，但仍然是每步独立采样的高斯分布，不是时间相关的噪声。`act()` 用 `Normal(mean, std).sample()` 采样，`act_inference()` 直接返回均值。— [rsl_rl v3.1.2 actor_critic.py](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/modules/actor_critic.py)
- Isaac Lab 的 G1 人形 PPO 配置：init_noise_std=1.0，entropy_coef=0.008，desired_kl=0.01，actor 为 [512, 256, 128]。— [g1 rsl_rl_ppo_cfg.py v2.3.2](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/agents/rsl_rl_ppo_cfg.py)
- **gSDE（Raffin, Kober, Stulp；CoRL 2021，PMLR 164）**
  - 公式：a_t = μ(s_t) + ε(s_t)，ε(s) = θ_ε · z_μ(s)，其中 z_μ 是策略最后一层隐藏特征，θ_ε ~ N(0, σ²)，每 n 步重新采样一次 θ_ε。n=1 退化为普通的逐步噪声；n 等于回合长度时就是原始 SDE。
  - 动机：逐步噪声会造成抖动轨迹、磨损电机；而且系统本身相当于低通滤波器，高频噪声在相邻步之间会互相抵消，控制频率越高越明显。
  - continuity cost C = 100·E[((a_{t+1} − a_t)/Δ_max)²]，取值 0 到 100。
  - — [gSDE arXiv 2005.05719](https://arxiv.org/html/2005.05719v2)
- gSDE 的数字：
  - SAC、PyBullet、1M 步，回报 / C：Ant 上逐步噪声 3394 / 5.1，gSDE-8 为 3459 / 3.9，不加噪声为 2600 / 2.0。Walker2D 上逐步噪声 2225 / 3.6，gSDE-8 为 2341 / 2.5。这里的 C 是训练期指标（作为磨损代理），反映的是带噪声的 rollout。
  - PPO、2M 步，gSDE 对比高斯噪声的回报：Walker2D 1776 vs 1238，Hopper 2508 vs 1622，Ant 2587 vs 2160。PPO 对重采样间隔 n 很敏感。
  - 评测用的是确定性的 μ(s)。
  - 实现：Stable-Baselines3 的 `use_sde`。
  - — [gSDE](https://arxiv.org/html/2005.05719v2)
- 在肌腱驱动机器人上，逐步噪声的训练被提前终止，因为高频噪声在损坏肌腱。— [gSDE](https://arxiv.org/html/2005.05719v2)
- **粉红噪声（Eberhard, Hollenstein, Pinneri, Martius；ICLR 2023）**：用功率谱 ∝ 1/f^β 的有色噪声作为动作噪声，粉红噪声取 β=1，介于白噪声（β=0）和红噪声/OU（β=2）之间。在 MPO、SAC 等 off-policy 算法上，它在大量环境中显著优于白噪声和 OU 噪声。官方包 pink-noise-rl 支持 SAC、TD3、DDPG、MPO，不包括 PPO。— [ICLR 2023 页面](https://iclr.cc/virtual/2023/oral/12540)；[pink-noise-rl GitHub](https://github.com/martius-lab/pink-noise-rl)
- **PPO 中的有色噪声（Hollenstein, Martius, Piater；AAAI 2024，arXiv 2312.11091）**：on-policy 的 PPO 用相关噪声也优于白噪声，但最佳颜色是**介于白噪声和粉红噪声之间**的噪声，不是纯粉红噪声。并行环境越多，相关性更强的噪声越有利。摘要里没有给出具体 β。— [arXiv 2312.11091](https://arxiv.org/abs/2312.11091)
- **均值策略本身的 bang-bang 倾向（Seyde et al., NeurIPS 2021，arXiv 2111.02552）**：在 DeepMind Control Suite 上训练出的高斯 MPO 策略，动作分布呈现强烈的 bang-bang 模式；只在两个极值之间切换的 Bernoulli 策略在很多任务上与高斯策略性能相当。加入动作惩罚会损害 bang-bang 策略的峰值性能，也会减少高斯策略的探索。— [项目页](https://sites.google.com/view/bang-bang-rl)；[arXiv 2111.02552](https://arxiv.org/abs/2111.02552)
- CAPS 的玩具任务：RL 智能体学到类似"二值阶跃响应"的激进控制，为了跟踪会在动作空间里振荡；**训练早期学出的振荡行为会成为一个局部最优，之后难以跳出**。CAPS 还观察到 PPO、SAC 这类随机策略本身比确定性策略的 DDPG、TD3 平滑，推测与随机性带来的探索有关。— [CAPS](https://arxiv.org/abs/2012.06644)
- 在 Christmann 的实机实验里，**域随机化本身（包括 action noise 0.02、传感器噪声等）就让 Vanilla 策略明显变平滑**。机器人被抱起或翻倒时，Vanilla 策略会突然出现高频振荡。— [arXiv 2410.16632](https://arxiv.org/html/2410.16632)

### Inferences
- **怎么区分"均值抖"还是"噪声抖"（推断）**：在同一批状态上分别用 act_inference（均值）和 act（采样）跑一遍，比较 action rate 或 Sm。我们导出的是均值，评测时看到的抖动一定来自均值策略本身，加上它和环境闭环的相互作用。训练时的噪声只会通过"塑造了什么样的均值"间接产生影响。
- **learned per-joint log_std**：std 下降意味着训练 rollout 更干净，但不直接约束均值的平滑度。如果加 LCP，std 下降时有效惩罚会变强（见第 2 节推导）。按 entropy_coef 和 init_noise_std=1.0 退火 std，主要影响的是探索而非评测平滑度。没有找到"std 退火方式与均值抖动"之间关系的定量研究。
- **gSDE 或有色噪声在 RSL-RL 中**：需要自己实现。有色噪声的单步边缘分布仍是 N(μ, σ²)，PPO 可以照用逐步的 log_prob。这是笔者推断，Hollenstein 的具体处理方式没有核对。它们只影响训练，导出的 forward 不变，TorchScript 兼容。Hollenstein 的结论"并行环境越多，越适合更相关的噪声"与 Isaac Lab 4096 个环境的设定相符，值得试。
- **bang-bang 倾向与敏捷任务**：羽毛球需要快速到位，奖励偏向"越快越好"。按 Seyde 和 CAPS 的结论，均值策略容易被推向激进或振荡的局部最优。若只靠事后施加平滑约束，可能已经晚了；从训练早期就加策略侧约束（CAPS 或 LCP），可以避免陷入振荡的局部最优。这是推断。

### Gaps
- 没有找到"在人形机器人上，同一策略确定性评测与随机评测时抖动大小"的对比数据。
- gSDE、有色噪声在 Isaac Lab 或 RSL-RL 人形任务上的结果：没找到。
- Hollenstein 推荐的具体 β 值、粉红噪声论文的逐环境数字，本次没有拿到正文。

## 5. 观测侧因素：历史输入、观测噪声、归一化与振荡

### Takeaway
直接证据有两条：
1. LCP 的消融显示，策略对**历史观测**的敏感度是抖动的重要通道。梯度惩罚只加在当前帧时，抖动是加在全部输入时的 2.2 倍。
2. LipsNet++ 明确把**观测噪声**列为动作波动的两大来源之一；CAPS 的空间项也是针对测量噪声设计的。

"观测中包含上一步动作会形成反馈环、从而振荡"，以及"归一化放大低方差维度的噪声"，这两点都没有找到直接文献，只能算推断。

### Cited Findings
- LCP 的消融：梯度惩罚加在全部观测（含历史）时 action jitter 3.21、DoF pos jitter 0.17；只加在当前观测时为 7.16 和 0.35。— [LCP](https://arxiv.org/html/2410.11825)
- LipsNet++：动作波动来自"观测噪声"和"策略不平滑"两方面，所以在策略里加了一个对观测历史做频域滤波的层。— [LipsNet++ 项目页](https://xjsong99.github.io/LipsNet_v2)；[PMLR](https://proceedings.mlr.press/v267/song25a.html)
- CAPS 的空间项让相近状态输出相近动作，"缓解系统动力学中的噪声"；σ 按预期测量噪声或容差设置。— [CAPS](https://arxiv.org/abs/2012.06644)
- Isaac Lab 速度跟踪任务默认的观测噪声（均匀分布）：base_lin_vel ±0.1，base_ang_vel ±0.2，projected gravity ±0.05，joint_pos ±0.01，**joint_vel ±1.5 rad/s**，height scan ±0.1。— [velocity_env_cfg.py v2.3.2](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- RSL-RL 在 actor 输入前用 EmpiricalNormalization（running mean/std）；Isaac Lab 导出时把 normalizer 一起拷进 TorchScript，即 forward(x) = actor(normalizer(x))。— [actor_critic.py v3.1.2](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/modules/actor_critic.py)；[exporter.py v2.3.2](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter.py)
- 在 Christmann 的实机实验里，包含传感器噪声的域随机化让 Vanilla 策略更平滑。— [arXiv 2410.16632](https://arxiv.org/html/2410.16632)
- Booster Gym 在 T1 上给 actor 加了 IMU 角速度和重力方向的观测噪声，并输入上一步动作，不用多步历史。— [Booster Gym](https://arxiv.org/html/2506.15132v1)

### Inferences
- **"上一步动作"反馈环（推断，控制论角度，未查到文献）**：obs 中含 a_{t−1}（我们还含 a_{t−5}）时，策略实际上是一个离散时间系统 a_t = f(…, a_{t−1}, a_{t−5})。若 ∂f/∂a_{t−1} 的某个特征值接近或小于 −1，就会产生周期为 2 步（50 Hz 下即 25 Hz）的来回跳动；含 a_{t−5} 时，还可能出现周期与 5 步延迟相关的较低频振荡。LCP 对全部输入施加梯度惩罚，会同时压低这些增益，这可以解释它的消融结果。诊断方法：在 rollout 状态上算 ∂μ/∂(obs 中的动作历史切片) 的范数或谱。
- **观测噪声与 joint_vel（推断）**：若沿用类似 ±1.5 rad/s 的 joint_vel 噪声，而策略对 joint_vel 的增益较大，这些白噪声会直接变成动作中的高频成分。CAPS 空间项、L2C2、LCP 都相当于压低这一增益。观测噪声同时也起正则作用（Christmann 观察到域随机化让策略更平滑），二者方向相反，需要实测。
- **归一化（推断）**：EmpiricalNormalization 会把方差很小的维度放大很多，比如在训练分布中几乎恒定的特征。评测时这些维度一旦出现小扰动，经放大后可能引起动作跳变。没有找到文献，属于待验证的假设。
- **对我们的约束**：本节涉及的观测改动（加噪、改历史内容、改"上一步动作"的语义）都必须同时改训练环境和 player_cfg.py。

### Gaps
- 没有找到"观测历史长度或构成与动作振荡"之间的系统性实验。
- 没有找到"观测归一化与抖动"之间关系的文献。
- 没有找到"观测含上一步动作导致振荡"的直接文献。
