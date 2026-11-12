# 奖励工程、课程与工具链核查（分层羽毛球方案的 7 条技术主张）

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../分层羽毛球方案文献核查.md)。旧无状态/规则限制与 dt 补偿需按当前 08 决策记录及代码调用链重读；命令提供者已有实现。

> 核查范围：Isaac Lab 2.3.2（服务器上安装的 wheel，`isaaclab` 扩展版本 0.54.2，`isaaclab_rl` 0.4.7）、RSL-RL 3.1.2（`rsl_rl_lib-3.1.2`）、PyTorch 2.7.0+cu128，以及 legged_gym、humanoid-gym、unitree_rl_gym、Booster Gym、Berkeley Humanoid、Walk These Ways 的 GitHub 源码（2026-11-04 浅克隆，提交号见各条）。
> 行号核对方式：Isaac Lab 的 `reward_manager.py`、`envs/mdp/rewards.py`、`manager_based_rl_env.py`、`exporter.py`、G1 `rough_env_cfg.py`、`articulation_data.py`、`terrain_importer.py`、`actuator_pd.py`，以及 rsl_rl 的 `ppo.py`、`rollout_storage.py`，两边都对过：一边是服务器上的安装副本，一边是 GitHub 上 `v2.3.2` / `v3.1.2` 标签的原始文件，行号一致。其余 Isaac Lab 文件只在安装副本里核对过，按理应该和标签一致，但没有逐个比对。
> 所有"权重"都照配置文件原样抄录。除特别说明外，各框架都会把权重乘以控制步长 dt，所以配置里写的是"每秒"量纲，**每步实际值 = 权重 × dt**。

## 1. 一次性事件奖励是否被乘以 dt，以及怎么正确实现

### Takeaway
主张成立。Isaac Lab 2.3.2 的 `RewardManager.compute()` 对每一项（包括事件型的一次性奖励）都计算 `func(...) * weight * dt`，dt 是 `step_dt` = 0.02 s。legged_gym 及其派生框架（humanoid-gym、unitree_rl_gym、Booster Gym）在初始化时把所有非零 scale 乘以 dt，终止惩罚也包括在内。所以一个只在一步里取值为 1 的事件项，实际只得到 `weight × 0.02`。我们的仓库已经用 `_event_scale = 1/step_dt` 做了补偿（`ready_event`、`fall_penalty` 都用了），做法正确。

### Cited Findings
- Isaac Lab 2.3.2 `RewardManager.compute(self, dt)`，原文第 150 行：`value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * dt`；第 154 行 `self._episode_sums[name] += value`（回合累计里含 dt）；第 157 行 `self._step_reward[:, term_idx] = value / dt`（逐步日志又把 dt 除回去）。另外，`weight == 0.0` 的项会被直接跳过（第 146–148 行）。— [reward_manager.py#L129-L159](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/managers/reward_manager.py#L129-L159)
- `ManagerBasedRLEnv.step()` 先算终止（第 203–206 行），再在第 208 行调用 `self.reward_buf = self.reward_manager.compute(dt=self.step_dt)`，之后才在第 215–221 行 reset 已终止或超时的环境。所以奖励函数看到的是 **reset 之前**的末状态。— [manager_based_rl_env.py#L203-L221](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/manager_based_rl_env.py#L203-L221)
- 速度任务的 `step_dt` = decimation 4 × sim.dt 0.005 = 0.02 s（`velocity_env_cfg.py` 第 308–311 行）。— [velocity_env_cfg.py#L308-L311](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py#L308-L311)
- Isaac Lab 自带的终止惩罚 `mdp.is_terminated` 返回 `env.termination_manager.terminated.float()`，不含超时，本质上就是一个事件标志（第 37–39 行）。G1/H1 用它配了 `termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)`，所以每次摔倒实际只扣 −200 × 0.02 = **−4**。— [rewards.py#L37-L39](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/mdp/rewards.py#L37-L39)；[g1/rough_env_cfg.py#L23](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py#L23)
- legged_gym（提交 8fa29ac）的 `_prepare_reward_function()` 注释写着 "remove zero scales + multiply non-zero ones by dt"，对**所有**非零 scale 执行 `self.reward_scales[key] *= self.dt`（第 549–554 行），没有把 termination 排除在外。`compute_reward()` 在 `only_positive_rewards` 裁剪**之后**，再单独加上 `termination` 项（第 201–206 行，注释 "add termination reward after clipping"），这一项同样已经乘过 dt。`self.dt = decimation * sim_params.dt`（第 729 行）。— [legged_robot.py#L190-L207](https://github.com/leggedrobotics/legged_gym/blob/8fa29ac/legged_gym/envs/base/legged_robot.py#L190-L207)；[#L544-L556](https://github.com/leggedrobotics/legged_gym/blob/8fa29ac/legged_gym/envs/base/legged_robot.py#L544-L556)
- 同样乘 dt 的还有：humanoid-gym `legged_robot.py` 第 528 行（ae46e20）；unitree_rl_gym `legged_robot.py` 第 495 行（276801e）；Booster Gym `envs/t1.py` 第 278–285 行，注释 "remove zero scales + multiply non-zero ones by dt"（da396a0）。— [humanoid-gym](https://github.com/roboterax/humanoid-gym/blob/ae46e20/humanoid/envs/base/legged_robot.py#L528)；[unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e/legged_gym/envs/base/legged_robot.py#L495)；[booster_gym t1.py#L276-L289](https://github.com/BoosterRobotics/booster_gym/blob/da396a0/envs/t1.py#L276-L289)
- 我们仓库的现状（服务器 HEAD d58e54e）：`mdp/footwork.py` 第 23–25 行定义了 `_event_scale(env)`，返回 `1.0 / float(env.step_dt)`，注释是"奖励管理器会把每项乘以步长 dt；事件型奖励除以 dt，使每次事件的分值等于权重"。`ready_event_reward` 和 `fall_penalty` 都乘了它。按这个写法，`ready_event` 权重 2.0 就是每次 +2，`fall` 权重 −10 就是每次摔倒 −10。（来源：服务器上的仓库源码，未推送到公开地址）

### Inferences
- 推荐继续用"函数内乘 1/step_dt"的写法：权重直接表示"每次事件给多少分"，改 decimation 或 sim.dt 时也会自动跟着变。另一种做法是把权重写成"想要的分值 / dt"（Isaac Lab G1 的 −200 就相当于每次 −4），但那样改控制频率时容易忘记重新标定。
- 有一点要和设计文档说清楚：Isaac Lab 和 legged_gym 系里，**连续项**的权重都是"每秒"量纲，**事件项**如果不做补偿也是"每秒"量纲。所以设计文档里的惩罚区间（第 3 条）必须注明是按秒还是按步，否则会差 50 倍。
- 事件项必须保证"恰好一步为真"。仓库里 `ready_event` 是在奖励算完后清零的（`footwork_env.py` 注释"后者算完奖励后清零"）。新增事件项也要照这个方式写，否则会连续发放好几步。
- 日志口径：`_episode_sums` 里已经含 dt，所以事件项的回合累计就等于"次数 × 权重"，可以直接当作事件计数来读。

### Gaps
- 没有核对 Isaac Lab 在 reset 时把 `_episode_sums` 除以 `max_episode_length_s` 后写进 `Episode_Reward/*` 的具体实现，日志面板上的数值换算没有核实。

#### 文献条目
- 无论文；均为源码，见上方链接（IsaacLab v2.3.2，legged_gym 8fa29ac，humanoid-gym ae46e20，unitree_rl_gym 276801e，booster_gym da396a0）。

## 2. 势函数塑形 r = γΦ(s′) − Φ(s)，Φ = −距离：不变性条件、回合终止与时限的坑、GAE、γ 是否要和 PPO 一致

### Takeaway
Ng 等（1999）的标准势函数塑形 F = γΦ(s′) − Φ(s) 在其通用奖励变换条件下保证策略不变，γ 应与任务目标一致；这不证明特定任务中其他奖励一定改变最优策略。有限任务通常在真正终态令 Φ = 0，否则可能留下随策略变化的 γ^NΦ(s_N)。只为采样截断的继续任务保留末状态并一致自举；任务本身到期结束时则按终态处理，不能把所有 timeout 都当继续任务。0.995 是本项目配置，不是 PPO 的通用常数。普通距离差、裁剪与额外门控不能自动获得该保证。此处的 `progress_reward` 是旧实现，当前任务项与 dt 调用链见综合归纳。

### Cited Findings
- Ng、Harada、Russell（1999）Theorem 1 原文：F 是 potential-based shaping function 的定义为存在 Φ 使 "F(s,a,s′) = γΦ(s′) − Φ(s)"，并且 "that F is a potential-based shaping function is a necessary and sufficient condition for it to guarantee consistency with the optimal policy"。Corollary 2：在这一形式下，如果 γ = 1 还要求 Φ(s₀) = 0（s₀ 是吸收态），此时 "Q*_M′(s,a) = Q*_M(s,a) − Φ(s)"，V 也同理。对无折扣（γ=1）的 MDP，论文假设存在吸收态 s₀，并且所有策略都是 proper 的（以概率 1 进入 s₀）。— [Ng et al. 1999（作者主页 PDF）](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
- Grześ（2017）Eq. 3：有限长度轨迹的塑形回报是 U_Φ(s̄) = U(s̄) + γ^N Φ(s_N) − Φ(s₀)。"the second term, γ^N Φ(s_N), depends on actions … and, as a result, this term can modify the policy"；"A simple solution to this problem is to require Φ(s_N) = 0 whenever the reinforcement learning trajectory is terminated at state s_N"。文中还指出 "multiple terminal states arise naturally in tasks where the trajectories are stopped after a fixed number of steps"，并说明这个结论对非平稳势函数同样适用。— [Grześ 2017 PDF](https://www.cs.kent.ac.uk/people/staff/mg483/documents/grzes17goals-in-pbrs.pdf)；[KAR 记录](https://kar.kent.ac.uk/60614)
- Grześ（2017）还用图 1 构造了一个反例：两个终止态、Φ 不为 0，当 γ > 10/99 时最优策略被改变；只把"进入终止态那一步"的塑形置 0 也无法解决。— 同上
- Pardo 等（2018）指出，时限导致的终止让剩余时间成为状态的一部分。对"时限只是为了方便训练"的情形，他们提出 partial-episode bootstrapping，也就是在超时处用价值自举。— [arXiv:1712.00378](https://arxiv.org/abs/1712.00378)
- Rudin 等（2022）区分了两种终止："augment the reward with the expected infinite sum of discounted future rewards in a time-out case. In other words, we bootstrap the target of the critic with its own prediction"。— [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)
- RSL-RL 3.1.2 `PPO.process_env_step`：`if "time_outs" in extras: self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * extras["time_outs"]...)`（第 177–180 行）。注意这里用的是**当前步**的 V(s_t) 来近似 V(s_{t+1})。— [ppo.py#L156-L180](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/algorithms/ppo.py#L156-L180)
- RSL-RL 3.1.2 GAE 的写法：`next_is_not_terminal = 1.0 - self.dones[step].float()`，`delta = r + next_is_not_terminal * gamma * V(s') - V(s)`，`advantage = delta + next_is_not_terminal * gamma * lam * advantage`（第 130–151 行）。dones 同时包含真终止和超时，超时的未来价值由上一条的奖励补偿项承担。— [rollout_storage.py#L130-L151](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/storage/rollout_storage.py#L130-L151)
- Isaac Lab 自带的势函数写法：经典 Humanoid 的 `progress_reward` 类令 `potentials = -‖to_target‖ / step_dt`，每步返回 `self.potentials - self.prev_potentials`（γ_shape = 1），reset 时把 prev 设为当前势（第 45–78 行）。乘上 weight×dt 后，每步奖励 = weight × (d_prev − d_now)。— [classic/humanoid/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/classic/humanoid/mdp/rewards.py)（行号只在安装副本核对）
- 我们仓库的 `progress_reward`（`footwork.py` 第 129–132 行）：`rate = target_progress / (step_dt * reference_speed)`，然后 `.clamp(-1, 1)`，再乘 `_incoming(env)` 掩码（只在来球阶段生效），注释说是"booster-mjlab 的写法"。（服务器仓库源码）
- Booster Gym 的 PPO 配置 `gamma: 0.995, lam: 0.95`（T1.yaml 第 32–33 行），和我们的 γ 一样。— [T1.yaml#L32-L33](https://github.com/BoosterRobotics/booster_gym/blob/da396a0/envs/T1.yaml#L32-L33)

#### 文献条目
- Ng, A. Y., Harada, D., Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *Proceedings of the 16th International Conference on Machine Learning (ICML 1999)*, pp. 278–287. Morgan Kaufmann.（作者与定理原文已核对；页码凭记忆，未核实）
- Grześ, M. (2017). Reward Shaping in Episodic Reinforcement Learning. *Proceedings of the 16th Conference on Autonomous Agents and MultiAgent Systems (AAMAS 2017)*, São Paulo, pp. 565–573. IFAAMAS.（题名、会议已核对 PDF；页码来自检索摘要中的 KAR 记录）
- Pardo, F., Tavakoli, A., Levdik, V., Kormushev, P. (2018). Time Limits in Reinforcement Learning. *ICML 2018*, PMLR 80. arXiv:1712.00378.（作者、题名已核对；PMLR 页码 4045–4054 凭记忆，未核实）
- Rudin, N., Hoeller, D., Reist, P., Hutter, M. (2022). Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning. *CoRL 2021*, PMLR 164, pp. 91–100. arXiv:2109.11978.（作者、题名已核对；卷页凭记忆）
- Wiewiora, E. (2003). Potential-based shaping and Q-value initialization are equivalent. *JAIR* 19, 205–208.（本次未获取原文，整条凭记忆，**未核实**）

### Inferences
- **γ 必须一致（0.995）。** 把 γ_s 和 γ 代入可得 F_{γs} = F_γ + (γ_s − γ)Φ(s′)。取 Φ = −d、γ_s = 1 时，多出来的一项是 −(1−γ)·d(s′) = −0.005·d(s′)（乘权重和 dt 之前），也就是一个微弱的每步距离惩罚。它会让策略偏向靠近目标，方向上大体无害，但严格来说已经不是"不改变最优策略"的塑形。Isaac Lab 经典 Humanoid 和不少"距离差进度奖励"都属于这种情况。
- **乘常数不破坏不变性。** RewardManager 乘的 weight × dt 是常数缩放：c(γΦ′ − Φ) = γ(cΦ′) − cΦ，仍然是势函数形式。所以 Isaac Lab 的 dt 缩放不影响理论性质。
- **真终止（摔倒）：令 Φ(s_T) = 0。** 这样最后一步的塑形是 −Φ(s_{T−1}) = +d(s_{T−1})，看起来像是"离目标越远摔倒越划算"，但整条轨迹的塑形和恒等于 −Φ(s₀)，与策略无关，所以是中性的。摔不摔由任务奖励和摔倒惩罚决定。如果**不**置 0，塑形和就是 γ^TΦ(s_T) − Φ(s₀) = d₀ − γ^T d_T，会鼓励"扑到目标附近再摔倒"。对羽毛球步法来说，这正是要避免的"扑救式摔倒"。
- **超时（截断）：保留真实的 Φ(s_T)。** RSL-RL 在超时处用 γV(s_t) 自举，相当于把超时当作非终止。按 Pardo 等的思路，此时 Φ 不应置 0。由于 Isaac Lab 在 reset 之前计算奖励（第 208 行先于第 221 行），奖励函数能拿到真实末状态，可以区分 `terminated` 和 `time_outs` 分别处理。
- **GAE。** 如果 critic 精确学到 V′ = V − Φ（Ng Corollary 2），那么 δ′_t = r + F + γV′(s′) − V′(s) = δ_t，GAE 优势逐项不变。实际训练中 critic 需要学的目标变成了 V − Φ；Φ 可由 critic 的观测直接算出时（到目标的距离已在观测中），这个差别不大。PBRS 也可以理解为"用 Φ 初始化价值基线"（Wiewiora 2003，未核实）。另外，RSL-RL 在超时处用 V(s_t) 而不是 V(s_{t+1}) 来自举，这本身就是近似；如果塑形让 V′ 在相邻步之间跳变（比如目标切换），这个近似误差会被放大。
- **目标中途切换（新来球、新落点）是额外的坑。** 如果把"当前目标"视为状态的一部分，Φ(s) = −d(s, target(s)) 就是合法的状态势函数，切换那一步的跳变 d_old − γd_new 会被正常 telescoping 抵消，不变性保持。反过来，如果切换那一步用旧目标算 Φ(s′)、下一步再换新目标，每段的起点势 −Φ_new(s_switch) = +d_new 会进入回报，形成"在切换时刻离新目标越远越好"的激励，策略会被改变。结论：跨切换时也要按 s′ 当时生效的目标算 Φ(s′)，接受这一步的跳变。（这是推导，没有找到直接文献。）
- **我们现在的 `progress_reward` 不是 PBRS。** 它做了 clamp(−1, 1)，截断会破坏 telescoping；又只在 `_incoming` 阶段生效，进入和退出这个阶段时没有补上势差。如果设计文档要换成 PBRS，应写成 `w · (γΦ(s′) − Φ(s)) / dt`，Φ = −d（也可以除以参考距离做归一化），γ = 0.995，并在真终止时令 Φ(s_T) = 0。
- **量纲。** 0.995 在 50 Hz 下对应的有效视界约 1/(1−γ) = 200 步 = 4 s。PBRS 只改变学习的难易，不提供新的最优性信息。真正的目标仍由到位、击球等任务奖励决定。

### Gaps
- 没有找到专门讨论"PBRS + PPO/GAE + 截断自举"组合的一手实证论文。上面关于 GAE 的结论是推导，不是文献结论。
- Wiewiora（2003）没有取到原文。
- 没有找到"目标切换下的 PBRS"的文献，结论是推导出来的。

## 3. 惩罚项权重区间 vs 公开人形配置（每仓库的项名、权重、是否乘 dt）

### Takeaway
所有检查过的框架都把权重乘以 dt（配置写的是"每秒"量纲）。legged_gym 系（legged_gym、humanoid-gym、unitree_rl_gym、Booster Gym）还默认 `only_positive_rewards=True`，把总奖励裁到 ≥0，所以它们的负权重和 Isaac Lab（不裁剪）不能直接对比。设计文档的区间如果按"每秒"量纲理解：足部滑移 −0.1…−0.3 与公开值（−0.1 到 −0.25）吻合；动作一阶差分 −0.02…−0.08 比 Isaac Lab 系（−0.005 到 −0.01）大 2 到 16 倍，又比 Booster T1（−1.0）小一个多数量级；二阶差分、目标越界、力矩饱和三项在公开人形配置里**基本没有独立先例**；摔倒 −15…−30（每次事件）比 Isaac Lab G1/H1 的每次 −4 大 4 到 8 倍，而多数 legged_gym 系配置根本没有终止惩罚，改用正的存活奖励。

### Cited Findings
#### 主表（权重为配置原值、每秒量纲；每步实际值 = 权重 × dt）

| 仓库 / 配置（提交） | dt | 乘 dt？ | 总奖励裁到 ≥0？ | 动作一阶差分 (Δa)² | 二阶差分 | 足部滑移 | 关节位置越界 | 力矩限值 / 饱和 | 摔倒 / 终止 | 存活 | 动作缩放 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Isaac Lab 速度任务基类 `RewardsCfg`（v2.3.2） | 0.02 | 是 | 否 | `action_rate_l2` −0.01 | — | —（基类没有） | `dof_pos_limits` 0.0 | 有 `applied_torque_limits` 函数但未使用；`dof_torques_l2` −1e-5 | — | — | 0.5 |
| Isaac Lab G1 rough（v2.3.2） | 0.02 | 是 | 否 | −0.005 | — | `feet_slide` −0.1 | `dof_pos_limits` −1.0（只限踝 pitch/roll） | `dof_torques_l2` −1.5e-7（髋、膝）；flat 版 −2e-6 | `termination_penalty` −200（= 每次 −4） | — | 0.5 |
| Isaac Lab H1 rough（v2.3.2） | 0.02 | 是 | 否 | −0.005 | — | `feet_slide` −0.25 | `dof_pos_limits` −1.0（踝） | `dof_torques_l2` 0.0 | −200（= 每次 −4） | — | 0.5 |
| Isaac Lab 经典 Humanoid（v2.3.2） | 未核 | 是 | 否 | `action_l2` −0.01（是 L2，不是差分） | — | — | `joint_pos_limits_penalty_ratio` −0.25（阈值 0.98） | `energy`（power_consumption）−0.005 | — | `alive` +2.0 | 未核 |
| legged_gym 基类（8fa29ac） | 0.02 | 是（含 termination） | 是 | `action_rate` −0.01 | — | —（`feet_stumble` 0） | 有函数，默认 scales 里没配 | 有 `_reward_torque_limits` 函数，默认没配；`torques` −1e-5 | `termination` −0.0（关闭） | — | 0.5 |
| unitree_rl_gym G1（276801e） | 0.02 | 是 | 是（继承基类） | −0.01 | — | `contact_no_vel` −0.2（着地脚 3D 速度平方和） | `dof_pos_limits` −5.0（soft 0.9） | `torques` 继承 −1e-5（G1 没覆盖） | 无 | `alive` +0.15 | 0.25 |
| unitree_rl_gym H1（276801e） | 0.02 | 是 | 是 | −0.01 | — | `contact_no_vel` −0.2 | −5.0（soft 0.9） | `torques` 0.0 | 无 | +0.15 | 未核 |
| humanoid-gym XBot（ae46e20） | **0.01** | 是 | 是 | `action_smoothness` −0.002（= (Δa)² + (Δ²a)² + 0.05·Σ\|a\|） | 含在左边这一项里 | `foot_slip` −0.05（着地时 √‖v_xy‖） | — | `torques` −1e-5 | 无 | — | 0.25 |
| **Booster Gym T1**（da396a0） | 0.02 | 是 | 是 | `action_rate` **−1.0** | — | `feet_slip` −0.1（着地时 ‖Δp/dt‖² 求和） | `dof_pos_limits` −1.0（soft 1.0） | `torque_limits` −0（关闭）；`torque_tiredness` −0.01；`power` −2e-3；`torques` −2e-4 | 无 | `survival` +0.25 | 1.0（只训 12 个腿关节） |
| Berkeley Humanoid（ffc7b26，基于 Isaac Lab） | 0.02 | 是 | 否 | `action_rate_l2` −0.01 | — | `feet_slide` −0.25 | 0.0 | `joint_torques_l2` −1e-5 | RewardsCfg 里没有 | — | 未核 |
| 我们：footwork（d58e54e） | 0.02 | 是（事件项另乘 1/dt） | 否 | `action_rate` −0.05（dual 环境 −0.1） | `action_second_diff` −0.08 | `foot_slip` −0.1 | `joint_pos_limits` −2.0（全部关节） | — | `fall` −10（每次事件） | — | 每关节 0.5·τ_max/K_p |
| 设计文档提议 | — | — | — | −0.02…−0.08 | −0.005…−0.03 | −0.1…−0.3 | 目标越界 −0.1…−0.3 | −0.02…−0.1 | −15…−30 | — | — |

#### 各行出处与原文
- Isaac Lab 速度基类 `RewardsCfg`（第 231–266 行）：`dof_torques_l2 ... weight=-1.0e-5`（第 244 行），`action_rate_l2 ... weight=-0.01`（第 246 行），`flat_orientation_l2` 0.0，`dof_pos_limits` 0.0；动作项 `JointPositionActionCfg(..., scale=0.5, use_default_offset=True)`（第 112 行）。— [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- G1 rough：`termination_penalty` −200（第 23 行），`feet_slide` −0.1（第 41–48 行，作用在 `.*_ankle_roll_link`），`dof_pos_limits` −1.0 只限踝（第 51–54 行），`joint_deviation_*` −0.1 / −0.05，`action_rate_l2.weight = -0.005`（第 136 行），`dof_torques_l2.weight = -1.5e-7`（第 141 行，限髋、膝）；flat 版：`dof_torques_l2` −2.0e-6，`feet_air_time` 0.75。— [g1/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py)；[g1/flat_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/flat_env_cfg.py)
- H1 rough：`termination_penalty` −200，`feet_slide` −0.25，`dof_pos_limits` −1.0（`.*_ankle`），`dof_torques_l2.weight = 0.0`，`action_rate_l2.weight = -0.005`。— [h1/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/h1/rough_env_cfg.py)
- Isaac Lab 的 `feet_slide` 公式：`contacts = net_forces_w_history[..., body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0`；`reward = torch.sum(body_lin_vel_w[:, body_ids, :2].norm(dim=-1) * contacts, dim=1)`（取线性范数，不平方）。— [velocity/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py)（只在安装副本核对，第 80–85 行）
- Isaac Lab 的 `action_rate_l2`：`torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)`（第 252–254 行），作用在**原始动作**上，也就是乘缩放之前。— [rewards.py#L252-L254](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/mdp/rewards.py#L252-L254)
- Isaac Lab 经典 Humanoid `RewardsCfg`（第 131–185 行）：`alive` 2.0，`action_l2` −0.01，`energy` −0.005，`joint_pos_limits`（`joint_pos_limits_penalty_ratio`，threshold 0.98）−0.25。— [classic/humanoid/humanoid_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/classic/humanoid/humanoid_env_cfg.py)
- 在服务器安装的 `isaaclab_tasks` 里 grep `applied_torque_limits`，**没有任何任务配置**使用它。（服务器上的 grep 结果）
- legged_gym 默认 scales（第 131–147 行）：`termination = -0.0`，`tracking_lin_vel = 1.0`，`lin_vel_z = -2.0`，`ang_vel_xy = -0.05`，`torques = -0.00001`，`dof_acc = -2.5e-7`，`feet_air_time = 1.0`，`collision = -1.`，`action_rate = -0.01`；`only_positive_rewards = True`（第 148 行）；`action_scale = 0.5`（第 95 行）；decimation 4（第 97 行），sim dt 0.005（第 184 行）。`_reward_termination` 返回 `self.reset_buf * ~self.time_out_buf`（第 853–855 行）；`_reward_torque_limits` 是 `sum((|τ| − τ_lim·soft_torque_limit).clip(min=0))`（第 868–870 行）。— [legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/8fa29ac/legged_gym/envs/base/legged_robot_config.py#L131-L148)；[legged_robot.py#L845-L870](https://github.com/leggedrobotics/legged_gym/blob/8fa29ac/legged_gym/envs/base/legged_robot.py#L845-L870)
- unitree_rl_gym G1 `rewards.scales`（第 72–89 行）：`tracking_lin_vel 1.0, tracking_ang_vel 0.5, lin_vel_z -2.0, ang_vel_xy -0.05, orientation -1.0, base_height -10.0, dof_acc -2.5e-7, dof_vel -1e-3, feet_air_time 0.0, collision 0.0, action_rate -0.01, dof_pos_limits -5.0, alive 0.15, hip_pos -1.0, contact_no_vel -0.2, feet_swing_height -20.0, contact 0.18`；`soft_dof_pos_limit = 0.9`；`action_scale = 0.25`（第 55 行），decimation 4。H1（第 83–100 行）基本相同，另有 `collision -1.0`、`torques 0.0`。`_reward_contact_no_vel` 对着地脚 3D 速度平方求和（g1_env.py 第 115–120 行）；`_reward_alive` 返回 1.0。— [g1_config.py#L55-L89](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e/legged_gym/envs/g1/g1_config.py#L55-L89)；[h1_config.py#L80-L100](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e/legged_gym/envs/h1/h1_config.py#L80-L100)；[g1_env.py#L111-L123](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e/legged_gym/envs/g1/g1_env.py#L111-L123)
- humanoid-gym（XBot）scales（第 188–215 行）：`foot_slip = -0.05`，`action_smoothness = -0.002`，`torques = -1e-5`，`dof_vel = -5e-4`，`dof_acc = -1e-7`，`collision = -1.`，`only_positive_rewards = True`；decimation 10、sim dt 0.001（100 Hz，第 126–131 行）；`action_scale = 0.25`。`_reward_action_smoothness` 原文：`term_1 = sum((last_actions - actions)^2)`，`term_2 = sum((actions + last_last_actions - 2*last_actions)^2)`，`term_3 = 0.05 * sum(|actions|)`，返回三者之和（humanoid_env.py 第 530–540 行）。`_reward_foot_slip` 是 `sqrt(‖v_xy‖) * contact` 求和（第 308–318 行）。— [humanoid_config.py](https://github.com/roboterax/humanoid-gym/blob/ae46e20/humanoid/envs/custom/humanoid_config.py#L188-L215)；[humanoid_env.py#L530-L540](https://github.com/roboterax/humanoid-gym/blob/ae46e20/humanoid/envs/custom/humanoid_env.py#L530-L540)
- Booster Gym T1.yaml `rewards.scales`（第 251–278 行）原文：`survival: 0.25, tracking_lin_vel_x: 1.0, tracking_lin_vel_y: 1.0, tracking_ang_vel: 0.5, base_height: -20., orientation: -5., torques: -2.e-4, torque_tiredness: -1.e-2, power: -2.e-3, lin_vel_z: -2., ang_vel_xy: -0.2, dof_vel: -1.e-4, dof_acc: -1.e-7, root_acc: -1.e-4, action_rate: -1., dof_pos_limits: -1., dof_vel_limits: -0., torque_limits: -0., collision: -1., feet_slip: -0.1, feet_vel_z: -0., feet_yaw_diff: -1., feet_yaw_mean: -1., feet_roll: -0.1, feet_distance: -1., feet_swing: 3.`；`episode_length_s: 30`，`only_positive_rewards: true`（第 284 行），`soft_dof_pos_limit: 1.`，`soft_torque_limit: 1.`；`num_actions: 12`（第 14 行），`action_scale: 1.`（第 94 行），`decimation: 10`（第 95 行），sim `dt: 0.002`（第 40 行）。`_reward_torque_tiredness` 是 `sum((τ/τ_lim)^2 .clip(max=1))`，`_reward_power` 是 `sum((τ·q̇).clip(min=0))`，`_reward_feet_slip` 是 `sum(‖Δp/dt‖² · contact)`（t1.py 第 681–701 行）。— [T1.yaml#L251-L291](https://github.com/BoosterRobotics/booster_gym/blob/da396a0/envs/T1.yaml#L251-L291)；[t1.py#L659-L701](https://github.com/BoosterRobotics/booster_gym/blob/da396a0/envs/t1.py#L659-L701)
- Berkeley Humanoid `RewardsCfg`（第 258–308 行）：`action_rate_l2` −0.01，`joint_torques_l2` −1e-5，`feet_air_time` 2.0，`feet_slide` −0.25，`undesired_contacts` −1.0，`joint_deviation_hip` −0.1，`joint_deviation_knee` −0.01，`dof_pos_limits` 0.0；decimation 4、sim dt 0.005（第 361–364 行）。— [berkeley velocity_env_cfg.py#L258-L308](https://github.com/HybridRobotics/isaac_berkeley_humanoid/blob/ffc7b26/exts/berkeley_humanoid/berkeley_humanoid/tasks/locomotion/velocity/velocity_env_cfg.py#L258-L308)
- 在 legged_gym、humanoid-gym、unitree_rl_gym、booster_gym、walk-these-ways、isaac_berkeley_humanoid 里 grep `def _reward.*target`、`joint_pos_target`、`dof_pos_target`，**都没有**"关节目标角越界"的奖励函数，只有基于实测关节位置的 `dof_pos_limits`。（本地 grep）
- 我们的动作缩放：`T1_ACTION_SCALE[n] = 0.5 * effort_limit[n] / stiffness[n]`（`assets/robots/booster.py` 第 122–136 行），也就是动作 = 1 时，零速度误差下的 PD 力矩约等于 0.5·τ_max。（服务器仓库源码）

#### 文献条目
- 均为源码仓库（无论文核对）：isaac-sim/IsaacLab v2.3.2；leggedrobotics/legged_gym 8fa29ac；roboterax/humanoid-gym ae46e20；unitreerobotics/unitree_rl_gym 276801e；BoosterRobotics/booster_gym da396a0；HybridRobotics/isaac_berkeley_humanoid ffc7b26。
- 如需论文：Gu, X., Wang, Y.-J., Chen, J. (2024) Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real Transfer, arXiv:2404.05695；Booster Gym 的技术报告（arXiv:2506.15132）；Berkeley Humanoid（Liao 等，arXiv:2407.21781）。以上三条全部凭记忆，**未核实**。

### Inferences
- **先换算到每步再比较。** 50 Hz 下每步值 = 每秒权重 × 0.02。设计文档的区间如果本来就是"每步"量纲（例如动作差分 −0.02/步），换算成每秒就是 −1.0，和 Booster T1 同一量级，比 Isaac Lab 系大 100 到 200 倍。建议设计文档把单位统一写成"每秒（Isaac Lab 权重）"。
- **动作差分要按动作缩放归一。** 惩罚施加在原始动作上，换算到"每 rad² 目标变化"的强度是 权重 / scale²：Isaac Lab G1 为 −0.005/0.25 = −0.02，legged_gym 为 −0.04，unitree G1 为 −0.01/0.0625 = −0.16，humanoid-gym 为 −0.032，Booster T1 为 −1.0。我们的缩放随关节不同（0.5·τ_max/K_p），同一权重对不同关节的实际强度不同。所以"−0.02…−0.08"只能当作起点，要用抖动指标调参。仓库里已经有分阶段抖动指标，按记忆中的规则，应该用窗口平均来比较。
- **二阶差分没有独立先例。** 公开配置里只有 humanoid-gym 把它和一阶差分混在一项里（共用 −0.002 每秒，100 Hz）。我们现在单独设了 −0.08，设计文档提议 −0.005…−0.03，都没有公开参照，只能靠实验确定。
- **足部滑移的度量各不相同。** 线性范数（Isaac Lab）、平方（unitree、Booster）、开方（humanoid-gym）都有。−0.1…−0.3 的权重只对 Isaac Lab 的 `feet_slide`（线性范数）直接可比。我们的 `mdp.foot_slip_penalty` 用的是哪种范数，本次没有核对。
- **摔倒惩罚的量级要看回合正奖励总量。** Isaac Lab G1 一个 20 s 回合的正奖励上限约为 (1.0 + 2.0) × 20 = 60（两个跟踪核 ≤ 1），每次摔倒 −4 大约相当于 7% 的满分回合；摔倒还会让后续奖励全部损失，这才是主要的威慑。legged_gym 系的做法是正存活奖励（unitree +0.15/s，Booster +0.25/s，回合 30 s 最多 +7.5），再配合总奖励裁到 ≥0。我们不裁剪，所以显式的摔倒惩罚是必要的。−15…−30 是否合适，要和"一球到位奖励（每次 +2 到 +5）× 每回合球数"对照。现在的 −10 处于中间。
- **`only_positive_rewards` 让 legged_gym 系的负权重偏"温和"。** 早期总奖励为负时会被裁成 0，惩罚实际不起作用。所以它们的负权重不能原样搬到 Isaac Lab（不裁剪）里用。

### Gaps
- HumanoidBench 没有检查。印象中它是 dm_control 风格的乘性容差奖励，没有逐项惩罚权重，但未核实。
- Isaac Lab 经典 Humanoid 的 dt 和动作缩放、unitree H1 的动作缩放、Berkeley Humanoid 的动作缩放都没有核对。
- 我们的 `mdp.foot_slip_penalty` 的具体公式没有核对。
- 设计文档提议的"目标越界"和"力矩饱和"两项，在公开人形配置里找不到可比的权重先例。

## 4. 非对称 actor-critic（Pinto 等 2018）与特权 critic 的最佳实践

### Takeaway
已确认：Pinto 等（2018）的做法是 critic 用仿真里的完整状态训练，actor 只用部分观测（RGBD 图像），实验表明这种非对称输入明显提升性能。Baisero & Amato（AAMAS 2022）证明，只用状态 s 的 critic V(s) 在部分可观测问题里一般定义不良或有偏，应该用"历史 + 状态"作为 critic 输入。落到实践上，critic 的输入应是 actor 观测加上特权信息，而不是只给特权信息。RSL-RL 3.1.2 通过 `obs_groups` 原生支持这种配置，Booster Gym 正是把 critic 输入拼成 obs + privileged_obs。

### Cited Findings
- Pinto 等摘要原文："we exploit the full state observability in the simulator to train better policies which take as input only partial observations (RGBD images). We do this by employing an actor-critic training algorithm in which the critic is trained on full states while the actor (or policy) gets rendered images as input. We show experimentally on a range of simulated tasks that using these asymmetric inputs significantly improves performance."— [arXiv:1710.06542](https://arxiv.org/abs/1710.06542)
- Baisero & Amato（2022）："we analyze a standard variant of asymmetric actor-critic and expose analytical issues associated with the use of a state critic, namely that the state value function is generally ill-defined and/or causes learning bias"；他们提出了一个无偏的非对称 actor-critic，"the first of its kind to be theoretically sound"。— [arXiv:2105.11674](https://arxiv.org/abs/2105.11674)
- RSL-RL 3.1.2 / Isaac Lab `RslRlOnPolicyRunnerCfg.obs_groups` 文档（isaaclab_rl `rl_cfg.py` 第 159–179 行）给出的示例：`obs_groups = {"policy": ["policy", "images"], "critic": ["policy", "privileged"]}`。`rsl_rl/utils/utils.py` 的 `resolve_obs_groups`（第 203 行起）说明：配置里没有 `critic` 时，先找名为 "critic" 的观测组，找不到就退回到 policy 的观测。— [rl_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py)；[rsl_rl utils.py](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/utils/utils.py)（只在安装副本核对）
- Booster Gym T1：`num_observations: 47`、`num_privileged_obs: 14`（T1.yaml 第 12–13 行）；critic 第一层是 `Linear(num_obs + num_privileged_obs, 256)`，`est_value` 里 `critic_input = torch.cat((obs, privileged_obs), dim=-1)`（utils/model.py 第 7–35 行）；特权观测是基座质量、基座线速度、基座离地高度、推力和推力矩（t1.py 第 593–603 行）。— [model.py](https://github.com/BoosterRobotics/booster_gym/blob/da396a0/utils/model.py)；[t1.py#L593-L603](https://github.com/BoosterRobotics/booster_gym/blob/da396a0/envs/t1.py#L593-L603)
- humanoid-gym：actor 堆 15 帧观测，critic 堆 3 帧、每帧 73 维特权观测（`frame_stack = 15`，`c_frame_stack = 3`，`single_num_privileged_obs = 73`，humanoid_config.py 第 40–45 行）。— [humanoid_config.py#L40-L45](https://github.com/roboterax/humanoid-gym/blob/ae46e20/humanoid/envs/custom/humanoid_config.py#L40-L45)

#### 文献条目
- Pinto, L., Andrychowicz, M., Welinder, P., Zaremba, W., Abbeel, P. (2018). Asymmetric Actor Critic for Image-Based Robot Learning. *Robotics: Science and Systems (RSS) XIV*. arXiv:1710.06542.（作者、题名、摘要已核对 PDF；"RSS 2018"这个会议信息凭记忆，PDF 正文没有印出，**会议待核**）
- Baisero, A., Amato, C. (2022). Unbiased Asymmetric Reinforcement Learning under Partial Observability. *Proc. of the 21st International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2022)*, Online, IFAAMAS. arXiv:2105.11674.（已核对 PDF 中的 ACM Reference Format）

### Inferences
- 适合给我们的 critic 的特权信息：羽毛球完整状态（位置、速度）、预测落点和剩余时间、对手状态、接触力、地面摩擦与质量等域随机化参数、无噪声的基座线速度。它们在仿真里都能拿到，也不进入提交的策略（`player_cfg.py` 只影响 actor 的观测）。按 Baisero & Amato 的结论，应配置为 `critic: ["policy", "privileged"]`，并且 critic 观测不加噪声。
- 非对称 critic 不改变提交约束（端到端 NN、obs → actions），因为导出时只导出 actor 和 normalizer（见第 6 条）。

### Gaps
- 没有找到"特权 critic 应包含哪些量"在人形或球类任务上的系统性消融研究。上面的建议是归纳，不是文献结论。

## 5. 带滞回的自适应课程（>80% 晋级、<60% 降级）与约 20% 的旧任务回放：证据与参考实现

### Takeaway
"80% 晋级"有直接先例：legged_gym 的命令课程用的是 80% 最大跟踪奖励，Walk These Ways 的线速度阈值也是 0.8 倍 reward scale。"60% 降级"**没有**找到同数值的先例。legged_gym 和 Isaac Lab 的地形课程用的是一个不对称的升降判据：走过半块地形就升级，走不到指令距离的一半就降级，起到了类似滞回带的作用。Walk These Ways 和 Booster Gym 的格子课程**只增不减**，靠"按权重采样所有已解锁格子"隐式回放旧任务，不降级。"约 20% 回放"最接近的一手数字是 ALP-GMM 和 RIAC 的 20% 全空间随机采样（目的是探索，同时保持对已掌握区域的覆盖）。PLR 让回放比例随已见关卡占比 |Λ_seen|/|Λ_train| 自然增长，staleness 系数 ρ 取 0.1 到 0.3。legged_gym 系对"刷到最高级"的机器人随机送回任意一级，论文明说目的是"增加多样性、避免灾难性遗忘"。

### Cited Findings
- legged_gym 地形课程：`move_up = distance > self.terrain.env_length / 2`；`move_down = (distance < ‖cmd‖·max_episode_length_s·0.5) * ~move_up`；"Robots that solve the last level are sent to a random one"（legged_robot.py 第 421–441 行）。命令课程注释是 "If the tracking reward is above 80% of the maximum, increase the range of commands"（第 443–451 行）。— [legged_robot.py#L421-L451](https://github.com/leggedrobotics/legged_gym/blob/8fa29ac/legged_gym/envs/base/legged_robot.py#L421-L451)
- Isaac Lab 2.3.2 用同样的判据：`terrain_levels_vel`（velocity/mdp/curriculums.py 第 27–56 行）和 `TerrainImporter.update_env_origins` 里的 "robots that solve the last level are sent to a random one"（terrain_importer.py 第 314–329 行）。— [terrain_importer.py#L314-L329](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/terrains/terrain_importer.py#L314-L329)；[curriculums.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/curriculums.py)
- Rudin 等（2022）原文："If a robot manages to walk past the borders of its terrain, its level is increased … if at the end of an episode it moved by less than half of the distance required by its target velocity, its level is reduced again. Robots solving the highest level are looped back to a randomly selected level to increase the diversity and avoid catastrophic forgetting."— [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)
- Walk These Ways 的格子课程 `RewardThresholdCurriculum.update`（curriculum.py 第 135–154 行）：所有任务奖励都超过阈值的格子，权重 `+0.2`（clip 到 [0, 1]），邻域（`local_range`）格子同样 `+0.2`；代码里**没有任何减权重的路径**。`sample_bins` 用 `p = weights / weights.sum()` 采样（第 67–80 行）。阈值 `curriculum_thresholds`：`tracking_lin_vel = 0.8`，`tracking_ang_vel = 0.5`，`tracking_contacts_shaped_force = 0.8`，`tracking_contacts_shaped_vel = 0.8`（legged_robot_config.py 第 195–199 行）；判据是 `command_sums[key] / ep_len > threshold × reward_scale`（legged_robot.py 第 727–738 行）。— [curriculum.py#L113-L154](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236b/go1_gym/envs/base/curriculum.py#L113-L154)；[legged_robot_config.py#L195-L199](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236b/go1_gym/envs/base/legged_robot_config.py#L195-L199)
- WTW 论文："we sample task c_t = (v_x, v_y, ω_z) using the grid adaptive curriculum strategy from [3]"，[3] 是 Margolis 等的 Rapid Locomotion（RSS 2022）。附录写明 "the curriculum is updated if the episodic reward meets the thresholds given in Table 8"。— [arXiv:2212.03238](https://arxiv.org/abs/2212.03238)
- Booster Gym T1 的速度课程（t1.py 第 390–413 行）：成功判据是回合长度 > (1 − 0.1) × 30 s，并且滤波后的速度误差在容差内（lin x 0.4、lin y 0.2、yaw 0.2，T1.yaml 第 131–134 行）；成功就给本格和四邻格的 `curriculum_prob` 加 `update_rate: 0.1`，再 clamp 到 ≤1；同样只增不减。课程默认关闭（`curriculum: false`，第 124 行）。— [t1.py#L390-L413](https://github.com/BoosterRobotics/booster_gym/blob/da396a0/envs/t1.py#L390-L413)
- PLR（Jiang 等 2021）：`P_replay = (1−ρ)·P_S + ρ·P_C`；P_S 是基于排名的优先级，h(S_i) = 1/rank(S_i)，温度 β；P_C 按 staleness c − C_i 加权。是回放旧关卡还是采新关卡，由伯努利 P_D(d) 决定，有限关卡时 "we opt to naturally anneal P_D(d = 1) as |Λ_seen|/|Λ_train|, so replay occurs more often as more training levels are visited"。关卡打分用的是 GAE 幅值（L1 value loss）。Procgen 上最好的设定是 β = 0.1、ρ = 0.1，部分环境 ρ = 0.3 更好。— [arXiv:2010.03934](https://arxiv.org/abs/2010.03934)
- ALP-GMM（Portelas 等 2019）：ALP 定义为 alp_new = |r_new − r_old|，r_old 是参数空间中最近邻历史参数的回报；每隔 N 次在最近 250 个 (参数, ALP) 对上重新拟合 2 到 10 个高斯的 GMM，按 AIC 选择；"ALP-GMM also samples random parameters to enable exploration (here p_rnd = 20%)"。论文还说明使用绝对值 LP 是为了 "detect when a student is losing competence on a previously mastered parameter subspace (thus preventing catastrophic forgetting)"。对照方法 RIAC 的采样比例是 20% 全空间随机、70% 按 ALP 选区域、10% 变异最差参数。— [arXiv:1910.07224](https://arxiv.org/abs/1910.07224)
- ALP-GMM 实验中，只在滑动窗口内采样、并最终停在最难区域的 Oracle 基线 "leads to forgetting of simpler task distributions"。— 同上
- TSCL（Matiisen 等 2017）：教师按学习曲线斜率选任务，"To counter forgetting, the Student should also practice tasks where the performance is getting worse i.e. the learning curve slope is negative"，因此按**斜率绝对值**采样；"Using absolute value of Q boosts the performance of almost all the algorithms, which means it is efficient in countering forgetting"。— [arXiv:1707.00183](https://arxiv.org/abs/1707.00183)

#### 文献条目
- Margolis, G. B., Agrawal, P. (2022). Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior. *6th Conference on Robot Learning (CoRL 2022)*, Auckland. PMLR 205. arXiv:2212.03238.（作者、会议已核对 PDF；PMLR 页码 22–31 凭记忆）
- Margolis, G. B., Yang, G., Paigwar, K., Chen, T., Agrawal, P. (2022). Rapid Locomotion via Reinforcement Learning. *Robotics: Science and Systems (RSS) 2022*. doi:10.48550/arXiv.2205.02824.（WTW 参考文献列表核对了会议和 DOI；作者全名单凭记忆）
- Jiang, M., Grefenstette, E., Rocktäschel, T. (2021). Prioritized Level Replay. *Proceedings of the 38th International Conference on Machine Learning (ICML 2021)*, PMLR 139. arXiv:2010.03934.（已核对 PDF；页码 4940–4950 凭记忆）
- Portelas, R., Colas, C., Hofmann, K., Oudeyer, P.-Y. (2019). Teacher algorithms for curriculum learning of Deep RL in continuously parameterized environments. *3rd Conference on Robot Learning (CoRL 2019)*, Osaka. PMLR 100. arXiv:1910.07224.（会议已核对 PDF；作者与页码 835–853 凭记忆，**作者顺序待核**）
- Matiisen, T., Oliver, A., Cohen, T., Schulman, J. (2017). Teacher-Student Curriculum Learning. arXiv:1707.00183.（已核对 PDF；期刊版 *IEEE TNNLS* 31(9):3732–3740, 2020 凭记忆，**未核实**）
- Rudin 等（2022），见第 2 条。

### Inferences
- **"只增不减"的格子课程本身就是大比例回放。** WTW 和 Booster 按权重在所有已解锁格子上采样，已掌握格子的权重停在 1。随着解锁的格子增多，旧任务的采样占比 ≈ 已掌握格数 / 有效格数，通常远高于 20%。所以设计文档里"再加 20% 回放"，对 WTW 式课程来说主要是防止**权重稀释**。它更像 ALP-GMM 的 20% 全空间随机采样：能覆盖到早期简单任务和尚未解锁的区域。
- **降级和滞回：** 只增不减的权重无法应对"学会后又退化"。如果要加降级，用 80/60 这样的双阈值是合理的工程选择，可以避免在阈值附近来回跳。参照 legged_gym 的不对称判据，晋级要求明显高于降级要求。必须配合每格最少样本数和指数滑动平均，否则 4096 个环境的统计噪声也会造成抖动。按记忆中的已知现象，我们的步法课程在 level_mean 和 arrive_rate 上有约 108 轮周期的振荡，滞回带正是针对这类振荡的手段，但要用窗口平均评估效果。
- **更有信息量的回放权重：** 可以参考 TSCL 和 ALP-GMM，按每格成功率变化的**绝对值**分配回放概率，这样能自动发现"退化格"；也可以参考 PLR，用 GAE 幅值打分，并混入 ρ ≈ 0.1 到 0.3 的 staleness 项，确保久未采样的格子会被重新评估。
- **"到顶后随机送回"** 是零成本的防遗忘手段（Rudin），可以直接借用：(距离 × 时间预算) 网格的最难格成功后，下一球随机抽一个已解锁格。

### Gaps
- 没有找到"60% 降级阈值"或"20% 旧任务回放"在机器人课程中的直接出处，也没有找到用受控实验比较不同回放比例的机器人 RL 论文。
- Robust PLR / ACCEL 的回放概率 p 没有核对。持续学习中的经验回放比例（例如 CLEAR 的 50/50 混合）本次也没有获取原文，不能引用。

## 6. "TorchScript 已被弃用，推荐 torch.export"：PyTorch 2.7 到 2.9 的官方状态，以及对我们的影响

### Takeaway
部分成立，而且有版本差异。PyTorch **2.7 和 2.8** 的官方 `jit` 文档**没有**整体弃用声明；**2.9** 的文档开始出现 "TorchScript is deprecated, please use torch.export instead."。运行时警告则更晚：v2.9.0 标签的 `torch.jit.script` 不发警告，**v2.10.0** 开始发 `torch.jit.script is deprecated. Please switch to torch.compile or torch.export.`；当前 main 分支的 `torch.jit.load` 和 `torch.jit.save` 也会发警告，Python 3.14+ 上更写着 "not supported … and may break"。服务器上安装的 torch 2.7.0 只有 `optimize` 参数的弃用警告。Isaac Lab 2.3.2 的导出器仍然用 `torch.jit.script(self)`。比赛要求 `torch.jit.load`，所以我们只能继续交 TorchScript；`torch.export` 产出的 ExportedProgram 不能用 `torch.jit.load` 加载。

### Cited Findings
- PyTorch 2.7 文档 `jit.html`：没有整体弃用声明，开头是 "TorchScript is a way to create serializable and optimizable models from PyTorch code."；只在附录里把 `@torch.jit.script_method`、继承 `torch.jit.ScriptModule`、`torch.jit.Attribute`、`__constants__`、`torch.jit.annotate` 列为 deprecated。— [docs 2.7 jit](https://docs.pytorch.org/docs/2.7/jit.html)
- PyTorch 2.8 文档 `jit.html`：同样没有整体弃用声明，也没有提到 torch.export。— [docs 2.8 jit](https://docs.pytorch.org/docs/2.8/jit.html)
- PyTorch 2.9 文档 `jit.html` 的警告框："TorchScript is deprecated, please use torch.export instead."— [docs 2.9 jit](https://docs.pytorch.org/docs/2.9/jit.html)。检索结果显示 stable 版的 TorchScript Language Reference、Builtins、Unsupported Constructs 等页面也带同样的弃用说明。— [jit_language_reference](https://docs.pytorch.org/docs/stable/jit_language_reference.html)
- 源码层面：`torch/jit/_script.py` 在 v2.9.0 标签里，`script()` **没有**弃用警告（只有 `optimize` 参数的 FutureWarning）；v2.10.0 标签里，`script()` 每次调用都会 warn "`torch.jit.script` is deprecated. Please switch to `torch.compile` or `torch.export`."（Python 3.14+ 上则是 "is not supported in Python 3.14+ and may break"）。— [v2.9.0 _script.py](https://raw.githubusercontent.com/pytorch/pytorch/v2.9.0/torch/jit/_script.py)；[v2.10.0 _script.py](https://raw.githubusercontent.com/pytorch/pytorch/v2.10.0/torch/jit/_script.py)
- 当前 main 的 `torch/jit/_serialization.py`：`torch.jit.load` 和 `torch.jit.save` 都会 warn "`torch.jit.load` is deprecated. Please switch to `torch.export`."，Python 3.14+ 上为 "not supported … and may break"。— [main _serialization.py](https://raw.githubusercontent.com/pytorch/pytorch/main/torch/jit/_serialization.py)
- 服务器安装的 torch 2.7.0+cu128：在 `torch/jit/__init__.py`、`_script.py`、`_trace.py` 里 grep "deprecat"，只命中 `optimize` 参数的弃用提示（`_script.py` 第 1103 行，`_trace.py` 第 990、1216 行）。（服务器 grep）
- PyTorch 开发者论坛 2024 年 2 月的帖子：在有技术上更优的替代之前，不会移除 TorchScript；规划中的替代流程是 torch.export → inductor 编译 → 打包模型。另有论坛回复称 TorchScript 处于维护模式。— [dev-discuss #1642](https://dev-discuss.pytorch.org/t/whats-the-difference-between-torch-export-torchserve-executorch-aotinductor/1642/15)；[discuss 177715](https://discuss.pytorch.org/t/best-practice-for-porting-pytorch-model-to-c/177715)
- Isaac Lab 2.3.2 导出器 `isaaclab_rl/rsl_rl/exporter.py`：`export_policy_as_jit(policy, normalizer, path, filename="policy.pt")`（第 12 行）；`_TorchPolicyExporter(torch.nn.Module)` 把 `copy.deepcopy(policy.actor)`、可选的 `rnn`、`normalizer`（没有时用 `torch.nn.Identity()`）组合成一个模块（第 48–83 行），`forward(x) = self.actor(self.normalizer(x))`（第 100–101 行），`@torch.jit.export def reset(self)`（第 103–105 行），`export()` 里调用 `torch.jit.script(self)` 再 `.save(path)`（第 112–117 行）。另有独立的 ONNX 导出器 `_OnnxPolicyExporter`。— [exporter.py#L12-L121](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter.py#L12-L121)

### Inferences
- **不需要也不能迁移到 torch.export。** 比赛的加载方式是 `torch.jit.load` 加 `policy(obs)`，只接受 TorchScript 归档。用 torch 2.7 导出不会有任何警告。即使评测端用的是 ≥2.10 的 torch，按目前的源码只会多一条弃用警告，加载应该仍然可用；但这一点没有在 2.10+ 环境里实测过。只有 Python 3.14+ 被明确标为 "may break"。
- **把多个 nn.Module 组合成一个脚本模块是可行的。** Isaac Lab 导出器本身就是范例：actor、normalizer、可选的 RNN 作为子模块组合进一个 `nn.Module`，`torch.jit.script` 会递归编译子模块。分层方案（高层 MLP、低层 MLP、观测归一化）同样可以写成一个 wrapper 模块整体 script，仍然满足"端到端 NN：obs → actions、不含手写决策逻辑"的规则。forward 里只能出现张量运算；非张量参数要有类型注解；额外方法用 `@torch.jit.export`。纯 MLP 没有控制流，用 `torch.jit.trace` 也可以。
- **保险措施：** 固定在 torch 2.7 上导出；导出后在一个干净的新进程里用 `torch.jit.load` 加载并逐元素比对输出（`bl-export` 已有自检）。如果能拿到评测端的 torch 版本，再用那个版本做一次加载测试。

### Gaps
- 没有找到 PyTorch 官方的版本发布说明，无法确认弃用具体是在哪个 release note 里宣布的。上面的时间线是从各版本文档页和源码标签推断的。
- 运行时警告的类别：WebFetch 摘要说 v2.10.0 用的是 `DeprecationWarning`、main 用的是 `FutureWarning`。这一点经小模型转述，**未逐字核实**。两者区别在于 DeprecationWarning 默认只在 `__main__` 中显示。
- 没有实测"2.7 导出的 TorchScript 能否被 2.10+ 加载"。

## 7. 力矩饱和与目标越界惩罚在 Isaac Lab 中怎么算

### Takeaway
`ArticulationData.computed_torque` 是执行器模型输出的未裁剪力矩，`applied_torque` 是裁剪后实际写进仿真的力矩。Isaac Lab 自带的 `mdp.applied_torque_limits` 就是 Σ|applied − computed|，即"超出上限的那部分需求力矩"。但源码注明它只对**显式执行器**有效。我们的 T1 用的是 `BoosterDelayedPDActuator`（继承 `DelayedPDActuator`，属于显式执行器），并且重写了 `_clip_effort`，实现随转速下降的力矩上限，所以这个函数可以直接用，还能把速度相关的饱和也算进去。Isaac Lab 没有"目标角越界"的内置奖励，需要用 `joint_pos_target` 和 `soft_joint_pos_limits` 自己写；内置的 `mdp.joint_pos_limits` 惩罚的是**实测**关节位置超出软限位。

### Cited Findings
- `ArticulationData` 文档原文：`computed_torque`："Joint torques computed from the actuator model (before clipping) … It is exposed for users who want to inspect the computations inside the actuator model. For instance, to penalize the learning agent for a difference between the computed and applied torques."（第 331–336 行）；`applied_torque`："Joint torques applied from the actuator model (after clipping). These torques are set into the simulation, after clipping the computed_torque based on the actuator model."（第 339–344 行）；`joint_pos_target`："For an implicit actuator model, the targets are directly set into the simulation. For an explicit actuator model, the targets are used to compute the joint torques"（第 303–309 行）；`joint_pos_limits` 是 (num_instances, num_joints, 2) 的 [lower, upper]（第 382 行）；`joint_effort_limits`（第 391 行）；`soft_joint_pos_limits` 按 `soft_joint_pos_limit_factor` 从区间中心收缩得到（第 398 行起）。— [articulation_data.py#L300-L410](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/assets/articulation/articulation_data.py#L300-L410)
- `mdp.applied_torque_limits` 原文（第 233–249 行）：注释 "Currently, this only works for explicit actuators since we manually compute the applied torques. For implicit actuators, we currently cannot retrieve the applied torques from the physics engine."；实现是 `torch.sum(torch.abs(asset.data.applied_torque[:, ids] - asset.data.computed_torque[:, ids]), dim=1)`，源码里还留着 `# TODO: We need to fix this to support implicit joints.`。— [rewards.py#L233-L249](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/mdp/rewards.py#L233-L249)
- `mdp.joint_pos_limits`（第 189–203 行）：`out_of_limits = -(q - soft_lower).clip(max=0) + (q - soft_upper).clip(min=0)`，对关节求和，用的是**实测** `joint_pos`。同文件还有 `joint_vel_limits`（第 206 行起）。— [rewards.py#L189-L203](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/mdp/rewards.py#L189-L203)
- `ImplicitActuator`：PD 由 PhysX 隐式积分，"it computes the approximate torques for the actuated joint since PhysX does not expose this quantity explicitly"；`compute()` 里 `computed_effort = K_p·e_pos + K_d·e_vel + τ_ff`，`applied_effort = _clip_effort(computed_effort)`，注释 "store approximate torques for reward computation"（actuator_pd.py 第 36–53、120–142 行）。`IdealPDActuator` 则真的把 `applied_effort` 写回 `control_action.joint_efforts`（第 193–198 行）。基类的 `_clip_effort` 是 `torch.clip(effort, -effort_limit, effort_limit)`（actuator_base.py 第 372–381 行）。`Articulation` 每步把各执行器的 `computed_effort` 和 `applied_effort` 拷进 `_data.computed_torque` 和 `_data.applied_torque`（articulation.py 第 1900–1901 行）。— [actuator_pd.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/actuators/actuator_pd.py)；[actuator_base.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/actuators/actuator_base.py)；[articulation.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/assets/articulation/articulation.py)（第 136 行注释两边都核对过，其余行号只在安装副本核对）
- 动作裁剪：`ActionTermCfg.clip: dict[str, tuple] | None`，注释 "Clip range for the action (dict of regex expressions)"（manager_term_cfg.py 第 97 行）；`JointAction` 在第 176 行对处理后的动作做 `torch.clamp`。— [manager_term_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/managers/manager_term_cfg.py)；[joint_actions.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/mdp/actions/joint_actions.py)（只在安装副本核对）
- 我们的执行器（服务器仓库 `assets/robots/actuator.py` 第 13–52 行）：`class BoosterDelayedPDActuator(DelayedPDActuator)`，说明是 "Delayed PD actuator with speed-dependent torque clipping"；`_clip_effort` 计算 `tau_linear = tau_max * (v_max - |q̇|) / (v_max - v_knee)`，再 clamp 到 [0, tau_max]，`return torch.clip(effort, -max_effort, max_effort)`。各型号的 `effort_limit` 有 68.0、76.0、38.3、98.8 等（第 185–245 行）。（服务器仓库源码）
- legged_gym 系的对应函数：`_reward_torque_limits = sum((|τ| − τ_lim·soft_torque_limit).clip(min=0))`（legged_gym 第 868–870 行；Booster t1.py 第 681–686 行）；Booster 的 `torque_tiredness = sum(min((τ/τ_lim)², 1))`（第 688–690 行）。— 见第 3 条链接

### Inferences
- **力矩饱和惩罚（推荐写法）：** 直接用 `mdp.applied_torque_limits`。它的量纲是 N·m，各关节上限从 38 到 99 N·m 不等，同一权重对小关节（手臂）偏弱。更稳妥的是自定义一个归一化版本：`sum(|τ_computed − τ_applied| / τ_max_j)`，或者 `sum(relu(|τ_computed| / τ_max_j(q̇) − 1))`。这样权重是无量纲的，"−0.02…−0.1 每秒"的区间才有意义。因为执行器有延迟，`computed_torque` 是用延迟后的目标算的，惩罚会滞后于动作几步。
- **目标角越界惩罚（Isaac Lab 无内置）：** 示例实现（未运行验证）：
  ```python
  def joint_target_out_of_limits(env, asset_cfg=SceneEntityCfg("robot_0")):
      asset = env.scene[asset_cfg.name]
      tgt = asset.data.joint_pos_target[:, asset_cfg.joint_ids]
      lim = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
      over = (tgt - lim[..., 1]).clamp(min=0.0) + (lim[..., 0] - tgt).clamp(min=0.0)
      return over.sum(dim=1)  # rad；可再除以 (upper - lower) 归一化
  ```
  奖励在一步的全部物理子步之后才计算，此时 `joint_pos_target` 是本步最后写入的目标（延迟之前的命令值）。如果在 `ActionTermCfg.clip` 里把动作裁到限位以内，这个惩罚就永远是 0，PD 也不会再推着关节去顶限位。这是另一种做法：用硬约束替代惩罚，但策略会感受不到边界，梯度信息也随之消失。
- **两项惩罚会重叠。** 目标越过限位时，关节顶在限位上，PD 误差持续存在，力矩跟着饱和；所以目标越界惩罚和力矩饱和惩罚会同时触发。建议先只上一项，用"饱和占比"和"越界占比"这两个日志指标判断是否还需要第二项。
- **隐式执行器的局限：** 如果以后改用 `ImplicitActuator`，`computed_torque` 和 `applied_torque` 只是用 PD 公式估算的近似值，与 PhysX 实际施加的力矩可能不一致，这时 `applied_torque_limits` 的读数不可信。

### Gaps
- `DelayedPDActuator` 的延迟缓冲对 `computed_torque` 的具体时序影响，没有逐行核对。
- 没有找到在人形任务中实际使用 `applied_torque_limits` 的公开配置及其权重：`isaaclab_tasks` 里没有任何任务启用它，legged_gym 系的 `torque_limits` 在检查过的人形配置里也都是 0 或未配置。
