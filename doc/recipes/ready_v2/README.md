# ready_v2：手臂输入折算 + 脚本接管右臂（Stage 1.5 第二版）

`ready_v1` 失败的原因：从 `model_3200` 出发微调 150 轮，手臂始终没抬起来（右臂误差 0.909 rad），步法还好。
离线诊断（`arm_bias_probe.py`）说明问题主要在**输入耦合**：Stage 1 里右臂一直停在同一个姿势，
所以跟右臂有关的输入（关节角、上一帧动作、两帧历史、球拍位置和法线）实际上是常数。
网络的腿部输出就跟这些"常数"绑在了一起。手臂一抬，这些输入跑出训练分布，步法立刻崩
（硬抬手臂：到位率 0%，跌倒 15.5%）。

本版同时用两个办法：

1. **① 折算起点**（`make_armbias.py` + `make_conjugate.py`，不训练，只改两个偏置）：
   - 把最后一层右臂 4 个输出的偏置平移 `(ready_q − mean_q) / 0.5`，让手臂平均目标从侧举姿势挪到架拍姿势；
   - 再把第一层偏置减去 `W0[:, 列] · Δobs[列]`。`Δobs` 是抬臂前后右臂相关输入的平均变化，
     让网络"看到"的平均输入和原来一样。
   - 离线 S1b 结果（overshoot 1.5）：到位率 0% → 70.7%，跌倒 15.5% → 4.1%，手臂已经在架拍位置。
2. **② 脚本接管右臂**（`be2e/arm_sweep.py`，环境 `T1-Be2e-LocoReady-v0`）：
   - 40% 的回合由环境驱动右臂 4 个关节，在"架拍姿势（带 ±0.15 rad 噪声）"和"姿势库里随机一个姿势"之间往返。
   - 姿势库 512 个，从 3 万个候选里用 URDF 正运动学筛出：从架拍姿势到该姿势的整条直线路径（41 个点）上，
     前臂、手、球拍都不碰躯干、头、左臂、腿，也不低于离地约 0.22 m。
   - 每段用最小加加速度曲线，40% 是 0.1–0.2 s 的快挥，其余 0.3–0.8 s，峰值角速度不超过 20 rad/s。
   - 被接管的回合里，策略输出的 4 个右臂动作不进 PPO 比率（`action_mask` 观测组 → `masked_log_prob`），
     也不算架拍奖励、力矩、动作变化率和软限位惩罚。腿部照常学习，所以步法是在手臂真实乱动（有反作用力）时练的。

## 验收（`stage1_ready_gate`）

`eval_s1b.py --gate_key stage1_ready_gate` 会跑两遍冻结的 S1b：

- **普通一遍**：和以前完全一样（姿势库用独立随机数发生器，普通一遍不消耗全局随机数），
  不退步线对齐 `model_3200`：速度 ≥ 0.52、到位率 ≥ 78%、稳定率 ≥ 80%、跌倒 ≤ 1.5%、球拍触地 ≤ 0.5%、右臂误差 ≤ 0.35 rad。
- **手臂乱动一遍**：所有回合都由环境接管右臂，结果放在报告的 `arm_sweep` 下。门槛见下表。

| 手臂乱动时 | 门槛 | 依据 |
|---|---|---|
| 到位率 | ≥ 70% | 把 `model_3200` 的右臂输入钉在平时均值（网络"看不见"手臂动）时是 73.4% |
| 限时到位且稳定率 | ≥ 68% | 同上 71.3% |
| 跌倒率 | ≤ 3% | 同上 2.4% |

意思是：手臂乱动时，步法至少要和"假装没看见手臂"的 `model_3200` 差不多好。
门槛比参考值低 2–3 个百分点，S1b 约 500 条指令的抽样误差大约是 ±2 个百分点。

## 基线（训练前，S1b，overshoot 1.5）

| 模型 | 遍 | 速度 m/s | 到位率 | 稳定率 | 跌倒率 | 右臂误差 rad |
|---|---|---|---|---|---|---|
| `model_3200` | 普通 | 0.542 | 82.05% | 84.86% | 0.79% | 0.946 |
| `model_3200` | 手臂乱动 | 0.574 | 3.31% | 0.58% | 72.03% | — |
| `model_3200`，右臂输入钉住 | 普通 | 0.510 | 78.33% | 80.05% | 3.38% | 0.903 |
| `model_3200`，右臂输入钉住 | 手臂乱动 | 0.521 | 73.35% | 71.26% | 2.40% | — |
| 折算后（ready_v2 起点） | 普通 | 0.548 | 70.68% | 72.68% | 4.08% | 0.207 |
| 折算后（ready_v2 起点） | 手臂乱动 | 0.548 | 35.68% | 29.46% | 61.98% | — |

- `model_3200` 普通一遍和以前的数字逐位一致，说明新代码没有改动原评测。
- 手臂一动，`model_3200` 几乎全倒。但把右臂相关的 37 个输入钉在平时均值后，同样的手臂运动只让到位率掉约 9 个百分点、
  跌倒多 1.6 个百分点。所以崩溃几乎全是网络对没见过的手臂输入反应过度（输入耦合），不是手臂真的把机器人拽倒。
- 钉住输入的评测脚本：`tmp/diag/armsweep/eval_blind.py`（`BLIND_OBS=<探针 JSON>`，只用于诊断）。
- 手臂乱动那一遍的"右臂误差"是脚本轨迹离架拍姿势的距离，不是策略的，所以不列。

## 复现

```bash
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH=$PWD/source/badmintonlab_game
# 1. 量 model_3200 的右臂平均姿势和平均观测（S1b 场景，0.5 s 后、未摔倒的样本）
python doc/recipes/ready_v2/arm_bias_probe.py --headless \
    --checkpoint logs/rsl_rl/t1_be2e/2026-11-20_23-51-05_s1_polish/model_3200.pt \
    --output tmp/diag/armbias/probeobs_model_3200.json
# 2. 平移右臂输出偏置
python doc/recipes/ready_v2/make_armbias.py tmp/diag/armbias/model_3200_armbias.pt
# 3. 量平移后的平均观测，再折算第一层偏置
python doc/recipes/ready_v2/arm_bias_probe.py --headless \
    --checkpoint tmp/diag/armbias/model_3200_armbias.pt --output tmp/diag/armbias/probeobs_armbias.json
python doc/recipes/ready_v2/make_conjugate.py
# 4. 建流水线（s1_polish 产物 = 折算后的 checkpoint），再启动
python doc/recipes/ready_v2/seed_pipeline_ready_v2.py ready_v2
python scripts/be2e/pipeline.py --name ready_v2 --swanlab_project badmintonlab-be2e-v2
```

已核对 `make_armbias.py` 的输出和存档的 `model_3200_armbias.pt` 逐位相同。

| 文件 | sha256 |
|---|---|
| `tmp/diag/armbias/model_3200_armbias.pt` | `4a92fbe13f5c4c9c7961f0987357b04564753dc208d7cec7f6dd1f7976ea8afb` |
| `tmp/diag/armbias/model_3200_armconj_joints_racket.pt`（流水线起点） | `33182c3e0c674801ad03997a47c0e8c666daa5ad2eadfded2cd5d78b21c27ccb` |

## 训练

- 流水线 `ready_v2`：`s1_ready`（`T1-Be2e-LocoReady-v0`，32768 环境，1 ms × 20，std 档 `stroke`，
  预算 300 轮，每 25 轮验收一次），通过后自动进入 `s2a_fast`。
- 先只训练价值网络（解释方差连续 2 次 ≥ 0.85，最多 30 轮），之后策略网络再用 15 轮线性升学习率。

