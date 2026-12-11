# BadmintonLab-Game：Booster T1 人形机器人羽毛球控制系统

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.7](https://img.shields.io/badge/PyTorch-2.7-EE4C2C.svg)](https://pytorch.org/)
[![Isaac Lab 2.3.2](https://img.shields.io/badge/Isaac_Lab-2.3.2-76B900.svg)](https://isaac-sim.github.io/IsaacLab/)

本仓库是 Booster T1 人形机器人在 Isaac Lab 仿真环境中打羽毛球的完整训练、导出与评测代码。主分支（`main`）只保留了训练、导出和评测最终两套交付模型真正用到的源码、资产和预训练模型；全部早期代际与历史探索记录均完整保留在仓库的其余历史分支中。

整个系统运行在官方要求的 `1 ms` 物理仿真步长下（每 20 步物理仿真输出一次控制指令，即 50 Hz 控制频率），最终导出为单个独立的 TorchScript 模型文件（`policy.pt`）和一份自包含的环境配置文件（`player_cfg.py`），可以直接放入官方评测环境 `eval-play` 运行，不依赖仓库里的任何源码。

---

## 仿真对战演示（官方 `eval-play`，`1 ms × 20` 原生物理）

| 竞技对战：`Ranking (红)` vs `V8_Baseline (蓝)` | 8 分自对弈：`Selfplay_A (红)` vs `Selfplay_B (蓝)` |
| :---: | :---: |
| ![竞技对战演示：Ranking vs V8](assets/demo_ranking_vs_v8.gif) | ![8 分自对弈演示：Selfplay 连续多拍](assets/demo_selfplay.gif) |
| 多拍主动调动得分（64 局胜率 **95.3%**，0 违例 0 摔倒） | 柔和连拍不断球（16 场连打 120 秒全存活，**100–110 拍**） |

---

## 我们交付了哪两套模型？

为了同时在**竞技对战排名（Ranking）**和**8 分自对弈评测**两个场景下拿到最好的表现，我们基于同一套底层运动控制能力，训练了两个风格不同的高层战术大脑，并直接随仓库提供开箱即用的预训练文件（位于 [`pretrained/`](pretrained/README.md)，合计仅 5.5 MB）：

1. **竞技对战模型（[`pretrained/ranking/`](pretrained/ranking/)）**
   - **目标**：在真实双人对战中尽可能赢球。
   - **特点**：大脑通过大规模自博弈强化学习训练而成，能够根据对手站位主动调动四个角落、控制球速与弧度、补齐左右手防守短板，同时在救极限球时保持身体平衡。
   - **官方 `eval-play`（`1 ms × 20`）全量实测成绩**：
     - **发球可靠性**：左右半场共 256 次发球 **256 / 256（100.0%）界内**，零发球超高、零连击、零出界。
     - **对全部 17 个历史检查点车轮战（每对手左右半场各 32 局，共 1,088 局）**：全程 **0 次发球超高、0 次连击**，摔倒仅 2 次（`0.18%`），自身镜像对打 **30:28（51.7%）**（无左右半场偏置）。
     - **对前代 `V1`–`V8` 全面压制**：8 个历史版本合计 **435 胜 : 77 负（85.0%，0 摔倒）**，其中对前代最强端到端基线 `V8` 打出 **61:3（95.3%）**，对前代分层基线 `V2` **57:7（89.1%）**，对 `selfplay` 模型 **54:10（84.4%）**。

2. **8 分自对弈专项模型（[`pretrained/selfplay/`](pretrained/selfplay/)）**
   - **目标**：两台相同机器人自己和自己对打时，发球稳、回球准、能连续对拉很多拍并且动作平稳不摔倒，稳定拿满 8 分自对弈评测的所有得分项。
   - **特点**：与竞技对战模型采用**完全一样的纯神经网络架构**（没有任何手写规则替代大脑）。不同之处在于，它的大脑通过监督学习训练，专门学习发出合法、过网余量充足的球，并把每一拍柔和地回向对手容易接住的中场区域。
   - **官方 `eval-play`（`1 ms × 20`）无超时实测成绩**（16 块场地，120 秒仿真上限）：
     - **发球可靠性**：左右半场共 256 次发球 **256 / 256（100.0%）界内**。
     - **连续对打能力**：**16 / 16 块场地连打整整 120.0 秒全部未断球**，单场连续无失误拍数为 **100–110 拍**（中位数 **102.5 拍**、均值 **103.62 拍**，16 场累计连打 **1,658 拍零失误**）。
     - **稳定性与得分**：全程 **0 违例、0.0% 摔倒**（机身 p95 倾角仅 `23.7°`），8 项自对弈评分全部 `100.0%` 达成（**8 / 8 满分**）。

### 官方 `eval-play` 对战成绩一览（`ranking` vs 关键历史版本，各 64 局）

| 对手版本 | 比分 (W:L) | 决胜胜率 | Side 0 | Side 1 | 平均拍数 (最高) | 摔倒 (我/敌) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V1_iter75`（初代 19 项观测） | 50 : 14 | **78.1%** | 28:4 | 22:10 | 1.25 (5) | 0 / 5 |
| `V2_iter175`（前代分层基线） | 57 : 7 | **89.1%** | 30:2 | 27:5 | 2.77 (8) | 0 / 0 |
| `V3_pure_gru`（初代纯 GRU） | 56 : 8 | **87.5%** | 29:3 | 27:5 | 2.98 (7) | 0 / 7 |
| `V4_iter799` | 47 : 17 | **73.4%** | 27:5 | 20:12 | 2.09 (5) | 0 / 0 |
| `V5_iter959` | 51 : 13 | **79.7%** | 27:5 | 24:8 | 2.34 (6) | 0 / 2 |
| `V6_iter1359` | 56 : 8 | **87.5%** | 28:4 | 28:4 | 1.89 (6) | 0 / 5 |
| `V7_iter1519` | 57 : 7 | **89.1%** | 30:2 | 27:5 | 2.28 (6) | 0 / 5 |
| `V8_iter1559`（前代最强端到端） | 61 : 3 | **95.3%** | 30:2 | 31:1 | 2.44 (8) | 0 / 4 |
| `selfplay`（本代自对弈模型） | 54 : 10 | **84.4%** | 25:7 | 29:3 | 1.89 (4) | 0 / 0 |
| `ranking` 自身镜像（对称校验） | 30 : 28 | **51.7%** | 15:16 | 15:12 | 4.80 (15) | 1 / 0 |

---

## 整体架构与网络设计

直接用一个庞大的端到端网络从零同时学“看球、想战术、跑位、挥拍、保持平衡”很容易陷入局部最优，而且每次改战术都要重新学走路。因此，我们把打羽毛球自然拆成**四个分工明确、依次传递指令的模块**，总参数量约 **67.3 万**（`selfplay` 版约 **63.9 万**），单步 GPU 推理仅需约 `3 ms`。

### 1. 推理时的完整数据流（从传感器观测到 23 个关节动作）

```mermaid
flowchart LR
    Obs["115 维环境观测<br/>自己、对手和羽毛球"] --> Canon["统一左右半场坐标"]
    Canon --> Ball["看懂来球<br/>预测球路，选择击球点"]
    Canon --> Tactic["决定战术<br/>打向哪里，回到哪里"]
    Ball --> Body["控制身体<br/>挥拍、跑位与平衡"]
    Tactic --> Body
    Body --> Action["输出 23 个关节动作"]
```

图中只保留主流程。各模块的网络层数、运行频率和参数规模在下面分别说明。

### 2. 每一层到底在做什么？为什么要这样拆？

- **换边坐标统一**：机器人可能会被分配到球场左侧，也可能在右侧。推理最开始就会把右侧的观测绕球场中心旋转 180 度，让网络永远以为“自己在左半场、面向右半场进攻”。这样神经网络不需要分别学两边的打法，天生保证换边后表现一模一样。
- **物理弹道预判与连续击球点规划（无参数物理模块）**：羽毛球的空气阻力和重力规律是确定不变的，没必要让神经网络花大量算力硬背抛物线。这个模块负责做两件纯物理的事：第一，提前算出这颗球会不会自己飞出界或下网，如果明确出界就直接提醒机器人放球回位；第二，在 `0.35 m ~ 2.00 m` 的连续高度范围内帮机器人挑出当前最容易打到的击球点，并把击球前后 5 个时间点的球路整理成一条局部轨迹，交给上半身网络去挥拍。
- **高层战术大脑（5 Hz，约 8.8 万参数）**：人打羽毛球不需要每 0.02 秒就重新决定“这球打前场还是后场”，每 0.2 秒（5 Hz）做一次战术判断已经足够。大脑网络是一个三层全连接网络（`ranking` 为 `76 → 256 → 256 → 6`，`selfplay` 为 `76 → 256 → 128 → 6`，均带 LayerNorm），它看到双方最近一段时间的跑动趋势和羽毛球来势，只输出高层次的决策：**想把球打到对面哪里、用平抽还是高远球、打完以后准备退回哪里防守，以及这颗球要不要接**。
- **上半身挥拍与手脚配合网络（50 Hz，约 30.0 万参数）**：这个网络包含两条信息通路。一条通路用两层一维卷积专门读入击球点附近 5 帧的羽毛球飞行轨迹，感受来球的速度和下坠弧度；另一条通路把这些球路特征和机器人自身的关节、球拍状态拼在一起，经过 `512 → 256 → 128` 的多层感知机，同时输出 **9 个上半身关节动作**（决定怎么挥拍）和 **4 个给下半身的微调偏置**（前后左右最多 `±0.90 m`、转身最多 `±95°`、高度微调 `±10 cm`）。这 4 个微调量很关键：它允许上半身在挥拍时主动招呼下半身侧身让出击球空间、或者下蹲救低球，真正实现手脚配合。
- **下半身步法与平衡网络（50 Hz，约 28.5 万参数）**：专门管双腿的 12 个关节。它只听两个简单的要求——“跑到指定坐标并面向指定角度”、“把身体重心控制在指定高度”。不管上半身怎么猛烈挥拍，也不管突然急停或变向，下半身网络负责自己稳住重心、迈出流畅步法、不摔倒。

---

## 两套模型是如何一步步训练出来的？

因为上下分层清晰，我们可以按“先学走路 → 再学挥拍 → 最后学打比赛”的顺序分阶段训练，每个阶段目标单一、收敛很快，而且底层运动能力可以同时复用到两套模型上。

```mermaid
flowchart TD
    Legs["第一阶段<br/>训练腿部运动与平衡"] --> Strike["第二阶段<br/>训练挥拍与手脚配合"]
    Strike --> Ranking["竞技模型<br/>通过自博弈学习比赛策略"]
    Strike --> Coop["自对弈模型<br/>通过监督学习练习稳定配合"]
    Ranking --> Export["分别导出<br/>policy.pt + player_cfg.py"]
    Coop --> Export
```

两套模型共用前两阶段训练出的身体控制能力，最后只训练不同的战术大脑。

### 为什么竞技对战大脑能越打越强？

在第三阶段 A 训练竞技对战大脑时，只让机器人跟“当前自己”打很容易出现偏科（比如双方都只打正手，反手永远练不到）。我们在自博弈里加入了两套配合机制：

1. **历史版本对手池（占 70% 对局）**：训练过程中会定期把大脑的快照存进历史对手池。每一轮都会优先多抽那些“当前模型胜率还不够高”的历史版本来对打，确保机器人学会新战术的同时，不会退化到打不过以前的自己。
2. **弱点狙击记忆教练（占 30% 对局）**：另外三成球场里，对手是一位专门挑毛病的教练。教练会把球场划分成 15 个区域，实时统计机器人最近在哪些区域漏球最多、是不是习惯偏左或偏右站位，然后有针对性地把球回向机器人最难接的区域（并给教练施加符合物理速度上限的精度辅助，避免教练自己频频失误）。在这套机制下，模型在 150 轮训练里把左右手防守差距从 `18.8` 个百分点一路压到了 `5.1` 个百分点。

---

## 快速开始：开箱即用

### 1. 环境安装

本仓库运行在官方指定版本的仿真环境下：

- **Python**：3.11
- **PyTorch**：2.7
- **仿真平台**：Isaac Lab 2.3.2 / Isaac Sim 5.1.0

在已安装 Isaac Lab 的 Python 虚拟环境中，以可编辑模式安装本仓库核心包：

```bash
python -m pip install -e source/badmintonlab_game
```

### 2. 直接运行随仓库提供的预训练模型

无需重新训练，直接复制 [`pretrained/ranking/`](pretrained/ranking/) 或 [`pretrained/selfplay/`](pretrained/selfplay/) 里的 `player_cfg.py` 与 `policy.pt` 即可在官方 `eval-play`（对应本仓库 `upstream-play` 分支）中运行，详细命令与 SHA-256 校验见 [`pretrained/README.md`](pretrained/README.md)。

### 3. 运行单元测试与代码检查

```bash
pytest tests/ -q
ruff check scripts source tests pretrained
```

---

## 代码目录说明

主分支已经做过严格清理，只保留预训练交付物和训练、导出、评测这两套模型真正用到的源码与资产：

```text
BadmintonLab-Game/
├── LICENSE                                     # BSD 3-Clause 开源协议
├── assets/                                     # README 展示动图（竞技对战与自对弈官方实测录屏）
├── pretrained/                                 # 开箱即用的最终预训练模型与配置（ranking & selfplay）
│   ├── ranking/{policy.pt, player_cfg.py}      # 竞技对战模型（2.82 MB）
│   ├── selfplay/{policy.pt, player_cfg.py}     # 8 分自对弈专项模型（2.68 MB）
│   └── README.md                               # 直接评测命令与 SHA-256 校验表
├── robots/T1/                                  # Booster T1 机器人模型文件（URDF 与 3D 网格）
├── scripts/
│   ├── be2e_v2pro/                             # 全部核心训练、蒸馏、导出与评测入口脚本
│   │   ├── train_2a_pro.py                     # 第一阶段：下半身步法与平衡训练
│   │   ├── train_2b_pro.py                     # 第二阶段：上半身挥拍与手脚配合训练
│   │   ├── train_l2_pro.py                     # 第三阶段 A：竞技对战大脑自博弈训练
│   │   ├── distill_coop_brain.py               # 第三阶段 B：8 分自对弈大脑监督学习
│   │   ├── export_v2pro.py                     # 打包导出单个独立的 policy.pt 与 player_cfg.py
│   │   ├── player_cfg_v2pro.py                 # 官方 eval-play 配置文件模板
│   │   └── eval_coop_selfplay_8pt.py           # 1 ms 原生 8 分自对弈专项评测脚本
│   └── rsl_rl/                                 # 训练命令行参数解析与控制台日志工具
├── source/badmintonlab_game/badmintonlab_game/
│   ├── assets/                                 # 球场与 Booster T1 机器人、电机延迟定义
│   ├── be2e_v2pro/                             # 本架构核心代码（弹道规划、网络、奖励、教练、导出）
│   ├── be2e_v2/ & be2e/ & skill/               # 复用的底层物理、观测构造、PPO 算法与工具库
│   └── tasks/                                  # Isaac Lab 仿真环境与双人裁判注册
└── tests/                                      # 20 项纯 CPU/CUDA 单元测试（数值一致性、对称性、教练等）
```

---

## 从头复现与导出命令

### 1. 第一阶段：训练下半身运动底盘（约 450 轮）

```bash
python scripts/be2e_v2pro/train_2a_pro.py --headless \
  --num_envs 16384 --max_iterations 450 \
  --log_dir logs/v2pro/s1_2a_1ms
```

### 2. 第二阶段：冻结下半身，训练上半身挥拍与手脚配合（约 550 轮）

```bash
python scripts/be2e_v2pro/train_2b_pro.py --headless \
  --stage2a_checkpoint logs/v2pro/s1_2a_1ms/model_449.pt \
  --num_envs 8192 --max_iterations 550 \
  --log_dir logs/v2pro/s2_2b_pro_1ms
```

### 3A. 第三阶段 A：训练竞技对战大脑（Ranking，150 轮）

```bash
python scripts/be2e_v2pro/train_l2_pro.py --headless \
  --stage2a_checkpoint logs/v2pro/s1_2a_1ms/model_449.pt \
  --stage2b_checkpoint logs/v2pro/s2_2b_pro_1ms/model_549.pt \
  --phase selfplay \
  --coach_fraction 0.30 --coach_assist_alpha 0.72 --coach_max_assist_speed 28.0 \
  --serve_fault_penalty 0.35 \
  --num_envs 8192 --max_iterations 150 \
  --log_dir logs/v2pro/s4_l2_pro_1ms_final
```

### 3B. 第三阶段 B：训练 8 分自对弈纯神经大脑（约 5 秒）

```bash
python scripts/be2e_v2pro/distill_coop_brain.py \
  --output logs/v2pro/s4_l2_coop_bc/model_coop_bc.pt
```

### 4. 导出官方提交文件（`policy.pt` + `player_cfg.py`）

导出脚本会自动把所有模块（换边对称、弹道计算、战术大脑、上下半身网络）编译进一个独立的 TorchScript 文件，并自动校验导出前后的输出误差与 180 度换边对称误差（要求均为 `0.00e+00`）：

```bash
# 导出竞技对战模型（Ranking）
python scripts/be2e_v2pro/export_v2pro.py \
  --stage2a_checkpoint logs/v2pro/s1_2a_1ms/model_449.pt \
  --stage2b_checkpoint logs/v2pro/s2_2b_pro_1ms/model_549.pt \
  --brain_checkpoint logs/v2pro/s4_l2_pro_1ms_final/model_149.pt \
  --v_reach 1.70 \
  --output outputs/submissions/ranking/policy.pt

# 导出 8 分自对弈专项模型
python scripts/be2e_v2pro/export_v2pro.py \
  --stage2a_checkpoint logs/v2pro/s1_2a_1ms/model_449.pt \
  --stage2b_checkpoint logs/v2pro/s2_2b_pro_1ms/model_549.pt \
  --brain_checkpoint logs/v2pro/s4_l2_coop_bc/model_coop_bc.pt \
  --v_reach 1.70 \
  --output outputs/submissions/selfplay/policy.pt
```

### 5. 8 分自对弈专项评测

```bash
python scripts/be2e_v2pro/eval_coop_selfplay_8pt.py \
  --num_courts 64 --num_rallies 128 \
  --models Selfplay=pretrained/selfplay/policy.pt
```

---

## 仓库全部分支说明（共 24 个分支）

为了完整保留项目从早期探索到最终交付的演进过程，远端共保留 **24 个分支**（下表省略 `origin/` 前缀）。除核心分支 `main` 和官方参考 `upstream-play` 外，其余分支均用于存档历史代际、机制实验或早期开发快照；名称含 `wip` 的分支仅为当时未提交工作区的历史快照，**不代表训练已通过验收**。

### 1. 核心分支（2 个）

| 分支 | 说明 |
| :--- | :--- |
| `main` | **当前主分支（推荐使用）**。包含两套最终交付模型的完整训练、蒸馏、导出、测试源码以及开箱即用的 `pretrained/` 预训练权重。 |
| `upstream-play` | **官方评测基线**。提供双机器人对战、计分裁判以及 `player_cfg.py` + TorchScript 提交接口，并将物理步长统一为 1 ms，供正式评测复现。 |

### 2. 历史模型代际演进（5 个）

| 分支 | 关键技术与历史位置 |
| :--- | :--- |
| `archive/main-legacy-skill` | 最早的技能库分层方案：把移动、停稳、发球和挥拍拆开训练，先模仿运动学参考起步，再尝试规划器接球、无球训练与联合强化学习（当时尚未完成多拍与官方部署）。 |
| `archive/v1-v2-be2e-hierarchical` | **V1 分层基线**：50 Hz 全身低层控制 + 5 Hz 五维战术高层，利用数值弹道推演来球，并与历史快照在真实物理中自博弈。分支名沿用了早期叫法，实际仅含 V1（见下方说明）。 |
| `archive/main-origin-20261128` | **V1 / V2 / V3 汇总里程碑**：V2 拆分为下肢底盘、上肢挥拍加下肢微调、残差修正与战术模块；V3 通过在线模仿 V2 教师蒸馏为单一循环网络（GRU），再接非对称评分网络与对手池自博弈。 |
| `archive/main-v6-e2e-gru` | **V4–V6 单 GRU 连续迭代**：V4 强化弹道安全余量并降低非受迫失误，V5 补强正手大角度救球，V6 集中算力攻克 V2，并附带多代对战录制脚本。 |
| `archive/exp-v7-v8-failure-rewind` | **V7 / V8 失败回放与 V9 诊断研究**：从失球前状态分支尝试不同动作并间隔复习；V7 并行评估动作分支并加入可救球评分与教练陪练，V8 关闭分支回放回到纯物理小步精调；另保存 V9 多教师与多维度诊断脚本。 |

### 3. 专项机制与性能优化实验（3 个）

| 分支 | 实验内容与结论 |
| :--- | :--- |
| `archive/exp-bwf-short-serve` | 羽毛球短发球线规则实验：首拍发球未越过距网 1.98 m 短发球线时判发球方失分，并约束战术网络的发球落点；普通回合网前小球不受影响。 |
| `archive/exp-outcome-selfplay-grpo` | 基于 V8 的整回合结果导向策略优化（GRPO）试点：以胜 +1、负 −1、超时 0 训练并比较同起点四个随机分支。六轮后对共同对手为新版 67/128、原版 68/128，**未证明稳定变强**。 |
| `perf/isaac-training-20261109` | Isaac 训练内循环性能优化：用 Warp 把关节控制与速度限矩合并到 GPU 执行，减少 GPU/CPU 同步并复用观测。16,384 环境短测中吞吐提升 **12.0%** 且逐状态对照一致（仅加速运行，不改变算法本身）。 |

### 4. 早期基础管线、整合与 WIP 归档快照（14 个）

| 分支 | 历史内容说明 |
| :--- | :--- |
| `archive/footwork-speed-20261116` | 早期单机步法与动作模仿：训练机器人按来球时限到位、停稳和回中，引入 T1 动作片段做对抗式动作模仿，含早期导出与评测脚本。 |
| `archive/footwork-speed-wip-20261116` | 上述步法实验的未提交快照：仅首次提前到位且减速后才给奖，避免高速冲过目标也得分，并把来球飞行时间收紧至原课程约 80%。 |
| `archive/training-perf-20261116` | 早期训练管线的性能工作基点：打通 1 ms 物理、自动续训和主动稳态恢复（尚未包含后续 Warp 内循环优化）。 |
| `archive/training-perf-wip-20261116` | 性能优化与严格站立课程混合快照：保存延迟缓冲、融合关节控制与限矩、性能基准、接触审计与回归测试。 |
| `integration/isaac-perf-main-20261109` | 早期持续任务框架与分阶段重训队列的整合快照，记录了长期站立课程尚未通过独立审查的阻断结论。 |
| `archive/training-perf-main-merge-wip-20261116` | 在上述整合代码上移植 Warp 融合控制、延迟缓冲与观测复用的未提交快照，非独立模型代际。 |
| `pipeline-v4-next` | 早期严格稳态准备课：进入受扰恢复前要求倾角不超过 5°、双足各有至少 3 N 接触力并稳站最长 120 秒，附带接触轨迹审计。 |
| `archive/pipeline-v4-next-wip-20261116` | 严格站立课程上的性能与执行器改动未提交快照。 |
| `doc-reorg` | 早期代码与文档重构：加入自适应选课、局部课程分数、自动续训、原地触球入门与共享球碰撞材质，并分类整理历史文档。 |
| `worktree-fix-pipeline-gaps` | 早期训练管线的接口与语义修复：修正严格击球与恢复命令，打通 206 维 `player_cfg` 导出评测接口并补全单测。 |
| `legacy-v4r2-main-20261112` | 早期 Pipeline v4 R2 主线：引入公开人形行走奖励、步态时钟与速度跟踪，加入步法教师行为克隆及放过出界球处理。 |
| `v4r2-staged-training-20261113` | Pipeline v4 R2 分阶段实验（**不是后来的单 GRU 比赛模型 V4**）：含双线训练、固定开球验收、目标点步法、挥拍搜索与诊断脚本。 |
| `play-train-20261116` | 官方比赛规则下的单学习者早期训练：仅训练 player 0，由规划器提供 11 维球拍命令，另含球拍碰撞实测与出球动力学分析。 |
| `archive/main-before-badmintonlab-20261118` | `play-train` 后续的 `a_move` 主线：扩展到走位与多高度击球，围绕动作发现、稳定协同与恢复奖励做单变量对照与快路径验证。 |

### 两套容易混淆的历史命名说明

- **早期 Pipeline v4 不等于后来的比赛模型 V4**：`pipeline-v4-next`、`legacy-v4r2-main-20261112`、`v4r2-staged-training-20261113` 属于早期课程管线；单 GRU 比赛模型 V4–V6 的代码在 `archive/main-v6-e2e-gru`。
- **`archive/v1-v2-be2e-hierarchical` 不是完整的 V1 + V2 快照**：该分支实际只包含 V1 代码，真正的 V2、V3 代码与代际汇总在 `archive/main-origin-20261128`。

---

## 开源协议与致谢

- 本项目采用 [BSD 3-Clause License](LICENSE) 开源。
- 仿真环境与任务注册框架基于 [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 及官方双人评测基线（见 `upstream-play` 分支），机器人模型采用 Booster T1 23 自由度人形机器人 URDF 与网格资产。
