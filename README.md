# BadmintonLab-Game (`V2-Pro`)

Booster T1 人形羽毛球机器人 **V2-Pro 四级严格无环分层策略**（原生 `1 ms × 20` 物理，50 Hz 控制），支持一键训练、蒸馏与导出官方 `eval-play` 合规的单文件 TorchScript 模型（`policy.pt` + `player_cfg.py`），同时覆盖两套核心交付模型：

1. **Ranking 对战模型（`v2pro_ranking`）**：5 Hz `HL76-LNMLP` 战术大脑 + AlphaStar 式 PFSP 历史联赛 + 升级版 5 模式弱点狙击记忆教练（15 分区条件失分记忆 + 横纵反偏科蹲守 + 物理限速精度助力）。
2. **8 分自对弈专项模型（`v2pro_coop_selfplay`）**：与 Ranking 版完全同构的 `HL76-LNMLP` 纯神经大脑（零硬编码规则大脑），通过监督蒸馏学入高弧居中合作连拍指令，官方原生 `eval-play` 实测 8/8 满贯（100% 合法发球、中位 17 拍、0.00% 跌倒）。

---

## 环境要求

必须使用 **Isaac Lab 2.3.2** 和 **Isaac Sim 5.1.0**：

- Python 3.11 / PyTorch 2.7
- Isaac Lab 2.3.2 / Isaac Sim 5.1.0

```bash
python -m pip install -e source/badmintonlab_game
```

---

## V2-Pro 架构概览（总参数 672.8K，180° 换边对称误差 `0.00e+00`）

```text
原始 115-D 观测 ──▶ 180° 换边规范化
  ├──▶ [L0-前] 客观 RK4 弹道扫描 + 界外/下网自动放球闸门 (50 Hz，无参数)
  ├──▶ [L2 战术大脑] HL76-LNMLP (76→256→256→6，88.1K，5 Hz)
  │       输出：目标落点 (tx, ty)、击球弧度 arc、回位中心 (hx, hy)、击球开关
  ├──▶ [L0-后] 0.35~2.00 m 连续最优截击 + 0.35 s 末段锁存 + 5×7 局部轨迹带 + 联动弓步高度
  ├──▶ [L1-2B 上半身] 双流 1D-Conv + LN-MLP (300.0K，50 Hz) -> 9 上半身关节 + 4 下半身偏置
  └──▶ [L1-2A 下半身] LN-MLP (160→512→256→256→12，284.7K，50 Hz) -> 官方 23-D 关节目标
```

### 核心代码布局
- `source/badmintonlab_game/badmintonlab_game/be2e_v2pro/`：V2-Pro 核心模块（连续截击 `continuous_intercept.py` + Triton 加速、双流网络 `networks.py`、Stage 2A/2B 极简奖励与环境、Stage 4 自博弈环境 `selfplay_v2pro_env.py`、弱点狙击记忆教练 `adaptive_coach.py`、单文件 TorchScript 推理策略 `stage4_v2pro_policy.py`）。
- `scripts/be2e_v2pro/`：全流程训练、蒸馏、导出与评测脚本。
- `tests/test_v2pro_*.py`：20 项纯 CPU/CUDA 数值一致性、对称性、教练记忆、奖励体检与导出单测。

---

## 训练与导出流程

### 1. Stage 1：下半身 12-DoF 运动底盘 (`2A-Pro`)
```bash
python scripts/be2e_v2pro/train_2a_pro.py --headless \
  --num_envs 16384 --max_iterations 450 --log_dir logs/v2pro/s1_2a_1ms
```

### 2. Stage 2：上半身挥拍 + 4D 手脚协同 (`2B-Pro`)
```bash
python scripts/be2e_v2pro/train_2b_pro.py --headless \
  --stage2a_checkpoint logs/v2pro/s1_2a_1ms/model_449.pt \
  --num_envs 8192 --max_iterations 550 --log_dir logs/v2pro/s2_2b_pro_1ms
```

### 3. Stage 4A：Ranking 终极自博弈大脑（PFSP + 30% 升级版横纵弱点记忆教练）
```bash
python scripts/be2e_v2pro/train_l2_pro.py --headless \
  --stage2a_checkpoint logs/v2pro/s1_2a_1ms/model_449.pt \
  --stage2b_checkpoint logs/v2pro/s2_2b_pro_1ms/model_549.pt \
  --phase selfplay --coach_fraction 0.30 --coach_assist_alpha 0.72 \
  --coach_max_assist_speed 28.0 --serve_fault_penalty 0.35 \
  --num_envs 8192 --max_iterations 150 --log_dir logs/v2pro/s4_l2_pro_1ms_final
```

### 4. Stage 4B：8 分自对弈纯神经大脑（监督蒸馏 `HL76-LNMLP`，~5 秒）
```bash
python scripts/be2e_v2pro/distill_coop_brain.py \
  --output logs/v2pro/s4_l2_coop_bc/model_coop_bc.pt
```

### 5. 导出官方 `eval-play` 合规单文件交付包（`policy.pt` + `player_cfg.py`）
```bash
# 导出 Ranking 版
python scripts/be2e_v2pro/export_v2pro.py \
  --stage2a_checkpoint logs/v2pro/s1_2a_1ms/model_449.pt \
  --stage2b_checkpoint logs/v2pro/s2_2b_pro_1ms/model_549.pt \
  --brain_checkpoint logs/v2pro/s4_l2_pro_1ms_final/model_149.pt \
  --v_reach 1.70 --output outputs/submissions/v2pro_ranking/policy.pt

# 导出 8 分自对弈专项版
python scripts/be2e_v2pro/export_v2pro.py \
  --stage2a_checkpoint logs/v2pro/s1_2a_1ms/model_449.pt \
  --stage2b_checkpoint logs/v2pro/s2_2b_pro_1ms/model_549.pt \
  --brain_checkpoint logs/v2pro/s4_l2_coop_bc/model_coop_bc.pt \
  --v_reach 1.70 --output outputs/submissions/v2pro_coop_selfplay/policy.pt
```

### 6. 8 分自对弈 1ms 专项体检与单元测试
```bash
pytest tests/test_v2pro_*.py -q
python scripts/be2e_v2pro/eval_coop_selfplay_8pt.py --num_courts 64 --num_rallies 128 \
  --models Coop=outputs/submissions/v2pro_coop_selfplay/policy.pt
```

---

## 仓库分支索引

| 分支 | 用途说明 |
|---|---|
| `main` | **当前主线**：V2-Pro 完整工程（Ranking 自博弈 + 8 分自对弈纯神经大脑蒸馏 + 导出 + 评测） |
| `archive/main-v6-e2e-gru` | 原本地 `main` 归档（V3–V6 纯端到端 GRU 时代主线） |
| `archive/main-origin-20261128` | 原远端 `origin/main` 2026-11-28 文档节点归档 |
| `archive/main-legacy-skill` | 早期 Skill 技能库分层主线归档 |
| `archive/v1-v2-be2e-hierarchical` | V1/V2 早期 BE2E 分层基线归档（原 `be2e`） |
| `archive/exp-v7-v8-failure-rewind` | V7/V8 失败回放与反事实探索分支归档（原 `feature/v3-failure-rewind`） |
| `archive/exp-outcome-selfplay-grpo` | 结果导向 GRPO 自博弈探索分支归档（原 `feature/outcome-selfplay-grpo`） |
| `archive/exp-bwf-short-serve` | BWF 发球短线规则实验分支归档（原 `be2e-bwf-serve`） |
