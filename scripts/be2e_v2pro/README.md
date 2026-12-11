# 核心训练、蒸馏、导出与评测脚本

本目录包含训练、蒸馏、导出与评测最终两套交付模型（[`pretrained/ranking/`](../../pretrained/ranking/) 与 [`pretrained/selfplay/`](../../pretrained/selfplay/)）所需的全部入口脚本：

- `train_2a_pro.py`：第一阶段——训练 12 自由度下半身步法与平衡底盘（原生 `1 ms × 20` 物理）。
- `train_2b_pro.py`：第二阶段——冻结下半身，训练双流一维卷积上半身挥拍与 4 维下肢微调协同网络。
- `train_l2_pro.py`：第三阶段 A——竞技对战 5 Hz 高层战术大脑自博弈训练（历史对手池 + 15 区弱点记忆教练）。
- `distill_coop_brain.py`：第三阶段 B——8 分自对弈纯神经大脑监督学习蒸馏（约 5 秒完成）。
- `export_v2pro.py`：将一、二、三阶段模型统一编译导出为单个自包含 TorchScript 文件（`policy.pt`）与官方 `player_cfg.py`，并自动做数值与换边对称性校验。
- `player_cfg_v2pro.py`：官方 `eval-play` 配置文件模板（支持自动识别 `player0_cfg` / `player1_cfg`）。
- `eval_coop_selfplay_8pt.py`：原生 `1 ms × 20` 物理下的 8 分自对弈专项评测脚本。

完整的安装步骤、复现命令与评测结果请参见根目录 [README.md](../../README.md)。
