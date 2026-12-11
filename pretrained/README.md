# 预训练模型（开箱即用）

本目录收录了最终交付并经官方 `eval-play`（`1 ms × 20` 物理步长）全量验证的两套独立模型包。每套模型均包含完全自包含的 TorchScript 模型（`policy.pt`）与官方配置文件（`player_cfg.py`），**不依赖本仓库的任何训练源码**，可直接复制到官方评测环境运行。

## 文件清单与 SHA-256 校验

| 模型目录 | 用途 | `policy.pt` 大小 | `policy.pt` SHA-256（前 16 位） | `player_cfg.py` SHA-256（前 16 位） |
| :--- | :--- | :---: | :---: | :---: |
| `ranking/` | **竞技对战模型**（Ranking） | 2.82 MB | `ff726d18a50f1438` | `dcdc5b3739b0bd0e` |
| `selfplay/` | **8 分自对弈专项模型** | 2.68 MB | `f95ebdda48f50bcd` | `dcdc5b3739b0bd0e` |

两套模型的 `player_cfg.py` 完全一致，支持自动识别放入的是 `player0_cfg.py` 还是 `player1_cfg.py`，无需手动修改 `SIDE` 变量。

## 在官方 `eval-play` 中直接运行

假设官方评测仓库（本仓库 `upstream-play` 分支对应环境）位于 `EVAL_PLAY_DIR`：

```bash
CFG_DIR="$EVAL_PLAY_DIR/source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game"

# 示例 1：运行自对弈模型（双方均使用 pretrained/selfplay）
cp pretrained/selfplay/player_cfg.py "$CFG_DIR/player0_cfg.py"
cp pretrained/selfplay/player_cfg.py "$CFG_DIR/player1_cfg.py"

python "$EVAL_PLAY_DIR/scripts/rsl_rl/play.py" \
  --player0_checkpoint "$(pwd)/pretrained/selfplay/policy.pt" \
  --player1_checkpoint "$(pwd)/pretrained/selfplay/policy.pt" \
  --num_envs 16 --headless

# 示例 2：运行竞技对战模型（ranking 对阵 selfplay，或 ranking 镜像对打）
cp pretrained/ranking/player_cfg.py "$CFG_DIR/player0_cfg.py"
cp pretrained/selfplay/player_cfg.py "$CFG_DIR/player1_cfg.py"

python "$EVAL_PLAY_DIR/scripts/rsl_rl/play.py" \
  --player0_checkpoint "$(pwd)/pretrained/ranking/policy.pt" \
  --player1_checkpoint "$(pwd)/pretrained/selfplay/policy.pt" \
  --num_envs 32 --headless
```

## 实测表现摘要（官方 `eval-play`，`1 ms × 20`）

- **`selfplay` 无超时 16 场自对弈**：16/16 场地连打 120.0 秒零断球，单场连拍 `100–110` 拍（中位数 `102.5` 拍、均值 `103.62` 拍、累计 `1,658` 拍零失误），0 违例、0.0% 摔倒，8/8 满分。
- **`ranking` 全历史车轮战（17 个检查点、1,088 局）**：全程 `0` 发球超高、`0` 连击、摔倒仅 2 次（`0.18%`）；对前代 `V1`–`V8` 合计 **435:77（85.0%）**，对 `V8` **61:3（95.3%）**，对 `selfplay` **54:10（84.4%）**，自身镜像 **30:28（51.7%）**。
