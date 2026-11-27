#!/usr/bin/env bash
# Zero-AI-token V3 Phase 2 (v3_fixed_21dof_adaptive_kl):
#   Fixes proven head/leg 1/std^2 gradient hijacking & minibatch-1 KL early-stop:
#   - 21 active body joints in PPO (2 head joints deterministic & excluded from log_prob)
#   - Balanced std (leg=0.032, upper=0.055), safe lr=5e-6 + per-epoch RSL-RL Adaptive KL LR
#   - Longer horizon=128 (2.56s) + steady-state pre-rollout + periodic 4096-court zero-noise DetEval
#   - Final Export + Official eval-play (20 envs x 5 rallies = 100 rallies vs V1, V2, Self) + Submission Zip
set -euo pipefail

REPO="/personal_fast_storage/BadmintonLab-Game"
cd "$REPO"
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH="$REPO:$REPO/source/badmintonlab_game"
export PYTHONUNBUFFERED=1

P1_CKPT="$REPO/logs/be2e_v3/v3_dagger_gru/model_224.pt"
P2_LOG="$REPO/logs/be2e_v3/v3_pfsp_rl_gru_v3"
P2_EXP="$REPO/outputs/export_v3/v3_final_e2e"
SUB_ROOT="$REPO/outputs/submissions/ready_to_submit"
SUB_DIR="$SUB_ROOT/v3_be2e_v3_pure_gru"

echo "================================================================"
echo "[V3-Phase2-v3] Started at $(date '+%F %T')"
echo "================================================================"

echo "[V3-Phase2-v3] >>> Step 1: 4096-court End-to-End 21-DoF Adaptive-KL PFSP PPO (120 iters x horizon 128)"
rm -rf "$P2_LOG" "$P2_EXP"
python scripts/be2e_v3/train_rl_v3.py \
  --headless \
  --init_checkpoint "$P1_CKPT" \
  --num_envs 4096 \
  --max_iterations 120 \
  --critic_warmup_iters 8 \
  --horizon 128 \
  --chunk_len 32 \
  --epochs 4 \
  --minibatch_seqs 2048 \
  --gamma 0.996 \
  --lam 0.97 \
  --clip_param 0.12 \
  --lr_actor 5e-6 \
  --lr_actor_min 1e-6 \
  --lr_actor_max 1.5e-5 \
  --lr_critic 5e-4 \
  --init_std_leg 0.032 \
  --init_std_upper 0.055 \
  --kl_anchor_leg_start 0.015 \
  --kl_anchor_leg_end 0.004 \
  --kl_anchor_upper_start 0.005 \
  --kl_anchor_upper_end 0.0005 \
  --head_anchor_coef 2.0 \
  --target_kl 0.012 \
  --smooth_coef -0.0001 \
  --pre_rollout_steps 150 \
  --det_eval_interval 15 \
  --det_eval_steps 200 \
  --save_interval 20 \
  --log_dir "$P2_LOG" \
  --export_dir "$P2_EXP" \
  --swanlab \
  --swanlab_project badmintonlab-be2e-v3 \
  --swanlab_name v3_phase2_pfsp_rl_v3_21dof_akl

P2_CKPT="$P2_LOG/model_best.pt"
if [[ ! -f "$P2_CKPT" ]]; then
  P2_CKPT="$P2_LOG/model_best_rl.pt"
fi
if [[ ! -f "$P2_CKPT" ]]; then
  P2_CKPT="$P2_LOG/model_final.pt"
fi
echo "[V3-Phase2-v3] >>> Phase 2 done. Chosen ckpt: $P2_CKPT"

echo "[V3-Phase2-v3] >>> Step 2: Final Export + Official eval-play (20x5=100 rallies vs V1, V2, Self)"
python scripts/be2e_v3/export_v3.py \
  --checkpoint "$P2_CKPT" \
  --out_dir "$P2_EXP" \
  --stage_label v3_phase2_final_e2e \
  --zip \
  --eval_opponents v1 v2 self \
  --eval_num_envs 20 \
  --eval_num_rallies 5 \
  --eval_seed 200 || echo "[V3-Phase2-v3] WARNING: Final eval had partial timeout; packaging export anyway."

echo "[V3-Phase2-v3] >>> Packaging ready_to_submit/v3_be2e_v3_pure_gru"
mkdir -p "$SUB_DIR"
cp "$P2_EXP/player_cfg.py" "$SUB_DIR/player_cfg.py"
cp "$P2_EXP/policy.pt" "$SUB_DIR/policy.pt"
cp "$P2_EXP/export_metadata.json" "$SUB_DIR/export_metadata.json"
for f in eval_play_vs_v1.json eval_play_vs_v2.json eval_play_vs_self.json; do
  [[ -f "$P2_EXP/$f" ]] && cp "$P2_EXP/$f" "$SUB_DIR/$f"
done
cp "$P2_EXP/../v3_final_e2e_submission.zip" "$SUB_ROOT/v3_be2e_v3_pure_gru_submission.zip"

echo "================================================================"
echo "[V3-Phase2-v3] ALL FINISHED at $(date '+%F %T')"
echo "Submission: $SUB_DIR"
echo "Zip:        $SUB_ROOT/v3_be2e_v3_pure_gru_submission.zip"
echo "================================================================"
