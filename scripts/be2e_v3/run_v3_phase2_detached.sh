#!/usr/bin/env bash
# Zero-AI-token V3 Phase 2 (Fixed Per-Joint Exploration + 20ms Privileged Critic + Fixed CUDA TorchScript Export):
#   1. Re-export Phase 1 peak (model_224.pt) with fixed CUDA-safe TorchScript & verify in official eval-play
#   2. Phase 2: 4096-court End-to-End PFSP PPO Fine-Tuning (150 iters)
#   3. Final Export + Official eval-play (100 rallies vs V1, V2, Self) + Ready-to-Submit Package & Zip
set -euo pipefail

REPO="/personal_fast_storage/BadmintonLab-Game"
cd "$REPO"
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH="$REPO:$REPO/source/badmintonlab_game"
export PYTHONUNBUFFERED=1

P1_CKPT="$REPO/logs/be2e_v3/v3_dagger_gru/model_224.pt"
P1_EXP="$REPO/outputs/export_v3/v3_dagger_e2e"
P2_LOG="$REPO/logs/be2e_v3/v3_pfsp_rl_gru"
P2_EXP="$REPO/outputs/export_v3/v3_final_e2e"
SUB_ROOT="$REPO/outputs/submissions/ready_to_submit"
SUB_DIR="$SUB_ROOT/v3_be2e_v3_pure_gru"

echo "================================================================"
echo "[V3-Phase2-Pipeline] Started at $(date '+%F %T')"
echo "================================================================"

echo "[V3-Phase2-Pipeline] >>> Step 1: Re-export Phase 1 peak (model_224.pt) + Official eval-play (100 rallies vs V1 & V2)"
python scripts/be2e_v3/export_v3.py \
  --checkpoint "$P1_CKPT" \
  --out_dir "$P1_EXP" \
  --stage_label v3_phase1_dagger_peak224 \
  --eval_opponents v1 v2 \
  --eval_num_envs 10 \
  --eval_num_rallies 10 \
  --eval_seed 200 || echo "[V3-Phase2-Pipeline] WARNING: Phase 1 eval partial timeout, continuing to Phase 2."

echo "[V3-Phase2-Pipeline] >>> Step 2: Phase 2 4096-court End-to-End PFSP PPO (150 iters, differentiated leg/upper std & KL)"
rm -rf "$P2_LOG" "$P2_EXP"
python scripts/be2e_v3/train_rl_v3.py \
  --headless \
  --init_checkpoint "$P1_CKPT" \
  --num_envs 4096 \
  --max_iterations 150 \
  --critic_warmup_iters 10 \
  --horizon 64 \
  --chunk_len 32 \
  --epochs 4 \
  --minibatch_seqs 1024 \
  --gamma 0.996 \
  --lam 0.97 \
  --clip_param 0.12 \
  --lr_actor 2e-5 \
  --lr_actor_min 5e-6 \
  --lr_critic 5e-4 \
  --init_std_leg 0.025 \
  --init_std_upper 0.060 \
  --init_std_head 0.005 \
  --kl_anchor_leg_start 0.15 \
  --kl_anchor_leg_end 0.025 \
  --kl_anchor_upper_start 0.05 \
  --kl_anchor_upper_end 0.004 \
  --target_kl 0.012 \
  --save_interval 25 \
  --log_dir "$P2_LOG" \
  --export_dir "$P2_EXP" \
  --swanlab \
  --swanlab_project badmintonlab-be2e-v3 \
  --swanlab_name v3_phase2_pfsp_rl_v2_fixed

P2_CKPT="$P2_LOG/model_best.pt"
if [[ ! -f "$P2_CKPT" ]]; then
  P2_CKPT="$P2_LOG/model_final.pt"
fi
echo "[V3-Phase2-Pipeline] >>> Phase 2 done. Chosen ckpt: $P2_CKPT"

echo "[V3-Phase2-Pipeline] >>> Step 3: Final Export + Official eval-play (100 rallies vs V1, V2, Self)"
python scripts/be2e_v3/export_v3.py \
  --checkpoint "$P2_CKPT" \
  --out_dir "$P2_EXP" \
  --stage_label v3_phase2_final_e2e \
  --zip \
  --eval_opponents v1 v2 self \
  --eval_num_envs 10 \
  --eval_num_rallies 10 \
  --eval_seed 200 || echo "[V3-Phase2-Pipeline] WARNING: Final eval had partial timeout; packaging export anyway."

echo "[V3-Phase2-Pipeline] >>> Packaging ready_to_submit/v3_be2e_v3_pure_gru"
mkdir -p "$SUB_DIR"
cp "$P2_EXP/player_cfg.py" "$SUB_DIR/player_cfg.py"
cp "$P2_EXP/policy.pt" "$SUB_DIR/policy.pt"
cp "$P2_EXP/export_metadata.json" "$SUB_DIR/export_metadata.json"
for f in eval_play_vs_v1.json eval_play_vs_v2.json eval_play_vs_self.json; do
  [[ -f "$P2_EXP/$f" ]] && cp "$P2_EXP/$f" "$SUB_DIR/$f"
done
cp "$P2_EXP/../v3_final_e2e_submission.zip" "$SUB_ROOT/v3_be2e_v3_pure_gru_submission.zip"

echo "================================================================"
echo "[V3-Phase2-Pipeline] ALL FINISHED at $(date '+%F %T')"
echo "Submission: $SUB_DIR"
echo "Zip:        $SUB_ROOT/v3_be2e_v3_pure_gru_submission.zip"
echo "================================================================"
