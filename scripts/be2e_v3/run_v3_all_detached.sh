#!/usr/bin/env bash
# Zero-AI-token fully autonomous V3 Pure End-to-End Single-GRU pipeline:
#   Phase 1b (Resume 4096-court Online DAgger Polish: 150 -> 250 iters) ->
#   Phase 1 Official Eval (timeout-safe) ->
#   Phase 2 (4096-court Recurrent PFSP PPO: 150 iters) ->
#   Final Official Eval (vs V1, vs V2, Self, timeout-safe) ->
#   Ready-to-submit package + zip.
set -euo pipefail

REPO="/personal_fast_storage/BadmintonLab-Game"
cd "$REPO"
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH="$REPO:$REPO/source/badmintonlab_game"
export PYTHONUNBUFFERED=1

P1_LOG="$REPO/logs/be2e_v3/v3_dagger_gru"
P1_EXP="$REPO/outputs/export_v3/v3_dagger_e2e"
P2_LOG="$REPO/logs/be2e_v3/v3_pfsp_rl_gru"
P2_EXP="$REPO/outputs/export_v3/v3_final_e2e"
SUB_ROOT="$REPO/outputs/submissions/ready_to_submit"
SUB_DIR="$SUB_ROOT/v3_be2e_v3_pure_gru"

echo "================================================================"
echo "[V3-Pipeline] Resumed at $(date '+%F %T')"
echo "================================================================"

echo "[V3-Pipeline] >>> Phase 1b: Resume 4096-court DAgger Pure-Student Polish (150 -> 250 iters)"
python scripts/be2e_v3/train_dagger.py \
  --headless \
  --resume "$P1_LOG/model_149.pt" \
  --num_envs 4096 \
  --max_iterations 250 \
  --chunk_len 32 \
  --epochs 4 \
  --minibatch_seqs 1024 \
  --lr 5e-4 \
  --lr_min 3e-5 \
  --hidden_dim 256 \
  --beta_warmup_iters 6 \
  --beta_decay_end_iter 30 \
  --norm_freeze_iter 22 \
  --strike_weight 2.0 \
  --save_interval 25 \
  --log_dir "$P1_LOG" \
  --export_dir "$P1_EXP" \
  --swanlab \
  --swanlab_project badmintonlab-be2e-v3 \
  --swanlab_name v3_phase1b_dagger_polish

P1_CKPT="$P1_LOG/model_best.pt"
if [[ ! -f "$P1_CKPT" ]]; then
  P1_CKPT="$P1_LOG/model_final.pt"
fi
echo "[V3-Pipeline] >>> Phase 1b done. Chosen ckpt: $P1_CKPT"

echo "[V3-Pipeline] >>> Phase 1 Official eval-play (timeout-safe 480s per matchup)"
python scripts/be2e_v3/export_v3.py \
  --checkpoint "$P1_CKPT" \
  --out_dir "$P1_EXP" \
  --stage_label v3_phase1_dagger \
  --eval_opponents v1 v2 \
  --eval_num_envs 10 \
  --eval_num_rallies 10 \
  --eval_seed 200 || echo "[V3-Pipeline] WARNING: Phase 1 eval returned non-zero, continuing to Phase 2."

echo "[V3-Pipeline] >>> Phase 2: 4096-court End-to-End PFSP PPO Fine-Tuning (150 iters)"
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
  --lr_actor 8e-5 \
  --lr_actor_min 2e-5 \
  --lr_critic 5e-4 \
  --init_std 0.12 \
  --kl_anchor_start 0.04 \
  --kl_anchor_end 0.008 \
  --save_interval 25 \
  --log_dir "$P2_LOG" \
  --export_dir "$P2_EXP" \
  --swanlab \
  --swanlab_project badmintonlab-be2e-v3 \
  --swanlab_name v3_phase2_pfsp_rl_gru256

P2_CKPT="$P2_LOG/model_best.pt"
if [[ ! -f "$P2_CKPT" ]]; then
  P2_CKPT="$P2_LOG/model_final.pt"
fi
echo "[V3-Pipeline] >>> Phase 2 done. Chosen ckpt: $P2_CKPT"

echo "[V3-Pipeline] >>> Final Export + Official eval-play (vs V1, V2, Self, timeout-safe)"
python scripts/be2e_v3/export_v3.py \
  --checkpoint "$P2_CKPT" \
  --out_dir "$P2_EXP" \
  --stage_label v3_phase2_final_e2e \
  --zip \
  --eval_opponents v1 v2 self \
  --eval_num_envs 10 \
  --eval_num_rallies 10 \
  --eval_seed 200 || echo "[V3-Pipeline] WARNING: Final eval had partial timeout; packaging export anyway."

echo "[V3-Pipeline] >>> Packaging ready_to_submit/v3_be2e_v3_pure_gru"
mkdir -p "$SUB_DIR"
cp "$P2_EXP/player_cfg.py" "$SUB_DIR/player_cfg.py"
cp "$P2_EXP/policy.pt" "$SUB_DIR/policy.pt"
cp "$P2_EXP/export_metadata.json" "$SUB_DIR/export_metadata.json"
for f in eval_play_vs_v1.json eval_play_vs_v2.json eval_play_vs_self.json; do
  [[ -f "$P2_EXP/$f" ]] && cp "$P2_EXP/$f" "$SUB_DIR/$f"
done
cp "$P2_EXP/../v3_final_e2e_submission.zip" "$SUB_ROOT/v3_be2e_v3_pure_gru_submission.zip"

echo "================================================================"
echo "[V3-Pipeline] ALL FINISHED at $(date '+%F %T')"
echo "Submission: $SUB_DIR"
echo "Zip:        $SUB_ROOT/v3_be2e_v3_pure_gru_submission.zip"
echo "================================================================"
