#!/usr/bin/env bash
# Round-6 V2-Specialist + Forehand-Reach + Low-Error upgrade from R5 (iter 1064):
#   Focuses 95% of rollout compute on beating V2-50Hz and strong self/historical play:
#   - Opponent pool: 60% V2 (307 courts) + 20% Self (102) + 15% Hist (77) + 5% V1 (26 anti-forgetting)
#   - Selection metric: --eval_v2_weight 0.85 --eval_own_err_weight 2.0 (prioritizes winV2 + ultra-low ownErr)
#   - Retains all proven R5 zero-delay shot-quality & forehand-reach rewards (net 0.28m/-0.40,
#     side 0.50m/-0.40, own_side -0.38, clean +0.16, wide_fh +0.10 / wide_bh +0.08, miss_prox -0.25 x 1.4)
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE_ROOT=$(cd -- "$REPO_ROOT/.." && pwd)

source "$WORKSPACE_ROOT/activate.sh"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES

RUN_TAG=${1:-v5_v2_specialist_r6}
RESUME_CKPT=${RESUME_CKPT:-"$REPO_ROOT/logs/be2e_v3/v5_forehand_low_error_r5_mon/model_best.pt"}
RESUME_WARMUP=${RESUME_WARMUP:-3}
MAX_ITERS=${MAX_ITERS:-1240}
NUM_ENVS=${NUM_ENVS:-512}
LR_ACTOR=${LR_ACTOR:-7e-6}
LR_ACTOR_MAX=${LR_ACTOR_MAX:-1.4e-5}
INIT_STD_LEG=${INIT_STD_LEG:-0.026}
INIT_STD_UPPER=${INIT_STD_UPPER:-0.060}
NET_PENALTY=${NET_PENALTY:--0.45}
SHOT_NET_MARGIN_M=${SHOT_NET_MARGIN_M:-0.42}
SHOT_NET_MARGIN_COEF=${SHOT_NET_MARGIN_COEF:--0.60}
LOG_DIR="$REPO_ROOT/logs/be2e_v3/$RUN_TAG"
EXPORT_DIR="$LOG_DIR/export"

exec python -u scripts/be2e_v3/train_rl_v3.py \
  --headless --device cuda:0 \
  --init_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_dagger_gru/model_224.pt" \
  --resume "$RESUME_CKPT" \
  --v1_checkpoint "$REPO_ROOT/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_fault_rewards_overnight_zlnj51zt/train-620-709/model_709.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_709_upgrade_r1/model_final.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v4_low_error_r4_cont/model_929.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v4_low_error_r4_cont/model_959.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v5_forehand_low_error_r5_mon/model_1039.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v5_forehand_low_error_r5_mon/model_1059.pt" \
  --num_envs "$NUM_ENVS" --seed 147 --max_iterations "$MAX_ITERS" \
  --resume_critic_warmup_iters "$RESUME_WARMUP" \
  --horizon 256 --chunk_len 32 --epochs 3 --minibatch_seqs 512 \
  --lr_actor "$LR_ACTOR" --lr_actor_min 1.5e-6 --lr_actor_max "$LR_ACTOR_MAX" --override_lr_on_resume \
  --init_std_leg "$INIT_STD_LEG" --init_std_upper "$INIT_STD_UPPER" --override_std_on_resume \
  --target_kl 0.012 \
  --ref_anchor_mode resume --ref_refresh_interval 25 \
  --kl_anchor_leg_start 0.0002 --kl_anchor_leg_end 0.00005 \
  --kl_anchor_upper_start 0.0 --kl_anchor_upper_end 0.0 \
  --frac_self 0.20 --frac_hist 0.15 --frac_v2 0.60 --frac_v1 0.05 \
  --win_reward 1.0 --void_win_on_fall \
  --fault_penalty -0.80 --out_penalty -0.35 --net_penalty "$NET_PENALTY" --own_side_landing_penalty -0.32 \
  --fall_penalty -1.2 \
  --clean_shot_bonus 0.16 --clean_shot_max_hits 8 \
  --wide_fh_save_bonus 0.10 --wide_bh_save_bonus 0.08 \
  --miss_prox_coef -0.25 --miss_prox_fh_mult 1.4 \
  --shot_net_margin_m "$SHOT_NET_MARGIN_M" --shot_net_margin_coef "$SHOT_NET_MARGIN_COEF" \
  --shot_side_margin_m 0.50 --shot_base_margin_m 0.40 --shot_out_margin_coef -0.40 \
  --shot_own_side_coef -0.38 \
  --eval_v2_weight 0.85 --eval_own_err_weight 2.0 \
  --tilt_margin_rad 0.38 --tilt_margin_coef -3.5 \
  --height_margin_m 0.54 --height_margin_coef -3.5 \
  --brake_angvel_coef -0.18 \
  --serve_margin_height 1.08 --serve_margin_coef -0.50 \
  --aux_ballistic_coef 0.05 \
  --smooth_coef -0.0001 \
  --pre_rollout_steps 150 --eval_resume_baseline --det_eval_interval 15 --det_eval_steps 300 --save_interval 10 \
  --log_dir "$LOG_DIR" \
  --export_dir "$EXPORT_DIR" \
  env.sim.physx.gpu_max_rigid_patch_count=524288 \
  env.sim.physx.gpu_max_rigid_contact_count=8388608
