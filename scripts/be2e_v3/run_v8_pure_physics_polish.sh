#!/usr/bin/env bash
# Round-8 Pure-Physics Polish: consolidate V7's +14.2% wide-BH defense & H2H dominance
# over V6 while recovering pure-V2 win rate and trimming net/out unforced errors.
#
# Key differences vs V7 (run_v6_grpo_cf_v7.sh):
#   - 100% pure physics: FRAC_COACH=0 (no coach buff), GRPO_CF_INTERVAL=0
#   - Opponent mix: 50% pure V2 / 25% hist (includes V6 & V7) / 15% self / 10% V1
#   - Short low-LR polish (40 iters, 3 warmup + 37 PPO updates, lr=2.2e-6..3.2e-6, std=0.020/0.045)
#   - Permanent KL anchor to v7_final (ref_refresh_interval=0) to preserve wide-BH gains
#   - Surgical mid-way net/out margin polish (net_m=0.28/-0.42, net_pen=-0.34, out_pen=-0.26)
#     while keeping wide_bh_save_bonus=0.22 and miss_prox_bh_mult=1.5 completely intact.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE_ROOT=$(cd -- "$REPO_ROOT/.." && pwd)

source "$WORKSPACE_ROOT/activate.sh"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_TAG=${1:-v8_polish_v7}
RESUME_CKPT=${RESUME_CKPT:-"$REPO_ROOT/logs/be2e_v3/v7_reward_grpo_v7/model_final.pt"}
RESUME_WARMUP=${RESUME_WARMUP:-3}
MAX_ITERS=${MAX_ITERS:-1560}
NUM_ENVS=${NUM_ENVS:-512}
SEED=${SEED:-152}
LR_ACTOR=${LR_ACTOR:-2.2e-6}
LR_ACTOR_MAX=${LR_ACTOR_MAX:-3.2e-6}
INIT_STD_LEG=${INIT_STD_LEG:-0.020}
INIT_STD_UPPER=${INIT_STD_UPPER:-0.045}

FRAC_SELF=${FRAC_SELF:-0.15}
FRAC_HIST=${FRAC_HIST:-0.25}
FRAC_V2=${FRAC_V2:-0.50}
FRAC_COACH=${FRAC_COACH:-0.0}
FRAC_V1=${FRAC_V1:-0.10}

LOG_DIR="$REPO_ROOT/logs/be2e_v3/$RUN_TAG"
EXPORT_DIR="$LOG_DIR/export"

mkdir -p "$LOG_DIR"

python -u scripts/be2e_v3/train_rl_v3.py \
  --headless --device cuda:0 \
  --init_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_dagger_gru/model_224.pt" \
  --resume "$RESUME_CKPT" \
  --v1_checkpoint "$REPO_ROOT/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v5_forehand_low_error_v5_mon/model_best.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v5_v2_netmargin_v6/model_1309.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v5_v2_netmargin_v6/model_final.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v7_reward_grpo_v7/model_best.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v7_reward_grpo_v7/model_final.pt" \
  --num_envs "$NUM_ENVS" --seed "$SEED" --max_iterations "$MAX_ITERS" \
  --resume_critic_warmup_iters "$RESUME_WARMUP" \
  --horizon 256 --chunk_len 32 --epochs 3 --minibatch_seqs 512 \
  --lr_actor "$LR_ACTOR" --lr_actor_min 1.0e-6 --lr_actor_max "$LR_ACTOR_MAX" --override_lr_on_resume \
  --init_std_leg "$INIT_STD_LEG" --init_std_upper "$INIT_STD_UPPER" --override_std_on_resume \
  --target_kl 0.005 \
  --ref_anchor_mode resume --ref_refresh_interval 0 \
  --kl_anchor_leg_start 0.0003 --kl_anchor_leg_end 0.00015 \
  --kl_anchor_upper_start 0.00015 --kl_anchor_upper_end 0.00005 \
  --frac_self "$FRAC_SELF" --frac_hist "$FRAC_HIST" --frac_v2 "$FRAC_V2" \
  --frac_coach "$FRAC_COACH" --frac_v1 "$FRAC_V1" \
  --win_reward 1.0 --void_win_on_fall \
  --fault_penalty -0.80 --out_penalty -0.26 --net_penalty -0.34 --own_side_landing_penalty -0.24 \
  --fall_penalty -1.2 \
  --clean_shot_bonus 0.18 --clean_shot_max_hits 8 \
  --wide_fh_save_bonus 0.14 --wide_bh_save_bonus 0.22 \
  --miss_prox_coef -0.45 --miss_prox_fh_mult 1.2 --miss_prox_bh_mult 1.5 \
  --shot_net_margin_m 0.28 --shot_net_margin_coef -0.42 \
  --shot_side_margin_m 0.30 --shot_base_margin_m 0.28 --shot_out_margin_coef -0.30 \
  --shot_own_side_coef -0.26 \
  --eval_v2_weight 0.85 --eval_own_err_weight 2.0 \
  --tilt_margin_rad 0.52 --tilt_margin_coef -2.5 \
  --height_margin_m 0.49 --height_margin_coef -2.5 \
  --brake_angvel_coef -0.12 \
  --serve_margin_height 1.08 --serve_margin_coef -0.50 \
  --aux_ballistic_coef 0.05 \
  --smooth_coef -0.0001 \
  --enable_saveability_critic --saveability_train_steps 16 --saveability_post_contact_steps 15 \
  --grpo_cf_interval 0 \
  --pre_rollout_steps 150 --eval_resume_baseline --det_eval_interval 10 --det_eval_steps 400 --save_interval 10 \
  --log_dir "$LOG_DIR" \
  --export_dir "$EXPORT_DIR" \
  env.sim.physx.gpu_max_rigid_patch_count=524288 \
  env.sim.physx.gpu_max_rigid_contact_count=8388608 \
  2>&1 | tee "$LOG_DIR/train.log"
