#!/usr/bin/env bash
# Round-5 Forehand Reach + Deeper Low-Error upgrade from V5 (V4_iter959):
#   Directly calibrated from V5 390-rally spatial forensics:
#   1. Right-hand forehand misses (y < -1.0 m) were 38% higher than backhand, with 82% missed by
#      only ~34 cm (pelvis_end_y = -0.62 m vs +0.86 m on backhand):
#      - --wide_fh_save_bonus 0.10, --wide_bh_save_bonus 0.05 (rewards clean wide sideline saves)
#      - --miss_prox_coef -0.25 --miss_prox_fh_mult 1.5 (closes final ~34 cm gap on forehand misses)
#      - Slightly higher leg exploration (std_leg=0.028, light kl_leg=2e-4->5e-5) for lateral sprint reach
#   2. 83% of remaining own_net (6.1%) came from routine low front-center shots (x=-2.08m, z=1.03m),
#      and 71% of remaining own_out (4.7%) flew out the right sideline from routine center shots:
#      - Tightened net clearance margin 0.28 m (-0.40) + net_penalty -0.35
#      - Tightened sideline inset 0.50 m (|y| <= 2.09 m, -0.40) + out_penalty -0.35
#      - Tightened own_side (-0.38 / -0.32) + clean_shot_bonus +0.16 (max 8 hits/rally)
#      - eval_own_err_weight = 2.0 so model_best strongly prefers ultra-low unforced errors
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE_ROOT=$(cd -- "$REPO_ROOT/.." && pwd)

source "$WORKSPACE_ROOT/activate.sh"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES

RUN_TAG=${1:-v5_forehand_low_error_v5}
RESUME_CKPT=${RESUME_CKPT:-"$REPO_ROOT/logs/be2e_v3/v4_low_error_v4_cont/model_959.pt"}
RESUME_WARMUP=${RESUME_WARMUP:-4}
MAX_ITERS=${MAX_ITERS:-1140}
NUM_ENVS=${NUM_ENVS:-512}
LOG_DIR="$REPO_ROOT/logs/be2e_v3/$RUN_TAG"
EXPORT_DIR="$LOG_DIR/export"

exec python -u scripts/be2e_v3/train_rl_v3.py \
  --headless --device cuda:0 \
  --init_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_dagger_gru/model_224.pt" \
  --resume "$RESUME_CKPT" \
  --v1_checkpoint "$REPO_ROOT/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_resume209_local_8lmkgK/model_239.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_fault_rewards_200_w8c3qgqx/model_439.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_fault_rewards_overnight_zlnj51zt/train-620-709/model_709.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_709_upgrade_v1/model_final.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v4_low_error_v4_cont/model_929.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v4_low_error_v4_cont/model_959.pt" \
  --num_envs "$NUM_ENVS" --seed 146 --max_iterations "$MAX_ITERS" \
  --resume_critic_warmup_iters "$RESUME_WARMUP" \
  --horizon 256 --chunk_len 32 --epochs 3 --minibatch_seqs 512 \
  --lr_actor 7.5e-6 --lr_actor_min 1.5e-6 --lr_actor_max 1.4e-5 --override_lr_on_resume \
  --init_std_leg 0.028 --init_std_upper 0.064 --override_std_on_resume \
  --target_kl 0.012 \
  --ref_anchor_mode resume --ref_refresh_interval 25 \
  --kl_anchor_leg_start 0.0002 --kl_anchor_leg_end 0.00005 \
  --kl_anchor_upper_start 0.0 --kl_anchor_upper_end 0.0 \
  --frac_self 0.15 --frac_hist 0.15 --frac_v2 0.45 --frac_v1 0.25 \
  --win_reward 1.0 --void_win_on_fall \
  --fault_penalty -0.80 --out_penalty -0.35 --net_penalty -0.35 --own_side_landing_penalty -0.32 \
  --fall_penalty -1.2 \
  --clean_shot_bonus 0.16 --clean_shot_max_hits 8 \
  --wide_fh_save_bonus 0.10 --wide_bh_save_bonus 0.05 \
  --miss_prox_coef -0.25 --miss_prox_fh_mult 1.5 \
  --shot_net_margin_m 0.28 --shot_net_margin_coef -0.40 \
  --shot_side_margin_m 0.50 --shot_base_margin_m 0.40 --shot_out_margin_coef -0.40 \
  --shot_own_side_coef -0.38 \
  --eval_own_err_weight 2.0 \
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
