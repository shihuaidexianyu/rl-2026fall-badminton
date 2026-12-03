#!/usr/bin/env bash
# Upgraded Phase-2 V3 RL fine-tuning from model_709.pt:
#   - Unshackles legs from dagger_224 (ref_anchor_mode=resume, gentle KL decay + periodic refresh)
#   - Dense zero-at-ideal pre-fall stability margin (tilt/height/brake angvel) + void_win_on_fall
#   - Removes excessive out/net/own-side surcharges that depressed V2 defensive saves; adds 1.08m serve margin
#   - Rebalances pool to 45% V2 / 20% V1 / 20% self / 15% strong hist, with horizon=256 (5.12s) & epochs=3
#   - Keeps lightweight 4-D physics aux_head supervision on h_t (dropped at TorchScript export)
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE_ROOT=$(cd -- "$REPO_ROOT/.." && pwd)

source "$WORKSPACE_ROOT/activate.sh"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES

RUN_TAG=${1:-v3_709_upgrade_$(date +%Y%m%d_%H%M%S)}
RESUME_CKPT=${RESUME_CKPT:-"$REPO_ROOT/logs/be2e_v3/v3_fault_rewards_overnight_zlnj51zt/train-620-709/model_709.pt"}
MAX_ITERS=${MAX_ITERS:-800}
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
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_fault_rewards_overnight_zlnj51zt/train-530-619/model_619.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_fault_rewards_overnight_zlnj51zt/train-620-709/model_709.pt" \
  --num_envs "$NUM_ENVS" --seed 142 --max_iterations "$MAX_ITERS" \
  --resume_critic_warmup_iters 3 \
  --horizon 256 --chunk_len 32 --epochs 3 --minibatch_seqs 512 \
  --lr_actor 5e-6 --lr_actor_min 1e-6 --lr_actor_max 8e-6 --override_lr_on_resume \
  --init_std_leg 0.025 --init_std_upper 0.048 --override_std_on_resume \
  --target_kl 0.008 \
  --ref_anchor_mode resume --ref_refresh_interval 40 \
  --kl_anchor_leg_start 0.001 --kl_anchor_leg_end 0.0002 \
  --kl_anchor_upper_start 0.0002 --kl_anchor_upper_end 0.0 \
  --frac_self 0.20 --frac_hist 0.15 --frac_v2 0.45 --frac_v1 0.20 \
  --win_reward 1.0 --void_win_on_fall \
  --fault_penalty -0.60 --out_penalty -0.03 --net_penalty -0.02 --own_side_landing_penalty -0.03 \
  --fall_penalty -0.50 \
  --tilt_margin_rad 0.55 --tilt_margin_coef -8.0 \
  --height_margin_m 0.50 --height_margin_coef -4.0 \
  --brake_angvel_coef -0.25 \
  --serve_margin_height 1.08 --serve_margin_coef -0.40 \
  --aux_ballistic_coef 0.05 \
  --smooth_coef -0.0001 \
  --pre_rollout_steps 150 --eval_resume_baseline --det_eval_interval 15 --det_eval_steps 300 --save_interval 10 \
  --log_dir "$LOG_DIR" \
  --export_dir "$EXPORT_DIR" \
  env.sim.physx.gpu_max_rigid_patch_count=524288 \
  env.sim.physx.gpu_max_rigid_contact_count=8388608
