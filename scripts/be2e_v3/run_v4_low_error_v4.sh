#!/usr/bin/env bash
# Round-4 Strong Anti-Error ("只要不失误就行") Phase-2 V3 RL upgrade from V4 (iter 799):
#   Prioritizes driving total unforced errors (own_net + own_out + own_onside + fall + foul)
#   as close to zero as possible while keeping active returns via strong safe-corridor contact rewards:
#   - Wide safe corridor: net clearance >= 0.24 m, sideline inset >= 0.45 m (|y| <= 2.14 m),
#     baseline inset >= 0.40 m (x <= 6.30 m)
#   - Strong zero-delay contact shaping: +0.14 clean legal in-bounds shot (capped at 8 hits/rally),
#     -0.25 net/out/own-side contact penalties
#   - Strong terminal unforced-error penalties (-0.25 out/net, -0.22 own_side, -0.80 foul, -1.2 fall + void_win_on_fall)
#   - Zero upper-body KL tether + wider upper exploration (std_upper=0.068) so strokes freely shift
#     away from sidelines & net tape; model_best selection directly penalizes own_unforced (weight=1.5)
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE_ROOT=$(cd -- "$REPO_ROOT/.." && pwd)

source "$WORKSPACE_ROOT/activate.sh"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES

RUN_TAG=${1:-v4_low_error_v4}
RESUME_CKPT=${RESUME_CKPT:-"$REPO_ROOT/logs/be2e_v3/v3_709_upgrade_v1/model_final.pt"}
MAX_ITERS=${MAX_ITERS:-960}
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
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_709_upgrade_v1/model_best.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_709_upgrade_v1/model_final.pt" \
  --num_envs "$NUM_ENVS" --seed 144 --max_iterations "$MAX_ITERS" \
  --resume_critic_warmup_iters 6 \
  --horizon 256 --chunk_len 32 --epochs 3 --minibatch_seqs 512 \
  --lr_actor 8e-6 --lr_actor_min 2e-6 --lr_actor_max 1.5e-5 --override_lr_on_resume \
  --init_std_leg 0.024 --init_std_upper 0.068 --override_std_on_resume \
  --target_kl 0.012 \
  --ref_anchor_mode resume --ref_refresh_interval 25 \
  --kl_anchor_leg_start 0.0003 --kl_anchor_leg_end 0.00005 \
  --kl_anchor_upper_start 0.0 --kl_anchor_upper_end 0.0 \
  --frac_self 0.15 --frac_hist 0.15 --frac_v2 0.45 --frac_v1 0.25 \
  --win_reward 1.0 --void_win_on_fall \
  --fault_penalty -0.80 --out_penalty -0.25 --net_penalty -0.25 --own_side_landing_penalty -0.22 \
  --fall_penalty -1.2 \
  --clean_shot_bonus 0.14 --clean_shot_max_hits 8 \
  --shot_net_margin_m 0.24 --shot_net_margin_coef -0.25 \
  --shot_side_margin_m 0.45 --shot_base_margin_m 0.40 --shot_out_margin_coef -0.25 \
  --shot_own_side_coef -0.25 \
  --eval_own_err_weight 1.5 \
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
