#!/usr/bin/env bash
# Round-7 V6 -> V7: PFSP with VR+ sparring and online saveability scoring.
# Set GRPO_CF_INTERVAL to a positive value to enable vectorized counterfactual training.
#
# Key upgrades over the overnight serial counterfactual prototype:
#   - In-process 512-court vectorized GRPO (64 cases x 8 branches in ~25-35s, zero Isaac restarts)
#   - Online 3-head Saveability Critic (pi/V2/best_frontier) updated every iter (<5ms)
#   - 85% regret-weighted stratified batch + 15% frontier probes + GRPO breakthrough feedback
#   - Exact AR(1) temporally-correlated exploration + fresh R2D2 GRU burn-in for student & ref
#   - 3-tier monotonic V6-aligned returns + 20-step post-contact upright verification
#   - Critic-Free GRPO updates (zero critic/log_std/PFSP-momentum corruption) + dual leg/upper KL anchor
#   - Preserves all V6 golden PFSP hyperparams (lr=5e-6..9e-6, std=0.023/0.052)
#   - NEW: 25% of courts become the opt-in 4-layer Super-V2 coach (target lead + capped smooth
#     kinematic velocity assist + exact inverse-RK4 post-contact aiming into the learner's
#     3x5 weakness heatmap + SaveabilityCritic regret targeting + auto-difficulty governor).
#     Set FRAC_COACH=0.0 to run the plain 4-way PFSP pool with zero coach courts.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE_ROOT=$(cd -- "$REPO_ROOT/.." && pwd)

source "$WORKSPACE_ROOT/activate.sh"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_TAG=${1:-v6_grpo_cf_v7}
RESUME_CKPT=${RESUME_CKPT:-"$REPO_ROOT/logs/be2e_v3/v5_v2_netmargin_v6/model_final.pt"}
RESUME_WARMUP=${RESUME_WARMUP:-3}
MAX_ITERS=${MAX_ITERS:-1520}
NUM_ENVS=${NUM_ENVS:-512}
SEED=${SEED:-151}
LR_ACTOR=${LR_ACTOR:-3.0e-6}
LR_ACTOR_MAX=${LR_ACTOR_MAX:-4.5e-6}
INIT_STD_LEG=${INIT_STD_LEG:-0.023}
INIT_STD_UPPER=${INIT_STD_UPPER:-0.052}
GRPO_CF_INTERVAL=${GRPO_CF_INTERVAL:-10}
GRPO_CF_BRANCHES=${GRPO_CF_BRANCHES:-8}
GRPO_CF_LR=${GRPO_CF_LR:-3.5e-6}
GRPO_CF_AR1_RHO=${GRPO_CF_AR1_RHO:-0.80}
# Super-V2 coach opponent mix: 25% coach / 35% v2 / 20% self / 12% hist / 8% v1
FRAC_SELF=${FRAC_SELF:-0.20}
FRAC_HIST=${FRAC_HIST:-0.12}
FRAC_V2=${FRAC_V2:-0.35}
FRAC_COACH=${FRAC_COACH:-0.25}
FRAC_V1=${FRAC_V1:-0.08}
COACH_INIT_LEVEL=${COACH_INIT_LEVEL:-0.50}
COACH_V_CAP_MIN=${COACH_V_CAP_MIN:-1.95}
COACH_V_CAP_MAX=${COACH_V_CAP_MAX:-2.55}
COACH_AIM_ALPHA=${COACH_AIM_ALPHA:-1.0}
COACH_MAX_AIM_ANGLE_DEG=${COACH_MAX_AIM_ANGLE_DEG:-14.0}
COACH_MAX_AIM_SPEED_REL=${COACH_MAX_AIM_SPEED_REL:-0.22}
COACH_NUM_CANDIDATES=${COACH_NUM_CANDIDATES:-8}
COACH_CHAMPION_FRAC=${COACH_CHAMPION_FRAC:-0.50}
LOG_DIR="$REPO_ROOT/logs/be2e_v3/$RUN_TAG"
EXPORT_DIR="$LOG_DIR/export"

failure_capture_args=()
if (( GRPO_CF_INTERVAL > 0 )); then
  failure_capture_args=(
    --failure_pool_path "$LOG_DIR/failure_pool.pt"
    --failure_capture_courts 48
    --failure_pool_size 384
    --failure_pool_sliding --failure_pool_max_miss_frac 0.45
    --failure_events_per_iter 24
    --failure_max_event_steps 128
    --failure_miss_max_dist 2.5
    --failure_prefix_steps 10
  )
fi

exec python -u scripts/be2e_v3/train_rl_v3.py \
  --headless --device cuda:0 \
  --init_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_dagger_gru/model_224.pt" \
  --resume "$RESUME_CKPT" \
  --v1_checkpoint "$REPO_ROOT/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_709_upgrade_v1/model_final.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v4_low_error_v4_cont/model_959.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v5_forehand_low_error_v5_mon/model_1059.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v5_forehand_low_error_v5_mon/model_best.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v5_v2_netmargin_v6/model_1309.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v5_v2_netmargin_v6/model_final.pt" \
  --num_envs "$NUM_ENVS" --seed "$SEED" --max_iterations "$MAX_ITERS" \
  --resume_critic_warmup_iters "$RESUME_WARMUP" \
  --horizon 256 --chunk_len 32 --epochs 3 --minibatch_seqs 512 \
  --lr_actor "$LR_ACTOR" --lr_actor_min 1.0e-6 --lr_actor_max "$LR_ACTOR_MAX" --override_lr_on_resume \
  --init_std_leg "$INIT_STD_LEG" --init_std_upper "$INIT_STD_UPPER" --override_std_on_resume \
  --target_kl 0.006 \
  --ref_anchor_mode resume --ref_refresh_interval 40 \
  --kl_anchor_leg_start 0.0002 --kl_anchor_leg_end 0.00005 \
  --kl_anchor_upper_start 0.0 --kl_anchor_upper_end 0.0 \
  --frac_self "$FRAC_SELF" --frac_hist "$FRAC_HIST" --frac_v2 "$FRAC_V2" \
  --frac_coach "$FRAC_COACH" --frac_v1 "$FRAC_V1" \
  --enable_coach_buff --coach_init_level "$COACH_INIT_LEVEL" \
  --coach_v_cap_min "$COACH_V_CAP_MIN" --coach_v_cap_max "$COACH_V_CAP_MAX" \
  --coach_aim_alpha "$COACH_AIM_ALPHA" \
  --coach_max_aim_angle_deg "$COACH_MAX_AIM_ANGLE_DEG" \
  --coach_max_aim_speed_rel "$COACH_MAX_AIM_SPEED_REL" \
  --coach_num_candidates "$COACH_NUM_CANDIDATES" \
  --coach_champion_frac "$COACH_CHAMPION_FRAC" \
  --win_reward 1.0 --void_win_on_fall \
  --fault_penalty -0.80 --out_penalty -0.20 --net_penalty -0.25 --own_side_landing_penalty -0.18 \
  --fall_penalty -1.2 \
  --clean_shot_bonus 0.18 --clean_shot_max_hits 8 \
  --wide_fh_save_bonus 0.14 --wide_bh_save_bonus 0.22 \
  --miss_prox_coef -0.45 --miss_prox_fh_mult 1.2 --miss_prox_bh_mult 1.5 \
  --shot_net_margin_m 0.20 --shot_net_margin_coef -0.30 \
  --shot_side_margin_m 0.25 --shot_base_margin_m 0.25 --shot_out_margin_coef -0.25 \
  --shot_own_side_coef -0.20 \
  --eval_v2_weight 0.85 --eval_own_err_weight 2.0 \
  --tilt_margin_rad 0.52 --tilt_margin_coef -2.5 \
  --height_margin_m 0.49 --height_margin_coef -2.5 \
  --brake_angvel_coef -0.12 \
  --serve_margin_height 1.08 --serve_margin_coef -0.50 \
  --aux_ballistic_coef 0.05 \
  --smooth_coef -0.0001 \
  "${failure_capture_args[@]}" \
  --enable_saveability_critic --saveability_train_steps 16 --saveability_post_contact_steps 15 \
  --grpo_cf_interval "$GRPO_CF_INTERVAL" \
  --grpo_cf_branches "$GRPO_CF_BRANCHES" \
  --grpo_cf_epochs 2 \
  --grpo_cf_minibatch_seqs 64 \
  --grpo_cf_lr "$GRPO_CF_LR" \
  --grpo_cf_kl_leg 0.01 --grpo_cf_kl_upper 0.005 --grpo_cf_target_kl 0.008 \
  --grpo_cf_post_contact_steps 20 \
  --grpo_cf_ar1_rho "$GRPO_CF_AR1_RHO" \
  --grpo_cf_frontier_frac 0.15 --grpo_cf_dead_thresh 0.15 \
  --grpo_cf_max_miss_frac 0.40 --grpo_cf_progress_weight 0.35 --grpo_cf_desync_steps 60 \
  --pre_rollout_steps 150 --eval_resume_baseline --det_eval_interval 15 --det_eval_steps 300 --save_interval 10 \
  --log_dir "$LOG_DIR" \
  --export_dir "$EXPORT_DIR" \
  env.sim.physx.gpu_max_rigid_patch_count=524288 \
  env.sim.physx.gpu_max_rigid_contact_count=8388608
