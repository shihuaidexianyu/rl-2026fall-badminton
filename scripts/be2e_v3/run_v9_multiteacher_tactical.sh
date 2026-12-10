#!/usr/bin/env bash
# V9: V8-best1539 + successful donor supervision + retention action anchor + GRPO-CF + VR+ coach
# + a small opponent-conditioned placement reward.  No ready model is overwritten/exported.
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE_ROOT=$(cd -- "$REPO_ROOT/.." && pwd)
source "$WORKSPACE_ROOT/activate.sh"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_TAG=${1:-v9_multiteacher_tactical}
RESUME_CKPT=${RESUME_CKPT:-"$REPO_ROOT/logs/be2e_v3/v8_polish_v7/model_best.pt"}
TEACHER_POOL=${TEACHER_POOL:-"$REPO_ROOT/logs/be2e_v3/v9_donor_coverage_seed154/teacher_pool.pt"}
SEED_FAILURE_POOL=${SEED_FAILURE_POOL:-"$REPO_ROOT/logs/be2e_v3/v7_reward_grpo_v7/failure_pool.pt"}
LOG_DIR="$REPO_ROOT/logs/be2e_v3/$RUN_TAG"
EXPORT_DIR="$LOG_DIR/export"

NUM_ENVS=${NUM_ENVS:-512}
SEED=${SEED:-153}
MAX_ITERS=${MAX_ITERS:-1740}
RESUME_WARMUP=${RESUME_WARMUP:-3}
LR_ACTOR=${LR_ACTOR:-2.0e-6}
LR_ACTOR_MAX=${LR_ACTOR_MAX:-3.0e-6}
INIT_STD_LEG=${INIT_STD_LEG:-0.020}
INIT_STD_UPPER=${INIT_STD_UPPER:-0.045}
GRPO_CF_INTERVAL=${GRPO_CF_INTERVAL:-10}
GRPO_CF_MAX_MISS_FRAC=${GRPO_CF_MAX_MISS_FRAC:-0.40}
GRPO_CF_FRONTIER_FRAC=${GRPO_CF_FRONTIER_FRAC:-0.15}
GRPO_CF_DEAD_THRESH=${GRPO_CF_DEAD_THRESH:-0.15}
GRPO_CF_LEG_SCALE=${GRPO_CF_LEG_SCALE:-1.35}
GRPO_CF_UPPER_SCALE=${GRPO_CF_UPPER_SCALE:-1.45}
GRPO_CF_MAX_UNRECOVERABLE_STRIKES=${GRPO_CF_MAX_UNRECOVERABLE_STRIKES:-2}
TEACHER_UPDATE_INTERVAL=${TEACHER_UPDATE_INTERVAL:-2}
TEACHER_BATCH_SIZE=${TEACHER_BATCH_SIZE:-16}
TEACHER_LR=${TEACHER_LR:-2.0e-6}
PLACEMENT_BONUS=${PLACEMENT_BONUS:-0.06}
SERVE_APPROACH_COEF=${SERVE_APPROACH_COEF:-0.0}
FAILURE_CAPTURE_COURTS=${FAILURE_CAPTURE_COURTS:-48}
PRE_ROLLOUT_STEPS=${PRE_ROLLOUT_STEPS:-150}
DET_EVAL_INTERVAL=${DET_EVAL_INTERVAL:-15}
DET_EVAL_STEPS=${DET_EVAL_STEPS:-300}
SAVE_INTERVAL=${SAVE_INTERVAL:-10}

if [[ -d "$LOG_DIR" ]] && [[ -n $(find "$LOG_DIR" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
  printf 'Refusing non-empty V9 run directory: %s\n' "$LOG_DIR" >&2
  exit 2
fi
for required in "$RESUME_CKPT" "$TEACHER_POOL" "$SEED_FAILURE_POOL"; do
  if [[ ! -f "$required" ]]; then
    printf 'Required V9 input is missing: %s\n' "$required" >&2
    exit 2
  fi
done
mkdir -p "$LOG_DIR"
cp "$SEED_FAILURE_POOL" "$LOG_DIR/failure_pool.pt"

python - "$LOG_DIR" "$RESUME_CKPT" "$TEACHER_POOL" "$SEED_FAILURE_POOL" <<'PY'
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

log_dir, resume, teacher, failure = map(Path, sys.argv[1:])

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

config = {
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "resume_checkpoint": str(resume),
    "resume_sha256": sha(resume),
    "teacher_pool": str(teacher),
    "teacher_pool_sha256": sha(teacher),
    "seed_failure_pool": str(failure),
    "seed_failure_pool_sha256": sha(failure),
    "deployment_contract": {"raw_observation": 115, "features": 140, "gru_hidden": 256, "actions": 23},
    "spawn_profile": "75pct_role_aware_robust_25pct_legacy_cfg_retention",
    "auto_export": False,
    "notes": "Teacher actions are off-policy BC labels, never inserted into PPO behavior ratios. Coach assists remain opponent-only.",
}
(log_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

EXTRA_PHYSX=()
if (( NUM_ENVS < 128 )); then
  RIGID_PATCHES=131072
  RIGID_CONTACTS=2097152
  EXTRA_PHYSX=(
    env.sim.physx.gpu_found_lost_pairs_capacity=131072
    env.sim.physx.gpu_found_lost_aggregate_pairs_capacity=2097152
    env.sim.physx.gpu_total_aggregate_pairs_capacity=131072
    env.sim.physx.gpu_collision_stack_size=8388608
    env.sim.physx.gpu_heap_capacity=8388608
  )
else
  RIGID_PATCHES=524288
  RIGID_CONTACTS=8388608
fi

python -u scripts/be2e_v3/train_rl_v3.py \
  --headless --device cuda:0 \
  --init_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_dagger_gru/model_224.pt" \
  --resume "$RESUME_CKPT" \
  --v1_checkpoint "$REPO_ROOT/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_709_upgrade_v1/model_final.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v4_low_error_v4_cont/model_959.pt" \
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
  --frac_self 0.20 --frac_hist 0.12 --frac_v2 0.35 --frac_coach 0.25 --frac_v1 0.08 \
  --enable_coach_buff --coach_init_level 0.50 \
  --coach_v_cap_min 1.95 --coach_v_cap_max 2.55 --coach_aim_alpha 1.0 \
  --coach_max_aim_angle_deg 14.0 --coach_max_aim_speed_rel 0.22 \
  --coach_num_candidates 8 --coach_champion_frac 0.50 \
  --win_reward 1.0 --void_win_on_fall \
  --fault_penalty -0.80 --out_penalty -0.26 --net_penalty -0.34 --own_side_landing_penalty -0.24 \
  --fall_penalty -1.2 \
  --clean_shot_bonus 0.18 --clean_shot_max_hits 8 \
  --placement_bonus "$PLACEMENT_BONUS" \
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
  --serve_approach_coef "$SERVE_APPROACH_COEF" \
  --aux_ballistic_coef 0.05 --smooth_coef -0.0001 \
  --failure_pool_path "$LOG_DIR/failure_pool.pt" \
  --failure_capture_courts "$FAILURE_CAPTURE_COURTS" \
  --failure_pool_size 384 --failure_pool_sliding --failure_pool_max_miss_frac 0.45 \
  --failure_events_per_iter 24 --failure_max_event_steps 128 \
  --failure_miss_max_dist 2.5 --failure_prefix_steps 10 \
  --enable_saveability_critic --saveability_train_steps 16 --saveability_post_contact_steps 15 \
  --grpo_cf_interval "$GRPO_CF_INTERVAL" --grpo_cf_branches 8 \
  --grpo_cf_epochs 2 --grpo_cf_minibatch_seqs 64 --grpo_cf_lr 3.5e-6 \
  --grpo_cf_kl_leg 0.01 --grpo_cf_kl_upper 0.005 --grpo_cf_target_kl 0.008 \
  --grpo_cf_post_contact_steps 20 --grpo_cf_ar1_rho 0.80 \
  --grpo_cf_leg_scale "$GRPO_CF_LEG_SCALE" --grpo_cf_upper_scale "$GRPO_CF_UPPER_SCALE" \
  --grpo_cf_max_unrecoverable_strikes "$GRPO_CF_MAX_UNRECOVERABLE_STRIKES" \
  --grpo_cf_frontier_frac "$GRPO_CF_FRONTIER_FRAC" --grpo_cf_dead_thresh "$GRPO_CF_DEAD_THRESH" \
  --grpo_cf_max_miss_frac "$GRPO_CF_MAX_MISS_FRAC" --grpo_cf_progress_weight 0.35 --grpo_cf_desync_steps 60 \
  --teacher_trajectory_pool "$TEACHER_POOL" \
  --teacher_update_interval "$TEACHER_UPDATE_INTERVAL" \
  --teacher_batch_size "$TEACHER_BATCH_SIZE" --teacher_lr "$TEACHER_LR" \
  --teacher_retention_weight 1.0 --teacher_anchor_coef 0.01 --teacher_grad_clip 1.0 \
  --metrics_jsonl "$LOG_DIR/metrics.jsonl" \
  --pre_rollout_steps "$PRE_ROLLOUT_STEPS" --eval_resume_baseline \
  --det_eval_interval "$DET_EVAL_INTERVAL" --det_eval_steps "$DET_EVAL_STEPS" \
  --save_interval "$SAVE_INTERVAL" --skip_export \
  --log_dir "$LOG_DIR" --export_dir "$EXPORT_DIR" \
  env.selfplay.role_aware_spawn=true \
  env.selfplay.role_aware_spawn_probability=0.75 \
  env.sim.physx.gpu_max_rigid_patch_count="$RIGID_PATCHES" \
  env.sim.physx.gpu_max_rigid_contact_count="$RIGID_CONTACTS" \
  "${EXTRA_PHYSX[@]}" \
  2>&1 | tee "$LOG_DIR/train.log"
