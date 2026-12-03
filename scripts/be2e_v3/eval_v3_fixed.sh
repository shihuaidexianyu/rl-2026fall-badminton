#!/usr/bin/env bash
# Fixed-start deterministic audit for a V3 RL checkpoint.
# Usage:
#   scripts/be2e_v3/eval_v3_fixed.sh <ckpt.pt> [mixed|v2|v1] [out_dir]
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <ckpt.pt> [mixed|v2|v1] [out_dir]" >&2
    exit 2
fi

CKPT=$1
MODE=${2:-mixed}
OUT_DIR=${3:-"/home/hw/badminton/BadmintonLab-Game/logs/be2e_v3/audit_${MODE}_$(date +%Y%m%d_%H%M%S)"}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE_ROOT=$(cd -- "$REPO_ROOT/.." && pwd)

source "$WORKSPACE_ROOT/activate.sh"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES

case "$MODE" in
    mixed) FRACS=(--frac_self 0.35 --frac_hist 0.25 --frac_v2 0.20 --frac_v1 0.20) ;;
    v2)    FRACS=(--frac_self 0.0 --frac_hist 0.0 --frac_v2 1.0 --frac_v1 0.0) ;;
    v1)    FRACS=(--frac_self 0.0 --frac_hist 0.0 --frac_v2 0.0 --frac_v1 1.0) ;;
    *) echo "Unknown mode '$MODE' (expected mixed|v2|v1)" >&2; exit 2 ;;
esac

exec python -u scripts/be2e_v3/train_rl_v3.py \
  --headless --device cuda:0 \
  --init_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_dagger_gru/model_224.pt" \
  --resume "$CKPT" \
  --v1_checkpoint "$REPO_ROOT/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_resume209_local_8lmkgK/model_239.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_fault_rewards_200_w8c3qgqx/model_439.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_fault_rewards_overnight_zlnj51zt/train-530-619/model_619.pt" \
  --history_checkpoint "$REPO_ROOT/logs/be2e_v3/v3_fault_rewards_overnight_zlnj51zt/train-620-709/model_709.pt" \
  --num_envs 512 --seed 271828 \
  "${FRACS[@]}" \
  --pre_rollout_steps 150 --eval_resume_only --det_eval_steps 400 \
  --log_dir "$OUT_DIR" --export_dir "$OUT_DIR/export" \
  env.sim.physx.gpu_max_rigid_patch_count=524288 \
  env.sim.physx.gpu_max_rigid_contact_count=8388608
