#!/usr/bin/env bash
# Record ONE 40-rally, 50/50 side-balanced 1 ms PhysX showcase video for the latest exported model
# against itself (self-play), using the submitted player_cfg.py for the serve spawn box / ready stance.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE=$(cd -- "$REPO/.." && pwd)

source "$WORKSPACE/activate.sh"
cd "$REPO"
export PYTHONPATH="$REPO:$REPO/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMNI_KIT_ACCEPT_EULA=YES
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SUB=${SUB:-"$REPO/outputs/submissions/ready_to_submit/v8_be2e_v3_iter1559"}
OUT_DIR=${OUT_DIR:-"$REPO/outputs/videos/v8_selfplay_40rallies_cfg"}
MIRROR_DIR=${MIRROR_DIR:-"$WORKSPACE/badminton/videos/v8_selfplay_40rallies_cfg"}
NUM_COURTS=${NUM_COURTS:-40}
SEED=${SEED:-801}
TAG=${TAG:-v8_selfplay_cfg}
mkdir -p "$OUT_DIR" "$MIRROR_DIR"

python -u scripts/be2e_v3/record_selfplay_cfg_showcase.py \
  --device cuda:0 \
  --num_courts "$NUM_COURTS" \
  --pre_steps 100 \
  --render_stride 2 \
  --max_steps 3200 \
  --seed "$SEED" \
  --out_dir "$OUT_DIR" \
  --mirror_dir "$MIRROR_DIR" \
  --player_cfg "$SUB/player_cfg.py" \
  --p0_pt "$SUB/policy.pt" \
  --p1_pt "$SUB/policy.pt" \
  --matchup "$TAG" \
  --p0_name "V8-红队(红)" \
  --p1_name "V8-蓝队(蓝)" \
  env.sim.physx.gpu_max_rigid_patch_count=524288 \
  env.sim.physx.gpu_max_rigid_contact_count=8388608 \
  2>&1 | tee "$OUT_DIR/record.log"
