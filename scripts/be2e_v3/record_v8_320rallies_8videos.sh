#!/usr/bin/env bash
# Record 8 x 40 steady-state, 50/50 side-balanced 1ms PhysX showcase videos for V8 (320 rallies total):
#   01_v8_vs_v1_40rallies.mp4
#   02_v8_vs_v2_40rallies.mp4
#   03_v8_vs_v3_40rallies.mp4
#   04_v8_vs_v4_40rallies.mp4
#   05_v8_vs_v5_40rallies.mp4
#   06_v8_vs_v6_40rallies.mp4
#   07_v8_vs_v7_40rallies.mp4
#   08_v8_vs_v8_40rallies.mp4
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

SUB="$REPO/outputs/submissions/ready_to_submit"
OUT_DIR="$REPO/outputs/videos/v8_320rallies_showcase"
MIRROR_DIR="$WORKSPACE/badminton/videos/v8_showcase"
mkdir -p "$OUT_DIR" "$MIRROR_DIR"

python -u scripts/be2e_v3/record_v8_wsl2_showcase.py \
  --device cuda:0 \
  --num_courts 40 \
  --pre_steps 100 \
  --render_stride 2 \
  --max_steps 3200 \
  --seed 701 \
  --out_dir "$OUT_DIR" \
  --mirror_dir "$MIRROR_DIR" \
  --v8_pt "$SUB/v8_be2e_v3_iter1559/policy.pt" \
  --v1_pt "$SUB/v1_be2e_iter75/policy.pt" \
  --v2_pt "$SUB/v2_be2e_v2_iter175_50hz/policy.pt" \
  --v3_pt "$SUB/v3_be2e_v3_pure_gru/policy.pt" \
  --v4_pt "$SUB/v4_be2e_v3_iter799/policy.pt" \
  --v5_pt "$SUB/v5_be2e_v3_iter959/policy.pt" \
  --v6_pt "$SUB/v6_be2e_v3_iter1359/policy.pt" \
  --v7_pt "$SUB/v7_be2e_v3_iter1519/policy.pt" \
  env.sim.physx.gpu_max_rigid_patch_count=524288 \
  env.sim.physx.gpu_max_rigid_contact_count=8388608 \
  2>&1 | tee "$OUT_DIR/record.log"
