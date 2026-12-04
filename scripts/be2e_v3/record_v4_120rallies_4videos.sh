#!/usr/bin/env bash
# Sequentially record 4 x 30 official eval-play rallies (120 rallies total) on local GPU:
#   01_v4_vs_v1_30rallies.mp4
#   02_v4_vs_v2_30rallies.mp4
#   03_v4_vs_v3_30rallies.mp4
#   04_v4_vs_v4_30rallies.mp4
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd)
WORKSPACE=$(cd -- "$REPO/.." && pwd)

source "$WORKSPACE/activate.sh"
cd "$REPO"
export PYTHONPATH="$REPO:$REPO/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMNI_KIT_ACCEPT_EULA=YES

V4_EXP="$REPO/outputs/submissions/ready_to_submit/v4_be2e_v3_iter799"
V1_PT="$REPO/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt"
V1_CFG="$REPO/outputs/submissions/be2e_s3_physx_alphago_iter75/player1_cfg.py"
V2_PT="$REPO/outputs/export_v2/s3_v2_final_50hz/stage4_v2.pt"
V2_CFG="$REPO/outputs/export_v2/s3_v2_final_50hz/player1_cfg.py"
V3_PT="$REPO/outputs/export_v3/v3_final_e2e/policy.pt"
V3_CFG="$REPO/outputs/export_v3/v3_final_e2e/player1_cfg.py"

OUT_ROOT="$REPO/outputs/videos/v4_120rallies_showcase"
MIRROR_DIR="$WORKSPACE/badminton/videos/v4_showcase"
mkdir -p "$OUT_ROOT/logs" "$MIRROR_DIR"

record_match() {
  local sub=$1
  local fname=$2
  local p1_name=$3
  local seed=$4
  local opp_pt=$5
  local opp_cfg=$6

  echo "================================================================"
  echo "[V4-Showcase] Recording $sub ($fname, 30 rallies, seed=$seed)..."
  echo "================================================================"
  local extra_args=()
  if [[ -n "$opp_pt" ]]; then
    extra_args+=(--opponent_checkpoint "$opp_pt" --opponent_cfg "$opp_cfg")
  fi
  python -u scripts/be2e_v2/record_100_fast.py \
    --export_dir "$V4_EXP" \
    "${extra_args[@]}" \
    --player0_name "V4-GRU(红)" \
    --player1_name "$p1_name" \
    --output_dir "$OUT_ROOT/$sub" \
    --num_courts 30 \
    --rallies_per_court 1 \
    --rallies_per_part 30 \
    --full_name "$fname" \
    --render_stride 2 \
    --seed "$seed" \
    --max_steps 2500

  cp -f "$OUT_ROOT/$sub/$fname" "$OUT_ROOT/$fname"
  cp -f "$OUT_ROOT/$sub/$fname" "$MIRROR_DIR/$fname"
}

record_match "v4_vs_v1" "01_v4_vs_v1_30rallies.mp4" "V1-冠军(蓝)" 401 "$V1_PT" "$V1_CFG"
record_match "v4_vs_v2" "02_v4_vs_v2_30rallies.mp4" "V2-50Hz(蓝)" 402 "$V2_PT" "$V2_CFG"
record_match "v4_vs_v3" "03_v4_vs_v3_30rallies.mp4" "V3-GRU(蓝)" 403 "$V3_PT" "$V3_CFG"
record_match "v4_vs_v4" "04_v4_vs_v4_30rallies.mp4" "V4-GRU(蓝)" 404 "" ""

echo "=== ALL 4 V4 VIDEOS COMPLETE ==="
ls -lh "$OUT_ROOT"/*.mp4 "$MIRROR_DIR"/*.mp4
python - <<EOF
import json, pathlib
root = pathlib.Path("$OUT_ROOT")
for sub, label in [
    ("v4_vs_v1", "V4 vs V1"),
    ("v4_vs_v2", "V4 vs V2"),
    ("v4_vs_v3", "V4 vs V3"),
    ("v4_vs_v4", "V4 vs V4"),
]:
    s = json.loads((root / sub / "summary.json").read_text())
    print(
        f"{label:10s} | score={s['p0_score']}:{s['p1_score']} ({s['total_rallies']} rallies) | "
        f"avg_hits={s['avg_hits_per_rally']} max_hits={s['max_hits_in_rally']} ge4={s['rallies_ge_4_hits']} | "
        f"shf={s['total_serve_height_faults']} dhf={s['total_double_hit_faults']} | "
        f"dur={s['total_video_duration_s']}s | reasons={s.get('reason_counts', {})}"
    )
EOF
