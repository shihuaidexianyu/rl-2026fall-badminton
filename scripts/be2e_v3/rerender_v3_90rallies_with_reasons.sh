#!/usr/bin/env bash
# Fast Stage-2-only re-render (reuses existing _trajectories_100.pt, zero re-sim!)
# with full official Chinese scoring reasons stamped in both HUD and 2-line popup.
set -euo pipefail

REPO="/personal_fast_storage/BadmintonLab-Game"
cd "$REPO"
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH="$REPO:$REPO/source/badmintonlab_game"
export PYTHONUNBUFFERED=1

V3_EXP="$REPO/outputs/export_v3/v3_final_e2e"
V1_PT="$REPO/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt"
V1_CFG="$REPO/outputs/submissions/be2e_s3_physx_alphago_iter75/player1_cfg.py"
V2_PT="$REPO/outputs/export_v2/s3_v2_final_50hz/stage4_v2.pt"
V2_CFG="$REPO/outputs/export_v2/s3_v2_final_50hz/player1_cfg.py"
OUT_ROOT="$REPO/outputs/videos/v3_90rallies_showcase"

echo "=== [Stage2 Re-Render with Scoring Reasons] Launching 3 parallel renders (staggered 5s) ==="

python scripts/be2e_v2/record_100_fast.py \
  --export_dir "$V3_EXP" \
  --opponent_checkpoint "$V1_PT" \
  --opponent_cfg "$V1_CFG" \
  --player0_name "V3-GRU(红)" \
  --player1_name "V1-冠军(蓝)" \
  --output_dir "$OUT_ROOT/v3_vs_v1" \
  --rallies_per_part 30 \
  --full_name "01_v3_vs_v1_30rallies.mp4" \
  --render_stride 2 \
  --reuse_traj "$OUT_ROOT/v3_vs_v1/_trajectories_100.pt" \
  --reuse_stats "$OUT_ROOT/v3_vs_v1/_stage1_stats.json" >"$OUT_ROOT/logs/rerender_v1.log" 2>&1 &
P1=$!
sleep 5

python scripts/be2e_v2/record_100_fast.py \
  --export_dir "$V3_EXP" \
  --opponent_checkpoint "$V2_PT" \
  --opponent_cfg "$V2_CFG" \
  --player0_name "V3-GRU(红)" \
  --player1_name "V2-50Hz(蓝)" \
  --output_dir "$OUT_ROOT/v3_vs_v2" \
  --rallies_per_part 30 \
  --full_name "02_v3_vs_v2_30rallies.mp4" \
  --render_stride 2 \
  --reuse_traj "$OUT_ROOT/v3_vs_v2/_trajectories_100.pt" \
  --reuse_stats "$OUT_ROOT/v3_vs_v2/_stage1_stats.json" >"$OUT_ROOT/logs/rerender_v2.log" 2>&1 &
P2=$!
sleep 5

python scripts/be2e_v2/record_100_fast.py \
  --export_dir "$V3_EXP" \
  --player0_name "V3-GRU(红)" \
  --player1_name "V3-GRU(蓝)" \
  --output_dir "$OUT_ROOT/v3_vs_v3" \
  --rallies_per_part 30 \
  --full_name "03_v3_vs_v3_30rallies.mp4" \
  --render_stride 2 \
  --reuse_traj "$OUT_ROOT/v3_vs_v3/_trajectories_100.pt" \
  --reuse_stats "$OUT_ROOT/v3_vs_v3/_stage1_stats.json" >"$OUT_ROOT/logs/rerender_v3.log" 2>&1 &
P3=$!

FAIL=0
wait "$P1" || { echo "ERROR: rerender_v1 failed"; FAIL=1; }
wait "$P2" || { echo "ERROR: rerender_v2 failed"; FAIL=1; }
wait "$P3" || { echo "ERROR: rerender_v3 failed"; FAIL=1; }
if [[ "$FAIL" -ne 0 ]]; then
  for l in rerender_v1 rerender_v2 rerender_v3; do
    echo "=== TAIL $l.log ==="; tail -n 25 "$OUT_ROOT/logs/$l.log" || true
  done
  exit 1
fi

cp "$OUT_ROOT/v3_vs_v1/01_v3_vs_v1_30rallies.mp4" "$OUT_ROOT/01_v3_vs_v1_30rallies.mp4"
cp "$OUT_ROOT/v3_vs_v2/02_v3_vs_v2_30rallies.mp4" "$OUT_ROOT/02_v3_vs_v2_30rallies.mp4"
cp "$OUT_ROOT/v3_vs_v3/03_v3_vs_v3_30rallies.mp4" "$OUT_ROOT/03_v3_vs_v3_30rallies.mp4"

echo "=== ALL 3 REASON-ANNOTATED VIDEOS COMPLETE ==="
ls -lh "$OUT_ROOT"/*.mp4
python - <<'EOF'
import json, pathlib
root = pathlib.Path("/personal_fast_storage/BadmintonLab-Game/outputs/videos/v3_90rallies_showcase")
for sub, label in [("v3_vs_v1", "V3 vs V1"), ("v3_vs_v2", "V3 vs V2"), ("v3_vs_v3", "V3 vs V3")]:
    s = json.loads((root / sub / "summary.json").read_text())
    print(f"{label:10s} | score={s['p0_score']}:{s['p1_score']} ({s['total_rallies']} rallies) | "
          f"avg_hits={s['avg_hits_per_rally']} max_hits={s['max_hits_in_rally']} | "
          f"dur={s['total_video_duration_s']}s | reasons={s.get('reason_counts', {})}")
EOF
