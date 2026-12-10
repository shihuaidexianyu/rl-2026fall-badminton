#!/usr/bin/env bash
# Resume the persistent V8-descendant league, rating each block before the next Coach is chosen.
set -eo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
source "$repo_root/../activate.sh"
cd "$repo_root"
export PYTHONPATH="$repo_root:$repo_root/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
league_root="$repo_root/logs/be2e_v3/${1:-v8_rally_league}"
start=()
if [[ -n "${RESUME_CKPT:-}" ]]; then start=(--start-checkpoint "$RESUME_CKPT"); fi
python -u scripts/be2e_v3/rally_league.py --root "$league_root" \
    --end "${MAX_ITERS:-1740}" --block-size "${LEAGUE_BLOCK_ITERS:-10}" "${start[@]}" \
    --headless --device cuda:0 --num_envs 64 --resume_critic_warmup_iters 0 \
    --ref_anchor_mode init --ref_refresh_interval 0 \
    --frac_self 0.50 --frac_hist 0.25 --frac_coach 0.25 --frac_v2 0 --frac_v1 0 \
    --enable_coach_buff --coach_champion_frac 1.0 \
    --coach_num_candidates 8 --coach_max_aim_angle_deg 14 --coach_max_aim_speed_rel 0.22 \
    --det_eval_interval "${DET_EVAL_INTERVAL:-5}" --det_eval_steps 300 --skip_export \
    env.selfplay.role_aware_spawn=true \
    'env.selfplay.serve_spawn_x=[-2.74,-2.66]' 'env.selfplay.receive_spawn_x=[-2.74,-2.66]' \
    'env.selfplay.serve_spawn_y=[0.54,0.62]' 'env.selfplay.receive_spawn_y=[0.54,0.62]' \
    'env.selfplay.serve_spawn_yaw=[-0.03,0.03]' 'env.selfplay.receive_spawn_yaw=[-0.03,0.03]' \
    env.sim.physx.gpu_max_rigid_patch_count=131072 env.sim.physx.gpu_max_rigid_contact_count=2097152 \
    env.sim.physx.gpu_found_lost_pairs_capacity=131072 env.sim.physx.gpu_found_lost_aggregate_pairs_capacity=2097152 \
    env.sim.physx.gpu_total_aggregate_pairs_capacity=131072 env.sim.physx.gpu_collision_stack_size=8388608 \
    env.sim.physx.gpu_heap_capacity=8388608
