#!/usr/bin/env bash
# Bounded PPO experiment on the local 8 GiB GPU.
set -eo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
source "$repo_root/../activate.sh"
cd "$repo_root"
export PYTHONPATH="$repo_root:$repo_root/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
log_dir="$repo_root/logs/be2e_v3/${1:-v9_serve_curriculum}"
mkdir "$log_dir"
python -u scripts/be2e_v3/train_rl_v3.py --headless --device cuda:0 \
    --serve_spawn_curriculum --num_envs 64 --seed 153 \
    --init_checkpoint logs/be2e_v3/v3_dagger_gru/model_224.pt \
    --resume "${RESUME_CKPT:-logs/be2e_v3/v8_polish_v7/model_best.pt}" \
    --max_iterations "${MAX_ITERS:-1740}" --resume_critic_warmup_iters 0 \
    --ref_anchor_mode resume --ref_refresh_interval 0 \
    --frac_self 0.5 --frac_v2 0.5 --frac_hist 0 --frac_v1 0 --frac_coach 0 \
    --det_eval_interval "${DET_EVAL_INTERVAL:-5}" --det_eval_steps 300 --skip_export \
    --log_dir "$log_dir" --export_dir "$log_dir/export" --metrics_jsonl "$log_dir/metrics.jsonl" \
    env.sim.physx.gpu_max_rigid_patch_count=131072 env.sim.physx.gpu_max_rigid_contact_count=2097152 \
    env.sim.physx.gpu_found_lost_pairs_capacity=131072 env.sim.physx.gpu_found_lost_aggregate_pairs_capacity=2097152 \
    env.sim.physx.gpu_total_aggregate_pairs_capacity=131072 env.sim.physx.gpu_collision_stack_size=8388608 \
    env.sim.physx.gpu_heap_capacity=8388608 2>&1 | tee "$log_dir/train.log"
