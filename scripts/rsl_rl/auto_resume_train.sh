#!/usr/bin/env bash
set -u -o pipefail

if [[ $# -ne 2 ]]; then
    echo "用法：$0 <当前训练PID> <续训块数>" >&2
    exit 2
fi

current_pid=$1
blocks=$2
if ! [[ "$current_pid" =~ ^[0-9]+$ && "$blocks" =~ ^[1-9][0-9]*$ ]]; then
    echo "PID和续训块数必须是正整数" >&2
    exit 2
fi

badminton_home=/personal_fast_storage/badminton
project_dir="$badminton_home/rl-2026fall-badminton"
checkpoint_root="$badminton_home/runs/badmintonlab_pipeline_v4"
log_file="$badminton_home/logs/auto-resume-v4-direct.log"
base_run_name=v4_direct_8k_600_20261110

source "$badminton_home/activate.sh"
export PYTHONPATH="$project_dir/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
cd "$project_dir"

{
    echo "[auto-resume] $(date '+%F %T') 等待当前训练 PID $current_pid 结束"
} | tee -a "$log_file"
while kill -0 "$current_pid" 2>/dev/null; do
    sleep 15
done

for ((block = 1; block <= blocks; block++)); do
    checkpoint=$(find "$checkpoint_root" -type f -name 'model_*.pt' -printf '%T@ %p\n' 2>/dev/null |
        sort -nr | head -1 | cut -d' ' -f2-)
    if [[ -z "$checkpoint" || ! -f "$checkpoint" ]]; then
        echo "[auto-resume] 找不到 checkpoint，停止" | tee -a "$log_file"
        exit 1
    fi

    run_name=$(printf '%s_auto%02d' "$base_run_name" "$block")
    {
        echo "[auto-resume] $(date '+%F %T') 开始第 $block/$blocks 块"
        echo "[auto-resume] checkpoint=$checkpoint"
    } | tee -a "$log_file"

    python -u scripts/rsl_rl/train.py \
        --headless \
        --run_name "$run_name" \
        --task BadmintonLab-Pipeline-v4-StrictHold \
        --num_envs 8192 \
        --max_iterations 600 \
        --seed 44013 \
        --cpu_threads 4 \
        --log_root "$badminton_home/runs" \
        --resume \
        --checkpoint "$checkpoint" \
        agent.num_steps_per_env=24 \
        agent.save_interval=32 \
        agent.algorithm.num_mini_batches=16 \
        2>&1 | tee -a "$log_file"
    status=${PIPESTATUS[0]}
    echo "[auto-resume] $(date '+%F %T') 第 $block/$blocks 块退出 exit=$status" | tee -a "$log_file"
    if ((status != 0)); then
        exit "$status"
    fi
done

echo "[auto-resume] $(date '+%F %T') 续训块全部完成" | tee -a "$log_file"
exec bash
