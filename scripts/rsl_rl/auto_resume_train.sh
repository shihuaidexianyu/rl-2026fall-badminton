#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "用法：$0 <当前训练PID> <当前训练结束时的checkpoint>" >&2
    exit 2
fi

current_pid=$1
checkpoint=$2
if ! [[ "$current_pid" =~ ^[1-9][0-9]*$ ]]; then
    echo "PID必须是正整数" >&2
    exit 2
fi
if ! [[ "$(basename "$checkpoint")" =~ ^model_([0-9]+)\.pt$ ]]; then
    echo "checkpoint文件名必须是model_<轮号>.pt" >&2
    exit 2
fi
iteration=$((10#${BASH_REMATCH[1]}))

badminton_home=${BADMINTON_HOME:-/personal_fast_storage/badminton}
project_dir=${BADMINTON_PROJECT:-$badminton_home/rl-2026fall-badminton}
checkpoint_root="$badminton_home/runs/badmintonlab_pipeline_v4"
base_run_name="v4_full_$(date '+%Y%m%d_%H%M%S')"
log_file="$badminton_home/logs/auto-$base_run_name.log"
iterations_per_lesson=352

source "$badminton_home/activate.sh"
export PYTHONPATH="$project_dir/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
cd "$project_dir"
mkdir -p "$badminton_home/logs"
shopt -s nullglob

echo "[auto-resume] 等待当前训练 PID $current_pid 结束，随后依次训练课程2–15" | tee -a "$log_file"
while kill -0 "$current_pid" 2>/dev/null; do
    sleep 15
done

if [[ ! -f "$checkpoint" ]]; then
    echo "[auto-resume] 当前训练没有留下预期的最终存档，停止：$checkpoint" | tee -a "$log_file"
    exit 1
fi

for lesson in {2..15}; do
    replay=false
    if ((lesson <= 4)); then
        replay=true
    fi
    run_name="${base_run_name}_L$lesson"
    {
        echo "[auto-resume] 开始课程 $lesson/15，新增 $iterations_per_lesson 次更新，旧课回放=$replay"
        echo "[auto-resume] checkpoint=$checkpoint"
    } | tee -a "$log_file"

    python -u scripts/rsl_rl/train.py \
        --headless \
        --run_name "$run_name" \
        --task BadmintonLab-Pipeline-v4 \
        --num_envs 8192 \
        --max_iterations "$iterations_per_lesson" \
        --seed 44013 \
        --cpu_threads 4 \
        --log_root "$badminton_home/runs" \
        --resume \
        --checkpoint "$checkpoint" \
        env.pipeline_lesson="$lesson" \
        env.pipeline_replay="$replay" \
        agent.num_steps_per_env=24 \
        agent.save_interval=32 \
        agent.algorithm.num_mini_batches=16 \
        2>&1 | tee -a "$log_file" || {
        status=$?
        echo "[auto-resume] 课程 $lesson 运行报错，exit=$status，停止" | tee -a "$log_file"
        exit "$status"
    }

    run_dirs=("$checkpoint_root"/*_"$run_name")
    if ((${#run_dirs[@]} != 1)); then
        echo "[auto-resume] 无法确定课程 $lesson 的存档目录，停止" | tee -a "$log_file"
        exit 1
    fi
    iteration=$((iteration + iterations_per_lesson))
    checkpoint="${run_dirs[0]}/model_$iteration.pt"
    if [[ ! -f "$checkpoint" ]]; then
        echo "[auto-resume] 课程 $lesson 缺少最终存档，停止：$checkpoint" | tee -a "$log_file"
        exit 1
    fi
    echo "[auto-resume] 课程 $lesson 完成，checkpoint=$checkpoint" | tee -a "$log_file"
done

echo "[auto-resume] 课程2–15全部训练结束；训练完成不代表各项能力已通过评测。最终模型：$checkpoint" | tee -a "$log_file"
