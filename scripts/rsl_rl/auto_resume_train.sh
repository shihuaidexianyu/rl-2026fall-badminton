#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "用法：$0 <当前训练PID> <结束时checkpoint> <adaptive|课程2-15> <更新数> [学习率]" >&2
    exit 2
fi

current_pid=$1
checkpoint=$2
lesson=$3
iterations=$4
learning_rate=${5:-0.0003}
if ! [[ "$current_pid" =~ ^[1-9][0-9]*$ && "$iterations" =~ ^[1-9][0-9]*$ ]]; then
    echo "PID和更新数必须是有效正整数" >&2
    exit 2
fi
if [[ "$lesson" == adaptive ]]; then
    lesson_id=0
    adaptive=true
    replay=false
    lesson_label=adaptive
else
    if ! [[ "$lesson" =~ ^[0-9]+$ ]] || ((lesson < 2 || lesson > 15)); then
        echo "课程必须是 adaptive 或 2–15" >&2
        exit 2
    fi
    lesson_id=$lesson
    adaptive=false
    replay=false
    if ((lesson <= 4)); then
        replay=true
    fi
    lesson_label="L$lesson"
fi
if ! [[ "$learning_rate" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$ ]] || ! awk "BEGIN { exit !($learning_rate > 0) }"; then
    echo "学习率必须是大于0的数字" >&2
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
base_run_name="v4_${lesson_label}_$(date '+%Y%m%d_%H%M%S')"
log_file="$badminton_home/logs/auto-$base_run_name.log"

source "$badminton_home/activate.sh"
export PYTHONPATH="$project_dir/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
cd "$project_dir"
mkdir -p "$badminton_home/logs"

echo "[auto-resume] 等待当前训练 PID $current_pid 结束；之后运行 $lesson_label，共 $iterations 次更新" | tee -a "$log_file"
while kill -0 "$current_pid" 2>/dev/null; do
    sleep 15
done
if [[ ! -f "$checkpoint" ]]; then
    echo "[auto-resume] 当前训练没有留下预期存档，停止：$checkpoint" | tee -a "$log_file"
    exit 1
fi

run_name="${base_run_name}"
echo "[auto-resume] 从 $checkpoint 开始，课程=$lesson_label，自适应=$adaptive，回放=$replay，重置Adam，学习率=$learning_rate" | tee -a "$log_file"
python -u scripts/rsl_rl/train.py \
    --headless \
    --run_name "$run_name" \
    --task BadmintonLab-Pipeline-v4 \
    --num_envs 8192 \
    --max_iterations "$iterations" \
    --seed 44013 \
    --cpu_threads 4 \
    --log_root "$badminton_home/runs" \
    --resume \
    --resume-reset-optimizer \
    --resume-learning-rate "$learning_rate" \
    --checkpoint "$checkpoint" \
    env.pipeline_lesson="$lesson_id" \
    env.pipeline_replay="$replay" \
    env.pipeline_adaptive_curriculum="$adaptive" \
    agent.num_steps_per_env=24 \
    agent.save_interval=32 \
    agent.algorithm.num_mini_batches=16 \
    2>&1 | tee -a "$log_file" || {
    status=$?
    echo "[auto-resume] 课程 $lesson 运行退出 exit=$status" | tee -a "$log_file"
    exit "$status"
}

iteration=$((iteration + iterations))
run_dirs=("$checkpoint_root"/*_"$run_name")
if ((${#run_dirs[@]} != 1)) || [[ ! -f "${run_dirs[0]}/model_$iteration.pt" ]]; then
    echo "[auto-resume] 训练未留下预期的最终存档 model_$iteration.pt" | tee -a "$log_file"
    exit 1
fi
echo "[auto-resume] $lesson_label 训练块结束，存档=${run_dirs[0]}/model_$iteration.pt" | tee -a "$log_file"
