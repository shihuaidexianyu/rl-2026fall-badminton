#!/usr/bin/env bash
# 等一个训练进程结束后，从它留下的存档接着训练（重置 Adam）。在 tmux 里运行：
#   bash code/auto_resume_train.sh <PID> <结束时的 model_N.pt> <inherit|adaptive|课程号> <更新数> [学习率]
set -euo pipefail
pid=$1
checkpoint=$2
lesson=$3
iterations=$4
learning_rate=${5:-0.0003}
badminton_root=${BADMINTON_HOME:-/personal_fast_storage/badminton}

if [[ $lesson == inherit ]]; then
    curriculum=()
elif [[ $lesson == adaptive ]]; then
    curriculum=(env.adaptive_curriculum=true env.contact_warmup=false)
else
    curriculum=("env.lesson=$lesson" env.adaptive_curriculum=false)
    if [[ $lesson != 5 ]]; then curriculum+=(env.contact_warmup=false); fi
fi
run_name="v4_${lesson}_$(date +%Y%m%d_%H%M%S)"

source "$badminton_root/activate.sh"
cd "$badminton_root/rl-2026fall-badminton"
echo "[auto-resume] 等待 PID $pid 结束，之后从 $checkpoint 训练 $iterations 次更新（${curriculum[*]}）"
while kill -0 "$pid" 2>/dev/null; do
    sleep 15
done
python -u code/train.py --headless --run_name "$run_name" --log_root "$badminton_root/runs" \
    --num_envs 8192 --max_iterations "$iterations" --seed 44013 --cpu_threads 4 \
    --resume --checkpoint "$checkpoint" --reset_optimizer --learning_rate "$learning_rate" \
    "${curriculum[@]}" agent.num_steps_per_env=24 agent.save_interval=32 agent.algorithm.num_mini_batches=16 \
    2>&1 | tee -a "$badminton_root/logs/auto-$run_name.log"
