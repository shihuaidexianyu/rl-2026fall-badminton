#!/usr/bin/env bash
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH=/personal_fast_storage/BadmintonLab-Game/source/badmintonlab_game PYTHONUNBUFFERED=1
cd /personal_fast_storage/BadmintonLab-Game
python scripts/be2e/train.py --headless --run_name s1_fast --task T1-Be2e-LocoFast-v0 --num_envs 16384 --max_iterations 3000 --seed 42 --keep_checkpoints 4 agent.algorithm.num_mini_batches=12 > /personal_fast_storage/BadmintonLab-Game/logs/console/be2e_s1_fast_20261120_195928.log 2>&1
echo "[launcher] exit code $?" >> /personal_fast_storage/BadmintonLab-Game/logs/console/be2e_s1_fast_20261120_195928.log
