#!/usr/bin/env bash
# Launch pure-GPU 100x-speed Stage 3 surrogate tactical pretraining in tmux (bl-game-be2e-<name>).
#   scripts/be2e/launch_stage3_fast_tmux.sh <name> <train_stage3_fast.py args...>
set -euo pipefail
NAME=$1; shift
REPO=$(cd "$(dirname "$0")/../.." && pwd)
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=$REPO/logs/console/be2e_${NAME}_$STAMP.log
SCRIPT=$REPO/logs/console/launch_be2e_${NAME}_$STAMP.sh
mkdir -p "$REPO/logs/console"
{
  echo '#!/usr/bin/env bash'
  echo 'source /personal_fast_storage/badminton/activate.sh'
  echo "export PYTHONPATH=$REPO/source/badmintonlab_game PYTHONUNBUFFERED=1"
  echo "cd $REPO"
  printf 'python scripts/be2e/train_stage3_fast.py --run_name %q' "$NAME"
  printf ' %q' "$@"
  printf ' > %q 2>&1\n' "$LOG"
  echo "echo \"[launcher] exit code \$?\" >> $LOG"
} > "$SCRIPT"
tmux new-session -d -s "bl-game-be2e-$NAME" "bash $SCRIPT"
echo "session=bl-game-be2e-$NAME log=$LOG"
