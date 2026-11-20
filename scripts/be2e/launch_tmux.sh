#!/usr/bin/env bash
# Start a long be2e training run in its own tmux session (bl-game-be2e-<name>) with console log.
#   scripts/be2e/launch_tmux.sh <name> <train.py args...>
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
  printf 'python scripts/be2e/train.py --headless --run_name %q' "$NAME"
  printf ' %q' "$@"
  printf ' > %q 2>&1\n' "$LOG"
  echo "echo \"[launcher] exit code \$?\" >> $LOG"
} > "$SCRIPT"
tmux new-session -d -s "bl-game-be2e-$NAME" "bash $SCRIPT"
echo "session=bl-game-be2e-$NAME log=$LOG"
