#!/usr/bin/env bash
# Periodically pull logs + checkpoints from the vast box to local (for report + safety).
# Usage: pull_box.sh <port> <host> [interval_s]   (loops until killed)
PORT="${1:-11834}"; HOST="${2:-ssh2.vast.ai}"; IV="${3:-600}"
SSHK=/home/vlad/.ssh/vast_key
DEST=/home/vlad/development/Orbit_wars/vladkoch_research/box_results
mkdir -p "$DEST"
SSH="ssh -p $PORT -i $SSHK -o StrictHostKeyChecking=no"
while true; do
  rsync -az -e "$SSH" \
    --include='logs/***' --include='exp_models/***' \
    --include='*.log' --exclude='*' \
    root@"$HOST":/workspace/orbit/ "$DEST"/ 2>/dev/null
  echo "[pull $(date +%H:%M:%S)] synced -> $DEST ($(du -sh "$DEST" 2>/dev/null|cut -f1))"
  sleep "$IV"
done
