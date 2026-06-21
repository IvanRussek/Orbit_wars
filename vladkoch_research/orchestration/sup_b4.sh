#!/usr/bin/env bash
# Box supervisor: pulls logs+ckpts to local every 5min, exits (=notifies agent) on a
# milestone (model DONE), error (Traceback/NaN), GPU idle stall, or SCALING COMPLETE.
PORT="${1:-11834}"; HOST="${2:-ssh2.vast.ai}"
SSHK=/home/vlad/.ssh/vast_key
SSH="ssh -p $PORT -i $SSHK -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=5"
DEST=/home/vlad/development/Orbit_wars/vladkoch_research/box_results/box4_full50m
mkdir -p "$DEST"
base_done=$($SSH root@"$HOST" 'grep -l "DONE params" /workspace/orbit/logs/train_*.log 2>/dev/null | wc -l' 2>/dev/null)
base_done=${base_done:-0}
idle=0
for i in $(seq 1 200); do   # ~16h max
  rsync -az -e "$SSH" --include='logs/***' --include='exp_models/***' --exclude='*' \
    root@"$HOST":/workspace/orbit/ "$DEST"/ 2>/dev/null
  read util done err complete training <<<"$($SSH root@"$HOST" '
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
    d=$(grep -l "DONE params" /workspace/orbit/logs/train_*.log 2>/dev/null | wc -l)
    e=$(grep -lE "Traceback|out of memory|CUDA error" /workspace/orbit/logs/train_*.log 2>/dev/null | wc -l)
    c=$(grep -c "COMPLETE" /workspace/orbit/logs/box_one.log /workspace/orbit/logs/box_run.log 2>/dev/null | awk -F: "{s+=\$2}END{print s}")
    tr=$(ls /workspace/orbit/logs/train_*.log 2>/dev/null | wc -l)
    echo "${u:-0} ${d:-0} ${e:-0} ${c:-0} ${tr:-0}"' 2>/dev/null)"
  util=${util:-0}; done=${done:-0}; err=${err:-0}; complete=${complete:-0}; training=${training:-0}
  echo "[sup $(date +%H:%M:%S)] gpu=${util}% models_done=$done errors=$err complete=$complete training_logs=$training pulled=$(du -sh $DEST 2>/dev/null|cut -f1)"
  [ "$complete" -ge 1 ] && { echo "EVENT=SCALING_COMPLETE"; break; }
  [ "${done:-0}" -gt "${base_done:-0}" ] && { echo "EVENT=MODEL_DONE ($base_done->$done)"; break; }
  [ "${err:-0}" -ge 1 ] && { echo "EVENT=ERROR detected in train logs"; break; }
  # only treat GPU idle as a stall once training has actually started (not during CPU data-prep)
  if [ "${training:-0}" -ge 1 ] && [ "${util:-0}" -lt 5 ]; then idle=$((idle+1)); else idle=0; fi
  [ "$idle" -ge 6 ] && { echo "EVENT=GPU_IDLE_STALL (~30min idle mid-training)"; break; }
  sleep 300
done
echo "=== latest train log ==="; ls -t "$DEST"/logs/train_*.log 2>/dev/null | head -1 | xargs tail -4 2>/dev/null
