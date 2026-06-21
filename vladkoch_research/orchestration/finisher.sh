#!/usr/bin/env bash
# Autonomous finisher: pull all box logs+ckpts+gates to local every 10min,
# detect each model settled (COMPLETE | train-error | box dead), exit when all settled.
SSHK=/home/vlad/.ssh/vast_key
DEST=/home/vlad/development/Orbit_wars/vladkoch_research/box_results
mkdir -p "$DEST"
# port host localdir size
BOXES=(
  "11834 ssh2.vast.ai box1_50m s50m"
  "16378 ssh3.vast.ai box3_100m s100m"
  "11352 ssh9.vast.ai box4_full50m s50m"
)
ssh_o(){ ssh -p "$1" -i "$SSHK" -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10 root@"$2" "$3" 2>/dev/null; }

for tick in $(seq 1 60); do   # 60*10min = 10h cap
  allset=1; alert=0; line=""
  for b in "${BOXES[@]}"; do
    read P H NAME SZ <<<"$b"
    d="$DEST/$NAME"; mkdir -p "$d"
    rsync -az -e "ssh -p $P -i $SSHK -o StrictHostKeyChecking=no -o ConnectTimeout=20" \
      --include='logs/***' --include='exp_models/***' --exclude='*' \
      root@"$H":/workspace/orbit/ "$d"/ 2>/dev/null
    # archive a tick-tagged snapshot of the best ckpt (preserve trajectory, not just latest overwrite)
    mkdir -p "$d/snapshots"
    for pt in "$d/exp_models/$SZ".pt; do
      [ -f "$pt" ] || continue
      ep=$(grep -cE '^ep[0-9]' "$d/logs/train_$SZ.log" 2>/dev/null)
      snap="$d/snapshots/${SZ}_t${tick}_ep${ep}.pt"
      [ -f "$snap" ] || cp "$pt" "$snap" 2>/dev/null
    done
    # settle check
    comp=$(ssh_o "$P" "$H" "grep -c '$SZ COMPLETE' /workspace/orbit/logs/box_one.log 2>/dev/null")
    err=$(ssh_o "$P" "$H" "grep -lE 'OutOfMemory|Traceback|CUDA error' /workspace/orbit/logs/train_$SZ.log 2>/dev/null | wc -l")
    alive=$(ssh_o "$P" "$H" "echo ok")
    ep=$(ssh_o "$P" "$H" "grep -cE '^ep[0-9]' /workspace/orbit/logs/train_$SZ.log 2>/dev/null")
    state="run"
    [ "${comp:-0}" -ge 1 ] && state="DONE"
    [ -z "$alive" ] && state="DEAD"
    [ "${err:-0}" -ge 1 ] && [ "$state" != "DONE" ] && state="ERR"
    [ "$state" = "run" ] && allset=0
    { [ "$state" = "ERR" ] || [ "$state" = "DEAD" ]; } && alert=1
    line="$line | $NAME:$state(ep${ep:-?})"
  done
  echo "[finish $(date +%H:%M:%S)] tick$tick$line"
  if [ "$alert" = "1" ]; then echo "ALERT: a box ERR/DEAD -> needs attention"; touch "$DEST/ALERT"; break; fi
  if [ "$allset" = "1" ]; then echo "ALL_SETTLED"; touch "$DEST/ALL_SETTLED"; break; fi
  sleep 600
done
echo "=== gates pulled ==="
for b in "${BOXES[@]}"; do read P H NAME SZ <<<"$b"; echo "$NAME: $(cat $DEST/$NAME/logs/gate_$SZ.json 2>/dev/null)"; done
