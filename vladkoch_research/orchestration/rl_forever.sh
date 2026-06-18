#!/bin/bash
# RL self-play that runs until killed: auto-restarts from the latest clean snapshot (or warm-start) on
# any hard exit. In-loop NaN-revert handles divergence; this wrapper handles OOM/other crashes. KL stays
# anchored to the BC warm-start (TEACHER pinned). Usage: nohup bash rl_forever.sh models/bc_ws.pt > results/rl1.log 2>&1 &
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$(dirname "$HERE")")"; SRC="$ROOT/vladkoch_research/src"; cd "$ROOT"
source /venv/main/bin/activate
WARM=${1:-models/bc_ws.pt}
export TEACHER="$WARM" OPP="producer_v2s,penguin_v1" SELF_FRAC=0.25 KL_C=0.1 KL_DECAY=0.97 ENT_C=0.01 \
       SHAPE=0.1 GAMMA=0.997 LAM=0.95 LR=6e-5 GRAD_CLIP=0.5 EP_LEN=500 SNAP_EVERY=5 LEAGUE_MAX=8 EPOCHS=2 BS=1024
n=0
while true; do
  snap=$(ls -v models/rl1_snaps/*.pt 2>/dev/null | tail -1)
  start=${snap:-$WARM}
  echo "=== [$(date +%H:%M)] RL start #$n from $start ==="
  python "$SRC/rl_league.py" "$start" models/rl1 200 192 152 $((990000 + n * 300000))
  echo "=== [$(date +%H:%M)] RL exited rc=$? (start #$n) — restart in 15s ==="
  n=$((n + 1)); sleep 15
done
