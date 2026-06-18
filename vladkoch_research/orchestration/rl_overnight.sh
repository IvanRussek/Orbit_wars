#!/bin/bash
# Overnight RL self-play (CPU track): climb from the BC warm-start via league PPO + GAE.
# Leaves GPU mostly free for the concurrent bc_scale.sh GPU track. Logs per-iter; ckpts saved.
# Usage: nohup bash rl_overnight.sh > results/rl1.log 2>&1 &
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$(dirname "$HERE")")"; SRC="$ROOT/vladkoch_research/src"; cd "$ROOT"
source /venv/main/bin/activate
export OPP="producer_v2s,penguin_v1" SELF_FRAC=0.25 KL_C=0.1 KL_DECAY=0.96 ENT_C=0.01 SHAPE=0.1 \
       GAMMA=0.997 LAM=0.95 LR=1e-4 EP_LEN=500 SNAP_EVERY=5 LEAGUE_MAX=8 EPOCHS=2 BS=1024 GEN_TEMP=1.0
WARM=${1:-models/bc_ws.pt}
# iters=150 eps=192 jobs=160 — ~300-450s/iter concurrent with bc_scale(GPU); gate_watch tracks WR.
python "$SRC/rl_league.py" "$WARM" models/rl1 150 192 160 990000
