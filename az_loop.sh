#!/bin/bash
# Autonomous AlphaZero iteration loop (beleriand). Each gen: MCTS self-play data -> train (warm-start
# prev) -> duel vs prev. Logs WRs. Always iterates from the latest gen; I monitor the log for regression.
#   bash az_loop.sh <start_gen> <prev_net_basename> <end_gen> <sims> [base_seed=70000]
# e.g. bash az_loop.sh 3 az_g2m 7 64   -> gens 3..7, prev starts at models/az_g2m.pt
set -e
cd ~/orbit-wars2
source ~/miniconda3/etc/profile.d/conda.sh && conda activate orbit-rl
START=$1; PREV=$2; END=$3; SIMS=${4:-64}; BASE=${5:-70000}
LOG=/tmp/az_loop.log
echo "=== AZ loop: gens $START..$END, prev=$PREV, sims=$SIMS ===" | tee -a $LOG
for g in $(seq $START $END); do
  seed=$((BASE + g*1000))
  echo "[$(date +%H:%M)] gen$g: MCTS data-gen (prev=$PREV, sims=$SIMS, seed=$seed)" | tee -a $LOG
  python az_mcts.py gen models/${PREV}.pt models/mcts_gen$g 600 $SIMS 6 40 $seed \
      > /tmp/mcts_gen$g.log 2>&1 || { echo "gen$g datagen FAILED" | tee -a $LOG; break; }
  grep "DONE:" /tmp/mcts_gen$g.log | tee -a $LOG
  echo "[$(date +%H:%M)] gen$g: train (warm $PREV)" | tee -a $LOG
  python az_train.py train models/mcts_gen$g models/az_g${g}m.pt --epochs 20 --warm models/${PREV}.pt --lr 3e-4 \
      > /tmp/train_gen$g.log 2>&1 || { echo "gen$g train FAILED" | tee -a $LOG; break; }
  grep "best bal" /tmp/train_gen$g.log | tee -a $LOG
  echo "[$(date +%H:%M)] gen$g: duel vs $PREV + vs producer" | tee -a $LOG
  wr=$(python az_gate.py models/az_g${g}m.pt models/${PREV}.pt 40 36 2>/dev/null | grep -oE "WR [0-9.]+" | grep -oE "[0-9.]+")
  pr=$(python az_gate.py models/az_g${g}m.pt producer_v2s 40 36 2>/dev/null | grep -oE "WR [0-9.]+" | grep -oE "[0-9.]+")
  echo "[$(date +%H:%M)] ★ gen$g vs $PREV = $wr  | vs producer = $pr" | tee -a $LOG
  PREV=az_g${g}m
done
echo "=== AZ loop DONE, latest=$PREV ===" | tee -a $LOG
