#!/bin/bash
# Perpetual GPU BC-scaling search (vast 5090). Keeps the card pegged forever with bigger/varied BC nets
# on the EXISTING safe npz (bc1550 = 290k, bc_t1 = 268k). No huge-pkl builds (those BrokenPipe'd) -> no
# OOM risk. Each run isolated; loop continues on any failure. Gates each -> results/experiments.csv.
# Usage: nohup bash bc_forever.sh > results/bc_forever.log 2>&1 &
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$(dirname "$HERE")")"; SRC="$ROOT/vladkoch_research/src"; cd "$ROOT"
source /venv/main/bin/activate
mkdir -p models results

train_gate () {  # npz dmodel layers dropout lr wpos epochs name
  npz=$1; dm=$2; ly=$3; dp=$4; lr=$5; wp=$6; ep=$7; name=$8
  [ -f scrape_data/$npz.npz ] || { echo "skip $name ($npz missing)"; return; }
  echo "=== [$(date +%H:%M)] TRAIN $name ($npz d${dm}x${ly} lr${lr} wpos${wp}) ==="
  python "$SRC/bc_elite2.py" train scrape_data/$npz models/$name.pt --dmodel $dm --layers $ly --heads 8 --ff 4 \
    --dropout $dp --epochs $ep --bs 1536 --lr $lr --wd 0.01 --wpos $wp --ema 0.999 --ckpt_every 99 --tag $name --gpudata \
    2>&1 | grep -a --line-buffered -viE 'nested|recommend|autocast|combine the two|in this case' | tail -55
  if [ -f models/$name.pt ]; then
    python "$SRC/gate.py" models/$name.pt 110 40 --tag $name --data $npz --note "forever d${dm}x${ly} wpos${wp} lr${lr}"
  else
    echo "!! $name NO model"
  fi
  rm -f models/${name}_last.pt
}

# sweet spot on 290k (d256x6/d384x6 gated 0.39-0.44; bigger overfit+OOM) + bigger nets on the 903k
# data once bc1450_s3 is built (train_gate skips missing npz -> auto-upgrades).
CFG=(
  "bc1550    256 6 0.10 2.5e-4 4.0 55"
  "bc1550    384 6 0.10 2.5e-4 4.0 55"
  "bc1450_s3 384 6 0.10 2.5e-4 4.0 50"
  "bc1550    256 6 0.10 3.0e-4 4.0 55"
  "bc1450_s3 512 6 0.12 2.0e-4 4.0 50"
  "bc1550    384 6 0.10 2.5e-4 4.5 55"
  "bc1450_s3 384 8 0.12 2.0e-4 4.0 50"
)
i=0
while true; do
  set -- ${CFG[$((i % ${#CFG[@]}))]}
  train_gate "$1" "$2" "$3" "$4" "$5" "$6" "$7" "F${i}_d$2x$3"
  i=$((i+1))
done
