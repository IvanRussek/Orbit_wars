#!/bin/bash
# Perpetual LOCAL (RTX3060 6GB) BC search — keeps the local GPU busy with mid-size BC variants on the
# big local data, logging to results/experiments_local.csv (merge with vast tomorrow). Cap d_model<=256
# (6GB). Robust loop. Usage: nohup bash bc_forever_local.sh > results/bc_forever_local.log 2>&1 &
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$(dirname "$HERE")")"; SRC="$ROOT/vladkoch_research/src"; cd "$ROOT"
PY=.venv/bin/python
export CUDA_VISIBLE_DEVICES=0 OW_RESULTS=results/experiments_local.csv
mkdir -p models_local results

train_gate () {  # npz dmodel layers dropout lr wpos epochs name
  npz=$1; dm=$2; ly=$3; dp=$4; lr=$5; wp=$6; ep=$7; name=$8
  [ -f scrape_data/$npz.npz ] || { echo "skip $name ($npz missing)"; return; }
  echo "=== [$(date +%H:%M)] TRAIN $name ($npz d${dm}x${ly} lr${lr} wpos${wp}) ==="
  $PY "$SRC/bc_elite2.py" train scrape_data/$npz models_local/$name.pt --dmodel $dm --layers $ly --heads 8 --ff 4 \
    --dropout $dp --epochs $ep --bs 768 --lr $lr --wd 0.01 --wpos $wp --ema 0.999 --ckpt_every 99 --tag $name \
    2>&1 | grep -a --line-buffered -viE 'nested|recommend|autocast|combine the two|in this case|open_spiel' | tail -50
  if [ -f models_local/$name.pt ]; then
    OW_RESULTS=results/experiments_local.csv $PY "$SRC/gate.py" models_local/$name.pt 80 14 --tag $name --data $npz --note "local d${dm}x${ly} wpos${wp} lr${lr}"
  fi
  rm -f models_local/${name}_last.pt
}

CFG=(
  "256 4 0.10 2.5e-4 4.0 50"
  "256 6 0.10 2.5e-4 4.0 50"
  "192 4 0.10 3.0e-4 4.0 50"
  "256 4 0.10 2.5e-4 5.0 50"
  "256 4 0.15 2.0e-4 3.5 50"
  "224 6 0.12 2.5e-4 4.0 50"
)
i=0
while true; do
  DATA=bc1500; [ -f scrape_data/bc1500_local.npz ] && DATA=bc1500_local   # upgrade once big npz ready
  set -- ${CFG[$((i % ${#CFG[@]}))]}
  train_gate "$DATA" "$1" "$2" "$3" "$4" "$5" "$6" "L${i}_d$1x$2_$DATA"
  i=$((i+1))
done
