#!/bin/bash
# BC firing-balance sweep on broad elite (>=1550). Each run isolated (a crash doesn't stop the rest).
# Goal: a SANE non-collapsed warm-start (fires ~elite rate, best gate WR) to seed RL.
# Run: cd /workspace/orbit && nohup bash vast_run.sh > results/sweep2.log 2>&1 &
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$(dirname "$HERE")")"; SRC="$ROOT/vladkoch_research/src"; cd "$ROOT"
source /venv/main/bin/activate
PKL=scrape_data/elite_snap2.pkl
mkdir -p models/ckpts results
[ -f scrape_data/bc1550.npz ] || python "$SRC/bc_elite.py" build $PKL scrape_data/bc1550 1550 --jobs 160

run () {  # name dmodel layers dropout lr wpos epochs
  name=$1; dm=$2; ly=$3; dp=$4; lr=$5; wp=$6; ep=$7
  echo "=== TRAIN $name d${dm}x${ly} drop${dp} lr${lr} wpos${wp} ==="
  python "$SRC/bc_elite2.py" train scrape_data/bc1550 models/$name.pt --dmodel $dm --layers $ly --heads 8 \
    --ff 4 --dropout $dp --epochs $ep --bs 1024 --lr $lr --wpos $wp --ema 0.999 --ckpt_every 10 --tag $name \
    2>&1 | grep -aviE 'nested|UserWarning|recommend|in this case|safe to autocast|combine the two'
  if [ -f models/$name.pt ]; then
    echo "=== GATE $name ==="
    python "$SRC/gate.py" models/$name.pt 96 48 --tag $name --data bc1550 --note "d${dm}x${ly} lr${lr} wpos${wp}"
  else
    echo "!! $name produced NO model (train failed)"
  fi
}

run W2_d256x4  256 4 0.15 3e-4 2.0 40
run W3_d256x4  256 4 0.15 3e-4 3.5 40
run W5_d256x4  256 4 0.15 4e-4 5.0 40
run W3_d384x6  384 6 0.20 3e-4 3.0 45

echo "=== SWEEP2 DONE ==="
column -t -s, results/experiments.csv
