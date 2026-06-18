#!/bin/bash
# Overnight BC-scaling (GPU track): keep the 5090 pegged with progressively bigger nets. Tests the
# capacity/data reframe at scale + yields better warm-starts and a possible deployable silver BC.
# Starts immediately on the existing snap2 npz (no wait), then builds the bigger 903k-sample (snap3)
# sets and trains those. Gates each -> results/experiments.csv. Usage:
#   nohup bash bc_scale.sh > results/bc_scale.log 2>&1 &
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$(dirname "$HERE")")"; SRC="$ROOT/vladkoch_research/src"; cd "$ROOT"
source /venv/main/bin/activate

run () {  # name npz dmodel layers dropout lr wpos epochs
  name=$1; npz=$2; dm=$3; ly=$4; dp=$5; lr=$6; wp=$7; ep=$8
  [ -f $npz.npz ] || { echo "skip $name: $npz.npz missing"; return; }
  echo "=== TRAIN $name ($npz d${dm}x${ly} lr${lr} wpos${wp}) ==="
  python "$SRC/bc_elite2.py" train $npz models/$name.pt --dmodel $dm --layers $ly --heads 8 --ff 4 \
    --dropout $dp --epochs $ep --bs 1536 --lr $lr --wd 0.01 --wpos $wp --ema 0.999 --ckpt_every 15 --tag $name \
    2>&1 | grep -a --line-buffered -viE 'nested|recommend|autocast|combine the two|in this case'
  if [ -f models/$name.pt ]; then
    python "$SRC/gate.py" models/$name.pt 96 40 --tag $name --data $(basename $npz) --note "scale d${dm}x${ly} wpos${wp}"
  else
    echo "!! $name NO model"
  fi
}

# 1) immediate GPU work on the existing snap2 npz (290k states) — bigger nets + wpos probe
run S0_d384x6   scrape_data/bc1550 384 6 0.10 2.5e-4 4.0 45
run S0b_d384x6_wp6 scrape_data/bc1550 384 6 0.10 2.5e-4 6.0 45

# 2) build the bigger snap3 (903k samples) sets once snap3 has fully landed, then scale up
PKL=scrape_data/elite_snap3.pkl
for i in $(seq 1 60); do
  [ -f "$PKL" ] && [ "$(stat -c %s "$PKL" 2>/dev/null)" = "1773014189" ] && break
  echo "waiting for snap3 ($(stat -c %s "$PKL" 2>/dev/null)/1773014189)..."; sleep 30
done
[ -f scrape_data/bc1450_s3.npz ] || python "$SRC/bc_elite.py" build $PKL scrape_data/bc1450_s3 1450 --jobs 40
[ -f scrape_data/bc1550_s3.npz ] || python "$SRC/bc_elite.py" build $PKL scrape_data/bc1550_s3 1550 --jobs 40

run S1_d384x6_b1550 scrape_data/bc1550_s3 384 6 0.10 2.5e-4 4.0 45
run S2_d512x8_b1450 scrape_data/bc1450_s3 512 8 0.15 2.0e-4 4.0 45
run S3_d384x6_b1450 scrape_data/bc1450_s3 384 6 0.10 2.5e-4 5.0 45
run S4_d256x6_b1550 scrape_data/bc1550_s3 256 6 0.10 3.0e-4 4.0 45
echo "=== BC_SCALE_DONE ==="
column -t -s, results/experiments.csv
