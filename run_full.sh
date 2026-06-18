#!/bin/bash
cd /home/manushinma/owbc
exec >> /tmp/owbc_full.log 2>&1
echo "=== FULL-DATA TRAIN START $(date) (waits for v3all ~9M) ==="
while [ ! -f replikeit/data/bc/val_v3all.npz ]; do sleep 60; done
sleep 30
echo "--- v3all ready; launching scaling curve (d384 + d512) $(date) ---"
PY=/home/manushinma/miniconda3/envs/orbit-rl/bin/python
# d384L8 ~10M params (data-matched for 9M), dropout 0.2, GPU0
FEAT_V=3 AMP=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 $PY -m replikeit.sv.exp \
  --name F_d384 --out bc_F_d384 --data v3all --min-rating 0 \
  --d-model 384 --layers 8 --ff 768 --epochs 10 --lr 3e-4 --launch-w 4.0 \
  --dropout 0.2 --defend 2.0 --n2p 16 --n4p 32 --jobs 16 &
sleep 60
# d512L12 ~25M params (the friend's target), dropout 0.3, GPU2
FEAT_V=3 AMP=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=2 $PY -m replikeit.sv.exp \
  --name F_d512 --out bc_F_d512 --data v3all --min-rating 0 \
  --d-model 512 --layers 12 --ff 1024 --epochs 10 --lr 3e-4 --launch-w 4.0 \
  --dropout 0.3 --defend 2.0 --n2p 16 --n4p 32 --jobs 16 &
wait
echo "=== FULL-DATA TRAIN DONE $(date) ==="
