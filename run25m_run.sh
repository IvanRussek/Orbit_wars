#!/bin/bash
cd /home/manushinma/owbc
exec >> /tmp/owbc_25m.log 2>&1
echo "=== 25M (robust relaunch) START $(date) d512L12 dropout0.25 AMP on v3full ~6M ==="
FEAT_V=3 AMP=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=3 \
  /home/manushinma/miniconda3/envs/orbit-rl/bin/python -m replikeit.sv.exp \
  --name M25_d512L12 --out bc_M25 --data v3full --min-rating 0 \
  --d-model 512 --layers 12 --ff 1024 --epochs 14 --lr 3e-4 --launch-w 4.0 \
  --dropout 0.25 --defend 2.0 --n2p 16 --n4p 32 --jobs 18
echo "=== 25M DONE $(date) ==="
