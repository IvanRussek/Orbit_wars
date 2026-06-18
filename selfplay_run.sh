#!/bin/bash
cd /home/manushinma/owbc
exec >> /tmp/owbc_selfplay.log 2>&1
echo "=== SELFPLAY START $(date) (from V3_d256 0.70, lagged-self) ==="
FEAT_V=3 LEAGUE_P=0 KL_C=0.1 ENT_C=0.0 LR=5e-5 EP_LEN=250 SCALE=20 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=1 \
  /home/manushinma/miniconda3/envs/orbit-rl/bin/python -m replikeit.sv.selfplay \
  replikeit/models/bc_V3_d256.pt replikeit/models/sp_v3 200 60 40
echo "=== SELFPLAY DONE $(date) ==="
