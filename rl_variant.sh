#!/bin/bash
# Launch one RL reward-shaping variant from the d384 BC base.
# Usage: rl_variant.sh <name> <gpu> <SHAPE> <TURN_PEN> <OPP> <LEAGUE_P> <KL>
name="$1"; gpu="$2"; shape="$3"; tpen="$4"; opp="$5"; lp="$6"; kl="$7"
EXP=~/owexp; PY=/home/manushinma/miniconda3/envs/orbit-rl/bin/python
HS=""
[ "$opp" = "hsearch_v1" ] && HS="HS_CRUX_LO=0.0 HS_CRUX_HI=1.0 HS_MAX_CRUX=500 HS_PER_TURN_CAP=2.5 HS_OVERAGE_FLOOR=0 HS_POL_M=12 HS_K_HORIZON=24 "
cd "$EXP" || exit 1
CMD="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SVBC_THREADS=1 FEAT_V=3 ${HS}PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
VF_C=0.5 KL_C=$kl ENT_C=0 LR=5e-5 EP_LEN=150 LEAGUE_P=$lp OPP=$opp GAMMA=0.99 EPOCHS=4 BS=512 LAG_EVERY=4 SCALE=20 SHAPE=$shape TURN_PEN=$tpen \
CUDA_VISIBLE_DEVICES=$gpu $PY -m replikeit.sv.selfplay replikeit/models/bc_b4_d384_nopb.pt replikeit/models/$name 100 24 8"
nohup setsid bash -c "$CMD" </dev/null > "$EXP/logs/$name.log" 2>&1 & disown
sleep 3
echo "launched $name on GPU$gpu (SHAPE=$shape TURN_PEN=$tpen OPP=$opp KL=$kl): pid $(pgrep -f models/$name | head -1)"
