#!/bin/bash
exec >> /tmp/owbc_recover.log 2>&1
echo "=== RECOVER START $(date) ==="
# kill ALL duplicate 25M procs + the degrading self-play (free GPUs + reduce box load)
pkill -9 -f M25_d512
pkill -9 -f "data v3full"
pkill -9 -f sv.selfplay
pkill -9 -f SP_bench
sleep 6
echo "killed: M25=$(pgrep -f M25_d512 | wc -l) sp=$(pgrep -f sv.selfplay | wc -l) GPU3=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 3)"
# launch ONE clean 25M (the solid BC-scaling path)
cd /home/manushinma/owbc
setsid bash /home/manushinma/owbc/run25m_run.sh </dev/null >/dev/null 2>&1 &
sleep 3
echo "=== 25M relaunched (one clean instance) $(date) ; m25 procs=$(pgrep -f M25_d512 | wc -l) ==="
