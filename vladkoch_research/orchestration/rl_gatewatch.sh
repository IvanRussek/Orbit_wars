#!/bin/bash
cd /workspace/orbit
sleep 480
while pgrep -f rl_league >/dev/null 2>&1; do
  c=models/rl_l24_cur.pt
  [ -f "$c" ] && python vladkoch_research/src/gate_pool.py "$c" 8 20 --tag "rl_l24_$(date +%H%M)" --note "rl field-gate" 2>&1 | grep -E "COMPOSITE|appended"
  sleep 1200
done
echo "RL ended - gatewatch exit"
