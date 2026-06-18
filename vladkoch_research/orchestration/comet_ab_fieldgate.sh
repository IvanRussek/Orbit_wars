#!/bin/bash
cd /workspace/orbit
OPPS="opponents/kuni05_producer_1240.py opponents/roman_stronger.py opponents/romantamrazov.py opponents/safar1_lb-score-1101.py opponents/vickimar_1110.py opponents/marwanashref_agent-smith-1000lb.py opponents/penguin069_vk_edits.py opponents/echloeprice_orbit-wars-advanced-heuristic-agent-800-elo.py"
for P in 2 4; do
  for C in 0 1; do
    echo "===== players=$P CX_COMET=$C ($([ $C = 0 ] && echo ANCHOR || echo COMET)) ====="
    CX_COMET=$C python field_gate.py submissions/pcrux_comet/main.py -n 24 --players $P --jobs 72 --opps $OPPS 2>&1 \
      | grep -vE "INFO:|leaked|warn" | grep -E "CAND|WR=|FIELD-AVG"
  done
done
echo "===== COMET AB DONE ====="
