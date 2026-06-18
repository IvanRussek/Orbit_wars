#!/bin/bash
# Periodically gate the newest RL checkpoint vs producer -> results/experiments.csv (overnight strength
# curve). Low jobs to avoid starving the RL self-play. Exits when RL logs "DONE ->".
# Usage: nohup bash gate_watch.sh models/rl1 results/rl1.log 64 28 900 > results/gatewatch.log 2>&1 &
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$(dirname "$HERE")")"; SRC="$ROOT/vladkoch_research/src"; cd "$ROOT"
source /venv/main/bin/activate
prefix=$1; rllog=${2:-results/rl1.log}; n=${3:-64}; jobs=${4:-28}; interval=${5:-900}
gated=""
while true; do
  latest=$(ls -v ${prefix}_it*.pt 2>/dev/null | tail -1)
  if [ -n "$latest" ]; then
    case " $gated " in
      *" $latest "*) : ;;
      *) python "$SRC/gate.py" "$latest" $n $jobs --tag "rl_$(basename "$latest" .pt)" --data selfplay --note overnight 2>&1 | tail -1
         gated="$gated $latest" ;;
    esac
  fi
  if grep -qa "DONE ->" "$rllog" 2>/dev/null; then echo "RL done; gate_watch exit"; break; fi
  sleep $interval
done
