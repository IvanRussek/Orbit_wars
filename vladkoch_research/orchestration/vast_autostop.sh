#!/usr/bin/env bash
# Local auto-stop watchdog for the rented vast box. Runs on THIS machine (api key stays
# local). Polls the box for active compute; after sustained idle it stops the instance so
# we never pay for an idle GPU. Re-launch this whenever the box is (re)started.
#
#   nohup bash vast_autostop.sh <instance_id> <ssh_port> <ssh_host> > vast_autostop.log 2>&1 &
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$(dirname "$HERE")")"
VASTAI="$ROOT/.venv/bin/vastai"
INST="${1:?instance_id}"; PORT="${2:?ssh_port}"; HOST="${3:?ssh_host}"
KEY="$HOME/.ssh/vast_key"
IDLE_CHECKS="${IDLE_CHECKS:-4}"      # consecutive idle polls before stop
INTERVAL="${INTERVAL:-180}"          # seconds between polls (3 idle polls ~= 9 min grace)
PAT='az_pg|az_distill|az_dagger|az_train|rl_league|gate_pool|az_actor|bc_elite|scrape_episodes|field_gate|h2h|comet_ab|sd[12]_|tournament|pg5'

idle=0
echo "watchdog start inst=$INST $(date)  grace=$((IDLE_CHECKS*INTERVAL))s"
while true; do
  n=$(timeout 40 ssh -p "$PORT" -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=20 \
        root@"$HOST" "pgrep -fc '$PAT'" </dev/null 2>/dev/null)
  n=${n:-X}
  if [ "$n" = "X" ]; then
    echo "$(date) ssh-fail (n=X) -> treat as non-idle, skip"   # don't stop on transient ssh error
    idle=0
  elif [ "$n" -gt 0 ] 2>/dev/null; then
    echo "$(date) active=$n compute procs"; idle=0
  else
    idle=$((idle+1)); echo "$(date) idle ($idle/$IDLE_CHECKS)"
    if [ "$idle" -ge "$IDLE_CHECKS" ]; then
      echo "$(date) IDLE THRESHOLD -> stopping instance $INST"
      "$VASTAI" stop instance "$INST" 2>&1 | tail -2
      echo "$(date) stopped. watchdog exit."
      exit 0
    fi
  fi
  sleep "$INTERVAL"
done
