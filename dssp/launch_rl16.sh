#!/bin/bash
# Launch the remaining 15 rl16 cfgs async (shape30 already launched as the validation job).
# Bundle is cached by hash from the shape30 upload -> these are fast. Records cfg->job-id.
DS="/home/max/miniforge3/envs/rogii/bin/datasphere"
YC_TOKEN="$(grep YC_TOKEN ~/.yc_token | cut -d= -f2)"
PROJECT="bt1dqf9jg0tuhggcrj4k"
cd "$(dirname "$0")"
: > rl16_jobs.txt
echo "cfg_rl16_shape30.yaml bt1atjq1rev3o411atki" >> rl16_jobs.txt
for cfg in cfg_rl16_*.yaml; do
  [ "$cfg" = "cfg_rl16_shape30.yaml" ] && continue
  OUT=$(timeout 300 $DS --token "$YC_TOKEN" project job execute -p "$PROJECT" -c "$cfg" --async 2>&1)
  JID=$(echo "$OUT" | grep -oiE "job (id )?.?bt[a-z0-9]+" | grep -oE "bt[a-z0-9]+" | head -1)
  echo "$cfg -> ${JID:-CHECK_LIST}"
  echo "$cfg ${JID:-CHECK_LIST}" >> rl16_jobs.txt
  sleep 2
done
echo "=== launch loop done; verifying via job list ==="
timeout 90 $DS --token "$YC_TOKEN" project job list -p "$PROJECT" 2>/dev/null | grep -c "orbit-rl16-"
