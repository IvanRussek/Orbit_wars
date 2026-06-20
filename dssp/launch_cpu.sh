#!/bin/bash
DS="/home/max/miniforge3/envs/rogii/bin/datasphere"
YC_TOKEN="$(grep YC_TOKEN ~/.yc_token | cut -d= -f2)"
PROJECT="bt1dqf9jg0tuhggcrj4k"
cd "$(dirname "$0")"
for cfg in cfg_rl16_*.yaml; do
  ( timeout 500 $DS --token "$YC_TOKEN" project job execute -p "$PROJECT" -c "$cfg" --async > "/tmp/cpulaunch_${cfg}.log" 2>&1 ) &
  sleep 6
done
wait
echo "ALL_LAUNCH_CALLS_DONE"
