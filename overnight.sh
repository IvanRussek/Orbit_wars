#!/bin/bash
# Autonomous overnight: progressively retrain BC on the GROWING scraped top-player
# data (scraper keeps climbing/collecting), CV each candidate, log results.
# Morning: pick best by CV and submit.
cd ~/orbit-wars
PY=~/miniconda3/envs/orbit-rl/bin/python
LOG=logs/overnight_results.log
echo "########## OVERNIGHT START $(date) ##########" >> $LOG
for i in $(seq 1 8); do
  echo "" >> $LOG; echo "===== ITER $i  $(date) =====" >> $LOG
  cp scrape_data/top.pkl scrape_data/snap_$i.pkl 2>/dev/null
  N=$($PY -c "import pickle;print(len(pickle.load(open('scrape_data/snap_$i.pkl','rb'))))" 2>/dev/null)
  SMAX=$($PY -c "import pickle;d=pickle.load(open('scrape_data/snap_$i.pkl','rb'));print(round(max(x['score'] for x in d)))" 2>/dev/null)
  echo "scrape samples=$N  best_score=$SMAX" >> $LOG
  OMP_NUM_THREADS=8 $PY featurize_bc.py scrape_data/feat_$i.npz "scrape_data/snap_$i.pkl" >> $LOG 2>&1
  # train two variants: all-strong (1300+) and elite (1400+)
  CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=6 $PY bc_mlp.py scrape_data/feat_$i.npz scrape_data/pol_${i}_s1300.pt all 14 1300 >> $LOG 2>&1
  CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=6 $PY bc_mlp.py scrape_data/feat_$i.npz scrape_data/pol_${i}_s1400.pt all 14 1400 >> $LOG 2>&1
  for tag in s1300 s1400; do
    for thr in 0.5 0.6; do
      out=submissions/bc_${i}_${tag}_t${thr}/main.py
      OMP_NUM_THREADS=2 $PY pack_policy.py scrape_data/pol_${i}_${tag}.pt $out $thr >> $LOG 2>&1
      echo "--- CV bc_${i}_${tag}_t${thr} ---" >> $LOG
      OMP_NUM_THREADS=8 $PY cv_path.py $out 6 >> $LOG 2>&1
    done
  done
  sleep 2400
done
echo "########## OVERNIGHT DONE $(date) ##########" >> $LOG
