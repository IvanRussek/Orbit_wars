# Branch D — Value function v3 (multi-task, small-delta-sensitive features)

2026-06-12. STATUS: COMPLETE. Exported head: `/home/max/kaggle/orbit-wars/value_mlp_v3.json`
(same schema as v2: mu, sd, w0,b0,w2,b2,w4,b4; input dim 24->36; 6,665 params;
numpy forward measured 0.034 ms/call — drop-in for `_value_of()` in
`submissions/v6_vroi/main.py` once the 12 new features are added to the
inference featurizer).

## What changed vs v2

| | v2 | v3 |
|---|---|---|
| features | 24 aggregate | 36 = v2's 24 (bit-identical, verified diff=0.0) + 12 new |
| data | 2400 pool games (v2s/vanilla/penguin) + 48.5k top-replay states | + 2400 NEW games with beta4p_3_2 and v5_mirror added to the pool (seeds 20000+, beleriand `cv2/value_data2`, 2p/4p 50/50) |
| label | P(win) | P(win) + AUX ship-margin@t+30 (multi-task, lambda=0.5, margin head dropped at export) |
| arch | 24-64-64-1 | 36-64-64-1 (+ parallel margin Linear(64,1) during training only) |

New features (all computable from a raw obs dict, pure python/numpy, no torch):
`my/opp_front_dist` (production-weighted mean dist of side's planets to the
ENEMY centroid — captures WHICH planet flipped), `my/opp_gar2, gar3` (2nd/3rd
largest garrisons), `my/opp_ready5` (garrison mass with straight-line
eta<=5 ticks to nearest enemy planet, engine fleet-speed curve), `my/opp_contested`
(planets closer to enemy centroid than own), `my/opp_fl_pressure` (side's
in-flight ships / opposing side's total ships).

## AUC: v2 vs v3 — shared protocol (seed-0 row-permutation, 90/10, identical val rows for all models)

Val = 130,946 rows (117,008 decisive) of old2400 + new2400 + replays.
Controls trained on the SAME train split: `base24_retr` = v2's 24 feats,
single-task (isolates data effect); `noaux36` = 36 feats, single-task
(isolates feature effect). Caveat: v2's column is slightly flattered (its
original training saw ~90% of the old-data rows that land in this val).

| slice | v2 (deployed) | base24_retr | noaux36 | **v3 (exported)** | n |
|---|---|---|---|---|---|
| overall | 0.8991 | 0.9048 | 0.9069 | **0.9067** | 117,008 |
| t 0-100 | 0.8028 | 0.8096 | 0.8125 | **0.8117** | 67,739 |
| t 100-250 | 0.9705 | 0.9736 | 0.9745 | **0.9747** | 37,915 |
| t 250-400 | 0.9849 | 0.9879 | 0.9892 | **0.9889** | 7,945 |
| t 400-500 | 0.9940 | 0.9973 | 0.9976 | **0.9977** | 3,409 |
| [old2400] | 0.8996 | 0.9044 | 0.9063 | **0.9061** | 53,949 |
| [new2400] | 0.8945 | 0.9013 | 0.9033 | **0.9031** | 58,652 |
| [replays] | 0.9476 | 0.9493 | 0.9535 | **0.9540** | 4,407 |

Attribution (overall): new data +0.0057 (v2 -> base24_retr), new features
+0.0021 (base24_retr -> noaux36, and +0.0042 on replays — the distribution that
matters for the ladder), aux margin head ~0.000 on AUC (noaux36 -> v3, within
noise). Early phase 0.8028 -> 0.8117 total (+0.009).

Old-data-only ablation (exactly reproduces v2's published split: v2 scores
0.9036/0.8154 on it): v3-oldd 0.9071 overall / 0.8203 early — features+aux
help even with zero new data. Model kept as `cv2/value_mlp_v3_oldd.pt`.

## Calibration (val deciles, mean predicted P(win) / empirical win rate)

| decile | v2 | v3 |
|---|---|---|
| d2 | 0.103 / 0.089 | 0.074 / 0.066 |
| d3 | 0.219 / 0.205 | 0.199 / 0.194 |
| d4 | 0.281 / 0.260 | 0.263 / 0.261 |
| d5 | 0.374 / 0.333 | 0.353 / 0.336 |
| d6 | 0.497 / 0.483 | 0.479 / 0.490 |
| d7 | 0.589 / 0.564 | 0.581 / 0.576 |
| d8 | 0.926 / 0.937 | 0.947 / 0.953 |

v3 is tighter in every mid decile (max gap 0.017 vs v2's 0.041); both pin the
extremes. Full 4-model tables in beleriand `cv2/report3.log`.

## Branch-sensitivity probe (THE rollout-terminal criterion)

200 mid-game states (t in [100,250)) from the fresh `value_data2` games; one
mid-size-garrison planet of a random live side flipped to neutral; |dV| =
|V(perturbed) - V(original)|. "Contested" = v2's V in (0.2, 0.8) (n=25;
subset chosen by the BASELINE so it is identical for all models). Contested is
the regime that matters: elsewhere predictions saturate (mid-game AUC ~0.97)
and any |dV| washes out for every model.

| model | mean dV (all) | p90 dV (all) | contested mean dV | contested median dV |
|---|---|---|---|---|
| v2 | 0.0192 | 0.0679 | 0.0882 | 0.0703 |
| **v3 (exported)** | 0.0198 | 0.0864 | **0.1137 (+29%)** | **0.1266 (+80%)** |
| noaux36 control | 0.0218 | 0.0724 | 0.1275 (+45%) | 0.1323 |

A one-planet capture moves v3's evaluation ~1.3x more than v2's exactly where
H=6 branch choices are live. Honest note: the gain is from the FEATURES, not
the aux head — noaux36 is equal on AUC and even more sensitive on this probe.
If a later iteration wants max sensitivity, exporting the noaux 36-feat model
(`cv2/value_mlp_v3_noaux.pt`) is a legitimate alternative; v3 (multi-task) was
exported per branch spec and its margin head is available in the .pt for free
as a second rollout signal.

## Files

Local `/home/max/kaggle/orbit-wars/`:
- `value_mlp_v3.json` — exported P(win) head (THE deliverable artifact)
- `value_train3.py` — v3 pipeline: featurize / featurize_replays / train /
  report / probe / export (old `value_train.py` untouched)
- `gen_value_data3.py` — generator with extended pool, seed base 20000

beleriand `~/orbit-wars/cv2/`:
- `value_mlp_v3.pt` (+ `value_mlp_v3.json`, `_noaux.pt`, `_base24.pt`, `_oldd.pt`)
- `value_data2/` 2400 games; `value_feat3.npz` (628,477 x 36),
  `value_feat3b.npz` (632,475 x 36), `replay_feat3.npz` (48,507 x 36)
- logs: `value_gen3.log`, `train3_final.log`, `report3.log`, `probe3.log`

Repro: `bash run_v3_pipeline.sh` (beleriand cv2) regenerates everything after
`gen_value_data3.py`.

## Deployment notes (for the rollout branch)

- Forward pass: identical numpy pattern as `v6_vroi/main.py:_value_of()`;
  json-vs-torch parity verified to 1e-7.
- Reference featurizer to port: `value_train3._row_features(row, me, players)`
  with `row = {"t": obs["step"], "planets": obs["planets"],
  "fleets": [[f[1], f[6]] for f in obs["fleets"]]}` (fleet = [id, owner, x, y,
  angle, src, ships] in raw obs). 0.034 ms/call measured incl. featurization-
  free forward; full featurize+forward comfortably <1 ms.
- For H=6 rollout terminals prefer comparing branches by V directly; in
  saturated states consider the margin head (in the .pt, not the json) or
  logit V as a tie-breaker.
