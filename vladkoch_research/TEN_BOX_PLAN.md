# 10-box launch plan — the gold moonshot (for team discussion, NOT yet launched)

Decision deferred to the team meeting. This is the proposal. Pipeline detail + the VERIFIED graft are
in `MERGE_MOONSHOT.md`; the runnable integration is the local branch `merge/az_pg5-relpos` (smoke PASS).
Conservative submit (`pcrux_4pagg`, 1328) is independent and should go in regardless.

## What we'd train
`az_pg5_relpos` = the team's PFSP RL loop (Ivan) + relpos/comet RF11 features (Ivan/Max) + a big
elite-data BC warm-start (Max's `scrape_strong` ≥1500 + entity-transformer + replikeit's fleet-threat
features) + my RL stability fixes (ent0.01, KL-floor, EP_LEN=498). The untested high-EV cell: this
combination has never been run at scale.

## Box allocation (RL is CPU-sim-bound -> prefer high-core over big-GPU)
| Boxes | Role | Notes |
|---|---|---|
| 1 (CPU) | `scrape_strong` daily, ≥1500 pure-2p, accumulate corpus | data is the lever (0.70+0.073·log10(N/978k)) |
| 1-2 (1 GPU ok) | train big az_train3+relpos BC warm-start on growing corpus | output `warmstart.pt` ({state,cfg}) |
| 5-6 (high-core) | parallel `az_pg5_relpos` PFSP runs from warm-start, varied seed/ent/KL_FLOOR/LEAGUE_FRAC | diversity -> pick best-vs-field |
| 1 | continuous gate: diverse pool + h2h vs pcrux n≥120 + 4P no-regress | promotion bar |

## Launch commands (verified shapes; from `merge/az_pg5-relpos`)
```
# data (box A) -- needs ~/.kaggle/access_token
python scrapers/scrape_strong.py --out data/strong_$(date +%F) --max_episodes 3000 --min_score 1500
# BC warm-start (box B) -- az_train3 lineage + relpos features
python az_train3.py data/strong_* models/warmstart 256 6
# RL moonshot (boxes C..H)
OPP="penguin_v1,producer_v2s" ENT_C=0.01 KL_FLOOR=0.05 LR=3e-5 EP_LEN=498 LEAGUE_FRAC=0.85 SHAPE=0.3 \
  python -u az_pg5_relpos.py models/warmstart.pt models/pg5r_<seed> 600 160 64 <seed>
# gate (box I)
python replikeit/eval/bench.py models/pg5r_*/it*.pt   # + vladkoch h2h vs pcrux n>=120
```

## Cost / time
At ~$0.187-0.40/h per box, ~8 boxes × ~3 days ≈ the bulk of the budget. Ivan's setup detaches (ours
didn't) so the runs survive unattended. Risk: throughput (python sim ~bounded); a JAX/vectorized env is
the long-term 20-30x unlock but is NOT a 4-day build.

## Open questions for the meeting
- Is 3 days enough for az_pg5_relpos to clear pcrux n≥120, or do we submit best-field as the moonshot?
- Distill a relpos TEACHER first (clean KL anchor) vs strict=False random-frozen teacher rel-head?
- Port replikeit's fleet-threat as node features into compute_R now, or run the plain relpos A/B first?
- Who owns which box / the gate? (avoid 5 people retraining the same warm-start)
