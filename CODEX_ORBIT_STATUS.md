# Orbit Wars status — Codex check 2026-06-07

## What I checked
- Read Claude Code logs/summaries and beleriand artifacts for the 2026-06-06/07 overnight run.
- Confirmed Kaggle submissions: no post-overnight top-BC submissions were made. Current best remains `anchor_v1` / safar1 clone at 1010.8.
- Overnight old top-BC candidates on beleriand are weak in local CV; do not spend ladder quota on them blindly.

## Important bug found
`scrape_episodes.py` was pairing `steps[t][p].observation` with `steps[t][p].action`.
The engine/replay convention appears shifted: `action[t + 1]` is the move chosen from `observation[t]`.

Patch applied locally and on beleriand:

```python
for t in range(max(0, len(steps) - 1)):
    cell = steps[t][p]
    next_cell = steps[t + 1][p]
    obs = cell.get("observation") or {}
    act = next_cell.get("action")
```

Physical validation on beleriand:
- old `scrape_data/top.pkl`: planet-hit rate 0.903, bad source 1039 / 40146 moves
- shifted `scrape_data/top_shift_quick.pkl`: planet-hit rate 0.994, bad source 5 / 38566 moves

So the scrape alignment bug is real.

## Shifted BC smoke result
Artifacts on beleriand:
- `scrape_data/top_shift.pkl`
- `scrape_data/feat_shift.npz`
- `scrape_data/pol_shift_s1300.pt`
- `submissions/bc_shift_s1300_t0.5/main.py`
- log: `logs/shifted_smoke.log`

Training:
- 321k shifted replay samples
- 2.0M featurized rows
- best val AUC 0.9600

CV, path-load, n=8:
- starter: WR 1.00, margin +1608
- echloe~800: WR 0.62, margin +594
- marwan~1000: WR 0.00, margin -2162
- safar1~1101: WR 0.00, margin -2149
- shuming: WR 0.00, margin -1899
- avgWR 0.325

Verdict: shifted top-BC is better than the broken scrape, but still not a submission candidate. Per-pair independent BC still fails against 1000+ heuristic families.

## Code changes
- `scrape_episodes.py`: fixed replay action alignment.
- `bc_mlp.py`: save best checkpoint by validation AUC, not blindly the final epoch.

## Recommended next move
Do not submit old overnight top-BC clones.

Next technical branch should target joint/action-plan structure:
- train stratified teacher-specific policies or a teacher-gated ensemble;
- model per-source/top-k target selection instead of independent per-pair Bernoulli;
- add a plan matcher / budgeted multi-launch decoder;
- use shifted scrape as the dataset base for BC->RL, not the old scrape.

## Follow-up: grouped ranker gate
Implemented a parallel grouped/source-target BC branch:
- `featurize_rank.py`
- `bc_rank.py`
- `pack_rank_policy.py`

Idea: for each `(state, source_planet)`, choose one target or noop using a
softmax over targets plus learned noop. This tests whether the independent
per-pair Bernoulli was the main bottleneck.

Engineering notes:
- Full grouped data is much larger than sampled per-pair BC. A 120k-state run
  hit disk quota after ~8.6M rows, so rank experiments should use `/tmp`, shards,
  or a streaming trainer.
- Raw grouped CE collapsed to always-noop. Fixed with positive-group weighting
  and balanced-accuracy checkpointing.

40k shifted-scrape gate on beleriand:
- data: `/tmp/top_shift_40k.pkl`
- featurized: `/tmp/rank_shift_40k.npz`
- model: `/tmp/rank_shift_40k.pt`
- logs: `logs/rank_40k_weighted.log`

Offline training was alive:
- best balanced val accuracy 0.6255
- final positive-target accuracy ~0.41, noop accuracy ~0.84

CV results:
- `submissions/bc_rank_40k_w_m0/main.py`: avgWR 0.200
  - starter 0.83
  - echloe 0.17
  - marwan/safar1/shuming 0.00
- `submissions/bc_rank_40k_w_mneg/main.py`: avgWR 0.233
  - starter 1.00
  - echloe 0.17
  - marwan/safar1/shuming 0.00

Verdict: simple per-source target ranking is worse than shifted per-pair BC and
is not a submission candidate. It is too coarse: likely loses multi-launch,
phase, and fleet-budget plan structure.

Next better branch: stratified teacher-specific shifted BC and a runtime
portfolio/gate, or a plan-level decoder that predicts compatible multi-launch
sets rather than exactly one target per source.

## Follow-up: shifted score-stratified per-pair BC
Ran cheap score-threshold stratification on the corrected shifted dataset,
testing Dmitrii's "stratify by teachers/strength" hint in the simplest form.

Artifacts/log on beleriand:
- log: `logs/shifted_strat.log`
- `submissions/bc_shift_s1400_t0.5/main.py`
- `submissions/bc_shift_s1500_t0.5/main.py`

Training:
- s1400 rows kept: 1,679,148; best AUC 0.9692
- s1500 rows kept: 1,309,218; best AUC 0.9679

CV, path-load, n=6:
- s1400: avgWR 0.300
  - starter 1.00
  - echloe 0.50
  - marwan/safar1/shuming 0.00
- s1500: avgWR 0.233
  - starter 1.00
  - echloe 0.17
  - marwan/safar1/shuming 0.00

Verdict: score-threshold stratification alone does not help. It is worse than
the shifted s1300 per-pair smoke (`avgWR=0.325`) and still not a ladder-submission
candidate.

Current best learned local candidate remains shifted s1300 per-pair, but it is
still below the safar1 anchor and should not consume submit quota.

Next serious direction should stop optimizing independent pair labels and move
to one of:
- clone a single strong submission lineage with a teacher-specific dataset and
  teacher-specific decoder;
- behavior-clone whole action sets with a set/autoregressive decoder;
- build an empirical plan scorer around compatible multi-launch plans, then use
  BC only as proposal/prior;
- restart PPO/APPO from corrected shifted BC, not from the misaligned scrape.
