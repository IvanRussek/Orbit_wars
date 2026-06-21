# Supervised (Behaviour-Cloning) Line — Orbit Wars

My lane: a **properly-built** BC policy. The repo's earlier BC died (bc_mlp ladder
**727**, BC-of-producer 0.0) — but for *fixable* reasons. This rebuild fixes each,
and doubles as the warm-start the team's RL needs (RL_RECIPE §8: PASS ≥0.30 vs
producer standalone).

## Why the old BC failed, and the fix

| Old failure | Cause | Fix here |
|---|---|---|
| ladder 727 | 60k-param flat-MLP, 24-dim per-pair feats | entity transformer, per-planet tokens + attention |
| 0.0 vs producer | cloned a *search bot* (can't clone lookahead) | clone **diverse rating-filtered winners** from published episodes |
| target acc 0.37 | independent per-pair launches | per-source **pointer** over all planets + NOOP |
| ~96% NOOP, inert | capture-only target space | **reinforce + capture** in one target space (66% of strong launches are mine->mine) |
| 76.5% action cap | broken aimer | reuse `orbital.robust_aim` (engine-exact, 99.6% coverage) |
| validated on mirror | proxy inversion | gate on the **diverse pool** (`eval/bench.py`) |

## Data
- Source: Kaggle's *published* daily episode datasets `kaggle/orbit-wars-episodes-<date>`
  (CC0, ToS-safe — no rate-limited `ListEpisodes` scraping / ban risk).
- Each episode JSON: `steps[t][seat]={observation,action}`. **Pairing = (obs[t],
  action[t+1])** — verified at 0.955 ship-availability coverage (same-index = 0.21).
- Winner = `argmax(rewards)`. No per-replay rating, so filter by player **name ->
  Elo** via the leaderboard CSV (`ratings.py`). Rating stored per sample => the
  filter is a train-time knob.

## Pipeline (`replikeit/sv/`)
`fetch.py` (download, base env) -> `parse.py` (replay->samples) ->
`features.py` (entity tokens, **canonicalised to my quadrant**) +
`labels.py` (`first_collision` maps launch->target; per-source target+frac) ->
`dataset.py` (padded npz shards, split by game) -> `model.py` (entity
transformer + pointer + frac heads) -> `train.py` (GPU, ml_env) ->
`infer.py`/`bots/svbc/main.py` (torch fwd + `robust_aim`) -> `eval/bench.py`.

## Key metrics
- offline: **acc_launch** (top-1 target acc on real launches; forum plateau ~0.37)
- real: **bench composite** = 0.5*wr2p + 0.5*place4p vs diverse pool (the gate)

## Constraints (resolved)
- **torch IS available at eval** (pcrux/rlres run torch on the ladder) -> ship torch.
- 1s/turn budget; svbc measured **~19 ms/turn**. `__file__` is undefined when
  kaggle exec's the agent -> entry locates repo via cwd walk, not `__file__`.

## Log: `replikeit/results/sv/loop.tsv`
- it0 bc_dev (209g, 0.44M): composite 0.333 (2p WR 0, wiped)
- it1 bc_v1 (377g, 1.3M, r>=1300): composite 0.372 (2p WR 0.078)
- diagnosis: seat asymmetry (seat1 goes inert, 0 moves/turn) + over-send
  (avgFrac ~0.9 -> expand-then-wipe) => added geometric canonicalisation (it2).
- it2 bc_v2 (+canon): 0.418
- **it3 bc_v3 (+fleet/threat awareness): 0.581** (def0); +defensive reserve:
  def1.5=0.658, def2.5=0.666 (2p WR 0.59, beats 1240 producer). THE unlock —
  the model was blind to in-flight fleets.
- it4 bc_v4 (d256/L5, 244k samples, def2.0): **composite 0.680**, acc 0.489.
  Packaged self-contained -> submissions/svbc_v1 (parity 0.6797).

## Ladder submission
- 2026-06-18: svbc_v1 submitted (defend 2.0). Ground-truth test of whether the
  diverse-pool composite transfers. Warning baseline: team's exp2i BC had offline
  val F1 0.787 but **ladder 430** — offline != ladder; our composite is a
  real-engine multi-opp proxy (stronger), but unproven for BC until this lands.

## LADDER GROUND TRUTH (the decisive result)
- **svbc_v1 (composite 0.68 local) -> ladder 632.7.** +200 over the team's prior
  BC (exp2i 430) but ~600 BELOW the heuristic floor (~1230).
- **The diverse-pool composite massively OVER-predicts the ladder.** My 8-bot
  scraped pool (1100-1240) is too weak/narrow; beating it != ladder rank. This
  is the team's "calibrated proxy = mirage" law, now confirmed for BC too.
- Implication: only the ladder (or a HARD pool of strong bots) is trustworthy.
  Pure BC at my scale (~300k states, 4M params) is NOT ladder-competitive vs
  heuristics. vkhydras hit top-20 with BC at ~100x the data (28M states) — the
  gap is scale, which 429 limits + time block.
- **Highest-value use of this BC = RL warm-start** (repo verdict + forum): it
  beats the producer ~0.5 locally, clearing the RL launchpad bar (>=0.30), so it
  gives the team's RL a real start vs the 0.0-from-random stall.

## Search layer (sim.py rollout)
- Adaptive-defend rollout search (pick best defend per turn by 1-ply opponent-
  pass rollout): local composite 0.714 -> 0.749, ~31ms/turn, survives full games
  (no wipes). Robustness may transfer better than raw policy — test by submitting.

## Data-scaling experiment (b) — RESULT: flat at achievable scale
- Kaggle daily-episode download = a **rolling quota** (~170 files/open window,
  >1h cooldown). Built a ban-safe probe-gated auto-fetcher (`sv/auto_fetch.py`).
- Grew corpus 1317 -> 1908 games (1.45x; quota-limited).
- Hard-pool gate (6 strong bots), same n: bc_v5(1317) **0.635** ~ bc_v6(1908) 0.619
  > bc_v6big(d384/L8, 11M) 0.603. acc_launch rose 0.46->0.55 with data, but
  real strength flat-to-down (clone ceiling); the 11M model OVERFIT.
- **Verdict:** at 1.5x, scaling doesn't move the trustworthy gate. A real BC
  breakthrough needs ~28M states (100x, vkhydras) — infeasible under the quota.
  bc_v5/bc_v6 are co-best. Bigger models need much more data.

## Next levers (in order)
1. Scale corpus to ~4000 games (~1M samples) + bigger model (in progress).
2. Re-tune defend (high-n) on the scaled model.
3. If gap to gold remains: **value head + 1-ply search** (the #1 bot's edge; the
   documented way to *surpass* a clone). Needs loser data for value + a fast
   1-step sim (repo sim.py). Gate decision on the svbc_v1 ladder result.
