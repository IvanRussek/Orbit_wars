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
