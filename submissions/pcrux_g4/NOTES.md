# pcrux_g4 — notes (what was done)

A 4p-hardening variant of `pcrux_v1`, our silver anchor. Ladder ~1217 (silver), live
alongside `hsearch_v1` as the tracked finals pair.

## What it is
- **2p path: byte-identical to `pcrux_v1`** (the 1257-peak bot): producer flow-planner
  base + crux deep-rollout search on contested 2p turns + strong-BC policy proposing
  M=8 sparse-strike candidates, value_mlp_v3 terminal, bulletproof overage guard.
  `policy.pt` is bundled in `submission.tar.gz`.
- **4p path: adds a threat-scaled source-reserve guard** (the only change vs pcrux_v1),
  controlled by env `G4_RESERVE` (baked default `0.5`; `0.0` == pcrux_v1).

## Why (the 4p leak it targets)
Loss-forensics (BRANCH_C) showed the bleed is **4p, not 2p**: our 4p WR ~37%, with
13/15 4p losses ending in **early elimination** — we drain frontline garrisons to keep
expanding while 2+ opponents gang us (losses absorb ~1.75× the attacking ship volume of
wins; vickimar-family big-fleet bot present in 7/15 4p losses, 0/9 wins). 4p is ~half the
ladder, so this is the single biggest lever for our ladder Elo.

## The mechanism (one graft, 4p-only)
In `producer_core.plan_lite_waves`, before fleet sizing, hold back a defensive reserve on
each **source** planet proportional to the reachable enemy mass at that source
(`cheap_enemy_pressure`, already computed for the regroup gradient):

    drain = (drain - G4_RESERVE * enemy_mass[source]).clamp(min=0)

So under multi-enemy pressure we stop over-draining border garrisons. The 2p path is
untouched (`player_count < 4` -> guard disabled), so it cannot regress below pcrux_v1 in 2p.

## How it was gated
Offline 4p validation via `cv4p_pool.py` (the ladder-faithful 4p metric: P(A outranks B)
over all seat permutations) vs `producer_v2s` in a **vickimar-family pool** (the bots that
actually gang us). Delta-isolated (same base, guard on vs off):

| G4_RESERVE | wrA_over_B (vs producer_v2s, vickimar pool, n=80) |
|---|---|
| 0.0 (base) | 0.544 |
| **0.5 (shipped)** | **0.562** |
| 1.0 | 0.525 (over-passive) |

Honest read: +0.018 at 0.5 is **within noise (n=80)**; mechanically sound but not a proven
win. Per the project's methodology law (offline gates only sanity/timing; the live ladder
is the only strength signal, and offline-vs-clone anti-correlates), this was submitted as a
**low-risk swing**: 2p == the 1257 anchor (no downside), 4p targets the documented leak.

## Build / files
Self-contained Kaggle archive `submission.tar.gz` (main.py at root + `producer_core.py`,
`orbit_lite/`, `_cruxsim/_cruxorb/_polkit`, `value_mlp_v3.json`, `policy.pt`). Built from
the loose source here; `policy.pt` is gitignored as a loose file but bundled inside the
tarball (extract from `pcrux_v1/submission.tar.gz` to rebuild). Imports resolve with no
`__file__` (Kaggle exec) via the cwd-fallback shim. Smoke-tested: imports clean, `agent`
callable, 0 crashes in 4p.

## Status / verdict
Live ~1217 (silver). The 4p guard's true effect is unconfirmed (offline within noise;
the live ladder is the judge). It is the best available local 4p variant — all other local
heuristic levers tried this cycle (enemy-prod scorer bias, crux margin/band/budget sweeps,
4p top-2-combat exploit) were falsified or inert. Gold (~1469) is out of reach for any
local heuristic; it requires the learned-policy / search-distill track on the training
server (see `beleriand_search_distill.sh`).

## Companion submission — hsearch_v1 (the swing slot)
`submissions/hsearch_v1/` (already in repo). G2 heavy-search: pcrux base + Jake-recipe
strike candidates (1-3 biggest planets full-drain at richest enemy-production target,
bypassing the producer per-turn floor) + FULL overage budget (~24 searches/game, bowwow-
style) + value-led terminal, zero conservatism, band 0.30-0.70. 4p byte-identical. The
gold-band-class swing (bowwow/flg lineage); live ~1212.
