# Smarter features — Egor's node threats × relpos edges, upgraded RAW→RESOLVED (2026-06-19)

"посмотри ветку егора, он умные фичи придумал, еще поумнее сделать" — done.
**Egor = replikeit** (egorprihodko8@gmail.com). His branch = `origin/replikeit/autoresearch`; his smart
features = `replikeit/sv/features.py` (FEAT_V3). Prototype of the upgrades (verified): `src/feat_smart.py`.

## What each teammate's features already do
- **Egor / FEAT_V3 — NODE tokens** (`sv/features.py`, DP=17): owner one-hot, **canonical-rotation
  seat-debias** (90° symmetry → kills map/seat bias), orbital flag, log-ships/ships/prod/radius, and the
  smart bit: **engine-exact fleet-threat** via `first_collision` — per planet: incoming enemy ships,
  incoming own (reinforce), soonest-enemy ETA (cols 14-16).
- **Ivan/Max / relpos — EDGE bias** (`az_relpos.compute_R`, RF=11): log-dist, sin/cos bearing, sin/cos
  orbit-phase, **`reach`** (binary `solve_intercept` sun-safe feasibility — the silver→? unlock), net-ships
  proxy, and **comet** (is_comet, remaining-life, capturable-before-expiry).

## The gap = both stop at GEOMETRIC/RAW; make them TACTICAL/RESOLVED
The engine already exposes the resolved primitives both feature sets ignore:
- `solve_intercept(...)` returns **`(angle, eta, aimx, aimy)`** — relpos uses only "not None" and **throws
  away the ETA**.
- `orbital.garrison_at(tgt, eta, me)` / `ships_needed(tgt, eta, me)` already compute the
  **garrison-at-arrival** (enemy planets grow by `prod·eta`) a fleet must beat — **nothing uses them in
  the feature path.**

### Upgrade 1 — EDGE takeability (replaces relpos binary `reach` + naive net-ships)
`reach ∈ {0,1}` → `[reach, eta_norm, ships_needed_norm, surplus, can_take]` where
`surplus = tanh((src_ships − ships_needed(tgt, eta, me))/20)`. Now the edge carries the move predicate
that actually matters: *how soon, how many ships does the garrison demand at arrival, and can THIS source
afford it* — not just "is there a sun-safe path." (Verified in `feat_smart.py`: weak neutral surplus
+0.97/can_take=1; strong-enemy-behind-the-sun reach=0 — correctly sun-occluded, because the (30,30)→
(72,70) path passes ~0.7 from the centre, inside the r=10 sun.)

### Upgrade 2 — NODE holdability + threat-windows (upgrades Egor's 3 flat scalars)
Egor gives raw incoming/eta; the net must infer survival. Resolve it:
`holds = tanh((my_ships + my_prod·eta_en + inc_my − inc_en_total)/30)` — sign = survives the next wave or
not. And bucket incoming-enemy ships by arrival window (≤8, ≤20, >20 ticks) so the net sees a **5-tick
blitz vs a slow trickle** (same total, very different response). (Verified: a planet under a 60-ship
<8-tick blitz resolves `holds=-0.91`, urgency 0.85.)

### Upgrade 3 — unify comet awareness across node AND edge
relpos has comet on edges only; Egor's node has none. Add `is_comet`/`remaining_life` to the NODE token
too, so "should I even hold/keep launching from this body" is a node signal (comet leaving = garrison lost
to the #1047 black-hole), not only an edge-targeting signal.

## Integration (where it lands)
Target lineage = **az_train3 (PF=20)** — the net `az_pg5` trains (load-bearing: az_pg5 loads
`AZ.make_net`+`load_state_dict`). Concretely:
- add Upgrade-2 node features (+6 cols incl windows+holds) and Upgrade-3 comet (+2) to az_train3's
  featurizer → PF grows; keep canonical-rotation from Egor.
- extend `compute_R` edge dims with Upgrade-1 (reach→5 cols) → RF grows; `make_net_relpos`'s `self.rel`
  Linear(RF,…) auto-adapts.
- both feed `make_net_relpos` → the verified `az_pg5_relpos` (branch `merge/az_pg5-relpos`).
Cost: Upgrade-1 is O(N²) `solve_intercept` — **the same solves relpos already pays**, now we keep their
ETA/need instead of discarding it (≈free). Upgrade-2 reuses Egor's single `first_collision` pass (≈free).

## Corpus (Max's HF upload — the moonshot's missing data)
`velocycle/orbit-wars-episodes`: **~35k episodes, 14.8 GB, raw Kaggle episode JSONs, both agents ≥1500
ELO**, per-date `episodes/<date>.tar.gz`. Same format `sv/dataset.py` / `scrape_strong` already parse →
featurize with the upgraded featurizer → big BC warm-start. ~35k games × ~200 usable pairs ≈ several M
elite states (scaling fit: 6M→0.758, ~25M→~0.79 offline).

## Honest caveat (so we don't repeat the trap)
BC alone CAPS (svbc_v1 → ladder 632). These features are not a standalone-BC win — they raise the ceiling
of the **moonshot net** (better BC warm-start + a richer-featured `az_pg5_relpos` RL net). Validation =
the moonshot run on the ≥1500 corpus + the n≥120 vs-pcrux gate, NOT an offline composite (which lies).
