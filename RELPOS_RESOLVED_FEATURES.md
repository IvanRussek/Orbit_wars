# Lever 3: resolve compute_R's raw geometry into tactical FEATURE VALUES (RF 11 -> 17)

The reports are explicit: the learned per-pair pointer-bias **head** benchmarked DEAD everywhere
(-0.017, neutral) — "data, not that head, is the lever." So the lift is in the **feature VALUES**, not
extra head capacity. `compute_R` was carrying a binary `reach=1.0` and throwing away `solve_intercept`'s
ETA; `feat_smart.py` (built, self-tested, never wired) shows the resolved upgrade. This wires it in.

## What changed (`az_relpos.py::compute_R`, RF 11 -> 17)
Unchanged 0-10 (geometry + crude net-ships + 3 comet). Added:
- **11 eta_norm** — arrival time / 50 (was discarded)
- **12 need_norm** — `ships_needed(tgt, eta, me)` / 50 = the garrison-at-arrival a fleet must beat
  (production grows it over eta) — the producer's *own* capture predicate, not a geometry flag
- **13 surplus** — `tanh((src_ships - need)/20)` = can THIS source actually take it (resolved net-ships)
- **14 can_take** — `src_ships > need`
- **15 holds(j)** — sign-resolved garrison of target j after its soonest incoming wave (+ survives / - falls)
- **16 urgency(j)** — `exp(-soonest_enemy_eta/12)` (imminence of the threat on j)
Also: comet `capturable_before_expiry` (idx 10) now uses the real ETA (`eta < remaining_life`) instead of
the `d/3` travel-time guess. holds/urgency need incoming fleets → new optional `fleets=` arg.

## Integration (done on this branch)
- `compute_R(..., fleets=None)` — back-compat: omit fleets → node feats 15-16 = 0, shape still grows to RF=17.
- Both callers now pass fleets: `az_pg5_relpos.py::_fwd` (`fleets=fleets`) and `az_actor_relpos.py` (`fleets=fleets`).
- **RF changed 11 -> 17:** any cached R in npz datasets must be REGENERATED, and the `rel` head re-created
  (it's `nn.Linear(RF, d_model)`). This is free for the warm-start: `rel` is fresh + zero-init by design
  (relbias=0 at init → net == BC warm-start), so the BC encoder/pointer state_dict still loads unchanged.
  Only the (always-new) rel head sees the new RF.

## Validated
`python3 az_relpos.py` self-test + an end-to-end check: shape (32,32,17); resolved edge ranks a weak
neutral (surplus +0.97, can_take=1) above a strong enemy; a 60-ship-blitzed planet resolves holds=-0.91,
urgency=0.85; `make_net_relpos` forward at RF=17 returns logits (1,32,33)/size/value; fleets-omitted path
still works.

## A/B (offline can't judge — anti-correlation law)
Train the spine recipe twice on the same base/data: R with RF=11 (old) vs RF=17 (resolved). Gate on the
diverse pool (n>=120, LCB) + a ladder probe. If resolved-R lifts the probe, the feature-VALUE thesis holds.
Cost is ~free: the eta/ships_needed solves are the same O(N^2) intercepts reach already paid for.
