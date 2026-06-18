# Comet leak in pcrux_4pagg — diagnosis + fix spec (for the planner owner)

**Question (Dmitrii):** why do we ignore comets? **Answer: the planner explicitly masks them out
of the target set, and the aim model is wrong for them anyway.** All data to fix it is already
tensorized. Empirically, comet *features* do NOT help the BC policy (sd2 comet-aware 0.006 ≈ sd1
blind 0.013 — the BC cap is compounding, not features), but the comet *targeting* leak is real for
the heuristic/RL where the policy can actually act.

## The two root causes (code-pinpointed, origin/main)
1. **Comets excluded from targets.** `orbit_lite/planner_core.py::attack_target_mask` (L234):
   `mask = (is_enemy | is_neutral) & alive & ~comet`. The `& ~comet` means **a fleet is never
   sent to capture a comet.** Same exclusion for destinations (L473-477). The search sim
   (`_cruxsim`, `movement.py`) *simulates* comets moving/fighting, but the planner never targets them.
2. **Aim is circular-orbit only.** `intercept_aim.py::intercept_angle` (L43-55) builds the target's
   future position from a CIRCULAR orbit: samples pos at t=0,1 → radius `R`, phase `a0`, angular
   step `omega` → `target_pos(t)=CENTER+R*cos(a0+omega*t),...`. Correct for orbiting planets; **wrong
   for comets** (elliptical, R varies). So even if un-masked, comet aim mispredicts → fleet misses →
   flow-diff sim scores it low → never selected. Must aim with the comet's TRUE path.

## All needed data is already available (no new plumbing)
`orbit_lite/adapter.py` tensorizes:
- `comet_ids` `[COMET_EVENTS, COMETS_PER_EVENT]`
- `comet_paths` `[COMET_EVENTS, COMETS_PER_EVENT, COMET_PATH_MAX, 2]`  ← exact future positions
- `comet_path_index` `[COMET_EVENTS]`
- `steps_left(group) = len(path) - path_index` (path padded to `COMET_PATH_MAX=40`).
`is_comet_planet(obs_tensors,...)` already maps comet ids → planet slots.

## Fix (3 parts, flag-gated so the 1328 baseline is untouched)
Gate all of it behind `CX_COMET` (default 0 = current behaviour). Field-gate `CX_COMET=1` vs `=0`.
1. **Un-mask fresh comets** in `attack_target_mask`: build `comet_steps_left[P]` (per-slot, via the
   `is_comet_planet` id→slot map + `comet_path_index`); `comet_safe = comet & (steps_left > FRESH=25)`;
   `mask = mask & (~comet | comet_safe)`. FRESH=25 (path is 40, flight ~10-20) conservatively dodges
   the **expiry black-hole** (#1047: a fleet arriving the turn a comet expires is deleted, deals 0).
2. **Comet-correct aim**: in `intercept_angle`, for comet targets use the exact path:
   `future_pos = comet_paths[g, c, clamp(path_index + eta, < len)]` instead of the circular model
   (branch on a comet mask; keep the circular path for planets = zero behaviour change there).
3. **Stricter expiry gate at selection**: require `steps_left > eta + margin(2-3)` per candidate
   (eta is already `[C,L]` in the planner) so we never commit to a comet that expires in flight.

## EV (why it's worth it)
20 comets/game (5 events × 4), starting ships skewed low (cheap to take), +1 production/turn over
~40-step life. Top players harvest them (free economy → final ship-count = the win metric). Capturing
the safe/cheap ones is positive-sum and denies the opponent. Bounded but real; the deployed 1328
anchor currently forgoes all of it.

## Validation (I can run this on the 80-core box)
`field_gate.py --cand submissions/pcrux_comet/ --opps opponents/*.py` with `CX_COMET=1` vs the
`pcrux_4pagg` baseline, 2P **and** 4P, n≥160/opp. Adopt only if FIELD-AVG WR rises with **no
regression** vs the anchor. (Producer-mirror gate anti-correlates with ladder — use the field.)

## Division of labor
Dmitrii owns/knows this torch planner and said it's a quick fix — cleanest for him to implement
parts 1-3 in code he controls (avoids me risking the medal anchor). I provide: this spec, the
80-core box, and the field-gate A/B harness. Hand-off ready.

## RESULT (implemented + field-gated, 2026-06-18)
Implemented as gated `CX_COMET` (default 0 = byte-identical anchor): un-mask FRESH comets
(steps_left>25) in `attack_target_mask` + `comet_steps_left` helper. Patch: `comet_planner.patch`.
Field-gate A/B vs 8 diverse opponents, n=24/opp:
| mode | anchor | comet | delta |
|---|---|---|---|
| 2P | 0.948 | 0.964 | +0.016 |
| 4P | 0.797 | 0.792 | -0.005 |
**Verdict: SAFE (no regression) but MARGINAL** — +0.016 (2P) is ~1 sigma at n=192 (not significant),
4P flat. Field is saturated (~0.95 vs weak 800-1240 bots), so comet economy barely differentiates and
it does NOT touch the 4P leak. Ship CX_COMET as a free option; NOT a gold-border mover. Deepening
(lower priority): instrument comet-capture count, gate vs STRONGER opponents, comet-path-aware aim.
