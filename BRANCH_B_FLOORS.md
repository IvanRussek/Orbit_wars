# Branch B — capture-floor / shortlist knob sweep (2026-06-12) — CLOSED, 0 passes

Base = `submissions/beta4p_3_2/` (slawek Producer V2 + 4P reinforce_size_beta=3.2).
Gate = exact-engine CV on beleriand (`~/orbit-wars/cv2/`, `cv_tournament2.py` =
cv_tournament + `--seed`, balanced seats, n=150/run, jobs=25, OMP/MKL=1). Pass bar
WR >= 0.57 + independent-seed confirm. 2p knobs gated in 2p, 4p knobs (CONFIG_4P)
in 4p. Every 2p-knob variant pins CONFIG_4P at base values (clean single-mode
deltas; verified per-mode effective configs at build time).

`capture_overhead` was hardcoded 1.0 in the `capture_floor(...)` call inside
`plan_lite_waves` (main.py); all variants wire it as a `ProducerLiteConfig` field
(default 1.0 = no-op). Generator: `make_floor_variants.py` (rebuilds all 18 variant
dirs + flcombo deterministically). Knob-bind replay-diff check: capture_overhead
binds early (1-3/39 states), min_ships binds mid/late (4/27), dt/ot bind rarely
(~1/27), wv/sl/rb2p 0/27 sampled states (weakly-binding).

## Full results table (all vs beta4p_3_2, candidate-side WR)

| knob | value (base) | mode | seed | WR | margin | n | verdict |
|---|---|---|---|---|---|---|---|
| capture_overhead | 1.5 (1.0) | 2p | 2000 | 0.370 | -752 | 150 | FAIL |
| capture_overhead | 2.5 (1.0) | 2p | 2000 | 0.367 | -715 | 150 | FAIL |
| capture_overhead | 4.0 (1.0) | 2p | 2000 | 0.327 | -1015 | 150 | FAIL (monotone worse) |
| capture_overhead | 2.0 (1.0) | 4p | 2000 | 0.450 | -217 | 150 | FAIL |
| capture_overhead | 4.0 (1.0) | 4p | 2000 | 0.413 | -381 | 150 | FAIL |
| min_ships_to_launch | 6 (4) | 2p | 2000/4000/6000 | 0.570/0.560/0.530 | +496/+159/+160 | 450 | pooled 0.553 = noise floor |
| min_ships_to_launch | 9 (4) | 2p | 2000/4000 | 0.570/0.540 | +468/+2 | 300 | confirm fail, noise |
| max_offensive_targets | 8 (12) | 2p | 2000 | 0.327 | -198 | 150 | FAIL (narrowing hurts) |
| max_offensive_targets | 16 (12) | 2p | 2000/4000/6000 | 0.570/0.557/0.563 | +99/+115/-14 | 450 | pooled 0.563, never re-passed bar |
| max_defensive_targets | 2 (4) | 2p | 2000 | 0.443 | -238 | 150 | FAIL |
| max_defensive_targets | 6 (4) | 2p | 2000 | 0.557 | +36 | 150 | within noise |
| max_defensive_targets | 4 (2) | 4p | 2000/4000 | 0.560/0.467 | +421/-29 | 300 | reversed on confirm; vs producer_v2s 0.677 = base's own 0.670 -> no added value |
| max_sources_per_lane | 8 (12) | 2p | 2000 | 0.553 | +68 | 150 | within noise |
| max_sources_per_lane | 16 (12) | 2p | 2000 | 0.553 | +45 | 150 | within noise |
| max_waves_per_turn | 3 (6) | 2p | 2000 | 0.560 | +68 | 150 | within noise |
| max_waves_per_turn | 4 (6) | 2p | 2000 | 0.553 | +47 | 150 | within noise |
| reinforce_size_beta | 1.6 (2.2) | 2p | 2000 | 0.507 | -201 | 150 | FAIL |
| reinforce_size_beta | 2.8 (2.2) | 2p | 2000 | 0.507 | -44 | 150 | FAIL |

## Combined variant flcombo_ot16_ms6 (ot 16 + min_ships 6, 2p; 4p pinned) — FAILS

| seed | WR | margin | n | same-seed/pool mirror |
|---|---|---|---|---|
| 2000 | 0.600 | +217 | 150 | 0.553 |
| 4000 | 0.553 | +59 | 150 | 0.483 |
| 6000 | 0.547 | -377 | 150 | 0.380 |
| 8000 | 0.537 | +126 | 150 | 0.447 |
| **10000-10599 (decisive)** | **0.528** | **-42** | **600** | **0.502** (+201) |

4p sanity (config pinned): 0.483 n=90 = mirror, as designed. Estimate declined
monotonically with every refresh (0.600 -> 0.528); decisive fresh block shows
+0.026 over its own same-pool mirror (1.3 sigma) with NEGATIVE margin. The earlier
"beats mirror 4/4 by +0.09" pattern was noise selection (small-n mirror dips).
NOT submit-worthy; a ladder-relevant edge (>= +0.07) is excluded at 95%.

## META-FINDING: 2p harness noise at n=150 is ~2x binomial

Mirror control = producer_v2s vs beta4p_3_2 (verified byte-identical in 2p incl.
orbit_lite/): n=150 WR by seed set = 0.553 / 0.483 / 0.380 / 0.447; at n=600 fresh
= 0.502. No systematic side bias, but per-seed-set spread is ~2x binomial SE
(timing nondeterminism in producer soft-budget branches + per-seed map families).
Consequences:
- WR 0.57@n=150 sits INSIDE the mirror band — the historical gate cannot resolve
  effects < ~+0.10; all past single-run 2p "positives" at 0.55-0.62 are suspect.
- New gate protocol for 2p: pooled n >= 600 over fresh seeds WITH a same-pool
  mirror arm (producer_v2s is a free mirror); only believe deltas that survive it.
- 4p equivalent confirmed again: dt4p_4 0.560 -> 0.467 reversal (same pattern as
  the etas20 0.600 -> 0.407 lesson).

## Conclusion / recommendation

- **0 validated passes out of 18 variants + 1 combo.** This was the floor/shortlist
  axis — the last untouched knob family. Together with the 12 prior falsifications
  (roi inert, eta knobs, behavior bolt-ons, 2p coordinate descent), slawek's
  Producer V2 config is now demonstrated to be a tight local optimum on EVERY
  scalar-knob axis: capture floors, shortlist widths, source masks, wave caps, and
  2p beta. The 13th falsified family.
- Genuinely informative negatives: capture_overhead is monotone-bad in both modes
  (the bare ceil(defenders+1) floor is already correct — the planner relies on
  exact projected garrisons, extra static margin just declines good captures);
  narrowing shortlists (ot 8, dt 2) is clearly bad — the planner needs its wide
  candidate set; 2p beta is flat-to-negative in both directions (2.2 well-tuned).
- **Keep `submissions/beta4p_3_2/` unchanged as the base/anchor.** Do not spend
  more compute on scalar knobs of this planner. The remaining levers are the
  structural ones already queued in memory: v7 exact-sim rollout with the shadow
  opponent model + V-terminal, and family-level mechanism ports (vkhydras
  accumulator/reserve).
- Artifacts: variant dirs `submissions/{co2p_*,co4p_*,ms2p_*,ot2p_*,dt2p_*,dt4p_4,
  sl2p_*,wv2p_*,rb2p_*,flcombo_ot16_ms6}/`, generator `make_floor_variants.py`,
  seed-capable harness `cv_tournament2.py` (also on beleriand cv2/), gate JSONs on
  beleriand `~/orbit-wars/cv2/fl*.json`, logs `fl*.log`.
