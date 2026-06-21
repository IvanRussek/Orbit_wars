# BC data-cleaning: down-weight degenerate launches (Dmitrii's idea, R3 data-quality lever)

Max found "BC with new FEATURES ≈ 0" and the reports found the pair-bias HEAD is dead (−0.017) —
both point the same way: **the BC lever is DATA, not features** (R3: "the clone ceiling is a
data-quality limit, not a method limit"). This targets that.

## The problem, measured (local demonstrator games, `bc_clean_analyze`)
Even strong demonstrators emit wasted launches the BC net then clones:
| demonstrator | doomed (ships ≤ garrison-at-arrival) | tiny (<5) | void (hits nothing) |
|---|---|---|---|
| producer 2p | 5.0% | 2.5% | ~10%* |
| pcrux 2p | 7.0% | 0% | ~11%* |
| producer vs weak-800 | **18.1%** | 0% | 6% |

\*"void" is partly a measurement artifact (my first_collision vs the engine's aim) — treat with caution.
The robust signal: **~5-7% of even strong-play launches are "doomed" (can't capture their target)**, and
weak players ~18%. The BC clones this. (This is exactly Dmitrii's "fires a 200-fleet then a mini 2-3 fleet".)

## The fix (`bc_clean.py`) — gentle, streaming-safe
A chunk of "doomed" launches are **legit multi-wave STREAMING** (each wave alone looks doomed, the
stream captures). So we DON'T hard-drop doomed — we re-weight:
- **`launch_weight(ships)`** — CE sample weight ∝ fleet size (cap 40). Decisive launches dominate the
  gradient; tiny ones contribute ~nothing. (Local check: shifts gradient share to winning launches
  24%→33%. Modest alone — a big doomed launch still gets weight.)
- **`combined_weight(ships, garrison_at_arrival, target_is_mine)`** = size-weight × `DOOMED_PENALTY`
  (default 0.3) when the launch can't capture. Targets the waste DIRECTLY; streaming survives at reduced
  (not zero) weight. **A/B `DOOMED_PENALTY` ∈ {1.0 off, 0.5, 0.3, 0.0 hard-drop}.**
- **`is_noise(ships)`** (ships < 3) → convert to NOOP. Catches Dmitrii's "2-3 ship" junk (0% in producer
  data, but present in the diverse scraped corpus).

## Integration (svbc `replikeit/sv/dataset.py`, at label build)
For each launched source with `ships` (and its target via the same first_collision/ships_needed you
already compute):
```python
import bc_clean
if bc_clean.is_noise(ships):
    label = NOOP                                   # drop pure-noise micro-launch
w = bc_clean.combined_weight(ships, garrison_at_arrival, target_is_mine)   # or launch_weight(ships)
# keep NOOP / no-launch samples at NOOP_WEIGHT (~1.0) so the 95%-NOOP prior is intact
loss = (w_batch * per_sample_ce).sum() / w_batch.sum().clamp(min=1)
```

## Honest scope
- The DEGENERATE-launch finding is real and quantified locally. The FIX's logic is validated (it
  down-weights junk, keeps decisive moves directionally).
- **Impact on the real 9M corpus is the team's A/B** — I don't have the corpus (beleriand/HF) and can't
  train BC locally. R3 says data-quality is the right category; whether this specific clean lifts
  composite/ladder is decided by your A/B (cleaned vs raw, same recipe, gate vs pcrux n≥120 + ladder).
- Pairs naturally with Egor's strong features (already in) — features were ~flat per Max, so spend the
  BC budget HERE (data) not on more features.
