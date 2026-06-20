# Heuristic levers into the gold plan: league diversity (A) + stronger teacher (B)

Raw heuristic *bots* are ladder-capped (~1230-1330; pcrux_4pagg is the floor and no learned net
has beaten it). So this is NOT another bot. These two deliverables feed the **learned-net gold
push** at the exact two places the GOLD_SCALE_PLAN is structurally short. Both validated by
`_validate_heur.py` (legal moves; new teacher candidates land on-target; 40-tick live sim crash-free).

Offline can't judge either of these (composite over-predicts ladder ~600 Elo / anti-correlates).
They are *inputs to training*; the only verdict is whether the net trained with them ladders higher.

## (A) Three stylistically-distinct sparring bots — break the pool-specialist trap

**Why.** R1 measured it: every league opponent is producer-lineage → oracle-router coverage ≈ 0 →
the net best-responds to the producer family and ladders ~964 while acing the gate. The fix R1/R2
name is a *stylistically distinct* opponent. These three span the style axes the producer never shows:

| bot | style | what it teaches the net |
|---|---|---|
| `opponents/spar_blitz.py` | all-in mass concentration on ONE target | face/punish fleet consolidation |
| `opponents/spar_turtle.py` | passive hoard, only cheap-neutral grabs | passivity is beatable → reward expansion (counters the SP-collapse equilibrium) |
| `opponents/spar_swarm.py` | breadth land-grab, min-force to nearest unclaimed | rapid early expansion (the 4p opening leak) |

Self-contained (stdlib `math` + `opponents/_spar_core.py`, engine-faithful aiming mirrored from
`_cruxorb`). They need not ladder well — only force the net off the producer-best-response attractor.

**Wire-in (one env string each loop):**
- `az_pg5.py` / `az_pg5_relpos.py` / `selfplay.py`: extend `OPP=` to include the sparrers, e.g.
  `OPP="producer_v2s,penguin_v1,spar_blitz,spar_turtle,spar_swarm,hsearch_v1"` (PFSP weight
  `w_i=WR_i(1-WR_i)+floor` already up-weights the ones that are neither free wins nor free losses).
  Also drop in `hsearch_v1`/`pcrux_v1` — search-class is itself a non-producer style.
- Add the three to `replikeit/eval/pool.py` so the **gate** measures diverse-field WR (the trustworthy
  signal), not "beats producer clones."
- Loader: az_pg5 imports opponents by name from `opponents/<name>.py`; these expose `agent(obs, config=None)`
  and return `[[from_id, angle, ships], ...]` like every other opponent.

## (B) Stronger UNBOUNDED hsearch teacher — richer strike grammar

**Why.** R2 proved the teacher is the load-bearing ingredient (pure SP 0.810 vs teacher 0.866, +0.05),
and producer-teacher ≈ hsearch-teacher (tie) → a **deeper/odder** teacher is the untested lever. A
selector can't pick a move the search never proposes; hsearch's grammar was only `strike1/2/3 + estream`
at the single richest-production target. Added three candidates (`submissions/hsearch_v1/main.py`):

- `synccap`  — minimum-winning consolidation onto the richest-production enemy (cheapest WINNING
  force = `ships_needed` = enemy_at_arrival+1, fanned from nearest sources). The producer's own
  capture logic, surfaced as an aggressive concentration plan.
- `leaderbash` — full concentration onto the LARGEST enemy garrison (anti-snowball / leader-suppress;
  the 4p "don't fall behind" forensic).
- `cometgrab` — capture a comet planet reachable BEFORE it expires (`_comet_life` from the comet path;
  the documented comet sim→real gap).

Every launch is re-aimed and validated by `first_collision` (lands on the intended target).

**Floor-safe by default.** Gated behind `HS_EXTRA_STRIKES` (default `"0"` → the shipped floor is
byte-identical; `EXTRA_KEYS` only appended to the candidate set when the flag is on). The value-led
rollout + `CRUX_MARGIN` guard still decide whether any candidate is committed, so it cannot regress play.

**Wire-in:** run hsearch as the teacher with the extras + unbounded search:
```
HS_EXTRA_STRIKES=1 HS_CRUX_LO=0 HS_CRUX_HI=1 HS_MAX_CRUX=500 HS_PER_TURN_CAP=2.5   # teacher
# (omit HS_EXTRA_STRIKES, or set =0, for the shipped floor submission — identical to before)
```
Note: the teacher env knobs (`HS_*`) referenced by the recipe must be read by hsearch; `HS_EXTRA_STRIKES`
is wired here, the search-band/budget knobs (`HS_CRUX_LO/HI/MAX_CRUX/PER_TURN_CAP`) are the existing
`CRUX_LO/HI/MAX_CRUX/PER_TURN_CAP` params — expose them via `os.environ` in the teacher launcher if not already.

## Cheap A/B (the only valid test)
Train the spine recipe twice on the same base: (1) current producer-only league + plain teacher;
(2) league += {spar_blitz,spar_turtle,spar_swarm,hsearch} and `HS_EXTRA_STRIKES=1`. Gate on the diverse
pool (n≥120, LCB) + a ladder probe. If (2) lifts the probe → the pool-specialist trap was the binding
constraint and these are the heuristic levers that move it.
