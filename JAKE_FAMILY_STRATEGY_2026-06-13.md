# ORBIT WARS — Jake-Family Strategy (2026-06-13)

## 1. Honest framing

The board changed: `crux` is a **validated deployable search edge** (+0.05–0.08 real-engine
win-rate over plain producer, paired env_gate, live and winning ~0.80 of early games). That
falsifies the old "search is dead, only tune the producer config" belief and **opens the search
family** — the same lineage as ladder ranks 2–8 (1530–1660) and the 1500-cloud (bowwow/flg/TonyK).
What is realistically reachable by the 06-19/20 lock (+2 weeks of post-lock convergence) is
**gold-border to low-gold, ~1400–1500**: a hardened crux landing roughly +0.08–0.12 vs the clone
class converts "silver-border, sometimes neutral" into **solid silver with gold (1462) genuinely in
reach** IF the clone-flood stays the ladder majority. **Jake (1810) is OUT OF REACH — P < 5% across
every lens**, and that is grounded, not pessimism: Jake is +330 over rank-2 and the entire 1530–1660
search field (including the real vkhydras at 1536) also fails to reach him; BC-as-actor (727 ceiling)
and hand-clone (0.021 WR) already proved his distributed "better evaluator everywhere" is
uncopyable. The two **binding constraints are the 2 s budget wall and the re-aim-only / 1-ply action
space — NOT the value model** (recon/oracle_gap_val.json shows value-terminal ≈ margin-terminal
recovery at every horizon). Plan: lock solid silver, play for gold-border, treat >1500 as upside.

## 2. Ranked table

| # | Approach | Family | Ceiling | P(gold by lock) | Validated-EV | Days | Verdict | Biggest risk |
|---|----------|--------|---------|-----------------|--------------|------|---------|--------------|
| 1 | **crux++** (full 5-key set + opponent-strobed deeper horizon + margin tune) | Search (crux deep-rollout) | 1400–1480, mid-silver→gold-border. NOT Jake | **20–30%** | **MOST validated** — runs ON the +0.05–0.08 LB foundation; both levers verified in oracle_gap_val.json (NKEYS 3→5: 0.66→0.74 sim; H6→H48: 0.55→0.95). Few-line edits, each env_gate-able | **1.5** | **BUILD-NOW** | Sim recovery doesn't transfer 1:1 to real WR (sim 0.66–0.80 vs deployed 0.479); 2 s wall + strobing erase recovered states |
| 2 | **NATIVE STRIKE-SEARCH** (sparse legal-action MCTS-lite + HOLD; Jake 0.63 src/turn cadence) | Heavy-search + learned value (full action space) | 1462–1550, gold-border/low-gold. Jake <5% | 12–18% (20–30% if STAGE-0 passes) | **SPECULATIVE on load-bearing claim** — scaffold validated, enum cheap (1.48 ms), but "{hold,strike} beats full-drain reorder" has ZERO data; STAGE-0 oracle extension (~3 h, no build) is the kill-test | 3 | **PROBE-FIRST** | HOLD re-opens #13/#17 passivity attractor; value miscalibrated-optimistic-on-hold → drifts to do-nothing, sim hides it; budget starves to 3–4 candidates |
| 3 | **HYDRA-BASE** (consolidate-then-strike producer-sibling as crux base + 2nd finals slot) | New structural (VKHYDRAS airborne-consolidation) under crux wrapper | 1450–1530, gold band reachable. Jake <5% | 15–25% | **SPECULATIVE + most expensive** (3.5 d, largest spend, ~6 d to lock) — wrapper + primitives + spec exist (assembly not research), but zero evidence the consolidation edge survives the real engine vs heterogeneous opponents | 3.5 | **BACKLOG** | Opponent-specific: beats small-wave defenders, read-and-countered by 1500-cloud, gang-eliminated 3-on-1 in 4p; can pass sim and stall on LB |
| 4 | **Crux-Value Self-Play Loop** (AZ-lite evaluator iteration) | Search (strengthen rollout terminal) | Marginal over current crux | 10–15% | **SPECULATIVE + DIRECTLY FALSIFIED** — pipeline in hand & fast, but "AUC 0.907 caps recovery" contradicted by oracle data: value-term ≈ margin-term at every horizon (H24 0.79 vs 0.74). Precedents agree (aux-head +0.0 AUC; opp-swap 0.475==0.479) | 2.5 | **PROBE-FIRST** | The evaluator is provably NOT the binding constraint; loop yields clean offline AUC wins → ZERO env_gate movement, burns 2.5 days |

**Methodology law (governs every gate):** SIM gates (cv_tournament) OVERESTIMATE via a
perfect-opponent-model artifact (sim said crux 0.66–0.80, real env 0.48–0.58). **Validate ONLY on
env_gate (real engine, real comets, real overage budget) or the LB.** Never go/no-go on an AUC or
sim number.

## 3. Deep-dive — TOP 2

### TOP 1 — crux++ (BUILD-NOW, the validated multiplier on the proven +0.05 base)

**Why it's #1:** It operates on the ONE LB-validated foundation we have and attacks the
*provably* under-budgeted gap. Deployed `crux_v1` runs NKEYS=3, K_HORIZON=18, margin 0.04 — all
below the recovery cliff that oracle_gap_val.json maps. It recovers ~0.28 of the 25/80 recoverable
contested states (matching the observed real-env +0.05); the data says NKEYS=5 / H24–48 recovers
0.68–0.95 in sim.

**Mechanism — three separable, independently-gateable levers:**
- **Lever 1 — FULL CANDIDATE SET (biggest, cheapest, ships first).** Raise `NKEYS` 3→5
  (base+enemyprod+streamcat+neareta+cheapest). **KEEP neareta** — verified dropping it costs 0.726
  vs 0.742 sim recovery. Coverage of recoverable reorders: 3-key 0.56 → 4-key 0.72 → 5-key 1.0.
  Cost 5×2×18×9 ms = 1.6 s, fits the 2 s wall. Optionally wire the surviving BC top-3 rank prior
  (acc 0.82) as a 6th *learned* candidate generator (the winning reorder is state-dependent — a
  learned prior proposes it where fixed rules cannot).
- **Lever 2 — OPPONENT-STROBED DEEPER HORIZON (highest ceiling, stacks after L1).** The whole
  rollout cost is re-running the producer planner on both sides every tick (9 ms × 2). Recovery has
  a hard cliff: value-terminal argmax recovers 0.44@H6/12 → 0.68@H24 → 0.88@H48. Strobe the enemy
  side — replan only every 2nd–3rd tick, hold its last action between (or freeze after t0+6). That
  ~halves per-tick cost → affords H36–48 within the same wall, moving recovery toward 0.88. The
  opponent is already only an approximation (producer, not the real ladder bot), so strobing costs
  little fidelity for the depth that actually matters.
- **Lever 3 — TERMINAL + MARGIN TUNE (marginal, free).** Keep `value_mlp_v3` as terminal (it
  dominates margin-terminal at affordable depth). Tune `CRUX_MARGIN` down from 0.04 (an over-tight
  deviate-margin suppresses real flips; many recoverable states have hval gaps 0.05–0.10). Spend the
  60 s overage pool on FEWER, deeper searches concentrated on the highest-|0.5−v| pivotal turns.

**First experiment (the gate, real-engine only):** Build `crux_v1b` = `crux_v1` with NKEYS 3→5,
`PER_TURN_CAP` 2.0→2.4 s (bump `K_HORIZON` 18→24 only if timing stays safe).
```
CRUX_DIR=crux_v1b .venv/bin/python env_gate.py 40 250000 14 producer_v2s
BASE_DIR=combined_v1 CRUX_DIR=crux_v1b .venv/bin/python env_gate.py 40 250000 14 combined_v1
```
**GO** only if it adds **≥ +0.04 WR** over the banked baselines (vs v2s 0.479, vs combined 0.575) on
the **same seeds**, with **worst-turn < ~3 s** and **0 non-DONE**. Then submit into the ot16 slot,
verify via episode API, monitor LB over hours.

**Kill:** Kill a lever if env_gate (n≥40 paired, real engine) lands within ±0.02 of `crux_v1` on the
same seeds, OR worst-turn > ~5 s / any non-DONE appears. Kill the whole lens and divert to the bigger
build if even NKEYS=5/H36 with full coverage fails to clear +0.04 over `crux_v1` vs combined_v1
(= recovered states don't transfer; the value terminal — not candidates/depth — is the bottleneck).

**Biggest risk:** Confirmed sim↔real decoupling: crux_search SIM 0.662–0.800 vs deployed env_gate
0.479 vs v2s. The 2 s wall + Kaggle's slower torch can erase the recovered-state count; strobing
degrades the opponent model exactly where contested states live. Mitigation: env_gate mandatory
before ANY LB spend — trust env_gate/LB, never the sim recovery number.

**File refs:** `submissions/crux_v1/main.py` (params L33–43), `crux_search.py`
(L116 = the re-aim-only constraint), `env_gate.py`, `recon/oracle_gap_val.json`.

### TOP 2 — NATIVE STRIKE-SEARCH (PROBE-FIRST; highest true ceiling, unproven premise)

**Why it's #2 not #1:** It is the only lens that escapes crux's re-aim-only straitjacket
(verified: `crux_search.py` L116 only rewrites the launch ANGLE — never resizes, never holds). The
game's real edge is **sparse decisive striking**: Jake fires 0.63 sources/turn, producer 6.6.
Representing **HOLD** + single/double-strike is the missing degree of freedom that producer's
full-drain invariant structurally cannot express. But the load-bearing claim — that the expanded
action space adds signal *over* crux's 0.31 reorder-only oracle gap — has **ZERO data**, so it must
be probed cheaply before any build.

**Mechanism:** Per turn, enumerate legal captures per owned source via `orbital.solve_intercept` +
`orbital.first_collision` (validate landing on intended target, not sun/oob) → ~21 legal (src,tgt,
size) atoms @ 1.48 ms. Sizing = {bare ships_needed +1 margin, producer safe_drain}. **Include a
HOLD per source** — the degree of freedom #13/#17 lacked because they let *greedy* rollout pick
hold; here hold is one leaf among many, gated by the same value_mlp + producer-rollout terminal.
Search = progressive-widening beam (NOT full MCTS): producer-plan = always candidate 0 (bounds
downside); BC top-3 prior ranks expansion order; root set = {producer-plan, hold-all, top-B
single/double-strikes}, B~8–12; 1-ply, sim rollout H=18–24 with producer controlling both sides,
terminal = value_mlp_v3; commit argmax if it beats producer-plan by margin. Off-crux + all 4p =
plain combined_v1 bytes (bounded downside).

**First experiment — TWO-STAGE, real-engine gated:**
- **STAGE-0 (cheap kill-test, ~3 h, no bot build):** extend `oracle_gap.py`'s terminal-rollout
  machinery to add HOLD + single/double-strike atoms (not just reorders) on the same 40–80
  contested states. **GREENLIGHT only if** the expanded-action oracle argmax beats producer-plan by
  **≥ +0.06 WR-delta (90% bootstrap LB > 0)** AND beats the reorder-only 0.31 gap. If the expanded
  space adds nothing over reorders, the thesis is dead before any build.
- **STAGE-1 (decisive, real gate):** wrap the native generator into a `crux_v1` clone, run
  `env_gate.py` vs `crux_v1` itself (n≥40 seat-balanced 2p) AND vs producer_v2s. **PASS only if** WR
  vs `crux_v1` > 0.53 with 0 non-DONE and worst-turn < 8 s (LB-safe).

**Kill:** (a) STAGE-0 expanded-action gain < +0.04 or 90% CI includes 0, or no improvement over the
0.31 reorder gap; OR (b) STAGE-1 env_gate WR vs crux_v1 ≤ 0.50 at n≥40; OR (c) any non-DONE /
worst-turn > ~9 s on Kaggle. **Hard date:** not STAGE-1-PASSED by 06-18 EOD → abandon, ship the
already-validated crux.

**Biggest risk:** HOLD re-opens the #13/#17 passivity attractor — if value_mlp_v3 (AUC 0.907) is
even slightly miscalibrated-optimistic on hold in contested states, argmax drifts to do-nothing and
gets snowballed, and SIM HIDES it (0.80 sim vs 0.479 deployed proves the artifact). Secondary:
budget is tight (B=10×H18 ≈ 3.8 s/turn vs 2 s wall) → deployed bot starves to 3–4 candidates (the
same collapse that dropped a prior crux variant 0.80 sim → 0.531 real). Mitigation: HOLD gated by an
**asymmetric margin LARGER than strikes** (penalize passivity); STAGE-1 real-budget env_gate
mandatory before any LB spend.

## 4. The 6-day plan (lock 06-19/20)

**Invariants:** 5 subs/day, reset 00:00 UTC. **PROTECT the combined_v1 anchor slot always** — every
upload displaces only the OTHER (ot16) slot. **Never chain two new uploads.** ERROR subs occupy no
slot. The LB is the ultimate judge; sim numbers are never go/no-go.

**Days 1–2 — crux++ Lever-1 (SHIPS with daily subs):**
- Build `crux_v1b` (NKEYS=5 keeping neareta, cap 2.4 s, H24). env_gate vs v2s AND combined_v1 on the
  same seeds. If ≥ +0.04 over baseline with worst-turn < ~3 s and 0 non-DONE → **SUBMIT into ot16**,
  verify via episode API, monitor LB climb over hours.
- **IN PARALLEL (quiet core, no sub):** Lens-2 **STAGE-0 oracle probe** — extend `oracle_gap.py`
  with hold/single/double-strike atoms on the same 80 states. Greenlight native-search only if
  expanded-action oracle argmax ≥ +0.06 over producer-plan (90% bootstrap LB > 0) AND beats the 0.31
  reorder gap.

**Days 3–4 — crux++ Lever-2 (stacked, SHIPS) only if Lever-1 passed:**
- Add opponent-strobing (replan enemy every 2nd–3rd tick) to afford H36, env_gate-gate, submit the
  stronger crux if it clears +0.04 over Lever-1.
- **COOKS IN BACKGROUND:** if STAGE-0 greenlit, build the native strike-search generator inside a
  crux clone (Lens 2), run STAGE-1 env_gate vs crux_v1 (n≥40, PASS at WR>0.53, 0 non-DONE,
  worst-turn<8 s).
- **SKIP the AZ-lite value loop (#4)** UNLESS Lever-1's env_gate is flat — the recovery data says a
  better terminal buys ~0 at deployable depth; spend compute on breadth/depth first.

**Days 5–6 — lock the finals PAIR (E[max] of two strong bots):**
- **Slot A** = best env_gate-and-LB-validated crux variant.
- **Slot B for DIVERSITY:** if HYDRA skeleton greenlit by 06-17 (env_gate vs combined_v1 ≥ 0.45)
  ship it as the uncorrelated 2nd lineage; ELSE keep `combined_v1` (validated silver base) as the
  safe diversified second.
- **HARD DATES:** native-search not STAGE-1-PASSED by 06-18 EOD → abandon, ship best crux. HYDRA
  skeleton not greenlit by 06-17 → abandon, keep combined_v1. Lock the final pair ~06-19/20
  (day-1 burst + a few hours LB confirmation; 2 wk post-lock convergence does the rest).
- **Reserve the last 1–2 days for ZERO new risk — ops / floor hardening only.**

## 5. DO-NOT-REPROPOSE

- Producer config / knob tuning (exhausted, ~21 falsifications)
- BC-as-ACTOR (727 ceiling)
- Hand-written Jake clone (0.02 WR vs producer)
- Opponent-model = v2s in crux rollout (no help: 0.475 == 0.479)
- Comet bolt-on (#21) / comet-aware rollout (future spawns unpredictable by design)
- Fixed reorder rules (all ≤ base as standalone)
- Trusting SIM gates (cv_tournament overestimates via perfect-opponent-model artifact)
- **Chasing AUC / better terminal value as the primary lever** — oracle_gap_val.json proves
  value-terminal ≈ margin-terminal recovery at every horizon; the evaluator is NOT the binding
  constraint at deployable depth. (AZ-lite loop = probe-only, run ONLY if Lever-1 env_gate is flat.)
- **Pursuing Jake 1810 directly** — P < 5% across all lenses; the 1530–1660 field also fails to
  reach him. Target = gold-border / low-gold (~1400–1500).
