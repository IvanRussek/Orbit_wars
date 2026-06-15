# ORBIT WARS — Re-Architecture After The Wall (2026-06-14)

## 1. Honest framing: the wall, and does strong-BC break it?

The wall is not "we lack data" — it is that **SA is an adversarial maximizer that climbs the
error direction of whatever fast policy advances both seats for H=8–18 ticks.** With an accurate
(producer) rollout SA genuinely finds +0.18 to +0.47 over crux's fixed candidates, including
sparse strikes crux cannot express — *the search works*. But the accurate rollout is too slow to
deploy or to data-gen (~11s/turn, ~46min/game), and the fast BC rollout is *exploitable*: SA finds
launch-sets that score 0.4–0.7 on the weak fast-policy eval but 0.01–0.53 on the H18-producer
truth, losing to crux on 4/5 contested states. **Does strong-multi-teacher BC break this? PARTIALLY,
and not provably on its own — treat it as a probe, not a thesis.** It reuses the *same* arch
(`jake_policy.Net`) that hit the 727 actor-ceiling (top1 0.44); a better teacher makes it *less
wrong*, not *non-exploitable*. As an H-tick rollout opponent it still compounds per-tick error and
SA hunts the residual. Two hard data realities sharpen this: `jake_policy.build` hard-drops all 4p
(`if len(steps[0])!=2: continue`), so of ~552 replays only ~370 are 2p and **~207 of those are
Jake** — multi-teacher stratification is data-starved (mostly Jake + a thin >=1500 tail). So
strong-BC will *shrink* the fp-eval-vs-H18 gap (it models real defense/consolidation vs producer's
6.6-src/turn flailing) but is unlikely to *close* it enough that **free** SA reliably beats crux on
the honest judge. **What actually breaks the wall is removing SA's open maximization**: bounded
prior-anchored candidates + a pessimistic min-over-ensemble terminal + a trust-region guard make
residual model error *un-exploitable by construction* — and that is buildable TODAY with the
existing producer-BC weights and the already-proven strike keys. Strong-BC then folds in as an
*incremental candidate-quality upgrade*, not the keystone.

## 2. Ranked approaches

| # | Approach | P(breaks wall + beats crux) | Ceiling | Days | Verdict | Single biggest risk |
|---|----------|------|---------|------|---------|---------------------|
| 1 | **TRUST-REGION PRIOR-BEAM** — strong-BC as prior + bounded shadow-clone rollout + pessimistic ensemble terminal, NOT free SA | **0.40–0.50** | gold-border ~1400–1480 (crux++); +0.08–0.12 WR over clone class vs crux's +0.05. NOT Jake 1810 | **2** | **build-now** | Min-over-ensemble over-conservative → collapses all deviations back to producer base (no regret, no gain; inside env_gate noise at n=32, needs n>=64). And H18 kill-test judges on an approximate opponent → clean pass may not transfer (the 3x sim-overestimate trap) |
| 2 | **Strong-multi-teacher BC as SA rollout MODEL + prior** | 0.20–0.30 | upper-silver/gold-border IF gap closes; +0.10–0.20 IF (B) flips | 2 | **probe-first** | Strong-BC is STILL exploitable as a rollout model — 0.44-top1 net advanced 8–18 ticks vs an adversarial optimizer compounds the same defense-modeling errors, GAP shrinks but doesn't close. Secondary: only ~163 non-Jake 2p games → stratification under-powered |
| 3 | **Strong-BC expert iteration** (sampled-state, dual-eval anti-exploit loop) | 0.15–0.25 | gold-border ~1400–1500; the ONLY path that compounds, but back-loaded | 5 | **backlog** | The safe expert (550ms producer re-judge, 11s/state) is a TRAINING-time luxury; deployed bot has ~1s and must run the fast tier alone — if pure-fast SA stays exploitable (the 0/32 over-commit), the loop yields a great offline policy that dies on budget and sim gates HIDE it. The decisive test = the same sa_fp_test that Lens 1/2 reach in <2hr → 1.5d loop infra is premature |
| 4 | **Spatial value as rollout-shortener** (lift H6 branch-recovery 0.52→0.88) | 0.08–0.15 | defend silver / lower-gold approach; +0.03–0.10 WR | 4 | **probe-first** | Headroom is likely small-n artifact: value@H12 (0.58) only modestly beats margin (0.48), recovery PLATEAUS at H48=0.871=margin's H48 — the edge is one noisy horizon over 31 flips. If board structure isn't the missing signal, spatial net buys little over v3. Also a value alone is the SA-1ply 0/32 degeneracy unless paired with a rollout |

## 3. Top approach deep-dive — TRUST-REGION PRIOR-BEAM (crux_v2)

**Thesis.** Stop letting the optimizer *maximize* the rollout (that IS the wall). Replace free SA
with a bounded, prior-anchored picker whose robustness is *structural* — it degrades gracefully
under residual model error instead of inverting the way SA did.

**Mechanism (3 stages, reusing `crux_decide`/`_rollout`/`_make_plan`/`value_of`/`policy_infer.policy_action` verbatim):**

- **STAGE 1 — Prior-anchored candidate enumeration (no neighborhood walk).** Fixed list C (|C|=10–14):
  (a) producer base plan; (b) crux's 5 reorder keys (base/enemyprod/streamcat/neareta/cheapest via
  `_make_plan`); (c) the three proven sparse-strike/HOLD keys **holdall / strike1 / strike2** (the
  oracle_gap 0.31→0.39 lever, already validated); (d) once it exists, strong-BC top-k decodes
  (`policy_action(sample=True)`, k=4–6, ~2.2ms each). **No move is invented by an optimizer** — every
  candidate comes from a model prior or a fixed rule, so there is no error-direction to climb.
- **STAGE 2 — Trust-region + shadow-clone rollout.** Score each candidate with a SHORT rollout
  (H=12–16; error compounds with depth — the 0.4→0.01 collapse). Opponent = **shadow CLONE**: roll
  the opponent with the EXACT producer config of the ladder-majority clone (`OPP_CFG = v2s_cfg`,
  already wired in `crux_search`). The dominant opponents *are* the producer-clone family, so this
  is a near-exact opponent, not producer's flailing self-play. Trust region: strong-BC top-1 (or
  producer base, pre-strong-BC) is the DEFAULT; a deviation must beat it by `CRUX_MARGIN` (crux's
  existing guard, re-anchored on the prior) to be chosen.
- **STAGE 3 — Pessimistic ensemble terminal (anti-exploitation core).** Take **MIN** over 2–3 cheap
  terminals: `{value_mlp_v3, ship-margin S.score, the rollout re-run with opponent strobed/replanning
  every tick}`. An action only wins if it looks good under ALL terminals → single-model errors are
  *penalized not rewarded* (SA's high-fp-eval/low-truth actions die on the margin or strobed member).
  Subtract an **in-flight overcommit penalty** ∝ ship mass not landed by horizon end — kills the
  value_mlp over-commit degeneracy (0/32) and the HOLD passivity attractor. Final pick =
  argmax over C of `[min-ensemble − overcommit_penalty]`, gated to deviate only if `margin>tau`.

**Budget.** |C|=12 × H14 × (producer 10.5ms + shadow-clone 10.5ms)/tick × 14 ticks ≈ 3.5s/crux turn;
with 60s overage + `OVERAGE_FLOOR=14` that's ~13 crux turns/game (crux_v1 self-limits to ~9).
Strong-BC candidate gen is cheap (6×2.2ms≈13ms). If tight: |C|=8 + strobe opponent every 2nd tick
→ halves cost, affords H20+. **Verdict on search family:** light-BEAM dominates here — MCTS needs
node-evals the budget can't afford and its tree-policy re-introduces maximize-the-model exploitation;
SA is DEAD (proven to exploit). The per-turn action space is small (sparse strikes), so enumerating
a prior-seeded set beats any sampler.

**Why it breaks the wall without a perfect fast model.** (1) The optimizer never proposes moves →
no error-direction to climb. (2) Min-over-ensemble → an action must survive *every* model → single-model
errors penalized. (3) Short horizon + shadow-CLONE opponent → the opponent model is near-exact (the
ladder majority IS the clone), not the producer's flailing self-play. The strong-BC net does only
what it's good at: proposing strong-player-style candidate SETS (top3 0.82) and serving as one
ensemble opponent — *not* the precise forward dynamics it's bad at.

**First decisive experiment (~30 min, ZERO training).** Re-run `sa_fp_test.py`'s protocol on the
SAME contested seeds (7000–7004) but swap the SCORING from *"argmax single fast rollout"* to a
**dual-eval / pessimistic picker**: keep the cheap fast-policy rollout for *exploration* but only
ACCEPT a candidate into `best` if the **H18-producer re-judge (`cx._rollout` H18)** also improves it —
add the anti-exploit valve to the EXISTING producer-BC weights (`models/policy_bc.pt`). Seed the
proven **holdall / strike1 / strike2** candidates. Run `python sa_fp_test.py 20 40 12`. Judge the
picked action by the H18 producer truth (the existing fair judge in that file).

**THREE numbers, vs the documented producer-BC baseline (SA-fp true(H18)−crux = −0.03…−0.55, worse
on 4/5; fp-eval inflated 0.4–0.7 vs truth 0.01–0.53):**
- **(A) GAP** = `mean|fp_vfp − fp_v_true|` must drop **below ~0.10** (vs ~0.2–0.4) = exploitation shrinking.
- **(B) WIN** = `mean(fp_v_true − crux3) >= 0` on **>=12/20** states (vs 1/5 before) = picker actually beats crux on the honest judge.
- **(C) sanity** = still finds sparse-strike sets crux can't express (`len(fp_a)` varied, not collapsing to warm/HOLD).

**KILL / branch.** If the dual-eval ALONE (no strong-BC) flips (A)<0.10 AND (B)>=12/20 → **the wall
is broken by the PICKER, not the model** → package crux_v2 and `env_gate.py n>=32` vs producer_v2s
(worst-turn <1s+overage, zero non-DONE). If the picker still loses → only THEN train strong-BC and
re-run the same test with strong-BC as both rollout opponent and prior; the GAP-shrink delta
(strong-BC vs producer-BC) is the literal measurement of whether strong-BC adds rollout fidelity.
If min-ensemble collapses every deviation back to producer base (no gain) → drop the weakest
ensemble member, raise n to 64 to resolve, OR widen the trust region. Treat any H18 pass as
**necessary-not-sufficient** — the H18 judge is itself approximate; weight ONLY env_gate as go/no-go.

## 4. THE PLAN

**Critical-path arbiter first; everything else is gated by it.**

- **T0 — Picker kill-test (~30 min, no training, no scrape).** Implement the dual-eval / pessimistic
  picker in `sa_fp_test.py` over `models/policy_bc.pt` + holdall/strike1/strike2 seeds. Run
  `python sa_fp_test.py 20 40 12`. Gate on (A)<0.10 AND (B)>=12/20. **If it passes here, the
  scrape/strong-BC track is OFF the critical path** — package crux_v2 from existing weights.
- **T1 — env_gate crux_v2 (if T0 passes, ~few hrs).** `env_gate.py n>=40` seat-balanced vs
  producer_v2s AND head-to-head vs crux_v1. Promote iff WIN-RATE >=0.55, worst-turn <1s+overage,
  0 non-DONE. crux_v1 stays the banked floor; only ever displaces the ot16 slot.
- **T2 — strong-BC track (PARALLEL, gated, ~1 day).** `jake_policy.build` over all 8 `recon/intel/*`
  dirs → **2p-only ~370 games** → `strong.pt` (~20 min GPU on beleriand). Scrape M&J(1671) +
  Vadasz(1611) to ~40 each via `intel_scrape.py`, **filter meta agents==2** to fatten the 2p set.
  Its FIRST job is the exploitation probe (T0 arm 2), **not** a deploy candidate. Fold strong-BC
  top-k into Stage-1 candidates only after it improves the kill-test.
- **T3 — strong-value (optional, parallel).** Retrain `value_mlp_v3` on strong-replay states with
  true terminal labels via `oracle_gap._row_features` → a stronger ensemble member + recalibrated
  CRUX_LO/HI band. Probe via `oracle_gap.py` STAGE-A (value@H6 must rise clearly above 0.52 toward
  0.68) before spending the full spatial-net build.
- **T4 — backlog: expert iteration.** Only after crux_v2 ships and IF strong-BC proves a low-GAP
  rollout. It is the only path that *compounds* (each iter shrinks fast-rollout error) but is
  back-loaded; do not spend 1.5d loop infra before the cheap arbiter resolves.

**THE FIRST EXPERIMENT TO RUN:** the **T0 picker kill-test** — `python sa_fp_test.py 20 40 12` with
the dual-eval/pessimistic-ensemble scoring on existing `policy_bc.pt` + the three strike keys. ~30
min, zero training, reuses the exact harness that exposed the wall, so it cannot lie the way sim
gates did. It alone decides whether the wall is broken by the picker (build crux_v2 now) or whether
the strong-BC track is needed.

## 5. DO-NOT-REPROPOSE

- **Free SA over any fast rollout** — proven to exploit dynamics errors (worse than crux on 4/5).
- **Producer config tuning** — exhausted.
- **BC-of-Jake (or any single teacher) as the SOLE ACTOR** — 727 ceiling, 3x.
- **SA-1ply / value-only terminal** — degenerate over-commit, 0/32 on env_gate.
- **SA-producer rollout for data-gen or deploy** — ~11s/turn, ~46min/game, infeasible.
- **Trusting SIM / oracle gates as go/no-go** — overestimate 3x (sim 0.66–0.80 vs real 0.48–0.58);
  env_gate is the ONLY judge. The H18 producer judge is necessary-not-sufficient.
- **Comet-aware rollout** — spawns unpredictable.
- **Chasing Jake 1810 (or the 1530–1670 field) directly** — they all fail it; target = gold-border ~1400–1500.
- **Spatial conv / attention rollout policy** — blows the 1s turn budget; the 2.2ms vectorized numpy
  path is the only thing that makes deep search deployable, and the data can't fill a conv net.
