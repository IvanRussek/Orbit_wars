# Orbit Wars — "Reproduce Jake" Brainstorm Synthesis (2026-06-13)

Synthesis lead deliverable. Panel of 5 lenses, judged. Deadline 2026-06-23 UTC, practical LOCK ~06-19/20. 5 subs/day.

---

## 1. Honest framing (read this first)

We sit at **combined_v1 = public 1282.9**, silver effectively in hand (line ~1222 creeping to ~1255), with Jake #1 at **1810.9 = +528 over us and +152 over rank-2** — i.e. Jake is a *statistical outlier the whole 1500–1700 field also fails to reach*, not a knob away. The forensic record is decisive and already paid-for: Jake agrees with the exact producer machinery on only **3–5% of turns**, his measurable edge is **"+3.7 planets tempo by t90 = a better evaluator EVERYWHERE"** (a distributed, fine-grained value judgment), BC-as-actor is confirmed-dead at a **727 per-pair ceiling (3×)**, and the **no-seams wall** (producer allocates every ship, floors load-bearing, roi inert) blocks every additive graft we've tried (M1/M2/comet/#13/#17/v9 all falsified). **Conclusion: "reproduce Jake" is the WRONG frame. The right play is "secure & harden silver (push the active pair from 1283 toward 1330–1430), with a Jake-clone strictly as a low-cost moonshot."** Across all 5 lenses combined, P(actually become Jake / rank-1) is **<5%**; the realistic, defensible 10-day target is **gold-border / strong-silver**, pursued cheapest-decisive-lever-first. Jake stays an explicit non-goal that no single buildable lens reaches.

---

## 2. Ranked table (judge verdict)

| # | Approach | Thesis (one line) | P(edge) | P(gold) | Days | Verdict | Single biggest risk |
|---|----------|-------------------|---------|---------|------|---------|---------------------|
| 1 | **Source-transplant of Jake's 2 asymmetries** into producer's shortlist key + floor-margin | Reorder shortlist to enemy-prod-first AND suppress β-floor on enemy targets already under our inbound mass — at SOURCE, behind a byte-identical-when-off flag; no added launches | 30–38% | 8–12% | 1 | **build-now** | Downstream net-ship-delta flow-scorer is the real binding constraint → Edit-1 is a near-no-op; Edit-2 (β-suppression) risks over-committing into reactive reinforcement. Likely lands in the 18-falsified-knob FLAT signature. |
| 2 | **PLAN-PICKER**: producer-controlled rollout selects among full-allocation plans on crux turns | Generate K=6 whole-board target-permutation plans (all full-drain), score each by producer-in-rollout + value_mlp terminal, pick argmax; byte-identical to combined_v1 off-crux | 28–35% | 5–8% | 2.5 | **build-now** | Oracle may show producer's static target choice is already near-optimal among full plans (no-seams extends to SELECTION) → reorder buys nothing. De-risked: counter_clone_oracle already shows 47.2% flip-rate via this exact whole-plan-swap mechanism — signal demonstrably exists; open Q is whether affordable H=4–6 rollout RECOVERS the terminal pick. |
| 3 | **Tempo-Engine**: from-scratch greedy ROI expander from Jake's OBJECTIVE | Reproduce the measured +3.7-tempo via greedy (src→tgt) ROI scoring with prod-sort + enemy-bias + stream-credit ledger; no producer to graft onto/damage | 22–30% | 10–18% | 2 | cheap-probe-first | Tempo-without-survival: hits +2.5 planets@t90 (passes Stage-1) but gets counter-snowballed post-t90 or gang-eliminated in 4p → wins the metric, loses the game. Highest ceiling, highest variance, may not gate cleanly before lock. |
| 4 | **Comet Forward-Base** subsystem (intercept→hold→ride→evac+denial), separate pre-pass | Full comet pipeline producer structurally cannot do (no comet-path code in orbital.py); spends only idle-backline ships; denial fixes 4p comet-race deficit | 30–40% | 3–6% | 1.5 | cheap-probe-first | Recon self-caps it at "~+50 ships ≈ knob-stack elo, NOT the 300-elo gap." Right tool to HARDEN silver, wrong tool for +180 gold. Idle-ship supply on a tight allocator may be too thin for ≥2 caps/game. |
| 5 | **Clean-room deterministic Jake-clone** (move-fidelity fitted, then ladder-gated) | A 12-param stateful hand-rule contains Jake's policy where stateless BC could not; fit per-turn move-match on 350 replays via flipped jake_gap_trace | 12–20% | 4–8% | 3 | cheap-probe-first | Re-runs BC-as-actor one abstraction up. Jake's edge is "better evaluator everywhere" (distributed value), which a 12-coarse-lever rule almost certainly cannot contain; even 25% move-match diverges on exactly the contested turns Jake wins. Most expensive lens, weakest translation story. |

---

## 3. Top-2 deep dive

### #1 — Source-level transplant of Jake's two measured asymmetries

**Mechanism.** Two surgical edits in `submissions/producer_v2s/orbit_lite/planner_core.py` + one in `main.py`, behind a single new config field `jake_transplant: bool = False`. When `False`, every code path is **bit-identical** to today's producer_v2s, giving clean A/B gating. **No change to safe_drain (sizing stays producer-exact = Jake's p50=1.00), greedy selector, regroup, or economy.** We transplant ONLY the 2 measured asymmetries at their source functions, adding **zero launches**.

- **EDIT 1 — TARGET KEY** in `build_target_shortlist` (planner_core.py ~L271–295). Today `attack_pref = -proximity`, then top-`max_offensive_targets` by `_candidate_indices`. Proximity-sort lets a wall of near NEUTRALS fill the 12–19-wide cap and starve enemy producers (Jake 87% enemy vs producer's neutral bias; only 1.6% of his targets fall fully outside the shortlist → this is a RANK problem inside the cap, not a membership problem). Replace key with, gated by config:
  `jake_key = -proximity + target_enemy_prod_weight * is_enemy_float * planet_prod`
  (`prod` already in scope; pass `obs.is_enemy`). Proximity stays as tiebreak (logistics sane, reachable_mask still culls far enemies). `target_enemy_prod_weight=0.0` ⇒ byte-identical. **Pure REORDER of the same candidate pool feeding the SAME flow-scorer; does not add launches.**
- **EDIT 2 — FLOOR-MARGIN suppression.** The seam Jake exploits is `reinforce_size_beta` (2.2 in 2p, 4.47 in 4p): inflates capture_floor by `beta*rho(k)*enemy_mass(target)`, a reactive-reinforcement pessimism band. 49% of Jake's in-shortlist attacks are sized UNDER producer's floor, 95% of those on ENEMY targets, and they are TEMPORAL streams (single waves that look insufficient but flip ≤8 turns via the NEXT wave). Verified: `garrison_status.fleet_buckets` already nets our prior inbound into the defender trajectory (the do-nothing floor already credits committed mass) — so β **double-pessimizes** enemy producers we're actively streaming. In `plan_lite_waves` (main.py ~L198–211) compute per target `net_inbound_mine = sum of MY ships arriving at t∈(1..K_eta]` (from `garrison_status.arrivals_by_owner[...,pid]`); set `stream_active[t] = is_enemy[t] & (net_inbound_mine[t] > 0)`; when flag on, `reinforcement = where(stream_active, 0, beta*rho*enemy_mass)`. Lets producer commit the SECOND wave at bare-floor sizing onto enemy producers it has already started flipping — **converting producer's own declined-but-sufficient candidates into fires**, the exact value it leaves on the table. β path unchanged when flag off, and only fires where `net_inbound_mine>0` (we already win that race) so we never blindly over-commit.
- **EDIT 3 — wiring.** `ProducerLiteConfig` gets `jake_transplant: bool=False`, `target_enemy_prod_weight: float=0.0`. `CONFIG_4P` leaves them default (gate 2p first, never co-tune 4p). `build_target_shortlist` gains `is_enemy`/`prod` args.

**Why not already falsified.** `diff planner_core.py` across `{m2_stream, stream_v1, stream_v2, combined_v1}` is **EMPTY** — every dead stream/M1/M2 attempt only edited main.py (orchestration), adding a parallel branch ON TOP of producer's already-full allocation (cannibalizing a wave producer would fire anyway → "equal-value trade"). This transplant edits the **untouched** source subsystems and adds zero launches.

**Decisive cheap experiment (half-day, fully local).**
1. **Off-path sanity:** add flag + both edits (default off), run `cv_tournament2.py producer_v2s` vs patched-bot-with-flag-off, 60 seeds → EXPECT 100% mirror-identical action rows.
2. **Coarse 2×2 sweep, 2p ONLY:** `{target_enemy_prod_weight ∈ [0.0, 0.6]} × {floor-suppress off/on}` = 3 active variants + control. Gate each vs **combined_v1** (our 1282.9 anchor) with `cv_tournament2.py`: paired, seat-rotated, multi-seed pooled **n≥450** (base_seed 2000..2449), jobs=60 on beleriand QUIET. ~2–3 GPU-hours.
3. **Mechanism-fired check:** run `jake_gap.py` taxonomy on each variant's self-play replays — confirm enemy-target share rises toward Jake's 87% and under-floor-on-streamed-enemy fires increase (catches a no-op early).

**Exact gate.** 2p: pooled n≥450 paired seat-rotated vs combined_v1, Wilson 95% CI. **PASS only if both** (a) win-rate CI lower bound **> 0.50** (clears the documented 0.38–0.55/150-set mirror noise; pooling 450 shrinks SE to ~0.024 so a real +0.03 clears), AND (b) jake_gap taxonomy shows enemy-target share moved **≥ +10pp** toward Jake (prevents a lucky-seed false pass). Best 2p variant re-gated on a FRESH independent seed block (2500..2949) before any submission.

**Kill-criterion.** Kill the lens if, after the 3-variant sweep at n≥450, **NO** active variant's win-rate-vs-combined_v1 Wilson lower bound exceeds 0.50 (= the FLAT signature of the 18 falsified 2p knobs). Kill an **individual edit** if its taxonomy mechanism-check shows **< 5pp** behavior shift (edit is a no-op because the scorer overrides it downstream → asymmetry lives downstream of these functions, source-transplant thesis wrong for that edit). **Hard kill date: if not PASSED by 06-17 EOD, abandon** and fall back to CONFIG_4P CMA-ES (the only live signal) for the 06-19 lock.

---

### #2 — PLAN-PICKER (producer-controlled rollout over whole-board plans)

**Mechanism.** An **action generator independent of producer's allocator but matched to its full-drain invariant**. Per turn: from live obs, enumerate sun-verified legal captures via `orbital.solve_intercept` + `orbital.first_collision` (measured: 21 legal moves, 1.48ms). Build **K=6–8 candidate WHOLE-board plans**, each a complete assignment of EVERY source's drainable ships under a different global target-priority key: (1) producer's own output verbatim [anchor], (2) prod-weighted enemy-first (Jake's a/b), (3) cheapest-capture, (4) nearest-eta, (5) stream-commit (concentrate 2–3 sources' mass on ONE high-prod enemy), (6) producer-output-minus-lowest-value-launch. **CRITICAL: every plan allocates all ships — no 'hold' candidate ever exists → the passivity attractor (#13/#17) is structurally excluded.** Sizing = producer safe_drain by construction.

**Scoring.** For each plan, run `sim.py` rollout for H=4–6 ticks with **PRODUCER as controller for BOTH sides on ticks>0** (greedy-controller rollout is measured-garbage, NOT used), the candidate plan as the fixed first action; terminal value = `value_mlp_v3` on the endpoint (0.009ms) + small tempo bonus (enemy-production captured by H). Pick argmax. Opponent model = producer policy (validated, 17.9ms/call). **Budget:** producer-in-rollout B=6 H=4 = 871ms fits a normal 1s turn; deeper (B=8 H=8 ≈ 2.3s) only on CRUX turns from the 60s overage pool.

**Crux detector** (cheap value_mlp gate): after a 1-tick sim, if top-2 plans' value spread > `delta_crux` AND `|win-prob − 0.5| < 0.25` (genuinely contested, the +29% branch-sensitivity regime), spend overage for deep rollout; **else emit producer's plan unchanged (byte-identical to combined_v1, zero downside).** So the bot == combined_v1 everywhere except the handful of contested crux turns where lookahead can flip producer's myopic target choice.

**Why not already falsified.** Dead ideas either (a) added a NEW move producer wouldn't make (no-seams equal-value trade) or (b) introduced hold/restraint → rollout picks passivity. This does NEITHER: never adds an illegal-for-producer move, never offers hold. It only RE-ORDERS which of producer's own legal full-allocation plans to commit, decided by REAL producer-controlled rollout. Strictly anchored: off-crux it emits combined_v1's exact bytes, so it cannot regress below 1282.9 by construction. **Already-in-hand de-risk:** `counter_clone_oracle.py` measured **47.2% flip-rate** of LOST games via exactly this whole-plan-swap-then-roll-to-terminal mechanism (paired, deterministic, no gate noise) — signal demonstrably exists.

**Decisive cheap experiment — ORACLE-GAP TEST (no bot build, ~3h).** On 40 contested mid-game states (tick 20–90, |score|<12%) harvested from producer-vs-producer games: for each state compute producer's plan + the K=6 candidate plans; score every plan by a **producer-controlled rollout to terminal (full game = ground-truth label)**; measure (i) how often the rollout-argmax plan differs from producer's own plan, and (ii) when it differs, the mean terminal-margin and win-rate delta of argmax vs producer-plan. Then re-run with the **budget-limited H=6** producer-rollout scorer and measure rank correlation between the H=6 pick and the terminal-oracle pick. **This reuses `counter_clone_oracle.py`'s exact branch-rollout machinery** (paired terminal labels, deterministic) — extend its `VARIANTS` to the K=6 target-permutation plans and its `CHECKPOINTS` to the contested-state sample.

**Exact gate.** Core bet alive iff over ≥40 states: terminal-oracle argmax-plan beats producer's own plan by mean win-rate delta **≥ +0.06** (paired) with the **lower 90% bootstrap CI bound > 0**, AND the H=6 budget-scorer's pick matches the terminal-oracle's pick on **≥ 55%** of states where both disagree from producer (**Spearman ρ ≥ 0.4** between H=6 score and terminal margin across the K plans). Full-agent gate (only if oracle passes): PLAN-PICKER vs combined_v1 on `cv_tournament2.py` multi-seed pooled **n≥450** 2p with paired mirror controls, win-rate **≥ 0.53** (mirror band 0.38–0.55/set cleared by pooling); AND `cv4p_pool.py` mixed-lobby **n≥150** 4p mean4p **≥ 0** (non-regression). Must win 2p strictly and not lose 4p.

**Kill-criterion.** Kill if EITHER: (a) oracle argmax beats producer-plan by **< +0.04** win-rate OR its 90% CI includes 0 (producer's static target choice near-optimal among full plans — no-seams extends to SELECTION; **this simultaneously kills Prop-3's reorder thesis**, saving its build days); OR (b) the H=6 budget-scorer cannot recover the oracle pick (**ρ < 0.3** / match < 50% on disagreements — affordable depth too shallow to see compounding); OR (c) full-agent 2p win-rate vs combined_v1 **< 0.50** at n≥450 after passing the oracle gate (crux-detector mis-fires across a full game).

---

## 4. THE FIRST MOVE (run immediately)

**Run the PLAN-PICKER ORACLE-GAP TEST (Prop #2, Stage-1) FIRST.** It is the single cheapest decisive experiment (~3h, **no bot build, no ladder gate, no gate noise** — fully deterministic paired terminal-rollout labels), it doubles as the kill/go gate for the highest-ROI lens, AND it answers the **shared crux of BOTH top-ranked lenses**: *is there ANY exploitable target-reorder signal, or does no-seams extend to target SELECTION?* A positive result greenlights both Prop #1 (cheap source-transplant) and Prop #2 (plan-picker) with high confidence; a negative result kills both before any build spend. The 47.2% counter-clone flip-rate already in hand strongly predicts the answer is YES.

**Command/script sketch** (extend the existing oracle, do not rebuild):
```bash
cd /home/max/kaggle/orbit-wars
# counter_clone_oracle.py ALREADY: mirror v2s self-play in sim.py, lose-gate,
# K whole-plan variants per checkpoint, roll each to terminal (paired, deterministic).
# CHANGES for the oracle-gap test:
#   1. Replace VARIANTS dict (the 4p/aggro/etc cfgs) with the K=6 target-permutation
#      plans: base | enemy-prod-first | cheapest | nearest-eta | stream-concentrate |
#      drop-lowest-launch  (generate as whole producer-output reorderings, all full-drain).
#   2. Sample CHECKPOINTS from CONTESTED states (tick 20-90, |score|<12%) instead of
#      only lost-game checkpoints — harvest ~40 from producer-v-producer games.
#   3. Log per state: argmax-plan vs base-plan terminal win/loss + margin (the oracle label).
#   4. Add a SECOND pass scoring each plan by H=6 producer-in-rollout (NOT terminal);
#      log Spearman rho(H6_score, terminal_margin) and match% on base-disagreements.
.venv/bin/python counter_clone_oracle.py 40 3000 oracle_gap.json 60 full
# then a tiny analysis cell: mean(WR delta argmax vs base), 90% bootstrap CI,
#   match% H6-vs-terminal on disagreements, Spearman rho.
```

**GREENLIGHT** (→ build Prop #2, and Prop #1 in parallel): oracle argmax beats producer-plan by **mean WR delta ≥ +0.06, 90% bootstrap LB > 0**, AND H=6 recovers the pick on **≥ 55%** of disagreements (ρ ≥ 0.4).
**KILL** (→ shelve the reorder thesis of BOTH #1 and #2, fall back to comet-hardening + CONFIG_4P CMA-ES for lock): mean WR delta **< +0.04** OR 90% CI includes 0 (proves producer's static target choice is near-optimal → no-seams extends to SELECTION).

**Parallel track** (quiet core, silver-hardening, independent of oracle result): build Prop #4 comet probe behaviors (1)+(2)+(4) — intercept-capture + hold + evac — and gate vs producer-base in sim.py with comet spawns re-enabled. This defends silver regardless of the oracle outcome. **Shelve Prop #5** (3-day clone, weakest translation) and hold Prop #3 (Tempo-Engine) until the oracle answers the reorder crux.

---

## 5. DO NOT RE-PROPOSE (already falsified — do not relitigate)

- **BC imitation of Jake as an ACTOR** — dead. Per-pair BC ceiling 727 (confirmed 3×); clean n=600 gate of packed jake_bc = 0.005. Only salvage = top-3 target PRIOR (top3 acc 0.820).
- **Grafting Jake tricks onto producer** — M1 stream-commitment gate, M2 stream-relief (#20), comet-capture-into-planner (#21): ALL falsified by the no-seams wall (no leftover ships, floors load-bearing, roi inert → bolt-ons trade equal value). *(NB: the dead grafts only edited main.py; planner_core source is UNTOUCHED — that is what Prop #1 exploits.)*
- **Rollout in unused budget** — restraint-branch rollout (#13) and floor-override rollout (#17): falsified (restraint→passivity; planner allocates all ships → no ammo for search). *(Prop #2 dodges this by never offering a hold candidate.)*
- **Opening production-rush replication** (v9/v9b, #15/#16) — producer ALREADY expands Jake-fast (197 ships @t30); the rush only damaged its already-good opening.
- **Knob/bolt-on / config-tweak space on producer-V2** — EXHAUSTED and mapped. 2p config space proven FLAT (18 falsifications). Only live signal ever: CMA-ES on CONFIG_4P (mean4p +0.08, 4p only).
- **GATE CANON (non-negotiable for any submission):** 2p = multi-seed pooled n≥450 + paired mirror controls (identical bots score 0.38–0.55 per 150-game seed-set — anything below ~+0.05 pooled WR is statistically invisible). 4p = cv4p_pool mixed lobby [A,B,penguin,vanilla] n≥150. Asymmetric-cost pairs gate on a QUIET machine.
- **"Become Jake / rank-1" as a GOAL** — reframe as explicit moonshot (<5% across all lenses). Real target = gold-border / strong-silver (~1330–1430), hardened against the creeping ~1255 silver line.
