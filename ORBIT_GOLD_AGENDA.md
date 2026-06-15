# ORBIT WARS — Prioritized Research Agenda to GOLD (0.70 vs clone class)

Author: advisor synthesis, 2026-06-14. Grounded in repo code + oracle data, not generic ML advice.
Current best: **pcrux_pess** = 0.590 env_gate vs producer_v2s (clone class), n=256, 0 non-DONE → ~1300 Elo, upper-silver.
Gold ≈ 1499 (recon/PUBLIC_META.md, rank-17) → need **~0.70 vs clone = +0.11 win-rate**.

---

## TL;DR — THE ONE EXPERIMENT TO RUN FIRST

**Build `pcrux_full` and gate it.** Change ONLY the candidate set + terminal of pcrux_pess:
1. Add the 4 missing deterministic candidates — `cheapest`, `neareta`, `strike1`, `strike2` — to the
   candidate list (they require NO model; `strike1/strike2/holdall` grammar already exists in
   `oracle_gap.py` L226-243, copy it into the bot).
2. Change leaf selection from `min(value, margin01) − 0.15·overcommit` to **`value − 0.15·overcommit`**
   (KEEP the overcommit penalty — that is the proven robustness mechanism; DROP the `min(·,margin)`
   which is a pure recovery-killer, see data below).
3. Keep K_HORIZON=18, POL_M=8, trust-region CRUX_MARGIN=0.04, all timing guards.

Then: `CRUX_DIR=pcrux_full .venv/bin/python env_gate.py 96 250000 16 producer_v2s` (n≥96, NOT >n=16 in
loop's compute — run on beleriand or as the main loop's next gate, not as side compute).

**Why this first:** it is the highest-grounded lever in the entire stack. On the strike oracle
(recon/oracle_gap_strike.json, 80 contested states, 31 flippable), the deployed bot's deterministic
keyset recovers **17/31 flips**; the full keyset recovers **24/31** — a **+0.226 sim recovery** under
value selection. Both sub-changes are independently measured below. Effort: ~1-2h. Zero training.

---

## THE TWO LOAD-BEARING FACTS THE REFUTATIONS MISSED

The refutations leaned on "value ≈ margin terminal at every horizon" (from oracle_gap_VAL.json, the
reorder-only run). **That is FALSE on the strike oracle** (oracle_gap_STRIKE.json — the newer 9-key
run that includes the sparse-strike grammar). Recomputed directly from the JSON:

```
Recovery of true flips (n=31 flippable / 80 states), argmax of leaf score over the FULL 9-key set:
  H=6:   VALUE 13/31=0.419   MARGIN 2/31=0.065    MIN(v,m) 6/31=0.194
  H=12:  VALUE 18/31=0.581   MARGIN 12/31=0.387   MIN(v,m) 17/31=0.548
  H=24:  VALUE 24/31=0.774   MARGIN 19/31=0.613   MIN(v,m) 20/31=0.645
```

**FACT 1 — VALUE strictly dominates MARGIN, and `min(value,margin)` is dragged DOWN by the weaker
margin member.** At H24, value-argmax recovers 0.774; the deployed `min(value,margin)` recovers only
0.645 — a **13-point recovery loss** caused purely by the `min()`. The value net (AUC 0.907) is the
*better* selector at deployable depth; the margin terminal HURTS selection.

**FACT 2 — the sparse-strike grammar is genuinely load-bearing, and it is FREE (no model).** Of the 24
flips value-argmax recovers at H24, the winning candidate is `holdall` 8×, `strike1` 6×, `cheapest`
4×, `streamcat` 4×, `neareta` 2×, base 2×. **strike/HOLD candidates win 15 of 24 recoveries.** These
are deterministic keys (`oracle_gap.py` L226-243), NOT policy samples. The deployed bot relies on
POL_M=8 *policy samples* to find sparse strikes — but the strong policy's greedy is HOLD (76% modal)
and its samples are noisy; the deterministic strike grammar is a cleaner, cheaper, exact generator.

**Reconciling with the +0.08 pess win (the apparent contradiction):** pcrux_pess (min-ensemble) beat
pcrux_v1 (value-only, single rollout) by +0.08 real. If value-argmax recovers MORE flips, why did the
pess judge win? Because pcrux_v1 was value-only **AND had no overcommit penalty AND no trust region**.
The +0.08 came from the **overcommit penalty + trust-region** killing the value-net's over-commit
blunders (the "winner's curse"), NOT from the `min(·,margin)`. The `min()` was bundled in but is
separable — and the oracle says it is the part that costs recovery. **The first experiment isolates
this: value − overcommit (keep the proven robustness, drop the recovery-killer).** If env_gate
regresses, the `min()` was load-bearing after all and we revert that half; the candidate-coverage half
stands alone.

---

## RANKED AGENDA

### LEVER 1 — FULL CANDIDATE COVERAGE + VALUE-LED TERMINAL (`pcrux_full`)  ★ RUN FIRST
- **Post-refutation ceiling:** **0.61–0.65 vs clone class.** The candidate-coverage half is the most
  grounded gain in the stack (+0.226 sim recovery, transfers at ~0.33× = +0.05–0.07 real on the
  contested fraction). The terminal half adds up to +0.13 recovery but carries overcommit-regression
  risk. Realistic landing: **0.62–0.63** (a clear +0.03–0.04 over 0.590, the documented "qualitative
  jump" submit bar). NOT 0.70 alone.
- **First experiment (exact):**
  - In `submissions/pcrux_full/main.py` (copy pcrux_pess): set `NKEYS=5` (adds cheapest, neareta) and
    append `holdall`/`strike1`/`strike2` as explicit candidates (port `_make_plan` strike branch from
    `oracle_gap.py` L226-243 — needs `mine` sorted by ships, richest-prod enemy target, `_reaim`).
  - Replace `_rollout_pess` return `min(val, margin01) − PESS_LAMBDA*overcommit` with
    `val − PESS_LAMBDA*overcommit`.
  - Gate: `CRUX_DIR=pcrux_full .venv/bin/python env_gate.py 96 250000 16 producer_v2s`
    AND `CRUX_DIR=pcrux_full .venv/bin/python env_gate.py 96 250000 16` (vs crux_v1 floor).
  - Pre-submit: __file__-less smoke test (MANDATORY — the no-`__file__` crash killed crux twice;
    see memory feedback_kaggle_agent_no_dunder_file).
- **Effort:** 3 (≈2h build + one n≥96 gate).
- **ABANDON-IF:** env_gate vs producer_v2s ≤ 0.595 at n≥96 (no lift over 0.590) AND vs crux_v1 ≤ 0.60.
  If the value-led terminal alone regresses below pcrux_pess, **revert to `min(value,margin)` but KEEP
  the 4 new candidates** and re-gate (candidate coverage is the independent, higher-confidence half).
  Hard kill the whole lever only if even `min`-terminal + full keyset is within ±0.015 of 0.590 at n≥96.

### LEVER 2 — DEEPER HORIZON ON THE WINNING SELECTOR (H18→H24, opponent-strobed)  ★ STACK 2nd
- **Post-refutation ceiling:** **+0.01–0.03 over Lever 1** → stacks toward 0.64–0.66. The strike-oracle
  recovery cliff is real and steeper than the refutation claimed: value-argmax 0.419(H6)→0.581(H12)
  →0.774(H24)→0.871(H48). Going H18→H24 is the cheap part of that cliff. H36+ needs strobing and the
  refutation's fidelity concern is legitimate (strobing freezes the opponent exactly in contested
  states) — so cap at H24 first, probe H36 only if H24 transfers.
- **First experiment:** ONLY after Lever 1 passes. Set `K_HORIZON=24` in pcrux_full, keep
  `PER_TURN_CAP=3.5`. Re-gate n≥96 vs producer_v2s. If worst-turn >3.2s, add opponent strobing (replan
  enemy every 2nd tick in `_rollout_pess` — hold last enemy action between) to buy the depth.
- **Effort:** 2.
- **ABANDON-IF:** H24 adds <+0.01 WR vs Lever-1 baseline at n≥96, OR worst-turn >4.5s on the real
  container with strobing, OR any non-DONE appears. Do NOT chase H36+ if H24 is flat (cliff exhausted).

### LEVER 3 — pess-JUDGE EXPERT ITERATION (`pcrux_full_g1p`)  ★ THE ONLY COMPOUNDING LEVER
- **Post-refutation ceiling:** **0.59–0.63** on its own (most likely flat, per the gen-1 precedent),
  BUT it is the **only lever that compounds across generations** and the only structural path past the
  re-aim/producer-base ceiling. Its realistic role is **+0.01–0.03 stacked on Levers 1+2**, not a solo
  jump. Producer-judge gen-1 already FLAT (0.52, bal 0.658<0.667). Pess-judge labels (36.2% launch)
  are richer but unproven.
- **First experiment:** (already cooking on beleriand) finish `expert_g1p` (EXPERT_PESS=1) →
  `expert_finetune.py` → swap policy.pt into `pcrux_full` → gate n≥96 vs crux_v1.
  **CRITICAL FIX given Fact 1:** the expert that GENERATES labels should use the **value-led judge that
  wins Lever 1**, not the `min`-ensemble. Re-gen labels with `EXPERT_PESS` pointing at
  `val − overcommit` (edit `crux_search._rollout_pess` to match the Lever-1 winner before label-gen),
  or the policy distills the recovery-killing `min()` selector and inherits its 13-pt recovery loss.
- **Effort:** 4 (gen + finetune + gate per generation; back-loaded).
- **ABANDON-IF:** g1p env_gate ≤ 0.55 vs crux_v1 OR policy bal drops <0.63 — then ExIt is not the 20h
  lever; the policy is a proposer not an actor and retraining it on noisy search labels degrades it.
  Pivot all remaining compute to Levers 1+2 tuning (PESS_LAMBDA sweep, CRUX_MARGIN, POL_M up).

### LEVER 4 — PESS_LAMBDA / TRUST-REGION / POL_M TUNE (cheap judge knobs)  ★ FILLER, NOT A JUMP
- **Post-refutation ceiling:** **±0.02** — noise-band. Worth 1-2 cheap gates IF Levers 1-3 leave subs.
- **First experiment:** on the Lever-1 winner, sweep `PESS_LAMBDA ∈ {0.10, 0.15, 0.20}` and
  `CRUX_MARGIN ∈ {0.02, 0.04}` via small n=64 gates; bump `POL_M 8→12` if timing allows.
- **Effort:** 2. **ABANDON-IF:** best knob within ±0.01 of Lever-1 at n≥64 (it will be — this is polish).

---

## EXPLICITLY DOWN-RANKED (refutations stand)

- **anti-clone opponent adaptation** (counter_clone_oracle: flip_rate_of_losses 0.47 but
  flip_rate_from_behind 0.083): the flips come from changing the OPPONENT's config at checkpoints, not
  from a deployable own-action — and they vanish from behind. Effort 40, ceiling ~0.63, prerequisite
  (v2s stays modal) fragile. DEAD as a 20h lever.
- **spatial value net**: effort 40, the strike-oracle says value already dominates margin and is NOT
  the binding constraint at H≥18; the binding constraints are **candidate coverage** (Lever 1) and
  **horizon** (Lever 2). A spatial net is a multi-day build for ≤+0.04. DEAD for this window.
- **seat-bias forensics**: margin01 is mathematically seat-symmetric; the "seed 700003 seat-dependent"
  claim appears in NO repo file. No grounding. DEAD.
- **free SA over any fast rollout / comet-aware rollout / BC-as-sole-actor / producer-config tuning** —
  all in the DO-NOT-REPROPOSE lists, all falsified. DEAD.

---

## HONEST VERDICT: does anything reach 0.70 in ~20h?

**No single lever reaches 0.70.** The grounded ceilings:
- Lever 1 (candidate coverage + value terminal): **0.62–0.63** realistic, 0.65 optimistic.
- + Lever 2 (H24, strobed): **0.64–0.66**.
- + Lever 3 (one pess-ExIt generation, value-judge labels): **0.64–0.67** if it doesn't regress.

**The plausible STACK to gold, in order:** Lever 1 → Lever 2 → Lever 3 (value-judge labels) → Lever 4
polish. This stack's *honest* ceiling is **~0.66–0.67 vs clone class** (≈ 1370–1400 Elo,
gold-border/low-gold), NOT a comfortable 0.70. The structural drag is real: the producer base is 0.50
on the ~75% non-contested turns, so even perfect contested play caps near 0.50 + 0.25·(flip-recovery)
≈ 0.62–0.65 absolute; the strike grammar + ExIt sparse-striking is the only thing that touches
non-contested turns, and only weakly.

**Honest probability of GOLD (≥0.70 vs clone, ≥1499 Elo) in ~20h: ~12–18%.**
**Probability of a real qualitative jump worth submitting (≥0.62, a clear +0.03 over current, → solid
silver / gold-border): ~60–70%.** The realistic outcome of this window is **gold-border, not
secured gold** — but the gold-border bot is the right thing to lock, and the clone-flood creep + the
2-week post-lock ladder convergence (per JAKE_FAMILY) can carry a 0.66 bot over the 1499 line if the
field stays clone-dominated. Spend the window on Levers 1→2→3 in that order; submit only on the n≥96
qualitative-jump bar; bank subs on marginal results.

**The single highest-EV action right now: build `pcrux_full` (Lever 1) and run the n≥96 env_gate.**
It is ~2h of work, zero training, and the oracle data says it is the largest grounded edge available.
