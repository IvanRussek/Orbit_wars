# Orbit Wars — Compute-Scaled Gold Plan (merge of R1/R2/R3)

**Date:** 2026-06-20 · **Lock:** 2026-06-23 (~72h) · **Goal:** GOLD (ladder ≥ ~1540) · **Floor:** pcrux_4pagg (1328, silver-secure)

## 0. Thesis (the three reports are one pipeline)

The teammate reports are not three competing approaches — they are three stages of **one** pipeline written by overlapping authors:

- **R3 (autoresearch, BC):** the clone ceiling was a *data-quality* limit. 9M strong-only (≥1500-vs-≥1500) corpus → 11.5M entity-transformer BC, hard-pool composite **0.706**. RL "deferred / drifts."
- **R2 (velocycle/replikeit, anchored SP):** the gold lever. Naive self-play degrades BC; **anchored self-play** (hard KL=0.5 to frozen BC + `c_e=0` + value-GAE + strong teacher) lifts composite **0.768 → 0.867 (+0.10)**, **0.83 vs producer**. R3's "RL drifts" is *superseded* by this — same team, later word.
- **R1 (vladkoch, eval + plumbing):** rigorous intransitivity-robust evaluation + the fixes that unblock BC→RL (`ff_mult`, `MAX_P`, zero-init rel-head, PFSP league incl. producer).

**Merge:** R3's strong-data BC base → R2's anchored-SP recipe → R1's plumbing + judgment.

**The one crux:** nobody has a ladder number for the anchored-RL net. Composite over-predicts ladder by **~600 Elo** (d384 BC composite 0.768 → laddered **964**; svbc → **632**). So "+0.10 composite = gold" is a thesis, not a measurement. R1's oracle-router gap ≈ 0 proves our whole pool is producer-correlated → a pool-specialist can ace any internal gate and still ladder 964. **Therefore the ladder probe is the real selector; the offline gate only ranks candidates for the scarce ladder slots.**

## 1. Decision stack (resolved)

| # | Decision |
|---|---|
| 1 | **Ladder probe = the real SELECTOR.** Fire continuously (5/day × 3d ≈ 15 slots). Offline gate ≠ judge. |
| 2 | **Spine = R2 anchored-SP recipe on the proven d384 base.** Bigger BC (25M) / more scraping = idle-priority, won't gate-in by lock. |
| 3 | **Port RL rollout → repo `sim.py` (16,454 vs 570 steps/s = 29×).** Behind a faithfulness gate. Speeds the hsearch teacher too (it searches via the engine). |
| 4 | **Teacher = hsearch-unbounded primary, inside a PFSP league** (+ producer + pcrux + lagged self-copies). Vary teacher-mix/LEAGUE_P across runs. |
| 5 | **Offline gate (R1 rigor) = RANKER only:** n≥120 antithetic h2h vs pcrux + 4p non-regression + LCB (mean − z·se), on the **deployed greedy** policy. Prioritizes slot allocation. |
| 6 | **Fan-out = proven-recipe seeds + small grid + 1–2 box diversity slice** (NOT a wide sweep = seed-noise; NOT one giant run = nothing to select). |
| 7 | **Launch = parallel-start + migrate on gate-pass** (no idle box). |

## 2. The anchored-SP run recipe (exact)

Warm start: **d384, FEAT_V=3, `SVBC_FEAT_EXTRA`** (comet-life, own-ETA from R3) + R1 resolved features on the diversity slice.

```
KL_C = 0.5        ENT_C = 0           value-GAE (λ=0.95, γ=0.99)
EP_LEN = 150      LR = 5e-5           BS = 512
teacher OPP = hsearch_v1 UNBOUNDED  (HS_CRUX_LO=0 HS_CRUX_HI=1 HS_MAX_CRUX=500 HS_PER_TURN_CAP=2.5)
LEAGUE_P = 0.3    PFSP w_i = WR_i(1-WR_i) + floor, league = {producer, pcrux, lagged copies}
keep BEST snapshot (peak is mid-training ~it40/64), NEVER last
gate on DEPLOYED greedy (argmax + defensive reserve), NOT rollout temp-1 stats
```

## 3. Compute allocation (~16 GPU workers: beleriand 7×A4000 + DataSphere ~9)

| Role | Workers | Detail |
|---|---|---|
| **Port + faithfulness gate** | 1–2 | Wire RL rollout onto `sim.py`; must reproduce engine bit-for-bit on a fixed seed battery (comet black-hole, 4p top-2 erasure, tunneling, step-498, [Y,X] coords) before any run trusts it. |
| **Spine seeds** | ~10 | Proven recipe × grid {d384, d256, hf11-11.5M} × KL{0.3,0.5,0.7} × teacher-mix, ≥2 antithetic seeds/cell. Prioritize d384 cells first. |
| **Diversity slice** | 1–2 | The single uncorrelated bet: R1 `feat_smart` relpos (edge-takeability/node-holdability) + 4p-aware. Breaks the pool-specialist trap, revives router coverage. |
| **Ranker-gate** | 1 **dedicated + IDLE** | env_gate contention is real — a loaded box makes the adaptive-deadline bot play weaker → WR artifact. Gate box must be idle, never shared with training. |
| **Scrapers** | CPU, idle-pri | Keep accumulating ≥1500 data for the post-deadline 25M base. Not on the critical path. |

## 4. Timeline (T0 = now → 72h lock)

- **T0 (h0–1):** launch spine seeds on python engine across the fleet; start port on 1–2 boxes; bring up the dedicated gate box; verify each base loads (`ff_mult` kwarg, `MAX_P=40`, zero-init rel).
- **T0+6–12h:** port passes faithfulness gate → **migrate fleet to fast-sim (29×)**; first snapshots ranked.
- **Day 1 PM:** ladder-probe wave 1 (top-ranked candidates) — *on Max's explicit go-ahead*.
- **Day 2:** read partial Elo, re-prioritize slots; keep-best-snapshot harvest; probe wave 2.
- **Day 3:** probe wave 3; **lock final-2 uploads = pcrux_4pagg (floor) + best-laddered moonshot** (final standing = best of last 2 uploaded ⇒ floor is guaranteed).

## 5. Engineering guardrails (pre-empt the known failure modes)

- **ff_mult load-trap** — `make_net_relpos` must accept `ff_mult/dropout/arch`; use `az_relpos.py` (vladkoch branch). Without it no BC→RL handoff.
- **zero-init rel-head** — last layer of `rel` = 0 at start wherever relpos is present, else strict=False collapse (0.35→0.04).
- **MAX_P=40** identical between BC and RL (vladkoch=40 vs main=32 misaligns padded tokens).
- **Throughput/stability:** `num_workers=0` (fork-deadlock under CPU contention), `BS=512` + `expandable_segments` (16GB OOM), bf16 NaN-grad **skip the step** (one blow-up else freezes acc at 0.011), free redundant `.npz` (disk-quota → torch `mkstemp` fails), DataSphere `torch==2.5.1+cu121`.
- **Pin OMP threads** in rollout/gen workers on shared beleriand (load-explosion).
- **Launch attended / via a working launcher** — bare `nohup`/`setsid`/`tmux` on rented boxes die before config write (R1 detach trap).
- **No auto-submit.** Prepare candidates; Max gives explicit go-ahead per probe wave.

## 6. Risks & kill-criteria

- **Port fails faithfulness gate by T0+18h** → kill it, fall back to python-engine fan-out (fewer iterations, same proven recipe). Don't sink more into the port.
- **First probes return ~964** → pool-specialist confirmed; pivot slots to the diversity slice (uncorrelated relpos/4p net) as the primary gold bet.
- **All probes < pcrux 1328** → ship pcrux_4pagg, silver secured, no-gold this window. Floor is never at risk (it's in the final-2).
- **Honest P(gold):** ~25–35% if the port lands and a probe confirms >1400; lower if probes stall at the BC-ladder band (~964). The transfer of 0.83-vs-producer to the real ladder is the entire bet.
