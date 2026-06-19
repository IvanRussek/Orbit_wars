# Improving in a stochastic, intransitive (RPS) bot-ladder — theory + cheap levers

The ask: in a noisy, rock-paper-scissors ELO ladder, what actually raises our rank — beyond the
expensive big-RL moonshot? This is the theory + a ranked list of cheap, high-EV actions.

## 1. The setting, stated precisely
- Ladder ELO ≈ expected win-rate vs the *field distribution* (the population of submitted bots),
  measured through high seed variance. It is NOT win-rate vs any one bot.
- The game is **intransitive**: producer(1236) beats pcrux(1328) h2h while ranking lower. We have proven
  RPS cycles. So "A beats B" does not compose.
- Two different optimization targets, often confused:
  - **Nash / minimax** = unexploitable vs a best-responding adversary. Pure self-play converges here.
  - **Field-exploitation** = max WR vs the *actual fixed population* on the ladder. This is what scores.
  - These differ: a Nash bot can TIE a population it could have *exploited*. The ladder rewards
    exploitation, not safety. => train and select to beat the real field, not to be unexploitable.

## 2. The convexity fact that kills the naive "mixture" idea
On a ladder, opponents are **fixed and non-adaptive to us per game**. A random mixture that plays bot A
with prob p and B with prob 1−p has field-WR = p·WR_A + (1−p)·WR_B ≤ max(WR_A, WR_B). **A random
mixture cannot beat the best single bot.** (Random mixing only helps vs an *adaptive* adversary, by
lowering exploitability — not relevant to a static ladder.)
What CAN beat max(a,b): an **opponent-adaptive router** — observe the opponent's early behavior, then
commit to the bot that counters *that* opponent. This beats the best single bot **iff our bots have RPS
coverage** (different bots are best vs different opponents). The headroom = the **oracle-router gap**
(measured in `src/router_gap.py`): mean over opponents of (best-of-our-bots vs that opp) − (best single
bot's field-WR). Gap≈0 ⇒ routing is dead; large ⇒ a cheap merge>max submit.

## 3. Levers, ranked by EV / cost
### A. Variance-reduced selection (cheapest real ELO — we are leaking it)
Selecting checkpoints/submits on noisy gates throws away ELO to noise (n=40 said 0.675; n=120 said 0.442).
- **n≥120**, and **antithetic seeds**: play each pairing both seat-orders on the SAME seed (common random
  numbers) — cancels map-luck, ~halves the variance of a WR estimate for free. (router_gap + gates already
  balance seats; add shared-seed pairing.)
- Rank by **Elo fit over the whole pool**, not a single WR. Many weak-signal comparisons > one noisy one.
- Pick the submit by a **lower confidence bound** (mean − z·se), not the point estimate — robust to the
  "lucky checkpoint" trap.

### B. State-dependent risk / variance management in PLAY (cheap, heuristic edit)
ELO is non-linear in margin: variance helps when you're the underdog, hurts when favored.
- Vs a stronger field, *increase* variance late (swing plays, all-in timing) — coin-flips favor the
  underdog. Vs weaker, *reduce* variance (consolidate, convert leads, avoid the comet black-hole / 4P
  multi-attacker erasure). A small risk-knob conditioned on score-diff + estimated opp strength.

### C. Opponent-adaptive router / mixture-of-experts at inference (the merge>max lever) — MEASURED: DEAD
Idea: fingerprint the opp early → route to the counter-bot among {pcrux, producer, rlres, crux, ...}.
**Measured 2026-06-19 (`router_gap.py`, 5 candidates × 17-bot field, n=12):** field-WR rlres 0.873 >
crux 0.848 > producer 0.814 > pcrux 0.804 > pcrux_g4 0.794; **oracle router = 0.896, gap = +0.024 raw**,
and n=12 max-over-5 inflates the oracle by ~+0.03-0.05 ⇒ **true gap ≈ 0**. Reason: our bots are all
producer-lineage → highly correlated → almost no RPS coverage; where they differ it's small and only on
mid-tier opps (kuni/roman/slawek/shuming ~1100-1240). A router cannot beat the best single bot. **Dropped.**
(A router would help only with genuinely diverse experts — e.g. a future RL net that plays a different
style than the search lineage. Re-measure once the moonshot produces one.)

### D. Put the real ladder pool INTO the RL league (exploit, don't just self-play)
Pure self-play → Nash → may tie the field. az_pg5's PFSP already includes producer; **add the scraped
`opponents/` pool to the league**, weighted WR·(1−WR)+floor, so the gradient focuses on the
beatable-but-not-yet frontier of the ACTUAL population. This directly trains field-exploitation. Cheap
change to the league config; large EV for the moonshot.

### E. Search / ExIt on a learned value (blunder reduction = variance reduction)
A 1-ply (or `az_mcts3` ExIt) lookahead on a decent value net removes tail blunders — and blunders are
what lose noisy games. Search amplifies a mediocre value into a stronger policy. Needs a value net worth
searching (az_pg5's head) first; then it's a cheap multiplier. (`src/search_actor.py` is a 1-ply start.)

### F. Population diversity → more router/ensemble coverage (medium)
Train the 5-6 parallel RL runs with *different* rewards/seeds/league-weights + a diversity bonus, so they
cover different regions of the RPS cycle. The router (C) then has more coverage; the population's
best-response set is broader. This is why the 10-box plan runs varied configs, not 6 clones.

### G. Robust submit selection vs the TOP frontier (fixes our gate's optimism)
Our pool is 800-1240; the gold frontier is 1500+. The diverse-pool composite over-predicts ladder
(svbc_v1: 0.68 → 632). Weight the gate toward the strongest available opponents (kuni05/roman_s ~1240 +
our own pcrux/producer as 1300-class anchors) and select on **worst-case vs the strong tier**, not avg vs
the weak pool. Add scraped top-100 bots if we can.

## 4. Recommended cheap path (no big spend, this week)
1. ~~Measure the oracle-router gap~~ DONE → gap ≈ 0 (C is dead until we have a stylistically-diverse expert).
2. **Antithetic-seed, n≥120, LCB selection** in all gates → stop leaking ELO to noise (B is free; biggest
   cheap real win left — our n=40→0.675 vs n=120→0.442 flip is exactly this leak).
3. For the moonshot whenever it launches: **D** (scraped `opponents/` pool in the PFSP league) + **F**
   (diverse population) are near-free config changes with the biggest exploitation EV.
4. **E** (search on value) once az_pg5 yields a value net — the cheapest post-training multiplier.
5. Side note from the gap run: **rlres_v1 is the most robust vs the contested strong-tier** (kuni/roman/
   slawek all 0.75) and tops pool field-WR (0.873) — but pool-WR ≠ ladder (pcrux is 1328 at 0.804 pool;
   10/17 pool bots lose 100% to everyone, so field-WR over-weights easy opps). rlres≈pcrux h2h (tied) ⇒
   not a submit upgrade, but it is our most field-robust learned bot — a good league opponent / diversity seed.

## 5. What NOT to do (settled)
Random per-game mixtures (convexity, §2). Single-opponent / producer-mirror gates (anti-correlate ladder).
More heuristic knob-tuning (caps ~1230). Another from-scratch BC (632). Marginal comet/rlres tweaks (ties).
