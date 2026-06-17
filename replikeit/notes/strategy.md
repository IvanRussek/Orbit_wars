# Orbit Wars — replikeit working notes

Date started: 2026-06-17. Deadline: 2026-06-23 (final sub). Target: **bronze** (gold ideal).
Team of 5; others run RL; this track = heuristics first, then RL if heuristics plateau.

## Where we stand (2026-06-17)
- Peak ever submitted: `pcrux_v1` = **1257.7** Elo. Deployed base `producer_v2s` public 1236.3.
- Newer "improvements" REGRESSED on ladder (hsearch 1224, pcrux_g4 1210) despite winning
  local gates → **proxy-inversion** (see below). Tracked-2 currently ~1210.
- Current ladder gold cutoff ≈ **1550** (top-10). Bronze is plausibly already near our peak.

## THE central lesson (two independent confirmations)
**Local WR vs producer-MIRROR anti-correlates with the real ladder (Spearman ≈ -1).**
1. Our own `SESSION_REPORT_2026-06-14`: env_gate-vs-clone optimization pushed the bot into
   "producer-specialist" mode that loses to the diverse aggressive field.
2. Dmitrii's talk (team advisor, Kaggle CM): "если агент побеждает другого агента, это
   вообще не значит что он сильнее" — rock-paper-scissors between agents; validation is the
   hard part of this competition.

→ **Fix:** gate vs a DIVERSE pool of real scraped ladder bots (`replikeit/eval/pool.py`),
in BOTH 2p and 4p, AND require no-regression vs our own anchor. Ladder is final truth.

## Transcript analysis — Dmitrii Rudenko (actionable distilled)
- **4p strategy** (half the games): aim for ≥2nd, conserve forces, let opponents grind each
  other down, finish weakened survivors. Reward 1st=1, 2nd=1/3. → Our #1 known leak is 4p
  gang-elimination (~37% WR, lose half via elimination). Biggest cheap heuristic win.
- **RL reward shaping**: don't train on win directly — train on **score-diff** (top-1 uses
  `sqrt(|Δscore|)·sign(Δscore)`). Curriculum: short games (100-150 turns) first, then extend.
  Pick "attack-start turn" from top-10 replay stats.
- **MA-PPO**: treat each planet as an actor sharing one net → ~10x signal/turn, faster
  convergence. Needs coordination (multi-planet strikes on one target).
- **Auxiliary heads**: predict planet-captured-in-N, opponent counterattack, opp attack
  target. Improves representation (Tony K / Lux S3 trick).
- **BC from replays**: seed is known per replay → reconstruct env; launch angle+ships known →
  classifier copies top players. Gets silver. DAgger; stratify by bot-version/mode/outcome.
  Then BC-encoder → attach PPO heads → fine-tune. Heuristic bot = strong teacher (beats pure
  self-play orthogonality). PFSP league with teacher up-weighted.
- **BC poisoning by top-1 (Tufa/Isaiah)**: once dominant, sends garbage 1-ship fleets in
  random directions to poison anyone cloning his replays. → FILTER his late-game junk before BC.
- **Perf**: 2 Kaggle CPUs (AMD+Intel) → compile both + PGO + quantization to fit a bigger net.
  Rewrite env in Rust/CUDA for fast self-play. Angles are closed-form — never RL the orbital
  mechanics. Match the JS engine's buggy cos/sin in your aim code.
- **Don't trust coding agents** — they lie/lazy/hallucinate; verify everything (esp. that an
  edit actually ran and helped, not silently skipped).

## What the TOP bots do (our scrape intel)
- Isaiah/Tufa (#1, ~1757): deep RL **greedy net**, no per-turn search. Extreme fleet
  consolidation (median fleet ~500, ~1.4 launches/turn). 19s turn-0 model init, ~0/turn after.
- Jake family (~1748): heavy-search, drains full overage as a forward base, sparse selective
  launches (~0.9/turn).
- Our producer: 6.6 small waves/turn. Fleet speed scales with size
  (`1ship=1.0/turn → 1000ship=6.0/turn`) → many-small-waves = slow + fragmented + easy to
  defend piecemeal. **Consolidation is a fundamental, ladder-transferable, under-pulled lever.**

## Plan
### Track H — heuristics (autoresearch loop, gated by replikeit/eval/bench.py)
High-value, untried-or-underpulled, ladder-plausible levers (overlay on producer output so it
degrades to producer and can't hard-regress):
1. **4p survival/conservation** — hold reserve on border sources prop. to reachable enemy mass;
   avoid being the aggressor that gets ganged; let others fight (biggest leak, half the games).
2. **Fleet consolidation** — fewer/bigger/faster strikes; merge same-target launches; cap
   waves/turn; raise min-ship floors.
3. **Comet grab** — aggressively capture comets early (spawn t=50/150/…, start low ships,
   give +1 prod + mobile capture point); don't strand fleets on departing comets.
4. **Endgame ship-hoard** — game scored by total ships; once winning late, stop throwing ships
   into doomed attacks, hold production.
### Track R — RL (if H plateaus below current best)
BC warm-start (producer teacher + filtered replays) → PPO, reward `sqrt(|Δscore|)·sign(Δscore)`,
MA per-planet actor, GAE(λ), aux heads, PFSP league w/ teacher up-weighted. RTX4080, fast sim.

## Benchmark (`replikeit/eval/`)
- `pool.py` — 8 diverse scraped opponents (~1000-1240 ELO).
- `bench.py` — real-engine, parallel; composite = 0.5*wr2p + 0.5*place4p ∈ [0,1]. Crash penalty.
- Validate the metric correlates with known ELO order before trusting it (cross-check below).
