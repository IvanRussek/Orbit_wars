# Orbit Wars — autonomous session report (2026-06-14 PM)

Window: max away ~2h, autonomous. Mandate: submit G2 if clean + solid RL start + keep researching.
Both delivered. NO further submits without GO.

## 1. G2 (hsearch_v1) — BUILT, VALIDATED, SUBMITTED ✅

The heavy-search "Jake-recipe via search" bot = pcrux_v1 + 4 changes:
- **Jake candidates**: strike1/2/3 (1-3 biggest planets full-drain at richest ENEMY-prod target,
  bypassing producer's beta-floor) + estream (enemy-prod stream w/ 15% reserve). Port of the proven
  deterministic strike grammar (oracle 15/24). These express the sparse decisive strikes producer can't.
- **FULL overage budget**: MAX_CRUX 10→60, OVERAGE_FLOOR 30→12 → ~24 deep searches/game (vs pcrux's ~10),
  using the 60s pool as a forward base like the gold-band bowwow does.
- **Value-led terminal, ZERO conservatism** (the ladder-correct direction; pess/frag/overcommit all hurt).
- **Wider contested band** 0.34-0.66 → 0.30-0.70.

**Validation (real engine):**
- 2p h2h beats EVERY family: producer_v2s 0.667, penguin_v1 0.958, vickimar_1110 0.958, safar1 0.917,
  combined_v1 0.708, pcrux_v1 0.583. Edge GENERALIZES (not a pcrux-exploit).
- 4p NO-REGRESSION: vs pcrux_v1 in vickimar ganging pool 0.485 ≈ 0.50 (n=200) = byte-identical (4p path
  early-returns before any crux/strike code).
- Timing-safe: worst-turn 3.66s, 0 non-DONE (env_gate n=48). no-__file__ import smoke clean.
- **SUBMITTED 2026-06-14 20:12 UTC** (max GO). Strength = blind submit; the live ladder is the only truth
  (offline h2h is necessary-not-sufficient; the proxy-inversion warns beating clones ≠ ladder gold). WATCH
  the ladder over hours/days. Files: submissions/hsearch_v1/.

## 2. ★ TUFA LABS / ISAIAH RECON — the #1 is deep-RL (confirmed) — handed to RL branch

**Honesty note:** there is NO published Tufa Orbit-Wars recipe (private bot). Sources:
- His PUBLIC **Lux AI 2021** GitHub (WebFetched): IMPALA + UPGO/TD-λ + frozen-teacher KL, fully-conv
  ResNet (~20M), progressive scaling, shaped→sparse reward, GREEDY inference. This is a DIFFERENT game
  (Lux = grid) — we extrapolate the ALGORITHM, not the conv arch.
- Tufa's papers (LADDER/TTRL) = LLM reasoning/ARC — irrelevant to the game.
- **40 Isaiah Orbit-Wars replays I scraped** (recon/intel/tufa/) → the only direct evidence.

**What the replays prove (measured, 40 games):**
- **WR vs the elite field = 0.950** (38/40; beats Jake 10g, TonyK 10g, typeIIIfairy, Vadasz). Dominant.
- **Overage: ~19s spent on turn 0 ONLY (40/40 games), then 0.000s/turn** → one-time model init/JIT
  warmup, then **greedy NN inference = cheap**. NOT per-turn search. → **It's a greedy RL net.**
- Launches/turn 1.4 (sparse-decisive); **fleet size median 532, max 22279** (extreme consolidation,
  like vickimar but executed better).

**Implications (answers to max's questions):**
- **Why NOT conv for us:** conv is a Lux GRID-ism. Orbit Wars = ~10-30 orbiting planets at continuous
  coords → entity/graph representation. Our **attention-over-planet-tokens net (az_train.AZNet) is the
  right inductive bias** (capacity already proven: greedy launches sparse). We borrow Isaiah's TRAINING
  RECIPE, not his architecture.
- **Inference is NOT the bottleneck** (measured, CPU threads=1): even a 6M-param net @32×32 = 217ms/turn;
  our entity-net is far smaller → greedy deploy is trivially within the 1s budget. Training-to-strength is
  the bottleneck (where our old AZ stalled).
- **Off-policy from replays?** BC/imitation already capped at 727. Pure off-policy RL from ~40-200 replays
  = too little + sparse reward + unstable. BEST use of replays = (a) BC warm-start (gen0), (b) FROZEN
  TEACHER for KL-reg (Isaiah's stabilizer), (c) eval/league opponents. Main signal MUST be massive
  self-play on our 0.03ms sim.

## 3. RL BRANCH (G3) — az_pg.py BUILT, STABILIZED, RUNNING ✅

New trainer `az_pg.py` = **policy-gradient (PPO) self-play** on our entity-attention net (NOT the old
ExIt/MCTS that stalled). Recipe = adapt Isaiah's Lux playbook:
- PPO-clip + advantage normalization (fixed the initial vanilla-REINFORCE divergence: pol exploded to
  -2900, KL to 1300, launch oscillated 0↔collapse → now pol bounded ±0.1, stable).
- FROZEN TEACHER KL (gen0 anchor, anti-collapse). DIVERSE LEAGUE (producer 40% / self 60%). Entropy bonus.
- Warm-start from az_gen0.pt (BC board-aware net). Greedy deploy via az_actor.act.

**Status: running on beleriand GPU4** (models/az_pg1, 30 iters ~18min). First 4 iters STABLE + healthy:
genWR 0.49→0.52, launch ~0.22 (not collapsing), pol ±0.1, ent 1.3, kl 0.01-0.02. = solid start.

**★ GATE RESULT (HONEST, 40 games vs producer, real engine):**
- gen0 (BC baseline): **0.025** | az_pg1 (strong-KL): **0.000** | az_pg2 (weak-KL): **0.025**.
- → PG self-play (30 iters) did NOT beat producer; flat at / below gen0. The genWR~0.51 in training was
  self-play SYMMETRY masking flat absolute strength. **The documented wall holds:** a learned actor from a
  weak BC start can't beat the hand-tuned producer in 30 iters. Launches/turn 0.74-1.0 (it acts, just loses).
- CONFIRMS the earlier honest read: **RL-to-strength is a multi-WEEK build (Isaiah: "within the first
  month", massive scale), not a 5-day one.** Inference/deploy are solved; training-to-strength is the wall.

**Two legit fixes then tried (az_pg3, running GPU4):** (a) advantage was MIS-CENTERED (`(2W-1)-value` mixes
scales → fixed to `2(W-value)`, a real bug that weakened the gradient); (b) potential-based REWARD SHAPING
(SHAPE=0.5, dense Φ_T-Φ_t margin signal — Isaiah's shaped→sparse) + heavy producer league (0.6) + weak-KL.
DECISIVE QUESTION: does WR-vs-producer now TREND UP across iters? If 0.025→0.1+ → scale it (more iters/
compute) is worth it. If still ~0.0 → RL-in-window is dead; bank the pipeline as a post-comp asset.

**HONEST verdict on RL for THIS window:** unlikely to produce a producer-beating (let alone field-beating)
bot by lock. The pipeline (az_pg.py: stable PPO self-play, deployable) is a real durable asset, but the
medal bet for this window is G2 + the ladder. RL is the long game.

## 4. HONEST STATE OF THE THREE BRANCHES
- **G2 (hsearch)** = our deployable lock bet, SUBMITTED, beats all families h2h; ladder = truth, watching.
- **Jake-heuristic** = folded INTO G2 (strike/stream candidates) — not a separate branch.
- **G3 (RL/PG)** = the true-ceiling bet (#1 is RL). Stable start; the open question is absolute strength
  vs the field — unproven, multi-day. Inference + deploy are solved; training-to-strength is the gamble.

## 5. NO submits beyond G2 without explicit GO. Compute: beleriand GPU4 (RL), local 20c (G2 gates).
