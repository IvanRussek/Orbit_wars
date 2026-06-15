# Orbit Wars — full context brief for external analysis (2026-06-15)

Self-contained (you have no file access). We are competing in the Kaggle **Orbit Wars** bot competition
($50k, top-10 each $5k; lock **2026-06-23**, then ~2 weeks frozen-ladder convergence → final ~07-07).
Goal = **medal** (ideally gold). This brief dumps everything we've measured so you can pressure-test our
plan and propose better RL ideas. **Be skeptical and concrete; tell us where we're wrong.**

## 1. The game (verified against the exact engine we hold)
- Continuous 100×100 plane, central sun (r10) destroys crossing fleets. ~10-30 planets, some ORBIT the
  sun (angular_velocity 0.025-0.05 rad/turn), some static. Planets produce ships ∝ radius each turn.
- Action = list of `[from_planet_id, angle_radians, num_ships]`. Only owned planets fire. NOOP = [].
- **Fleet speed scales with size** (log curve): 5 ships ~1.1 u/turn, 500 ships ~4.5, cap 6.0. Bigger
  fleets fly faster AND are unattackable in flight → **concentration is mechanically rewarded**.
- **Combat resolves only the TOP-2 owner-forces at a planet** (we verified in engine source: it sorts
  arriving forces by ships desc, takes [0] and [1]; a 3rd+ owner's ships are erased without effect).
  → In 4p, don't be the 3rd attacker; let two clash then mop up.
- Comets spawn at fixed steps (50/150/250/350/450), act like planets; targets unpredictable by design.
- 1s/turn CPU + a **60s overage pool** per game. 500 turns. Win = most total ships (planets+fleets) or
  last alive. 2p AND 4p games; **ladder is ~50/50 2p/4p**.
- We have an exact standalone engine `sim.py` (0.03 ms/step, bit-exact vs the Kaggle env except comet
  spawns). So lookahead's only approximation is the OPPONENT's policy; dynamics are free+exact.

## 2. Scoring / meta
- Bayesian skill rating (TrueSkill-like), starts μ≈600, climbs over hours. **Only the latest 2
  uploaded submissions are ranked** (finals = E[max] of those 2). 5 submissions/day.
- Medal cutoffs (creep up over time): **GOLD ≈ 1499** (rank ~17), silver ≈ 1109-1230, bronze ≈ 1060.
- The ladder is **clone-dominated**: the majority is a public "Producer" torch flow-planner family
  (~1100-1240). A small heterogeneous elite sits at 1480-1797.

## 3. The competitive field (we scraped + fingerprinted real replays)
- **#1 Isaiah @ Tufa Labs (1797)** — we scraped 40 of his games. Measured: WR 0.95 vs the elite field
  (beats #2 Jake 10/10, TonyK, etc). **Overage: ~19s spent ONLY on turn 0 (40/40 games), then 0.000s/
  turn** → one-time NN init/JIT warmup, then GREEDY net inference. **He is a deep-RL greedy net, NOT
  search.** Sparse (1.4 launches/turn), extreme consolidation (fleet size median 532, max 22279; grows
  early 28 → mid 193 → late 679 = economic snowball). Isaiah's PUBLIC Lux AI 2021 repo (a similar game)
  used IMPALA + fully-conv ResNet (~20M params) + frozen-teacher KL + greedy inference + ~weeks training.
- **#2 Jake Will (1705)** — we forensically analyzed 207 of his games: a POLISHED DETERMINISTIC HEURISTIC
  (zero overage, analytic aim, sizing == producer's safe_drain formula exactly). His 2 edges: temporal
  stream-commitment (sub-floor sustained waves that the cumulative stream takes; 20% of attacks below the
  producer's per-turn floor, 43% of those still take the target) + enemy-production targeting (87% of
  attacks on enemy planets vs producer's ~65% on neutrals). We could NOT clone him (hand-clone 0.02 WR).
- **1500-cloud (bowwow ~1480/peak1570, flg ~1510, TonyK ~1596)** — custom HEAVY-SEARCH bots (bowwow drains
  225ms/turn overage as a forward base; 0.90 launches/turn selective). NOT producer-family.
- **Producer family** (slawekbiel/kuni05/penguin/vickimar/safar1, ~1100-1240) — the clone meta.

## 4. Our assets
- Exact engine `sim.py`; intercept solver `orbital.py` (validated). Producer source we run as a bot
  (`producer_v2s`, ~1236 ladder). A value net (`value_mlp_v3`, 36 aggregate feats, AUC 0.907).
- An entity-attention policy/value net (`az_train.AZNet`): TransformerEncoder over planet tokens
  (d_model 64, 4 heads, 2 layers, ~90k-370k params), pointer policy (per source planet → softmax over
  target planets + NOOP) + size head + value head. ~entity representation (right for a continuous
  planet-set game; we deliberately do NOT use conv, which is a grid/Lux-ism).
- BC gen-0 (`az_gen0`) cloned from ≥1500 human/bot replays: **0.025 WR vs producer** (too weak; the
  strong replays are sparse/hard to imitate).

## 5. Branch G2 — heavy-search bot (SUBMITTED, our medal bet for this window)
`hsearch_v1` = producer base + deep-rollout search on contested 2p turns. Candidates = producer's plan +
re-aim variants + **Jake-recipe strikes** (1-3 biggest planets full-drain at the richest enemy-prod
target, bypassing the producer's per-turn floor) + HOLD + policy samples. Each candidate scored by an
H18 producer-rollout (producer plays both sides) → value_mlp_v3 terminal (value-led, **zero
conservatism**). Uses the FULL 60s overage (~24 searches/game, like bowwow), 4p path byte-identical to a
known-good producer config.
- Real-engine h2h (40-game gates) beats EVERY family: producer 0.667, penguin 0.958, vickimar 0.958,
  safar1 0.917, combined 0.708, our prior best pcrux_v1 0.583. 4p no-regression confirmed (0.485 vs
  pcrux in a ganging pool, byte-identical). Timing-safe (worst 3.66s, 0 non-DONE).
- **Live ladder: climbing 600 → 1211 over ~2h and rising.** This is the real test (offline h2h is
  necessary-not-sufficient: we have evidence that beating the producer-clone OFFLINE can ANTI-correlate
  with the ladder — our conservative variants beat the clone 0.59-0.73 offline but sank to 1166-1186 on
  the ladder while the LEAST clone-beating variant sat highest at 1257; Spearman ≈ -1 across that family).
  So we trust ONLY the live ladder for strength.

## 6. Branch RL (the standing mission — build it regardless of in-window payoff)
We built `az_pg.py`: PPO self-play on the entity net, with PPO-clip + advantage normalization (centered
2(W-V)) + potential-based reward shaping (Φ_T−Φ_t margin) + frozen-teacher KL + a league option + greedy
deploy. It's stable (no divergence/collapse). Inference is cheap (a 6M-param conv net measures 217ms/turn
on CPU threads=1; our entity net is smaller → trivially within budget; greedy, one forward).

**HARD experimental results (this is the crux — please analyze):**
1. **PPO self-play + producer-league (30-40 iters, ~720k steps): WR vs producer ≈ 0.000-0.025** (= gen0).
   Flat. genWR ~0.51 was self-play SYMMETRY masking zero absolute gain.
2. **Scaled PURE self-play (6.14M steps, jobs=72): genWR rises 0.575→0.591, launch 0.20→0.30, BUT
   gate vs producer at checkpoints it4/it12/it20 = 0.000 / 0.000 / 0.000.** → **Self-play improvement is
   ORTHOGONAL to beating the producer.** It gets better at beating its own weak lineage; that does NOT
   transfer to the strong hand-tuned producer. More steps do not help (decisive).
3. Throughput: ~1410-2000 states/sec at 72 CPU workers (per-worker CPU net-forward is the cap). Pure
   self-play is ~10× faster than producer-in-loop (producer ~5-20s/game). Vectorizing the whole env
   (sim+featurize+intercept, JAX-style) could give 10×+ but is a big build.

**Our diagnosis of WHY RL is stuck (2 root causes):**
- (a) **Weak warm-start**: gen0 = 0.025 vs producer; self-play from a near-zero policy can't bootstrap to
  producer level (local optimum). 
- (b) **Self-play is orthogonal** to beating a strong fixed opponent that's outside the self-play
  distribution; and training vs producer from a weak start gives no gradient (loses 100%, sparse signal).

**Current pivot (running now): producer-distill warm-start (`gen-0'`).** Generate unlimited clean
producer-vs-producer games, BC the entity net to clone producer → start at ~producer parity (~0.4-0.5 vs
producer) instead of 0.025. THEN league/PG-train from gen-0' WITH producer (and the strong field) in the
loop, so "beat producer" is directly in the objective and there's a real gradient from competitive games.
Open risk: BC-of-producer caps at producer-level (silver); the bet is that self-play/league FROM parity
climbs ABOVE producer (AlphaZero-style). Unknown if our entity net + PG can exceed the hand-tuned producer.

Reference point: a Kaggle competitor reported a 500k-param PPO agent reaching ~top-100; top RL teams use
entity-transformers + PFSP + JAX (10k SPS) + ~100M steps over days on multi-GPU. Isaiah (#1) is RL.

## 7. The questions we want pressure-tested
1. **Self-play orthogonality**: is producer-distill warm-start + producer-in-loop league the right fix, or
   is there a better way to make self-play transfer to beating a strong fixed opponent? (PFSP weighting?
   reward design? opponent curriculum producer→stronger?)
2. **Can a ~0.1-1M-param entity-attention net + PPO realistically EXCEED the producer** (a strong
   hand-tuned flow planner) within ~100M steps / a few days on 1-7 GPUs? Or is the producer a ceiling for
   this scale, and we need entity-transformer + far more compute (Isaiah-scale)?
3. **Warm-start target**: distill producer (easy, silver-ceiling) vs distill our heavy-search `hsearch`
   (stronger, +0.05-0.08 over producer, but slow to generate) vs distill the strong replays (gen0, failed
   at 0.025)? What gives the best RL launchpad?
4. **Reward**: we use terminal win/loss + potential-based margin shaping. Better dense signals for this
   game (production-rate lead? planet count? the consolidation/snowball that Isaiah exhibits)?
5. **Throughput**: is it worth building a fully vectorized (batched-tensor) env for 10×+ SPS, or is
   warm-start + opponent-curriculum the binding constraint (so scale is premature)?
6. **Hybrid**: should RL output raw launches (hard) or PARAMETERS of a rule-based engine (mission weights),
   given the producer's strength? (We've exhausted producer scalar-config tuning ~20× — it's a tight local
   optimum — but RL-controlled per-state parameters are untried.)
7. **Honest medal read**: G2 is climbing (1211). Given gold≈1499 and the field, where should we place the
   bet — keep hardening G2 (search), commit to scaled RL (multi-day, uncertain), or a hybrid?

## 8. Constraints
- Compute: a 7-GPU/80-core server (beleriand) + a 20-core local box. ~8 days to lock. 5 subs/day.
- We trust ONLY the live ladder for strength (sim/offline gates mislead; offline-vs-clone can anti-correlate).
