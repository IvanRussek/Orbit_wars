# RL recipe synthesis (Track R) + Planet Wars heuristics (Track H)

Source: web research on IsaiahPressman "Frog Parade" Lux S3 gold (same game shape), Toad
Brigade S1, vkrajnak JAX PPO, S3 3rd-place pure-IL, + 2010 Planet Wars winners.

## Track R — RL recipe (if heuristics plateau)
- **Algorithm: PPO** (modern consensus; S3 winner). Clipping, illegal-action masking, GAE-λ,
  entropy, optional frozen-teacher-KL anchor (stops self-play strategy cycling).
- **Architecture: ONE shared CNN encoder over the board; per-unit actions read off each
  unit's cell. NOT a per-unit net.** 8 residual blocks, 3×3 conv, squeeze-excite, d_model=256,
  fully conv, no downsampling (~10M params). Two input streams: spatial (~100 ch, temporal
  stack) + global scalars (~80) broadcast as planes and added.
- **Actor head:** index encoder at each owned-planet cell → [feat, normalized_garrison] →
  2-layer MLP → action logits. Separate 1×1-conv map for the continuous launch target/angle,
  range-masked. Orthogonal init scale 0.01. **Sum log-probs across all planets** for the joint
  policy-gradient (reward is player-level).
- **Critic:** mean of a value map → scalar; softmax-normalize across both players at train time.
- **Reward:** dense zero-sum score-diff; top-1's `sqrt(|Δscore|)·sign(Δscore)` = concave
  squashing of that (good variance reducer). Anneal toward sparse ±1 win. γ=0.9999, GAE-λ≈0.9,
  clip 0.2, 4 epochs, lr 1e-4, entropy 1e-4.
- **BC warm-start:** reconstruct the obs each expert saw; per-cell classification + per-unit
  target head. Stratify: strong opponents only, drop lost games, drop decided matches, drop
  ~90% no-ops, symmetry augment. Weighted CE (down-weight no-op). Then PPO from BC weights,
  small LR + teacher-KL anchor. NB: top-1 (Tufa) poisons replays with junk 1-ship launches once
  dominant → FILTER late-game junk.
- **No learned aux heads needed** — winners fed hand-inferred state as input channels instead.
- **Compute:** single RTX 4080 feasible in 3-4 days IF fast env (Rust/JAX, NOT pure python is
  #1 throughput lever) + BC init. Pure self-play stalls (~1900 ELO Deimos). Sim ~110k steps/s
  in Rust; GPU is the bottleneck, ~430 steps/s for 10M net, ~300M steps to plateau.

## Track H — Planet Wars classic heuristics (apply NOW, gated by bench.py)
1. **Simulate per-planet futures** with exact battle resolution (producer already does).
2. **Surplus-only sends** — a planet may only send ships it can spare without ever losing the
   planet later; defense has first claim. Anti-overextend primitive.
3. **Greedy ROI target selection** — score by ships_gained/ships_spent; **3× multiplier if the
   target is enemy-owned at arrival** (attacking production ≫ neutral grab); subtract ships lost
   to neutrals; commit (reserve ships) + rescore + repeat.
4. **Consolidate, never dribble** — send the cheapest WINNING force = enemy_at_arrival +
   reinforcements + 1, at the earliest turn affordable; **abort the whole plan if underfunded**
   (no half-captures). Synchronized multi-planet attacks beat single pokes.
5. **Defensive reinforcement by distance shell**, sent at the last safe moment.
6. **Rear→front feeders never launch their own attacks** (route surplus forward).
7. **TEMPO: "last to commit wins"** — delay departures until you must (Melis's single most
   impactful tweak). Suppresses simultaneous-move RPS volatility. → Also = 4p conservation:
   don't commit early, let opponents grind each other down.
8. **Snipe / anti-snipe** — vs an expensive neutral, arrive the turn AFTER opp pays capture cost.
9. **Strong eval > deep search** — 1-ply greedy + good eval beats shallow adversarial search vs
   a diverse population (2-ply underperformed live for Melis).
10. **Validate vs a diverse population, not your own old bots** (= our bench design).

### Track-H experiment priorities (headroom: 4p place 0.83, hard 2p bots)
- A. Config knob sweep over the DIVERSE pool (never done — team swept vs producer-mirror).
- B. 4p conservation/tempo: hold reserve on frontier sources; delay aggression; avoid being the
     ganged aggressor (biggest leak — half the games).
- C. Consolidation: fewer/bigger/faster strikes (cap waves, raise min-ship floor).
- D. Endgame ship-hoard when comfortably ahead.
- E. 3× enemy-target weighting (vs producer's current weighting).
