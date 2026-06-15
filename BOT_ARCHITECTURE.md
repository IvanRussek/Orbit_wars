# Orbit Wars — Search+Value Bot Architecture (co-design, 2026-06-13)

Goal: build toward the SEARCH family (ladder ranks 2-8 / 1500-cloud; spirit of Jake). crux
proved a deployable search edge (+0.05-0.08 real-engine vs clone-flood). This is the principled
build on top: AlphaZero-adapted to Orbit Wars' SPARSE-STRIKE action space.

## Core problem (3 walls)
1. Combinatorial action = a SET of launches (sources x targets x ships). Can't enumerate.
2. Long horizon (~500 turns) + compounding economy -> value must capture long-term position.
3. Tight budget: producer policy = 10.5ms/call; sim.py = 0.03ms/step (cheap). The POLICY in the
   rollout is the cost bottleneck, NOT the engine.

KEY UNLOCK (Jake forensics): optimal policy is SPARSE -- Jake fires 0.63 sources/turn (producer
6.6). So the per-turn decision collapses to {hold} U {few legal strikes} -> SEARCHABLE. The
structural family shift = "select the few decisive strikes" (Jake), not "allocate all ships" (producer).

## The bot = 4 components (AlphaZero-for-Orbit-Wars)
- **Policy net** (<1ms): state -> distribution over strike-atoms (+hold). Gives (a) candidate
  PRIOR for search, (b) cheap rollout policy for BOTH sides. THE missing enabler (unblocks deep
  cheap search vs producer-10.5ms). Architecture seed = jake_policy.py (per-source target softmax +
  size head) but trained on PRODUCER, not Jake.
- **Value net** (<1ms): state -> P(win)/margin. Search leaf eval. Have value_mlp_v3 (36 agg feats,
  AUC 0.907) as baseline; upgrade = SPATIAL net (DeepSets/Transformer over planets) -- biggest
  quality jump (aggregates throw away board structure).
- **Search**: start 1-ply (crux-style: pick candidate maximizing value-after-rollout); upgrade to
  beam width B x depth D / light MCTS, policy-prior-guided, fast-policy rollouts, value leaf.
- **Opponent model**: producer-clone (ladder majority) or same fast-policy (self-play).

## Value function training (the design)
- **Representation**: [INCREMENTAL] richer aggregates + per-planet top-K; [UPGRADE, recommended for
  multi-week] Transformer/DeepSets over planets: each planet = [owner-rel, x, y, ships, prod, orbit,
  eta-to-nearest-enemy, threat-mass, ...] + in-flight fleets; self-attention captures pairwise
  threat/reinforce relations. ~10-30 planets -> <1ms.
- **Label**: score-MARGIN + TD-bootstrap (lower variance, faster) recommended over raw win/loss.
  AlphaZero-style: add a POLICY head (predict the strike the search chose) -> prior + improves per iter.
- **Data**: (a) scraped TOP replays (Jake 350 + 1500-cloud) -> strong-play (state, outcome); (b)
  self-play via sim.py (0.03ms/step -> thousands of games/night locally).
- **Loop (AZ-lite)**: gen0 = value on top-replays+producer-selfplay (= value_mlp_v3). gen k:
  bot_k = search(value_k) -> self-play -> buffer -> value_{k+1} = train(buffer) -> redeploy.
  Realistic 2-4 iters in 6 days.
- **CAVEAT**: panel found value ~= margin recovery -- but at SHALLOW depth, AGG features, in SIM
  (which does NOT predict real). A spatial value at deeper search MAY differ. GATE on env_gate
  (real engine), never AUC/sim.

## Phased plan
- **6 days to lock**: (1) native strike-search (sparse action: hold + legal strikes via orbital);
  STAGE-0 oracle = headroom kill-test; gate env_gate vs crux. (2) fast BC-policy (distill producer)
  -> cheap deep rollouts + prior. (3) if time: 1 iter spatial value, env_gate-gated.
- **Full (multi-week)**: full self-play loop + spatial policy/value + deep MCTS = the Jake family.
  By lock target = gold-border (~1462); architecture built to outlive the lock.

## DECISIONS (max committed 2026-06-13 eve)
- **FULL PATH committed** (multi-week; improvements compound, architecture outlives lock).
- Value arch: **Transformer/DeepSets over planets** (the big jump).
- Value label: **margin + TD-bootstrap** + AlphaZero policy head.
- Order: **policy-BC (keystone) first**, then SA on top.

## ★ COMBINATORIAL ACTION OPTIMIZER = the core (max's idea, validated)
The per-turn launch-set choice is a COMBINATORIAL OPTIMIZATION. Use **SIMULATED ANNEALING** as the
policy-improvement operator (NOT branch-and-bound -- no admissible bound with a learned nonlinear
value; bounded-greedy/beam over strike-atoms = fast baseline cousin):
- optimizer state A = set of launches; warm-start A0 = producer's plan.
- neighborhood: add / remove / retarget / resize a launch + HOLD (empty set reachable).
- objective f(A) = value after applying A + short fast-policy rollout (depth matters).
- Metropolis accept exp(dF/T), cool T; return best A.
- WHY > crux: crux only RE-AIMS among 3-5 fixed perms (crux_v1b adding more SAME perms = no gain);
  SA expands the NEIGHBORHOOD -> reaches sparse-strike sets crux can't express.
- CENTRAL TENSION: SA needs many cheap evals/turn. producer-rollout eval (10.5ms) too slow (~3/turn);
  frozen-1-ply eval is cheap but myopic (failed 0.233 in crux). => the FAST POLICY net is the
  KEYSTONE (cheap+meaningful opponent in rollout -> cheap deep eval -> SA at thousands of steps).

## ★ STAGE-0 result (2026-06-13, recon/oracle_gap_strike.json): GREENLIGHT
- Adding HOLD + single/double-STRIKE atoms raises the sim oracle gap **0.31 (reorder-only) -> 0.388**
  (CI [0.30,0.48]) -> the expanded action space has MORE headroom -> build the SA optimizer.
- BUT strike1/2/hold as FIXED rules still <= base (0.475/0.463/0.438) -> need the real optimizer, not
  a fixed rule. AND sim oracle does NOT predict real (3x confirmed) -> gate SA on env_gate; real edge
  may be modest. value_mlp @H24 recovery 0.77 > margin 0.65 -> value upgrade IS worthwhile (revises
  panel's "value not the bottleneck": true only at shallow depth).

## ★ PROGRESS LOG (2026-06-13/14 night)
- DATA: gen_replays.py works. Local 1200 games (202k states). beleriand 3000 games (511k states).
  Local build OOMs on 14GB at >1.3M groups -> TRAIN MUST BE ON BELERIAND (700GB, 80c, GPU, env
  ~/miniconda3/envs/orbit-rl: torch2.10+cu126, kaggle_environments w/ orbit_wars OK). Repo synced
  to beleriand:~/orbit-wars2/. policy_bc build needs SHARDING for full data (local subset works).
- POLICY net trained (beleriand GPU, 500-game npz): bal 0.653 (launch-acc 0.45, noop 0.86).
  models/policy_bc.pt (synced local). policy_infer.py = numpy export+decoder, BUT 13ms/call
  (Python feature loops) -> MUST VECTORIZE _cand_feats/_glob_feats to ~1ms for deep-rollout SA.
- SA mechanism VALIDATED (sa_search.py smoke, H18 producer rollout): SA finds +0.18 value over
  crux's 3 fixed candidates (up to +0.47), incl SPARSE strikes crux can't express. GOOD non-
  degenerate actions.
- ★ SA-1ply (sa_v1, cheap shortcut: opp move once + value after 1 tick) = **0/32 env_gate FAIL**.
  Diagnosis: 1-ply value is a BAD objective both ways -- favors OVER-COMMIT (in-flight ships look
  aggressive to value_mlp but drain planets -> captured; seed 250002 SA 12launches/138sh vs
  producer 1/24). NOT passivity. => deep rollout (H6-18) is NECESSARY; 1-ply dead.
- ★ NEXT (clear path): VECTORIZE policy_infer to ~1ms -> deep-rollout SA (objective = value after
  H6-12 fast-policy rollout, avoids the 1-ply degeneracy) -> env_gate vs crux_v1. Then self-play
  value loop. beleriand policy_full (3000 games) cooking. crux_v1 = live floor.

## ★★ THE WALL (2026-06-14 ~01:00) — SEARCH NEEDS A FAST *ACCURATE* MODEL
- policy_infer VECTORIZED: 13ms -> 2.2ms/call (vectorized cand-feats + pairwise pressure). OK.
- ★ SA-fast-policy test (sa_fp_test.py): SA searches with the cheap fast-policy rollout, the FOUND
  action is judged by the accurate H18-producer rollout. RESULT: SA finds actions the fp-rollout
  RATES HIGH (fp-eval 0.4-0.7) but H18-truth rates LOW (0.01-0.53) -> WORSE than crux on 4/5 states
  (by -0.03 to -0.55). SA EXPLOITS the weak BC policy's dynamics errors (= br_v1 / crux wall again).
- THE TENSION (fundamental): SA needs many cheap evals/turn. Producer rollout = accurate but slow
  (~0.36s/eval -> SA-producer ~11s/turn, deploy-infeasible AND ~46min/game so self-play data-gen at
  scale infeasible). Fast BC policy = cheap but inaccurate -> SA exploits it -> worse than crux.
  Value-net 1-ply = cheap but degenerate (over-commit). => no cheap+accurate model exists yet.
- HONEST: crux_v1 (+0.05, live silver) is near the practical NEAR-TERM ceiling. Beating it
  substantially = the multi-week EXPERT-ITERATION loop: bootstrap a stronger policy from the
  accurate (slow) SA-producer expert on SAMPLED states (feasible on beleriand 80c: ~8k states x
  11s / 80 ~ 18min/iter), retrain policy, repeat until policy is fast AND accurate enough to be a
  good rollout model / strong standalone player (Jake = a strong policy, no search).
- ★ NEXT cheap test: when beleriand policy_full (3000 games) ready, re-run sa_fp_test with it --
  does a STRONGER policy shrink the fp-eval-vs-truth gap? If yes -> expert-iteration is promising.
  If not -> BC ceiling is the wall, need the spatial value / different approach.

## BUILD ORDER (full path)
1. [RUNNING] data: gen_replays.py -> data/replays/ (producer self-play 2p+4p, state+action+outcome).
2. policy-BC: fast policy net (jake_policy arch, trained on producer) -> <1ms; keystone.
3. SA action-optimizer (objective = value after fast-policy rollout); env_gate vs crux_v1.
4. spatial value (Transformer/DeepSets) + self-play loop (gen -> train policy+value -> redeploy).
5. deep beam/MCTS wrapper if needed.
Ship validated pieces with daily subs; keep crux_v1 the live floor; gold-border at lock.

## Assets
sim.py (exact engine 0.03ms), orbital (exact aim), value_mlp_v3 (baseline), jake_policy.py (policy
arch seed), 350 Jake replays + scraped top games (value data), producer (prior + opponent model),
env_gate.py (THE faithful real-engine gate; sim gates MISLEAD), crux_v1 (live, climbing baseline).
Compute: local 20c reliable (beleriand down, network repair).
