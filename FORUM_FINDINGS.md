# Forum scrape -> heuristic findings (2026-06-20)

HONEST SOURCING: every Kaggle `orbit-wars/discussion/*` body is JS/auth-walled — WebFetch returns
only the page title. The items below were reconstructed from FETCHABLE adjacent sources, with
confidence flagged. High-confidence = **GitHub Kaggle/kaggle-environments#1047** (engine-bug report,
fully read) + Planet Wars canon (aichallenge wiki, zvold blog). Medium = a 3rd-party agent README
(HF kvatsa5) + Kaggle search snippets. Treat medium items as **ladder-A/B hypotheses**, not facts
(forum itself reconfirms: pure-ROI scoring went 1W-9L, "every micro-opt made a sub-700 base worse" —
matches our config-knob-dead / offline-anti-correlation law).

## TIER 1 — engine correctness (#1047, high-confidence; may corrupt our sim/features NOW)
1. **Expiring-comet BLACK HOLE:** a fleet arriving the turn a comet expires is DELETED — zero damage,
   garrison untouched. "Better to MISS an expiring comet than hit it." → FIXED: `cometgrab` and
   `compute_R[10]` now require arrival ≥1 turn before expiry (off-by-one + comet/planet step desync).
2. **Top-2 ATTACKERS only; 3rd/4th forces deleted with zero damage; incumbent garrison protected in a
   3+ way contest.** → A strike that lands as the 3rd force is pure waste. TODO: add a "can-I-be-top-2-
   at-arrival" gate to strike candidates; conversely a "let two rivals fight, snipe the depleted winner"
   4p candidate is a real exploit. compute_R's net-ships/holdability must never credit a 3rd-party assist.
3. **Coord X/Y swap (internal [id,owner,Y,X] vs agent Planet(id,owner,x,y)).** Aiming is engine-solved
   so our launches are safe; our compute_R reads the agent-facing (x,y) order → believed FINE (verify).
4. Off-by-one end (step 498), comet step-default desync (0 vs 1), co-linear tunneling (lower-id hit) —
   minor sim-faithfulness; the +1 comet margin already covers the desync.

## TIER 2 — target-evaluation ideas (medium-confidence; A/B on ladder only)
5. **Fleet speed scales with SIZE** `v = 1 + 5*(log(ships)/log(1000))^1.5` (bigger = faster). Our eta via
   solve_intercept uses full-garrison speed; if we dispatch `need` (smaller, slower) the real eta is
   later and ships_needed is under-estimated → synccap should iterate (need → eta@need → need) once.
6. **Value shape** `score = prod*turns_left / (ships_needed + eta*0.5 + 1)` with multipliers: enemy 2.05x
   (gain+deny), exposed/just-captured 2.0x, contested-neutral 0.7x, 4p weakest-enemy 1.5x, eliminate-when-
   <110-ships bonus. New signals we lack: "exposed/just-captured" and "down-weight contested neutral".
7. **"Precision" (commit exactly keep_needed + min winning margin) is the #1 skill differentiator (49→98%).**
   Direct endorsement of lever-3 (ships_needed-at-arrival / surplus / holdability). Penalize overshoot AND
   undershoot, not just rank by value.

## New-candidate BACKLOG
BUILT (in hsearch teacher EXTRA_KEYS, HS_EXTRA_STRIKES=1; validated in `_validate_heur.py`):
- **SNIPE** ✅ — land AFTER a detected enemy flip (our eta > enemy eta +1), sized to the depleted
  post-capture garrison via `need_override`. The most-endorsed Planet-Wars-canon strike type.
- **finishweak** ✅ — concentrate on the lowest-total-ships opponent; target ALL their planets when
  total < 110 (elimination), else their richest-prod planet. Hits the t60 "don't fall behind" 4p leak.
- **top-2 gate** ✅ — `_third_force()` drops any synccap/leaderbash target already attacked by >=2 other
  owners (our fleet would be the erased 3rd, #1047). `_incoming()` returns (by, eta) for this + snipe.
NOT YET BUILT:
- **knapsack opening (FastExpand)** for the 4p opening: pick the SET of first neutrals by value-vs-budget,
  not greedy one-at-a-time; the first comet wave (t=50) lands in the t60 danger window. (Producer-level
  opening change, larger surgery — left for a dedicated pass.)

## RL-input / league (confirms our levers)
- Opponent-pool mix ~70% current / 30% checkpoint-pool + ε≈0.2 uniformly-random episodes; judge on a FIXED
  eval set / live ladder, never self-play WR. Concrete anti-collapse recipe — reinforces our distinct
  sparrers (spar_blitz/turtle/swarm) + KL=0.5 recipe.
- "Feed inductive biases as features" (entity-transformer) → endorses lever-3 (resolved compute_R features).
- Coalition (2-source split) + counter-attack candidates were ladder-WORSE → keep single-source consolidation
  (synccap is min-winning concentration on ONE target = fine; avoid 2-target split-coalitions).

## Reconciliation
"Aiming precision = #1 differentiator" (one snippet) does NOT overturn our selection-first thesis — "precision"
there = sending the RIGHT SIZE to capture-and-hold (selection+sizing), which IS lever-3, since the engine auto-aims.
