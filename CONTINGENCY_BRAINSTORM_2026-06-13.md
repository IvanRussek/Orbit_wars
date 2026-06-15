# Contingency brainstorm — fires ONLY if CMA-ES 4p final gate < 0.55

Trigger: `fg_best4p.json` and `fg_mean4p.json` both show `wrA_over_B < 0.55`
on fresh seeds (950000), i.e. the per-gen elite-base signal (+0.10..+0.15) did
NOT survive independent validation → shallow 4p config tuning is also exhausted.

State at trigger (everything falsified): 2p config flat (18), bolt-ons dead
(army/bank/focus/settled/opening/comet/stream), BC dead, value-veto/rollout
dead, comet break-even (#21). Producer has NO SEAMS. Pair = [v4-heur(M1-bad),
ot16]. Silver line ~1208, clone flood swelling toward ~1235-1255.

## The honest framing for the panel
"We spent the R&D budget. Nothing landed a detectable edge. ~7 days to lock.
The goal is GUARANTEED silver (≥90%), not a coin flip. Rank the paths."

## Lenses (3-4 agents, ≤5 per workflow-limit canon)

1. **R7 COUNTER-CLONE SEARCH (highest unexecuted lever).** Clone flood grows
   daily → exact-V2-predictable opponents become majority. Deviate ONLY in
   exact-rollout-proven LOST lines (reward already -1, downside=0). Decisive
   cheap experiment = oracle flip-rate (200 local v2s mirrors, K=6 branch
   plans per loss-checkpoint, roll to end, % losses with ≥1 winning branch).
   DETERMINISTIC, no gate noise, ~2h. Kill <15%. This is the ONE lever whose
   value rises with the flood and that the no-seams wall doesn't block (it
   swaps WHOLE producer plans, not leftover ships).

2. **STRUCTURAL 4p CODE (not config).** If config tuning failed, the 4p leak
   (ganged 13/15 losses, big-fleet bot in 7/15) may need a CODE subsystem:
   anti-ganging detection (2 enemies converging → consolidate/retreat), seat-
   aware target selection, or vkhydras big-fleet airborne consolidation
   (spec in recon/VKHYDRAS_MECHANISM_SPEC.md, multi-day). Which is buildable +
   gateable by 06-18?

3. **PURE-OPS FLOOR (the guarantee path).** Quantify: portfolio of 2 best
   v2s-class draws + reroll-if-<1180 rule + lock timing. What is honest
   P(silver) with ZERO further bot edge? Panel-1 said ~75%. Is there an ops
   lever to push it to ≥90% (e.g., which exact 2 bots, when to lock, how the
   discard-pile mega-gate winner if any slots in)? This is the fallback that
   must be locked regardless.

4. **RED-TEAM the guarantee.** What kills silver even on the ops floor? Clone-
   flood line overshoot, post-deadline convergence variance, submission-order
   re-trip, a NEW public (slawek V3) resetting the meta. What's the single
   highest-P failure and its cheapest mitigation?

## Launch command (when triggered)
Spawn 4 background agents with the lens prompts above, full context refs:
project_orbit_wars.md, recon/CLOUD_RECON.md, ORBIT_SILVER_PLAN, the night
falsifications (#19-21), CMA-ES negative result. Synthesize → ranked path to
GUARANTEED silver. Default if panel deadlocks: execute R7 oracle study (cheap,
decisive) + lock pure-ops floor pair.

## If CMA-ES 4p PASSES instead (≥0.55 fresh + 2p≥0.48)
No brainstorm. Package winner (CONFIG_4P-patched v2s, 2p byte-identical),
submit per pre-auth (displaces v4-heur), then still run R7 oracle study as the
NEXT edge on top (4p-config + counter-clone are independent/stackable).
