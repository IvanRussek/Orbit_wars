# AUTONOMOUS 24H — AGGRESSIVE PUSH FOR HIGH SCORE (2026-06-14)

GRANT (max, verbatim 06-14): "да нет сейчас смысла защищать, этим будем в последние дни заниматься.
сейчас как раз можно действовать агрессивно. можешь сабмитить кстати, но помни что всего 5 сабов.
оставлю тебя на 24 часа автономно ... помни про beleriand". → SUBMIT RIGHTS GRANTED this window.
Floor protection OFF (that's for the last days). Aggressive. 5 subs/day, reset 00:00 UTC.

## GOAL: maximize real ladder rating. crux_v1 live floor = 1227. Gold ~1450. Need the BIG levers.

## OPERATING MODEL (autonomy)
- Drive via background jobs + completion watchers (each re-invokes me → analyze → next). NOT /loop.
- Heavy compute → beleriand (80c, 7 FREE GPUs, ~/orbit-wars2, env orbit-rl). Local 20c = orchestration+gates.
- env_gate (REAL kaggle engine, real overage budget) = the ONLY offline judge. sim/AUC LIE (3x). n>=96.
- Submit ONLY env_gate-gated + no-__file__-smoke-verified + timing-safe bots. NEVER blind-retry a 400
  (poll submissions list; the false-400 lesson burned 4 subs once). Track sub count.

## SUBMIT MECHANICS (verified working)
- Account = MAIN (top-level ~/.kaggle/access_token, KGAT_2c82...). Live ladder. CLI=/home/max/.local/bin/kaggle.
- Package: cd submissions/<bot> && tar --exclude=__pycache__ -czf submission.tar.gz main.py producer_core.py
  orbit_lite _cruxsim.py _cruxorb.py value_mlp_v3.json [+ _polkit.py policy.pt for pcrux-class].
- Submit: cd submissions/<bot> && /home/max/.local/bin/kaggle competitions submit orbit-wars -f submission.tar.gz -m "<desc>"
- Pre-submit smoke (MANDATORY, catches the __file__ ERROR that killed crux twice): unpack tar to clean
  /tmp dir, exec main.py in namespace WITHOUT __file__, run ~120 turns, assert DONE/DONE + worst<budget.

## DIAGNOSIS (my synthesis, grounded in repo data — supersedes ChatGPT's #1)
The enemy = 3x sim->real edge inflation. ChatGPT says #1=opponent-ensemble judge. BUT repo already
measured `crux_v2 opp=v2s == crux_v1` → opponent-identity swap is NULL within clone class. And repo
measured comets (rollout comet-free, real has shocks t=50/150/250/350/450) as a chunk of the gap.
→ My ranking: (C) comet-robustness + (D) pessimistic selection (winner's curse) > (B) opponent-ensemble.
DON'T guess — the 4-arm env_gate ablation decides. Field is CLONE-DOMINATED so producer rollout is a
GOOD model of the median opponent (ChatGPT under-weighted this).

## EXPERIMENT MATRIX (each vs crux_v1 floor, real engine, n>=96; submit winners)
- [DONE] pcrux_v1 (strong policy 0.667, current single-rollout judge) → env_gate ~0.56 (+0.06). SUBMIT #1.
- [BUILD] pcrux_pess (D): candidate score = MIN(value_terminal, margin_terminal) on SAME rolled-out
  state − λ*overcommit_penalty(ship mass in-flight at horizon end), trust-region deviate-only-if>tau.
  Cheap (both terminals from one rollout). Tests winner's-curse fix.
- [BUILD] pcrux_comet (C): comet-RISK penalty (can't predict targets) — penalize all-in/ship-concentration
  before comet windows + reward reserve/recapture ability. No comet sim (sim.py spawn_comets=False).
- [BUILD] pcrux_strongopp (B): OPP_CFG/rollout opponent = strong policy (not producer). Cheap test of
  ChatGPT thesis. Likely null per repo, but strong-policy != v2s so worth one gate.
- [beleriand] pcrux_g1 (ExIt): expert_gen.py with the WINNING judge from above → retrain policy
  (mix strong_bc + expert, soft targets) → swap → gate. The only compounding lever. Gate each gen.

## DECISION GATES — ★ CONSERVE SUBS (max 06-14: "сабы береги, только качественные улучшения")
- 2 subs used (pcrux_v1 0.547, pcrux_pess 0.590). 3 LEFT today. Spend ONLY on QUALITATIVE jumps.
- ★ SUBMIT BAR (raised): a challenger must CLEARLY beat current-best pcrux_pess (0.590 vs crux_v1) —
  i.e. >=0.62 vs crux_v1 @ n>=128 (a real +0.03 jump, not noise) OR gold-range vs producer_v2s
  (>=0.58 clone-class). Marginal (+0.01-0.02) wins → DO NOT submit, BANK the sub (carry to tomorrow).
- env_gate (real engine) + timing-safe + 0 non-DONE is necessary but NOT sufficient — also needs the
  qualitative-jump margin above. Ladder = truth. Honest ceiling check; kill dead levers, don't grind.

## ★★★ BIG WIN — pcrux_full_h24 = 0.693 vs CLONE CLASS (SUBMITTED #3, 06-14 01:41 UTC)
- STACK (all env_gate vs producer_v2s, same seeds 250000, n=192, 0 non-DONE):
  pess 0.590 -> +coverage(cheapest/neareta/strike1/strike2) 0.604 -> +VALUE-led terminal(drop min,
  keep overcommit) 0.646 -> +H24 horizon 0.693. = +0.103 over pess. CI low 0.628. worst 3.75s.
  ~gold-border/low-gold (Elo ~ v2s 1236 + 141 = ~1377 vs v2s; ladder aggregates whole field).
- The agenda's L1+L2 stack delivered ABOVE projection (0.66 proj -> 0.693 real). value-led terminal +
  H24 were the big steps (H18->H24 = +0.047, the recovery cliff).
- Active pair = [pcrux_pess 0.590, pcrux_full_h24 0.693]. 3 subs used, 2 LEFT. New submit bar = >0.693.
- NEXT push to 0.70+ (gold): L2-extend H36+opponent-strobing (cliff continues H24 0.774->H48 0.871 sim);
  L3 ExIt with VALUE-LED expert labels (re-gen, the only compounder); L4 PESS_LAMBDA tune. Only sub if >0.693.

## POST-WIN PROBES
- ROBUSTNESS: pcrux_full_h24 vs crux_v1 = 0.693 (133/192), 0 non-DONE = SAME as vs producer_v2s.
  Edge generalizes across both clone baselines -> not opponent-overfit. Submitted bot is solid.
- h36s (H36 + opponent-STROBE) = 0.551 = REGRESSION. Strobing (coasting opponent) kills judge fidelity;
  deeper horizon needs FULL opponent but that's too slow. -> H24-full = horizon sweet spot. Strobing DEAD.
  Corollary: can't cheaply buy more crux-turns/game via strobe either. Structural cap (non-contested) stands.
- NEXT (cheap, only sub if >0.693): PESS_LAMBDA sweep on full_h24 (value over-commits -> test MORE
  anti-overcommit 0.20/0.25). ExIt value-led = low-EV (capacity ceiling, expert-fit 0.34 regardless of judge).

## ★★ FORENSICS FINDING (the real lever) — forensic.py, full_h24 vs producer_v2s, 80 games WR 0.713
- 70% of LOSSES = BLOWN LEADS (mid_lead_lost 57% + early 13%); only 30% behind-throughout. Crossover
  ~50% of game, then CATASTROPHIC production snowball (peak +157 -> -2416). The bot leads then collapses.
- ROOT CAUSE: search only fires on CONTESTED band (value 0.34-0.66). When AHEAD (value>0.66) it STOPS
  searching -> producer base OVER-EXTENDS and throws the lead -> snowball. Bot stops thinking exactly
  where 70% of losses are born. CONCRETE non-filler lever.
- FIX TEST: pcrux_wide = CRUX_HI 0.66->0.80 (search guards winning-but-fragile turns w/ overcommit
  penalty). Gating on beleriand (watcher bnglkjl0g). CAVEAT: MAX_CRUX=10 overage-limited, so widening
  REALLOCATES searches (winning turns vs contested) rather than adds them — net effect empirical.
  If band-widen flat: try DEFENSIVE candidate (reinforce most-threatened owned planet) to stop snowball.
- λ-sweep = FILLER (0.25->0.698 tied w/ 0.15->0.693; 0.20->0.51 was CONTENTION artifact, see memory).
  Submitted full_h24 0.693 STANDS as best. 2 subs banked. Only sub if a variant CLEARLY >0.693.

## LEAD-PROTECTION LEVER — cheap versions DEAD (consolidate)
- pcrux_wide (CRUX_HI 0.66->0.80, search winning turns) = 0.682 = FLAT (budget-realloc; snowball is
  beyond H24 horizon so short search can't see it).
- pcrux_guard (_defensive_trim: keep 35%/4xprod reserve when v>0.66) = 0.156 CATASTROPHIC. Going passive
  when "slightly ahead" throws winning positions (you WIN by pressing when ahead). Trim family DEAD.
- VERDICT: forensics insight (70% losses = blown-lead snowball) is REAL but the fix is NOT cheap. A
  surgical incoming-threat-aware trim (only cut a launch that leaves a planet vulnerable to a KNOWN
  enemy fleet, never go passive) is real engineering + high misfire risk = low-prob TAIL, not a cheap win.
- CONSOLIDATED: BEST = pcrux_full_h24 0.693 (SUBMITTED, robustness-confirmed). gold-border ~1380-1400 Elo.
  Cheap+medium levers exhausted (horizon/lambda/band/trim/ExIt all flat-or-dead). 2 subs BANKED. Honest
  gold(>=0.70/1450) prob ~12-18% per agenda; the only remaining real lever = surgical lead-protection
  (tail). Recommend: bank subs, watch ladder convergence of the active pair, greenlight tail-work explicitly.

## ★★★ FRAGILITY LEVER WORKS — pcrux_frag = 0.734 (NEW BEST, +0.041 over full_h24)
- ROOT-FIX for blown-lead snowball: FRAGILITY penalty in the value-led terminal = sum over MY end-state
  planets of max(0, local_enemy_pressure - garrison), normalized. Lets the SEARCH pick coherent plans
  that avoid fragile (over-extended) winning positions the value net alone rates fine. + band widened to
  0.80 (search guards winning turns; band-widen ALONE was 0.682, fragility is what makes it useful).
- pcrux_frag (band 0.80, FRAG_LAMBDA=0.25) = 0.734 n=192, 0 non-DONE, worst 3.77s. CI [0.67,0.80].
  ~1410 Elo (knocking on gold 1450). frag2 (band 0.66, FRAG_LAMBDA=0.10) trending 0.71-0.75 (corroborates).
- KEY LESSON: TRIM (edit producer plan) breaks coherence -> regress (0.156/0.328). SOFT TERMINAL SIGNAL
  (fragility penalty, search chooses) -> works (0.734). Don't patch the producer; signal the search.
- NEXT: frag2 final -> pick best of {frag, frag2} -> maybe 1 FRAG_LAMBDA tune -> SUB #4 the best (clear
  qualitative jump >0.693). Stack so far: pess 0.590 -> full_h24 0.693 -> frag 0.734 (+0.144 over pess).

## ★ FINAL STATE (this session) — pcrux_frag 0.734 SUBMITTED #4, robustness-confirmed
- frag vs producer_v2s 0.734 (n192) AND vs crux_v1 0.703 (n192), both 0 non-DONE -> edge generalizes.
- λ peak = 0.25 (0.10->0.66, 0.25->0.734, 0.35->0.724). band 0.80. The fragility penalty is the lever.
- reinforce candidate stack (pcrux_frag_rein) = ~0.66 = does NOT stack (fragility penalty already
  handles defense by avoiding fragile plans; explicit defensive candidate is a worse option). Banked.
- SUBS: 4 used (v1 0.547, pess 0.590, full_h24 0.693, frag 0.734), 1 BANKED. Active pair = [full_h24, frag].
- STACK: pess 0.590 -> +coverage 0.604 -> +value-led 0.646 -> +H24 0.693 -> +FRAGILITY 0.734. +0.144.
- ~1410 Elo (gold border ~1450). LADDER not yet converged (early scores silver-band, needs hours).
- Cheap+medium levers now genuinely exhausted: horizon/lambda/band/trim/reinforce/ExIt all tested.
  Remaining = multi-day (spatial value / from-scratch strong-actor). 0.734 is near this arch's ceiling.

## ★★★ PLAN B (max chose 2026-06-14): build STRONG ACTOR from scratch (producer-base caps at silver;
## clone-env_gate is a PROXY TRAP — env 0.59->0.73 gave NO ladder lift, head-to-head frag~pcrux_v1 0.51).
- WHY local env_gate failed: optimizing vs producer clone = producer-SPECIALIST not stronger bot.
  Ladder = general strength vs diverse field. FIX = self-play (optimizes general strength, dodges proxy).
- M1 DONE: az_train.py = BOARD-AWARE net (attention over planet tokens, pointer policy src->tgt+NOOP, value
  head) + featurizer. az_actor.py = deployable actor + test. Featurized 836k states / 1766 >=1500 replays
  (9.8% launch). gen-0 imitation (beleriand GPU, models/az_gen0.pt) bal 0.681, launch-acc 0.53 (old net
  ExIt plateaued 0.34 -> CAPACITY FIXED). ★ greedy actor LAUNCHES 0.73/turn (Jake-sparse, NOT always-HOLD)
  = real actor achieved. BUT 0/20 vs producer (UNDER-EXPANDS: t40 5 vs 10 planets) — imitation weak +
  trained strong-vs-strong, mismatched vs producer-spam. az vs az = 0.50 (functional self-play seed).
- M2 (building): SELF-PLAY expert-iteration. AZ proposes M cands + short AZ-rollout + AZ-value leaf -> pick
  best -> (state, search-action, outcome) -> retrain AZ -> gen1 -> gate gen vs gen -> iterate. Search finds
  "expand more -> higher value" -> fixes under-expansion. Opponent = AZ self (NOT producer) -> general strength.
- M3: iterate gens + value on outcomes. M4: deploy strongest gen, ladder-validate. Deadline ~06-19/20.
- Files: az_train.py, az_actor.py on beleriand ~/orbit-wars2. models/az_gen0.{npz,pt}.

## STATE / KEY NUMBERS
- Live ladder (main acct): producer_v2s 1236.3, combined_v1 1231.3, crux_v1 1227.1 (all mid-silver).
- BEST = pcrux_full_h24 (submissions/), policy=strong_bc.pt. crux params: value-led terminal, K_HORIZON=24,
  full candidate coverage, PESS_LAMBDA=0.15, PER_TURN_CAP=3.5, MAX_CRUX=10. beleriand GPUs free, load ~10/80.

## ★ KEY RESULTS (this session)
- pcrux_v1 (strong pol, single-rollout value judge) vs crux_v1 = **0.547** n=256 (0 non-DONE). SUBMITTED #1.
- ★★ pcrux_pess (PESSIMISTIC: score=min(value,margin01)−0.15*overcommit + trust-region) vs crux_v1 =
  **~0.63** n>=160 (stable 0.63-0.65). +0.08 over pcrux_v1 from the SELECTION change ALONE → winner's-curse
  / value-net-overcommit was the inflation. BIGGEST lever so far. SUBMIT #2 when gate finalizes.
- ★ spol_v1 (greedy strong-policy AS ACTOR) = DEGENERATE: launches 0/320, mutual-HOLD. Policy modal
  action is HOLD (76%) → greedy never launches. CONFIRMS: strong policy is a PROPOSER not an actor.
  → ExIt (distill the search's strikes) is THE lever to make a strong standalone actor. spol ABANDONED.
- ExIt gen-1 RUNNING on beleriand (expert_gen, 12k states, 40 jobs, ~45 groups/seed, 31% launch in
  labels vs 23.9% raw → search IS more decisive). out=models/expert_g1.npz (~36k groups, ~45min).
- expert_finetune.py BUILT+synced (warm-start strong_bc.pt + expert_g1 + 3x replay, LR 1e-4, 12ep).
  Run after gen-1: `python expert_finetune.py models/strong_bc.pt models/expert_g1.npz models/strong_bc.npz
  models/strong_bc_g1.pt`. Then copy g1.pt -> pcrux_pess/policy.pt -> env_gate -> submit if better.

## NEXT (priority)
1. Submit pcrux_pess #2 (gate final imminent). 2. Gate pcrux_pess vs producer_v2s (clone class) =
   the gold-range check (need +0.08-0.12). 3. gen-1 -> finetune -> g1 policy into pcrux_pess -> gate ->
   submit #3 if better (the compounding lever; gen-2 w/ pess-judge expert if big). 4. Tune PESS_LAMBDA.
   Possible: stack comet-risk penalty on pess judge (DEFERRED — pess is the dominant lever).

## ★ RESULTS UPDATE 2 (newest)
- pcrux_pess vs producer_v2s (CLONE CLASS) = **0.590** n=256, 0 non-DONE. +0.09 vs the strongest clone
  (1236). Real-engine clone-edge, but Elo math → ~1300 (UPPER-SILVER), gold(1450) needs ~0.70 (+0.20).
- ExIt gen-1 (PRODUCER-judge labels, 30.5% launch) → finetune bal 0.658 (vs base 0.667, DOWN) →
  pcrux_pess_g1 env_gate vs crux_v1 = **~0.52** n=128 → FLAT/mild-regression. NOT submitted (sub conserved).
  DIAGNOSIS confirmed: producer-rollout expert = noisy/inflated labels (the 3x problem). Distillation fine;
  the JUDGE was the weak link — exactly the predicted failure mode.
- PIVOT (flexible): pess-JUDGE ExIt. pess-expert labels = **36.2% launch** (vs 30.5% producer, 23.9% raw)
  → more decisive. pess-gen RUNNING (expert_g1p, 12k states). Watcher bpyyco0bl. Next: finetune g1p ->
  gate. If pess-ExIt ALSO flat -> ExIt is not the 24h lever; pivot to JUDGE-tuning (PESS_LAMBDA/horizon/
  3rd-ensemble-member) + CANDIDATE-coverage (POL_M up, tactical grammar) — the judge was the real lever.

## ★ ExIt CAPACITY FINDING (important)
- TWO ExIt gens now: g1 (producer-judge labels) bal 0.658 / gate 0.52 FLAT. g1p (pess-judge labels)
  bal 0.648, launch-acc 0.42 (holds LESS than g1's 0.37 → more aggressive proposer), but EXPERT-launch-acc
  PLATEAUS ~0.34 BOTH times. → the small per-source proposer net CANNOT generalize the search's
  context-specific sparse strikes from ~36k examples. Naive distillation-ExIt = weak lever (capacity/data
  limit, not labels). More gens won't fix it. pcrux_pess_g1p BUILT (policy 7c4d5be), gate QUEUED behind
  the research workflow (don't contend local box w/ forensics agent). MGHT still help as a proposer (more
  launches) — one clean gate will settle; expectation = flat.
- RESEARCH WORKFLOW wuduoh2dr RUNNING: 6 lever-investigators + adversarial refute + synth -> ORBIT_GOLD_AGENDA.md.
  This is the redirect: max wants to RESEARCH the +0.20 gap to gold, not polish silver. Decides the real lever.

## ★★ RESEARCH AGENDA (workflow wuduoh2dr, 11 agents) -> ORBIT_GOLD_AGENDA.md
- HONEST VERDICT: NO single lever reaches 0.70. Best STACK (L1 coverage+terminal -> L2 H24 -> L3 pess-ExIt)
  ceiling ~0.66-0.67 = GOLD-BORDER (~1400 Elo), not secured gold. P(gold ≥0.70 in 20h) ~12-18%.
  P(qualitative submittable jump ≥0.62) ~60-70%. Structural cap = producer base 0.50 on ~75% non-contested turns.
- L1 = pcrux_full: add candidates {cheapest,neareta,strike1,strike2} + value-led terminal (DROP min,keep
  overcommit). Strike grammar wins 15/24 oracle recoveries (FREE, no model). min() = sim 13pt recovery-killer.
- ABLATION RUNNING (both vs producer_v2s n=96): pcrux_full (coverage+VALUE-led) local, pcrux_cov
  (coverage+MIN) beleriand. EARLY: full 0.625 (n32) | cov 0.594 (n64). => the GAIN looks like the
  value-led TERMINAL (+0.035), coverage alone ~flat (0.594≈pess 0.590). Reconciles w/ pcrux_v1: value
  ALONE-no-overcommit lost, but value+overcommit+TR beats min+overcommit+TR. Wait for n=192.
- DOWN-RANKED dead: anti-clone (flips vanish from-behind), spatial value (value already dominates margin),
  comet/SA/BC-actor. ExIt = only compounder but flat solo; use value-led judge for labels (Fact 1).

## LOG (newest first)
- 06-14 ~05 UTC: research agenda delivered. pcrux_full/cov ablation running. EARLY full 0.625 = possible
  qualitative jump (+0.035 over pess) -> sub #3 candidate IF holds n=192. Watchers b8v4j41a2(full) bef43x76q(cov).
