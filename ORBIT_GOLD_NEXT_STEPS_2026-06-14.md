# Orbit Wars — Next Steps to GOLD (decision synthesis, 2026-06-14 eve)

Built from: SESSION_REPORT_2026-06-14 (newest authoritative) + a 12-agent verify→design→redteam
workflow (wf_c6c3cede-18c). All three optimistic gold theses came back **survives=False**.

## HONEST VERDICT
- We are **securely SILVER**: pcrux_v1 = **1257.7** ladder Elo; silver line ~1109-1200. Not at risk.
- **GOLD ≈ 8%** in this window. Gold cutoff **1499** (rank 17, creeping up). Gap = **+242 Elo = WR 0.76-0.80
  vs the field = ~4× our current realized edge.** The entire 1530-1660 search field (teams ABOVE us) also
  fails to reach the top — jumping ~30 ranks of self-selected strong teams in 5 days is an outlier bet.

## WHAT DIED UNDER RED-TEAM (do not spend the window here)
1. **Calibrated local proxy = MIRAGE.** Only ~9 anchor Elos, 91-Elo band, mostly one lineage (pcrux family);
   ground-truth label noise is **~110 Elo** (slawekbiel 1351 vs byte-identical kuni05 1240 — same code, same
   ladder). Label error bars EXCEED the signal spread. The gold field (Jake/bowwow/flg/vkhydras) exists only
   as replay JSON, **not runnable agents**. Calibrating on sub-1240 clones just re-learns "who beats clones" =
   the proven anti-correlated thing. Dead as a primary play.
2. **AZ-as-proposer = DEAD.** The deterministic strike grammar (holdall/strike1/strike2) already wins 15/24
   oracle recoveries, FREE + exact. AZ is the *weakest* proposer (0.013 WR, 80% eliminated), models aren't even
   local, AZ+search undeployable. A selector cannot pick a good move never proposed.
3. **2p env_gate grinding = ANTI-LADDER (proven).** Spearman(env_gate-vs-clone WR, ladder Elo) ≈ **−1.0** on
   the pcrux anchors. The whole 4-submission Line-A vector was actively anti-ladder. Stop optimizing vs the clone.
4. **4p CONFIG tuning = exhausted** (BRANCH_B 0/18, "13th falsified family"; cmaes smoke → default wins;
   combined_v1 which IS 4p-tuned sits BELOW the 2p-only pcrux_v1 on the ladder). dt4p 0.677 = mirror artifact.

## THE STRUCTURAL WALL
Producer base is ~0.50 on the ~75% **non-contested** turns. Crux/pcrux search only touches the ~25% contested
turns → even perfect contested recovery caps WR-vs-clone ~0.61, nowhere near the ~0.78 gold needs. To beat the
field you need a **better BASE policy on non-contested turns**, not a better search wrapper. That is the
AZ/strong-actor dream — already failed (greedy too weak, search undeployable).

## THE PLAY: anchor silver, swing Slot B for gold (finals = E[max]/best-of → Slot B is a FREE lottery ticket)
- **Slot A = pcrux_v1** (1257, our best). Keep it live/anchored. Secures the medal. No build.
- **Slot B = the single highest-ceiling swing.** Because finals score best-of-2, a flop in B does not cost the
  silver in A — so swing the highest gold-ceiling option, not the safest.

### Immediate, zero-cost, run-first (read-only, ~1h, no submit, never been run):
`cv4p_pool.py --a submissions/pcrux_v1/main.py --b submissions/producer_v2s/main.py --pool
opponents/{vickimar_1110,penguin069_vk_edits,roman_better,multifocus}.py -n 300 --jobs 24`
→ establishes our TRUE 4p strength vs the family that actually gangs/eliminates us (BRANCH_C: live 4p WR 37.5%,
13/15 4p losses = elimination, vickimar-family in 7/15 losses, 0/9 wins). Pure decision info. If we already
≥0.50 → 4p is not the leak. If <0.45 (expected) → 4p-guard is a live silver-margin lever.

### Slot-B candidates (pick the swing):
- **B1 — vkhydras-mechanism port = ★DEAD (pre-build kill 2026-06-14).** max picked B1; a 5-min check before
  building FALSIFIED it. `opponents/vickimar_1110.py` (4866 LOC, agent() @4827) ALREADY contains every spec
  mechanism — compute_planet_reserve V12.3c4 @1022, handle_accumulator V14.2 @4055, handle_mega_hammer V14.1c
  @4147, handle_defense doom-evac V14.2 @2720; version markers top out at V14.2 = exactly the public spec.
  That public V14.2 code scores **1110-1235**, NOT 1536. `penguin069_vk_edits.py` (= vickimar +5 edits) has the
  SAME funcs at the SAME lines and plays **1235** — and **WE ALREADY OWN IT** as `submissions/penguin_v1/`
  (frozen 1235, BELOW our pcrux_v1 anchor 1257). vkhydras's 1536 edge is PRIVATE/undocumented; the spec is just
  his public 1110 code. Naive concentration grafts onto producer (army2p/bank2p) were already falsified.
  Reconstructing vkhydras = a ~1235 bot we already have, worse than the anchor. NO path to 1536. Lever closed.
- **B2 — 4p-guard graft (SILVER+/measurable, ~1.5-2d, low gold ceiling).** Two deterministic grafts for
  player_count≥4 ONLY (2p path stays byte-identical to pcrux_v1): threat-scaled reserve (wire cheap_enemy_pressure
  → capture_floor) + leader-guard (rank-1-after-t50 → ROI shift to consolidation). Code, not config (config is
  dead). Gate n≥600 vs vickimar pool + same-pool mirror arm + 2p no-regression. Caveat: winner-take-all 4p =
  surviving-but-not-winning gains outrank-vs-clone but maybe little Elo; 4p local signal may itself anti-correlate.
- **B3 — lock now, defend (zero risk).** Slot B = combined_v1 (diverse 2nd lineage). Spend subs reading the ladder.

## ★ LOCKED DECISION 2026-06-14 (max: "готов рискнуть на золото"): Slot B = G2 heavy-search gold swing
B1 dead (above). Real gold-capable architectures = the 1480-1596 cloud is CUSTOM HEAVY-SEARCH (bowwow ~1480/peak
1570 drains 225ms/turn overage as a forward base, 0.90 launch/turn selective; flg ~1510; TonyK ~1596) — NOT
producer/vickimar family (CLOUD_RECON.md). Our crux is a budget-STARVED, re-aim-ONLY version of this. G2 unleashes it.

**G2 = hsearch (heavy-search bot).** Built ON crux_search.py (reuse: producer rollout, value_mlp_v3 terminal,
_reaim, sim). THE FOUR CHANGES vs crux/pcrux (all of which fell on ladder):
1. **REAL action space** — add candidates beyond re-aim: `holdall` (HOLD/empty), `strike1`/`strike2` (1-2 of my
   biggest planets fire ENTIRE garrison at richest enemy = sparse mega-hammer concentration; port from
   oracle_gap.py L226-243), + a `strike3`/consolidate variant. These ARE the proven generator (oracle 15/24).
2. **FULL overage budget** — drop crux's MAX_CRUX=12 self-limit; budget-manage by wall-clock like bowwow
   (~1.2s/turn avg, drain the 60s pool across MANY pivotal turns, never timeout). THIS is the untested lever
   (crux/pcrux self-starve to ~9-13 turns; bowwow's edge IS using the overage everywhere).
3. **Value-led terminal, ZERO conservatism** — use `_rollout` (value_mlp_v3), NOT `_rollout_pess`. No
   overcommit/fragility/min-ensemble (all proven anti-ladder; pcrux_v1 value-led = ladder-best).
4. **Wider contested band** — search more turns (CRUX_LO/HI 0.34-0.66 → ~0.25-0.75) since budget now allows.

**HONEST CONFOUND:** pcrux_full_h24 ALSO added the strike grammar + H24 and FELL to 1166 (vs pcrux_v1 1257). But
it kept the overcommit penalty AND self-limited budget. G2's bet = the UNTESTED full-overage lever (+ pure
value-led) overcoming whatever sank full_h24, backed by the bowwow precedent that high-overage search reaches
gold-band. Genuinely uncertain — this is a gamble, not a sure thing.

**GATING REALITY (no valid offline proxy — proven):** offline gate = TIMING-SAFETY ONLY (worst-turn < budget,
overage never exhausted → 0 timeouts, 0 non-DONE, no-__file__ smoke) + a SANITY-FLOOR h2h vs pcrux_v1 on the real
engine (cv_tournament 2p + cv4p_pool 4p): a WIN = weak positive, a bad LOSS = veto (h2h-vs-one ≠ ladder). STRENGTH
= blind submit + read live ladder over days. Slot A = pcrux_v1 anchors silver; best-of-2 → G2 swing has no medal downside.

**Odds:** P(gold ≥1499) ~10-15%, P(gold-border ≥1450) ~25-30%. The honest gold gamble max signed up for.

**Build order:** (1) hsearch prototype = crux_search.py + new candidates + full-overage + value-led; (2) crux_gate
timing + h2h-vs-pcrux_v1 sanity (2p + 4p); (3) package submissions/hsearch_v1/ + no-__file__ smoke; (4) submit w/
max GO, keep pcrux_v1 anchor; (5) read ladder 3-5 days; tune. B2 (4p-guard) = silver insurance if G2 sanity-vetoes.
Do NOT grind 2p env_gate, proxy mirage, AZ-proposer, cmaes4p config.

## DO-NOT (this window)
2p env_gate-vs-clone optimization (anti-ladder); proxy-calibration as primary; AZ-as-proposer; AZ/BC/SA restart;
5h cmaes4p config sweep; chasing Jake 1810; trusting any SIM/AUC/local number as go/no-go without a live check.
