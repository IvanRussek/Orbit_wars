# Merge moonshot — assembled gold pipeline (2026-06-19, for TODAY's launch)

Dmitrii: `max(a,b) < merge(a,b)`. This is the merge. Every team line has ONE piece; nobody wired
them end-to-end. This doc = the assembled pipeline + exact code sources + machine plan for the 10 boxes.

## Who has what (the pieces, all already exist)
| Piece | Branch / file | Owner | Status |
|---|---|---|---|
| PFSP RL loop (PPO+GAE, league w=WR(1-WR)+floor INCL producer, KL-to-frozen-teacher, ENT_C=0.01) | `main`: `az_pg4.py`/`az_pg5.py` on `az_train3` net (PF=20) | Ivan | COMPLETE, runs |
| Relpos+comet features (RF11: dist/bearings/phase/**reach**=intercept-feasibility/net-ships/3x comet) + `make_net_relpos` | `max/scrapers`: `az_relpos.py` + `RELPOS_INTO_PG5.md` (5-step graft, verified drops onto az_train3) | Ivan/Max | COMPLETE, NOT yet run in az_pg5 |
| Elite data scraper (≥1500 ELO, pure 2p, BC-ready meta.json) | `max/scrapers`: `scrapers/scrape_strong.py` | Max | COMPLETE |
| Entity-transformer BC + **fleet-threat** features (incoming-ETA tokens; lifted offline 0.42→0.66) | `replikeit/autoresearch` & `max/bc-work`: `replikeit/sv/{features,model,train}.py` | replikeit/Max | COMPLETE (own `sv/` lineage) |
| Diverse-pool eval gate (8 bots 1000-1240, 2p WR + 4p place, anchor anti-regression) | `replikeit/...`: `replikeit/eval/{bench,pool}.py` | replikeit | COMPLETE |
| RL stability fixes (ent0.01-for-warmstart, **KL-FLOOR**, bf16-NaN-guard, EP_LEN=498) | `vladkoch`: `TEAM_HANDOFF.md`, `rl_league.py` | me | VALIDATED |

## The single mechanistic reason merge > max
- BC alone CAPS: `svbc_v1` local composite 0.68 → **ladder 632** (heuristics are ~1230). BC = warm-start only.
- Self-play FROM BC DEGRADES (in a no-floor loop): Max's `sv/selfplay.py` → entropy explodes 5→9.5,
  launch collapses to NOOP 0.04-0.09. Cause = KL_C=0.05 with **no floor** → anchor fades → drift. (Same
  trap my `rl_league` hit before I added the floor.) **NOTE:** `az_pg5`'s KL is a FIXED constant
  (KL_C=0.3, no decay) → it is already protected from this; my KL-floor there is a guard for any lowered-KL
  config. So az_pg5's merge value = **relpos/comet features + big elite warm-start + PFSP-incl-producer**,
  not the floor per se.
- Heuristics CAP ~1230 (knob sweeps plateau at 0.91 pool / ~1230 ladder).
- The config shown to CLIMB without degrading = BC-warmstart + **PFSP league incl producer** + fixed/floored
  KL to a FROZEN teacher + ent0.01 (my `rl_league`: 0.43→0.85 field). It has **never been run on the big BC
  base, with relpos features**. That untested cell = the moonshot.

## VERIFIED — integration smoke-test PASS (2026-06-19, GPU)
Built `az_pg5_relpos.py` (az_pg5 + the RELPOS_INTO_PG5 5-step graft + KL-floor) in a throwaway worktree off
`main`, ran 2 iters from a strict=False warm-start. **Composes + runs, no NaN, no launchrate collapse.**
- `compute_R(planets, av, me, comet_ids=, comets=)` → `(MAX_P, MAX_P, RF)` = **(32, 32, 11)** f32.
  **MAX_P=32 on main** (not 40), PF=20, GF=8, RF=11 — consistent across az_train3/az_train/az_relpos.
- relpos net forward = `net(P, M, G, R)`; `make_net_relpos(torch, nn, **cfg, pf=20, gf=8)`; 90,823 params
  (+1,028 `rel` MLP vs absolute net). Single forward: logits (1,32,33), size (1,32), value (1,), no NaN.
- **strict=False warm-start clean:** only fresh keys = `rel.{0,2}.{weight,bias}`, **0 unexpected**; shared
  layers (embed/enc/wq/wk/noop/size/val) load warm; `rel` receives gradients (norm 4.63 after 2 iters).
- The **5 grafts** (exact): (1) `import az_relpos as RP`; `_load_net` builds `RP.make_net_relpos(...,pf=AZ.PF,
  gf=AZ.GF)` + `load_state_dict(strict=False)`. (2) `_fwd(net,state,me,step,av)` computes
  `R=RP.compute_R(planets,av,me,comet_ids=state.get("comet_planet_ids",[]),comets=state.get("comets",[]))`,
  calls `net(P_t,M_t,G_t,R_t)`, stores R in `rec`. (3) thread R through `_gen_batch` + the PPO train batch +
  value pass; `_gae` unchanged. (4) **teacher is ALSO a relpos net → `teacher(P_,M_,G_,Rp_)`** (4-arg).
  (5) warm-start strict=False. KL-floor: `kl_c = max(float(os.environ.get("KL_FLOOR","0.05")), kl_c)`.
- **Launch caveats found:** (a) default `OPP="greedy_v3,penguin_v1,producer_v2s"` — `greedy_v3` is NOT in
  `submissions/` (fails soft, silently drops it) → set `OPP=penguin_v1,producer_v2s` or add greedy_v3.
  (b) `compute_R` is O(N²) `solve_intercept` per turn/seat = the gen cost → balance EP_LEN/jobs at scale.
  (c) teacher's `rel` head is random-but-frozen under strict=False; for a clean KL anchor, distill a relpos
  teacher first (RELPOS_INTO_PG5 option 4b).
- Env: repo-root `.venv/bin/python` has torch + kaggle_environments. Verified on `dev=cuda`.

## The assembled pipeline (4 stages)
**Lineage rule (load-bearing):** az_pg5 does `AZ.make_net(...); net.load_state_dict(d["state"])`
(`az_pg5.py:26-27`). So the warm-start MUST be the **az_train3 lineage (PF=20)**, not replikeit's
separate `sv/` net. => do the BC in az_train3+relpos lineage (or distill sv→az_train3). Port
replikeit's **fleet-threat** as extra NODE features into `az_train3`/`compute_R`; keep relpos RF11 as the
attention bias. (relpos already has reach+comet; fleet-threat ETA is the additive win.)

1. **DATA** — `scrape_strong.py` ≥1500 ELO pure-2p, accumulate daily → target 6-25M states.
   Scaling fit (Max): `composite ≈ 0.70 + 0.073·log10(N/978k)` → 6M=0.758, ~25M≈0.79.
2. **BC warm-start** — train `az_train3` net (d256 L6, fp32, `num_workers=0`) on the corpus with
   relpos+comet+fleet-threat features. Output `warmstart.pt` (cfg in checkpoint). Gate vs diverse pool.
3. **RL moonshot** — `az_pg5` + `make_net_relpos` (the `RELPOS_INTO_PG5.md` 5-step graft), warm-started
   strict=False from `warmstart.pt`. Apply MY fixes:
   - `ENT_C=0.01` (already default), KL to **FROZEN** BC teacher with **KL-FLOOR** (never decay <~0.03-0.05),
   - `EP_LEN=498` (engine-exact terminal), curriculum short→long,
   - reward `sqrt(|Δscore|)·sign` early → anneal to sparse ±1,
   - league `OPP=penguin_v1,producer_v2s`, `LEAGUE_FRAC=0.85` (PFSP incl producer),
   - bf16-NaN-guard if bf16.
4. **GATE (promotion bar)** — `eval/bench.py` + `pool.py` (diverse, no-regression vs producer/pcrux)
   AND the real bar: **h2h vs pcrux_4pagg n≥120 (2P) + 4P no-regress**. Promote a checkpoint ONLY if it
   clears n≥120 (the n=40→0.675 vs n=120→0.442 trap proved single WRs lie).

## Machine plan (Dmitrii's 10 boxes) — RL is CPU-sim-bound, prefer high-core
- 1 box (CPU): `scrape_strong` daily, accumulate corpus.
- 1-2 boxes (GPU): train the big az_train3+relpos BC warm-start on the growing corpus (data = the lever).
- 5-6 boxes (high-core): parallel `az_pg5`+relpos PFSP runs from the warm-start, varied
  seed/ent/KL-floor/league — diversity, pick best-vs-field. (Ivan's setup detaches; ours did not.)
- 1 box: continuous gate (bench pool + h2h vs pcrux n≥120) on incoming checkpoints.

## Launch commands (templates)
```
# 1. data (box A, needs ~/.kaggle/access_token)
python scrapers/scrape_strong.py --out data/strong_$(date +%F) --max_episodes 3000 --min_score 1500
# 2. BC warm-start (box B) — az_train3 lineage + relpos features
python az_train3.py data/strong_* models/warmstart 256 6   # d_model=256 layers=6, fp32
# 3. RL moonshot (boxes C..H), per RELPOS_INTO_PG5 graft + KL-floor:
ENT_C=0.01 KL_C=0.3 KL_FLOOR=0.05 LR=3e-5 EP_LEN=498 OPP=penguin_v1,producer_v2s LEAGUE_FRAC=0.85 \
  SHAPE=0.3 python -u az_pg5_relpos.py models/warmstart.pt models/pg5r_<seed> 600 160 64 <seed>
# 4. gate (box I)
python replikeit/eval/bench.py models/pg5r_*/it*.pt   # + vladkoch h2h_verify vs pcrux n>=120
```

## Submits (Dmitrii's conservative + moonshot)
- **Conservative — SUBMIT NOW** (secure the floor; not yet submitted): `pcrux_4pagg` (1328).
  `tar -czf submission.tar.gz -C submissions/pcrux_4pagg .`
- **Moonshot — by lock 2026-06-23**: best `az_pg5`+relpos checkpoint that beats pcrux n≥120 (2P) + holds
  4P. If none clears by lock, submit the best-field checkpoint as the "weakly-tested moonshot we believe in."

## Don't re-run (settled negatives)
search-distill BC (0.013), BC-alone (632), pair-bias head (NEUTRAL 0.7526≈0.7578), comet planner-patch
(tie 0.510 n100), heuristic knob sweeps (cap ~1230), producer-mirror gate (anti-correlates ladder).
