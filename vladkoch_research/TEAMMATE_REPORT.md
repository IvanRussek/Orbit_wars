# Vladkoch line — full report for the team (2026-06-19)

Status: **paused, nothing running, box gassed.** Vast credit used **~$2.68** (left $11.08).
Branch `vladkoch`. Best team submission stays **`pcrux_4pagg` = 1328** — none of my lines beat it.
This doc = everything I tried, the numbers, what I borrowed from whom, and what I'm handing you.

---

## 0. The single most important takeaway (validation / RPS)
**Results are relative + intransitive (rock-paper-scissors). A single win-rate lies.** Proven 3 ways:
- producer-mirror gate ANTI-correlates with the ladder (Spearman ≈ −1).
- my RL net `it81` scored **0.85 vs a soft 800-1240 pool but 0/48 vs the strong tier**.
- **producer (1236) beats pcrux (1328) head-to-head.**
**Rule we should all use:** a bot is only a real upgrade if it beats `pcrux_4pagg` at **n≥120 h2h** AND
doesn't regress 4P. I built `gate_pool.py` (diverse field) + `tournament.py` (RPS matrix) for this.
The n=40→0.675 vs n=120→0.442 flip on my own RL is exactly why n≥120 matters.

## 1. What I tried, in order, with numbers

| # | Lever | What it is | Result | Verdict |
|---|---|---|---|---|
| 1 | BC-of-elite (scaled) | clone elite ladder replays, entity-transformer, outcome-weighted | field-WR ~0.43, val 0.66 | silver-class, not gold |
| 2 | **Search-distill BC** | distill the uncapped crux search (strong teacher) → fast net, 88k states | val-bal **0.76** but **0.013 vs producer** | **DEAD** — compounding wall (val-acc lies) |
| 3 | comet-aware distill | + comet features on #2 | 0.006 ≈ 0.013 | comets don't fix BC → cap is interface, not features |
| 4 | **Comet leak fix** (pcrux) | planner `attack_target_mask` masks comets out; aim is circular-orbit (wrong for comets) | gated `CX_COMET`; field A/B 2P +0.016 (~noise), 4P flat | safe, marginal; diagnosis → Ivan's relpos-comet |
| 5 | **My RL self-play** (`rl_league`) | league-PPO+GAE, KL-to-BC anchor, from a BC warm-start | climbed **0.43→0.85 field** then **peaked BELOW pcrux** (h2h n120 0.44→0.33) | not a submit; caps at the league's strength |
| 6 | search + RL-value | 1-ply value search on it81 (the #1-bot edge) | search 40s/game; built on weak it81 | shelved |
| 7 | rlres_v1 tuning | DEV_MARGIN sweep on the team's RL-residual | rlres ≈ pcrux (tied 0.517 n=60); margins 0.0/0.05/0.15 = 0.50-0.55 | tied, no clear win |
| 8 | az_pg5 PFSP RL | the team's better loop (producer IN the league) | runs clean **foreground** (it0 producer-WR 0.39); **couldn't detach reliably** on the box | THE next bet, needs attended run |

### Why my RL (#5) peaked below pcrux — the key mechanistic finding
My `rl_league` self-plays vs a flat league (producer/penguin + own snapshots). It learns to beat that
league but **the advantages shrink to ~0** once it's even with the league → no signal to climb past it.
`az_pg5` fixes this with a **curriculum-PFSP league** (weights opponents by WR·(1−WR), focusing the
gradient on the ~even frontier, incl. producer) — so it can actually learn to beat producer/pcrux.
That's why az_pg5 is the right next run.

### The big RL bug I found + fixed (matters for ANY of our RL)
**`ent_coef=0.05` (Lin Myat Ko's value, for from-scratch RL) is WRONG for a BC warm-start.** At 0.05 the
entropy bonus (0.05·2.0≈0.10) dwarfs the KL anchor (≈0.018) → entropy inflates 1.0→2.0 over ~12 iters →
policy drifts off the BC manifold into a degenerate specialist → field-WR **regressed 0.43→0.26**.
**Use `ent_coef=0.01` + a KL floor (never decay the BC anchor to 0)** when warm-starting from BC.
(az_pg5 already defaults ENT_C=0.01 — good.) Also fixed a **bf16 NaN-gradient bug** in BC that silently
froze training on a real GPU (skip the optimizer step when grad-norm is non-finite).

## 2. What I borrowed, and from whom (attributions)
- **Team code (origin/main, mostly Ivan Vorfolomeev):** `pcrux_4pagg`/`crux_v1` (search bots, the
  anchor), `rlres_v1` (RL-residual), `az_pg5` (PFSP RL loop), `az_relpos`/`compute_R` (relpos+comet
  features — Ivan built the comet RF8→11 directly from my comet diagnosis), `az_distill_search`,
  `sim.py` (fast engine), `orbital.robust_aim`, `submissions/{producer_v2s,penguin_v1}`.
- **replikeit (teammate):** the `sv/` BC pipeline + the diverse-pool field-gate idea + the "producer-gate
  anti-correlates with ladder" finding (his `strategy.md`). I generalized it into `gate_pool.py`.
- **Dmitrii (advisor):** the **comet-ignore question** (→ leak #4), the RPS/"winning vs one agent ≠
  stronger" warning, the #12-competitor **PairPose / relative-pos-encoding** intel, the score-diff /
  4p-conservation reward intel.
- **Forum + analogous comps:** Lin Myat Ko thread 697725 (PPO config, terminal ±1 reward, entity
  transformer, JAX-throughput), Toad Brigade Lux-2021 (frozen-teacher KL, sample-without-replacement),
  Isaiah/Lux-2024 (global+entity split, value softmax), vkhydras (BC-of-elite top-20 at 28M states),
  souldrive (don't blind-clone the #1 search bot), **kaggle-environments issue #1047** (engine bugs:
  comet expiry black-hole, 4P multi-attacker top-2 erasure, geometric tunneling, premature
  termination step 498, coord `[Y,X]`).
- **arXiv:** 2301.01609 (Lux massive-agent self-play, NOT pos-encoding); MAST 2509.17195 / RoFormer /
  Shaw — for the relpos idea. Lin Myat Ko hypers (clip 0.2, λ0.95, γ0.99, lr 3e-5).

## 3. Engine bugs to exploit/avoid (from #1047, audited vs our `sim.py`)
Our `sim.py` is **faithful** to these (RL trains on real physics): combat = top-2 forces only (3rd+
vanish); comet expiry deletes the arriving fleet (black-hole). **One fix:** real game ends step **498**,
not 500 — set `EP_LEN=498`. Exploitable: 4P multi-attacker erasure (can't gang a defender → conserve
in 4P); shield only blocks with a lower list-index; never aim at a comet expiring on arrival.

## 4. The gold path (consensus) + our next steps
Heuristics cap ~1240; everyone >1400 is RL/RL+search. Path:
1. **az_pg5 PFSP self-play** from a BC warm-start (bc1500), league incl. producer, ent0.01, KL-anchor —
   the right run. Throughput is the limiter (python sim ~570 SPS); 80-core box helps; vectorized/JAX
   env = 20-30× (the real long-term unlock). **Run it attended** (it wouldn't detach for me — likely an
   env/multiprocessing quirk; Ivan has the working setup).
2. **1-ply search on the learned value** (the #1-bot edge) once az_pg5 gives a value net worth searching.
3. **Separate 4P policy** (+~120 ELO per forum) — our biggest untapped leak; az_pg5 is 2P.

## 5. Submission
Best deployable now = **`pcrux_4pagg` (1328)**:
`tar -czf submission.tar.gz -C submissions/pcrux_4pagg .`
Submit a NEW folder **only** when it beats pcrux n≥120 (2P) and holds 4P. I have no such candidate yet.

## 6. Artifacts I'm leaving (branch `vladkoch`)
`gate_pool.py` (field gate), `tournament.py` (RPS matrix), `search_actor.py` (1-ply value search),
`rl_league.py` (RL fixes), `COMET_FIX_SPEC.md` + `comet_planner.patch`, `TEAM_HANDOFF.md`,
`STATUS_AND_GOLD_PATH.md`, `results/session_2026-06-18b.md` (full numbers), `models_local/rl_peak/`
(the it81 RL net, 0.85-vs-soft-pool, for use as a league opponent or diversity).
