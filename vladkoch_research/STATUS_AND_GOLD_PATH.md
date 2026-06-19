# Orbit Wars — status + path to gold (vladkoch line)

Date 2026-06-19. Lock 2026-06-23 (~4 days). Team peak submission **pcrux_4pagg = 1328** (heuristic+search).
Gold cutoff ~1540-1590. This doc: what's done, what's the bar, the gold path, next steps, submission.

## The one hard truth (validation)
Results are **relative + ELO/RPS** — transitivity breaks. Proven repeatedly here:
- producer-mirror gate ANTI-correlates with the ladder (Spearman ~ -1).
- our RL `it81` scored **0.85 vs a soft pool but 0/48 vs the strong tier**.
- producer(1236) **beats** pcrux(1328) head-to-head.
**Rule:** only an **n>=120 h2h win vs the pcrux 1328 anchor** (plus no 4P regression) justifies a submit.
A single field-WR number means nothing.

## What's DONE (committed, branch `vladkoch`)
| lever | result | verdict |
|---|---|---|
| BC-of-elite (scaled) | field 0.43; ladder ~silver | not gold |
| Search-distill BC (88k states, strong teacher) | val 0.76 but **0.013 vs producer** | compounding wall — DEAD |
| Comet leak fix (pcrux planner masks comets) | gated `CX_COMET`; field A/B +0.016 (~noise) | safe, marginal; shipped to team (Ivan built relpos-comet RF11) |
| My RL self-play (rl_league) | climbed 0.43->0.85 field; **peaked BELOW pcrux** (loses 0/48 to strong tier) | not a submit |
| Search + RL-value hybrid | search slow (40s/game), built on weak it81 | shelved |
| rlres_v1 (RL-residual, team) tuning | rlres ≈ pcrux (tied 0.517 n=60); DEV_MARGIN sweep marginal | tied, not a clear win |

**Transferable wins delivered to the team (the real value):**
- RL fix: **`ent_coef=0.01` for BC-warmstart** (0.05 inflates entropy → regress 0.43→0.26); KL-floor; bf16 NaN-grad guard.
- Comet leak diagnosis + `comet_planner.patch` (→ relpos-comet RF11).
- Trustworthy eval: `gate_pool.py` (diverse field) + `tournament.py` (RPS matrix).
- `sim.py` audit: faithful to engine quirks (#1047 combat top-2, comet black-hole); set `EP_LEN=498`.

## The GOLD path (what actually wins)
Consensus (forum + 4 analogous comp winners): **BC warm-start → self-play PPO, entity transformer,
terminal ±1 reward, fast env.** Heuristics cap ~1240; everyone >1400 is RL/RL+search. Two routes:
1. **az_pg5 PFSP self-play (THE current bet).** The team's loop, PPO+GAE+curriculum-PFSP league that
   **includes producer in the gradient** — fixes my rl_league's cap (it could only beat its weak league,
   not producer/pcrux). Verified runs clean from bc1500 (it0 producer-WR 0.39). If it climbs producer-WR
   past ~0.55 and beats pcrux n>=120 → first real gold-direction submit. **Throughput is the limiter**
   (python sim ~570 SPS); the 80-core box is the tool; longer term a vectorized/JAX env = 20-30x.
2. **policy + 1-ply search on a learned value** (the #1 bot's documented edge). Needs a strong value
   net first (az_pg5's value head) — do AFTER az_pg5 produces one worth searching on.
3. **Separate 4P policy** (+~120 ELO per forum) — our 4P is the biggest untapped leak; az_pg5 is 2P.

## NEXT STEPS (in order)
1. **Run az_pg5 attended on the box** from bc1500, league=penguin+producer, ent0.01, ~600 iters.
   Gate every ~30 min: field (`gate_pool`) + h2h vs pcrux (`h2h_verify`, n>=120). Save all ckpts.
2. If a ckpt **beats pcrux n>=120 (2P) with 4P not-regressed** → that's the SUBMIT candidate.
3. If az_pg5 plateaus below pcrux → graft **relpos-comet net** into az_pg5 (RELPOS_INTO_PG5.md, 5-step) —
   richer features (reach + comet) for a higher ceiling. (Bigger build; do if route 1 stalls.)
4. Parallel cheap CPU: keep the RPS tournament updated with new ckpts to pick the best-vs-field bot.

## SUBMISSION (when ready, I'll tell you exactly)
Current best deployable = **`submissions/pcrux_4pagg/`** (1328, the anchor). To submit it:
`tar -czf submission.tar.gz -C submissions/pcrux_4pagg .`  (the bot is `main.py` at the archive root).
I will **only** tell you to submit a NEW folder once it **beats pcrux n>=120 + holds 4P** — otherwise
pcrux_4pagg stays the medal bot. No premature submits (the n=40→0.675 vs n=120→0.442 trap proved why).

## Server utilization / cost
Box RTX3060/80-core/$0.187h; spent ~$0.9/$13.76. Watchdog auto-gases on idle; I gas it whenever no
job runs. Unattended detach (tmux/nohup) was flaky — run attended (held ssh) while local is on.
