# Team handoff — fixes + warm-starts for the RL line (2026-06-18)

For whoever runs the self-play RL (the working 70%-vs-public line). These are lineage-agnostic
unless noted. Goal: don't re-hit the traps we already found; reuse the warm-starts.

## 1. Self-play collapse fix (CRITICAL for RL)
Our league-PPO climbed 0.31→0.39 vs producer then **collapsed to 0.0** — cause: the KL-to-BC anchor
was set to **decay to 0** (`KL_DECAY`), so once it faded the policy drifted off-manifold → degenerate.
**Fix: KL FLOOR — never decay the BC anchor below ~0.03.** `rl_league.py`:
`kl_c = max(kl_floor, kl_c0 * kl_decay**it)`. Also use a FROZEN teacher (BC net) for the KL, not the
moving policy. (Toad-Brigade frozen-teacher trick.)

## 2. Proven PPO hypers on THIS game (Lin Myat Ko, forum 697725)
`clip 0.2, gae_lambda 0.95, gamma 0.99, lr 3e-5 (warmup+cosine), num_envs 512, ppo_epochs 1`.
Reward = terminal ±1 (margin-shaping only as an annealed early aid). Curriculum: short games
(150 turns) → extend; dense score-diff shaping → anneal to sparse.

**⚠ ent_coef CORRECTION (measured 2026-06-18): Lin Myat Ko's `ent_coef=0.05` is for FROM-SCRATCH
RL — it is WRONG for a BC warm-start.** At 0.05 the entropy bonus (0.05×2.0≈0.10) dwarfs the KL
anchor (≈0.018) → entropy inflates 1.0→2.0 over ~12 iters → policy drifts off the BC manifold into a
narrow specialist → field-WR REGRESSED 0.43→**0.26**. With **`ent_coef=0.01, kl_floor=0.05,
kl_c=0.15`** entropy stays controlled (0.92-1.06), kl tiny (0.025) over 16 iters — no drift. Use the
LOW ent_coef when warm-starting from BC; raise only if the policy is over-anchored (kl stuck near 0).

## 3. The metric you must use (or you optimize a lie)
Local **WR vs producer-mirror ANTI-correlates with the ladder (Spearman ~ -1)**. Gate vs a DIVERSE
field. Tools: `vladkoch_research/src/gate_pool.py` (gates a .pt vs 8 scraped bots; az_actor3 lineage)
or `field_gate.py` (gates submission dirs, reads CX_*). Require no-regression vs an anchor too.

## 4. sim.py is FAITHFUL to the engine's quirks — RL trains on real physics (good)
Audited vs kaggle-environments #1047: combat uses **top-2 forces only** (L202-217) = replicates the
multi-attacker erasure; comet expiry **drops the arriving fleet** (L193) = replicates the black-hole.
**One thing to fix:** real game ends at **step 498**, not 500 — set `EP_LEN=498` so terminal
states match the ladder exactly.

## 5. #1047 engine bugs to exploit
4P multi-attacker erasure (only top-2 deal damage → can't gang a defender; conserve in 4p);
geometric tunneling (a shield only blocks if it has a LOWER list-index than the target); never aim
at a comet expiring on arrival (black-hole eats your fleet); coords stored `[Y,X]` exposed as (x,y)
(match the engine's trig — `robust_aim` already does).

## 6. Infra fix: bf16 BC silently froze on real GPU
One bf16 NaN blowup → grad-clip propagated NaN into params → every later batch NaN-skipped → bal
stuck 0.011. Fix = skip the step when grad-norm is non-finite (`bc_elite2`). az_train trains fp32 (safe).

## 7. Warm-starts available (NOTE: az_train3 lineage, PF=20, MAX_P=40)
- `models_local/L24_d256x4_bc1500.pt` — best field-gated local BC (**field-composite 0.432**).
- `models_local/L7_d256x6_bc1500.pt` (0.396), `AB_base_d256x6.pt` (bf16-fixed, val-bal 0.568).
- bc_ws / S0_d384 (the older 0.31/0.36 warm-starts) were **lost with the dead vast box** (gitignored).
  Re-derivable: `bc_elite2.py train` on a ≥1550 elite npz, wpos 4, no label-smoothing, EMA.
- **Caveat:** these load via `az_actor3`/`az_train3` (PF=20). If your RL uses the `az_train` lineage
  (PF=10) or your own featurizer, retrain a warm-start with your featurizer — the FIXES above matter
  more than the specific weights.

## 8. What we proved is a DEAD END (don't burn the window)
Search-distill BC at scale: val-bal 0.76 but **0.013 vs producer** (compounding wall). Comet features
don't rescue it (0.006 ≈ 0.013). BC-alone is post-lock. The path is RL self-play (yours) + the
heuristic medal pair (pcrux). Comet fix for pcrux is in `COMET_FIX_SPEC.md` / `submissions/pcrux_comet/`.
**Comet planner-patch now SETTLED (don't re-run it):** decisive A/B pcrux_comet vs pcrux_4pagg =
2P n=100 **0.510** (coin flip), 4P n=60 0.367 — safe/no-regression but NOT a win. The comet value was
the diagnosis -> Ivan's relpos-comet RF11 (richer features), not the planner patch. **pcrux_4pagg stays
the conservative medal bot.**

## 9. Vast.ai usage rules (Dmitrii's key; we share the box)
- **Right box:** RTX 3060 / 80-core / 94GB, ~$0.187/h, **cuda-12.4 image (driver >=550 open-ended)**.
  Do NOT take a cuda-13 image — driver 595 fell outside REQUIRE_CUDA bands -> `cuInit 999` wedge
  (NVIDIA_VISIBLE_DEVICES=void). az_pg5/RL is CPU-sim-bound -> high-core matters more than big GPU.
- **Never idle:** local watchdog `orchestration/vast_autostop.sh <inst> <port> <host>` gases the box
  after ~12 min idle. Re-launch it each time the box (re)starts. Gas manually whenever no job runs.
- **Key safety:** VAST_KEY lives in `vladkoch_research/.env` (GITIGNORED) — never echo/commit it.
- **Detach caveat:** az_pg5 would NOT survive nohup/tmux/setsid on the box (dies pre-config-write,
  multiprocessing quirk). **Run RL attended** (held-ssh foreground as a local-bg task) OR on Dmitrii's
  10 machines where Ivan's setup detaches. Spend so far this push: ~$2.68 / $13.76 (left $11.08).

## 10. File index (branch `vladkoch`)
- Eval (the honest metric): `src/gate_pool.py` (field WR), `src/tournament.py` (RPS matrix), `field_gate.py`.
- RL: `src/rl_league.py` (my loop+fixes), team `az_pg5.py` (THE loop, PFSP+producer-in-league).
- Search: `src/search_actor.py` (1-ply value search, the #1-bot edge; needs a strong value net first).
- Comet: `COMET_FIX_SPEC.md`, `comet_planner.patch`, `submissions/pcrux_comet/` (gated CX_COMET).
- Reports: `TEAMMATE_REPORT.md` (all levers+numbers+attributions), `STATUS_AND_GOLD_PATH.md` (gold path),
  `results/session_2026-06-18b.md` (raw run log). Peak RL net: `models_local/rl_peak/rl_v2_it81.pt`.
- Submit (conservative): `tar -czf submission.tar.gz -C submissions/pcrux_4pagg .`
