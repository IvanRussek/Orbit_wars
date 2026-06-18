# Findings — BC-of-elite → RL (Orbit Wars, 2026-06-18)

The trusted metric throughout is the **real-engine gate**: standalone greedy net WR vs `producer_v2s`,
seat-balanced, n≥96 (`src/gate.py` → `results/experiments_*.csv`). Val-accuracy lies (the repo's prior
`bc_exp2i` had val-F1 0.787 → ladder 441). Gate ≥0.30 = the RL launchpad bar (`docs/GPU_SERVER_PLAN.md` §8).

## 1. The reframe (and why prior BC failed)
The repo's earlier BC verdict was "BC caps at silver." That was wrong *by construction*:
- it cloned the **producer** (a ~1240 bot) → 1240 ceiling by definition; or cloned ≥1500 replays with a
  **tiny net** (30-370k params), **no outcome weighting**, small corpus → 0.025 vs producer.
- vkhydras (same comp): proper BC of **elite** replays, 25M params, 28M states, outcome-weighted →
  top-10-20. So proper-scale BC-of-elite has a **gold-border ceiling**, not silver. We tested this.

## 2. What worked: BC-of-elite gates 0.31 → 0.44 vs producer
Recipe that escaped the 0.0-0.05 ceiling (`src/bc_elite.py` + `bc_elite2.py`):
1. **Clone the broad elite** (≥1550 ladder seats, ~290k states from scraped top-ladder replays) — NOT
   the producer, NOT a single teacher.
2. **Outcome × strength weighting** on the policy loss (`w_outcome(won) · w_score(elo)`).
3. **No-op rebalance** via tunable launch weight `wpos` (auto inverse-freq ≈8.5 over-fires → collapse;
   **wpos≈4** is the stable firing balance).
4. **No label smoothing** — it puts mass on the −1e9-masked pointer logits → exploding loss → collapse.
5. AZNet entity transformer, `MAX_P=40`, `enable_nested_tensor=False`, EMA + best-val checkpoint.

### Top gate results (5090, `results/experiments_vast.csv`)
| model | params | data | val_bal | WR vs producer |
|---|---|---|---|---|
| **F6_d256x6** | ~5M | ≥1550 290k | 0.666 | **0.436** |
| F0_d384x6 | ~9M | ≥1550 290k | 0.661 | 0.418 |
| F22_d256x6 | ~5M | ≥1550 290k | 0.666 | 0.391 |
| S0_d384x6 | ~9M | ≥1550 290k | 0.658 | 0.365 |
| bc_ws (warm-start) | ~3M | ≥1550 290k | 0.661 | 0.312 |

**Sweet spot = d256x6 / d384x6.** Bigger nets (d512-768) **overfit** on 290k states (gate 0.04-0.09)
— capacity needs more data. Local 3060 (smaller 72k data) topped at 0.31 (`experiments_local.csv`),
consistent: less data → lower ceiling.

## 3. What this means for the ladder (honest)
WR 0.44 vs producer = **weaker than the producer** (0.5 = parity). Maps to ~producer-class plateau
(~1150-1250) ≈ around our own silver anchors. **BC-alone is not a gold mover and barely a silver one.**
- **Independently confirmed by teammate (replikeit/autoresearch):** his BC composite 0.68 on a diverse
  8-bot pool → **ladder 632.7** (BELOW the ~1230 heuristic floor). His own conclusion: diverse-pool
  composite massively over-predicts the ladder; pure BC at ~300k states is not ladder-competitive;
  vkhydras hit top-20 at ~100× the data (28M states) — the gap is **scale**.
- Our `gate.py` uses a producer-only gate (faster, but our own docs warn it can anti-correlate with the
  ladder). Teammate's diverse-pool gate is methodologically better — worth adopting.

**⇒ BC's real value = the RL warm-start** (it clears the ≥0.30 launchpad bar), not a standalone submission.

## 4. What failed: RL self-play collapse
`rl_league.py` (PPO + GAE(λ=0.95, γ=0.997) + producer/own-ckpt league + KL-to-BC anchor) from the
bc_ws warm-start:
- **Climbed 0.31 → 0.39 vs producer (it2)** — real early lift, the warm-start launchpad worked.
- Then **collapsed to 0.0**: the KL-to-BC coefficient was set to **decay to 0** (`KL_DECAY`), so once the
  anchor faded, the policy drifted off the BC manifold (kl-to-teacher ballooned 0.05→0.8, entropy blew
  up) → degenerate → self-play orthogonality returned (it learns to beat its own lineage, not producer).
- Bugs found & fixed along the way: per-iter "revert on any skipped batch" stalled progress (now only
  revert if **net params** go NaN); ratio clamp tightened (-4,4); grad-clip 0.5.
- **Remaining fix (not yet applied): KL floor — never decay the BC anchor to 0.** Plus Lin Myat Ko's
  exact hypers (lr 3e-5, ent_coef 0.05, adaptive-entropy controller, watch `clip_frac` creep).

## 5. Infra hazards hit (so they're not repeated)
- **GPU CUDA-wedge after OOM.** `--gpudata` (data resident on GPU, to make BC GPU-bound under CPU
  contention from RL workers) + big nets + a leaked process → CUDA-OOM → driver-level context wedge
  (`torch.cuda.is_available()` False while nvidia-smi healthy). Not fixable in-container; needs an
  instance reboot (`/opt/instance-tools/bin/vastai reboot instance <id>`). Mitigation: cap net size in
  the GPU loop, don't run `--gpudata` with d>384, leave VRAM headroom.
- **Local OOM** from scrape (1.58M samples in RAM) + 3GB-pkl build + local train at once. Mitigation:
  local box only runs the SMALL safe npz loop; data-scaling builds go on the 283GB vast box.
- `pkill -f PATTERN` matches its own ssh shell → use `[.]` bracket trick.
- Big-pkl parallel build BrokenPipes; build with fewer workers / smaller chunks.

## 6. Where we're stronger than the pure-BC line (our edge to push)
1. **We already hold silver via search** — `hsearch`/`pcrux` ~1217 (producer base + 1-ply deep-rollout
   + value net). The forum says the #1 bot's edge IS "1-ply search on a learned value" — we already have
   the skeleton; teammate is only now building toward it.
2. **Richer BC features** — AZNet PF=20 already includes in-flight fleet awareness + capturability +
   orbital motion (the teammate's single biggest unlock was adding fleet/threat awareness: 0.42→0.58).
3. **Compute + a working RL loop** that already lifted 0.31→0.39 before the (now-understood) collapse.

## 7. Next levers (ranked for gold)
1. **Fix + scale RL self-play** (primary gold path): KL-floor, Lin Myat Ko hypers, adaptive-entropy,
   PFSP league with producer + hsearch + own-ckpts. Billy Bradley reached #4 on a single 3080 → 5090
   suffices. This is the only consensus route above the ~1240 heuristic ceiling.
2. **policy/value + 1-ply search on hsearch** (our lead, lower risk): BC policy as proposer + value head
   + cheap 1-ply rollout = exactly the #1 bot's documented edge, grafted onto an already-silver asset.
3. **Original edge: Gumbel/Sampled MuZero** (Danihelka 2022) — guaranteed policy improvement at 16-32
   sims within the 1s budget; principled vs greedy 1-ply, almost nobody in this comp does it.
4. **Data scale** (unblock big nets): build the 903k+ state set on vast (283GB) so d512-768 stop
   overfitting; longer term the vkhydras 28M-state scale is what makes BC ladder-real.
5. **Separate 4P policy** — forum reports ~120 Elo lives in a dedicated 4P head; our bleed is 4P.

## 8. Reading list (gold-oriented)
- Isaiah Pressman **Lux-2024 write-up** (literally the #1 of this comp) — github.com/IsaiahPressman/kaggle-lux-2024
- **Toad Brigade Lux-2021** — frozen-teacher KL, sample-without-replacement multi-launch (fixes the
  target-acc ~0.37 plateau the BC line hit).
- **Gumbel MuZero / Sampled MuZero** (Danihelka 2022, Hubert 2021) — our search edge.
- **R-NaD / DeepNash** (regularized self-play, Stratego) — for the 4P free-for-all.
- Lin Myat Ko's published PPO config + adaptive-entropy controller (Orbit Wars forum thread 697725).
