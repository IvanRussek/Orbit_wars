# vladkoch_research — BC-of-elite → RL self-play (Orbit Wars)

My research line for the Orbit Wars gold push (lock 2026-06-23). Self-contained: scripts, the
overnight orchestration, the experiment tables, and the findings/strategy docs.

The team's medal floor is already **silver** (`hsearch_v1` / `pcrux_g4`, ladder ~1208-1217 — search
bots, in repo root `submissions/`). This folder is the **swing for gold**: a proper-scale
behavior-cloned policy that warm-starts league self-play RL.

## Layout
```
vladkoch_research/
  README.md            <- this file
  docs/
    FINDINGS.md        <- the narrative: what worked, what failed, the numbers, next levers
    GPU_SERVER_PLAN.md <- full turnkey BC-at-scale -> PFSP-PPO recipe + hypotheses (for V100/5090)
  src/
    bc_elite.py        <- scrape-pkl -> outcome-weighted AZNet npz (parallel build) + scaled BC train
    bc_elite2.py       <- SOTA BC trainer: bf16, AdamW(b2=.95), warmup+cosine, EMA, ckpts, --gpudata
    rl_league.py       <- league PPO + GAE(lambda) + producer/own-ckpt league + KL-to-BC anchor
    gate.py            <- real-engine §8 gate vs producer -> results/experiments*.csv (the trusted metric)
  orchestration/       <- nohup loops (portable: derive repo root from script location)
    bc_forever.sh        perpetual GPU BC-scaling search (5090)
    rl_forever.sh        RL self-play with auto-restart from latest clean snapshot
    gate_watch.sh        periodically gate newest RL ckpt -> results table
    bc_forever_local.sh  perpetual LOCAL (3060) BC search, small safe data (no OOM)
    bc_scale.sh / vast_run.sh / rl_overnight.sh   earlier sweep variants
  results/
    experiments_vast.csv   5090 BC + RL gate rows (the main table)
    experiments_local.csv  3060 BC rows
  reference/             <- inputs (not my code)
    orbit-wars/            competition game spec (README, agents.md, starter main.py)
    top_lb_others/         scraped top-LB competitor write-ups + comment threads
  CLAUDE.md              <- project coding guidelines (moved from repo root for a clean tree;
                            note: no longer auto-loaded as root project-instructions)
```

## Depends on (repo root, shared infra — modified by me)
- `az_train3.py` — **AZNet** entity transformer (PF=20 planet features incl. real-intercept
  capturability + orbital motion). My changes: `MAX_P` 32→40 (big-map passivity leak),
  `enable_nested_tensor=False` (bf16+padding NaN bug), `dropout`/`ff_mult` knobs.
- `scrape_episodes.py` — ladder-climbing replay scraper. My changes: fresh seed subs + per-sample
  `won`/`eid` tagging (enables outcome-weighting).
- `orbital.py` (`robust_aim`), `sim.py` (fast engine), `az_actor3.py` (gate game runner) — unchanged.

The moved `src/*.py` add repo-root to `sys.path`, so they import these from the repo root.

## How to run (compute box, repo root layout)
```bash
# BC scaling search (GPU)
nohup bash vladkoch_research/orchestration/bc_forever.sh > results/bc_forever.log 2>&1 &
# RL self-play from a BC warm-start (CPU cores) + strength logger
nohup bash vladkoch_research/orchestration/rl_forever.sh models/bc_ws.pt > results/rl1.log 2>&1 &
nohup bash vladkoch_research/orchestration/gate_watch.sh models/rl1 results/rl1.log > results/gw.log 2>&1 &
```
Data (`scrape_data/*.pkl|*.npz`), models (`models/`, `models_local/`) and logs are gitignored.

## One-line status (2026-06-18)
BC-of-elite **works** (best `F6_d256x6` = **0.436 vs producer**), but BC-alone ≈ producer-class
(~silver) and standalone BC is **not** ladder-competitive at our data scale — confirmed by teammate
(svbc 0.68 local → ladder 632). The gold path is **RL self-play on top of the BC warm-start**; our
RL climbed 0.31→0.39 then collapsed (KL anchor decayed to 0). See `docs/FINDINGS.md`.
