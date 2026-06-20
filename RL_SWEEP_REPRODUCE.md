# RL sweep — reproduce with bigger hardware

Entity-transformer **BC → anchored self-play PPO**, plus a **submission-free objective
strength metric** and a **16-experiment diverse RL matrix**. Built on the `replikeit/sv`
lineage (single-head pointer BCPolicy, FEAT_V=3). This branch is the runnable pipeline +
everything I learned in one session; the bottleneck was GPUs (1 free box) — **with more
hardware the 16-job matrix runs in parallel and ranks itself.**

## What's here

| Path | What |
|---|---|
| `replikeit/sv/selfplay.py` | anchored self-play PPO (value-GAE, KL-anchor to frozen BC). **NEW env knobs `SHAPE`, `TURN_PEN`** |
| `replikeit/sv/train.py` | BC trainer. **NEW: per-epoch train/val tgt-loss + `GAP` (overfit diagnostic)** |
| `replikeit/sv/strength.py` | **objective strength in ladder-Elo units** — greedy WR vs the 8 known-Elo pool anchors, no submissions |
| `replikeit/sv/strength_mon.py` | monitor: benches live experiments → `logs/strength.tsv` wr2p curve (the "RL didn't worsen the bot" guard) |
| `rl_sched.py` | **single-GPU-box scheduler** — dispatches the 16-exp matrix onto free GPUs |
| `rl_variant.sh` | launch one RL variant by hand |
| `dssp/` | **DataSphere fan-out** — `gen_rl16.py` (16 cfgs) + `run_ds_sp.py` (job wrapper) + `launch_cpu.sh` |

## Findings that change how you run RL (read first)

1. **Judge by deployed-greedy strength, NOT rollout `WR_lag`.** At temp=1.0 the rollout
   winrate drifts *down* (0.2-0.4) while the deployed greedy policy is *healthy* (0.88). A
   pure-self-play run that "looked collapsed" benched 0.885 ≈ the 1062-ladder bot. Use
   `strength.py`. (A teammate on the `vladkoch`/az lineage found the identical thing.)
2. **The pool is too weak → absolute Elo over-extrapolates ~+450** (our nets beat the
   1000-1240 pool 0.75-1.0 → saturated). Use **`wr2p` for ranking** (clean ordering) and
   `sp_d384=0.917 ↔ ladder 1062` as the live reference line. `n≥40` games/opp for decisions
   (`n=12` swings ±0.04; matches the teammate's "n=40 lies").
3. **`composite ≠ 2p-strength`.** Our best-composite net (0.8885) is only `wr2p 0.844` in 2p —
   below a self-play net (0.885). composite = 0.5·wr2p + 0.5·place4p chases 4p placement.
   Rank by the metric that matches the ladder you care about.
4. **Reward: `SHAPE=0` (terminal-only) DEGRADES** below the BC base (0.72-0.75 < 0.792) — too
   sparse → passive policy. The sqrt-margin shaping helps; sweep `SHAPE ∈ {0.15,0.3,0.5}` +
   `TURN_PEN` (win-fast) to find the optimum. Don't guess.
5. **Proven-strong paths** (rank these first if GPU-limited): **hsearch teacher** (`OPP=hsearch_v1`,
   wr2p 0.844) and **self-play from an already-strong base** (0.885). Producer-teacher-from-BC
   is weak. The gold path = BC → self-play warm-started, anchored, vs a strong teacher.
6. **Scale: a 26M BC (d512) does NOT overfit on ~10M states** — val tgt-loss keeps dropping,
   train/val GAP stays ≤0 through 12 epochs. Not capacity-bound. Bigger BC is safe to push.

## Reproduce

**0. Get the BC base + opponents bundle** (code is here; checkpoints are not — too big for git):
`bundle_rl.tar.gz` (157M: code + `bc_b4_d384_nopb.pt` base + `kuni05_producer_1240` + `hsearch_v1`
+ strong continue-from bases). Ask Max for the HF/scp link, extract at repo root.

**A. Single GPU box** (what I ran — edit `ELIGIBLE` GPUs in `rl_sched.py`):
```bash
pip install torch numpy kaggle_environments scipy
python rl_sched.py            # dispatches the 16-exp matrix onto free GPUs
python -m replikeit.sv.strength_mon   # ranks live exps -> logs/strength.tsv
# read winners: sort logs/strength.tsv by wr2p; >0.792 beats BC, >0.844 beats our best RL
```

**B. DataSphere fan-out** (16 instances in parallel — what bigger hardware unlocks):
```bash
cd dssp
python gen_rl16.py            # writes cfg_rl16_*.yaml (c1.8 CPU; selfplay is rollout-bound, GPU barely helps)
bash launch_cpu.sh           # async-launches all 16; needs ~/.yc_token + a working DataSphere quota
# collect: datasphere project job download-files --id <JID>  -> final_net.pt
# rank: python -m replikeit.sv.strength final_net.pt --n 24
```
> NOTE: selfplay is **rollout-bound** (env.run games dominate; GPU updates are tiny for d384).
> CPU `c1.8` ≈ V100 here and provisions far more reliably. Use GPU only for big-d BC training.

**The matrix** (`rl_sched.py` QUEUE / `dssp/gen_rl16.py`): reward-shaping `{0,0.15,0.3,0.5}` ×
turn-penalty, teacher `{producer, hsearch, pure-self-play}`, KL-anchor `{0.2,0.3,0.5,0.7}`,
league-fraction `{0,0.3,0.5,0.7}`, and **continue-from-strong** (self-play off our best nets).

## Strength metric in 1 line
`python -m replikeit.sv.strength <ckpt.pt> --n 24` → per-opponent WR + `wr2p_pool` + an Elo
estimate. Validated against the one real ladder point we have (sp_d384_it40 = 1062).
