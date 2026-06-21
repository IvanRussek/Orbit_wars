# How to RL Orbit Wars (with strong search teachers)

Goal: take a strong BC policy and **keep improving it** with self-play PPO, warm-started and
anchored, sparring against **strong search bots** (`crux_v1`, `hsearch_v1`, `pcrux_v1`) instead
of a single weak producer. Two loops are available; pick by what's on the machine.

This guide merges two independent results that **agree**:
- the `replikeit/autoresearch` tech note (`rl_improvements_en.pdf`): naive self-play vs one
  producer **peaks then collapses** (gate saturates ~0.85, single-opponent overfit, entropy
  collapse) → six fixes (diverse league, PFSP self-snapshots, non-saturating gate, correct-temp,
  adaptive-entropy, KL anchor).
- this branch (`replikeit/sv/`): a producer-teacher / `SHAPE=0` RL run **degrades below BC**
  (wr2p 0.72 < 0.792); the strong paths are a **search teacher** (hsearch → 0.844) and **self-play
  from an already-strong base** (0.885); and the rollout win-rate is a **false signal** — judge by
  the deployed-greedy `strength.py` gate.

---

## 1. The strong teachers (now usable as opponents)

| Bot | What | Use as |
|---|---|---|
| `submissions/hsearch_v1/` | heavy value-guided search, deepens with no time limit | strongest teacher (slow) |
| `submissions/crux_v1/` | crux-family value search (~silver) | strong teacher (faster) |
| `submissions/pcrux_v1/` | peak ladder search (1257) | strong teacher / eval anchor |

Two ways to load them:

- **As the sparring/`OPP` bot in `replikeit/sv/selfplay.py`** (handled natively — loads
  `submissions/<OPP>/main.py` with its dir on `sys.path`): pass `OPP=hsearch_v1` (or `crux_v1`).
- **As a league bot for any `opponents/*.py` loader** (e.g. the PDF's ppo.py `--league-pool`):
  use the thin wrappers `opponents/hsearch_v1.py` / `opponents/crux_v1.py` added here.

**Make hsearch a deep (no-ladder-limit) teacher** via env (the wrapper defaults are moderate;
push them up for a near-oracle teacher):
```bash
HS_MAX_CRUX=500 HS_PER_TURN_CAP=2.5 HS_OVERAGE_FLOOR=0 HS_POL_M=12 HS_K_HORIZON=24
# HS_MAX_CRUX: 60=ladder bot, 150=moderate (wrapper default), 500=near-oracle (slow)
```
> ⚠️ `crux_v1` and `hsearch_v1` share internal module names (`producer_core`, `_cruxsim`,
> `orbit_lite`). Use **ONE** search bot per run (as the strong anchor). Don't put both in the
> same league worker — they'll clobber each other's imports.

---

## 2. Loop A — runnable now (`replikeit/sv/selfplay.py`)

Anchored self-play PPO (value-GAE baseline + KL-anchor to frozen BC). This is the loop committed
on this branch; it already lifts BC → +RL and beats the search anchor.

```bash
pip install torch numpy kaggle_environments scipy
# strong search teacher + KL anchor + moderate shaping (NOT SHAPE=0 — that degrades)
FEAT_V=3 OMP_NUM_THREADS=1 \
HS_MAX_CRUX=200 HS_PER_TURN_CAP=1.5 \
VF_C=0.5 KL_C=0.3 ENT_C=0 LR=5e-5 EP_LEN=150 \
LEAGUE_P=0.5 OPP=hsearch_v1 GAMMA=0.99 EPOCHS=4 BS=512 LAG_EVERY=4 \
SCALE=20 SHAPE=0.3 TURN_PEN=0 \
python -m replikeit.sv.selfplay <best_BC.pt> models/rl_hsearch 120 32 16
#                               init-ckpt           out-prefix   iters games workers
```
Knobs that matter (learned the hard way):
- `OPP=hsearch_v1|crux_v1` + `LEAGUE_P` = fraction of games vs the strong teacher (rest vs a
  lagged self-snapshot). A **strong** teacher is the lever; producer-from-BC degrades.
- `KL_C` 0.3–0.5 — the anchor that stops the policy drifting off the BC cliff. Don't drop it.
- `SHAPE` 0.15–0.5 (score-margin shaping). **`SHAPE=0` is too sparse → passive → worse than BC.**
- `TURN_PEN` small (e.g. 0.003) to reward winning fast instead of pumping score (optional).
- `ENT_C=0` here; the principled fix is the adaptive-entropy controller (Loop B).

**Gate it on deployed-greedy strength, not the rollout `WR_lag` line** (that drifts down while the
deployed policy climbs — confirmed both ways):
```bash
python -m replikeit.sv.strength models/rl_hsearch.pt --n 24    # wr2p vs known-Elo pool
python -m replikeit.sv.strength_mon                            # live curve -> logs/strength.tsv
```
`wr2p > 0.792` beats the BC base; `> 0.844` beats our best prior RL. (Absolute Elo over-extrapolates
because the pool is weak — rank by `wr2p`, use `sp_d384 = 0.917 ↔ ladder 1062` as the silver line.)

---

## 3. Loop B — the advanced loop (`replikeit/rl/ppo.py`, per the tech note)

The autoresearch ppo.py implements the six fixes that keep the curve climbing instead of peaking.
(Code lives on `replikeit/autoresearch`; if it isn't on your machine, ask its author or use Loop A.)
Recommended recipe from the note, **with a strong search bot as the sparring anchor**:
```bash
python -m replikeit.rl.ppo --init <best_BC.pt> \
  --league-pool "opponents/*.py"   # diverse league (now includes crux_v1.py / hsearch_v1.py) \
  --gate-k 7 --gate-every 10 \
  --snap-every 10 --max-snaps 6    # PFSP self-snapshots: play frozen former selves \
  --beta-kl 0.05 --temp 1.0 --ent-target 0.8 \
  --workers 20 --games 32 --prod-games 24 --iters 120 --ppo-bs 1024
```
The six fixes (why each): **F1 diverse league** (no single-opponent overfit), **F2 PFSP
self-snapshots** (a moving curriculum → monotone), **F3 comparable diverse gate** (de-saturates the
0.85 ceiling), **F4 correct-temperature** (same `T` at rollout *and* in the PPO ratio), **F5
adaptive-entropy** (holds `ent ≈ 0.8`, fights collapse), **F6 KL-to-BC anchor**.

---

## 4. The principle (both loops)

> The gap to the top is **not** a rollout-compute gap — a single sparring partner + a saturating
> gate burns any number of H100s and stalls at the BC ceiling. It's a **self-play–design** gap.

So, on the big machine:
1. Warm-start from the **best BC** (bigger BC is safe — 26M doesn't overfit our ~10M data).
2. Spar against a **strong, diverse** signal: a search teacher (`hsearch_v1`/`crux_v1`) **and/or**
   a diverse league **and** PFSP self-snapshots — not one weak bot.
3. **Anchor** to BC (`KL`) and **hold exploration** (adaptive entropy / don't let it collapse).
4. **Gate on deployed-greedy strength** (`strength.py`), extend `--iters` only while the gate sets
   new highs. The limiter is drift, not opponent coverage.
5. Save the **best** gated snapshot, never the last (the naive curve collapses late).

Checkpoints (BC base + strong bases) are in `bundle_rl.tar.gz` — ask Max for the link.
