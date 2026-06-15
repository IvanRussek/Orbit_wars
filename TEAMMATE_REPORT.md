# Orbit Wars — bot work & findings (for teammates)

Search/RL bots for the Kaggle Orbit Wars sim competition. This README orients you to **what works,
what's dead (don't redo it), and the open next direction.** Code only — models/data/replays are NOT
in git (they live on `beleriand:~/orbit-wars2/`, ~13GB: `recon/` replays, `models/` nets, `data/`).

## TL;DR — the strategic map (measured, 2026-06-15)

- **The whole top ladder plays a GREEDY POLICY, not in-game search.** Measured from `recon/intel/*`
  replays via per-turn `remainingOverageTime`: Jake (1810), the entire **strong_1500 cloud (3532 games)**,
  vickimar/tonyk/tufa/slawekbiel, AND the **producer itself** all spend ~10-17s on turn-1 init then **0
  overage the rest of the game** (greedy). **Only `bowwow` and `flg` search in-game** (spend overage
  during play). Kaggle budget = **1s/turn + 60s overage pool**.
- **We are the bowwow/flg search family** (crux = producer-base + deep-rollout search on contested turns).
  bowwow proves this reaches near-gold, so our realistic ceiling is **gold-border**, NOT Jake.
- **The producer is a STRONG base (~1500-class greedy); it anchors us UP.** Hand-built un-anchored
  policies are far worse: native surgical-strike policy ALONE vs producer = **0.000**, Hungarian
  assignment = 0.62. You cannot beat the producer as a base by hand.
- **crux ceiling vs producer at REAL env.run timing:** `pcrux_v1` (deployed, conservative ½-budget) =
  **0.60**; `cruxpp`/crux++ (full budget) = **0.70** (within noise — search family caps ~0.60-0.70).
  Uncapped heavy search hits 0.917 but needs ~62s > the 60s pool → not deployable. **90% vs producer is
  out of reach within budget via search.**

## What's DEAD (measured — do not repeat)

- **Cheap rollout** (to afford more search): `frozen` (no launches) = 0.04, `fast` (greedy launcher) =
  0.125, `clone` (BC producer-clone net as rollout policy) = 0.125. ALL collapse — the rollout
  **compounds** off the real trajectory → garbage value → search deviates to BAD plans. **Accurate
  rollout requires the real producer.** (`ROLLOUT_MODE` in `crux_search.py` has all three modes.)
- **Producer speed-up:** `run_turn` = 16-21ms torch **combinatorial planner** (not a net). Threads don't
  help (1/2/4/8 all ~21ms); cheapest config only -18%. ~16ms intrinsic floor. The whole rollout cost is
  this call (×36/rollout). bowwow must have a fast+accurate evaluator we don't.
- **RL standalone (separate line, `az_*.py`):** cloning the producer is dead 5 ways — BC/DAgger (fleet-
  blind + fleet-aware + capturability-aware) all ~0.0-0.025 vs producer; the clone loses even to penguin
  (0.10). Per-state imitation (0.78 acc) is a **mirage** — compounding + mirror-cap. League PPO-on-win
  (`az_pg3.py`, rich obs + warm-start + teacher-anchored pool) showed no climb in 15 iters. The residual
  (`az_residual.py`) = 0.58 vs producer but needs the producer at inference (not standalone), caps silver.

## The OPEN next direction — value net (evaluate plans WITHOUT rollout)

Every cheap-rollout failure traces to **compounding in the rollout**. The principled fix: **remove the
rollout.** Evaluate a candidate plan by `value_net(state_after_one_step)` instead of a deep rollout →
~0.5ms vs 700ms (≈1400×), and **no trajectory to drift**. This is bowwow's likely approach.
- Status: a **concept probe** (`vnet_probe.py`) tests whether a 1-step value can RANK candidate plans
  like the deep rollout (argmax-agreement + Spearman). If yes → train a stronger value net; if the global
  36-feature value can't distinguish plans, switch to **per-planet features**.
- **Data:** use the Kaggle replays we already have (`recon/intel/`, 3532+ strong-play games) to train a
  calibrated win-prob value net — better than producer self-play. (Note: BC of Jake's *policy* is dead
  (727 / 0.021); but his *value* is a fresh, easier target.)

## Deployable bots (best first)

- `submissions/pcrux_v1/` — ladder anchor ~1257 (silver). crux: producer base + deep-rollout on contested
  turns, bulletproof timing guard. Conservative (uses ½ the overage pool).
- `submissions/cruxpp/` — crux++ : same engine, full-budget config (NKEYS 6, MAX_CRUX 14, FLOOR 8). 0.70
  vs producer at real timing.
- `submissions/producer_v2s/` — the strong heuristic base (also a standalone ~1500-class greedy bot).
- `submissions/{hsearch_v1, crux_v1, rlres_v1, boe_v1, penguin_v1}/` — other lineage bots.

## Key tools (run on beleriand where models/replays live)

- `crux_search.py` — the search engine (`crux_decide`). Tunables: `CRUX_LO/HI`, `CRUX_MARGIN`, `MAX_CRUX`,
  `K_HORIZON`, `NKEYS`, `ROLLOUT_MODE` (producer|clone|fast|frozen), candidate KEYS (incl. `native`/`assign`).
- `crux_gate.py` — gate crux_search vs producer (uncapped, sim timing — OVERESTIMATES).
- `gate_subs.py` — **submission-vs-submission via env.run (REAL Kaggle timing)** — the honest gate.
- `crux_sweep.py` — sweep configs reporting **WR + sec/game**.
- `profile_crux.py` — where the rollout ms go. `native_gate.py` — native policy alone vs producer.
- `vnet_probe.py` — value-net concept probe (the open next step).
- RL line: `az_train{,2,3}.py` (featurizers/nets), `az_actor{,2,3}.py`, `az_dagger{,2,3}.py`, `az_pg3.py`.

**Methodology law:** sim/`cv_tournament` gates OVERESTIMATE (perfect-opponent-model artifact). Validate
only on `gate_subs.py` (real env.run) or the live ladder. Never go/no-go on a sim/AUC number.
