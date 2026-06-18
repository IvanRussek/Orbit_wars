# BC→PPO RL findings (replikeit/rl/ppo.py)

Goal: break the BC clone-ceiling (ladder 632) — refine the strong BC with
self-play PPO until it dominates the producer (user's submit bar = 0.95 WR).

## Infra
- Env = `sim.py` (bit-validated standalone step, **156k steps/s** — faster than
  the forum's JAX numbers). No comet spawns in rollout (seed-hidden anyway).
- Actor-critic = BCPolicy + value head (loads BC via strict=False).
- Action = per-source categorical over [P targets + NOOP]; ship fraction
  deterministic from the BC frac head + defensive reserve. **Per-source PPO**
  (each source its own ratio) — fixed the joint-ratio explosion (clipf 0.71→0.35).
- Reward = `sign(dscore)·sqrt(|dscore|)` terminal (top-1 intel; truncation-safe).
- Gate = argmax policy vs producer_v2s on the REAL env (full games).

## Results / lessons
1. **Pure self-play is orthogonal** (W1), even from a strong BC warm-start:
   gate **0.57 → 0.14** in 6 iters. Learns to beat itself, drifts off producer.
   (The warm-start does NOT immunize against this — contra my initial hope.)
2. **Truncation bug:** training on short (200/250-step) games rewards early
   margin; `vsP=1.0` (always "wins" the truncated rollout) gives no signal toward
   full-game wins. kuni05-league at 200 steps: gate 0.6→0.3. Fix = full 500 games.
3. **Producer in rollout is too slow** (torch, deep search → GPU 3%, ~1 iter/10min).
   Fix = the fast pure-python **kuni05_producer (1240)** as the league opponent;
   gate stays vs producer_v2s.
4. **Stabilizers added:** full 500-step games + kuni05 league + **KL-to-BC anchor**
   (Toad Brigade) + low lr (2e-5). This is the make-or-break run (`ppo_kl`).

## VERDICT (4 configs tested)
| config | gate vs producer | mechanism |
|---|---|---|
| pure self-play | 0.57 → 0.14 (collapse) | W1 orthogonality |
| kuni-league (inert bug) | 0.6 → 0.5 (flat) | opponent crashed (1-arg) → no gradient |
| kuni-league (fixed) | 0.65 → 0.55 (flat) | kuni too weak; BC already ~ handles it |
| PFSP self-snapshots | 0.65 → 0.45 (decline), vsP 0.5→0.94 | snapshots = self-lineage → orthogonal again |

**Robust finding:** self-play RL (any league of self-lineage + kuni) drifts AWAY
from beating producer_v2s — the team's W1, reproduced 4 ways. The KL-to-BC anchor
(β=0.5) stabilises (no NaN/collapse) but can't hold the producer WR vs the drift.
To beat producer_v2s specifically you need IT in the rollout league (torch-slow:
GPU 3%) + ~100M steps (mine: ~1M) + a comet-accurate sim (mine skips spawns).
That is a multi-day, teammates'-RL-lane effort — now ENABLED by: a strong BC
warm-start (clears the §8 launchpad), a fast sim env, and a stable PPO harness.

## Decision rule
- Gate climbs toward 0.95 vs producer → submit candidate (with team go-ahead).
- Gate won't hold → BC (0.5 vs producer, ladder 632) stays the deliverable + the
  warm-start for teammates' RL (clears the §8 launchpad bar 0.30).

## Gotchas (for re-runs)
- `conda run` BUFFERS child stdout → log empty until exit. Use the env python
  directly with `-u` for live logs: `…/envs/ml_env/bin/python -u -m replikeit.rl.ppo`.
- `pkill -f` matching the shell's own cmdline kills the session (exit 144); use
  TaskStop or kill-by-PID.
