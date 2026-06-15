# Orbit Wars — working dir

Kaggle Featured Simulation comp ($50k, deadline 2026-06-23). Goal: **medal**.
Bot ladder (ELO). Submit `main.py` with `agent(obs)->[[from_planet_id, angle, ships],...]`.

## Layout
- `data/` — competition files (README.md = full rules, agents.md, main.py starter).
- `.venv/` — kaggle-environments 1.30.1 (exact engine). Engine source:
  `.venv/lib/python3.14/site-packages/kaggle_environments/envs/orbit_wars/orbit_wars.py`.
- `recon/` — analysis: `ENGINE_ANALYSIS.md` (verified mechanics), `PUBLIC_META.md`
  (public-agent teardown + CV findings), leaderboard CSV.
- `notebooks/` — pulled public kernels; `opponents/` — extracted as runnable agents.
- `harness.py` — local self-play CV. `duel(A,B,n,players)` seat-balanced.
- `submissions/` — `baseline_safar1_main.py` (validated strongest public core),
  `hybrid_v2/` (FALSIFIED — kept for record).

## CV protocol (IMPORTANT — see memory [[feedback_4p_freeforall_misleads]])
- 2p: `duel()` with seat-swap, ≥30 games.
- 4p: balanced 2×A vs 2×B, rotate seat arrangements, ≥40 games. NEVER trust
  free-for-all-with-weak-bot or small-N signals — they reversed once already.

## Strength picture (CV-validated, balanced)
safar1 ≥ shuming (2p 0.57 / 4p 0.50) ; safar1 > marwan (2p 0.625 / 4p 0.675) ;
safar1 >> starter >> random. **Baseline = safar1.** Tuning knobs = low ceiling.

## Plan
Path B (deterministic-sim search to out-pick safar1's target selection) + targeted
weakness fixes, CV-gated vs safar1 baseline before any submit. Medal lines (will
creep up): gold≈1499, silver≈1109, bronze≈1060.

## Run
`.venv/bin/python harness.py -n 16`  (smoke)
