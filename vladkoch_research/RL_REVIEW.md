# Review — `replikeit/autoresearch` self-play RL ("six fixes") (2026-06-21)

Reviewer pass on Dmitrii's report (`rl_improvements_en.pdf`) **and** the actual code on
`origin/replikeit/autoresearch` (`replikeit/rl/{ppo,parallel,test_parallel}.py`). Goal: verify the
claims, challenge them, and say exactly what to fix so the correct version lives in our branch.

## TL;DR verdict

**Adopt it.** The diagnosis is correct, the six fixes are real and correctly implemented, the core
PPO math is sound, and the loop is the right shape. It is **merged into `vladkoch`** (clean, additive —
their RL lives in `replikeit/rl/`, ours in root `az_pg5*.py`; zero file collision, only `.gitignore`
needed union resolution).

Two honest caveats the team should hold:
1. The **+43 ladder gain (BC 1185 → RL 1227.8, past pcrux 1222) is from the _naive_ run** (report
   Table 1). The six-fix loop's ladder number is **not yet measured** — the fixes are sound *in theory
   and in diagnosis*, but "NEW BREAKTHROUGH" is still **pending live validation**. Run it and gate it.
2. **The whole loop is 2p-only.** It will sharpen 1v1 and, by the same mechanism Dmitrii's own
   cross-play matrix shows (the biggest sub `s2` is 1v1-king but **1v3-worst**), it can *worsen* 4p.
   Our ladder weakness is 4p. See "Biggest gap" below.

## The diagnosis is right (and matches our independent findings)

- **Producer gate saturates ~0.85** (deterministic opp + structurally-unwinnable seeds): correct, and
  it's why we already gate on the **diverse pool + n≥120 pcrux h2h Wilson-LCB**, not a single opponent.
- **Single sparring opp → overfit / cycling**: correct, classic self-play pathology.
- **Entropy collapse drives KL-to-BC drift**: correct; a *fixed* entropy bonus is a constant push, not a
  controller. This is exactly the failure our own az_pg5 relpos RL hit (capped ~0.36 vs pcrux, drifts).

## The six fixes — verified against the code

| # | Fix | In code | Verdict |
|---|-----|---------|---------|
| F1 | Diverse league sampled per game | `--league-pool`, `random.choices(league, weights=w, k=...)` | ✅ correct |
| F2 | PFSP self-snapshots | `--snap-every`, `snap_paths`, lazy `.pt` load in workers (`_opp_for`) | ✅ works (see caveat 3 below) |
| F3 | Comparable diverse gate | `--gate-k`, `sorted(random.Random(0).sample(pool, k))` — fixed seed → same subset every gate | ✅ correct, the right call |
| F4 | Correct-temperature exploration | `sample_turn` divides logits by `temp` **and** `ppo_update` uses `log_softmax(logits/temp)` | ✅ **correct — the subtle one most people get wrong; they got it right** |
| F5 | Adaptive-entropy controller | `ent_coef = clip(ent_coef·exp(0.7·(H_target − Ĥ)), 1e-4, 0.2)` | ✅ matches the report formula |
| F6 | KL-to-BC anchor | frozen `teacher`, `kl = (π·(logπ − logπ_BC)).sum`, masked | ✅ correct |

Core PPO is also right: **per-source** clipped ratios (each owned planet is its own PPO sample → bounded
ratios), masked surrogate, value MSE, GAE, bf16 autocast with fp32 loss math. `test_parallel.py` proves
serial==parallel under argmax (real determinism check) — good engineering.

## Things to put under doubt (the skeptical pass Dmitrii asked for)

1. **Dense shaping is dead code.** `rollout_*` compute and store per-step margin deltas in `tj["sd"]`,
   and `--shape-w` is plumbed everywhere — but the reward assembly is `rews=[0]*T; rews[-1]=terminal`.
   `sd`/`shape_w` are **never added to the reward**. The docstring claims "small dense ... shaping that
   anneals out" — it does not happen. *Not necessarily wrong* (pure terminal-margin reward is clean and
   is what the +43 run used), but the docstring misleads and `--shape-w` is a no-op. Fix: remove it, or
   wire `rews[t] += shape_w * sd[t]` with an anneal. **Don't change silently — it alters the reward the
   ladder run was validated on.**
2. **`vs_agent` rollout never rotates seats** — learner is always `le = 1-opp_seat = 0`. Self-play
   collects both seats (good) and the gate rotates (`seat=g%2`), but league play trains seat-0 only.
   Features are seat-relative so the bias is mild; still, rotate it (cheap, removes a confound). This is
   adjacent to Dmitrii's "normalize opponent seats" point.
3. **"PFSP" is FSP + flat 2× upweight, not _prioritized_.** True PFSP weights opponents by how hard they
   are to beat (win-rate-based). `rollout_vs_agent` already returns `wins_per_game` — but it is **unused**
   for reweighting. Snapshots get a flat `2.0`. Functionally fine; either implement priority weighting
   (use the returned win-rates) or soften the "PFSP" claim to "snapshot league."
4. **KL & entropy are measured on the temp-scaled distribution vs the _untempered_ teacher.** Only
   matters if `temp≠1`; the recommended recipe is `temp 1.0`, so it's moot in practice — but if anyone
   sweeps `temp`, the KL anchor and the H_target controller drift. Note it.
5. **Internal gate is tiny and noisy.** `--gate-k 7 × --gate-n-per 2 = 14 games`. Fine as a cheap
   save-best signal, but **selection on 14 games is mostly noise** — never trust it as the result. The
   real number must be the external **n≥120 pcrux h2h (2p AND 4p), Wilson-LCB** we already use.
6. **`gamma=0.997` (and `lam=0.95`) are hardcoded** in `compute_gae`, not CLI-exposed. With ~260 steps,
   `γ^260 ≈ 0.46` — the terminal reward is already half-discounted at game start. Expose it; it's a lever.
7. **Truncation is treated as terminal** (`rews[-1]=terminal_reward(margin)`, GAE bootstraps 0). Defensible
   design (margin-at-cap ≈ outcome), and the value head learns it — but it conflates "ran out of clock
   while ahead" with "won." Acceptable; just know it's a modeling choice, not ground truth.

## Biggest gap: the loop is 2p-only → it won't fix our 4p weakness

`rollout_selfplay`, `rollout_vs_agent`, `gate_vs_producer` all hardcode `2` players. There is **no 4p
(FFA) rollout and no 4p gate** anywhere. Consequences:
- It optimizes a 1v1 objective. Dmitrii's cross-play matrix is the warning: `s2` (our biggest/top sub)
  is **1v1 #1 but 1v3 #4 (worst)**; `s3` is the all-rounder. A 2p-only RL pushes a policy *toward the
  s2 corner* — strong 1v1, fragile FFA.
- Our measured edge of full-50M over the old d384 bot is **concentrated in 4p** (0.533 vs 0.475). 2p-only
  RL puts that exact advantage at risk.
- **Proposal:** add 4p self-play rollouts (mixed-seat, placement reward like our `gate_pcrux.py`) and a
  4p arm to the gate, even at lower weight. At minimum, **gate on 4p** so save-best can't ship a 4p
  regression. This is the single highest-value change to the loop.

## Integration blocker for OUR best bot (featurizer/model mismatch)

The RL loop imports `replikeit.sv.features.featurize` + `replikeit.sv.model.BCPolicy`. On the
autoresearch branch those are the **DP20 / `SVBC_FEAT_EXTRA`** featurizer (DP=17/20, DG=11) and a
**no-`pair_bias`** model — i.e. it warm-starts the old **26M DP20** base (report Table 1: "BC … 26M, DP20").

Our new best bot **full-50M** is `FEAT_V3` (DP=27, DG=14, **`pair_bias=True`**, d704). Loading it into the
autoresearch RL as-is **fails**: token dims differ and `BCPolicy(**cfg)` rejects `pair_bias`.

**The clean fix (do NOT overwrite Egor's `sv/`):** run the `replikeit/rl/` package against the
**bc-work `FEAT_V3` `sv/`** that full-50M was actually trained with. The `owr_bcwork` worktree already has
that `features.py` (FEAT_V 1/2/3 superset) + `model.py` (pair_bias). Verified drop-in: `featurize(obs,me,pc)`
sig matches, `P_MAX=40` exported, `BCPolicy.forward(...,return_value)` arity matches the RL call sites.

### Recipe — RL the full-50M base (the real next lever)

```bash
# in the owr_bcwork worktree (has FEAT_V3 sv/ + pair_bias model that match full-50M)
cp -r <repo>/replikeit/rl  owr_bcwork/replikeit/rl
cp -r <repo>/opponents     owr_bcwork/opponents
cp vladkoch_research/box_results/box4_full50m/exp_models/s50m.pt  owr_bcwork/replikeit/models/full50m.pt

FEAT_V=3 python -m replikeit.rl.ppo --init full50m \
  --league-pool "opponents/*.py" --gate-k 7 --gate-every 10 \
  --snap-every 10 --max-snaps 6 --beta-kl 0.05 --temp 1.0 --ent-target 0.8 \
  --workers 20 --games 32 --prod-games 24 --iters 120 --ppo-bs 1024
```
Then the **trustworthy** gate (not the internal one): `gate_pcrux.py` vs `pcrux_g4`, **n≥120, 2p AND 4p**,
Wilson-LCB. Ship only on an LCB>0.5 beat that does **not** regress 4p.

**Watch (per the report):** `ent≈H_target(0.8)`, `klT` bounded, `GATE` climbing — not peaking-then-falling.
Extend `--iters` only while the gate sets new highs.

## Conclusions

- The team's RL is **better than ours**: it has live-ladder evidence (+43, past the search anchor); our
  az_pg5/relpos line capped ~0.36 vs pcrux and drifted. Their diagnosis names exactly why ours stalled.
- The six fixes are the correct medicine for the three pathologies; F4 (temp consistency) and F5
  (entropy controller) are the parts that actually keep the curve from collapsing.
- It is **not yet a validated breakthrough** — it's a validated *diagnosis* + a sound, unvalidated *cure*.
  Two numbers turn it into a breakthrough: the six-fix loop's pcrux LCB, and its **4p** placement.

## Proposals for the team (ranked)

1. **Add a 4p arm** (rollout + gate). Highest leverage; protects the 4p edge that is full-50M's whole
   advantage. Without it, 2p-only RL risks recreating the s2 "1v1-king / 1v3-worst" failure.
2. **RL the full-50M base** with the FEAT_V3 recipe above (not the 26M DP20 base) — strongest start.
3. **Validate the six-fix loop on the ladder** and fill in Table 1's missing row before calling it done.
4. **Fix the small stuff:** kill/anneal the dead `--shape-w`; rotate seats in `vs_agent`; expose
   `gamma/lam`; either implement win-rate PFSP weighting (data already returned) or rename it.
5. **Dmitrii's "ban ship despawn" / "comet shuttle":** the terminal reward already prices ships (ships =
   points), so wasted-ship penalty is partly implicit; an explicit small penalty on dispersed/expired
   ships is a cheap shaping test. Comet-shuttle is emergent-only — don't hand-engineer it; reward
   end-state and let search find it.
6. **Max's BC ideas** (explicit "1v1 vs 1v3" feature; normalize opponent slots so we're always seat 0,
   best opp seat 1, …) are orthogonal and worth a BC ablation — they directly target the 1v1/1v3 split.

## Merge status

`origin/replikeit/autoresearch` → `vladkoch`: **merged locally** (`--no-ff`, `.gitignore` union-resolved).
Brings `replikeit/{rl,sv}`, 21 `opponents/`, and the `svbc_*` / `pcrux_4pagg` submissions. Not pushed
(push on request). Egor's `sv/` left untouched — full-50M RL uses the bc-work FEAT_V3 `sv/` per the recipe.
