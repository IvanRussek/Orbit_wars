# GPU Server Plan — BC-of-elite at scale → RL (the gold swing)

**Date:** 2026-06-17. **Lock:** 2026-06-23 (then ~2wk frozen-ladder convergence → ~07-07).
**Hardware target:** 4×V100 (on request). Local box (RTX3060 6GB, 16 threads, 62GB) = prototyping
+ data + gates only. **Floor:** silver locked by anchor pair `pcrux_g4` + `hsearch_v1` (~1217).
Finals = E[max] of last 2 uploads ⇒ Slot B is a **free lottery ticket**; swing the highest ceiling.

---

## 0. The reframe (why this plan exists)

Our prior verdict was "BC caps at silver, standalone RL = unsolved." That conclusion is **wrong by
construction**, not by nature:

- We BC'd **the producer** (a ~1240 bot) → ceiling 1240 by definition. Separately BC'd ≥1500 replays
  but with a **~30k–370k param net** (`strong_bc` = per-cand MLP; `AZNet` d64/2L), **no outcome
  weighting** (every ≥1500 seat cloned equally), small corpus → 0.025 vs producer. `bc_exp2i` reached
  val-F1 0.787 yet scored **441** on the ladder = textbook BC compounding collapse (move-accuracy ≠
  strength).
- **vkhydras (same comp, this week, now rank 26):** *pure* BC of **elite top-30 replays**, **25M params,
  28M states**, outcome-weighted, no-op-rebalanced, per-planet pointer + fire-gate → "top 10–20"
  (≈ gold-border, 1450–1520). + light RL → pos 7–10 (≈ gold). Isaiah (#1, 1797) is a deep-RL greedy net.

⇒ Proper-scale BC **of the elite** has a **gold ceiling**, not silver. The capacity gap is ~100×, and
the discipline gap (clone *elite*, weight by *outcome+strength*, rebalance *no-op*) was never applied
at scale. **Our §8 launchpad gate (strong warm-start at scale) was never actually run.** This plan runs
it, then layers RL.

**The one law we keep:** the only trustworthy strength signal is the **real-engine gate**
(`az_actor3.py test` WR vs producer, n≥256 on the V100 box's CPUs) + the live ladder. Val-F1/AUC lie
(see `bc_exp2i` 0.787→441).

---

## 1. Assets already in the repo (reuse, do not rebuild)

| Asset | Role |
|---|---|
| `sim.py` | exact fast engine (0.03ms/step, bit-exact except comet spawns at 50/150/…) |
| `orbital.py` | `robust_aim` (99.9% action coverage), `solve_intercept`, `first_collision`, `ships_needed` |
| `az_train3.py` | **AZNet** = entity transformer over planet tokens (PF=20 rich feats incl. real-intercept capturability + orbital motion; GF=8) → pointer policy + size + value. `make_net(d_model,nhead,layers)`. Scale this. |
| `az_actor3.py test <model.pt> [n] [jobs]` | **the §8 gate**: greedy net WR vs `producer_v2s`, seat-balanced. Loads `cfg` from ckpt. |
| `bc_elite.py` (new, local) | scrape-pkl → weighted AZNet npz + scaled BC train. |
| `scrape_episodes.py` | climbs the ladder via Kaggle EpisodeService API; score+outcome tagged samples. |
| `env_gate.py`, `cv4p_pool.py` | offline gates (2p vs producer / 4p vs vickimar-pool). |
| `az_pg3.py` | sync-PPO-over-`Pool` self-play (the RL substrate to retrofit). |
| `az_mcts3.py` | Sampled-DUCT (the ExIt / Gumbel-MuZero track substrate). |
| `submissions/{pcrux_g4,hsearch_v1,pcrux_v1,producer_v2s}` | anchors + rollout opponent. |

---

## 2. Phase A — BC-of-elite at scale (the decisive go/no-go)

### A1. Data (start on local now; finish on server)
- `scrape_episodes.py scrape_data/elite.pkl 6000 1350` — climbs to Isaiah/Jake, keeps seats ≥1350,
  tags `score` (ladder Elo) + `won` (+1/−1/0 final reward) + `eid`. Mirror to the V100 box.
- **Also** pull the curated bulk source if more volume needed: Kaggle dataset
  `kaggle/orbit-wars-episodes-index` (daily "top average-rated episodes", ~20GB/day). Parallel HTTP, no
  per-episode throttle. Target ≥ several M elite states (vkhydras: 47k games → 28M states).
- **Strength cut:** train set = seats with `score ≥ 1450` ideally (gold-border); fall back to ≥1400 /
  ≥1350 for volume, but **weight** so 1450+ dominates (see A3).

### A2. Architecture (scale AZNet)
- Phase-A1 (fast, fits 3060 too): `d_model=128, layers=4, heads=8` ≈ **2–4M params**.
- Phase-A2 (V100, only if A1 climbs): `d_model=256, layers=6–8, heads=8` ≈ **15–30M params** (match
  vkhydras's 25M; needed to actually absorb tens-of-M states without underfit).
- **Bump `az_train3.MAX_P` 32 → 40** (maps have up to 40 planets; at 32 the actor returns `[]` on big
  maps = silent passivity = a real strength leak). Featurizer + actor both read `AZ.MAX_P`, so one edit
  keeps them consistent.
- Heads: keep pointer (target) + sigmoid size + value. **Add a fire-gate** as its own head if the
  noop-logit alone under-fires (vkhydras: separate launch/no-launch gate in front of the target head).

### A3. Recipe deltas vs our failed BC (all three, together — this is the whole point)
1. **Clone the ELITE, not the producer.** Train only on high-score seats.
2. **Outcome × strength weighting** on the *policy* loss (not just the value target):
   `WP = w_outcome(won) · w_score(score)`, e.g. `w_outcome = {win:1.0, tie:0.5, loss:0.15}`,
   `w_score = clip((score−1300)/300, 0.1, 1.5)`. Multiply per-source CE by `WP`. (vkhydras: "learn from
   games that went well / whose decisions you trust.")
3. **No-op rebalance.** Keep `w_pos` (launch upweight = #noop/#launch) so the head doesn't collapse to
   always-hold (the single most common label). Tune so val launch-acc and noop-acc are both healthy.

### A4. §8 GATE (decisive, ~1 day) — **run this first, it gates the whole bet**
`az_actor3.py test models/bc_elite.pt 256 48` → standalone **greedy** WR vs producer.
- **PASS ≥ 0.30** → a strong warm-start escapes the BC-compounding 0.0 ceiling. The capacity+elite+
  weighting thesis holds. **GO to Phase B** (RL). Also gate 4p via `cv4p_pool.py`.
- **0.45–0.65** → already a silver-to-gold-border standalone asset (beats the residual's 0.58 with no
  producer crutch). Submit as a lineage; push RL.
- **FAIL < 0.30** (lands ~0.0–0.1 like every prior clone) → capacity was *not* the missing piece.
  Do **not** burn the window on RL-from-scratch. Keep BC as a portfolio lineage; window → hsearch
  hardening. (This is the same measurement our docs flagged as "never run" — now run it at real scale.)

**Hypotheses A logs to keep:** WR-vs-producer as a function of (i) params 2M→4M→25M, (ii) score-cut
1350/1400/1450, (iii) outcome-weighting on/off, (iv) data volume. Each is a clean ablation; the param
and elite-cut axes are the two we most expect to move it off 0.025.

---

## 3. Phase B — RL above the warm-start (only if A4 ≥ 0.30)

Retrofit `az_pg3.py` (we trust the sync-PPO-over-`Pool` pipeline; do **not** greenfield a JAX/IMPALA
distributed stack in the window — throughput is not the binding constraint, credit assignment + the
league are). Four changes (verbatim from `RL_RECIPE_2026-06-15.md`, which is correct on the RL side):

1. **GAE(λ=0.95, γ=0.997)** + bootstrapped λ-return value target — replaces terminal-MC adv
   (`az_pg3.py:200`). Per-turn TD residual penalizes the mid-game over-commit at the turn it happens
   (the W2 fix for `lg8` self-elimination).
2. **PFSP league** with **producer + hsearch + penguin/vickimar + own-ckpt FIFO**, opponent ∝
   `(1−WR_vs_learner)²` (AlphaStar). Producer/hsearch IN the league = "beat them" baked into the gradient
   (the W1 fix for self-play orthogonality).
3. **Per-planet aux head** (owner-in-30-turns CE) + **final-margin** aux — dense signal on the ~75%
   non-contested turns where win/loss gives ~no gradient (this is where the game is actually won).
4. **One main-exploiter** (2nd net vs current main snapshot; folded back at >0.7) to kill the
   degenerate all-in attractor.
- EP_LEN=500. **KL-to-`bc_elite` 0.1 → 0 over first ~10M steps** (anti-passivity warm-start guard,
  then released so it can exceed the clone). **No conservative/pessimistic leaf** (documented loser).

**Throughput on 4×V100:** move actor inference to a **batched GPU inference server** (1 GPU serves
rollouts, 3 train / or DDP). On CPU-only this game does ~1.4–2k SPS at 48–72 cores; the binding local
limit is per-worker net-forward, which GPU batching removes. Target ≥10k SPS to make ~50–100M steps in
the window feasible. (vkhydras-scale BC + ~tens-of-M RL steps is the realistic envelope; Isaiah used
~weeks/~100M+ — be honest that 0.90-vs-producer is an 8–15% moonshot in-window, ~20–30% counting the
post-lock frozen-ladder convergence if we lock a still-rising net by day 7.)

### Track-B (background moonshot): ExIt / Gumbel-MuZero
`az_mcts3.py` Sampled-DUCT as a policy-improvement operator, **the one-line fix**: sample the *opponent*
in the tree from the **PFSP league (incl. producer)**, not the self-lineage (today both seats use `_NET`
→ the literal reason it reads 0.0 vs producer). **Gumbel root action selection (Danihelka et al. 2022)**
for guaranteed policy improvement at 16–32 sims inside the 1s+overage budget. Distill search-target →
apprentice → bootstrap value → repeat. Lower-variance targets than PPO; keeps climbing the frozen ladder
post-lock. Gates **no** in-window submission unless it beats Track-A offline before day 6.

---

## 4. Deploy

- **Primary = greedy net** (single forward, ms/turn; turn-0 NN/JIT warmup in the overage à la Isaiah's
  ~19s, then 0.000s/turn). Zero timeout risk. Bundle weights in `submission.tar.gz` (like `rlres_v1`).
- **MANDATORY `__file__`-less smoke** before every submit (`import` under exec without `__file__`
  silently killed crux twice — see `feedback_kaggle_agent_no_dunder_file`). Test:
  `python -c "exec(open('main.py').read())"` from a temp dir.
- **Optional net+search** (thin Gumbel over top-k, value leaf, overage on contested turns only) as a
  *separate* candidate **only if** the greedy net already clears the §8 bar — else search amplifies a
  weak base.

---

## 5. Day-by-day (server time; silver floor never touched)

- **D0:** mirror `elite.pkl` + finish data pull; `bc_elite build` → npz; train 2–4M net; **run §8 gate.**
  Wire GAE+PFSP+aux into `az_pg3` in parallel.
- **D1 (if §8 ≥0.30):** scale to 15–25M net (Phase-A2) on V100; launch Track-A PFSP-PPO + Track-B ExIt.
  Ship-M1 = warm-start greedy net (standalone Isaiah-style 2nd lineage).
- **D2:** first RL ckpt → offline gate (producer + penguin + 4p arm, n≥256). Diagnostic: within-game GAE
  adv std > 0.10 (bootstrap working). Ship-M2.
- **D3 KILL DECISION:** continue iff (i) GAE adv std >0.10 AND (ii) WR-vs-producer strictly rising
  gen-over-gen AND ≥0.45, vs-penguin ≥0.45, 4p arm not falling. Else kill Track-A → compute to hsearch.
- **D4–5:** iterate; tune γ/λ/β; daily offline gate + 1 live probe.
- **D6:** lock leading lineage; final offline + live read vs hsearch.
- **D7 lock:** Slot A = `pcrux_g4`/`hsearch_v1` (higher live); Slot B = best RL/BC net **iff** it beat
  the anchors offline AND isn't worse live; else Slot B = 2nd anchor. Post-lock: Track-A/ExIt keep
  climbing the frozen ladder.

---

## 6. Open hypotheses to test on the server (ranked by expected value)

1. **H-CAPACITY:** does WR-vs-producer rise monotonically with params (2M→4M→25M) on the *same* elite
   data? If yes at any point ≥0.30, the reframe is confirmed and 25M is justified. *(highest EV — this is
   the whole thesis.)*
2. **H-ELITE-CUT:** WR vs producer when cloning ≥1450 vs ≥1350 seats. Expect the higher cut to win
   (cloning weaker seats caps lower). Cheap.
3. **H-OUTCOME-WEIGHT:** ablate `WP` (uniform vs outcome×score). Expect outcome-weight to fix the
   "average/passive play" failure mode.
4. **H-FIRE-GATE:** separate launch/no-launch head vs single noop-logit. Targets the `bc_exp2i` 441
   over/under-firing collapse.
5. **H-MAXP:** MAX_P 32 vs 40 — quantify the big-map passivity leak.
6. **H-RL-LIFT:** does Phase-B PPO lift WR-vs-producer ABOVE the BC warm-start, gen-over-gen? (The
   AlphaZero question for our scale.)
7. **H-SELFPLAY-ORTHO (confirm fixed):** with producer IN the PFSP league, does WR-vs-producer move
   (vs the old 0.000 at every ckpt)? Validates the W1 fix.
8. **H-GUMBEL-EXIT:** does Sampled-DUCT-with-league-opponent + Gumbel beat Track-A offline by D6?
9. **H-4P:** train a 2p+4p shared net vs separate heads/policies (Chriz/forum split theirs). Our bleed
   is 4p (WR ~37%, gang-elimination); a strong base policy + 4p-aware value may fix what config tuning
   could not.
10. **H-VALUE-BOOTSTRAP:** λ-return Huber value vs BCE-to-terminal — explained-variance + calibration.

## 7. Hard-won cautions (from our logs + the forum)
- Offline-vs-clone WR can **anti-correlate** with the ladder on near-identical conservative anchors
  (small-sample label noise ~110 Elo). Treat the §8 gate as a *fast filter*, confirm on the live ladder;
  don't over-fit to a single offline number.
- **Add one architecture delta at a time** (the forum's #1 RL lesson; "shipped 7 wins, lost 1 baseline"
  is untraceable). Ablate.
- **clip_frac creeping monotonically 0.10→0.30 is the early-warning** of value-head sharpening winning
  the race — cut lr / revert capacity *before* the entropy/KL blow-up.
- **+1/−1 reward is enough for 2p** (multiple top teams). Potential-based shaping
  `Φ=tanh((ships+10·planets+20·prod+β·log(max_fleet))/scale)` for density; `log(max_fleet)` rewards the
  concentration/snowball that fleet-speed-scales-with-size makes optimal (Isaiah's signature).
- Transform p1/p2/p3 obs into the p0 frame for symmetry (kills map bias; a deterministic policy then
  self-ties). Watch for asymmetric features / absolute positional embeddings (forum: that *is* the bias).
