# Orbit Wars — Path to Gold: A Strategy Research Report

*Compiled June 18, 2026. Final submission deadline: June 23, 2026 (≈6 days). Current status: ~1230 ELO (heuristic). Target: gold (top 10, $5,000 each).*

This report combines (a) the live Orbit Wars discussion forum, (b) the four most directly-analogous DRL-competition winning write-ups (Lux 2024, Lux 2021 Toad Brigade, Lux Season 3, MicroRTS RAISocketAI), and (c) the classic Planet Wars 2010 literature your game is based on. It ends with a concrete, time-boxed plan for the next 6 days.

---

## TL;DR — what actually wins this competition

1. **The ceiling for pure heuristics is ~1200–1240 ELO.** You are already slightly above the heuristic ceiling at ~1230. Everyone above ~1400 is doing **RL or RL+search**. Gold is **not** reachable by tuning heuristics further. ([Fanghhhh's landscape, thread 705482](https://www.kaggle.com/competitions/orbit-wars/discussion/705482); [Djenk Ivanov's "is bronze feasible with heuristics", thread 695715](https://www.kaggle.com/competitions/orbit-wars/discussion/695715))
2. **The winning recipe is the one your "insides" already point to:** rewrite the environment to be fast (JAX, ~10k+ steps/sec), behavior-clone a strong agent to bootstrap, then self-play PPO with an **Entity Transformer** policy and **+1/−1 terminal reward**. ([Lin Myat Ko's "Sharing our RL lessons", 113 upvotes, thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725))
3. **Behavior cloning alone got someone to top 10–20** in ~3 hours of work, and is the single highest-ROI move you can make in 6 days. ([vkhydras, thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869))
4. **Do NOT blindly clone the #1 bot.** It runs a 1-ply search; a blind clone of it loses to the public greedy heuristic (17% win rate) because you copy its moves but not its lookahead. Clone a *fast strong heuristic* you fully understand, or clone *winners' moves filtered for quality* — not a search engine's outputs. ([souldrive, thread 708209](https://www.kaggle.com/competitions/orbit-wars/discussion/708209))
5. **Your reward-function intel is essentially correct in spirit.** The score-margin formula `sqrt(score_diff)*sign(score_diff)` is plausible as a *shaped* reward, but the consensus from the strongest RL players is that **the skill rating only depends on win/loss/draw, not margin** — so the cleanest training reward is **terminal +1/−1** with no discount. Margin-shaping is at best a minor early-training aid. ([competition scoring spec](https://www.kaggle.com/competitions/orbit-wars); [Lin Myat Ko, thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725))
6. **2P and 4P are different games.** Train (or at least fine-tune) **separate policies**. One competitor gained ~120 ELO purely by adding a dedicated 4P policy. ([Abhyuday, thread 705019](https://www.kaggle.com/competitions/orbit-wars/discussion/705019))
7. **Validation is a real problem, and you flagged the right concern.** The ladder is noisy and rate-limited (5 subs/day, latest 2 count). You must build a **local evaluation panel** (fixed seed pool + a zoo of opponents incl. The Producer and your own past versions) and trust *that*, not daily ELO wobble. ([ChrisLeiteScha 128-seed panel, thread 701745](https://www.kaggle.com/competitions/orbit-wars/discussion/701745); [Zachary Maronek "Variance as a Service", thread 697997](https://www.kaggle.com/competitions/orbit-wars/discussion/697997))

---

## 1. Reading of the competition & current meta

### 1.1 The leaderboard tells the strategy story

| Rank | Player | ELO | Method (per forum evidence) |
|---|---|---|---|
| 1 | Isaiah @ Tufa Labs | 1759 | Large RL net **+ 1-ply search**, reportedly 8× H100 |
| 2 | Jake Will | 1739 | RL |
| 4 | Billy Bradley (Ender) | 1679 | RL, single RTX 3080 |
| 5 | simjeg (Hober Malloc) | 1652 | RL |
| 7 | Boey | 1590 | RL (also placed top 10 in Lux S3 with JAX PPO) |
| 18 | Slawek Biel | 1478 | Greedy heuristic "The Producer" |
| 40 | vkhydras | 1401 | Behavior cloning, ~25M-param transformer |

Sources: [discussion leaderboard snapshot](https://www.kaggle.com/competitions/orbit-wars/discussion); method attributions from [thread 707656](https://www.kaggle.com/competitions/orbit-wars/discussion/707656), [thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869), [thread 704113](https://www.kaggle.com/competitions/orbit-wars/discussion/704113).

**Implication:** The gold cutoff (~rank 10) currently sits around **1540–1590 ELO**. To get there from 1230 you need ~300+ ELO, which is the gap between "best heuristic" and "decent self-play RL." Billy Bradley reaching #4 on a single RTX 3080 proves you do **not** need 8× H100 — you need the right pipeline and the BC head-start. ([thread 707656](https://www.kaggle.com/competitions/orbit-wars/discussion/707656))

### 1.2 What the four approaches actually score (community-calibrated)

- **Rule-based heuristics:** 600–1240. Hard ceiling ~1200–1240. ([thread 705482](https://www.kaggle.com/competitions/orbit-wars/discussion/705482))
- **Search/simulation (beam search + fast simulator):** 960–1224 reported; #1's edge is a *cheap* 1-ply search bolted onto a learned value/policy. ([thread 705482](https://www.kaggle.com/competitions/orbit-wars/discussion/705482); [thread 708209](https://www.kaggle.com/competitions/orbit-wars/discussion/708209))
- **RL/PPO self-play:** highest ceiling, occupies the entire top of the board.
- **LLM-as-agent:** 590–690, not competitive. ([thread 705482](https://www.kaggle.com/competitions/orbit-wars/discussion/705482))

---

## 2. The winning architecture (synthesized from 4 analogous winners + this forum)

The convergent design across Lux 2021, Lux 2024, Lux S3, MicroRTS, **and** the top Orbit Wars RL players is remarkably consistent. Below is the recommended concrete stack, annotated with where each choice comes from.

### 2.1 Environment: make it fast first (non-negotiable)

> "Non-negotiable first step: rewrite the environment to be fast. If the environment is slow, do not attempt RL… The route is JAX. Forget sample efficiency. Focus on throughput." — [Lin Myat Ko, thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725)

Measured throughput on this exact game ([throughput thread 693471](https://www.kaggle.com/competitions/orbit-wars/discussion/693471)):

| Implementation | Steps/sec |
|---|---|
| Stock Kaggle Python env | ~570 |
| Vectorized Python | ~2,500 |
| Rust | ~2,500 |
| **JAX (vmap/jit/lax.scan), batched envs** | **~10,000–17,000** |

**Recommendation:** Re-implement the Orbit Wars step function in JAX so the *entire* rollout (env + policy + GAE) is `jit`-compiled and runs `vmap`'d across 256–512 parallel envs. This is what the 10th-place Lux S3 solution ("PureJaxRL," fully jittable, 80k SPS) and the top Orbit Wars players all did. ([Lux S3 10th, thread 570196](https://www.kaggle.com/c/lux-ai-season-3/discussion/570196)) If you cannot afford a full JAX rewrite in 6 days, a **vectorized NumPy env at ~2.5k SPS is enough to reach ~1300 in 6.5 hours** (Radek did exactly this for 1303 ELO). ([Radek Osmulski, thread 704741](https://www.kaggle.com/competitions/orbit-wars/discussion/704741))

**Critical correctness note** when you reimplement: a known bug is fleets spawning at the source planet and immediately "arriving" (zero travel time) — get the spawn-just-outside-radius and continuous collision detection right, or your policy learns physics that don't exist on the real ladder. ([Fanghhhh, thread 705482](https://www.kaggle.com/competitions/orbit-wars/discussion/705482); fleet-tunneling [thread 696043](https://www.kaggle.com/competitions/orbit-wars/discussion/696043))

### 2.2 Observation / feature engineering

This game is **continuous space with a variable number of entities** (planets + comets + fleets), so the grid-CNN approach that won Lux/MicroRTS is *not* the natural fit. The Orbit Wars top players converged on an **Entity Transformer** instead — tokens = entities, attention = relationships. ([Lin Myat Ko, thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725); [Fanghhhh, thread 705482](https://www.kaggle.com/competitions/orbit-wars/discussion/705482))

Build two feature groups (mirrors the Lux 2024 "global vs. entity" split — [write-up](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/main/write-up.md)):

**Per-entity tokens** (one row per planet/comet/fleet), each carrying:
- type one-hot (my planet / enemy planet / neutral / comet / my fleet / enemy fleet)
- normalized x, y (and for fleets: angle, ships, ETA-to-each-of-my-planets)
- ships, production, radius
- **relational features**: distance & bearing to sun, to nearest enemy, to my nearest planet; "can I reach it before the enemy?" flags
- for orbiting planets: predicted position k turns ahead (you have `angular_velocity` + `initial_planets`)
- for comets: remaining steps on board (from `paths` + `path_index`) — capturing a comet that's about to leave is wasted ships

**Global tokens / scalars:**
- current step / 500 (Toad Brigade found an explicit "game phase" feature *crucial* — the net learns distinct opening/mid/endgame behavior). ([Toad Brigade write-up](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc))
- my total ships, each opponent's total ships, score differentials
- counts of planets/fleets per owner

**Symmetry exploitation (free wins):** maps are 4-fold (and now 90° rotationally) symmetric. **Canonicalize every observation into "my" perspective** so the net never has to learn that player-2's corner is equivalent to player-0's — Lin Myat Ko explicitly "transformed p1 observations into p0 perspective to avoid map bias." ([thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725)) At test time, average the policy over symmetric transforms of the board (Lux 2021 used 180° rotation averaging; Lux 2024 used both diagonal reflections + 180° rotation). ([Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc); [Lux 2024](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/main/write-up.md))

### 2.3 Action space — the hardest design decision

A turn is a *set* of launches `[from_planet, angle, num_ships]`, and you can launch from multiple planets. The convergent best practice across **every** analogous winner is **factorize per source and mask aggressively**:

- **Per-source-planet decision** (vkhydras: "factor the action per planet, not all-at-once per turn"). For each owned planet, the net emits:
  1. **Target head** = a *pointer over entities* (which planet/comet/fleet-intercept to send to), **not a raw continuous angle**. vkhydras and the BC practitioners are explicit: classifying a target planet is far more learnable than regressing an angle. ([thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869)) The angle is then computed analytically (with lead/intercept aiming) from the chosen target.
  2. **Fraction/quantity head** = how many ships (discretized buckets, e.g. {0, 25%, 50%, 75%, all}). Lin Myat Ko: "separate heads for each action component (fraction head included)." ([thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725))
  3. **Fire/no-op head** = whether to launch at all this turn from this planet.
- **Aiming as a solved sub-problem:** intercepting moving targets (orbiting planets, comets, enemy fleets) requires lead-angle math. Slawek Biel built a public **aiming benchmark** — top aimers hit ~98% accuracy, naive ~50%. Get this *exactly* right; it gates everything. ([thread 703466](https://www.kaggle.com/competitions/orbit-wars/discussion/703466))
- **Invalid-action masking** (set logits to −∞): can't launch from planets you don't own; can't send more ships than present; mask targets whose intercept path crosses the sun or leaves bounds; mask "blind" shots the aimer can't solve. MicroRTS calls masking the single biggest training-efficiency lever. ([RAISocketAI](https://arxiv.org/html/2402.08112))
- **Joint log-prob trick:** because reward is at the player level, the policy loss must use the **sum of log-probs of all launches taken that turn** (the log of the joint probability). This is the exact technique used by Toad Brigade, Lux 2024, and stated by Lin Myat Ko. ([Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc); [Lux 2024](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/main/write-up.md))
- **Multi-launch caveat (current open problem on the forum):** HIDEYO CHIBA reports the *fire* head clones well (recall ~0.95) but the *target* head plateaus at ~0.37 accuracy under independent multi-launch heads — the open question is whether the strong BC agents used **autoregressive** multi-launch prediction (decide launch 1, condition launch 2 on it). ([thread 708336](https://www.kaggle.com/competitions/orbit-wars/discussion/708336)) Toad Brigade's "sample without replacement until a no-op" for stacked units is the proven pattern to borrow here. ([Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc))

### 2.4 Policy/value network

- **Backbone: Entity Transformer** (a few self-attention blocks over entity tokens, dim ~128–256). This is the Orbit Wars consensus. A 3-layer MLP is a fine *signs-of-life* baseline before you commit. ([thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725); [thread 705482](https://www.kaggle.com/competitions/orbit-wars/discussion/705482))
- **Size:** start small. Top-100 models exist at ~500K params; early models ~600K. Larger models train *slower and less stably* — Gerar Del Toro and others warn of volatility when scaling up late. ([thread 707656](https://www.kaggle.com/competitions/orbit-wars/discussion/707656)) The #1 with 8× H100 is an outlier; #4 did it on a 3080. Don't chase #1's hardware; chase a clean ~1–5M-param transformer.
- **Two heads:** policy (the factorized action heads above) + a scalar value head. For value-network stability, Lux 2024's trick of taking the **softmax of both players' values** to estimate win-probability during training (it "cheats" with both perspectives but is only used at train time) is worth copying if your value head is unstable. ([Lux 2024](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/main/write-up.md))

### 2.5 Reward function — settling your "insides"

Your two intel points, evaluated against the evidence:

- **"Reward of 1st place is `sqrt(score_diff)*sign(score_diff)`"** — *plausible but probably not the secret sauce.* The competition spec is explicit that **"the score by which your bot wins or loses an Episode does not affect the skill rating updates"** — only win/loss/draw moves μ. ([competition spec](https://www.kaggle.com/competitions/orbit-wars)) So a margin-based reward is a *training-time shaping choice*, and a reasonable one: `sign(score_diff)` gives the true objective, and the `sqrt` softens huge blowouts so the agent doesn't over-value crushing already-won games. It's a fine **early-training shaping** signal that you anneal away.
- **Consensus recommendation (and the simplest thing that works):** **terminal +1 win / −1 loss / 0 draw, no discount (γ=1.0)** because the game is deterministic with a fixed 500-step horizon. ([Lin Myat Ko, thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725); [Tom, thread 693020](https://www.kaggle.com/competitions/orbit-wars/discussion/693020)) Note: most JAX PPO setups still use γ≈0.99 for GAE numerics even with terminal-only reward — Lin Myat Ko's published hyperparameters use γ=0.99. ([thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725))
- **The proven curriculum (from every analogous winner):** start with **shaped/dense reward** (ship-margin, planet captures, production gained) for the first chunk of training to get signs of life, then **anneal to sparse win/loss**. MicroRTS used 3 weighted value heads (shaped → cost-diff → win/loss) interpolated over training; Toad Brigade and Lux 2024 shaped early then went sparse. Your `sqrt(score_diff)` belongs in the *dense* phase. ([RAISocketAI](https://arxiv.org/html/2402.08112); [Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc))

### 2.6 PPO hyperparameters that demonstrably work *on this exact game*

From Lin Myat Ko's published config (top-RL team, thread 697725) — use these as your defaults:

```
clip_eps:        0.2
ent_coef:        0.05
gae_lambda:      0.95
gamma:           0.99
grad_clip:       1.0
learning_rate:   3e-5      # consider linear warmup + cosine decay
num_envs:        512
num_minibatches: 24
ppo_epochs:      1
rollout_steps:   32
vf_coef:         0.5
weight_decay:    1e-4
```

Healthy-training targets he reported: `explained_variance ≈ 0.99`, `KL ≈ 0.008`, `clip_frac ≈ 0.08`, `entropy ≈ 50% of max`.

**The single best debugging signal on this game:** *"clip_frac trajectory is your most reliable warning sign. Before entropy collapses or KL spikes, clip_frac creeps up."* Watch clip_frac. ([thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725))

**Entropy collapse fix** (the #1 RL failure mode people report here) — Tom's adaptive entropy controller ([thread 693020](https://www.kaggle.com/competitions/orbit-wars/discussion/693020)):
```python
target = 6.0
scale = (ent/target)**3 if ent < target else min((target/ent)**2, 16.0)
coef  = -0.005*scale if ent > target else +0.005*scale
```

### 2.7 Self-play / opponent pool

- **PFSP (Prioritized Fictitious Self-Play) + anchor bots.** Sample opponents from past checkpoints, weighting toward the ones currently beating you (AlphaStar-style). Keep "anchor" bots (The Producer, your best heuristic) permanently in the pool so the policy can't forget how to beat simple strategies. ([Lin Myat Ko, thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725); [Lux S3 10th, thread 570196](https://www.kaggle.com/c/lux-ai-season-3/discussion/570196))
- **Frozen-teacher KL term** (optional but stabilizing): add a KL-to-teacher loss so the policy doesn't thrash; replace the teacher with the latest net every ~20M steps. This is the Toad Brigade move and it "prevents strategic cycles." ([Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc))
- **Practical scale:** ~100M self-play samples should beat all public agents ~90% of the time; ~600M total was Lin Myat Ko's best model (~3 days on a rented 5090). Radek hit 1303 in 6.5h on a $15 GH200. ([thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725); [thread 704741](https://www.kaggle.com/competitions/orbit-wars/discussion/704741))

---

## 3. The behavior-cloning bootstrap (your highest-ROI move in 6 days)

This is the path the forum's "Struggling with RL?" thread is selling, and it's the fastest route to gold-adjacent territory.

### 3.1 Why BC first
- It gave someone **top 10–20 with pure supervised learning, no RL, in ~3 hours**. ([vkhydras, thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869)) Abhyuday got top 50 with <1 hour of BC. ([thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869))
- It gives RL a non-random start, so PPO *refines* good play instead of discovering it — avoiding the policy-collapse death spiral everyone reports. ([thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869); MicroRTS BC-bootstrap [RAISocketAI](https://arxiv.org/html/2402.08112))

### 3.2 The critical "what to clone" decision (this is where people fail)
- **DO NOT blind-clone the #1 bot.** souldrive harvested #1's replays (272k state-action pairs), trained a 2.4M-param entity transformer, got **17% win rate vs. the public greedy heuristic**, and PPO fine-tuning made it *worse*. Reason: #1 runs a 1-ply search; you clone its *moves* but not its *lookahead*, then drift off-distribution and snowball. **"If a fast search already exists, you cannot beat it by imitation — reproduce or improve the search instead."** ([thread 708209](https://www.kaggle.com/competitions/orbit-wars/discussion/708209))
- **DO clone selectively:**
  - Clone a **strong, deterministic heuristic you fully control** (e.g., The Producer, or your own 1230-ELO bot, or — better — a slow strong search bot you build offline). HIDEYO CHIBA cloned a strong greedy heuristic's self-play distribution. ([thread 708336](https://www.kaggle.com/competitions/orbit-wars/discussion/708336)) MicroRTS cloned Mayari/CoacAI playthroughs. ([RAISocketAI](https://arxiv.org/html/2402.08112))
  - Or clone **winners' moves from the top-10% replay datasets, filtered for game quality** — vkhydras: don't imitate everything; "weight toward states/games that actually ended well (filter for winners)." ([thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869))
- **Fundamental limit (Billy Bradley, #4):** *"Imitation learning can never surpass the demonstrator… the clone only ever saw situations the teacher chose to enter."* ([thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869)) BC gets you to the demonstrator's level fast; **RL self-play is what pushes past it.** So BC is the bootstrap, not the destination.

### 3.3 BC implementation specifics from the forum
- ~25M params worked for vkhydras; souldrive used 2.4M. Start smaller (~2–5M); bigger isn't better under the time/throughput constraints.
- Data: ~47k replays ≈ 28M states from the daily top-10% datasets. ([thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869))
- Factor the action per planet; target head = pointer/classifier over planets. ([thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869))
- Scale the BC loss by the number of acting units/launches so per-turn loss magnitude is stable and you can raise the LR — MicroRTS found this lets you "significantly increase the learning rate." ([RAISocketAI](https://arxiv.org/html/2402.08112))
- After BC, fine-tune with PPO using a **frozen-BC-teacher KL term** to avoid the early policy collapse (the "transition period" Tom describes). ([thread 693020](https://www.kaggle.com/competitions/orbit-wars/discussion/693020); [Toad Brigade KL teacher](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc))

---

## 4. Validation & opponent-data harvesting (your follow-up question)

You're right to worry about this — with 5 subs/day, only the latest 2 counting, and a noisy ELO ladder, **you cannot use the public leaderboard as your dev signal.** People literally created a thread called "Variance as a Service." ([thread 697997](https://www.kaggle.com/competitions/orbit-wars/discussion/697997)) Here's how to validate properly.

### 4.1 Build a local evaluation panel (do this on Day 1)
- **Fixed seed pool + game-shape archetypes.** ChrisLeiteScha built a panel of **128 seeds × 32 game-shape archetypes**; this is the right granularity to detect real improvements vs. noise. ([thread 701745](https://www.kaggle.com/competitions/orbit-wars/discussion/701745))
- **Opponent zoo.** Run each candidate against a fixed set: The Producer v1/v2, your current 1230 heuristic, the public RL tutorial bot, and your own past checkpoints. automatylicza's local lab bundles 9 agents + a TrueSkill leaderboard + tournament runner — clone it rather than building from scratch. ([thread 694127](https://www.kaggle.com/competitions/orbit-wars/discussion/694127); Matthew Huang's tournament harness [thread 702126](https://www.kaggle.com/competitions/orbit-wars/discussion/702126), [repo](https://github.com/MatthewWHuang/orbit-wars))
- **Statistical discipline.** Run **hundreds of games per matchup** and report win-rate **with confidence intervals**; a single game (or even 20) is meaningless given the variance. Toad Brigade's promotion bar was **>70% over 100-game matches** before accepting a new model. ([Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc)) Marco DG's community benchmark ran 109 agents × ~9,894 matches (4 per pair) to get a stable ranking. ([thread 704095](https://www.kaggle.com/competitions/orbit-wars/discussion/704095))
- **Separate 2P and 4P panels.** Score them independently — a model can be elite at 2P and terrible at 4P (the 150-ELO gap). ([thread 705019](https://www.kaggle.com/competitions/orbit-wars/discussion/705019))
- **Aiming unit test.** Wire in Slawek's aiming benchmark as a CI check so an aiming regression can't silently tank a submission. ([thread 703466](https://www.kaggle.com/competitions/orbit-wars/discussion/703466))

### 4.2 Harvesting top-10 competitors' replays/logs — what's actually possible
Your instinct ("dump logs of top 10 competitors") is exactly what the strong BC players did, with one important nuance:

- **You CAN download replay JSON of episodes** — including episodes that top submissions played — via the Kaggle episode API. souldrive harvested the **#1 bot's full replays** by calling **`ListEpisodes` filtered by that bot's `submissionId`**, yielding the game states *and the actions every player took*. ([thread 708209](https://www.kaggle.com/competitions/orbit-wars/discussion/708209); how-to in [thread 697128 "list of EPISODE_IDs"](https://www.kaggle.com/competitions/orbit-wars/discussion/697128) and [thread 697299 "Download Replay"](https://www.kaggle.com/competitions/orbit-wars/discussion/697299))
- **Kaggle staff publish the data for you anyway.** Bovard posts **daily top-10% episode replay datasets** (`bovard/orbit-wars-top10-episodes-2026-04-XX`, episodes.tar.gz + manifest.csv) and ongoing **daily episode datasets** — this is the cleanest, ToS-safe source for BC training data. Caveat: early datasets were ~90% incomplete and skewed to 4P. ([thread 697413, 47 upvotes](https://www.kaggle.com/competitions/orbit-wars/discussion/697413); [thread 701894](https://www.kaggle.com/competitions/orbit-wars/discussion/701894)) This is the same mechanism the Lux behavior-cloning teams used via the Meta Kaggle dataset + Kaggle API to pull top-100 competitors' trajectories. ([Lux S2 BC report](https://lectures.cgdct.moe/gatech/ml/luxai/egpaper_for_review.pdf))
- **You generally CANNOT download opponents' agent *code*** — only the replay (states + actions). For imitation, that's fine: actions are exactly the label you need. Yumeko's "Replay JSON → pandas DataFrame" utility turns these straight into a training table. ([thread 694776](https://www.kaggle.com/competitions/orbit-wars/discussion/694776))
- **Strategic caveat (don't over-index on cloning the very top):** as souldrive proved, cloning search-based top bots underperforms. The best use of harvested top-10 replays is (a) **as evaluation opponents/reference behavior**, and (b) **as a filtered BC dataset of winning moves** — not as a target to copy move-for-move from a bot that's running search. ([thread 708209](https://www.kaggle.com/competitions/orbit-wars/discussion/708209))

### 4.3 Submission-deadline mechanics that affect validation
- **Final eval runs June 24 → ~July 8** on locked submissions; the leaderboard may behave like a reset (LLM 20 Questions reset at deadline; this one might too). So **don't game the public number — optimize true strength** measured locally. ([Chris Deotte, thread 705041](https://www.kaggle.com/competitions/orbit-wars/discussion/705041))
- **Only your latest 2 submissions count** in final eval — keep one "stable best" and one "experimental" slot. ([competition spec](https://www.kaggle.com/competitions/orbit-wars))

---

## 5. Engineering / submission constraints (gotchas that will bite you)

- **PyTorch is NOT available in the eval environment.** Use pure-Python/NumPy inference, or export to a framework that's present (JAX works for several top players). Plan your inference path accordingly. ([thread 694071](https://www.kaggle.com/competitions/orbit-wars/discussion/) per discussion index; corroborated in [thread 693020](https://www.kaggle.com/competitions/orbit-wars/discussion/693020))
- **Weights are shipped as base64 strings hardcoded in `main.py`**, with all model/inference code reimplemented in the file (or bundled into a single submission via a bundler). ([Tom, thread 693020](https://www.kaggle.com/competitions/orbit-wars/discussion/693020); Matthew Huang's bundler [thread 702126](https://www.kaggle.com/competitions/orbit-wars/discussion/702126))
- **Per-step time budget (~1s `actTimeout`)** — a small transformer + analytic aiming fits easily; a 1-ply search must be cheap. Keep an ETA cache (precompute step-to-arrival for binned fleet sizes) — the ETA calc is the most expensive primitive. ([thread 693471](https://www.kaggle.com/competitions/orbit-wars/discussion/693471))
- **Submission file-size limit** exists — base64 weights for a multi-M-param net can hit it; keep the net modest or compress. ([thread 697771](https://www.kaggle.com/competitions/orbit-wars/discussion/))
- **Map fairness was patched** (90° rotational symmetry; diagonal home placement in 4P). Make sure you train against the **current** `kaggle-environments` so your policy isn't exploiting old asymmetries. ([Shun_PI, thread 694310](https://www.kaggle.com/competitions/orbit-wars/discussion/694310))

---

## 6. The 6-day plan (concrete, prioritized by ROI)

Given ~6 days and a single-GPU budget, the realistic gold-push is **BC bootstrap → self-play PPO**, validated on a local panel. This is exactly the route that got vkhydras to top-20 and powers everyone above 1400.

**Day 0–1 — Infrastructure (highest leverage):**
1. Stand up automatylicza's local lab + Matthew Huang's tournament runner as your eval harness; freeze a 128-seed × archetype panel; add separate 2P/4P scoring and the aiming benchmark as CI. ([thread 694127](https://www.kaggle.com/competitions/orbit-wars/discussion/694127), [thread 702126](https://www.kaggle.com/competitions/orbit-wars/discussion/702126), [thread 701745](https://www.kaggle.com/competitions/orbit-wars/discussion/701745), [thread 703466](https://www.kaggle.com/competitions/orbit-wars/discussion/703466))
2. Download the top-10% daily replay datasets; convert to (obs, action) tables with Yumeko's utility; **filter to winners' moves**. ([thread 697413](https://www.kaggle.com/competitions/orbit-wars/discussion/697413), [thread 694776](https://www.kaggle.com/competitions/orbit-wars/discussion/694776))
3. Get a **vectorized (ideally JAX) env** running at ≥2.5k SPS, verified correct against the stock env on identical seeds. ([thread 693471](https://www.kaggle.com/competitions/orbit-wars/discussion/693471))

**Day 1–3 — Behavior cloning:**
4. Build the Entity-Transformer policy with factorized per-planet heads (target pointer + fraction + fire) and full action masking; analytic intercept aiming.
5. Train BC on the filtered winner dataset; **target: beat The Producer >60% locally**, which historically corresponds to ~top-20. ([thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869)) Submit it as your "stable best."

**Day 3–6 — Self-play PPO fine-tune:**
6. Initialize PPO from the BC weights; add a frozen-BC-teacher KL term; dense `sqrt(score_diff)*sign` reward for the first phase, **anneal to terminal ±1**; PFSP pool with The Producer + your BC bot + past checkpoints as anchors. Use Lin Myat Ko's hyperparameters and watch `clip_frac`. ([thread 697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725))
7. **Train a separate 4P policy** (or fine-tune a 4P head) — ~120 ELO sits here. ([thread 705019](https://www.kaggle.com/competitions/orbit-wars/discussion/705019))
8. Promote a checkpoint only when it clears **>60–65% over ≥100 games** vs. your current best on the local panel; then submit into the "experimental" slot. Keep the BC bot as the safety net in the other slot.

**Stretch (if PPO is stable and time remains):** a cheap **1-ply search** on top of the learned policy/value — evaluate the top-k policy launches one step deep with your fast simulator and pick the best by the value head. This is reportedly the #1 bot's edge and is the documented way to *beat* a pure clone. ([thread 708209](https://www.kaggle.com/competitions/orbit-wars/discussion/708209))

---

## 7. Risks & honest caveats

- **6 days is tight for a full JAX rewrite + 600M-step self-play.** The pragmatic gold-or-near-gold play is **BC to ~top-20, then as much PPO fine-tune as you can fit.** If PPO destabilizes, your submitted BC bot is already top-20-class — strictly better than your current 1230. ([thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869))
- **The leaderboard is rising fast** as forum knowledge spreads ("scores dropped a lot today" threads) — the gold cutoff will likely creep up before July 8. Budget for it. ([thread 708962](https://www.kaggle.com/competitions/orbit-wars/discussion/708962))
- **The `sqrt(score_diff)` intel may be a misdirection** ("but this can be a lie," as you noted). Treat it only as an optional dense-phase shaping term; the *real* objective is win/loss, which terminal ±1 captures exactly. ([competition spec](https://www.kaggle.com/competitions/orbit-wars))
- **Don't over-clone the top.** The most important counter-intuitive finding in this whole report: imitating the #1 search bot *loses to a simple heuristic.* BC's value is the fast bootstrap; self-play is what makes gold. ([thread 708209](https://www.kaggle.com/competitions/orbit-wars/discussion/708209), [thread 707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869))

---

## Appendix — key sources

- Orbit Wars discussion forum (full dump saved locally): leaderboard, RL lessons, BC threads, tooling, validation, replay datasets. Anchor threads: [697725](https://www.kaggle.com/competitions/orbit-wars/discussion/697725), [707869](https://www.kaggle.com/competitions/orbit-wars/discussion/707869), [708209](https://www.kaggle.com/competitions/orbit-wars/discussion/708209), [699003](https://www.kaggle.com/competitions/orbit-wars/discussion/699003), [704113](https://www.kaggle.com/competitions/orbit-wars/discussion/704113), [705019](https://www.kaggle.com/competitions/orbit-wars/discussion/705019), [701745](https://www.kaggle.com/competitions/orbit-wars/discussion/701745), [693471](https://www.kaggle.com/competitions/orbit-wars/discussion/693471), [697413](https://www.kaggle.com/competitions/orbit-wars/discussion/697413).
- Lux 2024 winning DRL write-up (Isaiah Pressman): [github.com/IsaiahPressman/kaggle-lux-2024](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/main/write-up.md)
- Toad Brigade Lux 2021 DRL write-up: [kaggle.com/competitions/lux-ai-2021](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc)
- Lux AI Season 3 10th-place JAX PPO + PFSP: [kaggle.com/c/lux-ai-season-3/discussion/570196](https://www.kaggle.com/c/lux-ai-season-3/discussion/570196)
- RAISocketAI — competition-winning DRL for MicroRTS (shaped→sparse curriculum, BC bootstrap): [arxiv.org/html/2402.08112](https://arxiv.org/html/2402.08112)
- Planet Wars 2010 strategy (the game's ancestor): [Narnach modular-strategy bot](https://github.com/Narnach/ai-contest-ruby), [zvold 2-ply minimax bot](http://zvold.blogspot.com/2010/12/two-bots-for-planet-wars-ai-challenge.html)
