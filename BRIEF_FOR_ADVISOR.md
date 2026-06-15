# Orbit Wars — strategy brief for an external advisor (self-contained)

I'm competing in a Kaggle bot/simulation competition called **Orbit Wars** and want strategic advice
on how to build a bot strong enough to medal (ideally reach a "1500+" ladder rating). You have NO
access to my files — everything you need is below. I want your honest read on the approach and the
open questions at the end.

---

## 1. The competition & scoring
- **Orbit Wars**: a 2-player (and separate 4-player) real-time-ish strategy game; you submit a **bot**
  (a function that, given the board state each turn, returns an action). Bots play each other on a
  **skill-rating ladder** (TrueSkill/Elo-like, initial mu≈600). Your displayed score = your ladder
  rating after many auto-played games vs other submissions.
- **$50k prize pool, goal = win a medal.** Deadline ~2026-06-23 (submissions lock a few days earlier).
- **Rating landscape (approx):** the #1 player ("Jake Will") sits at **~1813**. A popular *forkable
  public heuristic bot* sits around **~1100 (≈ silver border)**. **Gold border ≈ 1400-1480** (my
  estimate). So "beat 1500" = solidly gold.
- **Crucial mapping:** moving from the clone-class majority (~silver) to gold is roughly a **+0.08 to
  +0.12 win-rate edge** vs the clone class. My current best bot has only **~+0.05**. So I need to
  roughly **double my real edge** over the clone class. Jake's edge is much larger again.

## 2. Game mechanics (what makes it hard)
- Board = 100×100 plane with a **central sun** (radius ~10; fleets crossing it are destroyed).
- **Planets** orbit the sun at a fixed angular velocity (the board literally rotates over time). Each
  planet has an owner (you / enemy / neutral), a **ship garrison**, and a **production rate**.
- **An action = a SET of launches**, each launch = `[from_planet, angle, ship_count]`. You can launch
  from many planets at once, at any angle, with any ship split. This is a **combinatorial action
  space** (which planets fire, at what targets, how many ships) — you cannot enumerate it.
- **Fleet speed scales with fleet SIZE** (bigger fleets fly faster, and are **un-attackable while in
  flight**). So ship-count interacts with timing/interception — it's not just "send N ships".
- Games run ~270-500 turns. There are **2-player and 4-player** variants (different configs).
- **Hidden randomness:** "comets" spawn at fixed times t ∈ {50,150,250,350,450} but their **targets
  are hidden/unpredictable** by design. Everything else is deterministic.
- **Turn budget:** **1 second per turn** hard timeout, plus a **60-second overage pool** per game you
  can dip into (so a few turns can take several seconds, but you must never exhaust the pool).

## 3. The engine & a key structural insight
- I have an **exact standalone re-implementation of the game engine** (`sim.py`): **0.03 ms/step**,
  fully deterministic. The only thing it can't predict is future comet spawns (hidden by design).
- **KEY INSIGHT:** because the engine is exact and cheap, the *only* approximation when I "look ahead"
  (roll out future turns) is the **opponent's policy** (what the enemy will do). Dynamics are free
  and exact. So "a fast + accurate forward model" really reduces to "a fast + accurate **opponent
  model** + a good **position evaluation** (value function)."
- **Forensics on the #1 bot (Jake):** the optimal policy is **SPARSE** — Jake fires from only ~**0.63
  planets/turn** on average, whereas the naive baseline ("producer", below) fires from ~**6.6
  planets/turn**. So the per-turn decision is really "**pick the few decisive strikes** (often
  none/HOLD)", not "allocate all my ships everywhere". This makes the action space far more
  searchable than it first looks.

## 4. What I've built (the stack)
1. **"Producer" (baseline / clone class):** a hand-built flow-planner bot (~10.5 ms/call). It's the
   *majority bot class on the ladder* (~silver). It over-commits (fires 6.6 planets/turn). My value
   net and search are calibrated against it as the opponent model.
2. **Value net (`value_mlp_v3`):** a small MLP, 36 aggregate board features → P(win). AUC 0.907,
   0.034 ms/eval. Trained on producer self-play outcomes. Used as the **leaf evaluation** of rollouts.
3. **Policy net (strong-BC):** small net (per-source target-softmax + a ship-size head), ~2.2 ms
   vectorized. **Behaviour-cloned from 3,830 scraped real ladder games where BOTH players were ≥1500
   rated** (i.e. imitating strong human/bot play). Balanced accuracy 0.667 (launch-target accuracy
   ~0.43, hold/no-op accuracy ~0.92). It can both **propose candidate actions** and act as a cheap
   **opponent model** in rollouts.
4. **`crux_v1` (my LIVE bot, the current floor):** = the producer baseline, BUT on a handful of
   *contested* 2-player turns it spends overage time doing a **deep rollout search**: it tries ~3-5
   "re-aimed" versions of the producer's plan (same launches, different targets), rolls each out ~18
   turns with **producer playing both sides**, evaluates the leaf with the value net, and commits the
   best. **Validated real-engine edge ≈ +0.05-0.08 win-rate vs the clone class.** Holds ~silver.
5. **`pcrux_v1` (my NEW candidate):** same as crux, but the candidate set is expanded to include
   **M≈8 actions SAMPLED from the strong policy** (plus HOLD), all judged by the same accurate
   producer-rollout. The policy proposes **sparse-strike actions that crux's "re-aim" trick cannot
   express**. Early real-engine gate (see results) is positive.
6. **Simulated-annealing (SA) action optimizer:** a general combinatorial search over the launch-set
   (add/remove/retarget/resize/hold), warm-started from the producer plan. **Validated +0.18 in SIM**
   over crux's fixed candidates — but it hit "THE WALL" (below).

## 5. The three lessons that dominate everything
- **(A) THE WALL — search needs a fast *accurate* model, and I don't have one.** SA finds great
  actions IF the rollout uses the accurate-but-slow producer (0.36 s/eval → only ~3 evals/turn,
  ~11 s for a full SA, far too slow for both inference and large-scale self-play). If SA instead uses
  the *cheap* policy as the rollout model, **SA exploits the policy's errors** — it finds actions that
  the weak model over-rates but that are actually bad. Using the value net at 1-ply is cheap but
  **degenerate** (it over-commits ships). So: accurate=too slow, cheap=exploitable.
  - **My current fix:** don't let the cheap model *choose*. Let the **policy only PROPOSE** candidates
    (on-distribution samples), and let the **accurate producer-rollout DISPOSE** (pick the best). On-
    policy proposals + accurate judge → no exploitation. This is what `pcrux_v1` does.
- **(B) SIM GATES OVERESTIMATE BY ~3×.** Any evaluation that scores an action by my *own* rollout
  (sim) inflates the edge ~3×. Proven 3 separate times: sim said my searched bot won 66-80%, the
  **real engine** said 48-58%. crux's search showed **+0.18-0.31 in sim but only +0.05 real.** So I
  trust **only** a "real-engine gate" (full games on the actual engine, both seats, vs the clone-class
  opponent) — and ultimately the **live ladder**.
- **(C) IMITATION ALONE IS NOT ENOUGH (tested).** A bot that just imitates ≥1500 players plateaus
  *below* teacher level (classic compounding-error / distribution-shift problem). Strong behaviour
  cloning is only a **gen-0 bootstrap**. The lift to actually beat 1500 must come from **search
  (lookahead policy improvement)** and a **learning loop (expert iteration / self-play retraining)**.

## 6. Results so far (the numbers)
- Strong policy: balanced acc **0.667** (vs producer-cloned policy 0.653).
- `pcrux` candidate test (sim judge, weak policy): adding policy-sampled candidates lifted the best
  action by **+0.313** on average over crux's 3 candidates; the policy's candidate **won 10/10**
  contested states. (Sim → discount ~3×.)
- **Real-engine gate: `pcrux_v1` vs `crux_v1` = 62.5% (10/16)**, worst turn 3.65 s, zero timeouts —
  **positive on the real engine even with a placeholder/weak policy, and timing-safe.** (n=16 is
  small; confidence interval still overlaps 50%. The *strong* policy is now loaded; a larger gate is
  the immediate next step.)

## 7. My current plan (the "machine")
An **AlphaZero-adapted-to-sparse-strikes** loop:
1. **Policy** (strong-BC, gen 0) = candidate proposer + cheap opponent model.
2. **Value** (aggregate now; planned upgrade = a **spatial DeepSets/Transformer over planets** to
   capture board structure that aggregates throw away).
3. **Search** = policy proposes, accurate producer-rollout disposes (robust; not open SA).
4. **Expert-iteration loop:** sample many states → run the search ("expert") to get a better action →
   **retrain the policy to imitate the SEARCH's chosen action** (not just raw human play) → the policy
   gets stronger → it proposes better candidates and is a better opponent model → repeat. Value
   retrained on self-play outcomes. (Data-gen script is built; ~7 min/iteration of labeling on 80
   cores in principle.)
5. Deploy the best generation, gate it on the real engine, submit; keep iterating to lock.

## 8. Compute & practical constraints
- A shared 80-core / 6×16GB-GPU / 754GB-RAM server (I share it with other people's jobs, so GPU/CPU
  availability fluctuates). Plus a 20-core local box. ~5-9 days until lock.
- Submissions: I can submit aggressively to LB-test hypotheses. Only the **last two uploaded** bots
  are scored; my live `crux_v1` floor must stay protected (submit challengers as *new* slots).

---

## 9. OPEN QUESTIONS — where I want your judgment
1. **Architecture:** Is "policy-proposes / accurate-rollout-disposes" the right search, or would a
   proper **policy-prior MCTS with a value leaf and short/no rollouts** (true AlphaZero) be materially
   better here, given the sparse action space and the exact cheap engine? Beam search? Something else?
2. **The transfer gap (sim → real, ~3×):** my rollout judge uses the **producer (clone-class) as the
   opponent model**, but real ladder opponents are stronger (~1500). Is the *opponent model* the main
   reason sim over-estimates? Should the judge use the **strong policy** as the opponent, a **mixture
   /ensemble of opponents**, or a **pessimistic (minimax-ish) opponent**? How would you make the edge
   transfer to the real ladder?
3. **Where is the bottleneck — policy, value, or search depth?** I have evidence the value net's
   recovery is decent (AUC 0.907) but it's aggregate-only. Is upgrading to a **spatial value net** the
   highest-leverage move, or is it the policy / opponent model / search?
4. **Expert iteration ROI:** Realistically, how many generations of expert-iteration help before
   diminishing returns, and is it worth it within ~1 week vs. just shipping a strong one-shot search
   bot? Any known failure modes (e.g. the policy collapsing onto the producer-opponent's blind spots)?
5. **The combinatorial action:** is sampling from a learned policy enough to cover the good actions,
   or do I need an explicit combinatorial optimizer (SA/beam/ILP-style) — and if so, how to keep it
   from exploiting the model (the wall)?
6. **Hidden comets:** comets inject unpredictable shocks at fixed times. Does this meaningfully cap
   useful search horizon, or is it negligible? Should the bot reason about comet risk at all?
7. **Reality check:** the #1 bot is ~1813, the clone class ~1100, gold ~1450. Going from my +0.05 edge
   to the +0.10-0.12 needed for gold is a doubling. Is that realistic with this stack in a week, and
   what would *you* prioritize to maximize the probability of a medal?

Please be concrete and opinionated about what to do next and in what order. If you think the whole
approach is wrong, say so and propose the alternative.
