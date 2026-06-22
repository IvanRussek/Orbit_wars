# enc2dec SPEC — LOCKED CONTRACT (single source of truth)

Every file in `orbit-wars/enc2dec/` MUST follow this spec exactly. Shapes,
names, the canonicalization, the decoder protocol, and the checkpoint schema
below are FROZEN. If you change any number here, bump `FEAT_VERSION` and update
this file in the same commit. `main.py` reads `cfg`/`flags` back from the
checkpoint and reconstructs features at this exact version.

The ONLY physics dependency is `engine.py` (vendored, bit-exact). Do NOT import
any other orbit-wars module — all of it is outdated.

```
FEAT_VERSION = 1
```

---

## 0. Capacity constants (FROZEN)

```
MAX_P        = 64     # planet token slots per game (real games 24-52 planets)
MAX_FLEETS   = 96     # in-flight fleet slots aggregated INTO planet tokens
N_PLANET_FEATS = 90   # per-planet feature width  (S3: ~90)
N_GLOBAL_FEATS = 46   # global vector width        (S3: ~46)
MAX_ENEMIES  = 3      # per-enemy accounting (seats other than `me`); 4p -> 3
SIZE_PARAM   = "log_fraction"   # send-size head: continuous log-fraction (S2)
```

Planets are placed in slots `[0, MAX_P)` in **engine slot order** (the order
they appear in `obs["planets"]` after dropping dead `id<0` rows). Slot index is
the lowest-slot tie-break key used by `first_collision` — preserve it.

---

## 1. Canonicalization (S3.a — rotate-to-canonical, NO mirror)

Removes seat/spawn dependence for free. **Rotation only** — a mirror reverses the
orbit direction (`angular_velocity` sign) and breaks physics. NEVER mirror.

Procedure, applied to EVERY (state, action) pair before featurization:

1. Compute the observing player's **home angle** `phi`:
   `phi = atan2(home_y - 50, home_x - 50)` where `home` is the player's planet
   with the **largest initial production** (deterministic tie-break: smallest
   id). Home is identified from `obs["initial_planets"]` filtered to owner==me;
   if none owned at this step, fall back to the player's current planet of max
   production, else `phi=0`.
2. Rotation angle `theta = CANON_HOME_ANGLE - phi`, with
   `CANON_HOME_ANGLE = 0.0` (home sector rotated onto +x axis).
3. Rotate about the sun center `(50,50)`:
   - planet/fleet positions: `(x,y) -> R(theta)·(x-50,y-50) + (50,50)`
   - fleet headings `angle -> angle + theta`  (wrap to `[-pi, pi]`)
   - `angular_velocity` is UNCHANGED (rotation preserves spin direction).
4. Orbital phases derived from positions are automatically consistent because
   positions rotate rigidly about the same center.

`theta` is stored on the example and on the action so the decoder's emitted
angle can be **un-rotated** at deploy: `emit_angle = canon_angle - theta`.

**Rotation augmentation (S2, Jake set ~x2.7):** add random extra rotations by
`k * (2*pi / n_players)` (a board symmetry of the spawn ring) PLUS small jitter;
re-derive `theta`. Only whole-board rigid rotations about center. NEVER mirror.

---

## 2. Per-planet feature tensor (FROZEN) — shape `[MAX_P, 90]`

Built per planet slot. Coords are POST-canonicalization. Distances/positions are
in board units (0..100); the model recomputes pairwise geometry in-attention
(S3.c) — we do NOT store a dense PxP tensor. Padding slots (dead) are all-zero
and masked out (see masks). Names are the locked column order `[0..89]`:

```
# --- identity / ownership (relative to observer `me`) ---  [0..7]
 0  is_alive            1 if real planet, else 0
 1  own_mine            owner == me
 2  own_enemy           owner is an enemy seat (>=0, != me)
 3  own_neutral         owner == -1
 4  own_dead            (reserved; 0 for alive)
 5  enemy_idx_0         this enemy == relative-enemy slot 0  (per-enemy, S4)
 6  enemy_idx_1         this enemy == relative-enemy slot 1
 7  enemy_idx_2         this enemy == relative-enemy slot 2

# --- geometry (canonical frame) ---                         [8..19]
 8  x_norm              (x-50)/50      in ~[-1,1]
 9  y_norm              (y-50)/50
10  radius_norm         radius / 5.0
11  orb_radius_norm     hypot(x-50,y-50)/50
12  is_orbital          is_orbital(x,y,radius)
13  orbit_cos           cos(current orbital phase a)         (a=atan2(y-50,x-50))
14  orbit_sin           sin(current orbital phase a)
15  ang_vel_signed      angular_velocity * 100   (spin rate, sign = direction)
16  dist_to_sun_edge    (orb_radius - SUN_RADIUS)/50
17  tangential_speed    |angular_velocity| * orb_radius      (units/tick)
18  sector_cos          cos(phase) (dup of 13 kept for head stability)  # reserved
19  sector_sin          sin(phase)                                       # reserved

# --- economy ---                                            [20..29]
20  ships_log           log1p(ships)
21  ships_norm          ships / 100.0   (clipped at ~ /100)
22  production          production
23  prod_log            log1p(production)
24  garrison_frac       ships / (ships + 1)    (saturating occupancy proxy)
25  is_capturable_cheap 1 if ships < 5
26  prod_rank_norm      rank of production among alive planets / MAX_P
27  ships_rank_norm     rank of ships among alive planets / MAX_P
28  growth_10           production * 10 / 100  (10-tick reinforcement, norm)
29  is_high_value       (production >= 4)

# --- PHYSICALLY-ACCURATE THREATS (S3.b) ---                 [30..59]
#   Every in-flight fleet is driven through engine.first_collision_batch to the
#   planet it ACTUALLY hits; per target planet we aggregate by arrival time.
30  inc_friendly_ships_log    log1p(sum friendly ships inbound, hit==this)
31  inc_enemy_ships_log       log1p(sum enemy ships inbound, hit==this)
32  inc_friendly_count        # friendly fleets inbound (norm /8)
33  inc_enemy_count           # enemy fleets inbound (norm /8)
34  nearest_friendly_eta      min friendly arrival tick /50 (1.0 if none)
35  nearest_enemy_eta         min enemy arrival tick /50 (1.0 if none)
36  net_inbound_log           sign*log1p(|friendly-enemy| inbound ships)
37  enemy0_inc_ships_log      inbound enemy ships from enemy slot 0 (per-enemy)
38  enemy1_inc_ships_log      inbound enemy ships from enemy slot 1
39  enemy2_inc_ships_log      inbound enemy ships from enemy slot 2
40  enemy0_nearest_eta        nearest enemy-0 arrival /50
41  enemy1_nearest_eta        nearest enemy-1 arrival /50
42  enemy2_nearest_eta        nearest enemy-2 arrival /50
43  will_flip_to_enemy        predicted owner flips to enemy before any relief
44  will_flip_to_me           predicted owner flips to me
45  garrison_at_first_enemy   future garrison_at(nearest enemy eta) /100
46  garrison_at_first_friend  future garrison_at(nearest friendly eta) /100
47  threat_margin             (defense - max single enemy wave) /100
48  contested                 (inc_friendly>0 AND inc_enemy>0)
49  under_attack              inc_enemy_ships > current ships
50  reinforce_needed_log      log1p(max(0, projected_enemy - defense))
51  surplus_ships_log         log1p(max(0, ships - max_inbound_enemy))
52  time_to_loss              nearest_enemy_eta if under_attack else 1.0
53  inbound_from_me_log       log1p(my own fleets already inbound here)
54  net_after_arrivals        (ships + friendly_inc - enemy_inc)/100
55  any_inbound               (inc_friendly_count+inc_enemy_count)>0
56  threats_resolved_eta      max arrival tick among inbound /50
57  is_frontier               nearest enemy planet within ~25 units (computed)
58  reserved_threat_0         0   # reserved headroom
59  reserved_threat_1         0   # reserved headroom

# --- SOURCE-SIDE launch affordances (for "pick source") ---  [60..71]
60  is_valid_source           own_mine AND ships >= 2
61  launchable_ships_log      log1p(max(0, ships-1))
62  src_speed_full            fleet_speed(ships) / 6.0
63  n_reachable_targets_norm  # planets reachable (no-sun-cross) / MAX_P
64  nearest_enemy_planet_eta  min eta to any enemy planet /50 (1.0 if none)
65  nearest_neutral_eta       min eta to any neutral planet /50
66  nearest_my_planet_eta     min eta to any other of my planets /50
67  best_capture_value        best (prod / ships_needed) reachable target, norm
68  outbound_pressure         my inbound-from-here load proxy (norm)
69  src_frontier              same as is_frontier for own planets
70  reserved_src_0            0
71  reserved_src_1            0

# --- TARGET-SIDE affordances (for "pick target") ---         [72..83]
72  is_valid_target           is_alive AND owner != me (capture) OR own (reinforce)
73  capture_cost_log          log1p(ships_needed at a nominal mid eta)
74  capture_value             production / max(1, capture_cost) , norm
75  is_enemy_target           own_enemy
76  is_neutral_target         own_neutral
77  is_reinforce_target       own_mine AND under_attack
78  eta_from_home_norm        eta from observer home planet /50
79  enemy_homeworld           production==max enemy prod (HQ proxy)
80  defended_score            (ships + production*nearest_friend_eta)/100
81  strategic_centrality      1 - orb_radius_norm  (central planets weighted)
82  reserved_tgt_0            0
83  reserved_tgt_1            0

# --- reserved headroom (S3 "~90 slots reserved") ---         [84..89]
84  reserved_0   0
85  reserved_1   0
86  reserved_2   0
87  reserved_3   0
88  reserved_4   0
89  reserved_5   0
```

All log features use `log1p`. All `*_eta` features default to `1.0` (≈50 ticks)
when no such fleet exists. Reserved slots are zeros today; fill them by bumping
`FEAT_VERSION`. The threat block (30..57) is the only physics-driven part — it
MUST be produced via `engine.first_collision_batch` and validated bit-exact
against `engine.first_collision` before any speed optimization ships.

---

## 3. Global feature vector (FROZEN) — shape `[46]`

```
# --- clock / format ---                          [0..5]
 0  step_norm            step / 500
 1  steps_remaining      (500-step)/500
 2  is_2p                n_players == 2
 3  is_4p                n_players == 4
 4  n_players_norm       n_players / 4
 5  late_game            step > 350

# --- my standing ---                             [6..15]
 6  my_planets_norm      #my planets / MAX_P
 7  my_ships_log         log1p(sum my garrison ships)
 8  my_prod_log          log1p(sum my production)
 9  my_fleets_log        log1p(#my in-flight fleets)
10  my_inflight_log      log1p(my in-flight ships)
11  my_score_log         log1p(my garrison + in-flight)
12  my_share_planets     my planets / total alive planets
13  my_share_prod        my prod / total prod
14  my_share_ships       my ships / total ships
15  my_rank_norm         my score rank among players /4

# --- per-enemy standing (3 enemies; zero-padded in 2p) ---  [16..36]
16  e0_planets_norm      enemy-0 planet share
17  e0_ships_log
18  e0_prod_log
19  e0_score_log
20  e0_alive             enemy-0 still in game
21  e0_score_ratio       e0 score / my score (clipped)
22  e1_planets_norm
23  e1_ships_log
24  e1_prod_log
25  e1_score_log
26  e1_alive
27  e1_score_ratio
28  e2_planets_norm
29  e2_ships_log
30  e2_prod_log
31  e2_score_log
32  e2_alive
33  e2_score_ratio
34  strongest_enemy_ratio   max enemy score / my score
35  n_alive_enemies_norm    #alive enemies /3
36  i_am_leader             my score == max score

# --- board aggregates ---                        [37..45]
37  neutral_planets_norm    #neutral / MAX_P
38  total_planets_norm      #alive / MAX_P
39  contested_planets_norm  #contested / MAX_P
40  total_inflight_log      log1p(all in-flight ships)
41  av_signed               angular_velocity * 100
42  mean_prod_norm          mean production / 6
43  board_ship_log          log1p(total garrison ships)
44  early_game              step < 100
45  reserved_global_0       0
```

`my_*` standing is always the canonical observer. Enemy slots `e0,e1,e2` are
assigned by a FROZEN ordering: **ascending seat distance** from `me`, i.e. for
observer seat `me` in an `n`-player game, enemy slot `k` = seat
`(me + 1 + k) mod n` for the first `(n-1)` enemies, remaining slots zero-padded.
This same ordering defines the `enemy_idx_*` planet features (5..7) and the
per-enemy threat columns (37..42 in the planet block).

---

## 4. Mask tensors (FROZEN)

Three boolean masks per example, each length `MAX_P`:

```
alive_mask   [MAX_P]  : planet slot is a real (alive) planet
source_mask  [MAX_P]  : alive AND owner==me AND ships>=2   (legal "from")
target_mask  [MAX_P]  : alive AND (owner!=me OR under reinforce)  (legal "to")
```

Plus the decoder STOP token, modeled as an extra logit appended to the
source-selection head (index `MAX_P`). So the source head emits `MAX_P+1`
logits; index `MAX_P` == STOP. Target head emits `MAX_P` logits.

Masks are applied as additive `-inf` on illegal logits BEFORE softmax/argmax.
At deploy, a chosen source must remain legal AFTER the ships already committed
earlier this turn are subtracted from its garrison (running-garrison check).

---

## 5. Autoregressive decoder protocol (FROZEN)

A turn is a coherent multi-launch PLAN. Each launch is emitted as a 3-token
sequence, conditioned on launches already chosen THIS turn:

```
per launch:   SOURCE  ->  TARGET  ->  SIZE
turn ends:    SOURCE == STOP
```

Token-by-token:

1. **SOURCE** — argmax over `source_logits[MAX_P+1]` with `source_mask` applied
   (+ running-garrison legality). If argmax == STOP index (`MAX_P`) → end turn.
   STOP logit is shifted by `stop_bias` (S8 aggression lever, §7).
2. **TARGET** — argmax over `target_logits[MAX_P]` with `target_mask` applied,
   conditioned on the chosen source token.
3. **SIZE** — the size head outputs a **log-fraction** parameter (S2,
   `SIZE_PARAM="log_fraction"`): a scalar `u` in [0,1] (after sigmoid). The
   launched ship count is
   `ships = clamp( round( garrison_remaining * frac ), 1, garrison_remaining )`
   where `frac = sigmoid_logit -> fraction` mapped through the log-fraction
   parametrization: `frac = exp(LOG_FRAC_MIN + u*(0 - LOG_FRAC_MIN))`,
   `LOG_FRAC_MIN = log(0.02)` (so frac ∈ [~0.02, 1.0], log-uniform — matches the
   log-normal size distribution S2). The chosen `ships` is subtracted from the
   running garrison of that source.
4. The decoder loops to step 1 with the updated running garrison until STOP or a
   hard cap `MAX_LAUNCHES_PER_TURN = MAX_P` is reached (safety floor).

Angle is NOT predicted. Given (source, target, ships) the launch angle is solved
exactly by `engine.solve_intercept(src_x, src_y, target_row, ships, av)` then
**un-rotated** by `-theta` (canonicalization). If `solve_intercept` returns
`None` (unreachable / crosses sun) the launch is dropped and the decoder
proceeds (the engine would drop it anyway).

### Training: canonical launch ORDER (FROZEN)

Each ground-truth turn has 0..N launches `[[src,angle,ships],...]` in the
recorded engine order. For teacher-forcing we re-order them into a CANONICAL
sequence so the autoregressive target is deterministic:

```
SORT KEY (descending priority):
  1. ships          DESCENDING   (biggest launches first)
  2. source planet id ASCENDING  (tie-break)
  3. target planet id ASCENDING  (tie-break; target inferred via first_collision)
```

The target planet of each recorded launch is recovered by
`engine.first_collision(src, angle, ships, planets, av)` → impact planet id
(kind=='planet'); launches that hit sun/oob/none are kept with target = the
nearest reachable planet by `solve_intercept` or dropped if none (they are noise
the engine discarded). The recovered (source_slot, target_slot, ships) triples,
in canonical order, followed by a STOP token, are the decoder labels.

The SIZE label is the achieved fraction `ships / garrison_at_launch_time`,
inverted through the log-fraction map to the `u`-target for an MSE/BCE term.

---

## 6. Model & checkpoint schema (FROZEN)

Encoder-decoder transformer, pre-norm, GELU, ~10.5M params.

```
d_model   = 256
nhead     = 8
enc_layers = 6        # encoder blocks over planet tokens + global (as a token)
dec_layers = 4        # decoder blocks (autoregressive over launch tokens)
ffn_mult  = 4         # FFN hidden = 4*d_model = 1024
dropout   = 0.1 (train) / 0.0 (eval)
```

Token construction: each planet → `Linear(90 -> 256)`; global vector →
`Linear(46 -> 256)` as one extra "global" encoder token (so encoder sees
`MAX_P+1` tokens). Encoder is bidirectional self-attention (alive_mask gates
planet tokens). Decoder cross-attends to encoder memory; source/target heads are
**pointer heads** (dot-product of a decoder query against per-planet encoder
embeddings → `[MAX_P]` logits) so they generalize across planet counts. STOP is
a learned vector appended to the source pointer candidates. SIZE head is a small
MLP `Linear(256 -> 64) -> GELU -> Linear(64 -> 1)`.

This sizing lands at ~10.5M params (verify in the net module's `__init__` print).

### Checkpoint dict (FROZEN — `main.py` reads this back)

```python
ckpt = {
  "state": <cpu state_dict>,              # net.state_dict() moved to CPU
  "cfg": {
     "d_model": 256, "enc_layers": 6, "dec_layers": 4, "nhead": 8,
     "ffn_mult": 4,
     "MAX_P": 64, "MAX_FLEETS": 96,
     "n_planet_feats": 90, "n_global_feats": 46,
     "feat_version": 1,
  },
  "flags": {
     "per_enemy": True,          # per-enemy accounting active
     "autoreg": True,            # autoregressive decoder (vs independent heads)
     "decoder": True,            # encoder-decoder (not encoder-only)
     "num_size_bins": 0,         # 0 == continuous log_fraction head (SIZE_PARAM)
     "size_param": "log_fraction",
     "stop_bias": 1.5,           # DEPLOY default aggression (S8 knee ~1.0-1.5)
     "proactive": False,         # S10: proactivity OFF in submit (hurts 4p)
     "deterministic": True,      # argmax, no sampling
     "max_enemies": 3,
     "canon_home_angle": 0.0,
  },
  "meta": {                      # optional, non-load-bearing
     "epoch": 16, "selected_by": "matches", "loss": 1.10,
     "git": "<sha>", "trained_on": "strong_1500",
  },
}
```

`main.py` MUST: set OMP/MKL/OPENBLAS threads=1 BEFORE `import torch`;
`torch.set_grad_enabled(False)`; `torch.set_num_threads(1)`; `net.eval()`;
read `cfg`+`flags`, rebuild the net, load `state`, and reconstruct features at
`feat_version`. If `feat_version` mismatches the code → hard error (never
silently make zero moves — S10 trap). Verify a full CPU game in BOTH 2p and 4p
before packaging. `stop_bias` is read from `flags` but overridable by a deploy
env/arg for the S8 sweep.

---

## 7. Aggression lever (S8) — `stop_bias`

Single post-hoc scalar added to the STOP logit in the source head. Higher
`stop_bias` does NOT raise STOP probability — by convention we SUBTRACT it from
STOP (or add to all non-STOP), so higher = more aggressive = more launches/turn.

```
effective_stop_logit = raw_stop_logit - stop_bias
```

Knee is sharp around `1.0` (below ≈ silent, ~0.04 launches/turn); `1.0→1.5`
ramps to ~3-4 launches/turn. DEPLOY default `1.5`. Compare checkpoints ONLY at
aggression `1.0–1.5` (rankings invert at low aggression). Tuned AFTER training;
never baked into weights.

---

## 8. Action emission format (FROZEN)

The agent returns a list of `[from_planet_id, angle_rad, ships_int]` rows,
processed left-to-right by the engine. enc2dec emits them in the decoder's
autoregressive order (canonical = descending ships). Each row:

```
from_planet_id : int  engine planet id of the chosen source (NOT slot index)
angle_rad      : float  un-rotated solve_intercept angle (canon_angle - theta)
ships          : int  >=1, <= running garrison at emission time
```

Illegal/dropped launches are simply not emitted. `[]` == noop turn (model chose
STOP immediately). ALWAYS assert (in validation) that `launched > 0` for both
sides over a game when comparing strength (S7 trap).

---

## 9. Validation invariants (S7/S10) every harness MUST honor

- **Bundle isolation**: each agent loaded in its OWN process / unique module
  name; purge shared engine modules between loads. A second naive import reuses
  the first agent's cached feature logic → silent 0 moves → false wins.
- **assert launched>0** for BOTH sides per game.
- Compare vs STRONG (best shipped bot, 3 strongest foreign kernels, an old RL
  agent, and our own checkpoints head-to-head) in BOTH 2p and 4p, fixed seeds,
  enough games (spawn luck dominates small N).
- **Select by MATCHES, not loss** (S5/S6; their peak was epoch 16, not lowest
  loss).
- Package as a single `.tar.gz` (Kaggle 504s on many files); verify a full CPU
  game in both formats post-package.
```
