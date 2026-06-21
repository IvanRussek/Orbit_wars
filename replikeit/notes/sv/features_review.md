# Featurizer review verdict (banked for next rev)

## Key insight: action space = (source, target-planet, fraction)
Launch ANGLE is computed at execution by `robust_aim`/`first_collision`
(infer.py, ppo.py), engine-exact — it already leads/intercepts moving targets.
The policy never emits an aim angle. => features that "help aiming" add little;
features that help target SELECTION are what matter.

## DO next (selection-relevant, robust_aim doesn't cover):
- **1.1 comet flag + remaining_lifetime** (is_comet from comet_planet_ids;
  lifetime from obs["comets"] paths/path_index). Strongest item — avoid
  capturing a comet about to expire. HIGH.
- **2.2 own-fleet soonest ETA** (symmetric to en_eta col16). Cheap, real
  asymmetry: "already saving" vs "won't arrive". MED.

## SKIP / downgrade:
- **1.2 av in gvec / 1.3 velocity vector**: review calls HIGH ("unlock leading")
  — WRONG. robust_aim owns leading. Residual = moving-target valuation only =
  LOW/MED. av may be ~constant across games (verify before adding = dead feat).
  If velocity added, MUST rotate (vx,vy) by canon rotation (review correct there).
- **2.3 frontier distances**: model derives via attention over token x,y. Redundant.
- **2.4 home flag**: marginal (inferable from initial_planets+prod).
- **3. 4p owner-collapse**: valid ONLY if 4p scored — confirm ranking weight first.
- **4. fleet tokens**: defer to RL (agree). Stronger reason: action can't target
  a fleet (planets only) -> no BC label. Threats already resolved fleet->planet
  in _fleet_threats. Middle ground (n_incoming_count, eta_spread) cheap+additive.

## Review MISSED:
- **labels.py collapses multi-launch to largest** per source -> BC can't split-
  launch. Bigger fidelity cap than home_flag/frontier. Action-space upgrade.
- **ms/shipSpeed not in gvec** if it varies per game (partly masked by en_eta).

## Test plan (cheap, controlled):
3M model on ORIGINAL small dataset, OLD features vs OLD+1.1+2.2. Same data/size,
only features change -> isolates feature gain. If +, rebuild best-size BC w/ new
features on big HF strong data.
