"""Shared, dependency-free feature extraction for Orbit Wars policies.
Used by the LightGBM BC bot, the torch BC-MLP, and PPO. Keep FEATS order
in sync with featurize_bc.py."""
import math
from orbital import solve_intercept, ships_needed, garrison_at, is_orbital, CENTER

FEATS = [
    "eta", "ships_needed", "dist", "tgt_ships", "tgt_prod", "tgt_is_enemy",
    "tgt_is_orbital", "delta", "src_ships", "src_prod", "src_is_orbital",
    "src_r", "tgt_r", "budget_frac", "step_frac", "my_planets", "my_ships",
    "my_prod", "en_planets", "en_ships", "ship_ratio", "n_my_fleets",
    "n_en_fleets", "tgt_dist_center",
]
N_GLOBAL = 9  # global feats used by the value head (subset, state-level)


def cfg_speed(config):
    if config is None: return 6.0
    if isinstance(config, dict): return config.get("shipSpeed", 6.0)
    return getattr(config, "shipSpeed", 6.0)


def global_feats(planets, fleets, me, step):
    my = [p for p in planets if p[1] == me]
    en = [p for p in planets if p[1] != me and p[1] != -1]
    g = dict(step_frac=step/500.0, my_planets=len(my), my_ships=sum(p[5] for p in my),
             my_prod=sum(p[6] for p in my), en_planets=len(en),
             en_ships=sum(p[5] for p in en),
             n_my_fleets=sum(1 for f in fleets if f[1] == me),
             n_en_fleets=sum(1 for f in fleets if f[1] != me))
    g["ship_ratio"] = g["my_ships"] / max(1.0, g["en_ships"])
    return g


def state_vector(g):
    """State-level vector for the value head."""
    return [g["step_frac"], g["my_planets"], g["my_ships"], g["my_prod"],
            g["en_planets"], g["en_ships"], g["ship_ratio"],
            g["n_my_fleets"], g["n_en_fleets"]]


def pair_row(src, tgt, g, av, ms):
    """24-dim feature row for a (src,target) candidate. Returns (row, angle, eta, need)."""
    size = max(2, int(src[5]))
    sol = solve_intercept(src[2], src[3], tgt, size, av, ms)
    if sol is None: return None
    angle, eta, _, _ = sol
    need = ships_needed(tgt, eta, src[1], margin=1)
    gar = max(0.0, garrison_at(tgt, eta, src[1]))
    delta = tgt[6] * max(0, 70 - eta) - gar
    row = [eta, need, math.hypot(tgt[2]-src[2], tgt[3]-src[3]), tgt[5], tgt[6],
           1.0 if tgt[1] != -1 else 0.0,
           1.0 if is_orbital(tgt[2], tgt[3], tgt[4]) else 0.0, delta,
           src[5], src[6], 1.0 if is_orbital(src[2], src[3], src[4]) else 0.0,
           src[4], tgt[4], min(1.0, need/max(1.0, src[5])), g["step_frac"],
           g["my_planets"], g["my_ships"], g["my_prod"], g["en_planets"],
           g["en_ships"], g["ship_ratio"], g["n_my_fleets"], g["n_en_fleets"],
           math.hypot(tgt[2]-CENTER, tgt[3]-CENTER)]
    return row, angle, eta, need


def candidates(obs, me, config=None):
    """Enumerate (src,target) candidates with features. Returns (rows, meta, av, ms)
    where meta[i]=(src_id, tgt_id, angle, eta, need)."""
    planets = obs["planets"]; av = obs["angular_velocity"]
    step = obs.get("step", 0); fleets = obs.get("fleets", [])
    ms = cfg_speed(config)
    my = [p for p in planets if p[1] == me and p[5] > 0]
    targets = [p for p in planets if p[1] != me]
    if not my or not targets:
        return [], [], av, ms, None
    g = global_feats(planets, fleets, me, step)
    rows, meta = [], []
    for src in my:
        for tgt in targets:
            r = pair_row(src, tgt, g, av, ms)
            if r is None: continue
            row, angle, eta, need = r
            rows.append(row); meta.append((src[0], tgt[0], angle, eta, need))
    return rows, meta, av, ms, g
