"""
BC policy bot. For each (src,target) pair it scores P(launch) with the trained
LightGBM classifier, then launches the highest-prob pairs (ships from the
regressor), respecting budget + one-fleet-per-target + first_collision verify.

Model paths via env ORBIT_BC_PREFIX (default bc_data/bc_all).
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import lightgbm as lgb
from orbital import solve_intercept, first_collision, ships_needed, garrison_at, \
    is_orbital, CENTER

_PREFIX = os.environ.get("ORBIT_BC_PREFIX", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bc_data", "bc_all"))
_CLF = lgb.Booster(model_file=_PREFIX + "_clf.txt")
_REG = lgb.Booster(model_file=_PREFIX + "_reg.txt")
THRESH = float(os.environ.get("ORBIT_BC_THRESH", "0.5"))


def _cfg_speed(config):
    if config is None: return 6.0
    if isinstance(config, dict): return config.get("shipSpeed", 6.0)
    return getattr(config, "shipSpeed", 6.0)


def _global_feats(planets, fleets, me, step):
    my = [p for p in planets if p[1] == me]
    en = [p for p in planets if p[1] != me and p[1] != -1]
    g = dict(step_frac=step/500.0, my_planets=len(my), my_ships=sum(p[5] for p in my),
             my_prod=sum(p[6] for p in my), en_planets=len(en),
             en_ships=sum(p[5] for p in en),
             n_my_fleets=sum(1 for f in fleets if f[1] == me),
             n_en_fleets=sum(1 for f in fleets if f[1] != me))
    g["ship_ratio"] = g["my_ships"] / max(1.0, g["en_ships"])
    return g


def _pair_row(src, tgt, g, av, ms):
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


def agent(obs, config=None):
    me = obs["player"]; planets = obs["planets"]; av = obs["angular_velocity"]
    step = obs.get("step", 0); fleets = obs.get("fleets", [])
    ms = _cfg_speed(config)
    my = [p for p in planets if p[1] == me and p[5] > 0]
    targets = [p for p in planets if p[1] != me]
    if not my or not targets: return []
    g = _global_feats(planets, fleets, me, step)

    rows, meta = [], []
    for src in my:
        for tgt in targets:
            r = _pair_row(src, tgt, g, av, ms)
            if r is None: continue
            row, angle, eta, need = r
            rows.append(row); meta.append((src[0], tgt[0], angle, eta, need))
    if not rows: return []
    probs = _CLF.predict(np.array(rows, dtype=np.float32))
    ships_pred = _REG.predict(np.array(rows, dtype=np.float32))

    order = np.argsort(-probs)
    avail = {p[0]: int(p[5]) for p in my}
    by_id = {p[0]: p for p in planets}
    moves, taken = [], set()
    for i in order:
        if probs[i] < THRESH: break
        sid, tid, angle, eta, need = meta[i]
        if tid in taken: continue
        size = int(max(need, round(ships_pred[i])))
        if size < 1 or avail.get(sid, 0) < size: continue
        src = by_id[sid]; tgt = by_id[tid]
        # re-solve at chosen size + verify
        sol = solve_intercept(src[2], src[3], tgt, size, av, ms)
        if sol is None: continue
        ang2, eta2, _, _ = sol
        kind, pid, _ = first_collision(src, ang2, size, planets, av, ms, max_t=int(eta2)+8)
        if kind != "planet" or pid != tid: continue
        moves.append([sid, ang2, size]); avail[sid] -= size; taken.add(tid)
    return moves
