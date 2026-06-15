"""
Greedy empirical bot v1 — the "expand empirically" phase of the portfolio.

Pipeline (Dmitrii's blueprint):
  1. reframe action to (src, target, size) via orbital interception solver
  2. prescore each candidate by  V_t(action)-V_t(noop)  ~=
        prod_target*(horizon-ETA) - garrison_at_ETA      (value of a capture)
  3. greedily assign fleets by value-per-ship, one fleet per target

Fast (O(my_planets * targets), ~hundreds of ops) -> well under the 1s actTimeout.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orbital import (solve_intercept, garrison_at, ships_needed, is_orbital,
                     CENTER, fleet_speed)

EPISODE = 500


def _cfg_speed(config):
    if config is None:
        return 6.0
    if isinstance(config, dict):
        return config.get("shipSpeed", 6.0)
    return getattr(config, "shipSpeed", 6.0)


def agent(obs, config=None):
    me = obs["player"]
    planets = obs["planets"]
    av = obs["angular_velocity"]
    step = obs.get("step", 0)
    max_speed = _cfg_speed(config)

    horizon = max(8, min(60, EPISODE - step))
    my_planets = [p for p in planets if p[1] == me and p[5] > 0]
    targets = [p for p in planets if p[1] != me]
    if not my_planets or not targets:
        return []

    avail = {p[0]: int(p[5]) for p in my_planets}
    cands = []
    for src in my_planets:
        for tgt in targets:
            # two-pass solve: size affects speed affects ETA affects garrison
            guess = max(2, int(src[5]))
            sol = solve_intercept(src[2], src[3], tgt, guess, av, max_speed)
            if sol is None:
                continue
            _, eta0, _, _ = sol
            need = ships_needed(tgt, eta0, me, margin=1)
            if need < 1 or need > src[5]:
                continue
            sol = solve_intercept(src[2], src[3], tgt, need, av, max_speed)
            if sol is None:
                continue
            angle, eta, _, _ = sol
            if eta > horizon:
                continue
            g = max(0.0, garrison_at(tgt, eta, me))
            prod = tgt[6]
            delta = prod * (horizon - eta) - g      # capture value
            if delta <= 0:
                continue
            eff = delta / need                      # value per ship spent
            cands.append((eff, delta, src[0], tgt[0], angle, need))

    cands.sort(reverse=True)
    moves = []
    taken = set()
    for eff, delta, sid, tid, angle, need in cands:
        if tid in taken:
            continue
        if avail.get(sid, 0) >= need:
            moves.append([sid, angle, int(need)])
            avail[sid] -= need
            taken.add(tid)
    return moves
