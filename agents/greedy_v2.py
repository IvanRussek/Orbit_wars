"""
Greedy empirical bot v2. Fixes v2's collapse: (1) predict-and-verify every
launch with the engine's exact collision rules so we never waste a fleet on a
missed intercept, (2) size fleets to LEAVE a defensible garrison, (3) keep a
per-planet reserve, (4) expand early / consolidate late.

Speed-safe: prescore all (src,tgt) cheaply by analytical Delta, then verify
(O(horizon*planets)) only the top candidates until fleets are assigned.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orbital import (solve_intercept, garrison_at, ships_needed, first_collision,
                     fleet_speed)

EPISODE = 500
# tunables
HOLD = 6          # extra ships to leave on a captured planet (defensibility)
RESERVE = 4       # ships never launched from a planet (base garrison)
LATE_FRAC = 0.62  # after this fraction of the game, consolidate
LATE_RESERVE = 30 # higher reserve late so planets can defend
MAX_VERIFY = 40   # cap verify calls / step for the 1s budget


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
    fleets = obs.get("fleets", [])
    max_speed = _cfg_speed(config)

    remaining = EPISODE - step
    horizon = max(8, min(60, remaining))
    late = step > LATE_FRAC * EPISODE
    reserve = LATE_RESERVE if late else RESERVE

    my_planets = [p for p in planets if p[1] == me and p[5] > 0]
    targets = [p for p in planets if p[1] != me]
    if not my_planets or not targets:
        return []

    # ---- incoming threat per owned planet (enemy fleets heading at us) ----
    threat = {p[0]: 0 for p in my_planets}
    mine_by_id = {p[0]: p for p in my_planets}
    for f in fleets:
        if f[1] == me:
            continue
        kind, pid, tick = first_collision(
            [f[0], f[1], f[2], f[3], 0.0, 0, f[6]], f[4], f[6], planets, av,
            max_speed, max_t=horizon)
        if kind == "planet" and pid in threat:
            threat[pid] += f[6]

    # ---- prescore candidate captures (cheap, analytical Delta) ----
    cands = []
    for src in my_planets:
        budget = src[5] - reserve - threat[src[0]]   # keep reserve + defenders
        if budget < 1:
            continue
        for tgt in targets:
            # quick ETA estimate at a nominal big fleet to rank; refine later
            sol = solve_intercept(src[2], src[3], tgt, max(2, int(budget)), av, max_speed)
            if sol is None:
                continue
            _, eta0, _, _ = sol
            if eta0 > horizon:
                continue
            need = ships_needed(tgt, eta0, me, margin=1)
            size = need + HOLD
            if size > budget:
                continue
            g = max(0.0, garrison_at(tgt, eta0, me))
            delta = tgt[6] * (horizon - eta0) - g
            if delta <= 0:
                continue
            cands.append((delta / size, delta, src[0], tgt[0], size))

    cands.sort(reverse=True)

    # ---- verify top candidates & assign fleets ----
    avail = {p[0]: int(p[5]) - reserve - threat[p[0]] for p in my_planets}
    by_id = {p[0]: p for p in planets}
    moves = []
    taken = set()
    verifies = 0
    for eff, delta, sid, tid, size in cands:
        if verifies >= MAX_VERIFY:
            break
        if tid in taken or avail.get(sid, 0) < size:
            continue
        src = by_id[sid]; tgt = by_id[tid]
        # final solve at the actual size (speed depends on size)
        sol = solve_intercept(src[2], src[3], tgt, size, av, max_speed)
        if sol is None:
            continue
        angle, eta, _, _ = sol
        if eta > horizon:
            continue
        verifies += 1
        kind, hit_pid, tick = first_collision(src, angle, size, planets, av,
                                              max_speed, max_t=horizon + 4)
        if kind != "planet" or hit_pid != tid:
            continue  # would miss / hit something else -> don't waste the fleet
        moves.append([sid, angle, int(size)])
        avail[sid] -= size
        taken.add(tid)
    return moves
