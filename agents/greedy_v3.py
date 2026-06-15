"""
Greedy empirical bot v3. Keeps v1's aggressive early expansion (which won the
early game) but adds the three things that fixed v1's late collapse:
  - verify every launch (first_collision) -> never waste a fleet on a miss
  - reinforce owned planets with incoming enemy threat
  - phase-aware sizing: expand cheap early, consolidate (bigger holds, defend,
    attack enemy core) late.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orbital import (solve_intercept, garrison_at, ships_needed, first_collision)

EPISODE = 500
LATE_FRAC = 0.55
P = {  # phase-dependent knobs
    "early": dict(reserve=0, hold=2),
    "late":  dict(reserve=8, hold=10),
}
MAX_VERIFY = 50


def _cfg_speed(config):
    if config is None: return 6.0
    if isinstance(config, dict): return config.get("shipSpeed", 6.0)
    return getattr(config, "shipSpeed", 6.0)


def _verify(src, tgt, size, planets, av, max_speed, horizon):
    sol = solve_intercept(src[2], src[3], tgt, size, av, max_speed)
    if sol is None: return None
    angle, eta, _, _ = sol
    if eta > horizon: return None
    kind, pid, tick = first_collision(src, angle, size, planets, av, max_speed,
                                      max_t=horizon + 4)
    if kind == "planet" and pid == tgt[0]:
        return angle, eta
    return None


def agent(obs, config=None):
    me = obs["player"]
    planets = obs["planets"]
    av = obs["angular_velocity"]
    step = obs.get("step", 0)
    fleets = obs.get("fleets", [])
    max_speed = _cfg_speed(config)

    remaining = EPISODE - step
    horizon = max(8, min(70, remaining))
    late = step > LATE_FRAC * EPISODE
    knob = P["late"] if late else P["early"]
    reserve, hold = knob["reserve"], knob["hold"]

    my_planets = [p for p in planets if p[1] == me and p[5] > 0]
    targets = [p for p in planets if p[1] != me]
    by_id = {p[0]: p for p in planets}
    if not my_planets:
        return []

    # ---- incoming enemy threat per owned planet ----
    threat = {p[0]: 0 for p in my_planets}
    for f in fleets:
        if f[1] == me: continue
        ff = [f[0], f[1], f[2], f[3], 0.0, 0, f[6]]
        kind, pid, tick = first_collision(ff, f[4], f[6], planets, av, max_speed,
                                          max_t=horizon)
        if kind == "planet" and pid in threat:
            threat[pid] += f[6]

    moves = []
    avail = {p[0]: int(p[5]) for p in my_planets}

    # ---- 1. DEFENSE: reinforce planets whose garrison < incoming threat ----
    for dp in my_planets:
        deficit = threat[dp[0]] - (dp[5] - 0)
        if deficit <= 0:
            continue
        # nearest owned planet with surplus sends help
        helpers = sorted([h for h in my_planets if h[0] != dp[0]],
                         key=lambda h: math.hypot(h[2]-dp[2], h[3]-dp[3]))
        for h in helpers:
            surplus = avail[h[0]] - reserve
            if surplus < 5: continue
            send = min(surplus, deficit + hold)
            v = _verify(h, dp, send, planets, av, max_speed, horizon)
            if v is None: continue
            angle, eta = v
            moves.append([h[0], angle, int(send)])
            avail[h[0]] -= send
            deficit -= send
            if deficit <= 0: break

    # ---- 2. EXPANSION/ATTACK: prescore captures, verify top, assign ----
    cands = []
    for src in my_planets:
        budget = avail[src[0]] - reserve - threat[src[0]]
        if budget < 1: continue
        for tgt in targets:
            sol = solve_intercept(src[2], src[3], tgt, max(2, int(budget)), av, max_speed)
            if sol is None: continue
            _, eta0, _, _ = sol
            if eta0 > horizon: continue
            need = ships_needed(tgt, eta0, me, margin=1)
            size = need + hold
            if size > budget: continue
            g = max(0.0, garrison_at(tgt, eta0, me))
            # value: future production gained, minus garrison paid; enemy planets
            # worth more (denial), close targets worth more (tempo)
            denial = tgt[6] * (horizon - eta0) if tgt[1] != -1 else 0
            delta = tgt[6] * (horizon - eta0) - g + 0.5 * denial
            if delta <= 0: continue
            cands.append((delta / size, src[0], tgt[0], size))

    cands.sort(reverse=True)
    taken = set(); verifies = 0
    for eff, sid, tid, size in cands:
        if verifies >= MAX_VERIFY: break
        if tid in taken or avail.get(sid, 0) - reserve < size: continue
        src = by_id[sid]; tgt = by_id[tid]
        verifies += 1
        v = _verify(src, tgt, size, planets, av, max_speed, horizon)
        if v is None: continue
        angle, eta = v
        moves.append([sid, angle, int(size)])
        avail[sid] -= size
        taken.add(tid)
    return moves
