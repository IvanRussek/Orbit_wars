"""
Greedy empirical bot v4. v3 expanded but got conquered (6->1 planets) because
reserve=0 stripped planets bare. v4:
  - DEFENSE FIRST: for every owned planet, compute incoming enemy ships at their
    arrival; if garrison-at-arrival < incoming, reinforce from nearest planets.
  - prod-scaled holds: captured planets keep enough to defend AND re-expand.
  - frontier reserve: planets keep a garrison floor; expand with the surplus.
Tunables live in KNOBS so the sweep can search them.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orbital import solve_intercept, garrison_at, ships_needed, first_collision

EPISODE = 500
KNOBS = dict(
    reserve=3,        # ship floor kept on every planet
    hold_base=4,      # min extra ships left on a captured planet
    hold_prod=3.0,    # + this * target.production
    horizon=70,
    eta_penalty=0.0,  # extra preference for short-ETA captures
    max_verify=60,
)


def _cfg_speed(config):
    if config is None: return 6.0
    if isinstance(config, dict): return config.get("shipSpeed", 6.0)
    return getattr(config, "shipSpeed", 6.0)


def _verify(src, tgt, size, planets, av, ms, horizon):
    sol = solve_intercept(src[2], src[3], tgt, size, av, ms)
    if sol is None: return None
    angle, eta, _, _ = sol
    if eta > horizon: return None
    kind, pid, _ = first_collision(src, angle, size, planets, av, ms, max_t=horizon + 4)
    return (angle, eta) if (kind == "planet" and pid == tgt[0]) else None


def agent(obs, config=None, K=None):
    K = K or KNOBS
    me = obs["player"]
    planets = obs["planets"]
    av = obs["angular_velocity"]
    step = obs.get("step", 0)
    fleets = obs.get("fleets", [])
    ms = _cfg_speed(config)
    horizon = max(8, min(K["horizon"], EPISODE - step))

    my_planets = [p for p in planets if p[1] == me and p[5] > 0]
    targets = [p for p in planets if p[1] != me]
    by_id = {p[0]: p for p in planets}
    if not my_planets:
        return []

    # ---- incoming enemy threat (ships, arrival tick) per owned planet ----
    threat = {p[0]: [] for p in my_planets}  # list of (ships, eta)
    for f in fleets:
        if f[1] == me: continue
        ff = [f[0], f[1], f[2], f[3], 0.0, 0, f[6]]
        kind, pid, tick = first_collision(ff, f[4], f[6], planets, av, ms, max_t=horizon)
        if kind == "planet" and pid in threat:
            threat[pid].append((f[6], tick))

    avail = {p[0]: int(p[5]) for p in my_planets}
    moves = []

    # ---- 1. DEFENSE: ensure each threatened planet survives ----
    for dp in my_planets:
        thr = threat[dp[0]]
        if not thr: continue
        # worst case: garrison at the earliest big arrival vs cumulative incoming
        thr.sort(key=lambda x: x[1])
        incoming = sum(s for s, _ in thr)
        eta_hit = thr[0][1]
        garrison_then = dp[5] + dp[6] * eta_hit  # grows by production
        deficit = incoming - garrison_then + 2
        if deficit <= 0: continue
        helpers = sorted([h for h in my_planets if h[0] != dp[0] and not threat[h[0]]],
                         key=lambda h: math.hypot(h[2]-dp[2], h[3]-dp[3]))
        for h in helpers:
            spare = avail[h[0]] - K["reserve"]
            if spare < 3: continue
            send = min(spare, deficit)
            v = _verify(h, dp, send, planets, av, ms, horizon)
            if v is None: continue
            moves.append([h[0], v[0], int(send)])
            avail[h[0]] -= send
            deficit -= send
            if deficit <= 0: break

    # ---- 2. EXPANSION/ATTACK ----
    cands = []
    for src in my_planets:
        budget = avail[src[0]] - K["reserve"]
        if budget < 1: continue
        for tgt in targets:
            sol = solve_intercept(src[2], src[3], tgt, max(2, int(budget)), av, ms)
            if sol is None: continue
            _, eta0, _, _ = sol
            if eta0 > horizon: continue
            need = ships_needed(tgt, eta0, me, margin=1)
            hold = int(K["hold_base"] + K["hold_prod"] * tgt[6])
            size = need + hold
            if size > budget: continue
            g = max(0.0, garrison_at(tgt, eta0, me))
            denial = tgt[6] * (horizon - eta0) if tgt[1] != -1 else 0
            delta = tgt[6] * (horizon - eta0) - g + 0.5 * denial - K["eta_penalty"] * eta0
            if delta <= 0: continue
            cands.append((delta / size, src[0], tgt[0], size))

    cands.sort(reverse=True)
    taken = set(); verifies = 0
    for eff, sid, tid, size in cands:
        if verifies >= K["max_verify"]: break
        if tid in taken or avail.get(sid, 0) - K["reserve"] < size: continue
        verifies += 1
        v = _verify(by_id[sid], by_id[tid], size, planets, av, ms, horizon)
        if v is None: continue
        moves.append([sid, v[0], int(size)])
        avail[sid] -= size
        taken.add(tid)
    return moves
