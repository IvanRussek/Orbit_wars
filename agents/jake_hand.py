"""Hand-written STRUCTURAL clone of Jake Will (rank 1) -- NOT a producer graft,
NOT an ML model. A standalone deterministic heuristic reproducing his measured
policy (jake_gap forensics):
  - enemy-PRODUCTION priority targeting (Jake 78% enemy vs producer 65% neutral)
  - STREAM-COMMITMENT: count my inbound mass toward a target's defence so
    successive waves combine; commit at the BARE capture floor (no beta over-pad)
  - analytic fp64 aim via solve_intercept (never miss) + first_collision verify
  - prod-rush opening: early garrison goes to prod-sorted reachable planets
  - full-drain when a single wave can't take the target (his "successive waves")

Tunable PARAMS fitted to move-match vs his 207 2p replays, then self-play gated.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orbital import solve_intercept, first_collision, garrison_at, fleet_speed, crosses_sun

EPISODE = 500

PARAMS = dict(
    enemy_w=14.0,      # additive value bonus for an enemy-owned target
    prod_w=6.0,        # weight on target production
    cheap_w=0.5,       # bonus for low-garrison (easy) targets
    eta_w=0.25,        # tempo: penalty per eta tick
    reserve=0,         # ships kept home per source planet
    margin=1,          # capture margin over projected garrison
    min_launch=2,      # don't bother with tiny launches
    horizon=65,        # max eta considered
    stream_credit=1.0, # weight on inbound friendly mass (stream-commitment)
    full_drain_frac=0.85,  # if need > avail*this, just send everything (wave)
    open_t=10,         # prod-rush opening window (pure prod-sort, ignore enemy_w split)
    top_k=3,           # max launches committed per turn (Jake is selective, ~holds)
    val_thresh=8.0,    # commit bar: opportunities below this -> hold (accumulate)
)


def _speed(config):
    if config is None:
        return 6.0
    if isinstance(config, dict):
        return config.get("shipSpeed", 6.0)
    return getattr(config, "shipSpeed", 6.0)


def _inbound_friendly(planets, fleets, av, me, max_speed):
    """target planet id -> sum of MY ships already in flight toward it."""
    inb = {}
    for f in fleets:
        if f[1] != me or f[6] <= 0:
            continue
        pseudo = [f[0], f[1], f[2], f[3], 0.0, f[6], 0.0]   # planet-like at fleet pos, r=0
        kind, pid, _ = first_collision(pseudo, f[4], f[6], planets, av, max_speed,
                                       max_t=80)
        if kind == "planet":
            inb[pid] = inb.get(pid, 0.0) + f[6]
    return inb


def _value(tgt, eta, me, p):
    prod = tgt[6] if len(tgt) > 6 else 1.0
    is_enemy = 1.0 if (tgt[1] >= 0 and tgt[1] != me) else 0.0
    return (p["prod_w"] * prod
            + p["enemy_w"] * is_enemy
            - p["cheap_w"] * tgt[5]
            - p["eta_w"] * eta)


def jake_move(obs, config=None, params=None):
    p = params or PARAMS
    me = obs["player"]
    planets = obs["planets"]
    av = obs["angular_velocity"]
    step = obs.get("step", 0)
    fleets = obs.get("fleets", [])
    max_speed = _speed(config)
    horizon = min(p["horizon"], max(8, EPISODE - step))

    my_planets = [pl for pl in planets if pl[1] == me and pl[5] > 0]
    targets = [pl for pl in planets if pl[1] != me]
    if not my_planets or not targets:
        return []

    inbound = _inbound_friendly(planets, fleets, av, me, max_speed)
    avail = {pl[0]: pl[5] - p["reserve"] for pl in my_planets}
    opening = step < p["open_t"]

    # GLOBAL candidate pool: every legal (src -> tgt) opportunity, scored.
    cands = []
    for src in my_planets:
        sid = src[0]
        for tgt in targets:
            sol = solve_intercept(src[2], src[3], tgt, max(src[5], 1.0), av, max_speed)
            if sol is None:
                continue
            _, eta, _, _ = sol
            if eta > horizon:
                continue
            g = garrison_at(tgt, eta, me)
            if g < 0:
                continue
            v = _value(tgt, eta, me, p)
            if opening:
                prod = tgt[6] if len(tgt) > 6 else 1.0
                v = p["prod_w"] * prod - p["eta_w"] * eta - p["cheap_w"] * tgt[5]
            cands.append((v, eta, g, src, tgt))
    cands.sort(key=lambda x: -x[0])

    # Jake HOLDS most turns: commit only the top few opportunities clearing a value
    # gate. Multiple sources may feed one target (focus-fire / stream).
    moves = []
    n_launch = 0
    for v, eta, g, src, tgt in cands:
        if n_launch >= p["top_k"]:
            break
        if v < p["val_thresh"] and not opening:
            break                              # rest are below the commit bar -> hold
        sid = src[0]
        if avail[sid] < p["min_launch"]:
            continue
        need = math.ceil(g) + p["margin"] - p["stream_credit"] * inbound.get(tgt[0], 0.0)
        if need <= 0:
            continue
        avail_now = avail[sid]
        if need > avail_now * p["full_drain_frac"]:
            size = avail_now
        else:
            size = min(avail_now, int(math.ceil(need)))
        if size < p["min_launch"]:
            continue
        sol = solve_intercept(src[2], src[3], tgt, size, av, max_speed)
        if sol is None:
            continue
        angle2, eta2, _, _ = sol
        if eta2 > horizon:
            continue
        kind, pid, _ = first_collision(src, angle2, size, planets, av, max_speed,
                                       max_t=horizon + 4)
        if not (kind == "planet" and pid == tgt[0]):
            continue
        moves.append([sid, angle2, int(size)])
        avail[sid] -= size
        inbound[tgt[0]] = inbound.get(tgt[0], 0.0) + size
        n_launch += 1
    return moves


def agent(obs, config=None):
    try:
        return jake_move(obs, config)
    except Exception:
        return []
