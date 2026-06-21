"""Shared aiming core for the league-diversity sparring bots (spar_blitz / spar_turtle /
spar_swarm). These bots exist to break the POOL-SPECIALIST TRAP: every opponent the RL
league currently trains against is producer-lineage (oracle-router coverage ~0), so a net
best-responds to the producer family and ladders ~964 despite acing the offline gate. These
three bots play DELIBERATELY-DISTINCT styles (all-in concentration / passive hoard / breadth
land-grab) that the producer family never shows. They need not ladder well -- their only job
is to force the net off the producer-best-response attractor and give the gate real RPS
coverage. Pure stdlib (math), no orbit_lite import, so they load from any league path.

Engine constants + aiming mirror submissions/hsearch_v1/_cruxorb.py (solve_intercept /
fleet_speed / ships_needed) so launches are engine-faithful (legal, sun-safe, land on target).
planet tuple = [id, owner, x, y, radius, ships, prod].
"""
import math

CENTER = 50.0
SUN_RADIUS = 7.0          # _cruxorb SUN_RADIUS
ROT_LIMIT = 50.0          # ROTATION_RADIUS_LIMIT
MAX_SPEED = 6.0


def fleet_speed(ships):
    if ships <= 1:
        return 1.0
    return min(1.0 + (MAX_SPEED - 1.0) * (math.log(ships) / math.log(1000)) ** 1.5, MAX_SPEED)


def _is_orbital(x, y, r):
    return math.hypot(x - CENTER, y - CENTER) + r < ROT_LIMIT


def _pos_at(x, y, r, av, dt):
    rr = math.hypot(x - CENTER, y - CENTER)
    if rr < 1e-9:
        return (x, y)
    ang = math.atan2(y - CENTER, x - CENTER) + av * dt
    return (CENTER + rr * math.cos(ang), CENTER + rr * math.sin(ang))


def _crosses_sun(sx, sy, ex, ey):
    dx, dy = ex - sx, ey - sy
    L = dx * dx + dy * dy
    if L < 1e-9:
        return math.hypot(sx - CENTER, sy - CENTER) < SUN_RADIUS
    t = max(0.0, min(1.0, ((CENTER - sx) * dx + (CENTER - sy) * dy) / L))
    cx, cy = sx + t * dx, sy + t * dy
    return math.hypot(cx - CENTER, cy - CENTER) < SUN_RADIUS


def aim(sx, sy, tgt, ships, av, max_eta=300):
    """(angle, eta) so `ships` from (sx,sy) intercept planet tgt; None if unreachable/sun."""
    tx, ty, tr = tgt[2], tgt[3], tgt[4]
    v = fleet_speed(ships)
    if not _is_orbital(tx, ty, tr):
        eta = math.hypot(tx - sx, ty - sy) / v
        ax, ay = tx, ty
    else:
        eta = math.hypot(tx - sx, ty - sy) / v
        ok = False
        for _ in range(60):
            px, py = _pos_at(tx, ty, tr, av, eta)
            ne = math.hypot(px - sx, py - sy) / v
            if abs(ne - eta) < 1e-2:
                eta = ne
                ok = True
                break
            eta = 0.5 * eta + 0.5 * ne
        if not ok:
            return None
        ax, ay = _pos_at(tx, ty, tr, av, eta)
        if eta > max_eta:
            return None
    if _crosses_sun(sx, sy, ax, ay):
        return None
    return math.atan2(ay - sy, ax - sx), eta


def ships_needed(tgt, eta, me, margin=1):
    """Min force to capture tgt at arrival: enemy garrison grows (ships+prod*eta),
    neutral is static. Mirrors _cruxorb.ships_needed."""
    owner, ships, prod = tgt[1], tgt[5], (tgt[6] if len(tgt) > 6 else 1.0)
    if owner == me:
        return 0
    g = ships if owner == -1 else ships + prod * eta
    return int(math.ceil(g)) + margin


def parse(obs):
    me = int(obs.get("player", 0))
    av = float(obs.get("angular_velocity", 0.0))
    planets = obs.get("planets", [])
    mine = [p for p in planets if p[1] == me and p[5] > 1]
    others = [p for p in planets if p[1] != me]
    return me, av, planets, mine, others
