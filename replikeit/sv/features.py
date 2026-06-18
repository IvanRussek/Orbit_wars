"""Entity-token featurizer (canonicalised to a me/enemy/neutral view).

Upgrades the dead flat-24-dim per-pair representation to per-planet tokens that
an attention model can relate. Geometry (pair distances/ETA) is recomputed in
the model from the token x,y, so we don't store a dense P*P pair tensor.

Returns fixed-size, padded arrays so a batch stacks trivially:
    tokens   [P_MAX, DP]  float32   per-planet features
    pmask    [P_MAX]      bool      planet slot is a live planet
    smask    [P_MAX]      bool      planet is a launch source (mine & ships>0)
    tmask    [P_MAX]      bool      planet is a candidate target (not mine, live)
    gvec     [DG]         float32   global scalars
    pid      [P_MAX]      int32     planet id per slot (-1 pad) -> label alignment
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from orbital import first_collision  # noqa: E402

P_MAX = 40
CENTER = 50.0
SUN_RADIUS = 10.0
ROT_LIMIT = 50.0

# token feature layout (DP): v1=17 (+3 fleet cols 14,15,16). v2 (FEAT_V=2)=21:
# +my-fleet-arrival urgency, ships-after-resolution, will-flip flag, frontier-distance.
FEAT_V = int(os.environ.get("FEAT_V", "1"))
# v3 (+7 planet: same-tick-top2 survivor net+contested, garrison-timeline min+argmin+cur-min, comet is+ttl)
DP = {1: 17, 2: 21, 3: 27}.get(FEAT_V, 17)
# global feature layout (DG); v3 adds normalized signed lead + rank + prod-diff
DG = 11 if FEAT_V < 3 else 14


def _survivor(bucket):
    """Engine top-2 combat (sim.py:198-225) on a {owner: ships} bucket -> (surv_ships, surv_owner)."""
    if not bucket:
        return 0.0, -1
    sp = sorted(bucket.items(), key=lambda kv: kv[1], reverse=True)
    top_p, top_s = sp[0]
    if len(sp) > 1:
        second = sp[1][1]
        surv = top_s - second
        return (surv, top_p) if surv > 0 else (0.0, -1)
    return top_s, top_p


def _fleet_threats(planets, fleets, me, av, ms=6.0):
    """Resolve each in-flight fleet to the planet it will hit (engine-exact
    first_collision from its current pose). Returns per-planet-id:
    incoming enemy ships, incoming own ships, soonest enemy ETA, soonest own ETA."""
    inc_en, inc_my, en_eta, my_eta, ticks = {}, {}, {}, {}, {}
    for f in fleets:
        if len(f) < 7 or int(f[0]) < 0:
            continue
        owner, fx, fy, ang, fsh = int(f[1]), float(f[2]), float(f[3]), float(f[4]), float(f[6])
        if fsh < 1:
            continue
        pseudo = [-1, owner, fx, fy, 0.0, fsh, 0]
        kind, hid, tick = first_collision(pseudo, ang, fsh, planets, av, ms, max_t=200)
        if kind != "planet":
            continue
        tb = ticks.setdefault(hid, {}).setdefault(int(round(tick)), {})   # per-tick {owner: ships} (engine resolves per tick)
        tb[owner] = tb.get(owner, 0.0) + fsh
        if owner == me:
            inc_my[hid] = inc_my.get(hid, 0.0) + fsh
            my_eta[hid] = min(my_eta.get(hid, 1e9), tick)
        else:
            inc_en[hid] = inc_en.get(hid, 0.0) + fsh
            en_eta[hid] = min(en_eta.get(hid, 1e9), tick)
    return inc_en, inc_my, en_eta, my_eta, ticks


def _ship_speed(obs):
    """Fleet/ship speed from obs config (matches labels.py:40-41). Threat ETAs
    MUST use the same speed the labels were computed at, else features and the
    demonstrator's actions disagree whenever shipSpeed != the 6.0 default."""
    cfg = obs.get("config") or {}
    if isinstance(cfg, dict):
        return float(cfg.get("shipSpeed", 6.0))
    return float(getattr(cfg, "shipSpeed", 6.0))


def _is_orbital(x, y, r):
    return math.hypot(x - CENTER, y - CENTER) + r < ROT_LIMIT


def _canon_rotation(obs: dict, me: int) -> float:
    """Rotation (rad) about board centre that maps my home quadrant to a
    canonical one, removing seat/map bias. The board has 90-degree rotational
    symmetry, so we snap to the nearest 90-degree multiple. Home = my owned
    planet(s) in initial_planets (stable across the game); falls back to current
    owned planets if absent.
    """
    init = obs.get("initial_planets") or obs.get("planets") or []
    pts = [(float(p[2]), float(p[3])) for p in init
           if len(p) >= 7 and int(p[0]) >= 0 and int(p[1]) == me]
    if not pts:
        pts = [(float(p[2]), float(p[3])) for p in obs.get("planets", [])
               if len(p) >= 7 and int(p[0]) >= 0 and int(p[1]) == me]
    if not pts:
        return 0.0
    cx = sum(p[0] for p in pts) / len(pts) - CENTER
    cy = sum(p[1] for p in pts) / len(pts) - CENTER
    if abs(cx) < 1e-6 and abs(cy) < 1e-6:
        return 0.0
    theta = math.atan2(cy, cx)
    k = round(theta / (math.pi / 2.0))   # nearest quadrant index
    return -k * (math.pi / 2.0)          # rotate home toward angle 0


def featurize(obs: dict, me: int, pc: int, ms: float = None):
    """obs dict + seat -> padded entity-token arrays. Pure numpy/python.

    ms = fleet/ship speed; if None it is read from obs["config"] (same source as
    labels.py) so threat ETAs match the labels. Callers without config in obs
    (selfplay state, default sim) get the 6.0 default."""
    planets = [p for p in obs.get("planets", []) if len(p) >= 7 and int(p[0]) >= 0]
    fleets = obs.get("fleets", []) or []
    step = int(obs.get("step", 0))
    av = float(obs.get("angular_velocity", 0.03))
    if ms is None:
        ms = _ship_speed(obs)
    inc_en, inc_my, en_eta, my_eta, ticks = _fleet_threats(planets, fleets, me, av, ms)
    enemy_pos = [(float(p[2]), float(p[3])) for p in planets[:P_MAX]
                 if int(p[1]) != me and int(p[1]) >= 0] if FEAT_V >= 2 else []
    cset = set(obs.get("comet_planet_ids", []) or []) if FEAT_V >= 3 else set()

    tokens = np.zeros((P_MAX, DP), np.float32)
    pmask = np.zeros(P_MAX, bool)
    smask = np.zeros(P_MAX, bool)
    tmask = np.zeros(P_MAX, bool)
    pid = np.full(P_MAX, -1, np.int32)

    rot = _canon_rotation(obs, me)
    cr, sr = math.cos(rot), math.sin(rot)

    my_n = my_ships = my_prod = en_n = en_ships = en_prod = 0.0
    for i, p in enumerate(planets[:P_MAX]):
        _id, owner, x, y, r, ships, prod = (int(p[0]), int(p[1]), float(p[2]),
                                            float(p[3]), float(p[4]),
                                            float(p[5]), float(p[6]))
        mine = owner == me
        enemy = owner != me and owner >= 0
        neutral = owner < 0
        orb = _is_orbital(x, y, r)
        # canonical (rotated) coordinates for position features
        dxc, dyc = x - CENTER, y - CENTER
        rx = CENTER + dxc * cr - dyc * sr
        ry = CENTER + dxc * sr + dyc * cr
        row = [
            1.0 if mine else 0.0,
            1.0 if enemy else 0.0,
            1.0 if neutral else 0.0,
            rx / 100.0, ry / 100.0,
            (rx - CENTER) / 50.0, (ry - CENTER) / 50.0,
            math.hypot(dxc, dyc) / 50.0,
            1.0 if orb else 0.0,
            math.log1p(max(0.0, ships)) / 7.0,
            ships / 300.0,
            prod / 12.0,
            r / 6.0,
            1.0 if (mine and ships > 0) else 0.0,
            min(inc_en.get(_id, 0.0) / 100.0, 3.0),          # incoming enemy ships
            min(inc_my.get(_id, 0.0) / 100.0, 3.0),          # incoming own (reinforce)
            math.exp(-en_eta.get(_id, 1e9) / 12.0),          # enemy-arrival urgency
        ]
        if FEAT_V >= 2:                                       # v2 extra features (DP 17->21)
            ie = inc_en.get(_id, 0.0); im = inc_my.get(_id, 0.0)
            fd = min((math.hypot(x - ex, y - ey) for ex, ey in enemy_pos), default=150.0) / 50.0
            row += [
                math.exp(-my_eta.get(_id, 1e9) / 12.0),                  # my-fleet arrival urgency (offensive timing)
                max(-3.0, min(3.0, (ships + im - ie) / 100.0)),         # predicted garrison after incoming resolves
                1.0 if (ie > ships + im and ie > 0) else 0.0,           # will this planet flip to enemy
                min(fd, 3.0),                                           # distance to nearest enemy planet (frontier)
            ]
        if FEAT_V >= 3:                                       # v3: engine-correct combat + garrison-timeline + comets (DP 21->27)
            pt = ticks.get(_id, {})
            best_t, best_pool = None, -1.0
            for t, bk in pt.items():
                pool = sum(bk.values())
                if pool > best_pool:
                    best_pool, best_t = pool, t
            if best_t is not None:
                surv, sown = _survivor(pt[best_t])
                net_signed = (surv if sown == me else -surv) / 100.0
                contested = 1.0 if len(pt[best_t]) >= 2 else 0.0
            else:
                net_signed, contested = 0.0, 0.0
            g = ships; mn = g; argmin_t = 0                    # garrison timeline (regrowth + per-tick survivor), min over 40 ticks
            for t in range(1, 41):
                if owner >= 0:
                    g += prod
                if t in pt:
                    s2, so2 = _survivor(pt[t])
                    g += s2 if so2 == owner else -s2
                if g < mn:
                    mn, argmin_t = g, t
            row += [
                max(-3.0, min(3.0, net_signed)),               # same-tick net force, signed (top-2 correct, not naive sum)
                contested,                                     # >=2 owners arrive same tick
                max(-3.0, min(3.0, mn / 100.0)),               # min garrison over next 40 ticks
                argmin_t / 40.0,                               # when it bottoms (soft-window timing)
                max(0.0, min(3.0, (ships - mn) / 100.0)),      # soft-window depth (drop from now to min)
                1.0 if _id in cset else 0.0,                   # is a comet (fat moving free-ship planet)
            ]
        tokens[i] = row
        pmask[i] = True
        pid[i] = _id
        if mine and ships > 0:
            smask[i] = True
        # every alive planet is a candidate target: enemy/neutral = capture,
        # own = reinforce (~2/3 of strong-player launches). Self-exclusion
        # (source != target) is applied per-source in labels/model.
        tmask[i] = True
        if mine:
            my_n += 1; my_ships += ships; my_prod += prod
        elif enemy:
            en_n += 1; en_ships += ships; en_prod += prod

    n_my_f = sum(1 for f in fleets if len(f) >= 2 and int(f[1]) == me)
    n_en_f = sum(1 for f in fleets if len(f) >= 2 and 0 <= int(f[1]) != me)

    glist = [
        step / 500.0,
        1.0 if pc == 4 else 0.0,
        my_n / 12.0,
        my_ships / 600.0,
        my_prod / 40.0,
        en_n / 12.0,
        en_ships / 600.0,
        en_prod / 40.0,
        math.log1p(my_ships) - math.log1p(en_ships),
        n_my_f / 20.0,
        n_en_f / 20.0,
    ]
    if FEAT_V >= 3:                                            # normalized signed lead (turtle-vs-gamble switch)
        glist += [
            max(-1.0, min(1.0, (my_ships - en_ships) / (my_ships + en_ships + 1.0))),
            max(-1.0, min(1.0, (my_prod - en_prod) / (my_prod + en_prod + 1.0))),
            max(-1.0, min(1.0, (my_n - en_n) / (my_n + en_n + 1.0))),
        ]
    gvec = np.array(glist, np.float32)

    return {"tokens": tokens, "pmask": pmask, "smask": smask,
            "tmask": tmask, "gvec": gvec, "pid": pid,
            "inc_en": inc_en, "inc_my": inc_my, "en_eta": en_eta}
