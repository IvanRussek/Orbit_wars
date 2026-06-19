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

# SVBC_FEAT_EXTRA=1 adds 3 selection-relevant cols (is_comet, comet_remaining,
# own-ETA urgency). Off by default -> DP=17 (legacy, unchanged).
_EXTRA = os.environ.get("SVBC_FEAT_EXTRA") == "1"
# token feature layout (DP): base 17 (+3 fleet/threat cols 14,15,16); +3 if extra
DP = 20 if _EXTRA else 17
# global feature layout (DG)
DG = 11


def _fleet_threats(planets, fleets, me, av, ms=6.0):
    """Resolve each in-flight fleet to the planet it will hit (engine-exact
    first_collision from its current pose). Returns per-planet-id:
    incoming enemy ships, incoming own ships, soonest enemy ETA, soonest own ETA."""
    inc_en, inc_my, en_eta, my_eta = {}, {}, {}, {}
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
        if owner == me:
            inc_my[hid] = inc_my.get(hid, 0.0) + fsh
            my_eta[hid] = min(my_eta.get(hid, 1e9), tick)
        else:
            inc_en[hid] = inc_en.get(hid, 0.0) + fsh
            en_eta[hid] = min(en_eta.get(hid, 1e9), tick)
    return inc_en, inc_my, en_eta, my_eta


def _comet_remaining(obs):
    """id -> remaining-life fraction in (0,1] for comet planets. comet_planet_ids
    order is zipped against the flattened per-comet paths across comet groups."""
    ids = obs.get("comet_planet_ids") or []
    if not ids:
        return {}
    flat = []
    for g in obs.get("comets") or []:
        pi = int(g.get("path_index", 0))
        for path in g.get("paths", []) or []:
            n = len(path)
            flat.append(max(0.0, (n - pi) / n) if n else 0.0)
    return {int(cid): r for cid, r in zip(ids, flat)}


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


def featurize(obs: dict, me: int, pc: int):
    """obs dict + seat -> padded entity-token arrays. Pure numpy/python."""
    planets = [p for p in obs.get("planets", []) if len(p) >= 7 and int(p[0]) >= 0]
    fleets = obs.get("fleets", []) or []
    step = int(obs.get("step", 0))
    av = float(obs.get("angular_velocity", 0.03))
    inc_en, inc_my, en_eta, my_eta = _fleet_threats(planets, fleets, me, av)
    comet_rem = _comet_remaining(obs) if _EXTRA else {}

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
            min(ships / 300.0, 1.0),
            prod / 12.0,
            r / 6.0,
            1.0 if (mine and ships > 0) else 0.0,
            min(inc_en.get(_id, 0.0) / 100.0, 3.0),          # incoming enemy ships
            min(inc_my.get(_id, 0.0) / 100.0, 3.0),          # incoming own (reinforce)
            math.exp(-en_eta.get(_id, 1e9) / 12.0),          # enemy-arrival urgency
        ]
        if _EXTRA:
            row += [
                1.0 if _id in comet_rem else 0.0,            # is_comet
                comet_rem.get(_id, 0.0),                     # remaining-life frac
                math.exp(-my_eta.get(_id, 1e9) / 12.0),      # own-arrival ETA urgency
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

    gvec = np.array([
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
    ], np.float32)

    return {"tokens": tokens, "pmask": pmask, "smask": smask,
            "tmask": tmask, "gvec": gvec, "pid": pid,
            "inc_en": inc_en, "inc_my": inc_my, "en_eta": en_eta}
