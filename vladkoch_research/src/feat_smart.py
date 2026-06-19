"""Smarter features = Egor's (replikeit) node threats + relpos edge geometry, upgraded from
RAW/GEOMETRIC to RESOLVED/TACTICAL using orbital primitives both feature sets currently ignore.

Two upgrades, grounded in the existing code:

1. EDGE takeability (upgrades relpos `compute_R`'s binary `reach`):
   relpos calls solve_intercept then throws away the returned ETA and only sets reach=1.0.
   orbital.ships_needed(tgt, eta, me) already computes the garrison-at-arrival a fleet must beat
   (production grows it over eta). So instead of "is it geometrically reachable" we carry
   "how soon, how many ships does it actually take, and can THIS source afford it" -- the predicate
   that drives a real move.

2. NODE holdability + threat-windows (upgrades Egor's 3 flat threat scalars):
   Egor gives incoming-enemy, incoming-own, soonest-enemy-ETA. The net must learn from those whether
   a planet SURVIVES the next wave. Resolve it: holds = my_ships + my_prod*eta_en + inc_my - inc_en.
   Also bucket incoming enemy ships by arrival window so the net sees a 5-tick blitz vs a slow trickle.

These compute the same primitives the engine uses (no new physics), so they're label-consistent and
drop into the az_train3 lineage (the net az_pg5 trains). Validation = the moonshot BC/RL run on the
>=1500 HF corpus; this module only proves the features compute correct, sane values.
"""
import math
import os
import sys

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from orbital import CENTER, first_collision, garrison_at, ships_needed, solve_intercept

THREAT_WINDOWS = (8.0, 20.0)   # split incoming-enemy ships into <=8, <=20, >20 tick buckets
EDGE_F = 5                     # reach, eta_norm, ships_needed_norm, surplus, hold_after_take


def edge_takeability(src, tgt, av, me):
    """Resolved source->target takeability. Returns [reach, eta_norm, need_norm, surplus, hold].
    reach: feasible sun-safe intercept (0/1). eta_norm: arrival time / 50.
    need_norm: ships the garrison-at-arrival demands / 50. surplus: tanh((src_ships-need)/20)
    -> positive iff this source can actually take it. hold: 1 if surplus>0 (a real capture edge)."""
    sx, sy, s_ships = float(src[2]), float(src[3]), float(src[5])
    try:
        sol = solve_intercept(sx, sy, tgt, max(s_ships, 2.0), av)
    except Exception:
        sol = None
    if sol is None:
        return np.zeros(EDGE_F, np.float32)
    eta = float(sol[1])
    need = ships_needed(tgt, eta, me)
    surplus = math.tanh((s_ships - need) / 20.0)
    return np.array([1.0, min(eta / 50.0, 2.0), min(need / 50.0, 4.0),
                     surplus, 1.0 if s_ships > need else 0.0], np.float32)


def node_threats(planets, fleets, me, av, ms=6.0):
    """Per-planet-id resolved threat. Returns {id: [inc_en_w0, inc_en_w1, inc_en_w2, inc_my,
    en_urgency, holds_next_wave]}. Windows bucket incoming enemy ships by arrival tick. holds is
    the sign-resolved garrison after the soonest enemy wave (+ = survives, - = falls)."""
    nw = len(THREAT_WINDOWS) + 1
    inc_en_w = {}
    inc_my, en_eta = {}, {}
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
        else:
            w = sum(1 for thr in THREAT_WINDOWS if tick > thr)   # bucket index
            buf = inc_en_w.setdefault(hid, [0.0] * nw)
            buf[w] += fsh
            en_eta[hid] = min(en_eta.get(hid, 1e9), tick)
    out = {}
    pmap = {int(p[0]): p for p in planets if len(p) >= 7 and int(p[0]) >= 0}
    ids = set(inc_en_w) | set(inc_my) | set(pmap)
    for pid in ids:
        p = pmap.get(pid)
        enw = inc_en_w.get(pid, [0.0] * nw)
        my = inc_my.get(pid, 0.0)
        eta = en_eta.get(pid, 1e9)
        en_total = sum(enw)
        holds = 0.0
        if p is not None and en_total > 0 and eta < 1e8:
            owner, ships, prod = int(p[1]), float(p[5]), float(p[6])
            grow = prod * eta if owner == me else 0.0
            holds = math.tanh((ships + grow + my - en_total) / 30.0)
        out[pid] = np.array([min(enw[0] / 100.0, 3.0), min(enw[1] / 100.0, 3.0),
                             min(enw[2] / 100.0, 3.0), min(my / 100.0, 3.0),
                             math.exp(-eta / 12.0), holds], np.float32)
    return out


def _selftest():
    av = 0.03
    # src(mine,50sh) ; weak neutral tgt ; strong enemy tgt ; my planet under a fast 60-ship blitz
    planets = [
        [0, 0, 30.0, 30.0, 2.0, 50, 3],     # my source
        [1, -1, 55.0, 35.0, 1.0, 8, 1],     # weak neutral (easy take)
        [2, 1, 72.0, 70.0, 3.0, 90, 5],     # strong enemy (hard take, grows)
        [3, 0, 40.0, 60.0, 2.0, 10, 2],     # my planet, will be blitzed
    ]
    fleets = [
        [0, 1, 45.0, 62.0, math.atan2(60 - 62, 40 - 45), 0, 60.0],   # 60 enemy ships at my planet 3, close
    ]
    print("=== EDGE takeability (src 0 -> targets) ===")
    for j in (1, 2):
        e = edge_takeability(planets[0], planets[j], av, me=0)
        print(f"  ->p{j}: reach={e[0]:.0f} eta_norm={e[1]:.2f} need_norm={e[2]:.2f} "
              f"surplus={e[3]:+.2f} can_take={e[4]:.0f}")
    print("=== NODE threats ===")
    nt = node_threats(planets, fleets, me=0, av=av)
    for pid in sorted(nt):
        v = nt[pid]
        print(f"  p{pid}: inc_en[<8,<20,>20]={v[0]:.2f},{v[1]:.2f},{v[2]:.2f} inc_my={v[3]:.2f} "
              f"urgency={v[4]:.2f} holds={v[5]:+.2f}")
    e_easy = edge_takeability(planets[0], planets[1], av, 0)
    e_hard = edge_takeability(planets[0], planets[2], av, 0)
    assert e_easy[3] > e_hard[3], "weak neutral must be more takeable than strong enemy"
    assert nt[3][5] < 0, "my blitzed planet must NOT hold (holds<0)"
    print("\nOK: takeability orders weak>strong; blitzed planet resolves holds<0.")


if __name__ == "__main__":
    _selftest()
