"""spar_swarm -- BREADTH LAND-GRAB sparring bot (league diversity, not a ladder bot).

Maximizes PLANET COUNT, not consolidated mass: every owned planet sends the minimum-winning
force to its nearest still-unclaimed target this turn, fanning out to capture as many planets
as fast as possible. Distinct from the producer's value-weighted distributed flow and from
spar_blitz's single-focus mass -- it stresses the net against rapid early expansion (the 4p
opening land-grab that live forensics flagged as the #1 leak). Min forces keep it broad.
"""
import os, sys
try:
    _D = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _D = os.getcwd()
if _D not in sys.path:
    sys.path.insert(0, _D)
import math
import _spar_core as C


def agent(obs, config=None):
    me, av, planets, mine, others = C.parse(obs)
    if not mine or not others:
        return []
    out = []
    used = set()
    # biggest planets pick first so they can afford the nearest contested grabs
    for s in sorted(mine, key=lambda p: -p[5]):
        best = None
        for t in others:
            if t[0] in used or t[0] == s[0]:
                continue
            a = C.aim(s[2], s[3], t, 2, av)            # probe speed for eta
            if a is None:
                continue
            need = C.ships_needed(t, a[1], me)
            if 0 < need < s[5] and (best is None or a[1] < best[0]):
                best = (a[1], t)
        if best is None:
            continue
        t = best[1]
        need0 = C.ships_needed(t, best[0], me)
        a2 = C.aim(s[2], s[3], t, need0, av)           # re-aim with the real force
        if a2 is None:
            continue
        need = C.ships_needed(t, a2[1], me)
        if 0 < need < s[5]:
            out.append([s[0], a2[0], need])
            used.add(t[0])
    return out
