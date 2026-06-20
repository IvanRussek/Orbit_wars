"""spar_blitz -- ALL-IN CONCENTRATION sparring bot (league diversity, not a ladder bot).

Style the producer family NEVER shows: every turn, pick ONE target (richest enemy
production, tie-break nearest) and slam it with the FULL garrison of the 2-3 biggest owned
planets at once. No distributed reinforcement, no value-weighted flow -- pure overwhelming
concentration. Teaches the RL net to face (and punish) mass fleet-consolidation. See
_spar_core for why league diversity breaks the pool-specialist trap.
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

N_SOURCES = 3   # how many of my biggest planets pile onto the single target


def agent(obs, config=None):
    me, av, planets, mine, others = C.parse(obs)
    if not mine or not others:
        return []
    enemy = [p for p in others if p[1] >= 0]
    pool = enemy if enemy else others
    cx = sum(p[2] for p in mine) / len(mine)
    cy = sum(p[3] for p in mine) / len(mine)
    # richest production, then nearest to my mass -> the single focus of the blitz
    tgt = sorted(pool, key=lambda p: (-(p[6] if len(p) > 6 else 1.0),
                                      math.hypot(p[2] - cx, p[3] - cy)))[0]
    srcs = sorted(mine, key=lambda p: -p[5])[:N_SOURCES]
    out = []
    for s in srcs:
        if s[0] == tgt[0]:
            continue
        ships = int(s[5])            # full drain -- all-in
        if ships <= 0:
            continue
        a = C.aim(s[2], s[3], tgt, ships, av)
        if a is not None:
            out.append([s[0], a[0], ships])
    return out
