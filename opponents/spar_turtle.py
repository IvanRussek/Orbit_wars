"""spar_turtle -- PASSIVE HOARD sparring bot (league diversity, not a ladder bot).

The opposite extreme from spar_blitz: almost never attacks. Only grabs a neutral when it is
CHEAP relative to the launching garrison (stays rich), otherwise holds and hoards. This is the
low-aggression equilibrium ("the hoard is the defense") that naive self-play collapses INTO --
having it as an OPPONENT the net must out-expand teaches the net that passivity is beatable
(reward aggression/expansion), countering the collapse mode. Very low launch rate by design.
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

MIN_GARRISON = 12      # only planets richer than this ever launch
CHEAP_FRAC = 0.35      # only take a neutral if its cost is < this fraction of the garrison


def agent(obs, config=None):
    me, av, planets, mine, _others = C.parse(obs)
    if not mine:
        return []
    neutral = [p for p in planets if p[1] == -1]
    if not neutral:
        return []                      # nothing free to grab -> hoard everything
    out = []
    for s in sorted(mine, key=lambda p: -p[5]):
        if s[5] < MIN_GARRISON:
            continue
        best = None
        for t in neutral:
            if t[0] == s[0]:
                continue
            need_probe = max(1, int(t[5]) + 1)
            a = C.aim(s[2], s[3], t, need_probe, av)
            if a is None:
                continue
            need = C.ships_needed(t, a[1], me)      # neutral is static -> just ships+1
            if best is None or a[1] < best[0]:
                best = (a[1], a[0], need, t[0])
        if best is None:
            continue
        eta, ang, need, tid = best
        if 0 < need < s[5] * CHEAP_FRAC:           # only if it keeps us defensively rich
            out.append([s[0], ang, need])
    return out
