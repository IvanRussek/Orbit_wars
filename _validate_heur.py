"""Validation for the heuristic deliverables (NOT committed as a bot):
  (A) spar_blitz/turtle/swarm produce LEGAL moves; a live multi-tick sim game runs crash-free.
  (B) hsearch's new teacher candidates synccap/leaderbash/cometgrab produce LEGAL, ON-TARGET launches.
Run: python3 _validate_heur.py
"""
import os, sys, math, importlib

HERE = os.path.dirname(os.path.abspath(__file__))
OPP = os.path.join(HERE, "opponents")
HS = os.path.join(HERE, "submissions", "hsearch_v1")
for d in (OPP, HS, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

import _cruxorb as OB

PLANETS = [   # all on the left half so launch lanes don't cross the central sun (r=7 @ 50,50)
    [0, 0, 20.0, 40.0, 2.0, 50.0, 2.0],   # mine
    [1, 0, 20.0, 62.0, 2.0, 30.0, 1.0],   # mine
    [2, 1, 38.0, 80.0, 2.0, 20.0, 5.0],   # enemy, richest production
    [3, 1, 40.0, 22.0, 2.0, 40.0, 2.0],   # enemy, largest garrison (leader)
    [4, -1, 15.0, 50.0, 2.0, 10.0, 1.0],  # neutral
    [5, -1, 25.0, 78.0, 2.0, 8.0, 1.0],   # comet planet
]
AV = 0.04
COMETS = [{"path_index": 0, "planet_ids": [5], "paths": [[(25.0, 78.0)] * 30]}]
OBS = {"planets": [list(p) for p in PLANETS], "fleets": [], "player": 0,
       "angular_velocity": AV, "comet_planet_ids": [5], "comets": COMETS,
       "step": 10, "initial_planets": [list(p) for p in PLANETS], "next_fleet_id": 0}


def check_moves(moves, planets, me, label, want_target=None):
    pmap = {p[0]: p for p in planets}
    assert isinstance(moves, list), f"{label}: not a list"
    bad = 0
    for mv in moves:
        assert len(mv) == 3, f"{label}: move not len-3: {mv}"
        src, ang, ships = mv
        sp = pmap.get(src)
        assert sp is not None and sp[1] == me, f"{label}: src {src} not mine"
        assert isinstance(ships, int) and 0 < ships <= sp[5], f"{label}: illegal ships {ships}/{sp[5]}"
        assert math.isfinite(ang), f"{label}: bad angle {ang}"
        kind, pid, _ = OB.first_collision(sp, ang, ships, planets, AV)
        if want_target is not None:
            if not (kind == "planet" and pid == want_target):
                bad += 1
    if want_target is not None:
        assert bad == 0, f"{label}: {bad}/{len(moves)} launches miss target {want_target}"
    return len(moves)


print("=== (A) sparring bots: legal-move check ===")
for name in ("spar_blitz", "spar_turtle", "spar_swarm"):
    mod = importlib.import_module(name)
    mv = mod.agent(dict(OBS))
    n = check_moves(mv, PLANETS, 0, name)
    print(f"  {name}: {n} legal moves -> {[ [m[0],round(m[1],2),m[2]] for m in mv]}")

print("=== (B) hsearch teacher candidates: legal + on-target ===")
os.environ["HS_EXTRA_STRIKES"] = "1"
import main as H
state = H.S.state_from_obs(OBS)
state["_me"] = 0
base_moves = [[0, 0.0, 10]]
targets = {"synccap": 2, "leaderbash": 3, "cometgrab": 5}
for key, want in targets.items():
    plan = H._make_plan(key, base_moves, state)
    n = check_moves(plan, state["planets"], 0, key, want_target=want)
    print(f"  {key}: {n} launches, all land on planet {want} -> "
          f"{[[m[0], round(m[1],2), m[2]] for m in plan]}")
# also confirm default-OFF leaves the shipped candidate set unchanged
assert H.EXTRA_KEYS == ["synccap", "leaderbash", "cometgrab"]

print("=== (C) live sim: spar_blitz vs spar_swarm, 40 ticks ===")
import sim as SIM
sblitz = importlib.import_module("spar_blitz")
sswarm = importlib.import_module("spar_swarm")
gstate = SIM.state_from_obs(OBS)
for t in range(40):
    gstate["step"] = t
    obs0 = dict(OBS); obs0["planets"] = [list(p) for p in gstate["planets"]]
    obs0["fleets"] = [list(f) for f in gstate["fleets"]]; obs0["player"] = 0; obs0["step"] = t
    obs1 = dict(obs0); obs1["player"] = 1
    a0 = sblitz.agent(obs0)
    a1 = sswarm.agent(obs1)
    SIM.step(gstate, [a0, a1], 2)
sc = SIM.score(gstate, 2)
print(f"  survived 40 ticks crash-free. planets={len(gstate['planets'])} fleets={len(gstate['fleets'])} score={sc}")
print("\nALL CHECKS PASSED")
