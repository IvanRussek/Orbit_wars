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
assert H.EXTRA_KEYS == ["synccap", "leaderbash", "cometgrab", "snipe", "finishweak"]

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
print("=== (D) new teacher candidates: finishweak / top-2 gate / snipe ===")
os.environ["HS_EXTRA_STRIKES"] = "1"


def _mkstate(pl, fl):
    o = dict(OBS); o["planets"] = [list(p) for p in pl]; o["fleets"] = [list(f) for f in fl]
    o["comet_planet_ids"] = []; o["comets"] = []
    s = H.S.state_from_obs(o); s["_me"] = 0
    return s


def _aim_fleet(fid, owner, fx, fy, tgt, ships):
    si = OB.solve_intercept(fx, fy, tgt, ships, AV)
    assert si is not None, "test fleet lane blocked"
    return [fid, owner, fx, fy, si[0], 0, ships]


# finishweak: owner1 weak(8) vs owner2 strong(90) -> must target weakest owner1's planet (id 1)
fw_pl = [[0, 0, 20.0, 40.0, 2.0, 60, 3], [1, 1, 25.0, 62.0, 2.0, 8, 1], [2, 2, 38.0, 30.0, 2.0, 90, 5]]
fw = H._make_plan("finishweak", [[0, 0.0, 5]], _mkstate(fw_pl, []))
n = check_moves(fw, fw_pl, 0, "finishweak", want_target=1)
print(f"  finishweak -> {n} launches on weakest owner's planet 1: {[[m[0],round(m[1],2),m[2]] for m in fw]}")
assert n >= 1

# top-2 gate: richest-prod enemy p1 double-contested by owners 2 & 3 -> synccap must AVOID p1
t2_pl = [[0, 0, 20.0, 40.0, 2.0, 80, 3], [1, 1, 30.0, 70.0, 2.0, 20, 5], [2, 1, 35.0, 25.0, 2.0, 15, 2]]
t2_fl = [_aim_fleet(10, 2, 28.0, 66.0, t2_pl[1], 12), _aim_fleet(11, 3, 33.0, 73.0, t2_pl[1], 12)]
t2_st = _mkstate(t2_pl, t2_fl)
by, _e = H._incoming(t2_st["planets"], t2_st["fleets"], AV)
print(f"  incoming to p1: {by.get(1)}  third_force(p1)={H._third_force(1, by, 0)}")
assert H._third_force(1, by, 0), "p1 should be a 3rd-force trap"
sc = H._make_plan("synccap", [[0, 0.0, 5]], t2_st)
pm = {p[0]: p for p in t2_pl}
hit_p1 = any(OB.first_collision(pm[m[0]], m[1], m[2], t2_pl, AV)[1] == 1 for m in sc)
print(f"  synccap under double-contest -> {[[m[0],round(m[1],2),m[2]] for m in sc]} (hits p1={hit_p1})")
assert not hit_p1, "synccap must avoid the 3rd-force-trap planet p1"

# snipe: enemy 25-ship fleet flips neutral p1(5); our big source arrives AFTER -> legal snipe
sn_pl = [[0, 0, 18.0, 45.0, 2.0, 90, 3], [1, -1, 30.0, 75.0, 2.0, 5, 2], [2, 1, 42.0, 80.0, 2.0, 40, 3]]
sn = H._make_plan("snipe", [[0, 0.0, 5]], _mkstate(sn_pl, [_aim_fleet(20, 1, 36.0, 77.0, sn_pl[1], 25)]))
n_sn = check_moves(sn, sn_pl, 0, "snipe")
print(f"  snipe -> {n_sn} legal launches: {[[m[0],round(m[1],2),m[2]] for m in sn]}")
assert n_sn >= 1

print("\nALL CHECKS PASSED")
