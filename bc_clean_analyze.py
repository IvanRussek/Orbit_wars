"""Quantify degenerate launches in demonstrator play (grounds the BC data-cleaning filter)."""
import os, sys, math, contextlib, io
sys.path.insert(0, "submissions/pcrux_4pagg")
import _cruxorb as OB
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make

PROD = "submissions/producer_v2s/main.py"
PCRUX = "submissions/pcrux_4pagg/main.py"
WEAK = "opponents/echloeprice_orbit-wars-advanced-heuristic-agent-800-elo.py"

def classify(mv, planets, me, av):
    src_id, ang, ships = mv
    src = next((p for p in planets if p[0] == src_id), None)
    if src is None or ships <= 0:
        return "invalid", ships
    kind, pid, _ = OB.first_collision(src, ang, ships, planets, av)
    if kind != "planet":
        return "void", ships                      # flies into sun/space -> hits nothing
    tgt = next((p for p in planets if p[0] == pid), None)
    if tgt is None:
        return "void", ships
    if tgt[1] == me:
        return "reinforce", ships                 # to own planet (legit)
    # enemy/neutral: need = garrison at arrival (approx eta via solve_intercept)
    si = OB.solve_intercept(src[2], src[3], tgt, ships, av)
    eta = si[1] if si else 5.0
    need = OB.ships_needed(tgt, eta, me)
    if ships > need:
        return "winning", ships                   # decisive capture
    return "doomed", ships                          # can't capture -> wasted (degenerate)

def run(specs, n_games, players, seed0=7000):
    rows = []
    for g in range(n_games):
        env = make("orbit_wars", configuration={"seed": seed0+g}, debug=False)
        env.run(specs)
        for s in env.steps:
            for pl in range(players):
                act = s[pl].get("action") if pl < len(s) else None
                if not isinstance(act, list): continue
                o = s[pl]["observation"]; planets = o["planets"]; av = float(o.get("angular_velocity",0.04))
                for mv in act:
                    if len(mv)==3:
                        rows.append(classify(mv, planets, pl, av))
    return rows

import collections
for label, specs, pl in [("producer 2p", [PROD,PROD], 2),
                         ("pcrux 2p", [PCRUX,PCRUX], 2),
                         ("producer vs weak(800) 2p", [PROD,WEAK], 2)]:
    rows = run(specs, 3, pl)
    cat = collections.Counter(c for c,_ in rows)
    tot = sum(cat.values()) or 1
    tiny = sum(1 for c,sh in rows if sh < 5)
    doomed_tiny = sum(1 for c,sh in rows if c=="doomed" or sh<5)
    print(f"\n{label}: {tot} launches")
    for k in ("winning","reinforce","doomed","void","invalid"):
        print(f"  {k:10s}: {cat.get(k,0):5d} ({100*cat.get(k,0)/tot:.1f}%)")
    print(f"  tiny(<5 ships): {tiny} ({100*tiny/tot:.1f}%) | DEGENERATE(doomed OR tiny): {doomed_tiny} ({100*doomed_tiny/tot:.1f}%)")
