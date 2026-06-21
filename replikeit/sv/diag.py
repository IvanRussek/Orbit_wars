"""Diagnose BC bot failure mode vs a pool opponent: wipe vs narrow loss,
activity level, fraction sent, planets/ships trajectory."""
import os, sys, contextlib, io, warnings, statistics
warnings.filterwarnings("ignore")
os.chdir(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, "replikeit/eval")
import pool as POOL  # noqa: E402

OPP = sys.argv[1] if len(sys.argv) > 1 else "kuni05"
NG = int(sys.argv[2]) if len(sys.argv) > 2 else 4
opp = next(p for p in POOL.pool_paths() if OPP in os.path.basename(p))
cand = "replikeit/bots/svbc/main.py"
print("vs", os.path.basename(opp))

from kaggle_environments import make  # noqa: E402

for g in range(NG):
    seat = g % 2
    specs = [opp, opp]; specs[seat] = cand
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        env = make("orbit_wars", configuration={"seed": 9000 + g}, debug=False)
        env.run(specs)
    # trajectory of my planets/ships + moves/turn + frac
    npl, nsh, nmv, fracs = [], [], [], []
    for st in env.steps:
        ob = st[0].observation
        myp = [p for p in ob["planets"] if p[1] == seat]
        npl.append(len(myp)); nsh.append(sum(p[5] for p in myp))
        act = st[seat].action or []
        nmv.append(len(act))
        byid = {int(p[0]): p for p in ob["planets"]}
        for mv in act:
            if len(mv) >= 3 and int(mv[0]) in byid:
                s = byid[int(mv[0])]
                if s[5] > 0:
                    fracs.append(min(1.0, mv[2] / s[5]))
    final = env.steps[-1]
    sc = [0, 0]
    for p in final[0].observation["planets"]:
        if p[1] != -1:
            sc[p[1]] += p[5]
    for f in final[0].observation["fleets"]:
        sc[f[1]] += f[6]
    res = "WIN" if sc[seat] > sc[1 - seat] else "loss"
    wiped = "WIPED" if npl[-1] == 0 else ""
    print(f"g{g} seat{seat} {res} {wiped} score {sc[seat]}:{sc[1-seat]} steps={len(env.steps)} "
          f"| myPlanets {npl[0]}->{max(npl)}->{npl[-1]} "
          f"| moves/turn={statistics.mean(nmv):.1f} avgFrac={statistics.mean(fracs) if fracs else 0:.2f}")
