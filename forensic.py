"""Loss forensics: WHY does the best bot lose to the clone class? Does the producer BASE blow leads
(fixable) or get steadily outplayed on non-contested turns (structural cap)?

Runs CRUX_DIR vs BASE_DIR (default producer_v2s), both seats, captures per-step (planets, ships)
trajectories, classifies each LOSS: led-then-lost vs behind-throughout, and WHEN the crossover happens.

  python forensic.py <n_pairs> <seed_base> <jobs> [crux_dir] [base_dir]
"""
import os, sys, time, importlib.util
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
CRUX_DIR = sys.argv[4] if len(sys.argv) > 4 else "pcrux_full_h24"
BASE_DIR = sys.argv[5] if len(sys.argv) > 5 else "producer_v2s"


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m); return m


def _counts(obs, me):
    pl = obs.get("planets", []); fl = obs.get("fleets", [])
    myp = sum(1 for p in pl if int(p[1]) == me)
    opp = [int(p[1]) for p in pl if int(p[1]) >= 0 and int(p[1]) != me]
    oid = max(set(opp), key=opp.count) if opp else (1 - me)
    mys = sum(float(p[5]) for p in pl if int(p[1]) == me) + sum(float(f[6]) for f in fl if int(f[1]) == me)
    ops = sum(float(p[5]) for p in pl if int(p[1]) == oid) + sum(float(f[6]) for f in fl if int(f[1]) == oid)
    opl = sum(1 for p in pl if int(p[1]) == oid)
    myprod = sum(float(p[6]) for p in pl if int(p[1]) == me)
    opprod = sum(float(p[6]) for p in pl if int(p[1]) == oid)
    return myp, mys, myprod, opl, ops, opprod


def _game(args):
    seed, cs_seat = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    crux = _load(os.path.join(HERE, "submissions", CRUX_DIR, "main.py"), "crux_main")
    base = _load(os.path.join(HERE, "submissions", BASE_DIR, "main.py"), "base_main")
    agents = [crux.agent, base.agent] if cs_seat == 0 else [base.agent, crux.agent]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    steps = env.steps
    rew = [s.get("reward") for s in steps[-1]]
    valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[cs_seat] == max(valid) and max(valid) > 0) else 0
    # build my-advantage trajectory: (ships+8*planets+12*prod) margin, sampled every ~10 steps
    traj = []
    for t in range(0, len(steps), 8):
        o = steps[t][cs_seat]["observation"]
        if not o.get("planets"):
            continue
        myp, mys, myprod, opl, ops, opprod = _counts(o, cs_seat)
        adv = (mys - ops) + 8 * (myp - opl) + 12 * (myprod - opprod)
        traj.append((t, round(adv, 1), myp, opl))
    return {"seed": seed, "seat": cs_seat, "win": win, "steps": len(steps), "traj": traj}


def classify(g):
    """for a LOSS: led-then-lost vs behind-throughout, + crossover step (where adv last went +→-)."""
    tr = g["traj"]
    if not tr:
        return "empty", None, 0.0
    advs = [a for (_, a, _, _) in tr]
    peak = max(advs); peak_t = tr[advs.index(peak)][0]
    led = peak > 5.0
    # last index where adv was positive
    cross = None
    for (t, a, _, _) in tr:
        if a > 0:
            cross = t
    total = tr[-1][0] or 1
    frac = (cross / total) if cross is not None else 0.0
    if not led:
        kind = "behind_throughout"
    elif peak_t < 0.33 * total:
        kind = "early_lead_lost"
    elif peak_t < 0.66 * total:
        kind = "mid_lead_lost"
    else:
        kind = "late_lead_lost"
    return kind, peak, frac


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    sb = int(sys.argv[2]) if len(sys.argv) > 2 else 800000
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    tasks = []
    for i in range(n):
        tasks.append((sb + i, 0)); tasks.append((sb + i, 1))
    t0 = time.time(); games = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for r in ex.map(_game, tasks, chunksize=1):
            games.append(r)
    wins = sum(g["win"] for g in games); ng = len(games)
    losses = [g for g in games if not g["win"]]
    from collections import Counter
    cats = Counter()
    crossfracs = []
    for g in losses:
        kind, peak, frac = classify(g)
        cats[kind] += 1
        if kind.endswith("lead_lost"):
            crossfracs.append(frac)
    print(f"\n=== FORENSICS {CRUX_DIR} vs {BASE_DIR}: WR {wins/ng:.3f} ({wins}/{ng}), {len(losses)} losses, {time.time()-t0:.0f}s ===")
    print("LOSS taxonomy:")
    for k, v in cats.most_common():
        print(f"  {k:20s} {v:3d}  ({v/max(1,len(losses)):.0%})")
    if crossfracs:
        import statistics as st
        print(f"led-then-lost crossover at mean {st.mean(crossfracs):.0%} of game (n={len(crossfracs)})")
    # sample a few lead-lost trajectories
    print("\nsample led-then-lost trajectories (step:adv):")
    shown = 0
    for g in losses:
        kind, peak, frac = classify(g)
        if kind.endswith("lead_lost") and shown < 4:
            tr = g["traj"]
            s = " ".join(f"{t}:{a:+.0f}" for (t, a, _, _) in tr[::2])
            print(f"  seed {g['seed']} seat {g['seat']} ({kind}, peak {peak:+.0f}): {s}")
            shown += 1


if __name__ == "__main__":
    main()
