"""Parallel field gate: ONE candidate vs a panel of diverse opponents on the real
orbit_wars engine. Ladder-faithful proxy = robustness across the heterogeneous
field (NOT just the producer-clone, which is proven anti-correlated).

Usage:
  CX_MARGIN=0.10 python field_gate.py <cand/main.py> -n 24 --players 2 --jobs 10 \
      --opps opponents/penguin069_vk_edits.py opponents/kuni05_producer_1240.py ...
The candidate reads CX_* env knobs (set before launch); opponents are fixed files.
"""
import sys, os, time, argparse, warnings, contextlib, io
warnings.filterwarnings("ignore")
import multiprocessing as mp

REPO = os.path.dirname(os.path.abspath(__file__))


def _init():
    os.chdir(REPO)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")


def _one(task):
    cand, opp, seed, players = task
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from harness import _run_one
    a_seat = seed % players
    if players == 2:
        specs = [cand, opp] if a_seat == 0 else [opp, cand]
    else:
        specs = [opp] * players
        specs[a_seat] = cand
    t0 = time.perf_counter()
    try:
        rewards, scores, nsteps = _run_one(specs, seed, players)
    except Exception as e:
        return (opp, None, 0, time.perf_counter() - t0)
    a_r = rewards[a_seat]
    b = max(rewards[i] for i in range(players) if i != a_seat)
    win = 1.0 if a_r > b else (0.5 if a_r == b else 0.0)
    return (opp, win, nsteps, time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--opps", nargs="+", required=True)
    ap.add_argument("-n", type=int, default=24)
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=300000)
    args = ap.parse_args()

    cand = os.path.abspath(args.cand)
    opps = [os.path.abspath(o) for o in args.opps]
    tasks = []
    for opp in opps:
        for g in range(args.n):
            tasks.append((cand, opp, args.seed0 + g, args.players))

    cfg = {k: os.environ[k] for k in sorted(os.environ) if k.startswith("CX_")}
    print(f"CAND {os.path.basename(os.path.dirname(cand))}  cfg={cfg or '(pcrux defaults)'}  "
          f"n={args.n}/opp  {args.players}p  jobs={args.jobs}")
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    agg = {opp: [] for opp in opps}
    times = []
    with ctx.Pool(args.jobs, initializer=_init) as pool:
        for opp, win, nsteps, dt in pool.imap_unordered(_one, tasks):
            agg[opp].append(win)
            times.append(dt)

    field = []
    for opp in opps:
        ws = agg[opp]
        played = [w for w in ws if w is not None]
        crashes = len(ws) - len(played)
        wr = sum(played) / len(played) if played else float("nan")
        field.append(wr)
        label = os.path.basename(opp)[:-3]
        print(f"  {label:38s} WR={wr:.3f}  n={len(played)}  crash={crashes}")
    favg = sum(field) / len(field) if field else float("nan")
    print(f"  --> FIELD-AVG WR = {favg:.3f}   "
          f"({time.perf_counter()-t0:.0f}s, {sum(times)/max(1,len(times)):.2f}s/game)")


if __name__ == "__main__":
    main()
