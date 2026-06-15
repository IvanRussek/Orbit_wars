"""
Pool-aware 4p A/B: seats = [A, B, pool1, pool2] over all seat rotations.
Metric: P(A outranks B) by final reward (ties 0.5), ignoring pool members.
This matches the real ladder question "does A score better than B in mixed
lobbies" — our old 2xA-vs-2xB protocol missed vickimar-family dynamics.

  python cv4p_pool.py --a X/main.py --b Y/main.py --pool p1.py p2.py -n 150 --jobs 24 --out r.json
"""
import os, sys, json, time, argparse, itertools
import warnings
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor


def _one(task):
    a, b, p1, p2, seed, arrangement = task
    import warnings, contextlib, io
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    agents = [None] * 4
    agents[arrangement[0]] = a
    agents[arrangement[1]] = b
    rest = [i for i in range(4) if i not in arrangement[:2]]
    agents[rest[0]] = p1
    agents[rest[1]] = p2
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    try:
        env.run(agents)
    except Exception as e:
        return {"crash": str(e)}
    rew = [s.reward if s.reward is not None else -1 for s in env.steps[-1]]
    ra, rb = rew[arrangement[0]], rew[arrangement[1]]
    return {"win": 1.0 if ra > rb else (0.5 if ra == rb else 0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("-n", type=int, default=150)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed0", type=int, default=6000)
    args = ap.parse_args()

    arrangements = list(itertools.permutations(range(4), 2))  # (a_seat, b_seat)
    tasks = []
    for g in range(args.n):
        arr = arrangements[g % len(arrangements)]
        p1 = args.pool[g % len(args.pool)]
        p2 = args.pool[(g // 2) % len(args.pool)]
        tasks.append((args.a, args.b, p1, p2, args.seed0 + g, arr))
    wins = 0.0; ngames = 0; crashes = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for i, r in enumerate(ex.map(_one, tasks, chunksize=1)):
            if "crash" in r:
                crashes += 1
            else:
                wins += r["win"]; ngames += 1
            if (i + 1) % 25 == 0:
                print(f"[{i+1}/{len(tasks)}] {time.time()-t0:.0f}s wrA={wins/max(1,ngames):.3f}", flush=True)
    res = {"a": args.a, "b": args.b, "pool": args.pool, "n": ngames,
           "wrA_over_B": round(wins / max(1, ngames), 3), "crashes": crashes}
    print(json.dumps(res))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
