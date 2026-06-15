"""
Parallel CV tournament: candidates vs baseline(s) on the exact engine.

Each game runs in its own process (pool), seats balanced:
- 2p: seat-swapped pairs, n games per pair.
- 4p: balanced 2xA vs 2xB, all 3 distinct seat arrangements rotated.

Usage:
  .venv/bin/python cv_tournament.py --pairs pairs.txt -n 30 --players 2 --jobs 14
  pairs.txt lines: "candidate_path<TAB>baseline_path" (or via --cands/--base).
"""
import os, sys, time, json, argparse, itertools
import warnings
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))


def _one_game(task):
    A, B, seed, players, a_seats = task
    import warnings, contextlib, io
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    if players == 2:
        specs = [A, B] if a_seats == (0,) else [B, A]
    else:
        specs = [B] * 4
        for s in a_seats:
            specs[s] = A
    try:
        env.run(specs)
    except Exception as e:
        return {"crash": f"{type(e).__name__}: {e}", "A": A, "B": B, "seed": seed}
    final = env.steps[-1]
    rewards = [s.reward if s.reward is not None else -1e9 for s in final]
    obs = final[0].observation
    scores = [0.0] * players
    for p in obs["planets"]:
        if p[1] != -1:
            scores[p[1]] += p[5]
    for f in obs["fleets"]:
        scores[f[1]] += f[6]
    a_set = set(a_seats)
    a_r = max(rewards[i] for i in a_set)
    b_r = max(rewards[i] for i in range(players) if i not in a_set)
    a_sc = max(scores[i] for i in a_set)
    b_sc = max(scores[i] for i in range(players) if i not in a_set)
    return {"A": A, "B": B, "seed": seed, "win": 1.0 if a_r > b_r else (0.5 if a_r == b_r else 0.0),
            "margin": a_sc - b_sc, "steps": len(env.steps)}


def tournament(pairs, n, players, jobs, base_seed=2000):
    tasks = []
    for A, B in pairs:
        for g in range(n):
            seed = base_seed + g
            if players == 2:
                a_seats = (0,) if g % 2 == 0 else (1,)
            else:
                arrangements = [(0, 1), (0, 2), (0, 3)]  # 2x2 partitions of 4 seats
                a_seats = arrangements[g % 3]
            tasks.append((A, B, seed, players, a_seats))
    agg = {}
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(_one_game, t): t for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            key = (r["A"], r["B"])
            a = agg.setdefault(key, {"wins": 0.0, "n": 0, "margins": [], "crashes": 0})
            if "crash" in r:
                a["crashes"] += 1
            else:
                a["wins"] += r["win"]
                a["n"] += 1
                a["margins"].append(r["margin"])
            if done % 10 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] {time.time()-t0:.0f}s", flush=True)
    out = []
    for (A, B), a in sorted(agg.items()):
        wr = a["wins"] / a["n"] if a["n"] else float("nan")
        mg = sum(a["margins"]) / len(a["margins"]) if a["margins"] else float("nan")
        out.append({"A": A, "B": B, "players": players, "n": a["n"], "wr": round(wr, 3),
                    "margin": round(mg, 1), "crashes": a["crashes"]})
        print(f"{os.path.basename(A):40s} vs {os.path.basename(B):35s} "
              f"{players}p WR={wr:.3f} margin={mg:+.0f} n={a['n']} crash={a['crashes']}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("-n", type=int, default=30)
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=2000)
    args = ap.parse_args()
    pairs = [(c, b) for c in args.cands for b in args.base if c != b]
    res = tournament(pairs, args.n, args.players, args.jobs, base_seed=args.seed)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
        print("saved ->", args.out)
