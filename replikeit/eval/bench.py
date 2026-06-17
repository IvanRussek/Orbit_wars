"""Ladder-correlated benchmark for an Orbit Wars candidate bot.

Plays the candidate vs a diverse scraped pool (pool.py) on the REAL kaggle engine:
  - 2p: candidate vs each opponent, seats balanced.
  - 4p: candidate + 3 distinct opponents per lobby, candidate seat rotated.
Scores a single composite in [0,1] (higher better), the autoresearch metric.

  2p win-rate          : ties = 0.5
  4p placement reward  : 1st=1.0, 2nd=2/3, 3rd=1/3, 4th=0.0  (rewards survival,
                         matching the 4p ladder: 1st=1pt, 2nd=1/3pt)
  composite            : W2*wr2p + W4*place4p   (default 0.5/0.5)

Usage:
  conda run -n ml_env python replikeit/eval/bench.py <candidate.py> \
      [--n2p 8] [--n4p 24] [--jobs 30] [--detail]
Last stdout line is the bare composite number (for autoresearch Verify).
"""
import sys, os, time, argparse, warnings, contextlib, io, itertools, json

# CRITICAL: pin 1 math thread per worker — torch defaults to all cores, so N parallel
# games each spawn N threads → oversubscription thrashing (~25x slower). Must be set
# before any worker imports torch (fork inherits this env).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pool as POOL


def _make_run(specs, seed, players):
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run(specs)
    final = env.steps[-1]
    rewards = [s.reward for s in final]
    statuses = [s.status for s in final]
    obs = final[0].observation
    scores = [0] * players
    for p in obs["planets"]:
        if p[1] != -1:
            scores[p[1]] += p[5]
    for f in obs["fleets"]:
        scores[f[1]] += f[6]
    return rewards, scores, statuses, len(env.steps)


def _play(job):
    """One game. job = (mode, cand, opps_tuple, cand_seat, seed)."""
    mode, cand, opps, cand_seat, seed = job
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    players = 2 if mode == "2p" else 4
    specs = list(opps)
    specs.insert(cand_seat, cand)
    try:
        rewards, scores, statuses, nsteps = _make_run(specs, seed, players)
    except Exception as e:
        return {"mode": mode, "opp": opps[0], "ok": False, "err": f"{type(e).__name__}:{e}"}
    cand_status = str(statuses[cand_seat])
    cand_crashed = ("DONE" not in cand_status and "ACTIVE" not in cand_status
                    and "INACTIVE" not in cand_status)
    # 2p win/loss from engine reward
    cand_r = rewards[cand_seat]
    others_r = [rewards[i] for i in range(players) if i != cand_seat]
    if cand_r > max(others_r):
        wl = 1.0
    elif cand_r == max(others_r):
        wl = 0.5
    else:
        wl = 0.0
    # 4p placement by final score (ships)
    cand_sc = scores[cand_seat]
    rank = 1 + sum(1 for i in range(players) if i != cand_seat and scores[i] > cand_sc)
    place = (players - rank) / (players - 1)  # 1st->1.0 ... last->0.0
    cand_margin = cand_sc - max(scores[i] for i in range(players) if i != cand_seat)
    return {"mode": mode, "opp": opps[0] if mode == "2p" else "mix",
            "ok": True, "crashed": cand_crashed, "wl": wl, "place": place,
            "margin": cand_margin, "steps": nsteps}


def _active_pool():
    """POOL by default; override with BENCH_POOL=comma,sep,paths for hard-set checks."""
    ov = os.environ.get("BENCH_POOL", "").strip()
    if ov:
        return [os.path.abspath(p) for p in ov.split(",") if p.strip()]
    return POOL.pool_paths()


def build_jobs(cand, n2p, n4p, base_seed=7000):
    jobs = []
    paths = _active_pool()
    # 2p: candidate vs each opp, seats balanced over n2p games
    for oi, opp in enumerate(paths):
        for g in range(n2p):
            seat = g % 2
            seed = base_seed + oi * 100 + g
            jobs.append(("2p", cand, (opp,), seat, seed))
    # 4p: lobbies of candidate + 3 distinct opps, rotate combos + cand seat
    combos = list(itertools.combinations(paths, 3))
    for g in range(n4p):
        opps = combos[g % len(combos)]
        seat = g % 4
        seed = base_seed + 50000 + g
        jobs.append(("4p", cand, opps, seat, seed))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--n2p", type=int, default=int(os.environ.get("BENCH_N2P", 8)))
    ap.add_argument("--n4p", type=int, default=int(os.environ.get("BENCH_N4P", 24)))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("BENCH_JOBS", 30)))
    ap.add_argument("--w2p", type=float, default=0.5)
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    cand = os.path.abspath(args.candidate)
    jobs = build_jobs(cand, args.n2p, args.n4p)
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for r in ex.map(_play, jobs):
            results.append(r)

    ok = [r for r in results if r.get("ok")]
    crashed = sum(1 for r in ok if r.get("crashed"))
    r2 = [r for r in ok if r["mode"] == "2p"]
    r4 = [r for r in ok if r["mode"] == "4p"]
    wr2p = sum(r["wl"] for r in r2) / len(r2) if r2 else float("nan")
    place4p = sum(r["place"] for r in r4) / len(r4) if r4 else float("nan")
    # per-opponent 2p breakdown
    _names = POOL.pool_names()
    names = type("_N", (), {"get": staticmethod(lambda p, d=None: _names.get(p, os.path.basename(p)))})()
    by_opp = {}
    for r in r2:
        by_opp.setdefault(r["opp"], []).append(r["wl"])
    composite = args.w2p * wr2p + (1 - args.w2p) * place4p

    secs = time.perf_counter() - t0
    if args.detail:
        print("=== 2p vs pool ===", file=sys.stderr)
        for opp, wls in sorted(by_opp.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
            print(f"  {names.get(opp, opp):14s} WR={sum(wls)/len(wls):.3f} n={len(wls)}", file=sys.stderr)
        print(f"=== 2p WR={wr2p:.3f} | 4p place={place4p:.3f} | "
              f"crashes={crashed}/{len(ok)} | failed={len(results)-len(ok)} | "
              f"{secs:.0f}s ({secs/max(1,len(results)):.2f}s/game) ===", file=sys.stderr)
    if args.json:
        json.dump({"composite": composite, "wr2p": wr2p, "place4p": place4p,
                   "crashes": crashed, "n2p": len(r2), "n4p": len(r4),
                   "by_opp": {names.get(k, k): sum(v)/len(v) for k, v in by_opp.items()}},
                  open(args.json, "w"), indent=2)
    # crash penalty: a candidate that times out / errors must score terribly
    if crashed > 0.05 * max(1, len(ok)):
        composite -= 0.5 * (crashed / max(1, len(ok)))
    print(f"{composite:.4f}")


if __name__ == "__main__":
    main()
