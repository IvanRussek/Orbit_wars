"""Batch-evaluate candidate configs against the diverse pool (paired seeds).

Each config = a delta over producer_v2s: {"name","KNOBS_2P","KNOBS_4P","OVERLAY"}.
Runs bench.py as a fresh subprocess per config (so CAND_CONFIG is read at import),
with controlled concurrency (each bench gets jobs = TOTAL_JOBS // concurrency).
All configs are scored on the SAME seeds → paired, low-variance ranking.

Usage:
  conda run -n ml_env python replikeit/eval/sweep.py configs.json \
      [--n2p 10] [--n4p 30] [--conc 5] [--total-jobs 30] [--tag batchA]
configs.json = [ {"name":"v0"}, {"name":"cons1","KNOBS_2P":{"max_waves_per_turn":3}}, ... ]
"""
import sys, os, json, time, argparse, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CAND = os.path.join(REPO, "replikeit", "bots", "cand", "main.py")
BENCH = os.path.join(HERE, "bench.py")


def run_cfg(cfg, n2p, n4p, jobs, tmpdir):
    name = cfg["name"]
    cfgpath = os.path.join(tmpdir, f"cfg_{name}.json")
    json.dump(cfg, open(cfgpath, "w"))
    env = dict(os.environ)
    env["CAND_CONFIG"] = cfgpath if any(k in cfg for k in ("KNOBS_2P", "KNOBS_4P", "OVERLAY")) else ""
    env["BENCH_N2P"] = str(n2p); env["BENCH_N4P"] = str(n4p); env["BENCH_JOBS"] = str(jobs)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = "1"
    jpath = os.path.join(tmpdir, f"res_{name}.json")
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, BENCH, CAND, "--json", jpath],
                       env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    comp = float("nan")
    for line in p.stdout.strip().splitlines()[::-1]:
        try:
            comp = float(line.strip()); break
        except ValueError:
            continue
    detail = {}
    if os.path.isfile(jpath):
        detail = json.load(open(jpath))
    return {"name": name, "composite": comp, "secs": round(dt, 1),
            "wr2p": detail.get("wr2p"), "place4p": detail.get("place4p"),
            "crashes": detail.get("crashes"), "by_opp": detail.get("by_opp", {}),
            "stderr_tail": p.stderr.strip().splitlines()[-3:] if comp != comp else []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs")
    ap.add_argument("--n2p", type=int, default=10)
    ap.add_argument("--n4p", type=int, default=30)
    ap.add_argument("--conc", type=int, default=5)
    ap.add_argument("--total-jobs", type=int, default=30)
    ap.add_argument("--tag", default="sweep")
    args = ap.parse_args()
    configs = json.load(open(args.configs))
    jobs_per = max(1, args.total_jobs // args.conc)
    tmpdir = tempfile.mkdtemp(prefix="sweep_")
    t0 = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=args.conc) as ex:
        futs = [ex.submit(run_cfg, c, args.n2p, args.n4p, jobs_per, tmpdir) for c in configs]
        for f in futs:
            r = f.result()
            results.append(r)
            print(f"  {r['name']:18s} comp={r['composite']:.4f} "
                  f"2p={r['wr2p']} 4p={r['place4p']} cr={r['crashes']} ({r['secs']}s)",
                  file=sys.stderr, flush=True)
            if r["stderr_tail"]:
                print("    ERR:", r["stderr_tail"], file=sys.stderr, flush=True)
    results.sort(key=lambda r: (r["composite"] if r["composite"] == r["composite"] else -1), reverse=True)
    print("\n=== RANKED ({:.0f}s total) ===".format(time.perf_counter() - t0), file=sys.stderr)
    for r in results:
        print(f"  {r['name']:18s} comp={r['composite']:.4f} 2p={r['wr2p']} 4p={r['place4p']}",
              file=sys.stderr)
    # append to log
    logp = os.path.join(REPO, "replikeit", "results", "sweep_log.tsv")
    with open(logp, "a") as fh:
        for r in results:
            fh.write(f"{args.tag}\t{r['name']}\t{r['composite']:.4f}\t{r['wr2p']}\t"
                     f"{r['place4p']}\t{r['crashes']}\t{json.dumps(r['by_opp'])}\n")
    json.dump(results, open(os.path.join(REPO, "replikeit", "results",
              f"sweep_{args.tag}.json"), "w"), indent=2)
    print(json.dumps({r["name"]: r["composite"] for r in results}))


if __name__ == "__main__":
    main()
