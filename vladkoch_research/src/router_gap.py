"""Oracle-router gap: does inference-time merging of our bots beat the best single bot?

On a ladder opponents are fixed/non-adaptive, so a RANDOM mixture over our bots is a convex
combination of their field win-rates and cannot exceed the best single bot. An OPPONENT-ADAPTIVE
router (detect the opponent, play the bot that counters it) CAN exceed it -- but only if our bots
have RPS coverage (different bots are best against different opponents). This script measures the
upper bound on that gain: the oracle-router field-WR (per-opponent best candidate) minus the best
single candidate's field-WR. Gap ~ 0 => routing is dead; large gap => a cheap merge>max lever.

  python router_gap.py [n_per_pair=24] [jobs=16]
"""
import os, sys, time, importlib.util
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

CANDIDATES = ["pcrux_4pagg", "producer_v2s", "rlres_v1", "crux_v1", "pcrux_g4", "hsearch_v1"]
OPP_DIR = os.path.join(ROOT, "opponents")


def _candidate_paths():
    return {c: os.path.join(ROOT, "submissions", c, "main.py") for c in CANDIDATES}


def _opponent_paths():
    files = [f for f in os.listdir(OPP_DIR) if f.endswith(".py")]
    return {os.path.splitext(f)[0][:16]: os.path.join(OPP_DIR, f) for f in sorted(files)}


def _load_agent(path):
    modname = "ag_" + os.path.basename(os.path.dirname(path) or path).replace("-", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(modname, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[modname] = m
    spec.loader.exec_module(m)
    for name in ("agent", "act"):
        fn = getattr(m, name, None)
        if callable(fn):
            return fn
    raise RuntimeError("no agent in " + path)


def _game(args):
    cand_name, cand_path, opp_name, opp_path, seed, cand_seat = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
        fa, fb = _load_agent(cand_path), _load_agent(opp_path)
        specs = [fa, fb] if cand_seat == 0 else [fb, fa]
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run(specs)
        rew = [s.get("reward") for s in env.steps[-1]]
    valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[cand_seat] == max(valid) and max(valid) > 0) else 0
    return cand_name, opp_name, win


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings
    warnings.filterwarnings("ignore")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    cands = {c: p for c, p in _candidate_paths().items() if os.path.exists(p)}
    opps = _opponent_paths()
    wins = {c: {o: 0 for o in opps} for c in cands}
    cnt = {c: {o: 0 for o in opps} for c in cands}
    t0 = time.time()
    print(f"=== ROUTER GAP  n={n}/pair  cands={len(cands)} opps={len(opps)} jobs={jobs} ===", flush=True)
    print("            " + "".join(f"{o[:9]:>10}" for o in opps) + "   field", flush=True)
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for cn, cp in cands.items():
            tasks = [(cn, cp, on, op, 20000 + i, i % 2) for on, op in opps.items() for i in range(n)]
            for _, on, w in ex.map(_game, tasks):
                wins[cn][on] += w
                cnt[cn][on] += 1
            row = f"{cn[:12]:12}" + "".join(f"{wins[cn][o]/cnt[cn][o]:10.2f}" for o in opps)
            fw = sum(wins[cn].values()) / sum(cnt[cn].values())
            print(row + f"{fw:8.3f}   [{time.time()-t0:.0f}s]", flush=True)
    field_wr = {c: sum(wins[c].values()) / sum(cnt[c].values()) for c in cands}
    best_single = max(field_wr, key=field_wr.get)
    oracle = sum(max(wins[c][o] / cnt[c][o] for c in cands) for o in opps) / len(opps)
    print("\n=== field-WR (avg over diverse pool) ===")
    for c in sorted(cands, key=lambda x: -field_wr[x]):
        print(f"  {c:14} {field_wr[c]:.3f}")
    print(f"\nbest single   = {best_single}  {field_wr[best_single]:.3f}")
    print(f"oracle router = {oracle:.3f}")
    print(f"GAP (oracle - best single) = {oracle - field_wr[best_single]:+.3f}")
    print("\nper-opponent best candidate (the router's coverage):")
    for o in opps:
        bc = max(cands, key=lambda c: wins[c][o] / cnt[c][o])
        print(f"  {o:18} -> {bc:14} {wins[bc][o]/cnt[bc][o]:.2f}")


if __name__ == "__main__":
    main()
