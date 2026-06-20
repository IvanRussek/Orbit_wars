"""Rigorous head-to-head gate: a relpos net (deployed greedy) vs an opponent submission.

Antithetic seeds (each seed played in BOTH seat orders -> cancels seat/map luck), n>=120, 2p and 4p,
reported with a lower-confidence bound (mean - z*se) so checkpoint selection is robust to the
"lucky snapshot". This is the RANKER for scarce ladder slots, not a ground-truth judge (the ladder is).

  python h2h_gate.py <net.pt> <opp_name> [n_pairs=60] [jobs=12] [modes=2,4]
n_pairs antithetic pairs -> 2*n_pairs games per mode.
"""
import os, sys, math, importlib.util
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def _opp_agent(opp_name):
    path = os.path.join(ROOT, "submissions", opp_name, "main.py")
    spec = importlib.util.spec_from_file_location("opp_" + opp_name, path)
    m = importlib.util.module_from_spec(spec); sys.modules["opp_" + opp_name] = m
    spec.loader.exec_module(m)
    return m.agent


def _game(args):
    net_pt, opp_name, seed, net_seat, nag = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        import az_actor_relpos as AR
        from kaggle_environments import make
        AR.load(net_pt)
        opp = _opp_agent(opp_name)
        if nag == 2:
            specs = [AR.agent, opp] if net_seat == 0 else [opp, AR.agent]
        else:
            specs = [opp] * nag; specs[net_seat] = AR.agent
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.run(specs)
        rew = [s.get("reward") for s in env.steps[-1]]
    valid = [r for r in rew if r is not None]
    return 1 if (valid and rew[net_seat] == max(valid) and max(valid) > 0) else 0


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def _gate(net_pt, opp_name, n_pairs, jobs, nag):
    tasks = []
    for i in range(n_pairs):
        seed = 50000 + i
        tasks.append((net_pt, opp_name, seed, 0, nag))   # antithetic: same seed, both seat orders
        tasks.append((net_pt, opp_name, seed, 1 if nag == 2 else (i % nag), nag))
    wins = 0; n = len(tasks)
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for w in ex.map(_game, tasks):
            wins += w
    p = wins / n
    se = math.sqrt(max(p * (1 - p), 1e-9) / n)
    lcb = p - 1.0 * se
    return p, lcb, n


def main():
    net_pt = sys.argv[1]; opp = sys.argv[2]
    n_pairs = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    modes = [int(x) for x in (sys.argv[5].split(",") if len(sys.argv) > 5 else ["2"])]
    base = "random-baseline"
    print(f"GATE {os.path.basename(net_pt)} vs {opp}", flush=True)
    for nag in modes:
        p, lcb, n = _gate(net_pt, opp, n_pairs, jobs, nag)
        bar = 0.5 if nag == 2 else 1.0 / nag
        verdict = "WIN" if lcb > bar else ("tie" if p >= bar else "lose")
        print(f"  {nag}p: WR={p:.3f} LCB={lcb:.3f} (n={n}, bar={bar:.2f}) -> {verdict}", flush=True)


if __name__ == "__main__":
    main()
