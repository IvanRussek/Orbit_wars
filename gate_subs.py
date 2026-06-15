"""Submission-vs-submission gate via env.run (REAL Kaggle timing: actTimeout + overage enforced).
  python gate_subs.py <subA> <subB> [n=20] [jobs=10]
Reports A's WR vs B, seat-balanced.
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def _agent(name):
    import importlib.util
    sp = importlib.util.spec_from_file_location("ag_" + name, os.path.join(HERE, "submissions", name, "main.py"))
    m = importlib.util.module_from_spec(sp); sys.modules["ag_" + name] = m; sp.loader.exec_module(m)
    return m.agent


def _game(args):
    a, b, seed, a_seat = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    fa, fb = _agent(a), _agent(b)
    agents = [fa, fb] if a_seat == 0 else [fb, fa]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    rew = [s.get("reward") for s in env.steps[-1]]
    valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[a_seat] == max(valid) and max(valid) > 0) else 0
    return win


def main():
    a, b = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    tasks = [(a, b, 90000 + i, i % 2) for i in range(n)]
    wins = 0
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for w in ex.map(_game, tasks):
            wins += w
    print(f"=== {a} vs {b}: WR {wins/n:.3f} ({wins}/{n}) [real env.run timing] ===", flush=True)


if __name__ == "__main__":
    main()
