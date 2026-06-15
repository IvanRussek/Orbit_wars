"""Faithful DEPLOYED-bot gate: crux_v1 (real kaggle env, real overage budget) vs
a baseline, 2p seat-balanced, parallel (1 game/worker -> no module-reuse leak).
Measures true win-rate AND timing safety (worst turn, non-DONE statuses).

  .venv/bin/python env_gate.py [n_pairs] [seed_base] [jobs] [base_dir]
  base_dir default producer_v2s (the rollout-opponent model = the ladder clone class)
"""
import os, sys, time, importlib.util
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = sys.argv[4] if len(sys.argv) > 4 else "producer_v2s"


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m); return m


def _game(args):
    seed, cs_seat = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    crux = _load(os.path.join(HERE, "submissions", os.environ.get("CRUX_DIR","crux_v1"), "main.py"), "crux_main")
    base = _load(os.path.join(HERE, "submissions", BASE_DIR, "main.py"), "base_main")
    times = []
    co = crux.agent
    def timed(obs):
        t = time.perf_counter(); r = co(obs); times.append(time.perf_counter() - t); return r
    agents = [timed, base.agent] if cs_seat == 0 else [base.agent, timed]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    st = env.steps[-1]
    rew = [s.get("reward") for s in st]
    valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[cs_seat] == max(valid) and max(valid) > 0) else 0
    cs_status = st[cs_seat]["status"]
    return {"seed": seed, "cs_seat": cs_seat, "win": win, "status": cs_status,
            "worst": round(max(times), 2) if times else 0, "n_crux": sum(1 for d in times if d > 1),
            "steps": len(env.steps), "rew": rew}


def main():
    n_pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    seed_base = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 14
    tasks = []
    for i in range(n_pairs):
        tasks.append((seed_base + i, 0)); tasks.append((seed_base + i, 1))
    t0 = time.time(); games = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for r in ex.map(_game, tasks, chunksize=1):
            games.append(r)
            if len(games) % 8 == 0:
                w = sum(x["win"] for x in games)
                print(f"...{len(games)}/{len(tasks)}  wr={w/len(games):.3f}  {time.time()-t0:.0f}s", flush=True)
    w = sum(x["win"] for x in games); n = len(games)
    bad = [x for x in games if x["status"] != "DONE"]
    worst = max(x["worst"] for x in games); avg_crux = sum(x["n_crux"] for x in games) / n
    print(f"\ncrux_v1 (DEPLOYED, real budget) vs {BASE_DIR}  2p seat-balanced  n={n}")
    print(f"WIN-RATE = {w/n:.3f}  ({w}/{n})   wall={time.time()-t0:.0f}s")
    print(f"avg crux/game = {avg_crux:.1f}   worst turn = {worst:.2f}s   non-DONE statuses = {len(bad)}")
    if bad:
        print("  BAD:", [(x['seed'], x['status'], x['worst']) for x in bad[:5]])


if __name__ == "__main__":
    main()
