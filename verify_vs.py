"""Quick gate: az_train3 net (greedy) vs an arbitrary opponent submission.
  python verify_vs.py <model.pt> <opp_submission_name> [n=20] [jobs=10]
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_actor3 as A


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def _game(args):
    model, opp, seed, az_seat = args
    import contextlib, io, importlib.util
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    A.load(model)
    spec = importlib.util.spec_from_file_location("opp", os.path.join(HERE, "submissions", opp, "main.py"))
    om = importlib.util.module_from_spec(spec); sys.modules["opp"] = om; spec.loader.exec_module(om)
    st = {"l": 0, "t": 0}
    def az_agent(obs):
        a = A.act(obs); st["l"] += len(a); st["t"] += 1; return a
    agents = [az_agent, om.agent] if az_seat == 0 else [om.agent, az_agent]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    rew = [s.get("reward") for s in env.steps[-1]]
    valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[az_seat] == max(valid) and max(valid) > 0) else 0
    return win, st["l"] / max(1, st["t"])


def main():
    model = sys.argv[1]; opp = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(model, opp, 8000 + i, i % 2) for i in range(n)]
    wins = 0; lpt = 0.0
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for w, l in ex.map(_game, tasks):
            wins += w; lpt += l
    print(f"=== AZ3 {os.path.basename(model)} vs {opp}: WR {wins/n:.3f} ({wins}/{n}), launch/turn {lpt/n:.2f}", flush=True)


if __name__ == "__main__":
    main()
