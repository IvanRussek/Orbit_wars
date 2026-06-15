"""Test the UN-ANCHORED native policy ALONE (no search) vs producer — is there a base better than producer?
  python native_gate.py [n=30] [jobs=12]
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def _game(args):
    seed, nat_seat = args
    import contextlib, io, importlib.util
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    import crux_search as cx
    from orbital import robust_aim
    sp = importlib.util.spec_from_file_location("prod", os.path.join(HERE, "submissions", "producer_v2s", "main.py"))
    prod = importlib.util.module_from_spec(sp); sys.modules["prod"] = prod; sp.loader.exec_module(prod)
    st = {"l": 0, "t": 0}
    def nat_agent(obs):
        planets = obs.get("planets", []); av = obs.get("angular_velocity", 0.05); me = int(obs.get("player", 0))
        raw = cx._native_plan(planets, av, me)
        # re-aim via robust_aim for real-game land fidelity
        pmap = {p[0]: p for p in planets}; moves = []
        for src_id, _, ships in raw:
            sp_ = pmap.get(src_id)
            tgt = None
            # _native_plan already chose a target implicitly via angle; just trust its angle (solve_intercept)
            moves.append([src_id, _, ships])
        st["l"] += len(raw); st["t"] += 1
        return raw
    agents = [nat_agent, prod.agent] if nat_seat == 0 else [prod.agent, nat_agent]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    rew = [s.get("reward") for s in env.steps[-1]]
    valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[nat_seat] == max(valid) and max(valid) > 0) else 0
    return win, st["l"] / max(1, st["t"])


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    tasks = [(90000 + i, i % 2) for i in range(n)]
    wins = 0; lpt = 0.0
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for w, l in ex.map(_game, tasks):
            wins += w; lpt += l
    print(f"=== NATIVE policy (no search) vs producer: WR {wins/n:.3f} ({wins}/{n}), launch/turn {lpt/n:.2f} ===", flush=True)


if __name__ == "__main__":
    main()
