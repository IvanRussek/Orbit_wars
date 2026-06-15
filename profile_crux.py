"""Profile the crux compute hot-path: where do the milliseconds go in a rollout?
Times deepcopy(state), producer _plan, value_of, sim.step on a real mid-game state.
  python profile_crux.py [seed] [warm_steps]
"""
import os, sys, time, copy
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 80003
    warm = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    import torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    import crux_search as cx, sim as S
    cfg = cx.pm.ProducerLiteConfig()
    env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
    st = S.state_from_obs(env.steps[0][0]["observation"]); st["_me"] = 0
    m0, m1 = cx.pm.ProducerLiteMemory(), cx.pm.ProducerLiteMemory()
    for t in range(warm):
        a0 = cx._plan(st, 0, cfg, m0, 2); a1 = cx._plan(st, 1, cfg, m1, 2)
        S.step(st, [a0, a1], 2)
        if cx._elim(st, 0) or cx._elim(st, 1):
            break
    npl = len(st["planets"]); nfl = len(st["fleets"])
    print(f"state @step{st['step']}: planets={npl} fleets={nfl}")
    N = 200
    def timeit(fn, n=N):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t0) / n * 1e3   # ms

    t_copy = timeit(lambda: copy.deepcopy(st))
    mem = cx.pm.ProducerLiteMemory()
    t_plan = timeit(lambda: cx._plan(st, 0, cfg, mem, 2))
    t_val = timeit(lambda: cx.value_of(st, 0, 2))
    stc = copy.deepcopy(st)
    t_step = timeit(lambda: S.step(copy.deepcopy(stc), [[], []], 2))
    # one full rollout cost (H=18, producer both sides)
    base = cx._plan(st, 0, cfg, mem, 2)
    t_roll = timeit(lambda: cx._rollout(st, st["step"], 0, base, cfg, 2, 18), n=30)
    print(f"deepcopy(state)   = {t_copy:7.3f} ms")
    print(f"producer _plan    = {t_plan:7.3f} ms   <- called 2x/step in rollout")
    print(f"value_of          = {t_val:7.3f} ms")
    print(f"sim.step+deepcopy = {t_step:7.3f} ms")
    print(f"ONE rollout(H=18) = {t_roll:7.3f} ms   <- x NKEYS x crux-turns = overage cost")
    print(f"-> producer-calls dominate: ~{2*18*t_plan:.0f}ms/rollout from _plan alone")


if __name__ == "__main__":
    main()
