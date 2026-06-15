"""Sweep crux_search configs vs producer: WR + crux-decide-SECONDS/game (the real overage cost).
Goal = max WR vs producer s.t. sec/game <= ~55 (Kaggle overage pool). Reports a table.

  python crux_sweep.py [n_pairs] [seed_base] [jobs]
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); NA = 2

# name, LO, HI, MARGIN, MAX_CRUX, H, NKEYS, ROLLOUT  (KEYS=base,enemyprod,streamcat,cheapest,neareta,droplow,assign)
CONFIGS = [
    ("prod_k6_ref",   0.12, 0.88, 0.01, 14, 24, 6, "producer"),   # accuracy target ~0.917, ~110s
    ("clone_k6",      0.12, 0.88, 0.01, 14, 24, 6, "clone"),      # SAME but clone rollout (~8x faster) - WR retained?
    ("clone_heavy",   0.10, 0.90, 0.01, 25, 24, 6, "clone"),      # afford MORE crux (cheap clone rollout)
    ("clone_deep",    0.10, 0.90, 0.01, 25, 30, 6, "clone"),      # + deeper horizon
]


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


_G = {}


def _load():
    if _G:
        return _G
    import torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    import crux_search as cx, sim as S
    _G.update(cx=cx, S=S, BASE=cx.pm.ProducerLiteConfig())
    return _G


def _set_cfg(cx, c):
    _, lo, hi, mg, mc, h, nk, ro = c
    cx.CRUX_LO, cx.CRUX_HI, cx.CRUX_MARGIN = lo, hi, mg
    cx.MAX_CRUX, cx.K_HORIZON, cx.NKEYS, cx.ROLLOUT_MODE = mc, h, nk, ro


def _game(args):
    c, seed, cs_seat = args
    import contextlib, io
    g = _load(); cx = g["cx"]; S = g["S"]; _set_cfg(cx, c)
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(NA)
    state = g["S"].state_from_obs(env.steps[0][0]["observation"])
    mem_cs = cx.pm.ProducerLiteMemory(); mem_op = cx.pm.ProducerLiteMemory()
    budget = {"used": 0}; op_seat = 1 - cs_seat; csec = 0.0
    for t in range(cx.MAX_STEPS):
        acts = [None, None]
        t0 = time.perf_counter()
        moves, dev = cx.crux_decide(state, cs_seat, g["BASE"], mem_cs, NA, budget)
        csec += time.perf_counter() - t0
        acts[cs_seat] = moves
        acts[op_seat] = cx._plan(state, op_seat, g["BASE"], mem_op, NA)
        S.step(state, acts, NA)
        if cx._elim(state, 0) or cx._elim(state, 1):
            break
    sc = S.score(state, NA); mx = max(sc)
    win = 1 if (mx > 0 and sc[cs_seat] == mx) else 0
    return (c[0], win, csec, budget["used"])


def main():
    n_pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    seed_base = int(sys.argv[2]) if len(sys.argv) > 2 else 80000
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    tasks = []
    for c in CONFIGS:
        for i in range(n_pairs):
            tasks.append((c, seed_base + i, 0)); tasks.append((c, seed_base + i, 1))
    agg = {c[0]: [0, 0, 0.0, 0] for c in CONFIGS}   # wins, n, csec, crux_used
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for name, win, csec, used in ex.map(_game, tasks, chunksize=1):
            a = agg[name]; a[0] += win; a[1] += 1; a[2] += csec; a[3] += used
    print(f"\n=== crux_search config sweep vs producer  n={2*n_pairs}/config  wall={time.time()-t0:.0f}s ===")
    print(f"{'config':16} {'WR':>6} {'sec/game':>9} {'crux/game':>10}")
    for c in CONFIGS:
        a = agg[c[0]]; n = max(1, a[1])
        print(f"{c[0]:16} {a[0]/n:>6.3f} {a[2]/n:>9.1f} {a[3]/n:>10.1f}", flush=True)
    print("budget target: sec/game <= ~55 (Kaggle overage). Pick highest WR under budget.")


if __name__ == "__main__":
    main()
