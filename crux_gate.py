"""Gate crux_search (wraps v2s + crux deep-rollout) vs producer_v2s, 2p, seat-
balanced. Does spending overage on contested crux turns beat plain producer?

  .venv/bin/python crux_gate.py [n_pairs] [seed_base] [jobs] [max_crux] [horizon]
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
NA = 2


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


_G = {}


def _load():
    if _G:
        return _G
    import torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    import crux_search as cx
    import sim as S
    if len(sys.argv) > 4:
        cx.MAX_CRUX = int(sys.argv[4])
    if len(sys.argv) > 5:
        cx.K_HORIZON = int(sys.argv[5])
    if len(sys.argv) > 6:
        cx.ROLLOUT_MODE = sys.argv[6]
    if len(sys.argv) > 7:
        cx.TERMINAL_MODE = sys.argv[7]
    if len(sys.argv) > 8:
        cx.NKEYS = int(sys.argv[8])
    if os.environ.get("CRUX_OPP") == "v2s":
        cx.OPP_CFG = cx._v2s_cfg()
    _G.update(cx=cx, S=S, BASE=cx.pm.ProducerLiteConfig())
    return _G


def _initial(g, seed):
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(NA)
    return g["S"].state_from_obs(env.steps[0][0]["observation"])


def _game(args):
    seed, cs_seat = args
    g = _load(); cx = g["cx"]; S = g["S"]; state = _initial(g, seed)
    mem_cs = cx.pm.ProducerLiteMemory(); mem_op = cx.pm.ProducerLiteMemory()
    budget = {"used": 0}; op_seat = 1 - cs_seat
    n_dev = 0
    for t in range(cx.MAX_STEPS):
        acts = [None, None]
        moves, dev = cx.crux_decide(state, cs_seat, g["BASE"], mem_cs, NA, budget)
        acts[cs_seat] = moves
        if dev:
            n_dev += 1
        acts[op_seat] = cx._plan(state, op_seat, g["BASE"], mem_op, NA)
        S.step(state, acts, NA)
        if cx._elim(state, 0) or cx._elim(state, 1):
            break
    sc = S.score(state, NA); mx = max(sc)
    win = 1 if (mx > 0 and sc[cs_seat] == mx) else 0
    return {"seed": seed, "cs_seat": cs_seat, "win": win, "crux_used": budget["used"],
            "deviations": n_dev, "score": [round(x, 1) for x in sc]}


def main():
    n_pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    seed_base = int(sys.argv[2]) if len(sys.argv) > 2 else 80000
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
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
    dev = sum(x["deviations"] for x in games); cru = sum(x["crux_used"] for x in games)
    print(f"\ncrux_search vs v2s  2p seat-balanced  n={n} ({n_pairs} pairs)")
    print(f"WIN-RATE = {w/n:.3f}  ({w}/{n})   wall={time.time()-t0:.0f}s")
    print(f"avg crux-searches/game = {cru/n:.1f}   avg deviations/game = {dev/n:.2f}")
    print("(0.50 = no edge / byte-identical; >0.50 = crux search helps)")


if __name__ == "__main__":
    main()
