"""THESIS TEST (no training): can a 1-step value (value_mlp on S1) RANK candidate plans like the deep rollout?
For sampled crux states: per candidate, deep_val = _rollout(H24) vs onestep_val = value_of(step(state,[plan,opp])).
Measures argmax-agreement + Spearman. High -> value-net path viable (train stronger). Low -> 1-step can't rank.
  python vnet_probe.py [n_games=60] [jobs=12]
"""
import os, sys, copy, random
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def _spearman(a, b):
    n = len(a)
    if n < 2:
        return 0.0
    ra = {v: i for i, v in enumerate(sorted(range(n), key=lambda i: a[i]))}
    rb = {v: i for i, v in enumerate(sorted(range(n), key=lambda i: b[i]))}
    d2 = sum((ra[i] - rb[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def _game(args):
    seed, = args
    import contextlib, io, torch
    torch.set_grad_enabled(False); torch.set_num_threads(1)
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    import sim as S, crux_search as cx
    cx.ROLLOUT_MODE = "producer"
    env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
    st = S.state_from_obs(env.steps[0][0]["observation"]); cfg = cx.pm.ProducerLiteConfig()
    m0, m1 = cx.pm.ProducerLiteMemory(), cx.pm.ProducerLiteMemory()
    rows = []  # (argmax_agree, spearman, n_cand)
    for t in range(cx.MAX_STEPS):
        a0 = cx._plan(st, 0, cfg, m0, 2); a1 = cx._plan(st, 1, cfg, m1, 2)
        # probe seat0 on contested turns with launches
        v = cx.value_of(st, 0, 2)
        if 0.2 <= v <= 0.8 and a0 and 30 < t < 230 and len(st["planets"]) <= 32:
            stm = dict(st); stm["_me"] = 0
            deep, one = [], []
            for k in cx.KEYS[:6]:
                plan = cx._make_plan(k, a0, stm)
                dv = cx._rollout(stm, st["step"], 0, plan, cfg, 2, 24)
                s1 = copy.deepcopy(st)
                S.step(s1, [plan, a1], 2)               # apply candidate + producer opp, one real step
                ov = cx.value_of(s1, 0, 2)
                deep.append(dv); one.append(ov)
            agree = 1 if int(max(range(len(deep)), key=lambda i: deep[i])) == int(max(range(len(one)), key=lambda i: one[i])) else 0
            rows.append((agree, _spearman(one, deep)))
        S.step(st, [a0, a1], 2)
        if cx._elim(st, 0) or cx._elim(st, 1):
            break
    return rows


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    allr = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for rows in ex.map(_game, [(80000 + i,) for i in range(n)]):
            allr.extend(rows)
    if not allr:
        print("no probe states"); return
    import statistics as st
    agree = st.mean(r[0] for r in allr); sp = st.mean(r[1] for r in allr)
    print(f"=== VALUE-NET THESIS PROBE: {len(allr)} crux states, 6 candidates each ===")
    print(f"argmax(1-step value) == argmax(deep rollout): {agree:.3f}  (random ~0.167)")
    print(f"mean Spearman(1-step value, deep rollout):    {sp:.3f}  (0=no rank info, 1=perfect)")
    print("HIGH (agree>0.4, sp>0.3) -> value-net path viable; LOW -> 1-step value can't rank plans")


if __name__ == "__main__":
    main()
