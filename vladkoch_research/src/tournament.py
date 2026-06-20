"""Round-robin WR matrix among our agents + the team's strong bots -> relative ranking + RPS check.
Transitivity often fails (rock-paper-scissors), so a single h2h is misleading; the matrix + avg-WR
ranking is the honest relative-position read. Players are nets (.pt via az_actor3 / search_actor) or
submission dirs (main.py agent).

  python tournament.py <n_per_pair> <jobs> 2|4
Players are configured in PLAYERS below.
"""
import os, sys, time, importlib.util
from itertools import permutations

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)

# name -> (kind, path).  kind: net | search | sub
PLAYERS = {
    "rl_it81":  ("net",    os.path.join(ROOT, os.environ.get("RL_IT81", "models_local/rl_peak/rl_v2_it81.pt"))),
    "pcrux4p":  ("sub",    os.path.join(ROOT, "submissions/pcrux_4pagg/main.py")),
    "pcrux_v1": ("sub",    os.path.join(ROOT, "submissions/pcrux_v1/main.py")),
    "producer": ("sub",    os.path.join(ROOT, "submissions/producer_v2s/main.py")),
    "rlres":    ("sub",    os.path.join(ROOT, "submissions/rlres_v1/main.py")),
    "hsearch":  ("sub",    os.path.join(ROOT, "submissions/hsearch_v1/main.py")),
}


def _make_agent(kind, path):
    if kind == "net":
        import az_actor3 as A3
        A3.load(path)
        return A3.act
    if kind == "search":
        import search_actor as SA
        SA.load(path)
        return lambda o: SA.act(o)
    modname = "sub_" + os.path.basename(os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(modname, path)
    m = importlib.util.module_from_spec(spec); sys.modules[modname] = m; spec.loader.exec_module(m)
    for n in ("agent", "act"):
        if callable(getattr(m, n, None)):
            return getattr(m, n)
    raise RuntimeError("no agent in " + path)


def _game(args):
    a_name, b_name, seed, a_seat, players, nag = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
        fa = _make_agent(*players[a_name]); fb = _make_agent(*players[b_name])
        if nag == 2:
            specs = [fa, fb] if a_seat == 0 else [fb, fa]
        else:
            specs = [fb] * nag; specs[a_seat] = fa
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.run(specs)
        rew = [s.get("reward") for s in env.steps[-1]]
    valid = [r for r in rew if r is not None]
    return (a_name, b_name, 1 if (valid and rew[a_seat] == max(valid) and max(valid) > 0) else 0)


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    nag = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    names = [k for k in PLAYERS if os.path.exists(PLAYERS[k][1])]
    miss = [k for k in PLAYERS if k not in names]
    if miss:
        print("MISSING:", miss, flush=True)
    tasks = []
    for a, b in permutations(names, 2):
        for i in range(n):
            tasks.append((a, b, 10000 + i, i % nag, PLAYERS, nag))
    from concurrent.futures import ProcessPoolExecutor
    wins = {a: {b: 0 for b in names} for a in names}
    cnt = {a: {b: 0 for b in names} for a in names}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for a, b, w in ex.map(_game, tasks):
            wins[a][b] += w; cnt[a][b] += 1
    print(f"\n=== {nag}P ROUND-ROBIN  n={n}/ordered-pair  [{time.time()-t0:.0f}s] ===", flush=True)
    hdr = "        " + "".join(f"{b[:8]:>9}" for b in names)
    print(hdr)
    for a in names:
        row = f"{a[:8]:8}"
        for b in names:
            row += (f"{wins[a][b]/cnt[a][b]:9.2f}" if cnt[a][b] else f"{'-':>9}")
        print(row)
    # avg WR (over all opponents, both directions: as-A wins + 1-(as-B winrate against))
    avg = {}
    for a in names:
        ws = sum(wins[a][b] for b in names if b != a)
        ns = sum(cnt[a][b] for b in names if b != a)
        avg[a] = ws / max(1, ns)
    print("\n=== RANKING (avg WR vs field) ===")
    for a in sorted(names, key=lambda x: -avg[x]):
        print(f"  {a:10} {avg[a]:.3f}")
    # RPS cycles among top
    print("\n=== RPS check (A>B>C>A intransitivity) ===")
    cyc = 0
    for a, b, c in permutations(names, 3):
        if wins[a][b]/max(1,cnt[a][b]) > 0.5 and wins[b][c]/max(1,cnt[b][c]) > 0.5 and wins[c][a]/max(1,cnt[c][a]) > 0.5:
            print(f"  cycle: {a} > {b} > {c} > {a}"); cyc += 1
    if not cyc:
        print("  none (transitive)")


if __name__ == "__main__":
    main()
