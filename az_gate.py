"""Gen-vs-gen duel: net1 vs net2 head-to-head, seat-balanced, real engine. The self-play loop's
intrinsic gate — keep a new generation only if it beats the previous (dodges the clone-proxy).

  python az_gate.py <net1.pt> <net2.pt> [n_pairs=40] [jobs=20]    # WR of net1 vs net2
Also supports a producer opponent: pass producer_v2s as net2 to benchmark vs the clone.
"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
from orbital import solve_intercept, first_collision


def _load_net(pt):
    import torch, torch.nn as nn
    torch.set_grad_enabled(False); torch.set_num_threads(1)
    d = torch.load(pt, map_location="cpu", weights_only=False)
    net = AZ.make_net(torch, nn, **(d.get("cfg") or {})); net.load_state_dict(d["state"]); net.eval()
    return net


def _make_agent(net):
    import torch
    def agent(obs):
        planets = obs.get("planets", []); fleets = obs.get("fleets", [])
        me = int(obs.get("player", 0)); av = obs.get("angular_velocity", 0.05); n = len(planets)
        if n == 0 or n > AZ.MAX_P:
            return []
        P, M = AZ._planet_feats(planets, me); G = AZ._glob_feats(planets, fleets, me, int(obs.get("step", 0)))
        logits, size, _ = net(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0), torch.tensor(G).unsqueeze(0))
        logits = logits[0].numpy(); size = size[0].numpy(); moves = []
        for i, p in enumerate(planets[:AZ.MAX_P]):
            if p[1] != me or p[5] < 2:
                continue
            j = int(logits[i].argmax())
            if j >= AZ.MAX_P or j >= n:
                continue
            tgt = planets[j]; ships = min(int(p[5]), max(2, int(round(float(size[i]) * p[5]))))
            sol = solve_intercept(p[2], p[3], tgt, ships, av)
            if sol is None:
                continue
            ang = sol[0]; kind, hit, _ = first_collision(p, ang, ships, planets, av)
            if kind == "planet" and hit == tgt[0]:
                moves.append([p[0], ang, ships])
        return moves
    return agent


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def _agent_for(spec):
    if spec.endswith(".pt"):
        return _make_agent(_load_net(spec))
    import importlib.util
    spec2 = importlib.util.spec_from_file_location("opp", os.path.join(HERE, "submissions", spec, "main.py"))
    m = importlib.util.module_from_spec(spec2); sys.modules["opp"] = m; spec2.loader.exec_module(m)
    return m.agent


def _game(args):
    n1, n2, seed, seat1 = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    a1 = _agent_for(n1); a2 = _agent_for(n2)
    agents = [a1, a2] if seat1 == 0 else [a2, a1]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.run(agents)
    st = env.steps[-1]; rew = [s.get("reward") for s in st]; valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[seat1] == max(valid) and max(valid) > 0) else 0
    return win


def main():
    n1, n2 = sys.argv[1], sys.argv[2]
    npairs = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    from concurrent.futures import ProcessPoolExecutor
    import time
    tasks = []
    for i in range(npairs):
        tasks.append((n1, n2, 250000 + i, 0)); tasks.append((n1, n2, 250000 + i, 1))
    t0 = time.time(); wins = 0
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        res = list(ex.map(_game, tasks))
    wins = sum(res); n = len(res)
    print(f"\n{n1} vs {n2}: WR {wins/n:.3f} ({wins}/{n}) seat-balanced, wall={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
