"""Deployable BOARD-AWARE actor (the AZ policy AS the bot) + validation test vs producer.

Decisive M1 test: does a board-aware greedy actor LAUNCH (not always-HOLD like the old per-source net)
and WIN games vs the producer? If yes, the capacity hypothesis holds and self-play can build on it.

  python az_actor.py test <model.pt> [n_games=20] [jobs=10]   # az(greedy) vs producer_v2s, real env
"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
from orbital import solve_intercept, first_collision, robust_aim

_NET = None; _TORCH = None


def load(model_pt):
    global _NET, _TORCH
    import torch, torch.nn as nn
    _TORCH = torch; torch.set_grad_enabled(False)
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    d = torch.load(model_pt, map_location="cpu", weights_only=False)
    net = AZ.make_net(torch, nn, **(d.get("cfg") or {}))
    net.load_state_dict(d["state"]); net.eval()
    _NET = net
    return net


def act(obs, me=None, sample=False, rng=None, temp=1.0):
    """board-aware policy -> list of [src_id, angle, ships]."""
    torch = _TORCH
    planets = obs.get("planets", []); fleets = obs.get("fleets", [])
    if me is None:
        me = int(obs.get("player", 0))
    av = obs.get("angular_velocity", 0.05)
    n = len(planets)
    if n == 0 or n > AZ.MAX_P:
        return []
    P, M = AZ._planet_feats(planets, me)
    G = AZ._glob_feats(planets, fleets, me, int(obs.get("step", 0)))
    Pt = torch.tensor(P).unsqueeze(0); Mt = torch.tensor(M).unsqueeze(0); Gt = torch.tensor(G).unsqueeze(0)
    logits, size, _ = _NET(Pt, Mt, Gt)
    logits = logits[0].numpy(); size = size[0].numpy()      # [N+1] per source, [N]
    moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        row = logits[i]                                      # [MAX_P+1], last = NOOP
        if sample and rng is not None:
            pr = np.exp((row - row.max()) / max(temp, 1e-3)); pr /= pr.sum()
            j = rng.choices(range(len(row)), weights=pr)[0]
        else:
            j = int(row.argmax())
        if j >= AZ.MAX_P or j >= n:                          # NOOP
            continue
        tgt = planets[j]
        ships = min(int(p[5]), max(2, int(round(float(size[i]) * p[5]))))
        na = robust_aim(p, tgt, ships, planets, av)   # 99.9% land-rate (was solve_intercept 76.5%)
        if na is not None:
            moves.append([p[0], na, ships])
    return moves


def test():
    model = sys.argv[2]; n_games = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(model, 7000 + i, i % 2) for i in range(n_games)]
    res = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for r in ex.map(_game, tasks):
            res.append(r)
    wins = sum(r["win"] for r in res); n = len(res)
    lpt = sum(r["launch_per_turn"] for r in res) / n
    print(f"\n=== AZ actor (greedy) vs producer_v2s: WR {wins/n:.3f} ({wins}/{n}), "
          f"az launches/turn {lpt:.2f} (0=degenerate-HOLD, ~0.6=sparse-strong, ~6=producer)")


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


def _game(args):
    model, seed, az_seat = args
    import contextlib, io, importlib.util
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    load(model)
    spec = importlib.util.spec_from_file_location("prod", os.path.join(HERE, "submissions", "producer_v2s", "main.py"))
    prod = importlib.util.module_from_spec(spec); sys.modules["prod"] = prod; spec.loader.exec_module(prod)
    stats = {"launches": 0, "turns": 0}
    def az_agent(obs):
        a = act(obs)
        stats["launches"] += len(a); stats["turns"] += 1
        return a
    agents = [az_agent, prod.agent] if az_seat == 0 else [prod.agent, az_agent]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    st = env.steps[-1]; rew = [s.get("reward") for s in st]
    valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[az_seat] == max(valid) and max(valid) > 0) else 0
    return {"win": win, "launch_per_turn": stats["launches"] / max(1, stats["turns"])}


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
