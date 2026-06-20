"""Relpos-aware actor: deployed (greedy) inference for the az_pg5_relpos net.

Mirrors az_actor3 (same az_train3 node/global featurizer, same robust_aim execution) but builds the
relpos net via az_relpos.make_net_relpos and feeds the pairwise tensor R = compute_R(...) into the
forward, which az_actor3 cannot do. Used by the offline gate and by the packaged submission.

  python az_actor_relpos.py test <model.pt> [n_games=40] [jobs=20]
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train3 as AZ
import az_relpos as RP
from orbital import robust_aim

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
    net = RP.make_net_relpos(torch, nn, **(d.get("cfg") or {}), pf=AZ.PF, gf=AZ.GF)
    net.load_state_dict(d["state"], strict=False); net.eval()
    _NET = net
    return net


def act(obs, me=None, sample=False, rng=None, temp=1.0):
    torch = _TORCH
    planets = obs.get("planets", []); fleets = obs.get("fleets", [])
    if me is None:
        me = int(obs.get("player", 0))
    av = obs.get("angular_velocity", 0.05)
    n = len(planets)
    if n == 0 or n > AZ.MAX_P:
        return []
    P, M = AZ._planet_feats(planets, fleets, me, av)
    G = AZ._glob_feats(planets, fleets, me, int(obs.get("step", 0)))
    R = RP.compute_R(planets, av, me, max_p=AZ.MAX_P,
                     comet_ids=obs.get("comet_planet_ids", []), comets=obs.get("comets", []), fleets=fleets)
    Pt = torch.tensor(P).unsqueeze(0); Mt = torch.tensor(M).unsqueeze(0)
    Gt = torch.tensor(G).unsqueeze(0); Rt = torch.tensor(R).unsqueeze(0)
    logits, size, _ = _NET(Pt, Mt, Gt, Rt)
    logits = logits[0].numpy(); size = size[0].numpy()
    moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        row = logits[i]
        if sample and rng is not None:
            pr = np.exp((row - row.max()) / max(temp, 1e-3)); pr /= pr.sum()
            j = rng.choices(range(len(row)), weights=pr)[0]
        else:
            j = int(row.argmax())
        if j >= AZ.MAX_P or j >= n:
            continue
        tgt = planets[j]
        ships = min(int(p[5]), max(2, int(round(float(size[i]) * p[5]))))
        na = robust_aim(p, tgt, ships, planets, av)
        if na is not None:
            moves.append([p[0], na, ships])
    return moves


def agent(obs):
    return act(obs)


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
        specs = [agent, prod.agent] if az_seat == 0 else [prod.agent, agent]
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.run(specs)
        rew = [s.get("reward") for s in env.steps[-1]]
    valid = [r for r in rew if r is not None]
    return 1 if (valid and rew[az_seat] == max(valid) and max(valid) > 0) else 0


def main():
    if sys.argv[1] != "test":
        raise SystemExit("usage: az_actor_relpos.py test <model.pt> [n] [jobs]")
    model = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(model, 30000 + i, i % 2) for i in range(n)]
    wins = 0
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for w in ex.map(_game, tasks):
            wins += w
    print(f"vs producer_v2s: {wins}/{n} = {wins/n:.3f}", flush=True)


if __name__ == "__main__":
    main()
