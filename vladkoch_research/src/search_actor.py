"""1-ply value search on the RL net (the #1-bot edge: search on a learned value).

Greedy policy = argmax of the policy head. This instead SAMPLES K candidate action-sets from
the policy, simulates one turn (my move + an opponent-model move) with the fast engine, and keeps
the set whose resulting state the value head rates highest. Search amplifies the learned value:
if V is good, picking the best-valued 1-ply outcome beats greedy policy argmax.

Reuses az_train3 (net + featurizer), sim (fast engine), orbital.robust_aim (lossless aim).
"""
import os, sys, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import az_train3 as AZ
import sim as S
from orbital import robust_aim

_NET = None
_TORCH = None


def load(model_pt):
    global _NET, _TORCH
    import torch, torch.nn as nn
    _TORCH = torch
    torch.set_grad_enabled(False)
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    d = torch.load(model_pt, map_location="cpu", weights_only=False)
    _NET = AZ.make_net(torch, nn, **(d.get("cfg") or {}))
    _NET.load_state_dict(d["state"]); _NET.eval()
    return _NET


def _fwd(planets, fleets, me, step, av):
    torch = _TORCH
    P, M = AZ._planet_feats(planets, fleets, me, av)
    G = AZ._glob_feats(planets, fleets, me, step)
    lg, sz, val = _NET(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0),
                       torch.tensor(G).unsqueeze(0))
    return lg[0].numpy(), sz[0].numpy(), float(val[0])


def _action_from(lg, sz, planets, me, av, sample, rng, temp):
    moves = []
    n = len(planets)
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        row = lg[i]
        if sample:
            pr = np.exp((row - row.max()) / max(temp, 1e-3)); pr /= pr.sum()
            j = rng.choices(range(len(row)), weights=pr)[0]
        else:
            j = int(row.argmax())
        if j >= AZ.MAX_P or j >= n:
            continue
        tgt = planets[j]
        ships = min(int(p[5]), max(2, int(round(float(sz[i]) * p[5]))))
        na = robust_aim(p, tgt, ships, planets, av)
        if na is not None:
            moves.append([p[0], na, ships])
    return moves


def _state_from_obs(obs):
    return {"planets": [list(p) for p in obs.get("planets", [])],
            "fleets": [list(f) for f in obs.get("fleets", [])],
            "initial_planets": [list(p) for p in obs.get("initial_planets", [])],
            "comets": obs.get("comets", []),
            "comet_planet_ids": list(obs.get("comet_planet_ids", [])),
            "angular_velocity": obs.get("angular_velocity", 0.05),
            "next_fleet_id": obs.get("next_fleet_id", 10 ** 6),
            "step": int(obs.get("step", 0))}


def act(obs, me=None, K=12, temp=1.0, nag=2):
    if me is None:
        me = int(obs.get("player", 0))
    planets = obs.get("planets", []); fleets = obs.get("fleets", [])
    av = obs.get("angular_velocity", 0.05); step = int(obs.get("step", 0)); n = len(planets)
    if n == 0 or n > AZ.MAX_P:
        return []
    lg, sz, _ = _fwd(planets, fleets, me, step, av)
    rng = random.Random(step * 131 + me)
    cands = [_action_from(lg, sz, planets, me, av, False, rng, temp)]
    for _ in range(K - 1):
        cands.append(_action_from(lg, sz, planets, me, av, True, rng, temp))
    best, bestv = cands[0], -1e9
    for cand in cands:
        st = _state_from_obs(obs)
        acts = [None] * nag
        acts[me] = cand
        for opp in range(nag):
            if opp == me:
                continue
            olg, osz, _ = _fwd(st["planets"], st["fleets"], opp, step, av)
            acts[opp] = _action_from(olg, osz, st["planets"], opp, av, False, rng, temp)
        S.step(st, acts, nag)
        _, _, v = _fwd(st["planets"], st["fleets"], me, step + 1, av)
        if v > bestv:
            bestv, best = v, cand
    return best
