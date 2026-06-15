"""Self-contained policy kit for the pcrux bot (no jake_policy/policy_infer/orbital imports — uses
the bundled _cruxorb). Vectorized numpy forward of the strong-BC policy -> producer-like move set.
Mirrors policy_infer.py 1:1; _glob_feats + constants inlined from jake_policy."""
import math
import numpy as np
from _cruxorb import solve_intercept, first_collision

MAX_T = 40
N_CAND_F = 14
N_GLOB_F = 10
SUN_RADIUS = 10.0


def _glob_feats(planets, fleets, me, step):
    mine = [p for p in planets if p[1] == me]
    opps = [p for p in planets if p[1] >= 0 and p[1] != me]
    neut = [p for p in planets if p[1] == -1]
    myfl = sum(f[6] for f in fleets if f[1] == me)
    opfl = sum(f[6] for f in fleets if f[1] >= 0 and f[1] != me)
    ms = sum(p[5] for p in mine) + myfl
    os_ = sum(p[5] for p in opps) + opfl
    return [
        step / 500.0, len(mine), len(opps), len(neut),
        ms / 1000.0, os_ / 1000.0, ms / max(os_, 1.0),
        sum(p[6] if len(p) > 6 else 1 for p in mine) / 50.0,
        sum(p[6] if len(p) > 6 else 1 for p in opps) / 50.0,
        myfl / max(ms, 1.0),
    ]


def load_policy(pt_path):
    import torch
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = d["state"]
    g = lambda k: sd[k].detach().cpu().numpy().astype(np.float64)
    return {
        "c0w": g("cand.0.weight"), "c0b": g("cand.0.bias"),
        "c2w": g("cand.2.weight"), "c2b": g("cand.2.bias"),
        "c4w": g("cand.4.weight"), "c4b": g("cand.4.bias"),
        "n0w": g("noop.0.weight"), "n0b": g("noop.0.bias"),
        "n2w": g("noop.2.weight"), "n2b": g("noop.2.bias"),
        "s0w": g("size.0.weight"), "s0b": g("size.0.bias"),
        "s2w": g("size.2.weight"), "s2b": g("size.2.bias"),
        "bal": d.get("bal"),
    }


def _relu(x):
    return np.maximum(0.0, x)


def _cand_forward(W, X):
    h = _relu(X @ W["c0w"].T + W["c0b"]); h = _relu(h @ W["c2w"].T + W["c2b"])
    logit = (h @ W["c4w"].T + W["c4b"]).reshape(-1)
    hs = _relu(X @ W["s0w"].T + W["s0b"]); sz = (hs @ W["s2w"].T + W["s2b"]).reshape(-1)
    return logit, 1.0 / (1.0 + np.exp(-sz))


def _noop_forward(W, g):
    h = _relu(g @ W["n0w"].T + W["n0b"]); return float((h @ W["n2w"].T + W["n2b"]).reshape(-1)[0])


def policy_action(state, me, W, players=2, sample=False, rng=None, max_speed=6.0):
    planets = state["planets"]; fleets = state["fleets"]; av = state["angular_velocity"]
    step = state.get("step", 0); n = len(planets)
    if n == 0:
        return []
    px = np.array([p[2] for p in planets]); py = np.array([p[3] for p in planets])
    pown = np.array([p[1] for p in planets]); psh = np.array([float(p[5]) for p in planets])
    pprod = np.array([float(p[6]) if len(p) > 6 else 1.0 for p in planets])
    pid = [p[0] for p in planets]
    is_own = (pown == me).astype(float); is_en = ((pown >= 0) & (pown != me)).astype(float)
    is_neut = (pown == -1).astype(float)
    dx = px[:, None] - px[None, :]; dy = py[:, None] - py[None, :]
    D = np.sqrt(dx * dx + dy * dy)
    M = np.maximum(0.0, 1.0 - D / 60.0); np.fill_diagonal(M, 0.0)
    pressure = (M * (psh * is_en)[None, :]).sum(axis=1)
    mine_idx = [i for i in range(n) if pown[i] == me and psh[i] >= 2]
    if not mine_idx:
        return []
    en_idx = [i for i in range(n) if is_en[i]]
    oc = (px[en_idx].mean(), py[en_idx].mean()) if en_idx else (50.0, 50.0)
    mc = (px[mine_idx].mean(), py[mine_idx].mean())
    gf = np.asarray(_glob_feats(planets, fleets, me, step), dtype=np.float64)
    noop_logit = _noop_forward(W, gf)
    moves = []
    for si in mine_idx:
        cidx = [j for j in range(n) if j != si][:MAX_T]
        if not cidx:
            continue
        c = np.array(cidx)
        ddx = px[c] - px[si]; ddy = py[c] - py[si]; dist = np.sqrt(ddx * ddx + ddy * ddy)
        l2 = np.maximum(dist * dist, 1e-9)
        t = np.clip(((50.0 - px[si]) * ddx + (50.0 - py[si]) * ddy) / l2, 0.0, 1.0)
        prjx = px[si] + t * ddx; prjy = py[si] + t * ddy
        sund = np.sqrt((50.0 - prjx) ** 2 + (50.0 - prjy) ** 2)
        X = np.empty((len(c), N_CAND_F + N_GLOB_F))
        X[:, 0] = dist / 100.0; X[:, 1] = psh[si] / 200.0; X[:, 2] = psh[c] / 200.0; X[:, 3] = pprod[c] / 5.0
        X[:, 4] = is_own[c]; X[:, 5] = is_en[c]; X[:, 6] = is_neut[c]
        X[:, 7] = np.sqrt((px[c] - oc[0]) ** 2 + (py[c] - oc[1]) ** 2) / 100.0
        X[:, 8] = np.sqrt((px[c] - mc[0]) ** 2 + (py[c] - mc[1]) ** 2) / 100.0
        X[:, 9] = pressure[c] / 200.0; X[:, 10] = pressure[si] / 200.0
        X[:, 11] = (sund < SUN_RADIUS).astype(float)
        X[:, 12] = (psh[c] + 1.0) / max(psh[si], 1.0); X[:, 13] = np.minimum(dist / 3.0, 35.0) / 35.0
        X[:, N_CAND_F:] = gf
        logit, szf = _cand_forward(W, X)
        all_logit = np.append(logit, noop_logit)
        if sample and rng is not None:
            p = np.exp(all_logit - all_logit.max()); p /= p.sum()
            idx = rng.choices(range(len(all_logit)), weights=p)[0]
        else:
            idx = int(all_logit.argmax())
        if idx == len(c):
            continue
        tgt = planets[cidx[idx]]
        ships = min(int(psh[si]), max(2, int(round(float(szf[idx]) * psh[si]))))
        sol = solve_intercept(px[si], py[si], tgt, ships, av, max_speed)
        if sol is None:
            continue
        angle = sol[0]
        kind, hit, _ = first_collision(planets[si], angle, ships, planets, av, max_speed)
        if kind == "planet" and hit == tgt[0]:
            moves.append([pid[si], angle, ships])
    return moves
