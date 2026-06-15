"""Fast numpy inference for the BC policy net (policy_bc.pt) -> the SA rollout policy + candidate
prior. Loads the torch state_dict once, runs a vectorized numpy forward (<0.2ms/state), decodes to
a producer-like move set [[src, angle, ships], ...].

Net (jake_policy.Net): per-candidate head Linear(24,96)->ReLU->Linear(96,64)->ReLU->Linear(64,1);
noop head Linear(10,64)->ReLU->Linear(64,1); size head Linear(24,64)->ReLU->Linear(64,1).
Feature layout: cand input = [cand_feats(14) , glob_feats(10)] ; noop input = glob_feats(10).
"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jake_policy as JP
from orbital import solve_intercept, first_collision


def load_policy(pt_path):
    """Load torch .pt state_dict -> dict of numpy weight arrays (W = float64)."""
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
    """X: (n, 24) -> logits (n,), size_frac (n,)."""
    h = _relu(X @ W["c0w"].T + W["c0b"]); h = _relu(h @ W["c2w"].T + W["c2b"])
    logit = (h @ W["c4w"].T + W["c4b"]).reshape(-1)
    hs = _relu(X @ W["s0w"].T + W["s0b"]); sz = (hs @ W["s2w"].T + W["s2b"]).reshape(-1)
    return logit, 1.0 / (1.0 + np.exp(-sz))


def _noop_forward(W, g):
    h = _relu(g @ W["n0w"].T + W["n0b"]); return float((h @ W["n2w"].T + W["n2b"]).reshape(-1)[0])


def policy_action(state, me, W, players=2, sample=False, rng=None, max_speed=6.0):
    """VECTORIZED decode of the policy to a producer-like move set for seat `me` (~1ms)."""
    planets = state["planets"]; fleets = state["fleets"]; av = state["angular_velocity"]
    step = state.get("step", 0)
    n = len(planets)
    if n == 0:
        return []
    px = np.array([p[2] for p in planets]); py = np.array([p[3] for p in planets])
    pown = np.array([p[1] for p in planets]); psh = np.array([float(p[5]) for p in planets])
    pprod = np.array([float(p[6]) if len(p) > 6 else 1.0 for p in planets])
    pid = [p[0] for p in planets]
    is_own = (pown == me).astype(float); is_en = ((pown >= 0) & (pown != me)).astype(float)
    is_neut = (pown == -1).astype(float)
    # vectorized pressure: sum over enemy q of q_ships * relu(1 - d/60), self excluded
    dx = px[:, None] - px[None, :]; dy = py[:, None] - py[None, :]
    D = np.sqrt(dx * dx + dy * dy)
    M = np.maximum(0.0, 1.0 - D / 60.0); np.fill_diagonal(M, 0.0)
    pressure = (M * (psh * is_en)[None, :]).sum(axis=1)   # (n,)
    mine_idx = [i for i in range(n) if pown[i] == me and psh[i] >= 2]
    if not mine_idx:
        return []
    en_idx = [i for i in range(n) if is_en[i]]
    oc = (px[en_idx].mean(), py[en_idx].mean()) if en_idx else (50.0, 50.0)
    mc = (px[mine_idx].mean(), py[mine_idx].mean())
    gf = np.asarray(JP._glob_feats(planets, fleets, me, step), dtype=np.float64)
    noop_logit = _noop_forward(W, gf)
    moves = []
    for si in mine_idx:
        cidx = [j for j in range(n) if j != si][:JP.MAX_T]
        if not cidx:
            continue
        c = np.array(cidx)
        ddx = px[c] - px[si]; ddy = py[c] - py[si]; dist = np.sqrt(ddx * ddx + ddy * ddy)
        # crosses-sun (straight src->tgt within SUN_RADIUS of center 50,50)
        l2 = np.maximum(dist * dist, 1e-9)
        t = np.clip(((50.0 - px[si]) * ddx + (50.0 - py[si]) * ddy) / l2, 0.0, 1.0)
        prjx = px[si] + t * ddx; prjy = py[si] + t * ddy
        sund = np.sqrt((50.0 - prjx) ** 2 + (50.0 - prjy) ** 2)
        X = np.empty((len(c), JP.N_CAND_F + JP.N_GLOB_F))
        X[:, 0] = dist / 100.0; X[:, 1] = psh[si] / 200.0; X[:, 2] = psh[c] / 200.0; X[:, 3] = pprod[c] / 5.0
        X[:, 4] = is_own[c]; X[:, 5] = is_en[c]; X[:, 6] = is_neut[c]
        X[:, 7] = np.sqrt((px[c] - oc[0]) ** 2 + (py[c] - oc[1]) ** 2) / 100.0
        X[:, 8] = np.sqrt((px[c] - mc[0]) ** 2 + (py[c] - mc[1]) ** 2) / 100.0
        X[:, 9] = pressure[c] / 200.0; X[:, 10] = pressure[si] / 200.0
        X[:, 11] = (sund < 10.0).astype(float)
        X[:, 12] = (psh[c] + 1.0) / max(psh[si], 1.0); X[:, 13] = np.minimum(dist / 3.0, 35.0) / 35.0
        X[:, JP.N_CAND_F:] = gf
        logit, szf = _cand_forward(W, X)
        all_logit = np.append(logit, noop_logit)
        if sample and rng is not None:
            p = np.exp(all_logit - all_logit.max()); p /= p.sum()
            idx = rng.choices(range(len(all_logit)), weights=p)[0]
        else:
            idx = int(all_logit.argmax())
        if idx == len(c):               # NOOP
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


if __name__ == "__main__":
    # smoke: load policy, decode an action on a mid-game state, compare to producer's move
    import crux_search as cx, sim as S
    import contextlib, io
    W = load_policy(sys.argv[1] if len(sys.argv) > 1 else "models/policy_bc.pt")
    print("loaded policy, bal=", W["bal"])
    cfg = cx.pm.ProducerLiteConfig()
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": 7000}, debug=False); env.reset(2)
    state = S.state_from_obs(env.steps[0][0]["observation"])
    mems = [cx.pm.ProducerLiteMemory() for _ in range(2)]
    for t in range(50):
        S.step(state, [cx._plan(state, p, cfg, mems[p], 2) for p in range(2)], 2)
    import time
    prod_move = cx._plan(state, 0, cfg, mems[0], 2)
    t0 = time.perf_counter(); pol_move = policy_action(state, 0, W); dt = (time.perf_counter() - t0) * 1000
    print(f"producer move: {len(prod_move)} launches {[ (m[0],round(m[1],2),m[2]) for m in prod_move][:4]}")
    print(f"policy   move: {len(pol_move)} launches {[ (m[0],round(m[1],2),m[2]) for m in pol_move][:4]}  ({dt:.2f}ms)")
