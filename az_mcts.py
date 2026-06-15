"""M2 — Sampled Decoupled-UCT MCTS for the board-aware AZ actor (the policy-improvement operator that
FIXES the regime-shift the single-action search couldn't: the opponent is SEARCH-IMPROVED, not passive
gen-0, and the policy target is the robust VISIT distribution, not argmax-of-one-noisy-rollout).

Orbit Wars is simultaneous-move + combinatorial-action -> Sampled DUCT: each node samples K candidate
joint-actions per player from the policy (prior = sample frequency); PUCT-select each player's action
independently; sim.step both -> child; AZ value-net leaf; back up to BOTH players' stats. Root visit
distribution (for `me`) = the improved policy target. Value target = game OUTCOME (calibrates value over gens).

  python az_mcts.py gen <net.pt> <out_prefix> [n_games=800] [sims=48] [K=6] [jobs=40] [seed0=50000]
"""
import os, sys, copy, math, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
import sim as S
from orbital import solve_intercept, first_collision

_NET = None; _TORCH = None; _SIMS = 48; _K = 6; _MAXS = 498
C_PUCT = 1.5


def _init(net_pt, sims, K):
    global _NET, _TORCH, _SIMS, _K
    import torch, torch.nn as nn
    _TORCH = torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    d = torch.load(net_pt, map_location="cpu", weights_only=False)
    net = AZ.make_net(torch, nn, **(d.get("cfg") or {})); net.load_state_dict(d["state"]); net.eval()
    _NET = net; _SIMS = sims; _K = K


def _forward(state, me):
    torch = _TORCH
    planets = state["planets"]; fleets = state["fleets"]
    P, M = AZ._planet_feats(planets, me); G = AZ._glob_feats(planets, fleets, me, state.get("step", 0))
    logits, size, value = _NET(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0), torch.tensor(G).unsqueeze(0))
    return logits[0].numpy(), size[0].numpy(), float(value[0])


def _decode(state, me, logits, size, j_choice):
    """given per-source target choices j_choice[i] -> list of launches."""
    planets = state["planets"]; av = state["angular_velocity"]; moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        j = j_choice[i]
        if j >= AZ.MAX_P or j >= len(planets):
            continue
        tgt = planets[j]; ships = min(int(p[5]), max(2, int(round(float(size[i]) * p[5]))))
        sol = solve_intercept(p[2], p[3], tgt, ships, av)
        if sol is None:
            continue
        ang = sol[0]; kind, hit, _ = first_collision(p, ang, ships, planets, av)
        if kind == "planet" and hit == tgt[0]:
            moves.append([p[0], ang, ships])
    return moves


def _sample_candidates(state, me, rng):
    """sample K joint actions from the policy; return (cands, priors, sources, greedy_choice)."""
    logits, size, _ = _forward(state, me)
    planets = state["planets"]; n = len(planets)
    srcs = [i for i, p in enumerate(planets[:AZ.MAX_P]) if p[1] == me and p[5] >= 2]
    if not srcs:
        return [[]], [1.0], srcs, logits, size
    # per-source softmax over {targets, NOOP}
    probs = {}
    for i in srcs:
        row = logits[i].copy()
        pr = np.exp(row - row.max()); pr /= pr.sum(); probs[i] = pr
    choice_counts = {}
    for _ in range(max(_K * 3, 12)):                       # oversample then dedupe -> freq prior
        jc = tuple(rng.choices(range(len(probs[i])), weights=probs[i])[0] for i in srcs)
        choice_counts[jc] = choice_counts.get(jc, 0) + 1
    greedy = tuple(int(np.argmax(probs[i])) for i in srcs)
    choice_counts[greedy] = choice_counts.get(greedy, 0) + 2   # ensure greedy present
    top = sorted(choice_counts.items(), key=lambda kv: -kv[1])[:_K]
    cands = []; priors = []
    tot = sum(c for _, c in top)
    for jc, c in top:
        full = {srcs[k]: jc[k] for k in range(len(srcs))}
        jchoice = [full.get(i, AZ.MAX_P) for i in range(min(n, AZ.MAX_P))]
        cands.append(_decode(state, me, logits, size, jchoice)); priors.append(c / tot)
    return cands, priors, srcs, logits, size


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


class _Node:
    __slots__ = ("state", "c0", "c1", "p0", "p1", "N0", "N1", "W0", "W1", "kids", "term", "tv")

    def __init__(self, state):
        self.state = state; self.c0 = self.c1 = None; self.term = None; self.tv = 0.0; self.kids = {}


def _expand(node, rng):
    st = node.state
    if _elim(st, 0):
        node.term = -1.0; return -1.0
    if _elim(st, 1):
        node.term = 1.0; return 1.0
    node.c0, node.p0, _, _, _ = _sample_candidates(st, 0, rng)
    node.c1, node.p1, _, _, _ = _sample_candidates(st, 1, rng)
    node.N0 = np.zeros(len(node.c0)); node.W0 = np.zeros(len(node.c0))
    node.N1 = np.zeros(len(node.c1)); node.W1 = np.zeros(len(node.c1))
    _, _, v = _forward(st, 0)                              # value-net leaf (player-0 perspective)
    return v


def _puct(W, N, P, tot):
    Q = np.where(N > 0, W / np.maximum(N, 1), 0.5)
    U = C_PUCT * np.array(P) * math.sqrt(tot + 1) / (1 + N)
    return Q + U


def _simulate(node, rng, depth=0):
    if node.term is not None:
        return node.term
    if node.c0 is None:
        return _expand(node, rng)
    if depth > 40:
        _, _, v = _forward(node.state, 0); return v
    i0 = int(np.argmax(_puct(node.W0, node.N0, node.p0, node.N0.sum())))
    i1 = int(np.argmax(_puct(node.W1, node.N1, node.p1, node.N1.sum())))
    key = (i0, i1)
    child = node.kids.get(key)
    if child is None:
        st = copy.deepcopy(node.state)
        S.step(st, [node.c0[i0], node.c1[i1]], 2)
        child = _Node(st); node.kids[key] = child
    v = _simulate(child, rng, depth + 1)
    node.N0[i0] += 1; node.W0[i0] += v
    node.N1[i1] += 1; node.W1[i1] += (1.0 - v)
    return v


def mcts_action(state, me, rng):
    """run MCTS from `state`; return the most-visited root action for `me` + its candidates' visit policy."""
    root = _Node(copy.deepcopy(state)); _expand(root, rng)
    if root.term is not None or (me == 0 and len(root.c0) <= 1) or (me == 1 and len(root.c1) <= 1):
        return (root.c0[0] if me == 0 else root.c1[0])
    for _ in range(_SIMS):
        _simulate(root, rng)
    N = root.N0 if me == 0 else root.N1
    cands = root.c0 if me == 0 else root.c1
    return cands[int(np.argmax(N))]


def _action_to_labels(state, me, action):
    planets = state["planets"]; av = state["angular_velocity"]
    pmap = {p[0]: p for p in planets}; idx_of = {p[0]: i for i, p in enumerate(planets)}
    chosen = {}
    for l in action:
        if pmap.get(l[0]) is None:
            continue
        kind, pid, _ = first_collision(pmap[l[0]], l[1], l[2], planets, av)
        if kind == "planet" and pid in idx_of:
            chosen[l[0]] = (idx_of[pid], min(1.0, l[2] / max(pmap[l[0]][5], 1.0)))
    Y = np.full(AZ.MAX_P, AZ.IGN, dtype=np.int64); Sz = np.zeros(AZ.MAX_P, dtype=np.float32); has = False
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] == me and p[5] >= 2:
            has = True
            Y[i] = chosen[p[0]][0] if p[0] in chosen else AZ.MAX_P
            if p[0] in chosen:
                Sz[i] = chosen[p[0]][1]
    return (Y, Sz) if has else (None, None)


def _greedy(state, me):
    logits, size, _ = _forward(state, me)
    jc = [int(logits[i].argmax()) for i in range(min(len(state["planets"]), AZ.MAX_P))]
    return _decode(state, me, logits, size, jc)


def _gen_one(seed):
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    rng = random.Random(seed * 7411 + 5)
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    samples = []
    for t in range(0, 240):
        if _elim(state, 0) or _elim(state, 1):
            break
        rec = (t % 6 == 1)                                 # record ~every 6th turn (MCTS both seats)
        a0 = mcts_action(state, 0, rng) if rec else _greedy(state, 0)
        a1 = mcts_action(state, 1, rng) if rec else _greedy(state, 1)
        if rec:
            for me, a in ((0, a0), (1, a1)):
                Y, Sz = _action_to_labels(state, me, a)
                if Y is None:
                    continue
                P, Mk = AZ._planet_feats(state["planets"], me)
                G = AZ._glob_feats(state["planets"], state["fleets"], me, t)
                samples.append([P, Mk, G, Y, Sz, me])
        S.step(state, [a0, a1], 2)
    if not samples:
        return None

    def res(me):
        if _elim(state, me):
            return 0.0
        if _elim(state, 1 - me):
            return 1.0
        ms = sum(p[5] for p in state["planets"] if p[1] == me) + sum(f[6] for f in state["fleets"] if f[1] == me)
        op = sum(p[5] for p in state["planets"] if p[1] >= 0 and p[1] != me) + \
             sum(f[6] for f in state["fleets"] if f[1] >= 0 and f[1] != me)
        mp = sum(1 for p in state["planets"] if p[1] == me); opp = sum(1 for p in state["planets"] if p[1] >= 0 and p[1] != me)
        d = (ms + 10 * mp) - (op + 10 * opp)
        return 1.0 if d > 0 else (0.5 if d == 0 else 0.0)
    out = []
    for (P, Mk, G, Y, Sz, me) in samples:
        out.append((P, Mk, G, Y, Sz, np.float32(res(me))))
    return out


def main():
    net_pt = sys.argv[2]; out = sys.argv[3]
    n_games = int(sys.argv[4]) if len(sys.argv) > 4 else 800
    sims = int(sys.argv[5]) if len(sys.argv) > 5 else 48
    K = int(sys.argv[6]) if len(sys.argv) > 6 else 6
    jobs = int(sys.argv[7]) if len(sys.argv) > 7 else 40
    seed0 = int(sys.argv[8]) if len(sys.argv) > 8 else 50000
    from multiprocessing import Pool
    import time
    seeds = list(range(seed0, seed0 + n_games))
    print(f"mcts-gen: {len(seeds)} games, sims={sims}, K={K}, jobs={jobs}", flush=True)
    Ps, Ms, Gs, Ys, Ss, Ws = [], [], [], [], [], []
    t0 = time.time(); ng = 0
    with Pool(jobs, initializer=_init, initargs=(net_pt, sims, K)) as pool:
        for gi, res in enumerate(pool.imap_unordered(_gen_one, seeds, chunksize=1)):
            if not res:
                continue
            for (P, Mk, G, Y, Sz, w) in res:
                Ps.append(P); Ms.append(Mk); Gs.append(G); Ys.append(Y); Ss.append(Sz); Ws.append(w)
            ng += len(res)
            if (gi + 1) % 50 == 0:
                print(f"  {gi+1}/{len(seeds)} games, {ng} states, {time.time()-t0:.0f}s", flush=True)
    GID = np.arange(len(Ys), dtype=np.int32) // 8
    np.savez_compressed(out + ".npz", P=np.asarray(Ps, np.float32), M=np.asarray(Ms, np.float32),
                        G=np.asarray(Gs, np.float32), Y=np.asarray(Ys, np.int64),
                        S=np.asarray(Ss, np.float32), W=np.asarray(Ws, np.float32), GID=GID)
    Y = np.asarray(Ys); nl = int(((Y >= 0) & (Y < AZ.MAX_P)).sum()); ns = int((Y != AZ.IGN).sum())
    print(f"DONE: states={len(Ys)} launches {nl}/{ns} ({nl/max(1,ns):.1%}) wall={time.time()-t0:.0f}s -> {out}.npz", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        main()
