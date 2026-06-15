"""ExIt / Sampled Decoupled-UCT MCTS on the az_train3 net, with the PRODUCER-CLONE as the in-tree
opponent model. THE fix vs az_mcts: player-1 candidates are sampled from a frozen producer-CLONE net
(not the self-lineage), so the root visit distribution is a BEST-RESPONSE to the producer's move
distribution, not to ourselves. Games are played vs the REAL producer; we record player-0's MCTS
visit-policy target + the true game outcome -> distill with az_train3 -> iterate.

Targets the diagnosed failure (weak mid-game expansion vs producer): the exact-sim search finds the
expansion/capture moves the raw policy misses, distillation bakes them into the net, breaking the
cold-start that flat PPO (az_pg3/az_pg4) could not.

  python az_mcts3.py gen <net.pt> <clone.pt> <out_prefix> [n_games=600] [sims=48] [K=6] [jobs=40] [seed0=60000]
  then: python az_train3.py train <out_prefix> <new_net.pt> --warm <net.pt> --epochs 30
        python az_actor3.py test <new_net.pt> 60 16     # gate standalone greedy vs producer
"""
import os, sys, copy, math, random, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train3 as AZ
import sim as S
from orbital import robust_aim, first_collision

_NET = None; _CLONE = None; _TORCH = None; _PM = None; _SIMS = 48; _K = 6; _MAXS = 498
C_PUCT = 1.5


def _init(net_pt, clone_pt, sims, K):
    global _NET, _CLONE, _TORCH, _PM, _SIMS, _K
    import torch, torch.nn as nn, importlib.util, warnings
    warnings.filterwarnings("ignore")
    _TORCH = torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"

    def load(pt):
        d = torch.load(pt, map_location="cpu", weights_only=False)
        net = AZ.make_net(torch, nn, **(d.get("cfg") or {})); net.load_state_dict(d["state"]); net.eval()
        return net
    _NET = load(net_pt)
    _CLONE = load(clone_pt) if (clone_pt and clone_pt != "None") else _NET
    _SIMS = sims; _K = K
    sp = importlib.util.spec_from_file_location("prod", os.path.join(HERE, "submissions", "producer_v2s", "main.py"))
    _PM = importlib.util.module_from_spec(sp); sys.modules["prod"] = _PM; sp.loader.exec_module(_PM)


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state.get("initial_planets", [])],
            "comets": state.get("comets", []), "comet_planet_ids": list(state.get("comet_planet_ids", [])),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state.get("next_fleet_id", 0),
            "step": state.get("step", 0), "player": pid, "episode_steps": _MAXS, "remainingOverageTime": 2.0}


def _fwd(state, me, net):
    torch = _TORCH; planets = state["planets"]; fleets = state["fleets"]; av = state["angular_velocity"]
    P, M = AZ._planet_feats(planets, fleets, me, av); G = AZ._glob_feats(planets, fleets, me, state.get("step", 0))
    lg, sz, v = net(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0), torch.tensor(G).unsqueeze(0))
    return lg[0].numpy(), sz[0].numpy(), float(v[0])


def _decode(state, me, size, jchoice):
    planets = state["planets"]; av = state["angular_velocity"]; moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        j = jchoice[i] if i < len(jchoice) else AZ.MAX_P
        if j >= AZ.MAX_P or j >= len(planets):
            continue
        tgt = planets[j]; ships = min(int(p[5]), max(2, int(round(float(size[i]) * p[5]))))
        na = robust_aim(p, tgt, ships, planets, av)
        if na is not None:
            moves.append([p[0], na, ships])
    return moves


def _sample_candidates(state, me, net, rng):
    """Sample up to K joint actions from `net`'s per-source policy; freq -> prior."""
    lg, sz, _ = _fwd(state, me, net); planets = state["planets"]; n = len(planets)
    srcs = [i for i, p in enumerate(planets[:AZ.MAX_P]) if p[1] == me and p[5] >= 2]
    if not srcs:
        return [[]], [1.0], sz
    probs = {}
    for i in srcs:
        row = lg[i].copy(); pr = np.exp(row - row.max()); pr /= pr.sum(); probs[i] = pr
    cc = {}
    for _ in range(max(_K * 3, 12)):
        jc = tuple(rng.choices(range(len(probs[i])), weights=probs[i])[0] for i in srcs)
        cc[jc] = cc.get(jc, 0) + 1
    greedy = tuple(int(np.argmax(probs[i])) for i in srcs); cc[greedy] = cc.get(greedy, 0) + 2
    top = sorted(cc.items(), key=lambda kv: -kv[1])[:_K]; tot = sum(c for _, c in top)
    cands = []; priors = []
    for jc, c in top:
        full = {srcs[k]: jc[k] for k in range(len(srcs))}
        jchoice = [full.get(i, AZ.MAX_P) for i in range(min(n, AZ.MAX_P))]
        cands.append(_decode(state, me, sz, jchoice)); priors.append(c / tot)
    return cands, priors, sz


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


class _Node:
    __slots__ = ("state", "c0", "c1", "p0", "p1", "N0", "N1", "W0", "W1", "kids", "term")

    def __init__(self, state):
        self.state = state; self.c0 = self.c1 = None; self.term = None; self.kids = {}


def _expand(node, rng):
    st = node.state
    if _elim(st, 0):
        node.term = -1.0; return -1.0
    if _elim(st, 1):
        node.term = 1.0; return 1.0
    node.c0, node.p0, _ = _sample_candidates(st, 0, _NET, rng)      # player-0 = us
    node.c1, node.p1, _ = _sample_candidates(st, 1, _CLONE, rng)    # player-1 = PRODUCER-CLONE model
    node.N0 = np.zeros(len(node.c0)); node.W0 = np.zeros(len(node.c0))
    node.N1 = np.zeros(len(node.c1)); node.W1 = np.zeros(len(node.c1))
    _, _, v = _fwd(st, 0, _NET)                                     # value-net leaf (player-0 perspective)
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
        _, _, v = _fwd(node.state, 0, _NET); return v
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


def mcts_action(state, rng):
    """Run MCTS from `state` for player-0; return (best action, visit-weighted policy over candidates)."""
    root = _Node(copy.deepcopy(state)); _expand(root, rng)
    if root.term is not None or len(root.c0) <= 1:
        return root.c0[0]
    for _ in range(_SIMS):
        _simulate(root, rng)
    return root.c0[int(np.argmax(root.N0))]


def _greedy(state, me, net):
    lg, sz, _ = _fwd(state, me, net)
    jc = [int(lg[i].argmax()) for i in range(min(len(state["planets"]), AZ.MAX_P))]
    return _decode(state, me, sz, jc)


def _producer_act(state, mem):
    o = _obs(state, 1); ot = _PM.single_obs_to_tensor(o, player_id=1)
    row = _PM.run_turn(ot, config=_PM.ProducerLiteConfig(), player_count=2, memory=mem)
    return _PM.sparse_action_row_to_moves(row, o, player_id=1)


def _action_to_labels(state, action):
    """player-0 action (moves) -> az_train3 (Y target-idx/NOOP, Sz size-frac)."""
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
        if p[1] == 0 and p[5] >= 2:
            has = True
            Y[i] = chosen[p[0]][0] if p[0] in chosen else AZ.MAX_P
            if p[0] in chosen:
                Sz[i] = chosen[p[0]][1]
    return (Y, Sz) if has else (None, None)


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
    pmem = _PM.ProducerLiteMemory()
    samples = []
    for t in range(0, 300):
        if _elim(state, 0) or _elim(state, 1):
            break
        rec = (t % 4 == 1)                                          # MCTS-label ~every 4th turn (player-0)
        a0 = mcts_action(state, rng) if rec else _greedy(state, 0, _NET)
        a1 = _producer_act(state, pmem)                            # opponent = the REAL producer
        if rec and state["planets"] and len(state["planets"]) <= AZ.MAX_P:
            Y, Sz = _action_to_labels(state, a0)
            if Y is not None:
                P, M = AZ._planet_feats(state["planets"], state["fleets"], 0, state["angular_velocity"])
                G = AZ._glob_feats(state["planets"], state["fleets"], 0, t)
                samples.append([P, M, G, Y, Sz])
        S.step(state, [a0, a1], 2)
    if not samples:
        return None

    def res():
        if _elim(state, 0):
            return 0.0
        if _elim(state, 1):
            return 1.0
        ms = sum(p[5] for p in state["planets"] if p[1] == 0) + sum(f[6] for f in state["fleets"] if f[1] == 0)
        op = sum(p[5] for p in state["planets"] if p[1] == 1) + sum(f[6] for f in state["fleets"] if f[1] == 1)
        mp = sum(1 for p in state["planets"] if p[1] == 0); opp = sum(1 for p in state["planets"] if p[1] == 1)
        d = (ms + 10 * mp) - (op + 10 * opp)
        return 1.0 if d > 0 else (0.5 if d == 0 else 0.0)
    W = np.float32(res())
    return [(P, M, G, Y, Sz, W) for (P, M, G, Y, Sz) in samples]


def main():
    net_pt = sys.argv[2]; clone_pt = sys.argv[3]; out = sys.argv[4]
    n_games = int(sys.argv[5]) if len(sys.argv) > 5 else 600
    sims = int(sys.argv[6]) if len(sys.argv) > 6 else 48
    K = int(sys.argv[7]) if len(sys.argv) > 7 else 6
    jobs = int(sys.argv[8]) if len(sys.argv) > 8 else 40
    seed0 = int(sys.argv[9]) if len(sys.argv) > 9 else 60000
    from multiprocessing import Pool
    seeds = list(range(seed0, seed0 + n_games))
    print(f"mcts3-gen: {len(seeds)} games vs REAL producer, clone-in-tree={clone_pt}, sims={sims}, K={K}, jobs={jobs}", flush=True)
    Ps, Ms, Gs, Ys, Ss, Ws = [], [], [], [], [], []
    t0 = time.time(); ng = 0; won = 0; nwon = 0
    with Pool(jobs, initializer=_init, initargs=(net_pt, clone_pt, sims, K)) as pool:
        for gi, res in enumerate(pool.imap_unordered(_gen_one, seeds, chunksize=1)):
            if not res:
                continue
            for (P, M, G, Y, Sz, w) in res:
                Ps.append(P); Ms.append(M); Gs.append(G); Ys.append(Y); Ss.append(Sz); Ws.append(w)
            ng += len(res); won += float(res[0][5]); nwon += 1
            if (gi + 1) % 50 == 0:
                print(f"  {gi+1}/{len(seeds)} games, {ng} states, mcts-game-winrate~{won/max(1,nwon):.3f}, {time.time()-t0:.0f}s", flush=True)
    if not Ys:
        print("NO DATA", flush=True); return
    GID = np.arange(len(Ys), dtype=np.int32) // 8
    np.savez_compressed(out + ".npz", P=np.asarray(Ps, np.float32), M=np.asarray(Ms, np.float32),
                        G=np.asarray(Gs, np.float32), Y=np.asarray(Ys, np.int64),
                        S=np.asarray(Ss, np.float32), W=np.asarray(Ws, np.float32), GID=GID)
    Y = np.asarray(Ys); nl = int(((Y >= 0) & (Y < AZ.MAX_P)).sum()); ns = int((Y != AZ.IGN).sum())
    print(f"DONE: states={len(Ys)} launches {nl}/{ns} ({nl/max(1,ns):.1%}) mcts-vs-producer-winrate~{won/max(1,nwon):.3f} "
          f"wall={time.time()-t0:.0f}s -> {out}.npz", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        main()
