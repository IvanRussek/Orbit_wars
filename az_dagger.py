"""DAgger: fix the BC compounding-error wall (clone imitates producer at 0.78 acc but loses 0/40 because
errors compound on its OWN trajectory distribution). Each round: the CURRENT net plays (states IT visits),
label those states with the PRODUCER expert's action, aggregate, retrain. -> drives the net to producer
parity on its own state distribution (the thing plain BC can't do).

  python az_dagger.py <init_net.pt> <out_prefix> [rounds=6] [games_per=300] [jobs=72] [seed0=950000]
Each round saves <out_prefix>_rN.pt; gate externally with az_actor.py test.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
import sim as S
from orbital import solve_intercept, first_collision

_NET = None; _TORCH = None; _PM = None; _MAXS = 498


def _init(net_pt):
    global _NET, _TORCH, _PM
    import torch, torch.nn as nn, importlib.util, warnings
    warnings.filterwarnings("ignore")
    _TORCH = torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    d = torch.load(net_pt, map_location="cpu", weights_only=False)
    _NET = AZ.make_net(torch, nn, **(d.get("cfg") or {})); _NET.load_state_dict(d["state"]); _NET.eval()
    sp = importlib.util.spec_from_file_location("prod", os.path.join(HERE, "submissions", "producer_v2s", "main.py"))
    _PM = importlib.util.module_from_spec(sp); sys.modules["prod"] = _PM; sp.loader.exec_module(_PM)


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state.get("initial_planets", [])],
            "comets": state.get("comets", []), "comet_planet_ids": list(state.get("comet_planet_ids", [])),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state.get("next_fleet_id", 0),
            "step": state.get("step", 0), "player": pid, "episode_steps": _MAXS, "remainingOverageTime": 2.0}


def _net_act(state, me, av, sample, rng):
    """current net's move (sampled for exploration -> diverse on-policy states)."""
    torch = _TORCH; planets = state["planets"]; fleets = state["fleets"]
    if not planets or len(planets) > AZ.MAX_P:
        return []
    P, M = AZ._planet_feats(planets, me); G = AZ._glob_feats(planets, fleets, me, state.get("step", 0))
    lg, sz, _ = _NET(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0), torch.tensor(G).unsqueeze(0))
    lg = lg[0].numpy(); sz = sz[0].numpy(); n = len(planets); moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        row = lg[i]
        if sample:
            pr = np.exp(row - row.max()); pr /= pr.sum(); j = int(rng.choices(range(len(row)), weights=pr)[0])
        else:
            j = int(row.argmax())
        if j >= n or j == AZ.MAX_P:
            continue
        tgt = planets[j]; ships = min(int(p[5]), max(2, int(round(float(sz[i]) * p[5]))))
        sol = solve_intercept(p[2], p[3], tgt, ships, av)
        if sol is None:
            continue
        ang = sol[0]; kind, hit, _ = first_collision(p, ang, ships, planets, av)
        if kind == "planet" and hit == tgt[0]:
            moves.append([p[0], ang, ships])
    return moves


def _producer_act(state, pid, mem):
    o = _obs(state, pid); ot = _PM.single_obs_to_tensor(o, player_id=pid)
    row = _PM.run_turn(ot, config=_PM.ProducerLiteConfig(), player_count=2, memory=mem)
    return _PM.sparse_action_row_to_moves(row, o, player_id=pid)


def _labels(planets, av, me, action):
    pmap = {p[0]: p for p in planets}; idx_of = {p[0]: i for i, p in enumerate(planets)}
    chosen = {}
    for l in action or []:
        if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None:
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


def _gen(args):
    """net plays seat0 (sampled) vs producer seat1; label EVERY state seat0 visits with producer's action."""
    seed, = args
    import random, contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    rng = random.Random(seed * 5237 + 11)
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    av = state["angular_velocity"]; pmem = _PM.ProducerLiteMemory(); emem = _PM.ProducerLiteMemory()
    rec = []
    for t in range(0, 300):
        if not (any(p[1] == 0 for p in state["planets"]) or any(f[1] == 0 for f in state["fleets"])):
            break
        if not (any(p[1] == 1 for p in state["planets"]) or any(f[1] == 1 for f in state["fleets"])):
            break
        # seat0 = the NET (sampled, on-policy states); but LABEL with producer expert
        if state["planets"] and len(state["planets"]) <= AZ.MAX_P:
            exp = _producer_act(state, 0, emem)                 # producer's action AT this net-visited state
            Y, Sz = _labels(state["planets"], av, 0, exp)
            if Y is not None:
                P, M = AZ._planet_feats(state["planets"], 0); G = AZ._glob_feats(state["planets"], state["fleets"], 0, t)
                rec.append((P, M, G, Y, Sz))
        a0 = _net_act(state, 0, av, sample=True, rng=rng)       # net drives the trajectory
        a1 = _producer_act(state, 1, pmem)
        S.step(state, [a0, a1], 2)
    return [(P, M, G, Y, Sz, np.float32(0.5)) for (P, M, G, Y, Sz) in rec]   # W unused for DAgger (BC)


def main():
    init = sys.argv[1]; out = sys.argv[2]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    gper = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 72
    seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 950000
    from multiprocessing import Pool
    agg_P, agg_M, agg_G, agg_Y, agg_S, agg_W = [], [], [], [], [], []
    cur = init
    for rd in range(rounds):
        t0 = time.time(); seeds = [(seed0 + rd * gper + i,) for i in range(gper)]
        with Pool(jobs, initializer=_init, initargs=(cur,)) as pool:
            for res in pool.imap_unordered(_gen, seeds, chunksize=2):
                if not res:
                    continue
                for (P, M, G, Y, Sz, w) in res:
                    agg_P.append(P); agg_M.append(M); agg_G.append(G); agg_Y.append(Y); agg_S.append(Sz); agg_W.append(w)
        GID = np.arange(len(agg_Y), dtype=np.int32) // 8
        pre = f"{out}_data_r{rd}"
        np.savez_compressed(pre + ".npz", P=np.asarray(agg_P, np.float32), M=np.asarray(agg_M, np.float32),
                            G=np.asarray(agg_G, np.float32), Y=np.asarray(agg_Y, np.int64),
                            S=np.asarray(agg_S, np.float32), W=np.asarray(agg_W, np.float32), GID=GID)
        nl = int(((np.asarray(agg_Y) >= 0) & (np.asarray(agg_Y) < AZ.MAX_P)).sum())
        print(f"[round {rd}] aggregated {len(agg_Y)} states (launch {nl}), gen {time.time()-t0:.0f}s -> retrain", flush=True)
        # retrain from scratch on aggregated data
        mdl = f"{out}_r{rd}.pt"
        os.system(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','4')} OMP_NUM_THREADS=8 "
                  f"{sys.executable} az_train.py train {pre} {mdl} --epochs 25")
        cur = mdl
        print(f"[round {rd}] retrained -> {mdl}", flush=True)
    print("DAGGER DONE ->", cur, flush=True)


if __name__ == "__main__":
    main()
