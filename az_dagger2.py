"""FLEET-AWARE DAgger (az_dagger.py + EYES via az_train2).

Tests the hypothesis max bought: every standalone clone capped at 0.0/0.04 vs producer because the net
was FLEET-BLIND. az_train2 gives per-planet incoming-fleet vision. This re-runs the warm-start path:
  ROUND 0 = producer drives seat0 (clean producer-distribution BC; direct A/B vs old az_gd0=0.0).
  ROUNDS 1+ = current net drives seat0 (true DAgger; producer labels the net's own states).
Gates vs producer after each round. GO signal: clears the 0.0/0.04 ceiling + monotone climb.

  python az_dagger2.py <init.pt> <out_prefix> [rounds=4] [gper=250] [jobs=48] [seed0=960000]
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train2 as AZ
import sim as S
from orbital import robust_aim, first_collision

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


def _net_act(state, me, av, rng):
    torch = _TORCH; planets = state["planets"]; fleets = state["fleets"]
    if not planets or len(planets) > AZ.MAX_P:
        return []
    P, M = AZ._planet_feats(planets, fleets, me, av); G = AZ._glob_feats(planets, fleets, me, state.get("step", 0))
    lg, sz, _ = _NET(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0), torch.tensor(G).unsqueeze(0))
    lg = lg[0].numpy(); sz = sz[0].numpy(); n = len(planets); moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        row = lg[i]
        pr = np.exp(row - row.max()); pr /= pr.sum(); j = int(rng.choices(range(len(row)), weights=pr)[0])
        if j >= n or j == AZ.MAX_P:
            continue
        tgt = planets[j]; ships = min(int(p[5]), max(2, int(round(float(sz[i]) * p[5]))))
        na = robust_aim(p, tgt, ships, planets, av)
        if na is not None:
            moves.append([p[0], na, ships])
    return moves


def _producer_act(state, pid, mem):
    o = _obs(state, pid); ot = _PM.single_obs_to_tensor(o, player_id=pid)
    row = _PM.run_turn(ot, config=_PM.ProducerLiteConfig(), player_count=2, memory=mem)
    return _PM.sparse_action_row_to_moves(row, o, player_id=pid)


def _labels(planets, fleets, av, me, action):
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
    """seat0 driven by producer (bc=1, clean BC) or by net (bc=0, DAgger); ALWAYS labeled by producer."""
    seed, bc = args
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
    bcmem = _PM.ProducerLiteMemory(); rec = []
    for t in range(0, 300):
        if not (any(p[1] == 0 for p in state["planets"]) or any(f[1] == 0 for f in state["fleets"])):
            break
        if not (any(p[1] == 1 for p in state["planets"]) or any(f[1] == 1 for f in state["fleets"])):
            break
        exp = None
        if state["planets"] and len(state["planets"]) <= AZ.MAX_P:
            exp = _producer_act(state, 0, emem)                 # producer expert at this state
            Y, Sz = _labels(state["planets"], state["fleets"], av, 0, exp)
            if Y is not None:
                P, M = AZ._planet_feats(state["planets"], state["fleets"], 0, av)
                G = AZ._glob_feats(state["planets"], state["fleets"], 0, t)
                rec.append((P, M, G, Y, Sz))
        if bc:
            a0 = _producer_act(state, 0, bcmem) if exp is None else exp   # producer drives seat0
        else:
            a0 = _net_act(state, 0, av, rng)                              # net drives seat0
        a1 = _producer_act(state, 1, pmem)
        S.step(state, [a0, a1], 2)
    return [(P, M, G, Y, Sz, np.float32(0.5)) for (P, M, G, Y, Sz) in rec]


def main():
    init = sys.argv[1]; out = sys.argv[2]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    gper = int(sys.argv[4]) if len(sys.argv) > 4 else 250
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 48
    seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 960000
    from multiprocessing import Pool
    agg_P, agg_M, agg_G, agg_Y, agg_S, agg_W = [], [], [], [], [], []
    cur = init
    for rd in range(rounds):
        bc = 1 if rd == 0 else 0
        t0 = time.time(); seeds = [(seed0 + rd * gper + i, bc) for i in range(gper)]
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
        kind = "BC(producer drives)" if bc else "DAgger(net drives)"
        print(f"[round {rd}] {kind}: {len(agg_Y)} states (launch {nl}), gen {time.time()-t0:.0f}s -> retrain", flush=True)
        mdl = f"{out}_r{rd}.pt"
        os.system(f"OMP_NUM_THREADS=8 {sys.executable} az_train2.py train {pre} {mdl} --epochs 40")
        cur = mdl
        os.system(f"OMP_NUM_THREADS=1 {sys.executable} az_actor2.py test {mdl} 40 {min(jobs,20)}")
        print(f"[round {rd}] retrained -> {mdl}\n", flush=True)
    print("DAGGER2 DONE ->", cur, flush=True)


if __name__ == "__main__":
    main()
