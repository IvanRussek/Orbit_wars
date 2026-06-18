"""SEARCH-DISTILL: clone the UNCAPPED heavy crux-search (the ~0.8-0.917-vs-producer
teacher) into the entity-attention net, with a LOSSLESS action label. Unlike
az_distill (clones producer -> caps at producer) this clones a STRONGER, CONSISTENT
teacher (forum insight: distill a strong consistent policy, not blind replays).

Trajectory is played by producer (cheap, on-distribution-ish); each sampled state is
LABELLED by the forced-uncapped search agent (sweep/cand with crux always-on). This is
the BC pass; DAgger (play the student, label with search) is the beleriand iteration.

  python az_distill_search.py gen <out> [n_games=200] [jobs=8] [seed0=950000] [players=2] [label_every=2]
  then: python az_train.py train <out> models/az_sd0.pt --epochs 30
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
import sim as S
from orbital import first_collision

_PM = None      # producer (plays the trajectory)
_TEACH = None   # forced-uncapped search agent (labels)
_MAXS = 498
_CAND_DIR = os.path.join(HERE, "sweep", "cand")


def _init():
    global _PM, _TEACH
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    # force the crux to fire on EVERY labelled state (always-contested, uncapped, no floor)
    os.environ["CX_LO"] = "0.0"; os.environ["CX_HI"] = "1.0"
    os.environ["CX_MAXCRUX"] = "100000"; os.environ["CX_FLOOR"] = "0.0"
    os.environ["CX_CAP"] = "6.0"; os.environ["CX_STEPMAX"] = "999"; os.environ["CX_KHOR"] = "18"
    import importlib.util, warnings
    warnings.filterwarnings("ignore")
    # producer (trajectory)
    sp = importlib.util.spec_from_file_location("prod", os.path.join(HERE, "submissions", "producer_v2s", "main.py"))
    m = importlib.util.module_from_spec(sp); sys.modules["prod"] = m; sp.loader.exec_module(m); _PM = m
    # teacher = forced-search agent (loaded from sweep/cand WITH the env set above)
    if _CAND_DIR not in sys.path:
        sys.path.insert(0, _CAND_DIR)
    spt = importlib.util.spec_from_file_location("teach", os.path.join(_CAND_DIR, "main.py"))
    mt = importlib.util.module_from_spec(spt); sys.modules["teach"] = mt; spt.loader.exec_module(mt); _TEACH = mt


def _obs(state, pid, overage):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state.get("initial_planets", [])],
            "comets": state.get("comets", []), "comet_planet_ids": list(state.get("comet_planet_ids", [])),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state.get("next_fleet_id", 0),
            "step": state.get("step", 0), "player": pid, "episode_steps": _MAXS, "remainingOverageTime": overage}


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
            if p[0] in chosen:
                Y[i] = chosen[p[0]][0]; Sz[i] = chosen[p[0]][1]
            else:
                Y[i] = AZ.MAX_P
    return (Y, Sz) if has else (None, None)


def _gen(args):
    seed, players, label_every = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(players)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    av = state["angular_velocity"]
    mems = [_PM.ProducerLiteMemory() for _ in range(players)]
    cfg = lambda: (_PM.CONFIG_4P if players >= 4 else _PM.ProducerLiteConfig())
    rec = []
    for t in range(0, 300):
        if not (any(p[1] >= 0 for p in state["planets"])):
            break
        if all(not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))
               for pl in range(1, players)):
            break
        acts = []
        for pid in range(players):
            o = _obs(state, pid, 2.0)
            ot = _PM.single_obs_to_tensor(o, player_id=pid)
            row = _PM.run_turn(ot, config=cfg(), player_count=players, memory=mems[pid])
            mv = _PM.sparse_action_row_to_moves(row, o, player_id=pid)   # producer move (trajectory)
            acts.append(mv)
            # LABEL with the forced-uncapped SEARCH teacher (not the producer move)
            if (t % label_every == 0) and pid < 2 and state["planets"] and len(state["planets"]) <= AZ.MAX_P:
                try:
                    tmv = _TEACH.agent(_obs(state, pid, 9999.0))   # high overage -> crux fires
                except Exception:
                    tmv = mv
                Y, Sz = _labels(state["planets"], av, pid, tmv)
                if Y is not None:
                    P, M = AZ._planet_feats(state["planets"], pid)
                    G = AZ._glob_feats(state["planets"], state["fleets"], pid, t)
                    rec.append([P, M, G, Y, Sz, pid])
        S.step(state, acts, players)

    def win(me):
        sc = S.score(state, players); mx = max(sc)
        return 1.0 if (mx > 0 and sc[me] == mx) else (0.5 if mx <= 0 else 0.0)
    return [(P, M, G, Y, Sz, np.float32(win(seat))) for (P, M, G, Y, Sz, seat) in rec]


def main():
    out = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 950000
    players = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    label_every = int(sys.argv[7]) if len(sys.argv) > 7 else 2
    from multiprocessing import get_context
    import time
    seeds = [(seed0 + i, players, label_every) for i in range(n)]
    Ps, Ms, Gs, Ys, Ss, Ws = [], [], [], [], [], []
    t0 = time.time()
    with get_context("spawn").Pool(jobs, initializer=_init) as pool:
        for gi, res in enumerate(pool.imap_unordered(_gen, seeds, chunksize=1)):
            if not res:
                continue
            for (P, M, G, Y, Sz, w) in res:
                Ps.append(P); Ms.append(M); Gs.append(G); Ys.append(Y); Ss.append(Sz); Ws.append(w)
            if (gi + 1) % 20 == 0:
                print(f"  {gi+1}/{n} games, {len(Ys)} states, {time.time()-t0:.0f}s", flush=True)
    GID = np.arange(len(Ys), dtype=np.int32) // 8
    np.savez_compressed(out + ".npz", P=np.asarray(Ps, np.float32), M=np.asarray(Ms, np.float32),
                        G=np.asarray(Gs, np.float32), Y=np.asarray(Ys, np.int64),
                        S=np.asarray(Ss, np.float32), W=np.asarray(Ws, np.float32), GID=GID)
    Y = np.asarray(Ys); nl = int(((Y >= 0) & (Y < AZ.MAX_P)).sum()); ns = int((Y != AZ.IGN).sum())
    print(f"DONE: {len(Ys)} states, launch {nl}/{ns} ({nl/max(1,ns):.1%}), {time.time()-t0:.0f}s -> {out}.npz", flush=True)


if __name__ == "__main__":
    main()
