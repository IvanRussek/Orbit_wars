"""Producer-DISTILL: clone producer_v2s into the entity-attention net (gen-0').

Why: pure self-play from the weak BC gen0 (0.025 vs producer) is ORTHOGONAL to beating producer
(measured: 6M self-play steps -> genWR up but WR-vs-producer = 0.000). The fix is a warm-start at
~producer parity, from which league/PG can improve ABOVE producer. We have unlimited clean producer
data. This generates producer-vs-producer games on sim.py and featurizes them into az_train BC format.

  python az_distill.py gen <out.npz> [n_games=800] [jobs=72] [seed0=900000] [players=2]
  then: python az_train.py train <out_prefix> models/az_gd0.pt --epochs 30   (optionally --warm models/az_gen0.pt)
"""
import os, sys, copy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
import sim as S
from orbital import first_collision

_PM = None; _MAXS = 498


def _init():
    global _PM
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import importlib.util, warnings
    warnings.filterwarnings("ignore")
    sp = importlib.util.spec_from_file_location("prod", os.path.join(HERE, "submissions", "producer_v2s", "main.py"))
    m = importlib.util.module_from_spec(sp); sys.modules["prod"] = m; sp.loader.exec_module(m)
    _PM = m


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state.get("initial_planets", [])],
            "comets": state.get("comets", []), "comet_planet_ids": list(state.get("comet_planet_ids", [])),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state.get("next_fleet_id", 0),
            "step": state.get("step", 0), "player": pid, "episode_steps": _MAXS, "remainingOverageTime": 2.0}


def _labels(planets, av, me, action):
    """producer move -> (Y[MAX_P] target idx / NOOP, Sz[MAX_P] size frac) in az_train format."""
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
    seed, players = args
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
            o = _obs(state, pid)
            ot = _PM.single_obs_to_tensor(o, player_id=pid)
            row = _PM.run_turn(ot, config=cfg(), player_count=players, memory=mems[pid])
            mv = _PM.sparse_action_row_to_moves(row, o, player_id=pid)
            acts.append(mv)
            if t % 2 == 0 and pid < 2 and len(state["planets"]) <= AZ.MAX_P and state["planets"]:
                Y, Sz = _labels(state["planets"], av, pid, mv)
                if Y is not None:
                    P, M = AZ._planet_feats(state["planets"], pid)
                    G = AZ._glob_feats(state["planets"], state["fleets"], pid, t)
                    rec.append([P, M, G, Y, Sz, pid])
        S.step(state, acts, players)
    # win label per seat
    def win(me):
        sc = S.score(state, players); mx = max(sc)
        return 1.0 if (mx > 0 and sc[me] == mx) else (0.5 if mx <= 0 else 0.0)
    out = [(P, M, G, Y, Sz, np.float32(win(seat))) for (P, M, G, Y, Sz, seat) in rec]
    return out


def main():
    out = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 72
    seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 900000
    players = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    from multiprocessing import Pool
    import time
    seeds = [(seed0 + i, players) for i in range(n)]
    Ps, Ms, Gs, Ys, Ss, Ws = [], [], [], [], [], []
    t0 = time.time()
    with Pool(jobs, initializer=_init) as pool:
        for gi, res in enumerate(pool.imap_unordered(_gen, seeds, chunksize=2)):
            if not res:
                continue
            for (P, M, G, Y, Sz, w) in res:
                Ps.append(P); Ms.append(M); Gs.append(G); Ys.append(Y); Ss.append(Sz); Ws.append(w)
            if (gi + 1) % 100 == 0:
                print(f"  {gi+1}/{n} games, {len(Ys)} states, {time.time()-t0:.0f}s", flush=True)
    GID = np.arange(len(Ys), dtype=np.int32) // 8
    np.savez_compressed(out + ".npz", P=np.asarray(Ps, np.float32), M=np.asarray(Ms, np.float32),
                        G=np.asarray(Gs, np.float32), Y=np.asarray(Ys, np.int64),
                        S=np.asarray(Ss, np.float32), W=np.asarray(Ws, np.float32), GID=GID)
    Y = np.asarray(Ys); nl = int(((Y >= 0) & (Y < AZ.MAX_P)).sum()); ns = int((Y != AZ.IGN).sum())
    print(f"DONE: {len(Ys)} states, launch {nl}/{ns} ({nl/max(1,ns):.1%}), {time.time()-t0:.0f}s -> {out}.npz", flush=True)


if __name__ == "__main__":
    main()
