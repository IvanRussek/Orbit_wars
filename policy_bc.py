"""Fast POLICY net (the keystone): BC-distill producer's per-source target+size decisions from
gen_replays. Reuses jake_policy's architecture (per-source target softmax + size head) but trains
on PRODUCER (regular teacher) instead of Jake, reading the gen_replays pkl format.

Output = a <1ms policy used as (a) candidate PRIOR for the SA optimizer, (b) cheap+meaningful
rollout policy for both sides (so SA's objective can be deep, not myopic).

  .venv/bin/python policy_bc.py build  <replays_dir> <npz_prefix>
  .venv/bin/python policy_bc.py train  <npz_prefix> <model.pt>     # = jake_policy.train
  .venv/bin/python policy_bc.py all     <replays_dir> <prefix>      # build+train+export
"""
import os, sys, glob, pickle, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jake_policy as JP          # MAX_T, N_CAND_F, N_GLOB_F, _glob_feats, _cand_feats, _pressure_map, Net, train
from orbital import first_collision


def _av_for(seed, players, _cache={}):
    key = (seed, players)
    if key in _cache:
        return _cache[key]
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(players)
    av = env.steps[0][0]["observation"].get("angular_velocity", 0.035)
    _cache[key] = av
    return av


def build(replays_dir, out_prefix, max_games=0):
    files = sorted(glob.glob(os.path.join(replays_dir, "*.pkl")))
    G, C, Y, S, GIDS = [], [], [], [], []
    gid = 0; n_states = 0
    for fp in files:
        games = pickle.load(open(fp, "rb"))
        if max_games:
            games = games[:max_games]
        for game in games:
            players = game["players"]; seed = game["seed"]
            av = _av_for(seed, players)
            for turn in game["turns"]:
                planets = turn["planets"]
                # adapt gen_replays fleet [owner,ships] -> jake_policy full-tuple expectation (f[1]=owner,f[6]=ships)
                fleets_full = [[0, o, 0, 0, 0, 0, s] for (o, s) in turn["fleets"]]
                pmap = {p[0]: p for p in planets}
                for me in range(players):
                    acts = turn["actions"][me] if me < len(turn["actions"]) else []
                    chosen = {}
                    for l in acts:
                        if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None:
                            continue
                        kind, pid, eta = first_collision(pmap[l[0]], l[1], l[2], planets, av)
                        if kind == "planet":
                            frac = min(1.0, l[2] / max(pmap[l[0]][5], 1.0))
                            chosen[l[0]] = (pid, frac)
                    gf = JP._glob_feats(planets, fleets_full, me, turn["t"])
                    press = JP._pressure_map(planets, me)
                    opps = [p for p in planets if p[1] >= 0 and p[1] != me]
                    mine = [p for p in planets if p[1] == me]
                    oc = ((sum(p[2] for p in opps) / len(opps), sum(p[3] for p in opps) / len(opps))
                          if opps else (50.0, 50.0))
                    mc = ((sum(p[2] for p in mine) / len(mine), sum(p[3] for p in mine) / len(mine))
                          if mine else (50.0, 50.0))
                    for src in mine:
                        if src[5] < 2:
                            continue
                        cands = [p for p in planets if p[0] != src[0]][:JP.MAX_T]
                        cm = np.zeros((JP.MAX_T, JP.N_CAND_F), dtype=np.float16)
                        label = JP.MAX_T; size = 0.0
                        for ci, tgt in enumerate(cands):
                            cm[ci] = JP._cand_feats(src, tgt, me, oc, mc, press)
                            if src[0] in chosen and chosen[src[0]][0] == tgt[0]:
                                label = ci; size = chosen[src[0]][1]
                        G.append(gf); C.append(cm); Y.append(label); S.append(size); GIDS.append(gid)
                    n_states += 1
            gid += 1
    G = np.asarray(G, dtype=np.float16); C = np.asarray(C, dtype=np.float16)
    Y = np.asarray(Y, dtype=np.int16); S = np.asarray(S, dtype=np.float16); GIDS = np.asarray(GIDS, dtype=np.int32)
    np.savez_compressed(out_prefix + ".npz", G=G, C=C, Y=Y, S=S, GIDS=GIDS)
    nl = int((Y < JP.MAX_T).sum())
    print(f"games={gid} states={n_states} groups={len(Y)} launches={nl} ({nl/max(1,len(Y)):.1%}) -> {out_prefix}.npz")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    elif cmd == "train":
        JP.train(sys.argv[2], sys.argv[3])
    elif cmd == "all":
        build(sys.argv[2], sys.argv[3]); JP.train(sys.argv[3], sys.argv[3] + ".pt")
