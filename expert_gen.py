"""EXPERT-ITERATION data generator (the AlphaZero policy-improvement engine). Fast producer
self-play samples states; on each, the EXPERT = pcrux-search (strong policy proposes M samples +
crux reorders + HOLD, ACCURATE H18-producer judge) picks the best action. That best action becomes
the new policy TARGET -> the policy distills the SEARCH (better than raw imitation), iter over iter.

Output = policy-training npz (G,C,Y,S,GIDS) in the same format as strong_bc -> retrain (mixed with
strong-BC data to avoid forgetting) -> stronger policy -> better proposals -> stronger expert.

  python expert_gen.py <policy.pt> <out_prefix> [n_states=8000] [M=8] [jobs=72] [seed0=20000]
"""
import os, sys, glob, random, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jake_policy as JP
from orbital import first_collision

_POLPT = None
_M = 8


def _init(polpt, M):
    global _POLPT, _M, _W, _cx, _S, _PI, _SB, _PESS
    _POLPT = polpt; _M = M; _PESS = os.environ.get("EXPERT_PESS", "0") == "1"
    import torch; torch.set_num_threads(1)
    import crux_search as cx, sim as S, policy_infer as PI, search_bot as SB
    _cx, _S, _PI, _SB = cx, S, PI, SB
    _W = PI.load_policy(polpt)


def _featurize_target(planets, fleets, av, t, me, action):
    """one (state, expert-action) -> policy training groups for seat me (strong_bc format)."""
    pmap = {p[0]: p for p in planets}
    chosen = {}
    for l in action:
        if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None:
            continue
        if pmap[l[0]][1] != me:
            continue
        kind, pid, eta = first_collision(pmap[l[0]], l[1], l[2], planets, av)
        if kind == "planet":
            chosen[l[0]] = (pid, min(1.0, l[2] / max(pmap[l[0]][5], 1.0)))
    mine = [p for p in planets if p[1] == me]
    if not mine:
        return []
    gf = JP._glob_feats(planets, fleets, me, t)
    press = JP._pressure_map(planets, me)
    opps = [p for p in planets if p[1] >= 0 and p[1] != me]
    oc = ((sum(p[2] for p in opps) / len(opps), sum(p[3] for p in opps) / len(opps)) if opps else (50.0, 50.0))
    mc = (sum(p[2] for p in mine) / len(mine), sum(p[3] for p in mine) / len(mine))
    out = []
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
        out.append((gf, cm, label, size))
    return out


def _gen_one(seed):
    """producer self-play -> sample ~6 contested states -> expert-search each -> training groups."""
    cx, S, PI, SB = _cx, _S, _PI, _SB
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    rng = random.Random(seed * 7919 + 1)
    cfg = cx.pm.ProducerLiteConfig()
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    mems = [cx.pm.ProducerLiteMemory() for _ in range(2)]
    av = state["angular_velocity"]
    G, C, Y, Sz = [], [], [], []
    # sample states at a few t in the contested window
    targets = sorted(rng.sample(range(35, 170), 6))
    ti = 0
    for t in range(0, 175):
        if ti < len(targets) and t == targets[ti]:
            ti += 1
            for me in range(2):
                state["_me"] = me
                warm = cx._plan(state, me, cfg, mems[me], 2)
                # contested only: value in band (cheap filter)
                v = cx.value_of(state, me, 2)
                if not (0.30 <= v <= 0.70):
                    continue
                best, bv, base_v, nu = SB.polcrux_action(state, me, _W, 2, cfg, M=_M, rng=rng,
                                                         warm=warm, pess=_PESS)
                if bv <= base_v + 1e-6:        # only train on states where search actually improved
                    continue
                for (gf, cm, lab, sz) in _featurize_target(state["planets"], state["fleets"], av, t, me, best):
                    G.append(gf); C.append(cm); Y.append(lab); Sz.append(sz)
        acts = [cx._plan(state, p, cfg, mems[p], 2) for p in range(2)]
        S.step(state, acts, 2)
        if any(not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))
               for pl in range(2)):
            break
    if not Y:
        return None
    return (np.asarray(G, dtype=np.float16), np.asarray(C, dtype=np.float16),
            np.asarray(Y, dtype=np.int16), np.asarray(Sz, dtype=np.float16))


def main():
    polpt = sys.argv[1]; out = sys.argv[2]
    n_states = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
    M = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 72
    seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 20000
    n_seeds = n_states // 4 + 1     # ~ a few labeled states per seed (after contested+improve filters)
    seeds = list(range(seed0, seed0 + n_seeds))
    print(f"expert-gen: {len(seeds)} seeds, policy={polpt}, M={M}, jobs={jobs}", flush=True)
    Gs, Cs, Ys, Ss, GIDS = [], [], [], [], []
    t0 = time.time(); ng = 0
    with Pool(jobs, initializer=_init, initargs=(polpt, M)) as pool:
        for gid, res in enumerate(pool.imap_unordered(_gen_one, seeds, chunksize=2)):
            if res is None:
                continue
            G, C, Y, Sz = res
            Gs.append(G); Cs.append(C); Ys.append(Y); Ss.append(Sz)
            GIDS.append(np.full(len(Y), gid, dtype=np.int32)); ng += len(Y)
            if (gid + 1) % 100 == 0:
                print(f"  {gid+1}/{len(seeds)} seeds, {ng} groups, {time.time()-t0:.0f}s", flush=True)
            if ng >= n_states * 3:        # groups ~ 3x states (multi-source); enough
                break
    G = np.concatenate(Gs); C = np.concatenate(Cs); Y = np.concatenate(Ys)
    Sa = np.concatenate(Ss); GIDS = np.concatenate(GIDS)
    np.savez_compressed(out + ".npz", G=G, C=C, Y=Y, S=Sa, GIDS=GIDS)
    nl = int((Y < JP.MAX_T).sum())
    print(f"DONE: groups={len(Y)} launches={nl} ({nl/max(1,len(Y)):.1%}) wall={time.time()-t0:.0f}s -> {out}.npz",
          flush=True)


if __name__ == "__main__":
    main()
