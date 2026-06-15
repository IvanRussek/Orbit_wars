"""M2 — AlphaZero SELF-PLAY expert-iteration for the board-aware actor.

AZ plays ITSELF (not the producer -> optimizes GENERAL strength, dodges the clone-proxy trap). At
sampled states the SEARCH (AZ proposes greedy + M samples -> short AZ-rollout, AZ-value leaf -> pick
best) is the policy-improvement operator. (state, search-best-action, game-outcome) -> retrain AZ.
The search discovers e.g. "expand more -> higher value" -> gen+1 fixes the imitation's under-expansion.

  python az_selfplay.py gen <net.pt> <out_prefix> [n_games=1500] [M=8] [H=12] [jobs=40] [seed0=30000]
"""
import os, sys, copy, math, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
import sim as S
from orbital import solve_intercept, first_collision

_NET = None; _TORCH = None; _M = 8; _H = 12


_OPP_POOL = []  # LEAGUE opponent pool (OPP="producer_v2s,pcrux_frag,penguin_v1"); empty -> self-play
_CUR_OPP = None # this game's opponent (rotated per game); None -> self-play game


def _init(net_pt, M, H):
    global _NET, _TORCH, _M, _H, _OPP_POOL
    import torch, torch.nn as nn
    _TORCH = torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    d = torch.load(net_pt, map_location="cpu", weights_only=False)
    net = AZ.make_net(torch, nn, **(d.get("cfg") or {})); net.load_state_dict(d["state"]); net.eval()
    _NET = net; _M = M; _H = H
    import importlib.util
    _OPP_POOL = []
    for name in [x for x in os.environ.get("OPP", "").split(",") if x]:
        sp = importlib.util.spec_from_file_location("opp_" + name, os.path.join(HERE, "submissions", name, "main.py"))
        m = importlib.util.module_from_spec(sp); sys.modules["opp_" + name] = m; sp.loader.exec_module(m)
        _OPP_POOL.append(m.agent)


def _obs_from_state(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state.get("initial_planets", [])],
            "comets": state.get("comets", []), "comet_planet_ids": list(state.get("comet_planet_ids", [])),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state.get("next_fleet_id", 0),
            "step": state.get("step", 0), "player": pid, "episode_steps": _MAXS,
            "remainingOverageTime": 2.0}


def _opp_action(state, pid):
    """opponent move: this game's LEAGUE opponent (producer/frag/...) if set, else AZ-self (greedy)."""
    if _CUR_OPP is not None:
        try:
            return _CUR_OPP(_obs_from_state(state, pid)) or []
        except Exception:
            return []
    return az_action(state, pid)


def _forward(planets, fleets, me, step):
    torch = _TORCH
    P, M = AZ._planet_feats(planets, me); G = AZ._glob_feats(planets, fleets, me, step)
    logits, size, value = _NET(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0),
                               torch.tensor(G).unsqueeze(0))
    return logits[0].numpy(), size[0].numpy(), float(value[0])


def az_action(state, me, sample=False, rng=None, temp=1.0):
    planets = state["planets"]; fleets = state["fleets"]; av = state["angular_velocity"]
    n = len(planets)
    if n == 0 or n > AZ.MAX_P:
        return []
    logits, size, _ = _forward(planets, fleets, me, state.get("step", 0))
    moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        row = logits[i]
        if sample and rng is not None:
            pr = np.exp((row - row.max()) / max(temp, 1e-3)); pr /= pr.sum()
            j = rng.choices(range(len(row)), weights=pr)[0]
        else:
            j = int(row.argmax())
        if j >= AZ.MAX_P or j >= n:
            continue
        tgt = planets[j]; ships = min(int(p[5]), max(2, int(round(float(size[i]) * p[5]))))
        sol = solve_intercept(p[2], p[3], tgt, ships, av)
        if sol is None:
            continue
        ang = sol[0]; kind, hit, _ = first_collision(p, ang, ships, planets, av)
        if kind == "planet" and hit == tgt[0]:
            moves.append([p[0], ang, ships])
    return moves


def az_value(state, me):
    _, _, v = _forward(state["planets"], state["fleets"], me, state.get("step", 0))
    return v


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


PESS_L = float(os.environ.get("PESS_L", "0.15")); FRAG_L = float(os.environ.get("FRAG_L", "0.25"))
# robustness on the leaf (else search EXPLOITS the value's over-rating
                                 # of expansion -> spam -> regression; the proven producer-search lesson)


def _robust_leaf(st, me):
    v = az_value(st, me)
    pl = st["planets"]
    px = np.array([p[2] for p in pl]); py = np.array([p[3] for p in pl])
    pw = np.array([p[1] for p in pl]); psh = np.array([float(p[5]) for p in pl])
    en = ((pw >= 0) & (pw != me)).astype(np.float64)
    dx = px[:, None] - px[None, :]; dy = py[:, None] - py[None, :]
    Mp = np.maximum(0.0, 1.0 - np.sqrt(dx * dx + dy * dy) / 60.0); np.fill_diagonal(Mp, 0.0)
    pressure = (Mp * (psh * en)[None, :]).sum(axis=1)
    mine = (pw == me)
    sm = psh[mine].sum() + sum(f[6] for f in st["fleets"] if f[1] == me)
    frag = float(np.maximum(0.0, pressure[mine] - psh[mine]).sum()) / (sm + 1.0)
    inflight = sum(f[6] for f in st["fleets"] if f[1] == me)
    overcommit = inflight / (sm + 1.0)
    return v - PESS_L * overcommit - FRAG_L * frag


_MAXS = 498


def az_rollout(state0, t0, me, action, H, rng=None):
    """MONTE-CARLO: roll candidate to game end with both sides SAMPLED (active) -> aggression is
    CONTESTED, so over-extension that loses is punished (greedy/passive rollout-opp made aggression
    always look good). No value leaf -> no value exploitation."""
    st = copy.deepcopy(state0); end = min(_MAXS, t0 + H)
    sm = rng is not None
    for t in range(t0, end):
        acts = []
        for pid in range(2):
            if pid == me:
                acts.append(action if t == t0 else az_action(st, pid, sample=sm, rng=rng, temp=0.8))
            else:
                acts.append(_opp_action(st, pid))     # producer (league) or AZ-self
        S.step(st, acts, 2)
        if _elim(st, me):
            return -1.0
        if _elim(st, 1 - me):
            return 1.0
    # ship+planet margin MINUS a FRAGILITY penalty (undefended exposure of my planets to local enemy
    # pressure) -> search rewards DEFENSIBLE play not suicidal grabbing (fixes the 75%-eliminated over-extension)
    pls = st["planets"]
    ms = sum(p[5] for p in pls if p[1] == me) + sum(f[6] for f in st["fleets"] if f[1] == me)
    op = sum(p[5] for p in pls if p[1] >= 0 and p[1] != me) + \
         sum(f[6] for f in st["fleets"] if f[1] >= 0 and f[1] != me)
    mp = sum(1 for p in pls if p[1] == me); opp = sum(1 for p in pls if p[1] >= 0 and p[1] != me)
    margin = max(-1.0, min(1.0, ((ms + 10 * mp) - (op + 10 * opp)) / 200.0))
    px = np.array([p[2] for p in pls]); py = np.array([p[3] for p in pls])
    pw = np.array([p[1] for p in pls]); psh = np.array([float(p[5]) for p in pls])
    en = ((pw >= 0) & (pw != me)).astype(np.float64)
    dx = px[:, None] - px[None, :]; dy = py[:, None] - py[None, :]
    Mp = np.maximum(0.0, 1.0 - np.sqrt(dx * dx + dy * dy) / 60.0); np.fill_diagonal(Mp, 0.0)
    pressure = (Mp * (psh * en)[None, :]).sum(axis=1); mine = (pw == me)
    frag = float(np.maximum(0.0, pressure[mine] - psh[mine]).sum()) / (ms + 1.0)
    return margin - FRAG_L * frag


def az_search(state, me, rng):
    """AZ proposes greedy + M samples; short AZ-rollout each; return best action + its value."""
    t0 = state["step"]
    ct = float(os.environ.get("CAND_TEMP", "1.0"))          # lower temp -> candidates span moderate range
    cands = [az_action(state, me)]                          # greedy (conservative anchor)
    for _ in range(_M):
        cands.append(az_action(state, me, sample=True, rng=rng, temp=ct))
    seen = set(); uniq = []
    for a in cands:
        sig = tuple(sorted((m[0], round(float(m[1]), 2), int(m[2])) for m in a))
        if sig in seen:
            continue
        seen.add(sig); uniq.append(a)
    K = int(os.environ.get("ROLL_K", "2"))                 # avg K sampled rollouts (reduce MC noise)
    best = uniq[0]; bv = -2.0
    for a in uniq:
        v = sum(az_rollout(state, t0, me, a, _H, rng) for _ in range(K)) / K
        if v > bv:
            bv = v; best = a
    return best


def _action_to_labels(state, me, action):
    """search-best action -> Y[MAX_P] per-source target idx (or NOOP), Sz[MAX_P] (az_train format)."""
    planets = state["planets"]; av = state["angular_velocity"]
    pmap = {p[0]: p for p in planets}; idx_of = {p[0]: i for i, p in enumerate(planets)}
    chosen = {}
    for l in action:
        if pmap.get(l[0]) is None:
            continue
        kind, pid, _ = first_collision(pmap[l[0]], l[1], l[2], planets, av)
        if kind == "planet" and pid in idx_of:
            chosen[l[0]] = (idx_of[pid], min(1.0, l[2] / max(pmap[l[0]][5], 1.0)))
    Y = np.full(AZ.MAX_P, AZ.IGN, dtype=np.int64); Sz = np.zeros(AZ.MAX_P, dtype=np.float32)
    has = False
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] == me and p[5] >= 2:
            has = True
            if p[0] in chosen:
                Y[i] = chosen[p[0]][0]; Sz[i] = chosen[p[0]][1]
            else:
                Y[i] = AZ.MAX_P
    return (Y, Sz) if has else (None, None)


def _gen_one(seed):
    import contextlib, io
    global _CUR_OPP
    _CUR_OPP = _OPP_POOL[seed % len(_OPP_POOL)] if _OPP_POOL else None   # rotate opponent per game
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    rng = random.Random(seed * 6151 + 3)
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    # league: AZ dies fast vs producer -> sample the OPENING densely (where expansion is decided & AZ alive)
    targets = (sorted(rng.sample(range(4, 110), 10)) if _CUR_OPP is not None
               else sorted(rng.sample(range(8, 220), 5)))
    samples = []                                            # (P,M,G,Y,Sz,seat)
    seats = [0] if _CUR_OPP is not None else [0, 1]            # league: AZ=seat0 vs producer=seat1, label AZ only
    ti = 0
    for t in range(0, 240):
        if ti < len(targets) and t == targets[ti]:
            ti += 1
            for me in seats:
                if _elim(state, me) or _elim(state, 1 - me):
                    continue
                best = az_search(state, me, rng)           # rolls out vs _opp_action (producer if league)
                Y, Sz = _action_to_labels(state, me, best)
                if Y is None:
                    continue
                P, Mk = AZ._planet_feats(state["planets"], me)
                G = AZ._glob_feats(state["planets"], state["fleets"], me, t)
                samples.append([P, Mk, G, Y, Sz, me])
        # advance: AZ (seat 0) sampled for diversity; opponent = producer (league) or AZ-self
        if _CUR_OPP is not None:
            acts = [az_action(state, 0, sample=(rng.random() < 0.5), rng=rng, temp=1.1), _opp_action(state, 1)]
        else:
            acts = [az_action(state, p, sample=(rng.random() < 0.5), rng=rng, temp=1.1) for p in range(2)]
        S.step(state, acts, 2)
        if _elim(state, 0) or _elim(state, 1):
            break
    # outcome from final state (ship+planet margin proxy if not eliminated)
    def margin(me):
        ms = sum(p[5] for p in state["planets"] if p[1] == me) + sum(f[6] for f in state["fleets"] if f[1] == me)
        op = sum(p[5] for p in state["planets"] if p[1] != me and p[1] >= 0) + \
             sum(f[6] for f in state["fleets"] if f[1] != me and f[1] >= 0)
        mp = sum(1 for p in state["planets"] if p[1] == me); opp = sum(1 for p in state["planets"] if p[1] >= 0 and p[1] != me)
        return (ms + 8 * mp) - (op + 8 * opp)
    if not samples:
        return None
    out = []
    for (P, Mk, G, Y, Sz, me) in samples:
        if _elim(state, me):
            w = 0.0
        elif _elim(state, 1 - me):
            w = 1.0
        else:
            w = 1.0 if margin(me) > 0 else (0.5 if margin(me) == 0 else 0.0)
        out.append((P, Mk, G, Y, Sz, np.float32(w)))
    return out


def main():
    net_pt = sys.argv[2]; out = sys.argv[3]
    n_games = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
    M = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    H = int(sys.argv[6]) if len(sys.argv) > 6 else 12
    jobs = int(sys.argv[7]) if len(sys.argv) > 7 else 40
    seed0 = int(sys.argv[8]) if len(sys.argv) > 8 else 30000
    from multiprocessing import Pool
    import time
    seeds = list(range(seed0, seed0 + n_games))
    print(f"selfplay: {len(seeds)} games, net={net_pt}, M={M}, H={H}, jobs={jobs}", flush=True)
    Ps, Ms, Gs, Ys, Ss, Ws = [], [], [], [], [], []
    t0 = time.time(); ng = 0
    with Pool(jobs, initializer=_init, initargs=(net_pt, M, H)) as pool:
        for gi, res in enumerate(pool.imap_unordered(_gen_one, seeds, chunksize=2)):
            if not res:
                continue
            for (P, Mk, G, Y, Sz, w) in res:
                Ps.append(P); Ms.append(Mk); Gs.append(G); Ys.append(Y); Ss.append(Sz); Ws.append(w)
            ng += len(res)
            if (gi + 1) % 100 == 0:
                print(f"  {gi+1}/{len(seeds)} games, {ng} states, {time.time()-t0:.0f}s", flush=True)
    GID = np.arange(len(Ys), dtype=np.int32) // 8         # pseudo-game-ids for val split
    np.savez_compressed(out + ".npz", P=np.asarray(Ps, np.float32), M=np.asarray(Ms, np.float32),
                        G=np.asarray(Gs, np.float32), Y=np.asarray(Ys, np.int64),
                        S=np.asarray(Ss, np.float32), W=np.asarray(Ws, np.float32), GID=GID)
    Y = np.asarray(Ys); nl = int(((Y >= 0) & (Y < AZ.MAX_P)).sum()); ns = int((Y != AZ.IGN).sum())
    print(f"DONE: states={len(Ys)} launches {nl}/{ns} ({nl/max(1,ns):.1%}) wall={time.time()-t0:.0f}s -> {out}.npz", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        main()
