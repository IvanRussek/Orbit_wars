"""RESIDUAL-over-Producer actor (the main RL bet, 2026-06-15).

Why (measured): every learned actor that tries to REPLACE producer loses ~0/40 -- (a) self-play is
orthogonal to beating producer, (b) BC/DAgger hit a 76.5% ACTION-INTERFACE ceiling (our per-source
target repr can only express 76.5% of producer's launches) so cloning producer is unreachable.

Residual sidesteps BOTH: producer plays its RAW action by default (full fidelity, parity by
construction); a small net picks only a MACRO OVERRIDE per turn from a tiny expressible set. The
EXPERT that labels the right macro is G2's rollout search (which already beats producer 0.667). So we
DISTILL G2's macro-selection into a cheap greedy net.

Macros (applied via producer's own machinery -> no interface loss):
  BASE (producer plan as-is), HOLD, STRIKE1/2/3 (1-3 biggest planets full-drain at richest enemy-prod),
  ESTREAM (2 nearest sources stream at richest enemy-prod), ENEMYPROD (re-aim producer plan to enemy-prod).

  python az_residual.py gen   <out_prefix> [n_games=400] [jobs=72] [seed0=970000] [H=18]
  python az_residual.py train <npz_prefix> <model.pt> [--epochs 40]
  python az_residual.py gate  <model.pt> [n=40] [jobs=40]      # residual(net) vs producer, real engine
"""
import os, sys, math, copy, json, time, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PROD = os.path.join(HERE, "submissions", "producer_v2s"); sys.path.insert(0, PROD)
import sim as S
import orbital as OB
import az_train as AZ                       # reuse _planet_feats/_glob_feats featurizer

MACROS = ["base", "hold", "strike1", "strike2", "strike3", "estream", "enemyprod"]  # weakcap/allin (H3) regressed; reverted
NMACRO = len(MACROS)
MAXS = 498
_PM = None; _VAL = None; _NET = None; _TORCH = None; _OPP_NET = None


def _load_pm():
    global _PM
    if _PM is None:
        for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[_v] = "1"
        try:
            import torch; torch.set_num_threads(1)   # CRITICAL: else each worker spawns ~80 torch threads -> load explosion
        except Exception:
            pass
        import importlib.util
        sp = importlib.util.spec_from_file_location("prod_main", os.path.join(PROD, "main.py"))
        m = importlib.util.module_from_spec(sp); sys.modules["prod_main"] = m; sp.loader.exec_module(m)
        # SELF-PLAY ABOVE: optional residual opponent for the rollout (score macros vs a STRONGER bot)
        global _OPP_NET, _TORCH
        opp_pt = os.environ.get("ROLLOUT_OPP", "")
        if opp_pt:
            import torch as _t, torch.nn as _nn
            _TORCH = _t; _t.set_grad_enabled(False)
            d = _t.load(opp_pt, map_location="cpu", weights_only=False)
            _OPP_NET = make_macro_net(_t, _nn); _OPP_NET.load_state_dict(d["state"]); _OPP_NET.eval()
        _PM = m
    return _PM


def _val():
    global _VAL
    if _VAL is None:
        vd = json.load(open(os.path.join(HERE, "value_mlp_v3.json")))
        _VAL = {k: np.asarray(v, dtype=np.float64) for k, v in vd.items()}
    return _VAL


def value_of(state, me, players=2):
    row = {"t": state["step"], "planets": state["planets"], "fleets": [[f[1], f[6]] for f in state["fleets"]]}
    P = row["planets"]; t = row["t"]
    mine = [p for p in P if p[1] == me]; opps = [p for p in P if p[1] >= 0 and p[1] != me]
    neut = [p for p in P if p[1] == -1]
    myfl = sum(f[1] for f in row["fleets"] if f[0] == me); oppfl = sum(f[1] for f in row["fleets"] if f[0] >= 0 and f[0] != me)
    if not mine and not myfl:
        return 0.0
    from az_residual import _row_features  # self
    f = _row_features(row, me, players)
    V = _val(); x = (np.asarray(f, dtype=np.float64) - V["mu"]) / V["sd"]
    h = np.maximum(0.0, V["w0"] @ x + V["b0"]); h = np.maximum(0.0, V["w2"] @ h + V["b2"])
    o = float((V["w4"] @ h + V["b4"]).reshape(-1)[0]); return 1.0 / (1.0 + math.exp(-o))


def _fleet_speed(s): return 1.0 + min(5.0, math.log2(max(s, 1.0)))


def _row_features(row, me, players):
    t = row["t"]; P = row["planets"]
    mine = [p for p in P if p[1] == me]; opps = [p for p in P if p[1] >= 0 and p[1] != me]; neut = [p for p in P if p[1] == -1]
    myfl = sum(f[1] for f in row["fleets"] if f[0] == me); oppfl = sum(f[1] for f in row["fleets"] if f[0] >= 0 and f[0] != me)
    ms = sum(p[5] for p in mine) + myfl; os_ = sum(p[5] for p in opps) + oppfl
    mp = sum((p[6] if len(p) > 6 else 1.0) for p in mine); op = sum((p[6] if len(p) > 6 else 1.0) for p in opps)
    def cen(pl): return (50.0, 50.0) if not pl else (sum(p[2] for p in pl) / len(pl), sum(p[3] for p in pl) / len(pl))
    mc, oc = cen(mine), cen(opps)
    def disp(pl, c): return 0.0 if not pl else sum(math.hypot(p[2] - c[0], p[3] - c[1]) for p in pl) / len(pl)
    base = [t / 500.0, 1.0 if players == 4 else 0.0, len(mine), ms, mp, max([p[5] for p in mine], default=0.0), myfl,
            len(opps), os_, op, max([p[5] for p in opps], default=0.0), oppfl,
            len(neut), sum(p[5] for p in neut), sum((p[6] if len(p) > 6 else 1.0) for p in neut),
            ms / max(os_, 1.0), mp / max(op, 1.0), len(mine) / max(len(opps), 1), myfl / max(ms, 1.0),
            math.hypot(mc[0] - 50, mc[1] - 50), math.hypot(oc[0] - 50, oc[1] - 50),
            math.hypot(mc[0] - oc[0], mc[1] - oc[1]), disp(mine, mc), disp(opps, oc)]
    def front(pl, ec):
        if not pl: return 70.0
        w = [(p[6] if len(p) > 6 else 1.0) for p in pl]; tot = sum(w) or 1.0
        return sum(wi * math.hypot(p[2] - ec[0], p[3] - ec[1]) for wi, p in zip(w, pl)) / tot
    def top3(pl): g = sorted((p[5] for p in pl), reverse=True); return (g + [0.0, 0.0, 0.0])[:3]
    def ready(pl, en):
        if not pl or not en: return 0.0
        tot = 0.0
        for p in pl:
            s = p[5]
            if s <= 0: continue
            d = min(math.hypot(p[2] - e[2], p[3] - e[3]) for e in en)
            if d / _fleet_speed(s) <= 5.0: tot += s
        return tot
    def cont(pl, oc_, ec): return sum(1 for p in pl if math.hypot(p[2] - ec[0], p[3] - ec[1]) < math.hypot(p[2] - oc_[0], p[3] - oc_[1]))
    _, mg2, mg3 = top3(mine); _, og2, og3 = top3(opps)
    extra = [front(mine, oc), front(opps, mc), mg2, mg3, og2, og3, ready(mine, opps), ready(opps, mine),
             cont(mine, mc, oc), cont(opps, oc, mc), myfl / max(os_, 1.0), oppfl / max(ms, 1.0)]
    return base + extra


# ---- macro -> plan (reuse producer base; macros applied via producer machinery, full fidelity) ----
def _reaim(src_p, ships, tgt_p, av, planets):
    return OB.robust_aim(src_p, tgt_p, ships, planets, av)   # 99.9% land-rate (was 76.5% w/ solve_intercept)


def _make_plan(key, base_moves, state):
    planets = state["planets"]; av = state["angular_velocity"]; me = state.get("_me", 0)
    pmap = {p[0]: p for p in planets}
    if key == "base": return [list(m) for m in base_moves]
    if key == "hold": return []
    if key in ("strike1", "strike2", "strike3", "estream"):
        enemy = [p for p in planets if p[1] >= 0 and p[1] != me and p[5] >= 0]
        pool = enemy if enemy else [p for p in planets if p[1] != me]
        mine = [p for p in planets if p[1] == me and p[5] > 1]
        if not pool or not mine: return [list(m) for m in base_moves]
        tgt = sorted(pool, key=lambda p: -p[6])[0]
        if key == "estream":
            srcs = sorted(mine, key=lambda p: math.hypot(p[2] - tgt[2], p[3] - tgt[3]))[:2]; frac = 0.85
        else:
            srcs = sorted(mine, key=lambda p: -p[5])[:{"strike1": 1, "strike2": 2, "strike3": 3}[key]]; frac = 1.0
        out = []
        for src in srcs:
            if src[0] == tgt[0]: continue
            ships = int(src[5] * frac)
            if ships <= 0: continue
            na = _reaim(src, ships, tgt, av, planets)
            if na is not None: out.append([src[0], na, ships])
        return out if out else [list(m) for m in base_moves]
    if key == "enemyprod":
        cand = sorted([p for p in planets if p[1] != me], key=lambda p: (p[1] == -1, -p[6], p[5]))
        if not cand: return [list(m) for m in base_moves]
        order = sorted(range(len(base_moves)), key=lambda i: -base_moves[i][2]); out = [list(m) for m in base_moves]
        for rank, i in enumerate(order):
            src_id, _, ships = base_moves[i]; src_p = pmap.get(src_id)
            if src_p is None: continue
            tgt = cand[rank % len(cand)]
            if tgt[0] == src_id: continue
            na = _reaim(src_p, ships, tgt, av, planets)
            if na is not None: out[i][1] = na
        return out
    if key == "weakcap":   # capture the CHEAPEST reachable non-own target (cheap expansion/snipe)
        cand = sorted([p for p in planets if p[1] != me], key=lambda p: p[5])
        mine = sorted([p for p in planets if p[1] == me and p[5] > 1], key=lambda p: -p[5])
        if not cand or not mine: return [list(m) for m in base_moves]
        out = []
        for tgt in cand[:2]:
            best = None
            for src in mine:
                if src[0] == tgt[0]: continue
                need = int(tgt[5]) + 2
                if src[5] < need: continue
                na = _reaim(src, need, tgt, av, planets)
                if na is not None: best = [src[0], na, need]; break
            if best: out.append(best)
        return out if out else [list(m) for m in base_moves]
    if key == "allin":     # ALL sources full-drain at richest enemy-prod (max concentration / Isaiah-like)
        enemy = [p for p in planets if p[1] >= 0 and p[1] != me]
        pool = enemy if enemy else [p for p in planets if p[1] != me]
        mine = [p for p in planets if p[1] == me and p[5] > 1]
        if not pool or not mine: return [list(m) for m in base_moves]
        tgt = sorted(pool, key=lambda p: -p[6])[0]
        out = []
        for src in mine:
            if src[0] == tgt[0]: continue
            na = _reaim(src, int(src[5]), tgt, av, planets)
            if na is not None: out.append([src[0], na, int(src[5])])
        return out if out else [list(m) for m in base_moves]
    return [list(m) for m in base_moves]


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state.get("initial_planets", [])], "comets": state.get("comets", []),
            "comet_planet_ids": list(state.get("comet_planet_ids", [])), "angular_velocity": state["angular_velocity"],
            "next_fleet_id": state.get("next_fleet_id", 0), "step": state.get("step", 0), "player": pid,
            "episode_steps": MAXS, "remainingOverageTime": 2.0}


def _producer_moves(state, pid, mem):
    pm = _load_pm(); o = _obs(state, pid); ot = pm.single_obs_to_tensor(o, player_id=pid)
    row = pm.run_turn(ot, config=pm.ProducerLiteConfig(), player_count=2, memory=mem)
    return pm.sparse_action_row_to_moves(row, o, player_id=pid)


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _residual_opp_moves(state, pid, mem):
    """opponent plays the RESIDUAL (producer base + macro override from _OPP_NET) -- self-play above."""
    base = _producer_moves(state, pid, mem)
    if _OPP_NET is None or not state["planets"] or len(state["planets"]) > AZ.MAX_P:
        return base
    st = dict(state); st["_me"] = pid
    P, Mk = AZ._planet_feats(state["planets"], pid); G = AZ._glob_feats(state["planets"], state["fleets"], pid, state.get("step", 0))
    a = _OPP_NET(_TORCH.tensor(P).unsqueeze(0), _TORCH.tensor(Mk).unsqueeze(0), _TORCH.tensor(G).unsqueeze(0))[0][0].numpy()
    i = int(a[1:].argmax()) + 1
    return _make_plan(MACROS[i], base, st) if a[i] > 0.10 else base


def _rollout(state0, t0, me, plan_action, players, H):
    pm = _load_pm(); state = copy.deepcopy(state0); mems = [pm.ProducerLiteMemory() for _ in range(players)]
    end = min(MAXS, t0 + H)
    opp_fn = _residual_opp_moves if _OPP_NET is not None else _producer_moves   # self-play-above vs producer
    for t in range(t0, end):
        acts = [plan_action if (pid == me and t == t0)
                else (_producer_moves(state, pid, mems[pid]) if pid == me else opp_fn(state, pid, mems[pid]))
                for pid in range(players)]
        S.step(state, acts, players)
        if _elim(state, me): return -1.0
        if all(_elim(state, p) for p in range(players) if p != me): return 1.0
    return value_of(state, me, players)


# ---------------- data-gen: score every macro per state via rollout vs producer ----------------
def _gen(args):
    seed, H = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    _load_pm(); rng = random.Random(seed * 3301 + 7)
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    mems = [_PM.ProducerLiteMemory() for _ in range(2)]
    samples = []
    STRIDE = int(os.environ.get("LABEL_STRIDE", "8"))     # label every Nth turn (lean data-gen for fast iteration)
    for t in range(0, 240):
        if _elim(state, 0) or _elim(state, 1): break
        # label seat 0 at sampled contested turns; producer drives both sides between labels
        if state["planets"] and len(state["planets"]) <= AZ.MAX_P and (t >= 3 and t % STRIDE == 0):
            st = dict(state); st["_me"] = 0
            base = _producer_moves(state, 0, _PM.ProducerLiteMemory())
            if base:
                vals = []
                for key in MACROS:
                    plan = _make_plan(key, base, st)
                    vals.append(_rollout(state, t, 0, plan, 2, H))
                P, M = AZ._planet_feats(state["planets"], 0); G = AZ._glob_feats(state["planets"], state["fleets"], 0, t)
                samples.append((P, M, G, np.asarray(vals, np.float32)))
        acts = [_producer_moves(state, pid, mems[pid]) for pid in range(2)]
        S.step(state, acts, 2)
    return samples


def gen():
    out = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 72; seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 970000
    H = int(sys.argv[6]) if len(sys.argv) > 6 else 18
    from multiprocessing import Pool
    seeds = [(seed0 + i, H) for i in range(n)]
    Ps, Ms, Gs, Vs = [], [], [], []; t0 = time.time()
    with Pool(jobs, initializer=_load_pm) as pool:
        for gi, res in enumerate(pool.imap_unordered(_gen, seeds, chunksize=1)):
            if not res: continue
            for (P, M, G, v) in res:
                Ps.append(P); Ms.append(M); Gs.append(G); Vs.append(v)
            if (gi + 1) % 50 == 0:
                print(f"  {gi+1}/{n} games, {len(Vs)} labeled states, {time.time()-t0:.0f}s", flush=True)
    V = np.asarray(Vs, np.float32)
    np.savez_compressed(out + ".npz", P=np.asarray(Ps, np.float32), M=np.asarray(Ms, np.float32),
                        G=np.asarray(Gs, np.float32), V=V)
    best = V.argmax(1); from collections import Counter
    print(f"DONE {len(Vs)} states, {time.time()-t0:.0f}s. best-macro dist:",
          {MACROS[k]: int(c) for k, c in Counter(best.tolist()).items()}, flush=True)
    print(f"  base-is-best: {(best==0).mean():.1%}  mean adv(best-base): {(V.max(1)-V[:,0]).mean():.3f}", flush=True)


# ---------------- macro net ----------------
def make_macro_net(torch, nn, d=64):
    class MacroNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Linear(AZ.PF + AZ.GF, d)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, batch_first=True, dropout=0.0), 2)
            self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, NMACRO))
            self.val = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        def forward(self, P, M, G):
            B, N, _ = P.shape
            x = torch.cat([P, G.unsqueeze(1).expand(B, N, G.shape[-1])], -1)
            h = self.enc(self.emb(x), src_key_padding_mask=(M == 0))
            hm = (h * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
            return self.head(hm), torch.sigmoid(self.val(hm)).squeeze(-1)
    return MacroNet()


def train():
    import torch, torch.nn as nn
    prefix = sys.argv[2]; out = sys.argv[3]
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 40
    d = np.load(prefix + ".npz"); P, M, G, V = d["P"], d["M"], d["G"], d["V"]
    n = len(V); dev = "cuda" if torch.cuda.is_available() else "cpu"
    # advantage-weighted soft target over macros (tau), value target = best macro value
    adv = (V - V[:, :1]).astype(np.float32)   # advantage of each macro over BASE (adv[:,0]=0); REGRESS this
    vt = V[:, 0].astype(np.float32)           # value = producer-base value (parity anchor)
    idx = np.random.RandomState(0).permutation(n); va = idx[: n // 10]; tr = idx[n // 10:]
    net = make_macro_net(torch, nn).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-5)
    tP, tM, tG, tS, tV = (torch.tensor(P[tr]).to(dev), torch.tensor(M[tr]).to(dev), torch.tensor(G[tr]).to(dev),
                          torch.tensor(adv[tr]).to(dev), torch.tensor(vt[tr]).to(dev))
    vP, vM, vG = torch.tensor(P[va]).to(dev), torch.tensor(M[va]).to(dev), torch.tensor(G[va]).to(dev)
    tadv_va = torch.tensor(adv[va]).to(dev)
    print(f"train={len(tr)} val={len(va)} dev={dev} base-best={ (V.argmax(1)==0).mean():.2%}", flush=True)
    best = (0.0, None); bs = 512
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tr))
        for i in range(0, len(tr), bs):
            b = perm[i:i + bs]
            adv_pred, val = net(tP[b], tM[b], tG[b])
            ploss = nn.functional.mse_loss(adv_pred, tS[b])          # regress per-macro advantage over base
            vloss = nn.functional.mse_loss(val, tV[b])
            loss = ploss + 0.5 * vloss
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            adv_pred, _ = net(vP, vM, vG)
            # deploy policy = deviate to best-predicted macro only if pred>margin, else BASE(0).
            # metric = TRUE realized advantage of that policy (>0 => net beats producer-base on val).
            pick = adv_pred[:, 1:].argmax(1) + 1
            realized = tadv_va.gather(1, pick.unsqueeze(1)).squeeze(1)
            dev_mask = adv_pred[:, 1:].max(1).values > 0.03
            gain = torch.where(dev_mask, realized, torch.zeros_like(realized)).mean().item()
            devrate = dev_mask.float().mean().item()
        print(f"ep{ep}: val realized-gain(m.03)={gain:.4f} dev-rate={devrate:.2f}", flush=True)
        if gain > best[0]: best = (gain, {k: v.cpu().clone() for k, v in net.state_dict().items()})
    torch.save({"state": best[1], "macros": MACROS, "gain": best[0]}, out)
    print("saved", out, "realized-gain", round(best[0], 4), flush=True)


# ---------------- deploy / gate ----------------
def _net_macro(state, me):
    torch = _TORCH; planets = state["planets"]
    P, Mk = AZ._planet_feats(planets, me); G = AZ._glob_feats(planets, state["fleets"], me, state.get("step", 0))
    adv_pred, _ = _NET(torch.tensor(P).unsqueeze(0), torch.tensor(Mk).unsqueeze(0), torch.tensor(G).unsqueeze(0))
    a = adv_pred[0].numpy()
    margin = float(os.environ.get("DEV_MARGIN", "0.05"))
    i = int(a[1:].argmax()) + 1                          # best non-base macro
    return MACROS[i] if a[i] > margin else "base"        # DEFAULT to producer unless confident gain


def _gate_game(args):
    model, seed, res_seat = args
    import contextlib, io, torch
    global _NET, _TORCH
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    _TORCH = torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    import torch.nn as nn
    d = torch.load(model, map_location="cpu", weights_only=False)
    _NET = make_macro_net(torch, nn); _NET.load_state_dict(d["state"]); _NET.eval()
    _load_pm()
    mems = {0: _PM.ProducerLiteMemory(), 1: _PM.ProducerLiteMemory()}
    macro_count = {}
    def res_agent(obs):
        st = S.state_from_obs(obs); st["_me"] = obs["player"]; me = obs["player"]
        base = _producer_moves_from_obs(obs, me, mems[me])
        if not st["planets"] or len(st["planets"]) > AZ.MAX_P: return base
        key = _net_macro(st, me); macro_count[key] = macro_count.get(key, 0) + 1
        return _make_plan(key, base, st)
    gate_opp = os.environ.get("GATE_OPP", "")    # path to opponent main.py; default = producer
    opp_fn = None
    if gate_opp:
        import importlib.util
        sp = importlib.util.spec_from_file_location("gopp", gate_opp)
        gm = importlib.util.module_from_spec(sp); sys.modules["gopp"] = gm; sp.loader.exec_module(gm)
        opp_fn = gm.agent
    def prod_agent(obs):
        if opp_fn is not None:
            try:
                return opp_fn(obs) or []
            except Exception:
                return []
        return _producer_moves_from_obs(obs, obs["player"], mems[obs["player"]])
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run([res_agent, prod_agent] if res_seat == 0 else [prod_agent, res_agent])
    st = env.steps[-1]; rew = [s.get("reward") for s in st]; valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[res_seat] == max(valid) and max(valid) > 0) else 0
    return {"win": win, "macros": macro_count}


def _producer_moves_from_obs(obs, me, mem):
    pm = _load_pm(); ot = pm.single_obs_to_tensor(obs, player_id=me)
    row = pm.run_turn(ot, config=pm.ProducerLiteConfig(), player_count=2, memory=mem)
    return pm.sparse_action_row_to_moves(row, obs, player_id=me)


def gate():
    model = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 40; jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(model, 7000 + i, i % 2) for i in range(n)]
    res = []
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for r in ex.map(_gate_game, tasks): res.append(r)
    w = sum(r["win"] for r in res); from collections import Counter
    mc = Counter()
    for r in res: mc.update(r["macros"])
    tot = sum(mc.values()) or 1
    print(f"\nRESIDUAL(net) vs producer_v2s: WR {w/len(res):.3f} ({w}/{len(res)})")
    print("macro usage:", {k: f"{mc[k]/tot:.1%}" for k in MACROS if k in mc})


if __name__ == "__main__":
    {"gen": gen, "train": train, "gate": gate}[sys.argv[1]]()
