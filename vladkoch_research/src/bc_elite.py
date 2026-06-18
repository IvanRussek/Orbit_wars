"""BC-of-elite: clone the high-rated ladder seats (scraped) into the scaled AZNet, with
outcome x strength weighting + no-op rebalance. Tests the capacity+elite+weighting reframe:
prior BC failed at ~0.025 vs producer with a ~30-370k param net cloning the producer / un-weighted
>=1500 seats. Here we clone the ELITE (>=min_score), weight the policy loss by (won x score), and
scale the net. The decisive read is the real-engine gate: `az_actor3.py test <model.pt>`.

  bc_elite.py build <scrape.pkl> <npz_prefix> [min_score=1450]
  bc_elite.py train <npz_prefix> <model.pt> [--dmodel 128 --layers 4 --heads 8 --epochs 30 --lr 3e-4]
"""
import os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root: az_train3/sim/orbital/az_actor3
import az_train3 as AZ
from orbital import first_collision


def _labels(planets, av, me, action):
    """Elite move -> (Y[MAX_P] target idx / NOOP, Sz[MAX_P] size frac) in az_train3 format.
    Each owned source planet (ships>=2) gets a label: the planet it launched at (via exact
    first_collision alignment) or NOOP. Non-source slots stay IGN."""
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


def _w_outcome(won):
    """Downweight cloning losing games hard (learn from games that went well)."""
    if won is None:
        return 0.5
    if won > 0:
        return 1.0
    if won < 0:
        return 0.15
    return 0.5


def _w_score(score):
    """Emphasize stronger seats."""
    return float(np.clip((float(score) - 1300.0) / 300.0, 0.1, 1.5))


_MINSCORE = 1450.0; _SUBS = None


def _init_build(min_score, subs):
    global _MINSCORE, _SUBS
    _MINSCORE = min_score; _SUBS = subs
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def _feat_one(samp):
    sc = samp.get("score", 0) or 0
    if _SUBS is not None:
        if samp.get("sub") not in _SUBS:
            return None
    elif sc < _MINSCORE:
        return None
    st = samp.get("state") or {}
    planets = [list(p) for p in st.get("planets", [])]
    if not planets or len(planets) > AZ.MAX_P or any(len(p) < 7 for p in planets):
        return None
    fleets = [list(f) for f in st.get("fleets", [])]
    me = int(st.get("player", 0)); av = st.get("av") or 0.035; step = int(st.get("step", 0))
    Y, Sz = _labels(planets, av, me, samp.get("action"))
    if Y is None:
        return None
    P, M = AZ._planet_feats(planets, fleets, me, av)
    G = AZ._glob_feats(planets, fleets, me, step)
    won = samp.get("won")
    wp = np.float32(_w_outcome(won) * _w_score(sc))
    wval = np.float32(1.0 if (won is not None and won > 0) else (0.0 if (won is not None and won < 0) else 0.5))
    return (P, M, G, Y, Sz, wval, wp, samp.get("eid", 0), me)


def build(pkl_path, prefix, min_score=1450.0, subs=None, jobs=64):
    """subs: optional set of submission ids -> single/few-teacher clone (anti-soup). If given,
    min_score is ignored and only those subs' samples are kept. Parallel featurize over `jobs`."""
    from multiprocessing import Pool
    data = pickle.load(open(pkl_path, "rb"))
    print(f"loaded {len(data)} samples, featurizing on {jobs} workers...", flush=True)
    Ps, Ms, Gs, Ys, Ss, Ws, WPs, keys = [], [], [], [], [], [], [], []
    with Pool(jobs, initializer=_init_build, initargs=(min_score, subs)) as pool:
        for r in pool.imap_unordered(_feat_one, data, chunksize=128):
            if r is None:
                continue
            P, M, G, Y, Sz, wval, wp, eid, me = r
            Ps.append(P); Ms.append(M); Gs.append(G); Ys.append(Y); Ss.append(Sz)
            Ws.append(wval); WPs.append(wp); keys.append((eid, me))
    if not Ys:
        print("no samples matched filter", flush=True); return
    gid_map = {}; GIDs = [gid_map.setdefault(k, len(gid_map)) for k in keys]
    seen = len(Ys)
    Y = np.asarray(Ys, np.int64)
    nl = int(((Y >= 0) & (Y < AZ.MAX_P)).sum()); ns = int((Y != AZ.IGN).sum())
    np.savez_compressed(prefix + ".npz",
                        P=np.asarray(Ps, np.float32), M=np.asarray(Ms, np.float32),
                        G=np.asarray(Gs, np.float32), Y=Y, S=np.asarray(Ss, np.float32),
                        W=np.asarray(Ws, np.float32), WP=np.asarray(WPs, np.float32),
                        GID=np.asarray(GIDs, np.int32))
    print(f"built {seen} states ({len(gid_map)} seat-games), launch {nl}/{ns} ({nl/max(1,ns):.1%}) "
          f"-> {prefix}.npz", flush=True)


def train(prefix, out, d_model=128, layers=4, heads=8, epochs=30, bs=512, lr=3e-4):
    import torch, torch.nn as nn
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    d = np.load(prefix + ".npz")
    P, M, G, Y, S, W, WP, GID = (d["P"], d["M"], d["G"], d["Y"], d["S"], d["W"], d["WP"], d["GID"])
    assert P.shape[-1] == AZ.PF and P.shape[1] == AZ.MAX_P, f"npz {P.shape} != PF{AZ.PF}/MAX_P{AZ.MAX_P}"
    games = np.unique(GID); rng = np.random.RandomState(0); rng.shuffle(games)
    va_g = set(games[: max(1, len(games) // 10)].tolist())
    va = np.isin(GID, list(va_g)); tr = ~va
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = AZ.make_net(torch, nn, d_model=d_model, nhead=heads, layers=layers).to(dev)
    nparams = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    nlaunch = int(((Y >= 0) & (Y < AZ.MAX_P)).sum()); nsrc = int((Y != AZ.IGN).sum())
    w_pos = float((nsrc - nlaunch) / max(1, nlaunch))
    tP, tM, tG, tY, tS, tWP, tW = (torch.tensor(P[tr]), torch.tensor(M[tr]), torch.tensor(G[tr]),
                                   torch.tensor(Y[tr]), torch.tensor(S[tr]), torch.tensor(WP[tr]),
                                   torch.tensor(W[tr]))
    vP, vM, vG, vY = torch.tensor(P[va]), torch.tensor(M[va]), torch.tensor(G[va]), torch.tensor(Y[va])
    print(f"train={int(tr.sum())} val={int(va.sum())} params={nparams/1e6:.2f}M launch_w={w_pos:.1f} "
          f"d_model={d_model} layers={layers} heads={heads} dev={dev}", flush=True)
    best = (0.0, None)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tY))
        for i in range(0, len(tY), bs):
            b = perm[i:i + bs]
            P_, M_, G_, Y_, S_, WP_, W_ = (tP[b].to(dev), tM[b].to(dev), tG[b].to(dev), tY[b].to(dev),
                                           tS[b].to(dev), tWP[b].to(dev), tW[b].to(dev))
            logits, size, value = net(P_, M_, G_)
            B, N, C = logits.shape
            fl = logits.reshape(B * N, C); yl = Y_.reshape(B * N)
            valid = yl != AZ.IGN
            launch = (yl >= 0) & (yl < AZ.MAX_P)
            w = torch.where(launch, torch.full_like(yl, w_pos, dtype=torch.float32),
                            torch.ones_like(yl, dtype=torch.float32))
            w = w * WP_.unsqueeze(1).expand(B, N).reshape(B * N)            # outcome x score policy weight
            ce = nn.functional.cross_entropy(fl[valid], yl[valid].clamp(min=0), reduction="none")
            ploss = (ce * w[valid]).mean()
            sloss = (nn.functional.mse_loss(size.reshape(-1)[launch], S_.reshape(-1)[launch])
                     if bool(launch.any()) else torch.zeros((), device=dev))
            vloss = nn.functional.binary_cross_entropy(value, W_)
            loss = ploss + 0.3 * sloss + 0.5 * vloss
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); cl = nl = cn = nn_ = 0
        with torch.no_grad():
            for i in range(0, len(vY), bs):
                logits, _, _ = net(vP[i:i + bs].to(dev), vM[i:i + bs].to(dev), vG[i:i + bs].to(dev))
                pred = logits.argmax(-1).cpu(); y = vY[i:i + bs]
                src = y != AZ.IGN; lm = src & (y < AZ.MAX_P); nm = src & (y == AZ.MAX_P)
                cl += int((pred[lm] == y[lm]).sum()); nl += int(lm.sum())
                cn += int((pred[nm] == AZ.MAX_P).sum()); nn_ += int(nm.sum())
        acc_l = cl / max(1, nl); acc_n = cn / max(1, nn_); bal = 0.5 * (acc_l + acc_n)
        print(f"ep{ep}: launch-acc={acc_l:.3f} noop-acc={acc_n:.3f} bal={bal:.3f}", flush=True)
        if bal > best[0]:
            best = (bal, {k: v.cpu().clone() for k, v in net.state_dict().items()})
    torch.save({"bal": best[0], "state": best[1],
                "cfg": {"d_model": d_model, "nhead": heads, "layers": layers}}, out)
    print("saved", out, "best bal", round(best[0], 4), flush=True)


def _flag(name, default, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


if __name__ == "__main__":
    if sys.argv[1] == "build":
        subs = None
        if "--subs" in sys.argv:
            subs = set(int(x) for x in sys.argv[sys.argv.index("--subs") + 1].split(","))
        ms = float(sys.argv[4]) if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else 1450.0
        jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 64
        build(sys.argv[2], sys.argv[3], ms, subs=subs, jobs=jobs)
    elif sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3],
              d_model=_flag("--dmodel", 128, int), layers=_flag("--layers", 4, int),
              heads=_flag("--heads", 8, int), epochs=_flag("--epochs", 30, int), lr=_flag("--lr", 3e-4, float))
