"""AlphaZero-style BOARD-AWARE policy+value for Orbit Wars (the strong ACTOR, replaces producer base).

Old policy = per-source-independent MLP w/ only aggregate globals -> can't capture board coordination
-> greedy=always-HOLD, ExIt distillation plateaus 0.34. THIS net = self-attention over PLANET TOKENS
-> each source's decision is contextualized by the whole board -> can express coordinated sparse strikes.

Policy = pointer-style: per source planet, a distribution over TARGET planets + NOOP, plus a size head.
Value = P(win) from pooled board. Gen-0 = imitation on >=1500 replays; then self-play expert-iteration.

  python az_train.py featurize <replay_dir> <out_prefix> [--jobs 32]
  python az_train.py train <npz_prefix> <model.pt> [--epochs 40]
"""
import json, os, sys, math, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from orbital import first_collision

MAX_P = 32          # max planet tokens (pad/truncate)
PF = 10             # per-planet features
GF = 8              # global features
IGN = -100          # ignore label (planet i is not a valid source)


def _planet_feats(planets, me):
    """[MAX_P, PF] planet tokens + valid mask [MAX_P]."""
    P = np.zeros((MAX_P, PF), dtype=np.float32); M = np.zeros(MAX_P, dtype=np.float32)
    for i, p in enumerate(planets[:MAX_P]):
        own = p[1]; ships = float(p[5]); prod = float(p[6]) if len(p) > 6 else 1.0
        dsun = math.hypot(p[2] - 50.0, p[3] - 50.0)
        P[i] = [p[2] / 100.0, p[3] / 100.0, 1.0 if own == me else 0.0,
                1.0 if (own >= 0 and own != me) else 0.0, 1.0 if own == -1 else 0.0,
                ships / 100.0, math.log1p(ships) / 8.0, prod / 5.0, dsun / 50.0,
                1.0 if (own == me and ships >= 2) else 0.0]
        M[i] = 1.0
    return P, M


def _glob_feats(planets, fleets, me, step):
    mine = [p for p in planets if p[1] == me]; opps = [p for p in planets if p[1] >= 0 and p[1] != me]
    myfl = sum(f[6] for f in fleets if f[1] == me); opfl = sum(f[6] for f in fleets if f[1] >= 0 and f[1] != me)
    ms = sum(p[5] for p in mine) + myfl; os_ = sum(p[5] for p in opps) + opfl
    return np.array([step / 500.0, len(mine) / 10.0, len(opps) / 10.0, ms / 1000.0, os_ / 1000.0,
                     ms / max(os_, 1.0) / 3.0, myfl / max(ms, 1.0), opfl / max(os_, 1.0)], dtype=np.float32)


def _featurize_game(args):
    fp, gi = args
    try:
        rep = json.load(open(fp))
    except Exception:
        return None
    steps = rep["steps"]
    if not steps or len(steps[0]) != 2:
        return None
    rewards = [s.get("reward") for s in steps[-1]]
    av = steps[0][0]["observation"].get("angular_velocity", 0.05)
    out = []
    for seat in range(2):                                  # both seats as separate samples
        r_me = rewards[seat] if rewards[seat] is not None else 0
        r_op = rewards[1 - seat] if rewards[1 - seat] is not None else 0
        win = 1.0 if r_me > r_op else (0.5 if r_me == r_op else 0.0)
        for t in range(len(steps) - 1):
            board = steps[t][0]["observation"]
            planets = board.get("planets", []); fleets = board.get("fleets", [])
            if not planets or len(planets) > MAX_P:
                continue
            pmap = {p[0]: p for p in planets}
            idx_of = {p[0]: i for i, p in enumerate(planets)}
            acts = steps[t + 1][seat].get("action") or []
            chosen = {}
            for l in acts:
                if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None:
                    continue
                kind, pid, eta = first_collision(pmap[l[0]], l[1], l[2], planets, av)
                if kind == "planet" and pid in idx_of:
                    chosen[l[0]] = (idx_of[pid], min(1.0, l[2] / max(pmap[l[0]][5], 1.0)))
            P, Mask = _planet_feats(planets, seat)
            gf = _glob_feats(planets, fleets, seat, t)
            Y = np.full(MAX_P, IGN, dtype=np.int64); Sz = np.zeros(MAX_P, dtype=np.float32)
            has_src = False
            for i, p in enumerate(planets[:MAX_P]):
                if p[1] == seat and p[5] >= 2:               # valid source
                    has_src = True
                    if p[0] in chosen:
                        Y[i] = chosen[p[0]][0]; Sz[i] = chosen[p[0]][1]
                    else:
                        Y[i] = MAX_P                         # NOOP
            if has_src:
                out.append((P, Mask, gf, Y, Sz, np.float32(win), gi))
    return out


def featurize(replay_dir, out_prefix, jobs=32):
    from multiprocessing import Pool
    metap = os.path.join(replay_dir, "meta.json")
    if os.path.exists(metap):
        meta = json.load(open(metap)); files = [os.path.join(replay_dir, f"{m['id']}.json") for m in meta]
    else:
        files = sorted(glob.glob(os.path.join(replay_dir, "*.json")))
        files = [f for f in files if not f.endswith("meta.json")]
    files = [f for f in files if os.path.exists(f)]
    print(f"featurize: {len(files)} replays, jobs={jobs}", flush=True)
    Ps, Ms, Gs, Ys, Ss, Ws, GIDs = [], [], [], [], [], [], []
    args = [(f, gi) for gi, f in enumerate(files)]
    with Pool(jobs) as pool:
        for res in pool.imap_unordered(_featurize_game, args, chunksize=4):
            if not res:
                continue
            for (P, Mask, gf, Y, Sz, win, gi) in res:
                Ps.append(P); Ms.append(Mask); Gs.append(gf); Ys.append(Y); Ss.append(Sz)
                Ws.append(win); GIDs.append(gi)
    P = np.asarray(Ps, np.float32); M = np.asarray(Ms, np.float32); G = np.asarray(Gs, np.float32)
    Y = np.asarray(Ys, np.int64); S = np.asarray(Ss, np.float32); W = np.asarray(Ws, np.float32)
    GID = np.asarray(GIDs, np.int32)
    np.savez_compressed(out_prefix + ".npz", P=P, M=M, G=G, Y=Y, S=S, W=W, GID=GID)
    nl = int(((Y >= 0) & (Y < MAX_P)).sum()); nsrc = int((Y != IGN).sum())
    print(f"states={len(Y)} sources={nsrc} launches={nl} ({nl/max(1,nsrc):.1%}) -> {out_prefix}.npz", flush=True)


# ---------------- model ----------------
def make_net(torch, nn, d_model=64, nhead=4, layers=2):
    class AZNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(PF + GF, d_model)
            enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2 * d_model,
                                             batch_first=True, dropout=0.0)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.wq = nn.Linear(d_model, d_model); self.wk = nn.Linear(d_model, d_model)
            self.noop = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.size = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.val = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.scale = d_model ** -0.5

        def forward(self, P, M, G):
            B, N, _ = P.shape
            x = torch.cat([P, G.unsqueeze(1).expand(B, N, G.shape[-1])], -1)
            h = self.embed(x)
            pad = (M == 0)                                          # [B,N] True=pad
            h = self.enc(h, src_key_padding_mask=pad)              # [B,N,D]
            q = self.wq(h); k = self.wk(h)
            tgt = torch.einsum("bid,bjd->bij", q, k) * self.scale   # [B,N,N] source i -> target j
            eye = torch.eye(N, device=P.device, dtype=torch.bool).unsqueeze(0)
            badj = pad.unsqueeze(1) | eye                           # mask pad targets + self
            tgt = tgt.masked_fill(badj, -1e9)
            noop = self.noop(h)                                     # [B,N,1]
            logits = torch.cat([tgt, noop], -1)                    # [B,N,N+1]
            size = torch.sigmoid(self.size(h)).squeeze(-1)         # [B,N]
            hm = (h * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
            value = torch.sigmoid(self.val(hm)).squeeze(-1)        # [B]
            return logits, size, value
    return AZNet()


def train(prefix, out, epochs=40, bs=256, lr=3e-4, warm=None, anchor=None):
    import torch, torch.nn as nn
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    d = np.load(prefix + ".npz")
    P, M, G, Y, S, W, GID = d["P"], d["M"], d["G"], d["Y"], d["S"], d["W"], d["GID"]
    if anchor:                                          # mix an imitation-data subsample (anti-forgetting)
        da = np.load(anchor + ".npz"); na = len(da["Y"])
        keep = np.random.RandomState(1).choice(na, min(na, 2 * len(Y)), replace=False)
        gmax = int(GID.max()) + 1000
        P = np.concatenate([P, da["P"][keep]]); M = np.concatenate([M, da["M"][keep]])
        G = np.concatenate([G, da["G"][keep]]); Y = np.concatenate([Y, da["Y"][keep]])
        S = np.concatenate([S, da["S"][keep]]); W = np.concatenate([W, da["W"][keep]])
        GID = np.concatenate([GID, da["GID"][keep].astype(np.int32) + gmax])
    games = np.unique(GID); rng = np.random.RandomState(0); rng.shuffle(games)
    va_g = set(games[: max(1, len(games) // 10)].tolist())
    va = np.isin(GID, list(va_g)); tr = ~va
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = make_net(torch, nn).to(dev)
    if warm:
        net.load_state_dict(torch.load(warm, map_location=dev, weights_only=False)["state"])
        print(f"warm-started from {warm}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    nlaunch = ((Y >= 0) & (Y < MAX_P)).sum(); nsrc = (Y != IGN).sum()
    w_pos = float((nsrc - nlaunch) / max(1, nlaunch))               # upweight launches
    tP, tM, tG, tY, tS, tW = (torch.tensor(P[tr]), torch.tensor(M[tr]), torch.tensor(G[tr]),
                              torch.tensor(Y[tr]), torch.tensor(S[tr]), torch.tensor(W[tr]))
    vP, vM, vG, vY = torch.tensor(P[va]), torch.tensor(M[va]), torch.tensor(G[va]), torch.tensor(Y[va])
    print(f"train={tr.sum()} val={va.sum()} launch_w={w_pos:.1f} dev={dev}", flush=True)
    best = (0.0, None)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tY))
        for i in range(0, len(tY), bs):
            b = perm[i:i + bs]
            P_, M_, G_, Y_, S_, W_ = (tP[b].to(dev), tM[b].to(dev), tG[b].to(dev),
                                      tY[b].to(dev), tS[b].to(dev), tW[b].to(dev))
            logits, size, value = net(P_, M_, G_)
            B, N, C = logits.shape
            fl = logits.reshape(B * N, C); yl = Y_.reshape(B * N)
            valid = yl != IGN
            w = torch.where((yl >= 0) & (yl < MAX_P), torch.full_like(yl, w_pos, dtype=torch.float32),
                            torch.ones_like(yl, dtype=torch.float32))
            ce = nn.functional.cross_entropy(fl[valid], yl[valid].clamp(min=0), reduction="none")
            ploss = (ce * w[valid]).mean()
            lmask = (yl >= 0) & (yl < MAX_P)
            sloss = nn.functional.mse_loss(size.reshape(-1)[lmask], S_.reshape(-1)[lmask]) if lmask.any() else 0.0
            vloss = nn.functional.binary_cross_entropy(value, W_)
            loss = ploss + 0.3 * sloss + 0.5 * vloss
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); cl = nl = cn = nn_ = 0; vcorrect = vtot = 0
        with torch.no_grad():
            for i in range(0, len(vY), bs):
                logits, _, value = net(vP[i:i+bs].to(dev), vM[i:i+bs].to(dev), vG[i:i+bs].to(dev))
                pred = logits.argmax(-1).cpu(); y = vY[i:i+bs]
                src = y != IGN; lm = src & (y < MAX_P); nm = src & (y == MAX_P)
                cl += int((pred[lm] == y[lm]).sum()); nl += int(lm.sum())
                cn += int((pred[nm] == MAX_P).sum()); nn_ += int(nm.sum())
        acc_l = cl / max(1, nl); acc_n = cn / max(1, nn_); bal = 0.5 * (acc_l + acc_n)
        print(f"ep{ep}: launch-acc={acc_l:.3f} noop-acc={acc_n:.3f} bal={bal:.3f}", flush=True)
        if bal > best[0]:
            best = (bal, {k: v.cpu().clone() for k, v in net.state_dict().items()})
    torch.save({"bal": best[0], "state": best[1], "cfg": {"d_model": 64, "nhead": 4, "layers": 2}}, out)
    print("saved", out, "best bal", round(best[0], 4), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "featurize":
        jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 32
        featurize(sys.argv[2], sys.argv[3], jobs)
    elif cmd == "train":
        eps = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 40
        warm = sys.argv[sys.argv.index("--warm") + 1] if "--warm" in sys.argv else None
        anchor = sys.argv[sys.argv.index("--anchor") + 1] if "--anchor" in sys.argv else None
        lr = float(sys.argv[sys.argv.index("--lr") + 1]) if "--lr" in sys.argv else 3e-4
        train(sys.argv[2], sys.argv[3], epochs=eps, lr=lr, warm=warm, anchor=anchor)
