"""FLEET+CAPTURE+MOTION-aware board policy for Orbit Wars (az_train2 EYES + the two CRITICAL gaps).

az_train2 added incoming-fleet vision but BC still capped (round0 0.025 = compounding). Two bigger gaps
remained, both load-bearing for valuing a launch:
  CAPTURABILITY: the net saw raw ships/prod but NOT "how many ships to TAKE target j on arrival"
    (enemy garrison grows prod*ETA). Producer's whole logic is ships_needed. -> per-planet cap_surplus
    (best my-source ships - ships_needed) + nearest_my_eta.
  MOTION: the net saw a position SNAPSHOT, blind that planets ORBIT. -> is_orbital + tangential velocity.
Plus top-2-combat size-rank (combat resolves only top-2 owners).

Self-contained (PF=20) so v1(az_train)/v2(az_train2) pipelines are untouched.

  python az_train3.py train <npz_prefix> <model.pt> [--epochs 40]
"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from orbital import first_collision, solve_intercept, ships_needed, orbital_radius, is_orbital, CENTER

MAX_P = 40          # covers max planets (20-40); was 32 -> actor went passive on big maps (silent leak)
PF = 20             # 13 (v2) + 7 (orbital is_orbital,vx,vy + cap_surplus,nearest_eta + largest_mine,enemy)
GF = 8
IGN = -100
_FC_MAXT = 100


def _incoming(planets, fleets, me, av):
    idx_of = {p[0]: i for i, p in enumerate(planets[:MAX_P])}
    inc_mine = np.zeros(MAX_P, dtype=np.float32); inc_enemy = np.zeros(MAX_P, dtype=np.float32)
    near_eta = np.full(MAX_P, 1e9, dtype=np.float32)
    for f in fleets:
        owner = f[1]; fships = float(f[6])
        kind, pid, eta = first_collision((f[0], owner, f[2], f[3], 0.0), f[4], fships, planets, av, max_t=_FC_MAXT)
        if kind == "planet" and pid in idx_of:
            j = idx_of[pid]
            if owner == me:
                inc_mine[j] += fships
            elif owner >= 0:
                inc_enemy[j] += fships
                if eta < near_eta[j]:
                    near_eta[j] = eta
    return inc_mine, inc_enemy, near_eta


def _capture(planets, me, av):
    """Per-planet (as TARGET): best my-source capture surplus + nearest my-source ETA."""
    cap_surplus = np.zeros(MAX_P, dtype=np.float32)        # >0 I can take with surplus, <0 cannot
    near_eta = np.full(MAX_P, 1e9, dtype=np.float32)
    srcs = [p for p in planets[:MAX_P] if p[1] == me and p[5] >= 2]
    for j, tgt in enumerate(planets[:MAX_P]):
        best_s = -1e9; best_e = 1e9
        for s in srcs:
            if s[0] == tgt[0]:
                continue
            sol = solve_intercept(s[2], s[3], tgt, s[5], av, check_sun=False)
            if sol is None:
                continue
            eta = sol[1]; need = ships_needed(tgt, eta, me)
            surp = float(s[5]) - need
            if surp > best_s:
                best_s = surp
            if eta < best_e:
                best_e = eta
        if best_s > -1e9:
            cap_surplus[j] = max(-3.0, min(3.0, best_s / 100.0))
            near_eta[j] = best_e
    return cap_surplus, near_eta


def _planet_feats(planets, fleets, me, av):
    P = np.zeros((MAX_P, PF), dtype=np.float32); M = np.zeros(MAX_P, dtype=np.float32)
    inc_mine, inc_enemy, in_eta = _incoming(planets, fleets, me, av)
    cap_surplus, cap_eta = _capture(planets, me, av)
    my_ships = [p[5] for p in planets[:MAX_P] if p[1] == me]
    en_ships = [p[5] for p in planets[:MAX_P] if p[1] >= 0 and p[1] != me]
    max_mine = max(my_ships) if my_ships else -1; max_en = max(en_ships) if en_ships else -1
    for i, p in enumerate(planets[:MAX_P]):
        own = p[1]; ships = float(p[5]); prod = float(p[6]) if len(p) > 6 else 1.0
        dsun = math.hypot(p[2] - 50.0, p[3] - 50.0)
        imm = (1.0 - min(float(in_eta[i]), 50.0) / 50.0) if in_eta[i] < 1e9 else 0.0
        rot = is_orbital(p[2], p[3], p[4])
        if rot:
            r0 = orbital_radius(p[2], p[3]); ang = math.atan2(p[3] - CENTER, p[2] - CENTER)
            vx = -r0 * av * math.sin(ang) / 3.0; vy = r0 * av * math.cos(ang) / 3.0
        else:
            vx = vy = 0.0
        cap_e = (1.0 - min(float(cap_eta[i]), 50.0) / 50.0) if cap_eta[i] < 1e9 else 0.0
        P[i] = [p[2] / 100.0, p[3] / 100.0, 1.0 if own == me else 0.0,
                1.0 if (own >= 0 and own != me) else 0.0, 1.0 if own == -1 else 0.0,
                ships / 100.0, math.log1p(ships) / 8.0, prod / 5.0, dsun / 50.0,
                1.0 if (own == me and ships >= 2) else 0.0,
                inc_mine[i] / 100.0, inc_enemy[i] / 100.0, imm,           # v2 EYES
                1.0 if rot else 0.0, vx, vy,                              # MOTION
                cap_surplus[i], cap_e,                                    # CAPTURABILITY
                1.0 if (own == me and ships == max_mine) else 0.0,        # top-2 size rank
                1.0 if (own >= 0 and own != me and ships == max_en) else 0.0]
        M[i] = 1.0
    return P, M


def _glob_feats(planets, fleets, me, step):
    mine = [p for p in planets if p[1] == me]; opps = [p for p in planets if p[1] >= 0 and p[1] != me]
    myfl = sum(f[6] for f in fleets if f[1] == me); opfl = sum(f[6] for f in fleets if f[1] >= 0 and f[1] != me)
    ms = sum(p[5] for p in mine) + myfl; os_ = sum(p[5] for p in opps) + opfl
    return np.array([step / 500.0, len(mine) / 10.0, len(opps) / 10.0, ms / 1000.0, os_ / 1000.0,
                     ms / max(os_, 1.0) / 3.0, myfl / max(ms, 1.0), opfl / max(os_, 1.0)], dtype=np.float32)


def _make_net_pp(torch, nn, d_model, nhead, layers, dropout, ff_mult):
    """PairPose AZNet: pair-wise relative positional encoding (the #12-validated lever).

    Planets carry NO learned order (entity tokens) and the base net feeds only absolute
    x,y, so it must re-derive every geometric relation from scratch. PairPose injects the
    relative geometry (dx, dy, dist, sin/cos bearing) of every (i,j) pair as an additive,
    per-head ATTENTION BIAS applied at every encoder layer (via the float `mask` arg) and
    again on the source->target pointer. This grounds attention in the board geometry —
    exactly the rope/pope-style relative encoding the #12 competitor confirmed works.
    Forward signature identical to base AZNet so actor/trainer are unchanged.
    """
    class AZNetPP(nn.Module):
        def __init__(self):
            super().__init__()
            self.nhead = nhead
            self.embed = nn.Linear(PF + GF, d_model)
            enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=ff_mult * d_model,
                                             batch_first=True, dropout=dropout)
            self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            self.pair = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, nhead))  # per-head attn bias
            self.pgeo = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1))      # pointer geo bias
            self.wq = nn.Linear(d_model, d_model); self.wk = nn.Linear(d_model, d_model)
            self.noop = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.size = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.val = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.scale = d_model ** -0.5

        def _pair_feats(self, P):
            xy = P[..., 0:2]                            # (B,N,2) normalized x,y
            dxy = xy.unsqueeze(1) - xy.unsqueeze(2)     # (B,N,N,2): pos_j - pos_i  (rel of j seen from i)
            dx = dxy[..., 0]; dy = dxy[..., 1]
            dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
            ang = torch.atan2(dy, dx)
            return torch.stack([dx, dy, dist, torch.sin(ang), torch.cos(ang)], -1)  # (B,N,N,5)

        def forward(self, P, M, G):
            B, N, _ = P.shape
            x = torch.cat([P, G.unsqueeze(1).expand(B, N, G.shape[-1])], -1)
            h = self.embed(x); pad = (M == 0)
            pf = self._pair_feats(P)                                   # (B,N,N,5)
            bias = self.pair(pf).permute(0, 3, 1, 2)                   # (B,nhead,N,N) attn bias
            bias = bias.masked_fill(pad[:, None, None, :], -1e9)       # fold padded keys into the float mask
            bias = bias.reshape(B * self.nhead, N, N).to(h.dtype)
            h = self.enc(h, mask=bias)
            q = self.wq(h); k = self.wk(h)
            tgt = torch.einsum("bid,bjd->bij", q, k) * self.scale
            tgt = tgt + self.pgeo(pf).squeeze(-1)                      # (B,N,N) pointer geo bias
            eye = torch.eye(N, device=P.device, dtype=torch.bool).unsqueeze(0)
            tgt = tgt.masked_fill(pad.unsqueeze(1) | eye, -1e9)
            noop = self.noop(h)
            logits = torch.cat([tgt, noop], -1)
            size = torch.sigmoid(self.size(h)).squeeze(-1)
            hm = (h * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
            value = torch.sigmoid(self.val(hm)).squeeze(-1)
            return logits, size, value
    return AZNetPP()


def make_net(torch, nn, d_model=64, nhead=4, layers=2, dropout=0.0, ff_mult=2, arch="base"):
    if arch == "pp":
        return _make_net_pp(torch, nn, d_model, nhead, layers, dropout, ff_mult)
    class AZNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(PF + GF, d_model)
            enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=ff_mult * d_model,
                                             batch_first=True, dropout=dropout)
            self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            self.wq = nn.Linear(d_model, d_model); self.wk = nn.Linear(d_model, d_model)
            self.noop = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.size = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.val = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.scale = d_model ** -0.5

        def forward(self, P, M, G):
            B, N, _ = P.shape
            x = torch.cat([P, G.unsqueeze(1).expand(B, N, G.shape[-1])], -1)
            h = self.embed(x); pad = (M == 0)
            h = self.enc(h, src_key_padding_mask=pad)
            q = self.wq(h); k = self.wk(h)
            tgt = torch.einsum("bid,bjd->bij", q, k) * self.scale
            eye = torch.eye(N, device=P.device, dtype=torch.bool).unsqueeze(0)
            tgt = tgt.masked_fill(pad.unsqueeze(1) | eye, -1e9)
            noop = self.noop(h)
            logits = torch.cat([tgt, noop], -1)
            size = torch.sigmoid(self.size(h)).squeeze(-1)
            hm = (h * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
            value = torch.sigmoid(self.val(hm)).squeeze(-1)
            return logits, size, value
    return AZNet()


def train(prefix, out, epochs=40, bs=256, lr=3e-4, warm=None):
    import torch, torch.nn as nn
    d = np.load(prefix + ".npz")
    P, M, G, Y, S, W, GID = d["P"], d["M"], d["G"], d["Y"], d["S"], d["W"], d["GID"]
    assert P.shape[-1] == PF, f"npz PF={P.shape[-1]} != module PF={PF}"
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
    w_pos = float((nsrc - nlaunch) / max(1, nlaunch))
    tP, tM, tG, tY, tS, tW = (torch.tensor(P[tr]), torch.tensor(M[tr]), torch.tensor(G[tr]),
                              torch.tensor(Y[tr]), torch.tensor(S[tr]), torch.tensor(W[tr]))
    vP, vM, vG, vY = torch.tensor(P[va]), torch.tensor(M[va]), torch.tensor(G[va]), torch.tensor(Y[va])
    print(f"train={tr.sum()} val={va.sum()} launch_w={w_pos:.1f} dev={dev} PF={PF}", flush=True)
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
        net.eval(); cl = nl = cn = nn_ = 0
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
    if sys.argv[1] == "train":
        eps = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 40
        warm = sys.argv[sys.argv.index("--warm") + 1] if "--warm" in sys.argv else None
        lr = float(sys.argv[sys.argv.index("--lr") + 1]) if "--lr" in sys.argv else 3e-4
        train(sys.argv[2], sys.argv[3], epochs=eps, lr=lr, warm=warm)
