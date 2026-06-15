"""FLEET-AWARE board policy+value for Orbit Wars (az_train.py + EYES).

az_train.py's net is FLEET-BLIND: planet tokens have 10 feats, fleets enter only as 2 scalar globals.
A bot that can't see incoming fleets can't defend or value a launch -> hypothesised cap on BC/DAgger
(every standalone clone = 0.0/0.04 vs producer). THIS module adds per-planet INCOMING-fleet features
(mine/enemy ships arriving + threat imminence via first_collision) -> the bot gets eyes.

Self-contained (PF=13) so the old fleet-blind pipeline (az_residual/az_pg/...) is untouched.

  python az_train2.py train <npz_prefix> <model.pt> [--epochs 25]
"""
import json, os, sys, math, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from orbital import first_collision

MAX_P = 32          # max planet tokens
PF = 13             # per-planet features (10 old + 3 incoming-fleet = EYES)
GF = 8              # global features
IGN = -100
_FC_MAXT = 100      # cap fleet collision lookahead (imminent threats only) -> bounded cost


def _incoming(planets, fleets, me, av):
    """Per-planet incoming-fleet aggregates: (mine_ships, enemy_ships, enemy_imminence) over MAX_P."""
    idx_of = {p[0]: i for i, p in enumerate(planets[:MAX_P])}
    inc_mine = np.zeros(MAX_P, dtype=np.float32)
    inc_enemy = np.zeros(MAX_P, dtype=np.float32)
    near_eta = np.full(MAX_P, 1e9, dtype=np.float32)
    for f in fleets:
        owner = f[1]; fships = float(f[6])
        pseudo = (f[0], owner, f[2], f[3], 0.0)            # src at fleet pos, radius 0
        kind, pid, eta = first_collision(pseudo, f[4], fships, planets, av, max_t=_FC_MAXT)
        if kind == "planet" and pid in idx_of:
            j = idx_of[pid]
            if owner == me:
                inc_mine[j] += fships
            elif owner >= 0:
                inc_enemy[j] += fships
                if eta < near_eta[j]:
                    near_eta[j] = eta
    return inc_mine, inc_enemy, near_eta


def _planet_feats(planets, fleets, me, av):
    """[MAX_P, PF] planet tokens + valid mask [MAX_P]. PF=13: 10 board + 3 incoming-fleet."""
    P = np.zeros((MAX_P, PF), dtype=np.float32); M = np.zeros(MAX_P, dtype=np.float32)
    inc_mine, inc_enemy, near_eta = _incoming(planets, fleets, me, av)
    for i, p in enumerate(planets[:MAX_P]):
        own = p[1]; ships = float(p[5]); prod = float(p[6]) if len(p) > 6 else 1.0
        dsun = math.hypot(p[2] - 50.0, p[3] - 50.0)
        imm = (1.0 - min(float(near_eta[i]), 50.0) / 50.0) if near_eta[i] < 1e9 else 0.0
        P[i] = [p[2] / 100.0, p[3] / 100.0, 1.0 if own == me else 0.0,
                1.0 if (own >= 0 and own != me) else 0.0, 1.0 if own == -1 else 0.0,
                ships / 100.0, math.log1p(ships) / 8.0, prod / 5.0, dsun / 50.0,
                1.0 if (own == me and ships >= 2) else 0.0,
                inc_mine[i] / 100.0, inc_enemy[i] / 100.0, imm]              # <-- EYES
        M[i] = 1.0
    return P, M


def _glob_feats(planets, fleets, me, step):
    mine = [p for p in planets if p[1] == me]; opps = [p for p in planets if p[1] >= 0 and p[1] != me]
    myfl = sum(f[6] for f in fleets if f[1] == me); opfl = sum(f[6] for f in fleets if f[1] >= 0 and f[1] != me)
    ms = sum(p[5] for p in mine) + myfl; os_ = sum(p[5] for p in opps) + opfl
    return np.array([step / 500.0, len(mine) / 10.0, len(opps) / 10.0, ms / 1000.0, os_ / 1000.0,
                     ms / max(os_, 1.0) / 3.0, myfl / max(ms, 1.0), opfl / max(os_, 1.0)], dtype=np.float32)


# ---------------- model (identical to az_train except embed input = PF(13)+GF) ----------------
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
            pad = (M == 0)
            h = self.enc(h, src_key_padding_mask=pad)
            q = self.wq(h); k = self.wk(h)
            tgt = torch.einsum("bid,bjd->bij", q, k) * self.scale
            eye = torch.eye(N, device=P.device, dtype=torch.bool).unsqueeze(0)
            badj = pad.unsqueeze(1) | eye
            tgt = tgt.masked_fill(badj, -1e9)
            noop = self.noop(h)
            logits = torch.cat([tgt, noop], -1)
            size = torch.sigmoid(self.size(h)).squeeze(-1)
            hm = (h * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
            value = torch.sigmoid(self.val(hm)).squeeze(-1)
            return logits, size, value
    return AZNet()


def train(prefix, out, epochs=25, bs=256, lr=3e-4, warm=None):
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
    cmd = sys.argv[1]
    if cmd == "train":
        eps = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 25
        warm = sys.argv[sys.argv.index("--warm") + 1] if "--warm" in sys.argv else None
        lr = float(sys.argv[sys.argv.index("--lr") + 1]) if "--lr" in sys.argv else 3e-4
        train(sys.argv[2], sys.argv[3], epochs=eps, lr=lr, warm=warm)
