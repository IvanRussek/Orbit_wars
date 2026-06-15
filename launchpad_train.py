"""Capacity-sweep BC trainer: distill the az_train3 net at a CHOSEN size, save the REAL cfg.

Mirrors az_train3.train() exactly (same loss, same val metric) EXCEPT:
  - make_net(d_model, nhead, layers)  (az_train3 hardcodes 64/4/2)
  - saves cfg = the ACTUAL size  (az_train3 hardcodes {64,4,2} at save -> would mis-load bigger nets)
  - prints param count

  python launchpad_train.py <npz_prefix> <out.pt> <d_model> <nhead> <layers> [epochs=40] [lr=3e-4] [warm]
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train3 as AZ


def train(prefix, out, d_model, nhead, layers, epochs=40, bs=256, lr=3e-4, warm=None):
    import torch, torch.nn as nn
    d = np.load(prefix + ".npz")
    P, M, G, Y, S, W, GID = d["P"], d["M"], d["G"], d["Y"], d["S"], d["W"], d["GID"]
    assert P.shape[-1] == AZ.PF, "npz PF=%d != module PF=%d" % (P.shape[-1], AZ.PF)
    games = np.unique(GID); rng = np.random.RandomState(0); rng.shuffle(games)
    va_g = set(games[: max(1, len(games) // 10)].tolist())
    va = np.isin(GID, list(va_g)); tr = ~va
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = AZ.make_net(torch, nn, d_model=d_model, nhead=nhead, layers=layers).to(dev)
    nparams = sum(p.numel() for p in net.parameters())
    if warm and warm != "None":
        net.load_state_dict(torch.load(warm, map_location=dev, weights_only=False)["state"])
        print("warm-started from", warm, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    nlaunch = ((Y >= 0) & (Y < AZ.MAX_P)).sum(); nsrc = (Y != AZ.IGN).sum()
    w_pos = float((nsrc - nlaunch) / max(1, nlaunch))
    tP, tM, tG, tY, tS, tW = [torch.tensor(x[tr]) for x in (P, M, G, Y, S, W)]
    vP, vM, vG, vY = [torch.tensor(x[va]) for x in (P, M, G, Y)]
    print("SIZE d_model=%d nhead=%d layers=%d params=%d train=%d val=%d dev=%s lr=%g"
          % (d_model, nhead, layers, nparams, int(tr.sum()), int(va.sum()), dev, lr), flush=True)
    best = (0.0, None)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tY))
        for i in range(0, len(tY), bs):
            b = perm[i:i + bs]
            P_, M_, G_, Y_, S_, W_ = [t[b].to(dev) for t in (tP, tM, tG, tY, tS, tW)]
            logits, size, value = net(P_, M_, G_)
            B, N, C = logits.shape
            fl = logits.reshape(B * N, C); yl = Y_.reshape(B * N); valid = yl != AZ.IGN
            w = torch.where((yl >= 0) & (yl < AZ.MAX_P), torch.full_like(yl, w_pos, dtype=torch.float32),
                            torch.ones_like(yl, dtype=torch.float32))
            ce = nn.functional.cross_entropy(fl[valid], yl[valid].clamp(min=0), reduction="none")
            ploss = (ce * w[valid]).mean()
            lmask = (yl >= 0) & (yl < AZ.MAX_P)
            sloss = nn.functional.mse_loss(size.reshape(-1)[lmask], S_.reshape(-1)[lmask]) if lmask.any() else 0.0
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
        if bal > best[0]:
            best = (bal, {k: v.cpu().clone() for k, v in net.state_dict().items()})
        if ep % 5 == 0 or ep == epochs - 1:
            print("  ep%d: launch-acc=%.3f noop-acc=%.3f bal=%.3f" % (ep, acc_l, acc_n, bal), flush=True)
    torch.save({"bal": best[0], "state": best[1],
                "cfg": {"d_model": d_model, "nhead": nhead, "layers": layers}, "params": nparams}, out)
    print("SAVED %s best_bal=%.4f params=%d" % (out, best[0], nparams), flush=True)


if __name__ == "__main__":
    prefix = sys.argv[1]; out = sys.argv[2]
    dm = int(sys.argv[3]); nh = int(sys.argv[4]); ly = int(sys.argv[5])
    ep = int(sys.argv[6]) if len(sys.argv) > 6 else 40
    lr = float(sys.argv[7]) if len(sys.argv) > 7 else 3e-4
    warm = sys.argv[8] if len(sys.argv) > 8 else None
    train(prefix, out, dm, nh, ly, epochs=ep, lr=lr, warm=warm)
