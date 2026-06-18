"""Elite+relpos VALUE net for the SEARCH evaluator (non-RL; the bowwow-class lever).

The crux search ranks candidate plans by a terminal value. The team's value_mlp_v3 was
"dead" because value≈ship-margin at every horizon (improving AUC didn't change plan ranking).
A value net trained on ELITE OUTCOMES with GEOMETRIC (relpos) features should value POSITION
(frontier/intercept/consolidation), ranking plans DIFFERENTLY from raw ship-margin -> better
disposal in producer-proposes/value-disposes. NO compounding (the producer plays; the net only
evaluates). The decisive cheap test here: does this value net rank beyond ship-margin?

  python az_elite_value.py gen   <replays_dir> <out>      # both seats, win/loss + margin
  python az_elite_value.py train <npz> <model.pt> [epochs]
"""
import os, sys, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
import az_relpos as RP

MAXP = AZ.MAX_P


def _ship_margin(planets, fleets, me):
    mine = sum(p[5] for p in planets if p[1] == me) + sum(f[6] for f in fleets if f[1] == me)
    opp = sum(p[5] for p in planets if p[1] >= 0 and p[1] != me) + sum(f[6] for f in fleets if f[1] >= 0 and f[1] != me)
    return mine, opp


def gen(replays_dir, out):
    meta = json.load(open(os.path.join(replays_dir, "meta.json")))
    Ps, Ms, Gs, Rs, Ws, MGs = [], [], [], [], [], []
    ng = 0
    for ep in meta:
        ags = ep["agents"]
        if len(ags) != 2:
            continue
        # winner seat by reward; require both >=1500 (pure strong play)
        if not all((a.get("updatedScore") or 0) >= 1500 for a in ags):
            continue
        rew = {a.get("index", i): (a.get("reward") or 0) for i, a in enumerate(ags)}
        fp = os.path.join(replays_dir, f"{ep['id']}.json")
        if not os.path.exists(fp):
            continue
        try:
            d = json.load(open(fp)); steps = d["steps"]
        except Exception:
            continue
        ng += 1
        for t in range(0, len(steps) - 1, 2):                # subsample every 2 turns
            try:
                gobs = steps[t][0]["observation"]
            except Exception:
                continue
            planets = gobs.get("planets", []); fleets = gobs.get("fleets", [])
            if not planets or len(planets) > MAXP:
                continue
            av = gobs.get("angular_velocity", 0.04)
            for seat in (0, 1):
                W = 1.0 if rew.get(seat, 0) > 0 else 0.0
                P, M = AZ._planet_feats(planets, seat)
                G = AZ._glob_feats(planets, fleets, seat, t)
                R = RP.compute_R(planets, av, seat,
                                 comet_ids=gobs.get("comet_planet_ids"), comets=gobs.get("comets"))
                mine, opp = _ship_margin(planets, fleets, seat)
                mg = math.tanh((mine - opp) / 400.0)         # the "ship-margin" baseline signal
                Ps.append(P); Ms.append(M); Gs.append(G); Rs.append(R); Ws.append(W); MGs.append(mg)
    np.savez_compressed(out + ".npz", P=np.asarray(Ps, np.float32), M=np.asarray(Ms, np.float32),
                        G=np.asarray(Gs, np.float32), R=np.asarray(Rs, np.float32),
                        W=np.asarray(Ws, np.float32), MG=np.asarray(MGs, np.float32))
    print(f"DONE gen: {ng} elite games, {len(Ws)} value-states (both seats), winrate={np.mean(Ws):.3f} -> {out}.npz", flush=True)


def train(npz, out, epochs=25, bs=512, lr=3e-4):
    import torch, torch.nn as nn
    d = np.load(npz if npz.endswith(".npz") else npz + ".npz")
    P, M, G, R, W, MG = d["P"], d["M"], d["G"], d["R"], d["W"], d["MG"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = RP.make_net_relpos(torch, nn).to(dev)
    n = len(W); idx = np.random.RandomState(0).permutation(n); va = idx[: n // 10]; tr = idx[n // 10:]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    tt = lambda a, i: torch.tensor(a[i]).to(dev)

    def auc(pred, lab):
        # rank-AUC
        o = np.argsort(pred); r = np.empty(len(pred)); r[o] = np.arange(len(pred))
        npos = lab.sum(); nneg = len(lab) - npos
        if npos == 0 or nneg == 0: return 0.5
        return (r[lab == 1].sum() - npos * (npos - 1) / 2) / (npos * nneg)

    # baseline: how well does raw ship-margin predict the elite outcome?
    mg_auc = auc(MG[va], W[va].astype(int))
    print(f"train={len(tr)} val={len(va)} dev={dev} | SHIP-MARGIN baseline AUC={mg_auc:.3f}", flush=True)
    best = 0.0
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            _, _, value = net(tt(P, b), tt(M, b), tt(G, b), tt(R, b))
            loss = nn.functional.binary_cross_entropy(value, tt(W, b))
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vp = []
            for i in range(0, len(va), bs):
                bb = va[i:i + bs]
                _, _, v = net(tt(P, bb), tt(M, bb), tt(G, bb), tt(R, bb)); vp.append(v.cpu().numpy())
            vp = np.concatenate(vp)
        a = auc(vp, W[va].astype(int))
        # correlation of the net's value with raw ship-margin -> low corr = it ranks DIFFERENTLY (the point)
        corr = float(np.corrcoef(vp, MG[va])[0, 1])
        print(f"ep{ep}: value-AUC={a:.3f} (margin {mg_auc:.3f}) corr-with-margin={corr:.3f}", flush=True)
        if a > best:
            best = a
            torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()},
                        "cfg": {"d_model": 64, "nhead": 4, "layers": 2}, "relpos": True}, out)
    print(f"saved {out} best value-AUC {best:.3f} (margin {mg_auc:.3f})", flush=True)
    print("VERDICT: AUC >> margin AND corr-with-margin < ~0.9 -> ranks beyond margin -> worth wiring into crux.", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        gen(sys.argv[2], sys.argv[3])
    elif cmd == "train":
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 25)
