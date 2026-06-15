"""
Value distillation: featurize game snapshots -> train V(state)->P(win).

Features are deliberately cheap (computable from raw obs in <1ms at inference).
Label: final outcome from the perspective player (1 win / 0.5 tie / 0 loss).

  python value_train.py featurize <data_dir> <out_npz> [--jobs 32]
  python value_train.py train <npz> <model_out.pt>
"""
import os, sys, json, gzip, glob, math, argparse
import numpy as np

FEAT_NAMES = [
    "step_frac", "is4p",
    "my_planets", "my_ships", "my_prod", "my_big_gar", "my_infl",
    "opp_planets", "opp_ships", "opp_prod", "opp_big_gar", "opp_infl",
    "neut_count", "neut_gar", "neut_prod",
    "ship_ratio", "prod_ratio", "planet_ratio", "infl_ratio",
    "my_centroid_dist", "opp_centroid_dist", "centroid_sep",
    "my_disp", "opp_disp",
]


def featurize_game(path):
    try:
        g = json.loads(gzip.open(path, "rt").read())
    except Exception:
        return []
    players = g["players"]
    rewards = g["rewards"]
    out = []
    for me in range(players):
        r_me = rewards[me]
        best_other = max(r for i, r in enumerate(rewards) if i != me)
        label = 1.0 if r_me > best_other else (0.5 if r_me == best_other else 0.0)
        for row in g["rows"]:
            t = row["t"]
            P = row["planets"]
            mine = [p for p in P if p[1] == me]
            opps = [p for p in P if p[1] >= 0 and p[1] != me]
            neut = [p for p in P if p[1] == -1]
            myfl = sum(f[1] for f in row["fleets"] if f[0] == me)
            oppfl = sum(f[1] for f in row["fleets"] if f[0] >= 0 and f[0] != me)
            if not mine and not myfl:
                continue
            ms = sum(p[5] for p in mine) + myfl
            os_ = sum(p[5] for p in opps) + oppfl
            mp = sum((p[6] if len(p) > 6 else 1.0) for p in mine)
            op = sum((p[6] if len(p) > 6 else 1.0) for p in opps)
            def centroid(pl):
                if not pl: return (50.0, 50.0)
                return (sum(p[2] for p in pl) / len(pl), sum(p[3] for p in pl) / len(pl))
            mc, oc = centroid(mine), centroid(opps)
            def disp(pl, c):
                if not pl: return 0.0
                return sum(math.hypot(p[2]-c[0], p[3]-c[1]) for p in pl) / len(pl)
            f = [
                t / 500.0, 1.0 if players == 4 else 0.0,
                len(mine), ms, mp, max([p[5] for p in mine], default=0.0), myfl,
                len(opps), os_, op, max([p[5] for p in opps], default=0.0), oppfl,
                len(neut), sum(p[5] for p in neut), sum((p[6] if len(p) > 6 else 1.0) for p in neut),
                ms / max(os_, 1.0), mp / max(op, 1.0), len(mine) / max(len(opps), 1),
                myfl / max(ms, 1.0),
                math.hypot(mc[0]-50, mc[1]-50), math.hypot(oc[0]-50, oc[1]-50),
                math.hypot(mc[0]-oc[0], mc[1]-oc[1]),
                disp(mine, mc), disp(opps, oc),
            ]
            out.append((f, label, t))
    return out


def cmd_featurize(args):
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(glob.glob(os.path.join(args.data_dir, "*.jsonl.gz")))
    print(f"{len(files)} games")
    X, y, T = [], [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for i, rows in enumerate(ex.map(featurize_game, files, chunksize=8)):
            for f, lab, t in rows:
                X.append(f); y.append(lab); T.append(t)
            if (i + 1) % 200 == 0:
                print(f"{i+1}/{len(files)} -> {len(X)} samples", flush=True)
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=np.float32)
    T = np.asarray(T, dtype=np.int32)
    np.savez_compressed(args.out, X=X, y=y, T=T, names=FEAT_NAMES)
    print(f"saved {args.out}: X={X.shape}")


def cmd_train(args):
    import torch
    import torch.nn as nn
    Xs, ys, Ts = [], [], []
    for nz in (args.npz if isinstance(args.npz, list) else [args.npz]):
        d = np.load(nz, allow_pickle=True)
        Xs.append(d["X"]); ys.append(d["y"]); Ts.append(d["T"])
    X = np.concatenate(Xs); y = np.concatenate(ys); T = np.concatenate(Ts)
    # normalize
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    n = len(Xn)
    rng = np.random.RandomState(0)
    idx = rng.permutation(n)
    cut = int(n * 0.9)
    tr, va = idx[:cut], idx[cut:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = nn.Sequential(
        nn.Linear(X.shape[1], 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, 1),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    Xt = torch.tensor(Xn[tr], device=dev); yt = torch.tensor(y[tr], device=dev)
    Xv = torch.tensor(Xn[va], device=dev); yv = torch.tensor(y[va], device=dev)
    bs = 8192
    best = (1e9, None)
    for ep in range(30):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        tot = 0.0
        for i in range(0, len(Xt), bs):
            b = perm[i:i+bs]
            opt.zero_grad()
            p = model(Xt[b]).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(p, yt[b])
            loss.backward(); opt.step()
            tot += float(loss) * len(b)
        model.eval()
        with torch.no_grad():
            pv = model(Xv).squeeze(-1)
            vl = float(nn.functional.binary_cross_entropy_with_logits(pv, yv))
            pr = torch.sigmoid(pv).cpu().numpy()
        # AUC
        from sklearn.metrics import roc_auc_score
        mask = (y[va] != 0.5)
        auc = roc_auc_score(y[va][mask] > 0.5, pr[mask])
        print(f"ep{ep}: train={tot/len(Xt):.4f} val={vl:.4f} AUC={auc:.4f}", flush=True)
        if vl < best[0]:
            best = (vl, {k: v.cpu().clone() for k, v in model.state_dict().items()})
    torch.save({"state": best[0:1], "model": best[1], "mu": mu, "sd": sd,
                "names": list(d["names"])}, args.out)
    # phase-wise AUC for the best model
    model.load_state_dict(best[1]); model.to(dev).eval()
    with torch.no_grad():
        pr = torch.sigmoid(model(Xv).squeeze(-1)).cpu().numpy()
    for lo, hi in ((0, 100), (100, 250), (250, 400), (400, 500)):
        m = (T[va] >= lo) & (T[va] < hi) & (y[va] != 0.5)
        if m.sum() > 100:
            from sklearn.metrics import roc_auc_score as ras
            print(f"phase {lo}-{hi}: AUC={ras(y[va][m] > .5, pr[m]):.4f} n={m.sum()}")
    print("saved", args.out)



def cmd_featurize_replays(args):
    """Featurize intel replays (Kaggle episode JSONs) into the same schema.
    Every seat's perspective becomes a sample stream labeled by its outcome."""
    import json as _json
    X, y, T = [], [], []
    for d in args.dirs:
        meta = _json.load(open(os.path.join(d, "meta.json")))
        for m in meta:
            fp = os.path.join(d, f"{m['id']}.json")
            if not os.path.exists(fp):
                continue
            rep = _json.load(open(fp))
            steps = rep["steps"]
            players = len(steps[0])
            rewards = [a.get("reward") if a.get("reward") is not None else -1
                       for a in sorted(m["agents"], key=lambda a: a.get("index", 0))]
            if len(rewards) != players:
                continue
            rows = []
            for t in range(0, len(steps), 2):
                board = steps[t][0]["observation"]
                planets = [[p[0], p[1], p[2], p[3], p[4], p[5]] + ([p[6]] if len(p) > 6 else [])
                           for p in board.get("planets", [])]
                fleets = [[f[1], f[6]] for f in board.get("fleets", [])]
                rows.append({"t": t, "planets": planets, "fleets": fleets})
            g = {"players": players, "rewards": rewards, "rows": rows}
            import tempfile, gzip as _gz
            # reuse featurize_game by faking a file
            tf = tempfile.NamedTemporaryFile(suffix=".jsonl.gz", delete=False)
            with _gz.open(tf.name, "wt") as f:
                f.write(_json.dumps(g))
            for feat, lab, tt in featurize_game(tf.name):
                X.append(feat); y.append(lab); T.append(tt)
            os.unlink(tf.name)
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=np.float32)
    np.savez_compressed(args.out, X=X, y=y, T=np.asarray(T, dtype=np.int32), names=FEAT_NAMES)
    print(f"saved {args.out}: X={X.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("featurize"); f.add_argument("data_dir"); f.add_argument("out"); f.add_argument("--jobs", type=int, default=32)
    t = sub.add_parser("train"); t.add_argument("npz", nargs="+"); t.add_argument("out")
    r = sub.add_parser("featurize_replays"); r.add_argument("dirs", nargs="+"); r.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "featurize":
        cmd_featurize(args)
    elif args.cmd == "featurize_replays":
        cmd_featurize_replays(args)
    else:
        cmd_train(args)
