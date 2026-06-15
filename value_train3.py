"""
Value distillation v3: featurize game snapshots -> train V(state)->P(win)
with an auxiliary ship-margin@t+30 head (multi-task; margin head dropped at
export so the deployed numpy forward is identical in shape to v2's, just a
wider input).

v3 features = v2's 24 (identical, same order) + 12 small-delta-sensitive ones:
  frontier distance (prod-weighted mean dist of own planets to enemy centroid),
  top-2/3 garrisons, attack-ready mass (garrisons with straight-line
  eta<=5 to nearest enemy planet), contested-zone planet counts,
  in-flight pressure (side's in-flight ships / opposing side's total ships).
All computable from a raw obs dict in <1ms with pure python (no torch).

  python value_train3.py featurize <data_dir> <out_npz> [--jobs 20]
  python value_train3.py featurize_replays <dir> [<dir> ...] --out <npz>
  python value_train3.py train <npz...> <model_out.pt> [--base24] [--noaux]
  python value_train3.py report <npz...> --v3 <v3.pt> --v2 <v2.pt>
                                 [--extra NAME=PATH ...]
  python value_train3.py probe <game_dir> --v3 <v3.pt> --v2 <v2.pt> [--n 200]
  python value_train3.py export <model.pt> <out.json>
"""
import os, sys, json, gzip, glob, math, argparse, bisect
import numpy as np

BASE_FEAT_NAMES = [
    "step_frac", "is4p",
    "my_planets", "my_ships", "my_prod", "my_big_gar", "my_infl",
    "opp_planets", "opp_ships", "opp_prod", "opp_big_gar", "opp_infl",
    "neut_count", "neut_gar", "neut_prod",
    "ship_ratio", "prod_ratio", "planet_ratio", "infl_ratio",
    "my_centroid_dist", "opp_centroid_dist", "centroid_sep",
    "my_disp", "opp_disp",
]
V3_FEAT_NAMES = [
    "my_front_dist", "opp_front_dist",          # prod-weighted dist to enemy centroid
    "my_gar2", "my_gar3", "opp_gar2", "opp_gar3",  # 2nd/3rd largest garrisons
    "my_ready5", "opp_ready5",                  # garrison mass with eta<=5 to enemy planet
    "my_contested", "opp_contested",            # planets closer to enemy centroid than own
    "my_fl_pressure", "opp_fl_pressure",        # in-flight ships / opposing total ships
]
FEAT_NAMES = BASE_FEAT_NAMES + V3_FEAT_NAMES

MARGIN_DT = 30          # aux label: ship margin this many ticks ahead


def _fleet_speed(ships):
    """Engine: speed = 1 + 5*(ln(ships)/ln(1000))^1.5, capped at 6."""
    if ships <= 1.0:
        return 1.0
    return min(1.0 + 5.0 * (math.log(ships) / math.log(1000.0)) ** 1.5, 6.0)


def _row_features(row, me, players):
    """v3 feature vector for one snapshot row from `me`'s perspective.
    Row schema: planets [id, owner, x, y, radius, ships(, prod)],
    fleets [owner, ships]. Returns None for dead perspectives."""
    t = row["t"]
    P = row["planets"]
    mine = [p for p in P if p[1] == me]
    opps = [p for p in P if p[1] >= 0 and p[1] != me]
    neut = [p for p in P if p[1] == -1]
    myfl = sum(f[1] for f in row["fleets"] if f[0] == me)
    oppfl = sum(f[1] for f in row["fleets"] if f[0] >= 0 and f[0] != me)
    if not mine and not myfl:
        return None
    ms = sum(p[5] for p in mine) + myfl
    os_ = sum(p[5] for p in opps) + oppfl
    mp = sum((p[6] if len(p) > 6 else 1.0) for p in mine)
    op = sum((p[6] if len(p) > 6 else 1.0) for p in opps)

    def centroid(pl):
        if not pl:
            return (50.0, 50.0)
        return (sum(p[2] for p in pl) / len(pl), sum(p[3] for p in pl) / len(pl))

    mc, oc = centroid(mine), centroid(opps)

    def disp(pl, c):
        if not pl:
            return 0.0
        return sum(math.hypot(p[2] - c[0], p[3] - c[1]) for p in pl) / len(pl)

    base = [
        t / 500.0, 1.0 if players == 4 else 0.0,
        len(mine), ms, mp, max([p[5] for p in mine], default=0.0), myfl,
        len(opps), os_, op, max([p[5] for p in opps], default=0.0), oppfl,
        len(neut), sum(p[5] for p in neut), sum((p[6] if len(p) > 6 else 1.0) for p in neut),
        ms / max(os_, 1.0), mp / max(op, 1.0), len(mine) / max(len(opps), 1),
        myfl / max(ms, 1.0),
        math.hypot(mc[0] - 50, mc[1] - 50), math.hypot(oc[0] - 50, oc[1] - 50),
        math.hypot(mc[0] - oc[0], mc[1] - oc[1]),
        disp(mine, mc), disp(opps, oc),
    ]

    # ---- v3 additions -----------------------------------------------------
    def front_dist(pl, enemy_c):
        """Production-weighted mean distance of side's planets to the enemy
        centroid. Captures *which* planets flipped, not just how many."""
        if not pl:
            return 70.0
        wts = [(p[6] if len(p) > 6 else 1.0) for p in pl]
        tot = sum(wts) or 1.0
        return sum(w * math.hypot(p[2] - enemy_c[0], p[3] - enemy_c[1])
                   for w, p in zip(wts, pl)) / tot

    def top3(pl):
        g = sorted((p[5] for p in pl), reverse=True)
        return (g + [0.0, 0.0, 0.0])[:3]

    def ready_mass(pl, enemies):
        """Garrison ships that could reach SOME enemy planet within 5 ticks
        (straight-line dist / engine fleet-speed of the full garrison)."""
        if not pl or not enemies:
            return 0.0
        tot = 0.0
        for p in pl:
            s = p[5]
            if s <= 0:
                continue
            d = min(math.hypot(p[2] - e[2], p[3] - e[3]) for e in enemies)
            if d / _fleet_speed(s) <= 5.0:
                tot += s
        return tot

    def contested(pl, own_c, enemy_c):
        return sum(1 for p in pl
                   if math.hypot(p[2] - enemy_c[0], p[3] - enemy_c[1])
                   < math.hypot(p[2] - own_c[0], p[3] - own_c[1]))

    _, mg2, mg3 = top3(mine)
    _, og2, og3 = top3(opps)
    extra = [
        front_dist(mine, oc), front_dist(opps, mc),
        mg2, mg3, og2, og3,
        ready_mass(mine, opps), ready_mass(opps, mine),
        contested(mine, mc, oc), contested(opps, oc, mc),
        myfl / max(os_, 1.0), oppfl / max(ms, 1.0),
    ]
    return base + extra


def featurize_game(path_or_game):
    """-> list of (features, win_label, margin_t+30, t)."""
    if isinstance(path_or_game, dict):
        g = path_or_game
    else:
        try:
            g = json.loads(gzip.open(path_or_game, "rt").read())
        except Exception:
            return []
    players = g["players"]
    rewards = g["rewards"]
    rows = g["rows"]
    ts = [r["t"] for r in rows]
    # per-row, per-player total ship mass (planets + in-flight) for margins
    totals = []
    for r in rows:
        tot = [0.0] * players
        for p in r["planets"]:
            if 0 <= p[1] < players:
                tot[p[1]] += p[5]
        for f in r["fleets"]:
            if 0 <= f[0] < players:
                tot[f[0]] += f[1]
        totals.append(tot)
    out = []
    for me in range(players):
        r_me = rewards[me]
        best_other = max(r for i, r in enumerate(rewards) if i != me)
        label = 1.0 if r_me > best_other else (0.5 if r_me == best_other else 0.0)
        for i, row in enumerate(rows):
            f = _row_features(row, me, players)
            if f is None:
                continue
            j = bisect.bisect_left(ts, ts[i] + MARGIN_DT)
            j = min(j, len(rows) - 1)
            mf = totals[j][me]
            of = sum(totals[j][k] for k in range(players) if k != me)
            margin = (mf - of) / (mf + of + 1e-6)
            out.append((f, label, margin, row["t"]))
    return out


def cmd_featurize(args):
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(glob.glob(os.path.join(args.data_dir, "*.jsonl.gz")))
    print(f"{len(files)} games")
    X, y, M, T = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for i, rows in enumerate(ex.map(featurize_game, files, chunksize=8)):
            for f, lab, mg, t in rows:
                X.append(f); y.append(lab); M.append(mg); T.append(t)
            if (i + 1) % 200 == 0:
                print(f"{i+1}/{len(files)} -> {len(X)} samples", flush=True)
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=np.float32)
    M = np.asarray(M, dtype=np.float32); T = np.asarray(T, dtype=np.int32)
    np.savez_compressed(args.out, X=X, y=y, M=M, T=T, names=FEAT_NAMES)
    print(f"saved {args.out}: X={X.shape}")


def cmd_featurize_replays(args):
    """Featurize intel replays (Kaggle episode JSONs) into the same schema."""
    X, y, M, T = [], [], [], []
    for d in args.dirs:
        meta = json.load(open(os.path.join(d, "meta.json")))
        for m in meta:
            fp = os.path.join(d, f"{m['id']}.json")
            if not os.path.exists(fp):
                continue
            try:
                rep = json.load(open(fp))
            except Exception:
                continue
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
            for feat, lab, mg, tt in featurize_game(g):
                X.append(feat); y.append(lab); M.append(mg); T.append(tt)
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=np.float32)
    M = np.asarray(M, dtype=np.float32)
    np.savez_compressed(args.out, X=X, y=y, M=M, T=np.asarray(T, dtype=np.int32),
                        names=FEAT_NAMES)
    print(f"saved {args.out}: X={X.shape}")


# ---------------------------------------------------------------------------
# training / evaluation
# ---------------------------------------------------------------------------

def _load_npzs(paths):
    Xs, ys, Ms, Ts, srcs = [], [], [], [], []
    for si, nz in enumerate(paths):
        d = np.load(nz, allow_pickle=True)
        Xs.append(d["X"]); ys.append(d["y"]); Ts.append(d["T"])
        Ms.append(d["M"] if "M" in d.files else np.zeros(len(d["y"]), np.float32))
        srcs.append(np.full(len(d["y"]), si, np.int16))
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(Ms),
            np.concatenate(Ts), np.concatenate(srcs))


def _split(n):
    """The v2 protocol: seed-0 permutation, 90/10 row split."""
    rng = np.random.RandomState(0)
    idx = rng.permutation(n)
    cut = int(n * 0.9)
    return idx[:cut], idx[cut:]


def cmd_train(args):
    import torch
    import torch.nn as nn
    X, y, M, T, _ = _load_npzs(args.npz)
    if args.base24:
        X = X[:, :24]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    tr, va = _split(len(Xn))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class MT(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.l0 = nn.Linear(d, 64)
            self.l2 = nn.Linear(64, 64)
            self.win = nn.Linear(64, 1)
            self.mar = nn.Linear(64, 1)

        def forward(self, x):
            h = torch.relu(self.l0(x))
            h = torch.relu(self.l2(h))
            return self.win(h).squeeze(-1), self.mar(h).squeeze(-1)

    model = MT(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    Xt = torch.tensor(Xn[tr], device=dev); yt = torch.tensor(y[tr], device=dev)
    Mt = torch.tensor(M[tr], device=dev)
    Xv = torch.tensor(Xn[va], device=dev); yv = torch.tensor(y[va], device=dev)
    Mv = torch.tensor(M[va], device=dev)
    bs = 8192
    lam = 0.0 if args.noaux else args.lam
    best = (1e9, None)
    from sklearn.metrics import roc_auc_score
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        tot = 0.0
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            pw, pm = model(Xt[b])
            loss = nn.functional.binary_cross_entropy_with_logits(pw, yt[b])
            if lam > 0:
                loss = loss + lam * nn.functional.mse_loss(pm, Mt[b])
            loss.backward(); opt.step()
            tot += float(loss) * len(b)
        model.eval()
        with torch.no_grad():
            pw, pm = model(Xv)
            vl = float(nn.functional.binary_cross_entropy_with_logits(pw, yv))
            vm = float(nn.functional.mse_loss(pm, Mv))
            pr = torch.sigmoid(pw).cpu().numpy()
        mask = (y[va] != 0.5)
        auc = roc_auc_score(y[va][mask] > 0.5, pr[mask])
        print(f"ep{ep}: train={tot/len(Xt):.4f} val_win={vl:.4f} "
              f"val_mar={vm:.4f} AUC={auc:.4f}", flush=True)
        if vl < best[0]:
            best = (vl, {k: v.cpu().clone() for k, v in model.state_dict().items()})
    torch.save({"val_bce": best[0], "model": best[1], "mu": mu, "sd": sd,
                "names": FEAT_NAMES[:X.shape[1]], "in_dim": X.shape[1],
                "lam": lam}, args.out)
    model.load_state_dict(best[1]); model.to(dev).eval()
    with torch.no_grad():
        pr = torch.sigmoid(model(Xv)[0]).cpu().numpy()
    for lo, hi in ((0, 100), (100, 250), (250, 400), (400, 500)):
        m = (T[va] >= lo) & (T[va] < hi) & (y[va] != 0.5)
        if m.sum() > 100:
            print(f"phase {lo}-{hi}: AUC={roc_auc_score(y[va][m] > .5, pr[m]):.4f} n={m.sum()}")
    print("saved", args.out)


def _np_forward(ckpt, X):
    """Numpy forward through a saved checkpoint's win head. Accepts both the
    v3 MT checkpoint and v2's nn.Sequential checkpoint."""
    sd_ = ckpt["model"]
    if "l0.weight" in sd_:
        keys = [("l0.weight", "l0.bias"), ("l2.weight", "l2.bias"),
                ("win.weight", "win.bias")]
    else:
        keys = [("0.weight", "0.bias"), ("2.weight", "2.bias"),
                ("4.weight", "4.bias")]
    W = [(np.asarray(sd_[w], np.float64), np.asarray(sd_[b], np.float64))
         for w, b in keys]
    mu = np.asarray(ckpt["mu"], np.float64); s = np.asarray(ckpt["sd"], np.float64)
    h = (X[:, :len(mu)].astype(np.float64) - mu) / s
    h = np.maximum(h @ W[0][0].T + W[0][1], 0.0)
    h = np.maximum(h @ W[1][0].T + W[1][1], 0.0)
    z = h @ W[2][0].T + W[2][1]
    return 1.0 / (1.0 + np.exp(-z[:, 0]))


def _load_ckpt(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def cmd_report(args):
    from sklearn.metrics import roc_auc_score
    X, y, M, T, src = _load_npzs(args.npz)
    _, va = _split(len(X))
    models = {"v2": _load_ckpt(args.v2), "v3": _load_ckpt(args.v3)}
    for kv in args.extra or []:
        name, path = kv.split("=", 1)
        models[name] = _load_ckpt(path)
    Xv, yv, Tv, srcv = X[va], y[va], T[va], src[va]
    preds = {k: _np_forward(c, Xv) for k, c in models.items()}
    dec = (y[va] != 0.5)
    print(f"validation rows: {len(va)} (decisive {dec.sum()})")
    hdr = f"{'slice':<14}" + "".join(f"{k:>10}" for k in preds) + f"{'n':>9}"
    print(hdr)
    slices = [("overall", np.ones(len(va), bool))]
    for lo, hi in ((0, 100), (100, 250), (250, 400), (400, 500)):
        slices.append((f"t {lo}-{hi}", (Tv >= lo) & (Tv < hi)))
    nsrc = src.max() + 1
    if nsrc > 1:
        for si, nm in enumerate(args.srcnames.split(",") if args.srcnames
                                else [f"src{j}" for j in range(nsrc)]):
            slices.append((f"[{nm}]", srcv == si))
    for nm, m in slices:
        mm = m & dec
        if mm.sum() < 100:
            continue
        row = f"{nm:<14}"
        for k in preds:
            row += f"{roc_auc_score(yv[mm] > .5, preds[k][mm]):>10.4f}"
        print(row + f"{mm.sum():>9}")
    # calibration deciles
    for k in preds:
        p = preds[k]
        print(f"\ncalibration {k}: decile -> mean_pred / empirical_win (decisive rows)")
        q = np.quantile(p[dec], np.linspace(0, 1, 11))
        for i in range(10):
            m = dec & (p >= q[i]) & (p <= q[i + 1] if i == 9 else p < q[i + 1])
            if m.sum() == 0:
                continue
            print(f"  d{i}: {p[m].mean():.3f} / {(yv[m] > .5).mean():.3f}  n={m.sum()}")


def cmd_probe(args):
    """Branch-sensitivity: flip one mid-size planet of `me` to neutral in a
    mid-game state; report mean |dV| for each model. Bigger = the value head
    separates rollout branches that differ by one capture."""
    import random as _random
    models = {"v2": _load_ckpt(args.v2), "v3": _load_ckpt(args.v3)}
    files = sorted(glob.glob(os.path.join(args.game_dir, "*.jsonl.gz")))
    rng = _random.Random(7)
    rng.shuffle(files)
    pairs = {k: [] for k in models}    # model -> list of (v_orig, v_pert)
    used = 0
    for fp in files:
        if used >= args.n:
            break
        try:
            g = json.loads(gzip.open(fp, "rt").read())
        except Exception:
            continue
        players = g["players"]
        rows = [r for r in g["rows"] if 100 <= r["t"] < 250]
        if not rows:
            continue
        row = rows[len(rows) // 2]
        cands = [me for me in range(players)
                 if len([p for p in row["planets"] if p[1] == me]) >= 2]
        if not cands:
            continue
        me = rng.choice(cands)
        mine = sorted([p for p in row["planets"] if p[1] == me],
                      key=lambda p: p[5])
        victim = mine[len(mine) // 2]            # mid-size garrison
        pert = {"t": row["t"],
                "planets": [([p[0], -1] + list(p[2:])) if p is victim else p
                            for p in row["planets"]],
                "fleets": row["fleets"]}
        f0 = _row_features(row, me, players)
        f1 = _row_features(pert, me, players)
        if f0 is None or f1 is None:
            continue
        Xp = np.asarray([f0, f1], np.float32)
        for k, c in models.items():
            v = _np_forward(c, Xp)
            pairs[k].append((v[0], v[1]))
        used += 1
    print(f"probe states: {used} (mid-game t in [100,250), one mid-size "
          f"planet of a random live side flipped to neutral)")
    arr = {k: np.asarray(pp) for k, pp in pairs.items()}
    # contested subset: selected by the BASELINE's prediction so the subset is
    # identical for all models (rollout branches matter most when undecided)
    cont = (arr["v2"][:, 0] > 0.2) & (arr["v2"][:, 0] < 0.8)
    print(f"contested subset (v2 pred in (0.2,0.8)): {cont.sum()} states")
    for k, pp in arr.items():
        d = np.abs(pp[:, 1] - pp[:, 0])
        lg = np.log(np.clip(pp, 1e-6, 1 - 1e-6))
        lg = lg - np.log1p(-np.clip(pp, 1e-6, 1 - 1e-6))
        dl = np.abs(lg[:, 1] - lg[:, 0])
        print(f"  {k}: mean|dV|={d.mean():.4f} med={np.median(d):.4f} "
              f"p90={np.quantile(d, .9):.4f} | contested mean|dV|="
              f"{d[cont].mean():.4f} med={np.median(d[cont]):.4f} | "
              f"mean|dlogit|={dl.mean():.3f} med={np.median(dl):.3f}")


def cmd_export(args):
    ckpt = _load_ckpt(args.model)
    sd_ = ckpt["model"]
    out = {
        "mu": np.asarray(ckpt["mu"]).tolist(),
        "sd": np.asarray(ckpt["sd"]).tolist(),
        "w0": np.asarray(sd_["l0.weight"]).tolist(),
        "b0": np.asarray(sd_["l0.bias"]).tolist(),
        "w2": np.asarray(sd_["l2.weight"]).tolist(),
        "b2": np.asarray(sd_["l2.bias"]).tolist(),
        "w4": np.asarray(sd_["win.weight"]).tolist(),
        "b4": np.asarray(sd_["win.bias"]).tolist(),
    }
    json.dump(out, open(args.out, "w"))
    print(f"exported {args.out} (input dim {len(out['mu'])}, margin head dropped)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("featurize"); f.add_argument("data_dir"); f.add_argument("out")
    f.add_argument("--jobs", type=int, default=20)
    r = sub.add_parser("featurize_replays"); r.add_argument("dirs", nargs="+")
    r.add_argument("--out", required=True)
    t = sub.add_parser("train"); t.add_argument("npz", nargs="+"); t.add_argument("out")
    t.add_argument("--base24", action="store_true", help="use only v2's 24 features")
    t.add_argument("--noaux", action="store_true", help="disable margin head loss")
    t.add_argument("--lam", type=float, default=0.5)
    t.add_argument("--epochs", type=int, default=40)
    e = sub.add_parser("report"); e.add_argument("npz", nargs="+")
    e.add_argument("--v3", required=True); e.add_argument("--v2", required=True)
    e.add_argument("--extra", nargs="*"); e.add_argument("--srcnames", default="")
    p = sub.add_parser("probe"); p.add_argument("game_dir")
    p.add_argument("--v3", required=True); p.add_argument("--v2", required=True)
    p.add_argument("--n", type=int, default=200)
    x = sub.add_parser("export"); x.add_argument("model"); x.add_argument("out")
    args = ap.parse_args()
    {"featurize": cmd_featurize, "featurize_replays": cmd_featurize_replays,
     "train": cmd_train, "report": cmd_report, "probe": cmd_probe,
     "export": cmd_export}[args.cmd](args)
