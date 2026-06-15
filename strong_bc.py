"""STRONG-BC: distill the actual moves of >=1500-rated players (scraped replay JSONs) into the fast
policy net. R1 (most direct route to beating 1500 = imitate 1500). Reuses jake_policy featurization
1:1 with policy_bc; reads Kaggle episode JSONs (steps[t][seat].observation + .action), av from obs,
full-tuple fleets directly (state_from_obs-compatible). Parallel over files.

  .venv/bin/python strong_bc.py build <replays_dir> <npz_prefix> [max_games=0] [hold_keep=1.0] [jobs=80]
  .venv/bin/python strong_bc.py train <npz_prefix> <model.pt>      # = jake_policy.train
"""
import os, sys, glob, json, math, random
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jake_policy as JP
from orbital import first_collision

_HOLD_KEEP = 1.0


def _featurize_replay(fp):
    """one scraped JSON -> (G, C, Y, Sz) arrays for both >=1500 seats. me = owner of action's
    from-planets (robust to seat-relative obs); HOLD groups subsampled by _HOLD_KEEP."""
    try:
        j = json.load(open(fp))
    except Exception:
        return None
    steps = j.get("steps") or []
    if len(steps) < 10:
        return None
    rng = random.Random(hash(fp) & 0xffffffff)
    players = len(steps[0])
    Gl, Cl, Yl, Sl = [], [], [], []
    for t, step in enumerate(steps):
        for seat in range(players):
            cell = step[seat] if seat < len(step) else None
            if not cell:
                continue
            obs = cell.get("observation") or {}
            planets = obs.get("planets")
            if not planets:
                continue
            planets = [list(p) for p in planets]
            fleets = [list(f) for f in (obs.get("fleets") or [])]
            av = obs.get("angular_velocity", 0.035)
            act = cell.get("action") or []
            pmap = {p[0]: p for p in planets}
            # me = owner of the launching planets (absolute). fallback obs.player / seat.
            me = obs.get("player", seat)
            fr_owners = [pmap[l[0]][1] for l in act
                         if isinstance(l, (list, tuple)) and len(l) >= 3 and pmap.get(l[0]) is not None]
            if fr_owners:
                me = max(set(fr_owners), key=fr_owners.count)
            chosen = {}
            for l in act:
                if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None:
                    continue
                if pmap[l[0]][1] != me:
                    continue
                kind, pid, eta = first_collision(pmap[l[0]], l[1], l[2], planets, av)
                if kind == "planet":
                    frac = min(1.0, l[2] / max(pmap[l[0]][5], 1.0))
                    chosen[l[0]] = (pid, frac)
            mine = [p for p in planets if p[1] == me]
            if not mine:
                continue
            gf = JP._glob_feats(planets, fleets, me, t)
            press = JP._pressure_map(planets, me)
            opps = [p for p in planets if p[1] >= 0 and p[1] != me]
            oc = ((sum(p[2] for p in opps) / len(opps), sum(p[3] for p in opps) / len(opps))
                  if opps else (50.0, 50.0))
            mc = (sum(p[2] for p in mine) / len(mine), sum(p[3] for p in mine) / len(mine))
            for src in mine:
                if src[5] < 2:
                    continue
                is_launch = src[0] in chosen
                if not is_launch and rng.random() > _HOLD_KEEP:
                    continue
                cands = [p for p in planets if p[0] != src[0]][:JP.MAX_T]
                cm = np.zeros((JP.MAX_T, JP.N_CAND_F), dtype=np.float16)
                label = JP.MAX_T; size = 0.0
                for ci, tgt in enumerate(cands):
                    cm[ci] = JP._cand_feats(src, tgt, me, oc, mc, press)
                    if is_launch and chosen[src[0]][0] == tgt[0]:
                        label = ci; size = chosen[src[0]][1]
                Gl.append(gf); Cl.append(cm); Yl.append(label); Sl.append(size)
    if not Yl:
        return None
    return (np.asarray(Gl, dtype=np.float16), np.asarray(Cl, dtype=np.float16),
            np.asarray(Yl, dtype=np.int16), np.asarray(Sl, dtype=np.float16))


def build(replays_dir, out_prefix, max_games=0, hold_keep=1.0, jobs=80):
    global _HOLD_KEEP
    _HOLD_KEEP = hold_keep
    files = sorted(f for f in glob.glob(os.path.join(replays_dir, "*.json")) if "meta" not in f)
    if max_games:
        files = files[:max_games]
    print(f"parsing {len(files)} replays, hold_keep={hold_keep}, jobs={jobs}", flush=True)
    Gs, Cs, Ys, Ss, GIDS = [], [], [], [], []
    with Pool(jobs, initializer=_init_pool, initargs=(hold_keep,)) as pool:
        for gid, res in enumerate(pool.imap_unordered(_featurize_replay, files, chunksize=4)):
            if res is None:
                continue
            G, C, Y, Sz = res
            Gs.append(G); Cs.append(C); Ys.append(Y); Ss.append(Sz)
            GIDS.append(np.full(len(Y), gid, dtype=np.int32))
            if (gid + 1) % 200 == 0:
                tot = sum(len(y) for y in Ys)
                print(f"  {gid+1}/{len(files)} games, {tot} groups", flush=True)
    G = np.concatenate(Gs); C = np.concatenate(Cs); Y = np.concatenate(Ys)
    S = np.concatenate(Ss); GIDS = np.concatenate(GIDS)
    np.savez_compressed(out_prefix + ".npz", G=G, C=C, Y=Y, S=S, GIDS=GIDS)
    nl = int((Y < JP.MAX_T).sum())
    print(f"games={len(Gs)} groups={len(Y)} launches={nl} ({nl/max(1,len(Y)):.1%}) -> {out_prefix}.npz",
          flush=True)


def _init_pool(hold_keep):
    global _HOLD_KEEP
    _HOLD_KEEP = hold_keep


def train_lowmem(prefix, out, epochs=25, bs=4096):
    """Like jake_policy.train but GPU-mem-safe on a SHARED 16GB GPU: train+val tensors stay on CPU,
    every forward (train AND val) runs in minibatches moved to GPU. Same Net/loss/metric."""
    import torch
    import torch.nn as nn
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    d = np.load(prefix + ".npz")
    G, C, Y, S, GIDS = (d["G"].astype(np.float32), d["C"].astype(np.float32),
                        d["Y"].astype(np.int64), d["S"].astype(np.float32), d["GIDS"])
    games = np.unique(GIDS); rng = np.random.RandomState(0); rng.shuffle(games)
    va_games = set(games[: max(1, len(games) // 10)].tolist())
    va = np.isin(GIDS, list(va_games)); tr = ~va
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    MT = JP.MAX_T

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.cand = nn.Sequential(nn.Linear(JP.N_CAND_F + JP.N_GLOB_F, 96), nn.ReLU(),
                                      nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 1))
            self.noop = nn.Sequential(nn.Linear(JP.N_GLOB_F, 64), nn.ReLU(), nn.Linear(64, 1))
            self.size = nn.Sequential(nn.Linear(JP.N_CAND_F + JP.N_GLOB_F, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, g, c):
            B, T, F = c.shape
            gx = g.unsqueeze(1).expand(B, T, g.shape[-1])
            x = torch.cat([c, gx], -1)
            logits = self.cand(x).squeeze(-1)
            mask = (c.abs().sum(-1) == 0)
            logits = logits.masked_fill(mask, -1e9)
            noop = self.noop(g)
            return torch.cat([logits, noop], -1), self.size(x).squeeze(-1)

    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-5)
    Gt = torch.tensor(G[tr]); Ct = torch.tensor(C[tr]); Yt = torch.tensor(Y[tr]); St = torch.tensor(S[tr])
    Gv = torch.tensor(G[va]); Cv = torch.tensor(C[va]); Yv = torch.tensor(Y[va])  # CPU
    w_pos = float((Y[tr] == MT).sum() / max(1, (Y[tr] < MT).sum()))
    print(f"train groups={len(Yt)} val={len(Yv)} pos_weight={w_pos:.1f} dev={dev}", flush=True)
    best = (0.0, None)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Yt)); tot = 0.0
        for i in range(0, len(Yt), bs):
            b = perm[i:i + bs]
            g = Gt[b].to(dev); c = Ct[b].to(dev); y = Yt[b].to(dev); sz = St[b].to(dev)
            opt.zero_grad()
            logits, size_pred = net(g, c)
            w = torch.where(y < MT, torch.full_like(y, w_pos, dtype=torch.float32),
                            torch.ones_like(y, dtype=torch.float32))
            ce = nn.functional.cross_entropy(logits, y, reduction="none")
            loss = (ce * w).mean()
            launch = y < MT
            if bool(launch.any()):
                sp = size_pred[torch.arange(len(y), device=dev)[launch], y[launch]]
                loss = loss + 0.3 * nn.functional.mse_loss(torch.sigmoid(sp), sz[launch])
            loss.backward(); opt.step(); tot += float(loss) * len(b)
        net.eval(); cl = cn = nl = nn_ = 0
        with torch.no_grad():
            for i in range(0, len(Yv), bs):
                g = Gv[i:i + bs].to(dev); c = Cv[i:i + bs].to(dev); y = Yv[i:i + bs].to(dev)
                pred = net(g, c)[0].argmax(-1)
                lm = y < MT
                cl += int((pred[lm] == y[lm]).sum()); nl += int(lm.sum())
                cn += int((pred[~lm] == MT).sum()); nn_ += int((~lm).sum())
        acc_l = cl / max(1, nl); acc_n = cn / max(1, nn_); bal = 0.5 * (acc_l + acc_n)
        print(f"ep{ep}: loss={tot/len(Yt):.4f} launch-acc={acc_l:.3f} noop-acc={acc_n:.3f} bal={bal:.3f}", flush=True)
        if bal > best[0]:
            best = (bal, {k: v.cpu().clone() for k, v in net.state_dict().items()})
    torch.save({"bal": best[0], "state": best[1]}, out)
    print("saved", out, "best bal", best[0], flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2], sys.argv[3],
              int(sys.argv[4]) if len(sys.argv) > 4 else 0,
              float(sys.argv[5]) if len(sys.argv) > 5 else 1.0,
              int(sys.argv[6]) if len(sys.argv) > 6 else 80)
    elif cmd == "train":
        train_lowmem(sys.argv[2], sys.argv[3])
    elif cmd == "all":
        build(sys.argv[2], sys.argv[3])
        JP.train(sys.argv[3], sys.argv[3] + ".pt")
