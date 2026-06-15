"""
Single-teacher imitation of Jake Will (rank 1): per-source target policy.

For every (state, owned planet) of the teacher we emit one training group:
candidates = all alive planets (target softmax) + NOOP. Label = the planet the
teacher actually launched at this turn from this source (via exact
first_collision alignment of action[t+1] with obs[t]), or NOOP. A size head
learns ships/garrison fraction on launch rows.

Differences vs the failed 727-era BC: ONE teacher (no distribution soup),
correct action alignment, target-decoder (not per-pair Bernoulli), candidate
features built with everything learned about this game (pressure, floors-ish
quantities, production geometry), game-level validation split.

  python jake_policy.py build <replay_dir> <out_npz_prefix>
  python jake_policy.py train <npz_prefix> <model.pt>
  python jake_policy.py export <model.pt> <out.json>
"""
import json, os, sys, math, glob, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orbital import first_collision, crosses_sun

MAX_T = 40          # candidate slots (planets); pad/truncate
N_CAND_F = 14       # per-candidate features
N_GLOB_F = 10       # global features


def _glob_feats(planets, fleets, me, step):
    mine = [p for p in planets if p[1] == me]
    opps = [p for p in planets if p[1] >= 0 and p[1] != me]
    neut = [p for p in planets if p[1] == -1]
    myfl = sum(f[6] for f in fleets if f[1] == me)
    opfl = sum(f[6] for f in fleets if f[1] >= 0 and f[1] != me)
    ms = sum(p[5] for p in mine) + myfl
    os_ = sum(p[5] for p in opps) + opfl
    return [
        step / 500.0, len(mine), len(opps), len(neut),
        ms / 1000.0, os_ / 1000.0, ms / max(os_, 1.0),
        sum(p[6] if len(p) > 6 else 1 for p in mine) / 50.0,
        sum(p[6] if len(p) > 6 else 1 for p in opps) / 50.0,
        myfl / max(ms, 1.0),
    ]


def _cand_feats(src, tgt, me, opp_centroid, my_centroid, pressure):
    dx, dy = tgt[2] - src[2], tgt[3] - src[3]
    dist = math.hypot(dx, dy)
    own = 1.0 if tgt[1] == me else 0.0
    enemy = 1.0 if (tgt[1] >= 0 and tgt[1] != me) else 0.0
    neut = 1.0 if tgt[1] == -1 else 0.0
    prod = tgt[6] if len(tgt) > 6 else 1.0
    return [
        dist / 100.0, src[5] / 200.0, tgt[5] / 200.0, prod / 5.0,
        own, enemy, neut,
        math.hypot(tgt[2] - opp_centroid[0], tgt[3] - opp_centroid[1]) / 100.0,
        math.hypot(tgt[2] - my_centroid[0], tgt[3] - my_centroid[1]) / 100.0,
        pressure.get(tgt[0], 0.0) / 200.0,
        pressure.get(src[0], 0.0) / 200.0,
        1.0 if crosses_sun(src[2], src[3], tgt[2], tgt[3]) else 0.0,
        (tgt[5] + 1.0) / max(src[5], 1.0),       # needed/have ratio
        min(dist / 3.0, 35.0) / 35.0,             # crude eta
    ]


def _pressure_map(planets, me):
    out = {}
    for p in planets:
        acc = 0.0
        for q in planets:
            if q[1] >= 0 and q[1] != me and q[0] != p[0]:
                d = math.hypot(q[2] - p[2], q[3] - p[3])
                acc += q[5] * max(0.0, 1.0 - d / 60.0)
        out[p[0]] = acc
    return out


def build(replay_dir, out_prefix):
    meta = json.load(open(os.path.join(replay_dir, "meta.json")))
    G, C, Y, S, GIDS = [], [], [], [], []   # glob, cand-matrix, target-label, size-label, game id
    n_games = 0
    for gi, m in enumerate(meta):
        fp = os.path.join(replay_dir, f"{m['id']}.json")
        if not os.path.exists(fp):
            continue
        rep = json.load(open(fp))
        steps = rep["steps"]
        if len(steps[0]) != 2:
            continue                                  # 2p first; 4p later
        seat = None
        for i, a in enumerate(m["agents"]):
            if a.get("submissionId") == m["target_sub"]:
                seat = a.get("index", i)
        if seat is None:
            continue
        av = steps[0][0]["observation"].get("angular_velocity", 0.05)
        n_games += 1
        for t in range(len(steps) - 1):
            board = steps[t][0]["observation"]
            planets = board.get("planets", [])
            fleets = board.get("fleets", [])
            pmap = {p[0]: p for p in planets}
            acts = steps[t + 1][seat].get("action") or []
            chosen = {}                               # src_id -> (tgt_id, frac)
            for l in acts:
                if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None:
                    continue
                kind, pid, eta = first_collision(pmap[l[0]], l[1], l[2], planets, av)
                if kind == "planet":
                    frac = min(1.0, l[2] / max(pmap[l[0]][5], 1.0))
                    chosen[l[0]] = (pid, frac)
            gf = _glob_feats(planets, fleets, seat, t)
            press = _pressure_map(planets, seat)
            opps = [p for p in planets if p[1] >= 0 and p[1] != seat]
            mine = [p for p in planets if p[1] == seat]
            oc = ((sum(p[2] for p in opps) / len(opps), sum(p[3] for p in opps) / len(opps))
                  if opps else (50.0, 50.0))
            mc = ((sum(p[2] for p in mine) / len(mine), sum(p[3] for p in mine) / len(mine))
                  if mine else (50.0, 50.0))
            for src in mine:
                if src[5] < 2:
                    continue
                cands = [p for p in planets if p[0] != src[0]][:MAX_T]
                cm = np.zeros((MAX_T, N_CAND_F), dtype=np.float16)
                label = MAX_T                          # NOOP index = MAX_T
                size = 0.0
                for ci, tgt in enumerate(cands):
                    cm[ci] = _cand_feats(src, tgt, seat, oc, mc, press)
                    if src[0] in chosen and chosen[src[0]][0] == tgt[0]:
                        label = ci
                        size = chosen[src[0]][1]
                G.append(gf); C.append(cm); Y.append(label); S.append(size); GIDS.append(gi)
    G = np.asarray(G, dtype=np.float16)
    C = np.asarray(C, dtype=np.float16)
    Y = np.asarray(Y, dtype=np.int16)
    S = np.asarray(S, dtype=np.float16)
    GIDS = np.asarray(GIDS, dtype=np.int32)
    np.savez_compressed(out_prefix + ".npz", G=G, C=C, Y=Y, S=S, GIDS=GIDS)
    n_launch = int((Y < MAX_T).sum())
    print(f"games={n_games} groups={len(Y)} launches={n_launch} ({n_launch/max(1,len(Y)):.1%}) -> {out_prefix}.npz")


def train(prefix, out):
    import torch
    import torch.nn as nn
    d = np.load(prefix + ".npz")
    G, C, Y, S, GIDS = (d["G"].astype(np.float32), d["C"].astype(np.float32),
                        d["Y"].astype(np.int64), d["S"].astype(np.float32), d["GIDS"])
    games = np.unique(GIDS)
    rng = np.random.RandomState(0)
    rng.shuffle(games)
    va_games = set(games[: max(1, len(games) // 10)].tolist())
    va = np.isin(GIDS, list(va_games))
    tr = ~va
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.cand = nn.Sequential(nn.Linear(N_CAND_F + N_GLOB_F, 96), nn.ReLU(),
                                      nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 1))
            self.noop = nn.Sequential(nn.Linear(N_GLOB_F, 64), nn.ReLU(), nn.Linear(64, 1))
            self.size = nn.Sequential(nn.Linear(N_CAND_F + N_GLOB_F, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, g, c):
            B, T, F = c.shape
            gx = g.unsqueeze(1).expand(B, T, g.shape[-1])
            x = torch.cat([c, gx], -1)
            logits = self.cand(x).squeeze(-1)                       # [B, T]
            mask = (c.abs().sum(-1) == 0)
            logits = logits.masked_fill(mask, -1e9)
            noop = self.noop(g)                                      # [B, 1]
            return torch.cat([logits, noop], -1), self.size(x).squeeze(-1)

    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-5)
    Gt = torch.tensor(G[tr]); Ct = torch.tensor(C[tr]); Yt = torch.tensor(Y[tr]); St = torch.tensor(S[tr])
    Gv = torch.tensor(G[va], device=dev); Cv = torch.tensor(C[va], device=dev)
    Yv = torch.tensor(Y[va], device=dev); Sv = torch.tensor(S[va], device=dev)
    # class weight: launches are ~5-10% of groups — upweight to balance
    w_pos = float((Y[tr] == MAX_T).sum() / max(1, (Y[tr] < MAX_T).sum()))
    print(f"train groups={len(Yt)} val={len(Yv)} pos_weight={w_pos:.1f} dev={dev}")
    bs = 4096
    best = (0.0, None)
    for ep in range(25):
        net.train()
        perm = torch.randperm(len(Yt))
        tot = 0.0
        for i in range(0, len(Yt), bs):
            b = perm[i:i + bs]
            g = Gt[b].to(dev); c = Ct[b].to(dev); y = Yt[b].to(dev); sz = St[b].to(dev)
            opt.zero_grad()
            logits, size_pred = net(g, c)
            w = torch.where(y < MAX_T, torch.full_like(y, w_pos, dtype=torch.float32),
                            torch.ones_like(y, dtype=torch.float32))
            ce = nn.functional.cross_entropy(logits, y, reduction="none")
            loss = (ce * w).mean()
            launch = y < MAX_T
            if bool(launch.any()):
                sp = size_pred[torch.arange(len(y), device=dev)[launch], y[launch]]
                loss = loss + 0.3 * nn.functional.mse_loss(torch.sigmoid(sp), sz[launch])
            loss.backward(); opt.step()
            tot += float(loss) * len(b)
        net.eval()
        with torch.no_grad():
            logits, _ = net(Gv, Cv)
            pred = logits.argmax(-1)
            launch_mask = Yv < MAX_T
            acc_l = float((pred[launch_mask] == Yv[launch_mask]).float().mean()) if bool(launch_mask.any()) else 0.0
            acc_n = float((pred[~launch_mask] == MAX_T).float().mean())
            bal = 0.5 * (acc_l + acc_n)
        print(f"ep{ep}: loss={tot/len(Yt):.4f} val launch-acc={acc_l:.3f} noop-acc={acc_n:.3f} bal={bal:.3f}", flush=True)
        if bal > best[0]:
            best = (bal, {k: v.cpu().clone() for k, v in net.state_dict().items()})
    import torch as _t
    _t.save({"bal": best[0], "state": best[1]}, out)
    print("saved", out, "best bal", best[0])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2], sys.argv[3])
    elif cmd == "train":
        train(sys.argv[2], sys.argv[3])
