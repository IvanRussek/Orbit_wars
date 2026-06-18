"""SUPERVISED-of-ELITE + relpos (NON-RL path to a stronger net; the forum recipe x my arch).

Clone the ACTUAL moves of >=1500 ELITE WINNERS (deliberate curation, not blind, not producer)
into the relpos+comet entity net. The team's BC failed (0.0-0.025) WITHOUT relative geometry +
maybe without winner-only elite curation; this adds both. Pure supervised, no RL.

  python az_elite_relpos.py gen   <replays_dir> <out>          # elite winner moves -> npz (+R)
  python az_elite_relpos.py train <npz> <model.pt> [epochs]    # BC make_net_relpos
  python az_elite_relpos.py gate  <model.pt> [n] [jobs]        # net vs producer (greedy, relpos)
"""
import os, sys, json, glob, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
import az_relpos as RP
from orbital import first_collision, robust_aim

MAXP, IGN = AZ.MAX_P, AZ.IGN


def _labels(planets, av, me, action):
    pmap = {p[0]: p for p in planets}; idx_of = {p[0]: i for i, p in enumerate(planets)}
    chosen = {}
    for l in action or []:
        if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None or l[2] <= 0:
            continue
        kind, pid, _ = first_collision(pmap[l[0]], l[1], l[2], planets, av)
        if kind == "planet" and pid in idx_of:
            chosen[l[0]] = (idx_of[pid], min(1.0, l[2] / max(pmap[l[0]][5], 1.0)))
    Y = np.full(MAXP, IGN, dtype=np.int64); Sz = np.zeros(MAXP, dtype=np.float32); has = False
    for i, p in enumerate(planets[:MAXP]):
        if p[1] == me and p[5] >= 2:
            has = True
            if p[0] in chosen:
                Y[i] = chosen[p[0]][0]; Sz[i] = chosen[p[0]][1]
            else:
                Y[i] = MAXP
    return (Y, Sz) if has else (None, None)


def gen(replays_dir, out):
    meta = json.load(open(os.path.join(replays_dir, "meta.json")))
    Ps, Ms, Gs, Rs, Ys, Ss = [], [], [], [], [], []
    nfiles = 0
    for ep in meta:
        winners = [a for a in ep["agents"] if (a.get("reward") or 0) > 0 and (a.get("updatedScore") or 0) >= 1500]
        if not winners:
            continue
        seat = winners[0].get("index", 0)
        fp = os.path.join(replays_dir, f"{ep['id']}.json")
        if not os.path.exists(fp):
            continue
        try:
            d = json.load(open(fp)); steps = d["steps"]
        except Exception:
            continue
        nfiles += 1
        for t in range(len(steps) - 1):
            try:
                gobs = steps[t][0]["observation"]              # global state
                act = steps[t][seat].get("action") or []        # winner's move
            except Exception:
                continue
            planets = gobs.get("planets", []); fleets = gobs.get("fleets", [])
            if not planets or len(planets) > MAXP:
                continue
            av = gobs.get("angular_velocity", 0.04)
            Y, Sz = _labels(planets, av, seat, act)
            if Y is None:
                continue
            P, M = AZ._planet_feats(planets, seat)
            G = AZ._glob_feats(planets, fleets, seat, t)
            R = RP.compute_R(planets, av, seat,
                             comet_ids=gobs.get("comet_planet_ids"), comets=gobs.get("comets"))
            Ps.append(P); Ms.append(M); Gs.append(G); Rs.append(R); Ys.append(Y); Ss.append(Sz)
    GID = np.arange(len(Ys), dtype=np.int32) // 8
    np.savez_compressed(out + ".npz", P=np.asarray(Ps, np.float32), M=np.asarray(Ms, np.float32),
                        G=np.asarray(Gs, np.float32), R=np.asarray(Rs, np.float32),
                        Y=np.asarray(Ys, np.int64), S=np.asarray(Ss, np.float32),
                        W=np.ones(len(Ys), np.float32), GID=GID)
    Y = np.asarray(Ys); nl = int(((Y >= 0) & (Y < MAXP)).sum()); ns = int((Y != IGN).sum())
    print(f"DONE gen: {nfiles} elite games, {len(Ys)} states, launch {nl}/{ns} ({nl/max(1,ns):.1%}) -> {out}.npz", flush=True)


def train(npz, out, epochs=30, bs=256, lr=3e-4):
    import torch, torch.nn as nn
    d = np.load(npz if npz.endswith(".npz") else npz + ".npz")
    P, M, G, R, Y, S = d["P"], d["M"], d["G"], d["R"], d["Y"], d["S"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = RP.make_net_relpos(torch, nn).to(dev)
    nlaunch = ((Y >= 0) & (Y < MAXP)).sum(); nsrc = (Y != IGN).sum()
    w_pos = float((nsrc - nlaunch) / max(1, nlaunch))
    n = len(Y); idx = np.random.RandomState(0).permutation(n); va = idx[: n // 10]; tr = idx[n // 10:]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    tt = lambda a, i: torch.tensor(a[i]).to(dev)
    print(f"train={len(tr)} val={len(va)} launch_w={w_pos:.1f} dev={dev}", flush=True)
    best = 0.0
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            logits, size, value = net(tt(P, b), tt(M, b), tt(G, b), tt(R, b))
            B, N, C = logits.shape
            yl = torch.tensor(Y[b]).to(dev).reshape(B * N)
            fl = logits.reshape(B * N, C); valid = yl != IGN
            w = torch.where((yl >= 0) & (yl < MAXP), torch.full_like(yl, w_pos, dtype=torch.float32),
                            torch.ones_like(yl, dtype=torch.float32))
            ce = nn.functional.cross_entropy(fl[valid], yl[valid].clamp(min=0), reduction="none")
            loss = (ce * w[valid]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        # val launch/noop acc
        net.eval()
        with torch.no_grad():
            lg, _, _ = net(tt(P, va), tt(M, va), tt(G, va), tt(R, va))
            pred = lg.argmax(-1).cpu().numpy().reshape(-1); yv = Y[va].reshape(-1)
            m = yv != IGN; islaunch = (yv >= 0) & (yv < MAXP)
            la = float((pred[m & islaunch] == yv[m & islaunch]).mean()) if (m & islaunch).sum() else 0.0
            na = float((pred[m & ~islaunch] == yv[m & ~islaunch]).mean()) if (m & ~islaunch).sum() else 0.0
            bal = 0.5 * (la + na)
        print(f"ep{ep}: launch-acc={la:.3f} noop-acc={na:.3f} bal={bal:.3f}", flush=True)
        if bal > best:
            best = bal
            torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()},
                        "cfg": {"d_model": 64, "nhead": 4, "layers": 2}, "relpos": True}, out)
    print(f"saved {out} best bal {best:.3f}", flush=True)


_NET = None; _TORCH = None
def _load(model):
    global _NET, _TORCH
    import torch, torch.nn as nn
    _TORCH = torch; torch.set_grad_enabled(False)
    try: torch.set_num_threads(1)
    except Exception: pass
    d = torch.load(model, map_location="cpu", weights_only=False)
    net = RP.make_net_relpos(torch, nn, **(d.get("cfg") or {})); net.load_state_dict(d["state"]); net.eval()
    _NET = net


def _agent(obs):
    torch = _TORCH
    planets = obs.get("planets", []); fleets = obs.get("fleets", [])
    me = int(obs.get("player", 0)); av = obs.get("angular_velocity", 0.05); n = len(planets)
    if n == 0 or n > MAXP:
        return []
    P, M = AZ._planet_feats(planets, me); G = AZ._glob_feats(planets, fleets, me, int(obs.get("step", 0)))
    R = RP.compute_R(planets, av, me, comet_ids=obs.get("comet_planet_ids"), comets=obs.get("comets"))
    lg, sz, _ = _NET(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0),
                     torch.tensor(G).unsqueeze(0), torch.tensor(R).unsqueeze(0))
    lg = lg[0].numpy(); sz = sz[0].numpy(); moves = []
    nbias = float(os.environ.get("NOOP_BIAS", "0.0"))   # subtract from the NOOP logit -> launch more (fixes greedy NOOP-collapse on 95%-NOOP data)
    for i, p in enumerate(planets[:MAXP]):
        if p[1] != me or p[5] < 2:
            continue
        row = lg[i].copy()
        if nbias != 0.0:
            row[MAXP] -= nbias                          # MAXP index = the appended NOOP logit
        j = int(row.argmax())
        if j >= MAXP or j >= n:
            continue
        ships = min(int(p[5]), max(2, int(round(float(sz[i]) * p[5]))))
        na = robust_aim(p, planets[j], ships, planets, av)
        if na is not None:
            moves.append([p[0], na, ships])
    return moves


def gate(model, n=24, jobs=8):
    _load(model)
    import warnings, contextlib, io, multiprocessing as mp
    warnings.filterwarnings("ignore")
    PROD = os.path.join(HERE, "submissions", "producer_v2s", "main.py")
    def one(seed):
        with contextlib.redirect_stderr(io.StringIO()):
            from kaggle_environments import make
        try:
            env = make("orbit_wars", configuration={"seed": seed}, debug=False)
            env.run([_agent, PROD] if seed % 2 == 0 else [PROD, _agent])
        except Exception:
            return None
        seat = 0 if seed % 2 == 0 else 1
        rew = [s.reward for s in env.steps[-1]]
        b = max(r for k, r in enumerate(rew) if k != seat)
        return 1.0 if rew[seat] > b else (0.5 if rew[seat] == b else 0.0)
    # net agent must run in-process (closure) -> single process is simplest/robust here
    res = [one(2000 + i) for i in range(n)]
    res = [r for r in res if r is not None]
    print(f"\n=== elite-relpos net vs producer_v2s: WR {sum(res)/max(1,len(res)):.3f} ({int(sum(res))}/{len(res)}) ===", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        gen(sys.argv[2], sys.argv[3])
    elif cmd == "train":
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 30)
    elif cmd == "gate":
        gate(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24,
             int(sys.argv[4]) if len(sys.argv) > 4 else 8)
