"""RL league PPO = az_pg3 retrofit with the RL_RECIPE core (the gold climb from a BC warm-start).

Fixes vs pg3 (the measured failure substrate):
  W2 (terminal-MC -> brittle over-commit): GAE(lambda) over per-step rewards + bootstrapped value.
  W1 (self-play orthogonal to beating producer): LEAGUE = producer(+penguin) IN the pool + own-ckpt
     FIFO snapshots, so "beat producer" is in the gradient and we don't cycle.
  cfg: read from the warm-start ckpt (pg3 hardcoded d64/4/2 -> broke scaled nets).
  KL-to-BC anchor (decays) guards against passivity/forgetting while RL pulls above the clone.

  python rl_league.py <init_net.pt> <out_prefix> [iters=200] [eps=256] [jobs=160] [seed0=990000]
  env: OPP="producer_v2s,penguin_v1" SELF_FRAC=0.25 KL_C=0.1 KL_DECAY=0.97 ENT_C=0.01 SHAPE=0.1
       GAMMA=0.997 LAM=0.95 LR=1e-4 EP_LEN=500 SNAP_EVERY=4 LEAGUE_MAX=8 EPOCHS=2 BS=1024
"""
import os, sys, math, random, time, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root: az_train3/sim/orbital/az_actor3
import az_train3 as AZ
import sim as S
from orbital import robust_aim

MAXS = 498
_NET = None; _TORCH = None; _OPP = []; _SNAPS = []; _CFG = {}


def _load_net(torch, nn, pt):
    d = torch.load(pt, map_location="cpu", weights_only=False)
    cfg = d.get("cfg") or {}
    net = AZ.make_net(torch, nn, **cfg); net.load_state_dict(d["state"]); net.eval()
    return net, cfg


def _init(net_pt, opp_names, snap_paths):
    global _NET, _TORCH, _OPP, _SNAPS, _CFG
    import torch, torch.nn as nn
    _TORCH = torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    _NET, _CFG = _load_net(torch, nn, net_pt)
    _OPP = []
    import importlib.util
    for name in [x for x in opp_names.split(",") if x]:
        try:
            sp = importlib.util.spec_from_file_location("opp_" + name,
                    os.path.join(HERE, "submissions", name, "main.py"))
            m = importlib.util.module_from_spec(sp); sys.modules["opp_" + name] = m
            sp.loader.exec_module(m); _OPP.append(("prod:" + name, m.agent))
        except Exception as e:
            print("opp load fail", name, e, flush=True)
    _SNAPS = []
    for p in snap_paths:
        try:
            n, _ = _load_net(torch, nn, p); _SNAPS.append(("snap:" + os.path.basename(p), n))
        except Exception:
            pass


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state.get("initial_planets", [])],
            "comets": state.get("comets", []), "comet_planet_ids": list(state.get("comet_planet_ids", [])),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state.get("next_fleet_id", 0),
            "step": state.get("step", 0), "player": pid, "episode_steps": MAXS, "remainingOverageTime": 2.0}


def _fwd(net, planets, fleets, me, step, av):
    torch = _TORCH
    P, M = AZ._planet_feats(planets, fleets, me, av); G = AZ._glob_feats(planets, fleets, me, step)
    logits, size, value = net(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0),
                              torch.tensor(G).unsqueeze(0))
    return logits[0].numpy(), size[0].numpy(), float(value[0]), P, M, G


def _sample_action(logits, size, planets, me, av, rng, temp=1.0, greedy=False):
    n = len(planets); Y = np.full(AZ.MAX_P, AZ.IGN, dtype=np.int64); LP = np.zeros(AZ.MAX_P, dtype=np.float32); moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        row = logits[i].astype(np.float64)
        r = row - row.max(); pr = np.exp(r); pr = pr / pr.sum()
        if greedy:
            j = int(row.argmax())
        else:
            r2 = (row / max(temp, 1e-3)); r2 = r2 - r2.max()
            prs = np.exp(r2); prs = prs / prs.sum()
            j = int(rng.choices(range(len(row)), weights=prs)[0])
        Y[i] = j; LP[i] = float(np.log(pr[j] + 1e-12))
        if j >= n or j == AZ.MAX_P:
            continue
        tgt = planets[j]
        ships = min(int(p[5]), max(2, int(round(float(size[i]) * p[5]))))
        na = robust_aim(p, tgt, ships, planets, av)
        if na is not None:
            moves.append([p[0], na, ships])
    return moves, Y, LP


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _phi(state, me):
    mine = [p for p in state["planets"] if p[1] == me]
    opps = [p for p in state["planets"] if p[1] >= 0 and p[1] != me]
    ms = sum(p[5] for p in mine) + sum(f[6] for f in state["fleets"] if f[1] == me)
    op = sum(p[5] for p in opps) + sum(f[6] for f in state["fleets"] if f[1] >= 0 and f[1] != me)
    mpr = sum(p[6] for p in mine); opr = sum(p[6] for p in opps)
    raw = (ms + 10 * len(mine) + 20 * mpr) - (op + 10 * len(opps) + 20 * opr)
    return max(-1.0, min(1.0, raw / 400.0))


def _opp_act(entry, state, pid, av, rng):
    kind, obj = entry[0], entry[1]
    if kind.startswith("prod:"):
        try:
            return obj(_obs(state, pid)) or []
        except Exception:
            return []
    lg, sz, _, _, _, _ = _fwd(obj, state["planets"], state["fleets"], pid, state.get("step", 0), av)
    mv, _, _ = _sample_action(lg, sz, state["planets"], pid, av, rng, greedy=True)
    return mv


def _gen_episode(seed):
    import contextlib, io
    rng = random.Random(seed * 7919 + 1)
    gamma = float(os.environ.get("GAMMA", "0.997")); lam = float(os.environ.get("LAM", "0.95"))
    shape = float(os.environ.get("SHAPE", "0.1"))
    league = _OPP + _SNAPS
    use_opp = league and (rng.random() > float(os.environ.get("SELF_FRAC", "0.25")))
    if use_opp:
        w = [3.0 if e[0].startswith("prod:") else 1.0 for e in league]   # PFSP-lite: producers up-weighted
        entry = rng.choices(league, weights=w)[0]
    else:
        entry = None
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    av = state["angular_velocity"]
    learner_seats = [0] if entry is not None else [0, 1]
    traj = {s: [] for s in learner_seats}
    temp = float(os.environ.get("GEN_TEMP", "1.0"))
    for t in range(0, int(os.environ.get("EP_LEN", "500"))):
        if _elim(state, 0) or _elim(state, 1):
            break
        acts = [None, None]
        for pid in range(2):
            if pid in learner_seats:
                lg, sz, v, P, M, G = _fwd(_NET, state["planets"], state["fleets"], pid, t, av)
                mv, Y, LP = _sample_action(lg, sz, state["planets"], pid, av, rng, temp=temp)
                acts[pid] = mv
                if (Y != AZ.IGN).any():
                    traj[pid].append([P, M, G, Y, LP, v, _phi(state, pid)])
            else:
                acts[pid] = _opp_act(entry, state, pid, av, rng)
        S.step(state, acts, 2)

    def term(me):
        if _elim(state, me): return 0.0
        if _elim(state, 1 - me): return 1.0
        ph = _phi(state, me)
        return 1.0 if ph > 0 else (0.5 if ph == 0 else 0.0)

    out = []
    for seat in learner_seats:
        tr = traj[seat]
        if not tr:
            continue
        R = term(seat); phi_term = _phi(state, seat)
        T = len(tr); adv = np.zeros(T, np.float32); lastgae = 0.0
        for t in reversed(range(T)):
            v_t = tr[t][5]; phi_t = tr[t][6]
            v_next = tr[t + 1][5] if t + 1 < T else 0.0
            phi_next = tr[t + 1][6] if t + 1 < T else phi_term
            r_t = shape * (gamma * phi_next - phi_t) + (R if t == T - 1 else 0.0)
            delta = r_t + gamma * v_next - v_t
            lastgae = delta + gamma * lam * lastgae
            adv[t] = lastgae
        for t in range(T):
            P, M, G, Y, LP, v_t, _ = tr[t]
            ret = float(adv[t] + v_t)
            out.append((P, M, G, Y, LP, np.float32(adv[t]), np.float32(max(0.0, min(1.0, ret)))))
    return out


def _gen_batch(net_pt, opp_names, snaps, n, jobs, seed0):
    from multiprocessing import Pool
    seeds = list(range(seed0, seed0 + n))
    cols = [[] for _ in range(7)]
    with Pool(jobs, initializer=_init, initargs=(net_pt, opp_names, snaps)) as pool:
        for res in pool.imap_unordered(_gen_episode, seeds, chunksize=2):
            if not res:
                continue
            for rowi in res:
                for c in range(7):
                    cols[c].append(rowi[c])
    if not cols[0]:
        return None
    return (np.asarray(cols[0], np.float32), np.asarray(cols[1], np.float32), np.asarray(cols[2], np.float32),
            np.asarray(cols[3], np.int64), np.asarray(cols[4], np.float32), np.asarray(cols[5], np.float32),
            np.asarray(cols[6], np.float32))


def train_loop(init_pt, out_prefix, iters, eps_per_iter, jobs, seed0):
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tea_pt = os.environ.get("TEACHER", init_pt); opp_names = os.environ.get("OPP", "producer_v2s")
    kl_c0 = float(os.environ.get("KL_C", "0.1")); kl_decay = float(os.environ.get("KL_DECAY", "0.98"))
    kl_floor = float(os.environ.get("KL_FLOOR", "0.03"))   # never let the BC anchor decay to 0 (the collapse fix)
    ent_c = float(os.environ.get("ENT_C", "0.05")); val_c = float(os.environ.get("VAL_C", "0.5"))  # ent 0.05 = Lin Myat Ko
    lr = float(os.environ.get("LR", "3e-5")); epochs = int(os.environ.get("EPOCHS", "2"))  # lr 3e-5 = Lin Myat Ko proven
    # Curriculum (Lux/Toad-Brigade recipe): short games first then extend; dense score-diff shaping
    # early then anneal to the sparse terminal +/-1 objective. EP_LEN/SHAPE are set per-iter into the
    # env so each fresh worker Pool picks them up.
    ep_min = int(os.environ.get("EP_MIN", "150")); ep_max = int(os.environ.get("EP_MAX", "500"))
    ep_grow = int(os.environ.get("EP_GROW", "10")); shape0 = float(os.environ.get("SHAPE", "0.1"))
    shape_anneal = int(os.environ.get("SHAPE_ANNEAL", "60"))
    bs = int(os.environ.get("BS", "1024")); clip_eps = float(os.environ.get("CLIP", "0.2"))
    snap_every = int(os.environ.get("SNAP_EVERY", "4")); league_max = int(os.environ.get("LEAGUE_MAX", "8"))
    snapdir = out_prefix + "_snaps"; os.makedirs(snapdir, exist_ok=True)
    net, cfg = _load_net(torch, nn, init_pt); net = net.to(dev); net.train()
    teacher, _ = _load_net(torch, nn, tea_pt); teacher = teacher.to(dev); teacher.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-5)
    cur_pt = out_prefix + "_cur.pt"
    save = lambda path, extra={}: torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()},
                                              "cfg": cfg, **extra}, path)
    print(f"RL-league: dev={dev} cfg={cfg} init={init_pt} opp=[{opp_names}] kl0={kl_c0} kl_floor={kl_floor} "
          f"ent={ent_c} lr={lr} curriculum=ep[{ep_min}->{ep_max}/+{ep_grow}] shape={shape0}@anneal{shape_anneal} "
          f"gamma={os.environ.get('GAMMA','0.997')} lam={os.environ.get('LAM','0.95')} iters={iters}", flush=True)
    for it in range(iters):
        save(cur_pt)
        snaps = sorted(glob.glob(os.path.join(snapdir, "*.pt")))[-league_max:]
        kl_c = max(kl_floor, kl_c0 * (kl_decay ** it))
        os.environ["EP_LEN"] = str(min(ep_max, ep_min + it * ep_grow))
        os.environ["SHAPE"] = str(round(shape0 * max(0.0, 1.0 - it / max(1, shape_anneal)), 5))
        t0 = time.time()
        batch = _gen_batch(cur_pt, opp_names, snaps, eps_per_iter, jobs, seed0 + it * eps_per_iter)
        if batch is None:
            print(f"it{it}: no data", flush=True); continue
        P, M, G, Y, LP, ADV, RET = batch
        n = len(Y); launchrate = float(((Y >= 0) & (Y < AZ.MAX_P)).mean())
        adv = (ADV - ADV.mean()) / (ADV.std() + 1e-6)
        tP, tM, tG, tY, tLP, tA, tR = (torch.tensor(P), torch.tensor(M), torch.tensor(G), torch.tensor(Y),
                                       torch.tensor(LP), torch.tensor(adv.astype(np.float32)), torch.tensor(RET))
        net.train(); stats = (0, 0, 0, 0); bad = False
        for ep in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                P_, M_, G_, Y_, OLP_, A_, R_ = (tP[b].to(dev), tM[b].to(dev), tG[b].to(dev), tY[b].to(dev),
                                                tLP[b].to(dev), tA[b].to(dev), tR[b].to(dev))
                logits, size, value = net(P_, M_, G_)
                logp = torch.log_softmax(logits.float(), dim=-1)
                src = (Y_ != AZ.IGN).float(); ysrc = Y_.clamp(min=0)
                new_lp = logp.gather(-1, ysrc.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((new_lp - OLP_).clamp(-4, 4))
                a = A_.unsqueeze(1)
                surr = torch.min(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
                pol = -((surr * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                ent = -((logp.exp() * logp).sum(-1) * src).sum(1) / src.sum(1).clamp(min=1)
                ent = ent.mean()
                with torch.no_grad():
                    tlogits, _, _ = teacher(P_, M_, G_); tlogp = torch.log_softmax(tlogits.float(), -1)
                kl = ((tlogp.exp() * (tlogp - logp)).sum(-1) * src).sum(1) / src.sum(1).clamp(min=1)
                kl = kl.mean()
                vloss = nn.functional.smooth_l1_loss(value.float(), R_)
                loss = pol + val_c * vloss - ent_c * ent + kl_c * kl
                opt.zero_grad()
                if not torch.isfinite(loss):
                    bad = True; continue
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), float(os.environ.get("GRAD_CLIP", "0.5")))
                if not torch.isfinite(gn):
                    bad = True; continue
                opt.step()
                stats = (float(pol.detach()), float(ent.detach()), float(kl.detach()), float(vloss.detach()))
        net_finite = all(torch.isfinite(p).all() for p in net.parameters())
        if not net_finite:
            net.load_state_dict(_load_net(torch, nn, cur_pt)[0].state_dict())
            for pg in opt.param_groups:
                pg["lr"] *= 0.7
            print(f"it{it}: net NaN -> reverted to snapshot, lr*0.7", flush=True)
            continue
        # bad batches (if any) were skipped before opt.step; net is finite -> keep the good steps.
        with torch.no_grad():
            vb = []
            for i in range(0, n, bs):
                _, _, v = net(tP[i:i+bs].to(dev), tM[i:i+bs].to(dev), tG[i:i+bs].to(dev)); vb.append(v.cpu())
            vpred = torch.cat(vb).numpy()
        ev = 1.0 - np.var(RET - vpred) / (np.var(RET) + 1e-8)
        print(f"it{it}: states={n} launch={launchrate:.3f} adv_std={ADV.std():.3f} ev={ev:.3f} "
              f"pol={stats[0]:.3f} ent={stats[1]:.3f} kl={stats[2]:.3f} v={stats[3]:.3f} klc={kl_c:.3f} "
              f"{time.time()-t0:.0f}s", flush=True)
        save(out_prefix + f"_it{it}.pt", {"iter": it})
        if snap_every and (it + 1) % snap_every == 0:
            save(os.path.join(snapdir, f"snap_it{it:04d}.pt"))
    save(out_prefix + ".pt")
    print("DONE ->", out_prefix + ".pt", flush=True)


if __name__ == "__main__":
    init_pt = sys.argv[1]; out_prefix = sys.argv[2]
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    eps = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 160
    seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 990000
    train_loop(init_pt, out_prefix, iters, eps, jobs, seed0)
