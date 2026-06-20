"""az_pg5_relpos = az_pg5 (GAE + curriculum-PFSP league) on the RELPOS/COMET net (az_relpos.make_net_relpos).

Same curriculum-PFSP loop as az_pg5, but the policy/value net is the relative-attention-bias
net from az_relpos: forward takes an extra pair tensor R [B,N,N,RF] from compute_R, carrying
feasibility (solve_intercept reach) + comet life/capturability that absolute per-planet features
can't express. The warm-start loads the absolute-feature BC net non-strictly (strict=False) so the
relpos-only params (wq/wk/rel/...) initialize fresh while the shared encoder/heads transfer.

  python az_pg5_relpos.py <init.pt> <out_prefix> [iters=60] [eps=200] [jobs=48] [seed0=982000]
  env: TEACHER=... OPP="penguin_v1,producer_v2s" LEAGUE_FRAC=0.85 KL_C=0.3 KL_FLOOR=0.05 SHAPE=0.3
       LR=3e-5 EP_LEN=500 GAMMA=0.997 LAM=0.95 WR_EMA=0.3 PFSP_FLOOR=0.05
"""
import os, sys, math, random, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train3 as AZ
import az_relpos as RP
import sim as S
from orbital import robust_aim

MAXS = 498
_NET = None; _TEA = None; _TORCH = None; _OPP = []; _WEIGHTS = None


def _load_net(torch, nn, pt):
    d = torch.load(pt, map_location="cpu", weights_only=False)
    net = RP.make_net_relpos(torch, nn, **(d.get("cfg") or {}), pf=AZ.PF, gf=AZ.GF)
    net.load_state_dict(d["state"], strict=False); net.eval()
    return net


def _init(net_pt, tea_pt, opp_names, weights_str):
    global _NET, _TEA, _TORCH, _OPP, _WEIGHTS
    import torch, torch.nn as nn
    _TORCH = torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    _NET = _load_net(torch, nn, net_pt)
    _OPP = []
    import importlib.util
    for name in [x for x in opp_names.split(",") if x]:
        try:
            sp = importlib.util.spec_from_file_location("opp_" + name,
                    os.path.join(HERE, "submissions", name, "main.py"))
            m = importlib.util.module_from_spec(sp); sys.modules["opp_" + name] = m
            sp.loader.exec_module(m); _OPP.append((name, m.agent))
        except Exception as e:
            print("opp load fail", name, e, flush=True)
    w = [float(x) for x in weights_str.split(",")] if weights_str else [1.0] * len(_OPP)
    _WEIGHTS = w[:len(_OPP)] if len(w) >= len(_OPP) else [1.0] * len(_OPP)


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state.get("initial_planets", [])],
            "comets": state.get("comets", []), "comet_planet_ids": list(state.get("comet_planet_ids", [])),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state.get("next_fleet_id", 0),
            "step": state.get("step", 0), "player": pid, "episode_steps": MAXS, "remainingOverageTime": 2.0}


def _fwd(net, state, me, step, av):
    torch = _TORCH
    planets, fleets = state["planets"], state["fleets"]
    P, M = AZ._planet_feats(planets, fleets, me, av); G = AZ._glob_feats(planets, fleets, me, step)
    R = RP.compute_R(planets, av, me, max_p=AZ.MAX_P, comet_ids=state.get("comet_planet_ids", []),
                     comets=state.get("comets", []), fleets=fleets)
    logits, size, value = net(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0),
                              torch.tensor(G).unsqueeze(0), torch.tensor(R).unsqueeze(0))
    return logits[0].numpy(), size[0].numpy(), float(value[0]), P, M, G, R


def _sample_action(logits, size, planets, me, av, rng, temp=1.0):
    n = len(planets); Y = np.full(AZ.MAX_P, AZ.IGN, dtype=np.int64); LP = np.zeros(AZ.MAX_P, dtype=np.float32); moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        row = logits[i].astype(np.float64)
        r = row - row.max(); pr = np.exp(r); pr = pr / pr.sum()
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


def _score_margin(state, me):
    mine = [p for p in state["planets"] if p[1] == me]
    opps = [p for p in state["planets"] if p[1] >= 0 and p[1] != me]
    ms = sum(p[5] for p in mine) + sum(f[6] for f in state["fleets"] if f[1] == me)
    op = sum(p[5] for p in opps) + sum(f[6] for f in state["fleets"] if f[1] >= 0 and f[1] != me)
    mpr = sum(p[6] for p in mine); opr = sum(p[6] for p in opps)
    return (ms + 10 * len(mine) + 20 * mpr) - (op + 10 * len(opps) + 20 * opr)


def _gen_episode(seed):
    """Returns (trajectories, opp_idx, reward0) — opp sampled by curriculum-PFSP weights."""
    import contextlib, io
    rng = random.Random(seed * 7919 + 1)
    league = bool(_OPP) and (rng.random() < float(os.environ.get("LEAGUE_FRAC", "0.85")))
    if league:
        opp_idx = rng.choices(range(len(_OPP)), weights=_WEIGHTS)[0]
        opp_fn = _OPP[opp_idx][1]
    else:
        opp_idx = -1; opp_fn = None                            # -1 = self-play
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    av = state["angular_velocity"]
    seats = [0] if opp_fn is not None else [0, 1]
    rec = []
    temp = float(os.environ.get("GEN_TEMP", "1.0"))
    shape_c = float(os.environ.get("SHAPE", "0.3"))
    gamma = float(os.environ.get("GAMMA", "0.997"))
    for t in range(0, int(os.environ.get("EP_LEN", "500"))):
        if _elim(state, 0) or _elim(state, 1):
            break
        acts = [None, None]
        for pid in range(2):
            if pid in seats:
                lg, sz, _, P, M, G, R = _fwd(_NET, state, pid, t, av)
                mv, Y, LP = _sample_action(lg, sz, state["planets"], pid, av, rng, temp=temp)
                acts[pid] = mv
                if (Y != AZ.IGN).any():
                    phi = max(-1.0, min(1.0, _score_margin(state, pid) / 400.0))
                    rec.append((P, M, G, R, Y, LP, pid, phi))
            else:
                try:
                    acts[pid] = opp_fn(_obs(state, pid)) or []
                except Exception:
                    acts[pid] = []
        S.step(state, acts, 2)

    def reward(me):
        if _elim(state, me): return 0.0
        if _elim(state, 1 - me): return 1.0
        m = _score_margin(state, me)
        return 1.0 if m > 0 else (0.5 if m == 0 else 0.0)

    Rwin = {s: reward(s) for s in seats}
    trajs = []
    for seat in seats:
        steps = [r for r in rec if r[6] == seat]
        T = len(steps)
        traj = []
        for i, (P, M, G, R, Y, LP, pid, phi) in enumerate(steps):
            if i < T - 1:
                r_step = shape_c * (gamma * steps[i + 1][7] - phi)
            else:
                r_step = Rwin[seat]
            traj.append((P, M, G, R, Y, LP, np.float32(r_step), np.float32(Rwin[seat])))
        if traj:
            trajs.append(traj)
    return (trajs, opp_idx, float(Rwin.get(0, 0.5)))


def _gen_batch(net_pt, tea_pt, opp_names, weights_str, n, jobs, seed0, n_opp):
    from multiprocessing import Pool
    seeds = list(range(seed0, seed0 + n))
    Ps, Ms, Gs, Rs_, Ys, LPs, Rs, Ws = [], [], [], [], [], [], [], []
    bounds = []
    opp_r = [0.0] * n_opp; opp_n = [0] * n_opp                 # per-opp sum-reward, games
    with Pool(jobs, initializer=_init, initargs=(net_pt, tea_pt, opp_names, weights_str)) as pool:
        for res in pool.imap_unordered(_gen_episode, seeds, chunksize=2):
            if not res:
                continue
            trajs, opp_idx, r0 = res
            if opp_idx >= 0:
                opp_r[opp_idx] += r0; opp_n[opp_idx] += 1
            for traj in trajs:
                start = len(Ys)
                for (P, M, G, R, Y, LP, r, w) in traj:
                    Ps.append(P); Ms.append(M); Gs.append(G); Rs_.append(R); Ys.append(Y); LPs.append(LP)
                    Rs.append(r); Ws.append(w)
                bounds.append((start, len(traj)))
    if not Ys:
        return None
    return (np.asarray(Ps, np.float32), np.asarray(Ms, np.float32), np.asarray(Gs, np.float32),
            np.asarray(Rs_, np.float32), np.asarray(Ys, np.int64), np.asarray(LPs, np.float32),
            np.asarray(Rs, np.float32), np.asarray(Ws, np.float32), bounds, opp_r, opp_n)


def _gae(R_step, V, bounds, gamma, lam):
    n = len(R_step); adv = np.zeros(n, dtype=np.float32); ret = np.zeros(n, dtype=np.float32)
    for (start, L) in bounds:
        gae = 0.0
        for i in range(L - 1, -1, -1):
            idx = start + i; v = V[idx]
            v_next = V[start + i + 1] if i < L - 1 else 0.0
            delta = R_step[idx] + gamma * v_next - v
            gae = delta + gamma * lam * gae
            adv[idx] = gae; ret[idx] = gae + v
    return adv, ret


def train_loop(init_pt, out_prefix, iters, eps_per_iter, jobs, seed0):
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tea_pt = os.environ.get("TEACHER", init_pt)
    opp_names = os.environ.get("OPP", "penguin_v1,producer_v2s")
    opp_list = [x for x in opp_names.split(",") if x]; n_opp = len(opp_list)
    kl_c = float(os.environ.get("KL_C", "0.3")); ent_c = float(os.environ.get("ENT_C", "0.01"))
    kl_c = max(float(os.environ.get("KL_FLOOR", "0.05")), kl_c)
    val_c = float(os.environ.get("VAL_C", "0.5")); lr = float(os.environ.get("LR", "3e-5"))
    epochs = int(os.environ.get("EPOCHS", "3")); bs = int(os.environ.get("BS", "512"))
    clip_eps = float(os.environ.get("CLIP", "0.2"))
    gamma = float(os.environ.get("GAMMA", "0.997")); lam = float(os.environ.get("LAM", "0.95"))
    ema = float(os.environ.get("WR_EMA", "0.3")); floor = float(os.environ.get("PFSP_FLOOR", "0.05"))
    net = _load_net(torch, nn, init_pt).to(dev); net.train()
    teacher = _load_net(torch, nn, tea_pt).to(dev); teacher.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    cur_pt = out_prefix + "_cur.pt"
    cfg0 = torch.load(init_pt, map_location="cpu", weights_only=False).get("cfg") or {"d_model": 64, "nhead": 4, "layers": 2}
    wr = [0.5] * n_opp                                          # EMA win-rate per opponent
    print(f"PG5-RELPOS(GAE+curriculum-PFSP): dev={dev} opp={opp_list} kl={kl_c} shape={os.environ.get('SHAPE','0.3')} "
          f"gamma={gamma} lam={lam} lr={lr} iters={iters} cfg={cfg0}", flush=True)
    for it in range(iters):
        # curriculum-PFSP weights: w = WR*(1-WR) + floor  (focus on the ~even frontier)
        weights = [max(1e-4, wr[i] * (1.0 - wr[i]) + floor) for i in range(n_opp)]
        wsum = sum(weights); weights = [w / wsum for w in weights]
        weights_str = ",".join("%.4f" % w for w in weights)
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "cfg": cfg0}, cur_pt)
        t0 = time.time()
        batch = _gen_batch(cur_pt, tea_pt, opp_names, weights_str, eps_per_iter, jobs, seed0 + it * eps_per_iter, n_opp)
        if batch is None:
            print(f"it{it}: no data", flush=True); continue
        P, M, G, Rpair, Y, LP, Rstep, W, bounds, opp_r, opp_n = batch
        for i in range(n_opp):
            if opp_n[i] > 0:
                wr[i] = (1 - ema) * wr[i] + ema * (opp_r[i] / opp_n[i])
        n = len(Y); launchrate = float(((Y >= 0) & (Y < AZ.MAX_P)).mean())
        net.eval()
        with torch.no_grad():
            vb = []
            for i in range(0, n, bs):
                _, _, v = net(torch.tensor(P[i:i+bs]).to(dev), torch.tensor(M[i:i+bs]).to(dev),
                              torch.tensor(G[i:i+bs]).to(dev), torch.tensor(Rpair[i:i+bs]).to(dev))
                vb.append(v.cpu())
            vbase = torch.cat(vb).numpy()
        adv_np, _ = _gae(Rstep, vbase, bounds, gamma, lam)
        adv_std = float(adv_np.std())
        adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-6)
        tP, tM, tG, tRp, tY, tLP, tW, tA = (torch.tensor(P), torch.tensor(M), torch.tensor(G),
                                            torch.tensor(Rpair), torch.tensor(Y), torch.tensor(LP),
                                            torch.tensor(W), torch.tensor(adv_np.astype(np.float32)))
        net.train()
        for ep in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                P_, M_, G_, Rp_, Y_, OLP_, W_, A_ = (tP[b].to(dev), tM[b].to(dev), tG[b].to(dev),
                                                     tRp[b].to(dev), tY[b].to(dev), tLP[b].to(dev),
                                                     tW[b].to(dev), tA[b].to(dev))
                logits, size, value = net(P_, M_, G_, Rp_)
                logp = torch.log_softmax(logits, dim=-1)
                src = (Y_ != AZ.IGN).float(); ysrc = Y_.clamp(min=0)
                new_lp = logp.gather(-1, ysrc.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((new_lp - OLP_).clamp(-10, 10))
                a = A_.unsqueeze(1)
                surr = torch.min(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
                pol = -((surr * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                p = torch.softmax(logits, -1); ent = -(p * logp).sum(-1)
                ent = ((ent * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                with torch.no_grad():
                    tlogits, _, _ = teacher(P_, M_, G_, Rp_); tlogp = torch.log_softmax(tlogits, -1); tp = tlogp.exp()
                kl = (tp * (tlogp - logp)).sum(-1)
                kl = ((kl * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                vloss = nn.functional.binary_cross_entropy(value, W_)
                loss = pol + val_c * vloss - ent_c * ent + kl_c * kl
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                stats = (float(pol.detach()), float(ent.detach()), float(kl.detach()), float(vloss.detach()))
        wrstr = " ".join("%s=%.2f(n%d)" % (opp_list[i], wr[i], opp_n[i]) for i in range(n_opp))
        print(f"it{it}: states={n} launch={launchrate:.3f} advstd={adv_std:.3f} | WR[{wrstr}] | "
              f"pol={stats[0]:.3f} kl={stats[2]:.3f} v={stats[3]:.3f} {time.time()-t0:.0f}s", flush=True)
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "iter": it, "cfg": cfg0},
                   out_prefix + f"_it{it}.pt")
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "cfg": cfg0}, out_prefix + ".pt")
    print("DONE ->", out_prefix + ".pt", flush=True)


if __name__ == "__main__":
    init_pt = sys.argv[1]; out_prefix = sys.argv[2]
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    eps = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 48
    seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 982000
    train_loop(init_pt, out_prefix, iters, eps, jobs, seed0)
