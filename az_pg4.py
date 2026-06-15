"""az_pg4 = az_pg3 + GAE(lambda) credit assignment (Stage 1 of the gae+league loop).

WHY: az_pg3.py:200 used a TERMINAL Monte-Carlo advantage `2*(W - V) + shape*SH` — every one of a
game's ~400 recorded turns gets the SAME terminal W, so per-decision credit is washed out (the
documented over-commit/self-elimination failure of lg7-9). az_pg4 keeps EVERYTHING in az_pg3
(net, opponent pool, PPO-clip, teacher-KL, value head = P(win) via BCE-to-W) and changes ONLY the
advantage: per-step potential-shaped reward + GAE(lambda) with the value head as the bootstrapped
baseline. Each turn now gets its own TD residual delta_t = r_t + g*V_{t+1} - V_t.

Value head is deliberately kept as P(win) trained BCE-to-terminal-W (interpretable + deployable for a
contested-turn search gate); shaping is small/potential-based so it's a sound GAE baseline.

  python az_pg4.py <init_net.pt> <out_prefix> [iters=80] [eps_per_iter=200] [jobs=48] [seed0=980000]
  env: TEACHER=... OPP="producer_v2s,producer_v2s,producer_v2s,penguin_v1,greedy_v3"
       LEAGUE_FRAC=0.75 KL_C=0.3 ENT_C=0.01 SHAPE=0.3 LR=3e-5 EP_LEN=500 GAMMA=0.997 LAM=0.95
"""
import os, sys, math, random, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train3 as AZ
import sim as S
from orbital import robust_aim

MAXS = 498
_NET = None; _TEA = None; _TORCH = None; _OPP = []


def _load_net(torch, nn, pt):
    d = torch.load(pt, map_location="cpu", weights_only=False)
    net = AZ.make_net(torch, nn, **(d.get("cfg") or {})); net.load_state_dict(d["state"]); net.eval()
    return net


def _init(net_pt, tea_pt, opp_names):
    global _NET, _TEA, _TORCH, _OPP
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


def _score_margin(state, me):
    mine = [p for p in state["planets"] if p[1] == me]
    opps = [p for p in state["planets"] if p[1] >= 0 and p[1] != me]
    ms = sum(p[5] for p in mine) + sum(f[6] for f in state["fleets"] if f[1] == me)
    op = sum(p[5] for p in opps) + sum(f[6] for f in state["fleets"] if f[1] >= 0 and f[1] != me)
    mpr = sum(p[6] for p in mine); opr = sum(p[6] for p in opps)
    return (ms + 10 * len(mine) + 20 * mpr) - (op + 10 * len(opps) + 20 * opr)


def _gen_episode(seed):
    """Returns a list of TRAJECTORIES (one per controlled seat). Each trajectory is a time-ordered
    list of steps; step = (P, M, G, Y, LP, r_step, W). r_step = per-step potential-shaped reward
    (terminal step carries the win/loss R); W = terminal win/loss (for the value-head BCE target)."""
    import contextlib, io
    rng = random.Random(seed * 7919 + 1)
    use_opp = _OPP and (rng.random() < float(os.environ.get("LEAGUE_FRAC", "0.75")))
    opp_name, opp_fn = (_OPP[seed % len(_OPP)] if use_opp else (None, None))
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    av = state["angular_velocity"]
    seats = [0] if opp_fn is not None else [0, 1]
    rec = []                                       # (P,M,G,Y,LP, seat, phi)  in global time order
    temp = float(os.environ.get("GEN_TEMP", "1.0"))
    shape_c = float(os.environ.get("SHAPE", "0.3"))
    gamma = float(os.environ.get("GAMMA", "0.997"))
    for t in range(0, int(os.environ.get("EP_LEN", "500"))):
        if _elim(state, 0) or _elim(state, 1):
            break
        acts = [None, None]
        for pid in range(2):
            if pid in seats:
                lg, sz, _, P, M, G = _fwd(_NET, state["planets"], state["fleets"], pid, t, av)
                mv, Y, LP = _sample_action(lg, sz, state["planets"], pid, av, rng, temp=temp)
                acts[pid] = mv
                if (Y != AZ.IGN).any():
                    phi = max(-1.0, min(1.0, _score_margin(state, pid) / 400.0))
                    rec.append((P, M, G, Y, LP, pid, phi))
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
        steps = [r for r in rec if r[5] == seat]   # rec appended in time order -> already ordered
        T = len(steps)
        traj = []
        for i, (P, M, G, Y, LP, pid, phi) in enumerate(steps):
            if i < T - 1:
                phi_next = steps[i + 1][6]
                r_step = shape_c * (gamma * phi_next - phi)        # potential-based shaping (Ng-form)
            else:
                r_step = Rwin[seat]                                # terminal: pure win/loss (no distortion)
            traj.append((P, M, G, Y, LP, np.float32(r_step), np.float32(Rwin[seat])))
        if traj:
            trajs.append(traj)
    return trajs


def _gen_batch(net_pt, tea_pt, opp_names, n, jobs, seed0):
    """Flatten trajectories CONTIGUOUSLY + return per-trajectory bounds for GAE."""
    from multiprocessing import Pool
    seeds = list(range(seed0, seed0 + n))
    Ps, Ms, Gs, Ys, LPs, Rs, Ws = [], [], [], [], [], [], []
    bounds = []                                    # (start, length) per trajectory
    with Pool(jobs, initializer=_init, initargs=(net_pt, tea_pt, opp_names)) as pool:
        for res in pool.imap_unordered(_gen_episode, seeds, chunksize=2):
            if not res:
                continue
            for traj in res:
                start = len(Ys)
                for (P, M, G, Y, LP, r, w) in traj:
                    Ps.append(P); Ms.append(M); Gs.append(G); Ys.append(Y); LPs.append(LP)
                    Rs.append(r); Ws.append(w)
                bounds.append((start, len(traj)))
    if not Ys:
        return None
    return (np.asarray(Ps, np.float32), np.asarray(Ms, np.float32), np.asarray(Gs, np.float32),
            np.asarray(Ys, np.int64), np.asarray(LPs, np.float32), np.asarray(Rs, np.float32),
            np.asarray(Ws, np.float32), bounds)


def _gae(R_step, V, bounds, gamma, lam):
    """Per-trajectory GAE(lambda). Returns (adv, ret) aligned to the flat arrays."""
    n = len(R_step); adv = np.zeros(n, dtype=np.float32); ret = np.zeros(n, dtype=np.float32)
    for (start, L) in bounds:
        gae = 0.0
        for i in range(L - 1, -1, -1):
            idx = start + i
            v = V[idx]
            v_next = V[start + i + 1] if i < L - 1 else 0.0     # absorbing terminal -> 0
            delta = R_step[idx] + gamma * v_next - v
            gae = delta + gamma * lam * gae
            adv[idx] = gae; ret[idx] = gae + v
    return adv, ret


def train_loop(init_pt, out_prefix, iters, eps_per_iter, jobs, seed0):
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tea_pt = os.environ.get("TEACHER", init_pt)
    opp_names = os.environ.get("OPP", "")
    kl_c = float(os.environ.get("KL_C", "0.3")); ent_c = float(os.environ.get("ENT_C", "0.01"))
    val_c = float(os.environ.get("VAL_C", "0.5")); lr = float(os.environ.get("LR", "3e-5"))
    epochs = int(os.environ.get("EPOCHS", "3")); bs = int(os.environ.get("BS", "512"))
    clip_eps = float(os.environ.get("CLIP", "0.2"))
    gamma = float(os.environ.get("GAMMA", "0.997")); lam = float(os.environ.get("LAM", "0.95"))
    net = _load_net(torch, nn, init_pt).to(dev); net.train()
    teacher = _load_net(torch, nn, tea_pt).to(dev); teacher.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    cur_pt = out_prefix + "_cur.pt"
    cfg0 = torch.load(init_pt, map_location="cpu", weights_only=False).get("cfg") or {"d_model": 64, "nhead": 4, "layers": 2}
    print(f"PG4(GAE): dev={dev} init={init_pt} teacher={tea_pt} opp=[{opp_names}] kl={kl_c} ent={ent_c} "
          f"shape={os.environ.get('SHAPE','0.3')} gamma={gamma} lam={lam} lr={lr} iters={iters} cfg={cfg0}", flush=True)
    for it in range(iters):
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "cfg": cfg0}, cur_pt)
        t0 = time.time()
        batch = _gen_batch(cur_pt, tea_pt, opp_names, eps_per_iter, jobs, seed0 + it * eps_per_iter)
        if batch is None:
            print(f"it{it}: no data", flush=True); continue
        P, M, G, Y, LP, Rstep, W, bounds = batch
        n = len(Y); winrate = float((W >= 1.0).mean()); launchrate = float(((Y >= 0) & (Y < AZ.MAX_P)).mean())
        net.eval()
        with torch.no_grad():
            vb = []
            for i in range(0, n, bs):
                _, _, v = net(torch.tensor(P[i:i+bs]).to(dev), torch.tensor(M[i:i+bs]).to(dev),
                              torch.tensor(G[i:i+bs]).to(dev)); vb.append(v.cpu())
            vbase = torch.cat(vb).numpy()
        adv_np, ret_np = _gae(Rstep, vbase, bounds, gamma, lam)
        adv_raw_std = float(adv_np.std())                       # diagnostic: per-step credit spread
        adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-6)
        tP, tM, tG, tY, tLP, tW, tA = (torch.tensor(P), torch.tensor(M), torch.tensor(G),
                                       torch.tensor(Y), torch.tensor(LP), torch.tensor(W),
                                       torch.tensor(adv_np.astype(np.float32)))
        net.train()
        for ep in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                P_, M_, G_, Y_, OLP_, W_, A_ = (tP[b].to(dev), tM[b].to(dev), tG[b].to(dev),
                                                tY[b].to(dev), tLP[b].to(dev), tW[b].to(dev), tA[b].to(dev))
                logits, size, value = net(P_, M_, G_)
                B, N, C = logits.shape
                logp = torch.log_softmax(logits, dim=-1)
                src = (Y_ != AZ.IGN).float()
                ysrc = Y_.clamp(min=0)
                new_lp = logp.gather(-1, ysrc.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((new_lp - OLP_).clamp(-10, 10))
                a = A_.unsqueeze(1)
                surr = torch.min(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
                pol = -((surr * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                p = torch.softmax(logits, -1); ent = -(p * logp).sum(-1)
                ent = ((ent * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                with torch.no_grad():
                    tlogits, _, _ = teacher(P_, M_, G_); tlogp = torch.log_softmax(tlogits, -1)
                    tp = tlogp.exp()
                kl = (tp * (tlogp - logp)).sum(-1)
                kl = ((kl * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                vloss = nn.functional.binary_cross_entropy(value, W_)
                loss = pol + val_c * vloss - ent_c * ent + kl_c * kl
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                stats = (float(pol.detach()), float(ent.detach()), float(kl.detach()), float(vloss.detach()))
        print(f"it{it}: states={n} trajs={len(bounds)} genWR={winrate:.3f} launch={launchrate:.3f} "
              f"advstd={adv_raw_std:.3f} pol={stats[0]:.3f} ent={stats[1]:.3f} kl={stats[2]:.3f} v={stats[3]:.3f} "
              f"{time.time()-t0:.0f}s", flush=True)
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "iter": it, "cfg": cfg0},
                   out_prefix + f"_it{it}.pt")
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "cfg": cfg0}, out_prefix + ".pt")
    print("DONE ->", out_prefix + ".pt", flush=True)


if __name__ == "__main__":
    init_pt = sys.argv[1]; out_prefix = sys.argv[2]
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    eps = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 48
    seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 980000
    train_loop(init_pt, out_prefix, iters, eps, jobs, seed0)
