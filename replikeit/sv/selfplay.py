"""Self-play PPO from a BC base (the Rudenko gold path: strong BC -> self-play -> climb above the field).

Warm-start from a trained BCPolicy (e.g. bc_V3_d256, composite 0.70). Seat-0 = the training net (actions
sampled + recorded); seat-1 = a LAGGED snapshot (co-improving) OR, with prob LEAGUE_P, the producer
(differently-behaving strong teacher -> pulls gradients, the fix for pure-self-play orthogonality).
Reward = sign(score_margin)*sqrt(|score_margin|)/SCALE (Rudenko's top-10 reward) + small potential shaping.
PPO-clip + GAE + KL-anchor to the BC base (so it improves without forgetting) + entropy.

Uses the SAME v3 featurizer + BCPolicy + robust_aim as the BC pipeline (FEAT_V via env).
  python -m replikeit.sv.selfplay <init_ckpt> <out_prefix> [iters] [games] [jobs]
env: LEAGUE_P OPP KL_C ENT_C LR LAG_EVERY GATE_EVERY EP_LEN SCALE TEMP SHAPE
"""
from __future__ import annotations
import os, sys, time, copy, random, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch, torch.nn as nn
import sim as S
from orbital import robust_aim
from replikeit.sv.features import featurize, P_MAX
from replikeit.sv.model import BCPolicy

IGN = -100
_NET = None; _LAG = None; _PROD = None; _TORCH = None


def _load_bc(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = BCPolicy(**ck["cfg"])
    m.load_state_dict(ck["state"], strict=False)  # BC ckpts lack value_head -> fresh critic
    m.eval()
    return m, ck["cfg"]


def _load_producer():
    import importlib.util
    opp = os.environ.get("OPP", "safar1")
    pp = os.path.join(ROOT, "opponents", opp + ".py")
    subdir = None
    if not os.path.exists(pp):
        # multi-file submission bot (e.g. hsearch_v1 = strong search teacher):
        # load submissions/<opp>/main.py with its dir on sys.path so sibling deps
        # (_cruxsim, _cruxorb, producer_core, value_mlp_v3.json) resolve.
        cand = os.path.join(ROOT, "submissions", opp, "main.py")
        if os.path.exists(cand):
            pp, subdir = cand, os.path.dirname(cand)
        else:
            return None
    if subdir and subdir not in sys.path:
        sys.path.insert(0, subdir)
    modname = "opp_" + opp.replace("-", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(modname, pp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod   # register BEFORE exec so dataclasses/typing resolve their own module
    spec.loader.exec_module(mod)
    return mod


def _init(init_pt, lag_pt):
    global _NET, _LAG, _PROD, _TORCH
    import torch as T
    T.set_grad_enabled(False); T.set_num_threads(1)
    _TORCH = T
    _NET, _ = _load_bc(init_pt)
    _LAG, _ = _load_bc(lag_pt)
    _PROD = _load_producer() if float(os.environ.get("LEAGUE_P", "0")) > 0 else None


def _pc(planets, fleets, me):
    mx = me
    for p in planets:
        if len(p) >= 2 and int(p[0]) >= 0 and int(p[1]) >= 0:
            mx = max(mx, int(p[1]))
    return 4 if mx >= 2 else 2


def _fwd(net, state, me, pc, with_value=False):
    ft = featurize({**state, "player": me}, me, pc)
    t = _TORCH.tensor(ft["tokens"]).unsqueeze(0)
    pm = _TORCH.tensor(ft["pmask"]).unsqueeze(0)
    g = _TORCH.tensor(ft["gvec"]).unsqueeze(0)
    if with_value:
        logits, frac, value = net(t, pm, g, return_value=True)
        return logits[0], frac[0], ft, float(value[0])
    logits, frac = net(t, pm, g)
    return logits[0], frac[0], ft


def _sample(logits, frac, ft, state, me, av, ms, rng, temp=1.0):
    """Sample a target per source; build moves + record per-source choice Y + log-prob."""
    smask = ft["smask"]; pid = ft["pid"]; planets = state["planets"]
    by_id = {int(p[0]): p for p in planets if int(p[0]) >= 0}
    logp = _TORCH.log_softmax(logits / temp, -1)
    probs = _TORCH.softmax(logits / temp, -1)
    Y = np.full(P_MAX, IGN, dtype=np.int64); lp = 0.0; moves = []
    for i in range(P_MAX):
        if not smask[i]:
            continue
        c = int(_TORCH.multinomial(probs[i], 1).item())
        Y[i] = c; lp += float(logp[i, c])
        if c >= P_MAX:
            continue
        sid = int(pid[i]); tid = int(pid[c])
        if tid < 0 or tid == sid:
            continue
        src = by_id.get(sid); tgt = by_id.get(tid)
        if src is None or tgt is None or int(src[5]) < 1:
            continue
        avail = int(src[5]); f = float(frac[i].item())
        ships = max(1, min(avail, int(round(max(0.05, f) * avail))))
        angle = robust_aim(src, tgt, ships, planets, av, ms)
        if angle is not None:
            moves.append([sid, float(angle), ships])
    return moves, Y, lp


def _prod_move(state, me):
    pc = _pc(state["planets"], state["fleets"], me)
    obs = {**state, "player": me, "episode_steps": 500}
    try:
        if hasattr(_PROD, "agent"):
            return _PROD.agent(obs)
        if hasattr(_PROD, "act"):
            return _PROD.act(obs)
    except Exception:
        return []
    return []


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _margin(state, me):
    sc = S.score(state, 2)
    return float(sc[me] - sc[1 - me])


def _gen_episode(seed):
    import contextlib, io
    rng = random.Random(seed * 7919 + 1)
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    av = state["angular_velocity"]; ms = 6.0; rec = []
    temp = float(os.environ.get("TEMP", "1.0")); shape_c = float(os.environ.get("SHAPE", "0.3"))
    gamma = float(os.environ.get("GAMMA", "0.997")); scale = float(os.environ.get("SCALE", "20"))
    use_prod = _PROD is not None and rng.random() < float(os.environ.get("LEAGUE_P", "0"))
    for t in range(int(os.environ.get("EP_LEN", "300"))):
        if _elim(state, 0) or _elim(state, 1):
            break
        pc = _pc(state["planets"], state["fleets"], 0)
        lg, fr, ft, val = _fwd(_NET, state, 0, pc, with_value=True)
        a0, Y, lp = _sample(lg, fr, ft, state, 0, av, ms, rng, temp)
        if (Y != IGN).any():
            m = _margin(state, 0)
            phi = max(-1.0, min(1.0, (abs(m) ** 0.5) * (1.0 if m >= 0 else -1.0) / scale))
            rec.append((ft["tokens"], ft["pmask"], ft["gvec"], Y, lp, phi, val))
        if use_prod:
            a1 = _prod_move(state, 1)
        else:
            lg1, fr1, ft1 = _fwd(_LAG, state, 1, pc)
            a1, _, _ = _sample(lg1, fr1, ft1, state, 1, av, ms, rng, float(os.environ.get("LAG_TEMP", "0.8")))
        S.step(state, [a0, a1], 2)

    # terminal reward in [-1,1] (win/draw/loss) to match the tanh value head
    if _elim(state, 0):
        R = -1.0
    elif _elim(state, 1):
        R = 1.0
    else:
        m = _margin(state, 0); R = 1.0 if m > 0 else (0.0 if m == 0 else -1.0)
    # TURN_PEN: small per-turn cost -> incentivize winning FAST instead of dragging the
    # game to pump score margin (the sqrt-margin shaping over-rewards infinite score growth).
    # Keep it << 2/EP_LEN so a fast win still beats a slow loss (else the net learns to die early).
    turn_pen = float(os.environ.get("TURN_PEN", "0"))
    T = len(rec); traj = []
    for i, (tok, pm, gv, Y, lp, phi, val) in enumerate(rec):
        r_step = (shape_c * (gamma * rec[i + 1][5] - phi) - turn_pen) if i < T - 1 else R
        traj.append((tok, pm, gv, Y, lp, np.float32(r_step), np.float32(val)))
    return ([traj] if traj else [], float(R))


def _gen_batch(net_pt, lag_pt, n, jobs, seed0):
    from multiprocessing import Pool
    seeds = list(range(seed0, seed0 + n))
    Tk, Pm, Gv, Ys, LP, Rs, Vs = [], [], [], [], [], [], []; bounds = []; rsum = 0.0; rn = 0
    with Pool(jobs, initializer=_init, initargs=(net_pt, lag_pt)) as pool:
        for res in pool.imap_unordered(_gen_episode, seeds, chunksize=2):
            if not res:
                continue
            trajs, r0 = res; rsum += r0; rn += 1
            for traj in trajs:
                start = len(Ys)
                for (tok, pm, gv, Y, lp, r, v) in traj:
                    Tk.append(tok); Pm.append(pm); Gv.append(gv); Ys.append(Y)
                    LP.append(lp); Rs.append(r); Vs.append(v)
                bounds.append((start, len(traj)))
    if not Ys:
        return None
    return (np.stack(Tk), np.stack(Pm), np.stack(Gv), np.asarray(Ys, np.int64),
            np.asarray(LP, np.float32), np.asarray(Rs, np.float32),
            np.asarray(Vs, np.float32), bounds, rsum, rn)


def _gae(R, V, bounds, gamma, lam):
    n = len(R); adv = np.zeros(n, np.float32)
    for (s, L) in bounds:
        g = 0.0
        for i in range(L - 1, -1, -1):
            idx = s + i; vn = V[s + i + 1] if i < L - 1 else 0.0
            d = R[idx] + gamma * vn - V[idx]; g = d + gamma * lam * g; adv[idx] = g
    return adv


def train_loop(init_pt, out_prefix, iters, n_games, jobs, seed0=424000):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kl_c = float(os.environ.get("KL_C", "0.05")); ent_c = float(os.environ.get("ENT_C", "0.01"))
    lr = float(os.environ.get("LR", "1e-4")); clip = 0.2
    gamma = float(os.environ.get("GAMMA", "0.997")); lam = 0.95
    epochs = int(os.environ.get("EPOCHS", "3")); bs = int(os.environ.get("BS", "256"))
    lag_every = int(os.environ.get("LAG_EVERY", "4")); pol_scale = float(os.environ.get("POL_SCALE", "1.0"))
    net, cfg = _load_bc(init_pt); net = net.to(dev); net.train()
    teacher, _ = _load_bc(init_pt); teacher = teacher.to(dev); teacher.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    cur = out_prefix + "_cur.pt"; lag = out_prefix + "_lag.pt"
    torch.save({"state": net.state_dict(), "cfg": cfg}, lag)
    print(f"SELFPLAY: dev={dev} kl={kl_c} ent={ent_c} lr={lr} lag_every={lag_every} cfg={cfg}", flush=True)
    for it in range(iters):
        torch.save({"state": net.state_dict(), "cfg": cfg}, cur)
        t0 = time.time()
        batch = _gen_batch(cur, lag, n_games, jobs, seed0 + it * n_games)
        if batch is None:
            print(f"it{it}: no data", flush=True); continue
        Tk, Pm, Gv, Y, LP, R, V, bounds, rsum, rn = batch
        wr = (rsum / max(1, rn) + 1.0) / 2.0; n = len(Y)   # R in [-1,1] -> ~winrate
        launch = float(((Y >= 0) & (Y < P_MAX)).mean())
        # GAE(lambda) bootstrapped on the rollout value head: state-conditioned
        # baseline + 21-tick effective horizon -> fixes the state-blind MC baseline
        # (scalar batch-mean) that systematically miscredited by game outcome.
        adv = _gae(R, V, bounds, gamma, lam)
        ret = adv + V                                       # lambda-return = value target
        ev = 1.0 - float(np.var(ret - V) / (np.var(ret) + 1e-8))  # critic explained-variance
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)       # normalize advantages only
        tT, tP, tG, tY, tLP, tA, tR = (torch.tensor(Tk), torch.tensor(Pm), torch.tensor(Gv),
                                       torch.tensor(Y), torch.tensor(LP), torch.tensor(adv),
                                       torch.tensor(ret))
        vf_c = float(os.environ.get("VF_C", "0.5"))
        net.train(); st = (0, 0, 0, 0)
        for ep in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                T_, P_, G_, Y_, OLP, A_, R_ = (tT[b].to(dev), tP[b].to(dev), tG[b].to(dev),
                                               tY[b].to(dev), tLP[b].to(dev), tA[b].to(dev),
                                               tR[b].to(dev))
                logits, _, value = net(T_, P_, G_, return_value=True)
                logp = torch.log_softmax(logits, -1)
                src = (Y_ != IGN).float(); ysrc = Y_.clamp(min=0)
                new_lp = (logp.gather(-1, ysrc.unsqueeze(-1)).squeeze(-1) * src).sum(1)
                old = (OLP)  # per-turn sum recorded
                ratio = torch.exp((new_lp - old).clamp(-3, 3))
                surr = torch.min(ratio * A_, torch.clamp(ratio, 1 - clip, 1 + clip) * A_)
                surr = torch.where(A_ < 0, torch.max(surr, 3.0 * A_), surr)
                pol = -surr.mean()
                pp = torch.softmax(logits, -1); ent = -((pp * logp).sum(-1) * src).sum(1).mean()
                with torch.no_grad():
                    tl, _ = teacher(T_, P_, G_); tlp = torch.log_softmax(tl, -1); tp = tlp.exp()
                kl = (((tp * (tlp - logp)).sum(-1)) * src).sum(1).mean()
                vloss = torch.nn.functional.smooth_l1_loss(value, R_.clamp(-1, 1))
                if not torch.isfinite(vloss):
                    vloss = value.new_zeros(())
                loss = pol_scale * pol - ent_c * ent + kl_c * kl + vf_c * vloss
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                st = (float(pol.detach()), float(ent.detach()), float(kl.detach()), float(vloss.detach()))
        if (it + 1) % lag_every == 0:
            torch.save({"state": net.state_dict(), "cfg": cfg}, lag)
        torch.save({"state": net.state_dict(), "cfg": cfg}, out_prefix + ".pt")
        print(f"it{it}: states={n} launch={launch:.3f} WR_lag={wr:.3f} | pol={st[0]:.3f} ent={st[1]:.3f} "
              f"kl={st[2]:.3f} vl={st[3]:.3f} ev={ev:+.2f} {time.time()-t0:.0f}s", flush=True)
    print("DONE ->", out_prefix + ".pt", flush=True)


if __name__ == "__main__":
    init = sys.argv[1]; out = sys.argv[2]
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    games = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    train_loop(init, out, iters, games, jobs)
