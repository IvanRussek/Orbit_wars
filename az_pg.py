"""POLICY-GRADIENT self-play for the board-aware actor (the RL branch, 2026-06-14).

Different from az_selfplay.py (ExIt = distill search labels, which STALLED): this is a direct
A2C policy gradient on self-play / league games. Recipe adapted from Isaiah Pressman's PUBLIC
Lux AI 2021 playbook (IMPALA-style PG + frozen-teacher KL + greedy deploy) -- NOT his private
Orbit Wars bot. Architecture stays our ENTITY-ATTENTION net (az_train.AZNet) -- the right
inductive bias for Orbit Wars' continuous planet-set (conv is a Lux grid-ism; we don't use it).

Modifications vs vanilla PG (the levers that fix the AZ stall = self-play local optimum + league
elimination):
  - FROZEN TEACHER KL: KL(pi || gen0) keeps the policy on the strong-replay manifold (anti-collapse).
  - DIVERSE LEAGUE: opponent rotates over {frozen-self-gen, producer, vickimar, ...} so hoarding/
    passivity IS punished (pure self-play hoards -> passivity unpunished -> stall).
  - ENTROPY bonus + value baseline + (optional) margin shaping for variance.
  - GREEDY inference at deploy (no MCTS -> deployable, ~one forward/turn).

  python az_pg.py <init_net.pt> <out_prefix> [iters=40] [eps_per_iter=160] [jobs=40] [seed0=600000]
  env: TEACHER=models/az_gen0.pt  OPP="producer_v2s,penguin_v1"  KL_C=0.5 ENT_C=0.01 SHAPE=0.0
"""
import os, sys, copy, math, random, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_train as AZ
import sim as S
from orbital import solve_intercept, first_collision, robust_aim

MAXS = 498
_NET = None; _TEA = None; _TORCH = None; _OPP = []; _CFG = {}

# ---------- generation side (CPU workers) ----------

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


def _fwd(net, planets, fleets, me, step):
    torch = _TORCH
    P, M = AZ._planet_feats(planets, me); G = AZ._glob_feats(planets, fleets, me, step)
    logits, size, value = net(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0),
                              torch.tensor(G).unsqueeze(0))
    return logits[0].numpy(), size[0].numpy(), float(value[0]), P, M, G


def _sample_action(logits, size, planets, me, av, rng, temp=1.0, greedy=False):
    """For each valid source planet, sample a target (or NOOP). Returns (moves, Y[MAX_P], LP[MAX_P])
    where Y[i] = sampled target idx (0..N-1 planet, MAX_P=NOOP, IGN if not a valid source),
    LP[i] = log-prob of the sampled target under the generating policy (for PPO ratio)."""
    n = len(planets); Y = np.full(AZ.MAX_P, AZ.IGN, dtype=np.int64); LP = np.zeros(AZ.MAX_P, dtype=np.float32); moves = []
    for i, p in enumerate(planets[:AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        row = logits[i].astype(np.float64)                       # [MAX_P+1]; invalid tgts already -1e9
        r = row - row.max(); pr = np.exp(r); pr = pr / pr.sum()  # softmax (temp=1 for honest logp)
        if greedy:
            j = int(row.argmax())
        else:
            r2 = (row / max(temp, 1e-3)); r2 = r2 - r2.max()
            prs = np.exp(r2); prs = prs / prs.sum()
            j = int(rng.choices(range(len(row)), weights=prs)[0])
        Y[i] = j; LP[i] = float(np.log(pr[j] + 1e-12))
        if j >= n or j == AZ.MAX_P:                              # NOOP (or padded slot) -> no launch
            continue
        tgt = planets[j]
        ships = min(int(p[5]), max(2, int(round(float(size[i]) * p[5]))))
        na = robust_aim(p, tgt, ships, planets, av)   # 99.9% land-rate -> clean RL reward signal (was 76.5%)
        if na is not None:
            moves.append([p[0], na, ships])
    return moves, Y, LP


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _score_margin(state, me):
    ms = sum(p[5] for p in state["planets"] if p[1] == me) + sum(f[6] for f in state["fleets"] if f[1] == me)
    op = sum(p[5] for p in state["planets"] if p[1] >= 0 and p[1] != me) + \
         sum(f[6] for f in state["fleets"] if f[1] >= 0 and f[1] != me)
    mp = sum(1 for p in state["planets"] if p[1] == me); opp = sum(1 for p in state["planets"] if p[1] >= 0 and p[1] != me)
    return (ms + 10 * mp) - (op + 10 * opp)


def _gen_episode(seed):
    """Play one game; AZ samples actions. League: AZ=seat0 vs rotated opp=seat1 (label seat0 only).
    Self-play (no opp): both seats AZ, label both. Returns list of (P,M,G,Y,seat) + terminal reward."""
    import contextlib, io
    rng = random.Random(seed * 7919 + 1)
    use_opp = _OPP and (rng.random() < float(os.environ.get("LEAGUE_FRAC", "0.6")))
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
    rec = []                                                     # (P,M,G,Y,LP,seat)
    temp = float(os.environ.get("GEN_TEMP", "1.0"))
    for t in range(0, int(os.environ.get("EP_LEN", "260"))):
        if _elim(state, 0) or _elim(state, 1):
            break
        acts = [None, None]
        for pid in range(2):
            if pid in seats:
                lg, sz, _, P, M, G = _fwd(_NET, state["planets"], state["fleets"], pid, t)
                mv, Y, LP = _sample_action(lg, sz, state["planets"], pid, av, rng, temp=temp)
                acts[pid] = mv
                if (Y != AZ.IGN).any():
                    phi = max(-1.0, min(1.0, _score_margin(state, pid) / 300.0))  # potential at decision
                    rec.append((P, M, G, Y, LP, pid, phi))
            else:
                try:
                    acts[pid] = opp_fn(_obs(state, pid)) or []
                except Exception:
                    acts[pid] = []
        S.step(state, acts, 2)
    # terminal reward per seat: win/loss (elim or margin)
    def reward(me):
        if _elim(state, me): return 0.0
        if _elim(state, 1 - me): return 1.0
        m = _score_margin(state, me)
        return 1.0 if m > 0 else (0.5 if m == 0 else 0.0)
    phiT = {s: max(-1.0, min(1.0, _score_margin(state, s) / 300.0)) for s in seats}
    out = []
    for (P, M, G, Y, LP, seat, phi) in rec:
        shap = np.float32(phiT[seat] - phi)              # potential-based dense signal (Phi_T - Phi_t)
        out.append((P, M, G, Y, LP, np.float32(reward(seat)), shap))
    return out


def _gen_batch(net_pt, tea_pt, opp_names, n, jobs, seed0):
    from multiprocessing import Pool
    seeds = list(range(seed0, seed0 + n))
    Ps, Ms, Gs, Ys, LPs, Ws, SHs = [], [], [], [], [], [], []
    with Pool(jobs, initializer=_init, initargs=(net_pt, tea_pt, opp_names)) as pool:
        for res in pool.imap_unordered(_gen_episode, seeds, chunksize=2):
            if not res:
                continue
            for (P, M, G, Y, LP, w, sh) in res:
                Ps.append(P); Ms.append(M); Gs.append(G); Ys.append(Y); LPs.append(LP); Ws.append(w); SHs.append(sh)
    if not Ys:
        return None
    return (np.asarray(Ps, np.float32), np.asarray(Ms, np.float32), np.asarray(Gs, np.float32),
            np.asarray(Ys, np.int64), np.asarray(LPs, np.float32), np.asarray(Ws, np.float32),
            np.asarray(SHs, np.float32))


# ---------- training side (GPU, main process) ----------

def train_loop(init_pt, out_prefix, iters, eps_per_iter, jobs, seed0):
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tea_pt = os.environ.get("TEACHER", init_pt)
    opp_names = os.environ.get("OPP", "")
    kl_c = float(os.environ.get("KL_C", "0.5")); ent_c = float(os.environ.get("ENT_C", "0.02"))
    val_c = float(os.environ.get("VAL_C", "0.5")); lr = float(os.environ.get("LR", "3e-5"))
    epochs = int(os.environ.get("EPOCHS", "3")); bs = int(os.environ.get("BS", "512"))
    clip_eps = float(os.environ.get("CLIP", "0.2"))           # PPO ratio clip
    net = _load_net(torch, nn, init_pt).to(dev); net.train()
    teacher = _load_net(torch, nn, tea_pt).to(dev); teacher.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    cur_pt = out_prefix + "_cur.pt"
    print(f"PG: dev={dev} teacher={tea_pt} opp=[{opp_names}] kl={kl_c} ent={ent_c} iters={iters}", flush=True)
    for it in range(iters):
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()},
                    "cfg": {"d_model": 64, "nhead": 4, "layers": 2}}, cur_pt)
        t0 = time.time()
        batch = _gen_batch(cur_pt, tea_pt, opp_names, eps_per_iter, jobs, seed0 + it * eps_per_iter)
        if batch is None:
            print(f"it{it}: no data", flush=True); continue
        P, M, G, Y, LP, W, SH = batch
        n = len(Y); winrate = float((W >= 1.0).mean()); launchrate = float(((Y >= 0) & (Y < AZ.MAX_P)).mean())
        shape_c = float(os.environ.get("SHAPE", "0.0"))            # potential-based dense-reward weight
        # advantage = CENTERED terminal reward 2(W-baseline) + SHAPE*(potential diff), NORMALIZED per batch
        with torch.no_grad():
            vb = []
            for i in range(0, n, bs):
                _, _, v = net(torch.tensor(P[i:i+bs]).to(dev), torch.tensor(M[i:i+bs]).to(dev),
                              torch.tensor(G[i:i+bs]).to(dev)); vb.append(v.cpu())
            vbase = torch.cat(vb).numpy()
        adv_np = 2.0 * (W - vbase) + shape_c * SH                  # centered baseline (was mis-scaled) + shaping
        adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-6)   # NORMALIZE -> bounded updates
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
                logits, size, value = net(P_, M_, G_)             # [B,N,C],[B,N],[B]
                B, N, C = logits.shape
                logp = torch.log_softmax(logits, dim=-1)
                src = (Y_ != AZ.IGN).float()                      # [B,N] valid sources
                ysrc = Y_.clamp(min=0)
                new_lp = logp.gather(-1, ysrc.unsqueeze(-1)).squeeze(-1)        # [B,N]
                # PPO clipped objective (per valid source, shared per-state advantage)
                ratio = torch.exp((new_lp - OLP_).clamp(-10, 10))
                a = A_.unsqueeze(1)
                surr = torch.min(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
                pol = -((surr * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                p = torch.softmax(logits, -1); ent = -(p * logp).sum(-1)        # [B,N]
                ent = ((ent * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                with torch.no_grad():
                    tlogits, _, _ = teacher(P_, M_, G_); tlogp = torch.log_softmax(tlogits, -1)
                    tp = tlogp.exp()
                kl = (tp * (tlogp - logp)).sum(-1)                 # KL(teacher||pi) per source
                kl = ((kl * src).sum(1) / src.sum(1).clamp(min=1)).mean()
                vloss = nn.functional.binary_cross_entropy(value, W_)
                loss = pol + val_c * vloss - ent_c * ent + kl_c * kl
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                stats = (float(pol.detach()), float(ent.detach()), float(kl.detach()), float(vloss.detach()))
        print(f"it{it}: states={n} genWR={winrate:.3f} launch={launchrate:.3f} "
              f"pol={stats[0]:.3f} ent={stats[1]:.3f} kl={stats[2]:.3f} v={stats[3]:.3f} "
              f"{time.time()-t0:.0f}s", flush=True)
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "iter": it,
                    "cfg": {"d_model": 64, "nhead": 4, "layers": 2}}, out_prefix + f"_it{it}.pt")
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()},
                "cfg": {"d_model": 64, "nhead": 4, "layers": 2}}, out_prefix + ".pt")
    print("DONE ->", out_prefix + ".pt", flush=True)


if __name__ == "__main__":
    init_pt = sys.argv[1]; out_prefix = sys.argv[2]
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    eps = int(sys.argv[4]) if len(sys.argv) > 4 else 160
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 600000
    train_loop(init_pt, out_prefix, iters, eps, jobs, seed0)
