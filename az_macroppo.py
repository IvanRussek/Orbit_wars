"""MACRO-PPO: conservative PPO fine-tune of the RESIDUAL macro-policy (advisors' core recommendation;
fixes H3 where H12-rollout labels MISLED -> PPO optimizes REAL win/loss outcomes instead).

Policy = macro-net over {base,hold,strike1/2/3,estream,enemyprod,weakcap,allin}. Action = pick a macro
per turn; executor (producer base + _make_plan override) -> launches. NOT raw ballistics (that orthogonal'd).
Warm-start from a residual net (base-heavy via BASE_BIAS so it starts ~residual, 0.58 vs producer, has a
real gradient). PPO vs producer, KL to the frozen warm-start (don't destroy 0.58), conservative clip.

  python az_macroppo.py <init_residual.pt> <out_prefix> [iters=40] [games=120] [jobs=56] [seed0=1000000]
  env: OPP=producer_v2s  KL_C=0.5 ENT_C=0.01 LR=3e-5 CLIP=0.1 BASE_BIAS=2.0 GEN_TEMP=1.0
"""
import os, sys, copy, math, random, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import az_residual as R
import az_train as AZ
import sim as S

MACROS = R.MACROS; NMACRO = R.NMACRO; MAXS = 498
_POL = None; _TORCH = None; _BASE_BIAS = 0.0


def _load_pol(pt):
    import torch, torch.nn as nn
    net = R.make_macro_net(torch, nn)
    d = torch.load(pt, map_location="cpu", weights_only=False)
    net.load_state_dict(d["state"]); net.eval()
    return net


def _init(pt, base_bias):
    global _POL, _TORCH, _BASE_BIAS
    import torch
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    torch.set_grad_enabled(False); torch.set_num_threads(1)
    _TORCH = torch; _POL = _load_pol(pt); _BASE_BIAS = base_bias
    R._load_pm()


def _bias_logits(raw):
    # raw head outputs (advantage-ish); make them policy logits with a strong BASE prior so warm-start ~= residual
    lg = raw.copy() * 8.0          # sharpen
    lg[0] += _BASE_BIAS            # favor BASE (index 0)
    return lg


def _pol_forward(state, me):
    P, M = AZ._planet_feats(state["planets"], me); G = AZ._glob_feats(state["planets"], state["fleets"], me, state.get("step", 0))
    raw, val = _POL(_TORCH.tensor(P).unsqueeze(0), _TORCH.tensor(M).unsqueeze(0), _TORCH.tensor(G).unsqueeze(0))
    return raw[0].numpy(), float(val[0]), P, M, G


def _gen_episode(seed):
    import contextlib, io
    rng = random.Random(seed * 6779 + 3)
    temp = float(os.environ.get("GEN_TEMP", "1.0"))
    opp = os.environ.get("OPP", "producer_v2s")
    import importlib.util
    sp = importlib.util.spec_from_file_location("ppo_opp", os.path.join(HERE, "submissions", opp, "main.py"))
    om = importlib.util.module_from_spec(sp); sys.modules["ppo_opp"] = om; sp.loader.exec_module(om)
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    me = 0; av = state["angular_velocity"]; pmem = R._PM.ProducerLiteMemory()
    rec = []
    for t in range(0, 260):
        if R._elim(state, 0) or R._elim(state, 1):
            break
        # our side: macro policy (sampled)
        base = R._producer_moves(state, 0, pmem)
        a0 = base
        if state["planets"] and len(state["planets"]) <= AZ.MAX_P and base:
            st = dict(state); st["_me"] = 0
            raw, val, P, M, G = _pol_forward(state, 0)
            lg = _bias_logits(raw); lg = lg - lg.max()
            pr = np.exp(lg / max(temp, 1e-3)); pr /= pr.sum()
            m = int(rng.choices(range(NMACRO), weights=pr)[0])
            logp = float(np.log(pr[m] + 1e-12))
            a0 = R._make_plan(MACROS[m], base, st)
            rec.append([P, M, G, m, logp, val, t])
        # opponent
        try:
            o1 = R._obs(state, 1); a1 = om.agent(o1) or []
        except Exception:
            a1 = []
        S.step(state, [a0, a1], 2)
    # terminal reward (win + margin shaping)
    def margin(me):
        ms = sum(p[5] for p in state["planets"] if p[1] == me) + sum(f[6] for f in state["fleets"] if f[1] == me)
        op = sum(p[5] for p in state["planets"] if p[1] >= 0 and p[1] != me) + sum(f[6] for f in state["fleets"] if f[1] >= 0 and f[1] != me)
        mp = sum(1 for p in state["planets"] if p[1] == me); opp = sum(1 for p in state["planets"] if p[1] >= 0 and p[1] != me)
        return (ms + 10 * mp) - (op + 10 * opp)
    if R._elim(state, 0):
        r = -1.0
    elif R._elim(state, 1):
        r = 1.0
    else:
        mm = margin(0); r = max(-1.0, min(1.0, mm / 300.0))
    win = 1.0 if r > 0 else 0.0
    return [(P, M, G, m, logp, val, np.float32(r), np.float32(win)) for (P, M, G, m, logp, val, t) in rec]


def _gen_batch(pt, n, jobs, seed0, base_bias):
    from multiprocessing import Pool
    seeds = list(range(seed0, seed0 + n))
    Ps, Ms, Gs, A, LP, VB, RW, WIN = [], [], [], [], [], [], [], []
    with Pool(jobs, initializer=_init, initargs=(pt, base_bias)) as pool:
        for res in pool.imap_unordered(_gen_episode, seeds, chunksize=2):
            if not res:
                continue
            for (P, M, G, m, logp, val, r, win) in res:
                Ps.append(P); Ms.append(M); Gs.append(G); A.append(m); LP.append(logp); VB.append(val); RW.append(r); WIN.append(win)
    if not A:
        return None
    return (np.asarray(Ps, np.float32), np.asarray(Ms, np.float32), np.asarray(Gs, np.float32),
            np.asarray(A, np.int64), np.asarray(LP, np.float32), np.asarray(VB, np.float32),
            np.asarray(RW, np.float32), np.asarray(WIN, np.float32))


def train():
    import torch, torch.nn as nn
    init = sys.argv[1]; out = sys.argv[2]
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    games = int(sys.argv[4]) if len(sys.argv) > 4 else 120
    jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 56
    seed0 = int(sys.argv[6]) if len(sys.argv) > 6 else 1000000
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kl_c = float(os.environ.get("KL_C", "0.5")); ent_c = float(os.environ.get("ENT_C", "0.01"))
    lr = float(os.environ.get("LR", "3e-5")); clip = float(os.environ.get("CLIP", "0.1"))
    base_bias = float(os.environ.get("BASE_BIAS", "2.0")); epochs = int(os.environ.get("EPOCHS", "3"))
    net = _load_pol(init).to(dev); net.train()
    teacher = _load_pol(init).to(dev); teacher.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    cur = out + "_cur.pt"
    print(f"MACRO-PPO dev={dev} init={init} kl={kl_c} clip={clip} base_bias={base_bias}", flush=True)
    for it in range(iters):
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "macros": MACROS}, cur)
        t0 = time.time()
        b = _gen_batch(cur, games, jobs, seed0 + it * games, base_bias)
        if b is None:
            print(f"it{it}: no data", flush=True); continue
        P, M, G, A, LP, VB, RW, WIN = b
        n = len(A); winrate = float(WIN.mean())
        adv = RW - VB; adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        tP, tM, tG, tA, tLP, tRW, tADV = (torch.tensor(P), torch.tensor(M), torch.tensor(G),
                                          torch.tensor(A), torch.tensor(LP), torch.tensor(RW), torch.tensor(adv.astype(np.float32)))
        bias = torch.zeros(NMACRO); bias[0] = base_bias
        net.train(); bs = 1024
        for ep in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                P_, M_, G_, A_, OLP_, RW_, ADV_ = (tP[idx].to(dev), tM[idx].to(dev), tG[idx].to(dev),
                                                   tA[idx].to(dev), tLP[idx].to(dev), tRW[idx].to(dev), tADV[idx].to(dev))
                raw, val = net(P_, M_, G_)
                logits = raw * 8.0 + bias.to(dev)
                logp_all = torch.log_softmax(logits, -1)
                new_lp = logp_all.gather(1, A_.unsqueeze(1)).squeeze(1)
                ratio = torch.exp((new_lp - OLP_).clamp(-10, 10))
                surr = torch.min(ratio * ADV_, torch.clamp(ratio, 1 - clip, 1 + clip) * ADV_)
                pol = -surr.mean()
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                with torch.no_grad():
                    traw, _ = teacher(P_, M_, G_); tlp = torch.log_softmax(traw * 8.0 + bias.to(dev), -1)
                kl = (tlp.exp() * (tlp - logp_all)).sum(-1).mean()
                vloss = nn.functional.mse_loss(val, RW_)
                loss = pol + 0.5 * vloss - ent_c * ent + kl_c * kl
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                last = (float(pol.detach()), float(ent.detach()), float(kl.detach()), float(vloss.detach()))
        print(f"it{it}: games={games} states={n} genWR={winrate:.3f} pol={last[0]:.3f} ent={last[1]:.2f} kl={last[2]:.3f} v={last[3]:.3f} {time.time()-t0:.0f}s", flush=True)
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "macros": MACROS, "iter": it}, out + f"_it{it}.pt")
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "macros": MACROS}, out + ".pt")
    print("DONE ->", out + ".pt", flush=True)


def _gate_one(args):
    pt, seed, seat, base_bias, opp = args
    import contextlib, io, torch, importlib.util
    global _POL, _TORCH, _BASE_BIAS
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    torch.set_grad_enabled(False); torch.set_num_threads(1); _TORCH = torch; _BASE_BIAS = base_bias
    _POL = _load_pol(pt); R._load_pm()
    sp = importlib.util.spec_from_file_location("g_opp", os.path.join(HERE, "submissions", opp, "main.py"))
    om = importlib.util.module_from_spec(sp); sys.modules["g_opp"] = om; sp.loader.exec_module(om)
    mem = R._PM.ProducerLiteMemory()
    def me_agent(obs):
        st = S.state_from_obs(obs); st["_me"] = obs["player"]; meid = obs["player"]
        base = R._producer_moves(st, meid, mem)
        if not st["planets"] or len(st["planets"]) > AZ.MAX_P or not base:
            return base
        raw, _, _, _, _ = _pol_forward(st, meid)
        lg = _bias_logits(raw); m = int(lg.argmax())
        return R._make_plan(MACROS[m], base, st)
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run([me_agent, om.agent] if seat == 0 else [om.agent, me_agent])
    st = env.steps[-1]; rew = [s.get("reward") for s in st]; valid = [r for r in rew if r is not None]
    return 1 if (valid and rew[seat] == max(valid) and max(valid) > 0) else 0


def gate():
    from concurrent.futures import ProcessPoolExecutor
    pt = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 50; jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    opp = os.environ.get("OPP", "producer_v2s"); base_bias = float(os.environ.get("BASE_BIAS", "2.0"))
    tasks = [(pt, 7000 + i, i % 2, base_bias, opp) for i in range(n)]
    w = 0
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for r in ex.map(_gate_one, tasks):
            w += r
    print(f"MACRO-PPO {pt} vs {opp}: WR {w/n:.3f} ({w}/{n})", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "gate":
        gate()
    else:
        train()
