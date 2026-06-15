"""
PPO self-play for Orbit Wars, initialized from the BC-MLP policy.

Action model: per-(src,target) independent Bernoulli "launch?" (size is
deterministic = ships_needed+buffer for v1). Joint per-step log-prob = sum of
per-pair Bernoulli log-probs. Value head on the 9-dim state vector.

Reward: shaped ship-differential delta + terminal win/loss. Episode-length
curriculum (short games first, per Dmitrii). Opponents: frozen self-snapshot
mixed with empirical teachers for distribution diversity.

  ppo.py --init bc_data/policy_safar1.pt --out bc_data/ppo --iters 200
"""
import sys, os, argparse, warnings, importlib.util, math, random
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn as nn
import contextlib, io
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make
import bc_features as F
from orbital import first_collision

N_FEAT = len(F.FEATS); N_GLOBAL = F.N_GLOBAL


class Policy(nn.Module):
    def __init__(self, n_feat=N_FEAT, n_glob=N_GLOBAL, hid=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_feat, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU())
        self.launch = nn.Linear(hid, 1)
        self.size = nn.Linear(hid, 1)
        self.val = nn.Sequential(nn.Linear(n_glob, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    def pair(self, x):
        h = self.enc(x)
        return self.launch(h).squeeze(-1), self.size(h).squeeze(-1)
    def value(self, s):
        return self.val(s).squeeze(-1)


def load_init(path, dev):
    net = Policy().to(dev)
    if path and os.path.exists(path):
        ck = torch.load(path, map_location=dev, weights_only=False)
        sd = ck["state"]
        # BC-MLP has enc/launch/size; load what matches
        own = net.state_dict()
        for k in sd:
            if k in own and own[k].shape == sd[k].shape:
                own[k] = sd[k]
        net.load_state_dict(own)
        mu = torch.tensor(ck["mu"], dtype=torch.float32, device=dev)
        sd_ = torch.tensor(ck["sd"], dtype=torch.float32, device=dev)
        print(f"loaded BC init {path} (auc {ck.get('auc')})")
        return net, mu, sd_
    return net, torch.zeros(N_FEAT, device=dev), torch.ones(N_FEAT, device=dev)


def policy_moves(obs, me, net, mu, sd, dev, sample=True, rec=None):
    rows, meta, av, ms, g = F.candidates(obs, me, None)
    if not rows:
        if rec is not None: rec.append(None)
        return []
    X = (torch.tensor(np.array(rows, dtype=np.float32), device=dev) - mu) / sd
    with torch.no_grad():
        logit, _ = net.pair(X)
        p = torch.sigmoid(logit)
    if sample:
        a = (torch.rand_like(p) < p).float()
    else:
        a = (p > 0.5).float()
    planets = obs["planets"]; by_id = {pp[0]: pp for pp in planets}
    avail = {pp[0]: int(pp[5]) for pp in planets if pp[1] == me}
    # order chosen launches by prob; apply with budget + verify
    chosen = [i for i in range(len(rows)) if a[i] > 0.5]
    chosen.sort(key=lambda i: -p[i].item())
    moves, taken = [], set()
    for i in chosen:
        sid, tid, angle, eta, need = meta[i]
        if tid in taken or avail.get(sid, 0) < need: continue
        size = int(need)
        src = by_id[sid]; tgt = by_id[tid]
        k, pid, _ = first_collision(src, angle, size, planets, av, ms, max_t=int(eta)+8)
        if k != "planet" or pid != tid: continue
        moves.append([sid, angle, size]); avail[sid] -= size; taken.add(tid)
    if rec is not None:
        rec.append(dict(X=np.array(rows, dtype=np.float32),
                        a=a.cpu().numpy(), svec=np.array(F.state_vector(g), dtype=np.float32)))
    return moves


def ship_diff(obs, me):
    my = sum(p[5] for p in obs["planets"] if p[1] == me) + \
         sum(f[6] for f in obs["fleets"] if f[1] == me)
    op = sum(p[5] for p in obs["planets"] if p[1] != me and p[1] != -1) + \
         sum(f[6] for f in obs["fleets"] if f[1] != me)
    return my, op


def rollout(net, mu, sd, dev, opp_fn, ep_len, seed, w_shape=0.01):
    """One game; learner = seat 0. Returns trajectory dict."""
    env = make("orbit_wars", configuration={"seed": seed, "episodeSteps": ep_len}, debug=False)
    env.reset(2)
    traj = {"rec": [], "rew": [], "sval": []}
    prev = None
    for t in range(ep_len):
        o0 = env.state[0].observation; o1 = env.state[1].observation
        rec = []
        mv0 = policy_moves(o0, 0, net, mu, sd, dev, sample=True, rec=rec)
        mv1 = opp_fn(o1)
        step_rec = rec[0]
        my, op = ship_diff(o0, 0)
        r = 0.0
        if prev is not None:
            r = w_shape * ((my - op) - prev)
        prev = my - op
        traj["rec"].append(step_rec); traj["rew"].append(r)
        if env.done: break
        env.step([mv0, mv1])
        if env.done:
            break
    # terminal reward
    final = env.state
    rewards = [s.reward for s in final]
    R = 1.0 if rewards[0] > rewards[1] else (-1.0 if rewards[0] < rewards[1] else 0.0)
    if traj["rew"]:
        traj["rew"][-1] += R
    traj["win"] = 1 if R > 0 else 0
    return traj


def compute_gae(rews, vals, gamma=0.997, lam=0.95):
    adv = np.zeros(len(rews), dtype=np.float32); last = 0.0
    for t in reversed(range(len(rews))):
        nextv = vals[t+1] if t+1 < len(vals) else 0.0
        delta = rews[t] + gamma * nextv - vals[t]
        adv[t] = last = delta + gamma * lam * last
    ret = adv + np.array(vals[:len(rews)], dtype=np.float32)
    return adv, ret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="bc_data/policy_safar1.pt")
    ap.add_argument("--out", default="bc_data/ppo")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--ep0", type=int, default=120)
    ap.add_argument("--epmax", type=int, default=500)
    ap.add_argument("--teachers", default="opponents/safar1_lb-score-1101.py,opponents/shummingfang_orbit-wars-exp30.py")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, mu, sd = load_init(args.init, dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)

    # opponents: frozen snapshot + teachers
    teach_fns = []
    for tp in args.teachers.split(","):
        if not tp: continue
        spec = importlib.util.spec_from_file_location("t_"+os.path.basename(tp), tp)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        teach_fns.append(m.agent)
    frozen = Policy().to(dev); frozen.load_state_dict(net.state_dict())

    best_wr = -1.0
    for it in range(args.iters):
        ep_len = min(args.epmax, int(args.ep0 + (args.epmax - args.ep0) * it / max(1, args.iters*0.6)))
        # build batch
        allX, alla, allsv, alladv, allret, alllp_old = [], [], [], [], [], []
        wins = 0; ng = 0
        for gi in range(args.games):
            # pick opponent: 60% frozen-self, 40% teacher
            if random.random() < 0.6 or not teach_fns:
                opp = lambda o, fn=frozen: policy_moves(o, 1, fn, mu, sd, dev, sample=True)
            else:
                opp = random.choice(teach_fns)
                opp = (lambda o, f=opp: f(o, None))
            tr = rollout(net, mu, sd, dev, opp, ep_len, seed=100000 + it*1000 + gi)
            wins += tr["win"]; ng += 1
            # values
            svs = [r["svec"] for r in tr["rec"] if r is not None]
            idx_valid = [i for i, r in enumerate(tr["rec"]) if r is not None]
            if not idx_valid: continue
            with torch.no_grad():
                sv_t = torch.tensor(np.array([tr["rec"][i]["svec"] for i in idx_valid]), device=dev)
                vals_valid = net.value(sv_t).cpu().numpy()
            vals = np.zeros(len(tr["rec"]), dtype=np.float32)
            for j, i in enumerate(idx_valid): vals[i] = vals_valid[j]
            adv, ret = compute_gae(np.array(tr["rew"], dtype=np.float32), vals)
            for i in idx_valid:
                rec = tr["rec"][i]
                X = (torch.tensor(rec["X"], device=dev) - mu) / sd
                with torch.no_grad():
                    logit, _ = net.pair(X)
                    lp = torch.distributions.Bernoulli(logits=logit).log_prob(
                        torch.tensor(rec["a"], device=dev)).sum().item()
                allX.append(rec["X"]); alla.append(rec["a"]); allsv.append(rec["svec"])
                alladv.append(adv[i]); allret.append(ret[i]); alllp_old.append(lp)
        if not allX:
            continue
        adv_t = torch.tensor(np.array(alladv), device=dev)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)
        ret_t = torch.tensor(np.array(allret), device=dev)
        lp_old = torch.tensor(np.array(alllp_old), device=dev)
        sv_all = torch.tensor(np.array(allsv), device=dev)

        # PPO epochs over steps (each step = variable pairs)
        nsteps = len(allX)
        for epoch in range(4):
            perm = np.random.permutation(nsteps)
            for s in range(0, nsteps, 256):
                bidx = perm[s:s+256]
                lp_new = []; ent = []
                for bi in bidx:
                    X = (torch.tensor(allX[bi], device=dev) - mu) / sd
                    logit, _ = net.pair(X)
                    dist = torch.distributions.Bernoulli(logits=logit)
                    lp_new.append(dist.log_prob(torch.tensor(alla[bi], device=dev)).sum())
                    ent.append(dist.entropy().sum())
                lp_new = torch.stack(lp_new); ent = torch.stack(ent)
                ratio = torch.exp(lp_new - lp_old[bidx])
                a_b = adv_t[bidx]
                pl = -torch.min(ratio * a_b,
                                torch.clamp(ratio, 0.8, 1.2) * a_b).mean()
                v = net.value(sv_all[bidx])
                vl = ((v - ret_t[bidx]) ** 2).mean()
                loss = pl + 0.5 * vl - 0.005 * ent.mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        wr = wins / max(1, ng)
        print(f"it={it} ep_len={ep_len} selfplay+teach_wr={wr:.3f} steps={nsteps}", flush=True)
        if it % 5 == 0:
            frozen.load_state_dict(net.state_dict())
        if it % 10 == 0 or it == args.iters - 1:
            torch.save({"state": net.state_dict(), "mu": mu.cpu().numpy(),
                        "sd": sd.cpu().numpy(), "it": it}, f"{args.out}_it{it}.pt")
            torch.save({"state": net.state_dict(), "mu": mu.cpu().numpy(),
                        "sd": sd.cpu().numpy(), "it": it}, f"{args.out}_latest.pt")
    print("DONE")

if __name__ == "__main__":
    main()
