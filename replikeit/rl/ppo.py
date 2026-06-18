"""BC->PPO self-play fine-tuning (warm-start from a BC checkpoint).

Breaks the BC clone-ceiling (ladder 632) the way the forum + repo docs prescribe:
refine the strong BC policy with self-play PPO until it *dominates* the producer.
Uses sim.py as the env (~150k steps/s) so a generation runs in minutes.

Action space: per OWNED source planet, a categorical over [P target slots + NOOP]
(the BC pointer). Ship fraction is taken deterministically from the BC frac head
(not part of the RL action) to keep the policy-gradient tractable; the turn's
log-prob is the sum of per-source target log-probs (joint-action trick).

Opponents: a PFSP-ish league = {current policy (self-play), frozen BC, producer}.
Reward: terminal +1/-1 (by final ship score) + small dense sqrt(|dscore|)*sign
shaping that anneals out. Gates vs producer_v2s each eval.

    conda run -n ml_env python -m replikeit.rl.ppo --init bc_v5 --iters 200
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "replikeit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import sim  # noqa: E402
from orbital import robust_aim  # noqa: E402
from replikeit.sv.features import featurize, P_MAX  # noqa: E402
from replikeit.sv.model import BCPolicy  # noqa: E402

MODELS = os.path.join(_ROOT, "replikeit", "models")
NEG = -1e9


def obs_view(state, seat):
    d = dict(state)
    d["player"] = seat
    return d


def player_count(state):
    mx = 0
    for p in state["planets"]:
        if len(p) >= 2 and int(p[0]) >= 0 and int(p[1]) >= 0:
            mx = max(mx, int(p[1]))
    return 4 if mx >= 2 else 2


# --------------------------------------------------------------------------- #
# batched policy evaluation over a list of (state, seat)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def eval_policy(net, items, dev):
    """items = list of (state, seat). Returns logits[N,P,P+1], frac[N,P],
    value[N], and per-item featurize dicts (pid/smask/inc_en/inc_my)."""
    fts, toks, pms, gvs = [], [], [], []
    for st, se in items:
        pc = player_count(st)
        ft = featurize(obs_view(st, se), se, pc)
        fts.append(ft)
        toks.append(ft["tokens"]); pms.append(ft["pmask"]); gvs.append(ft["gvec"])
    tokens = torch.from_numpy(np.stack(toks)).to(dev)
    pmask = torch.from_numpy(np.stack(pms)).to(dev)
    gvec = torch.from_numpy(np.stack(gvs)).to(dev)
    logits, frac, value = net(tokens, pmask, gvec, return_value=True)
    return logits, frac, value, fts


def materialize(state, seat, chosen, frac, ft, ms, defend=1.5):
    """chosen[P] sampled class per source slot -> move list. Ship fraction is
    deterministic (frac head) with a defensive reserve (matches BC inference)."""
    planets = [p for p in state["planets"] if len(p) >= 7 and int(p[0]) >= 0]
    by_id = {int(p[0]): p for p in planets}
    av = float(state.get("angular_velocity", 0.03))
    pid = ft["pid"]; smask = ft["smask"]
    inc_en = ft.get("inc_en", {}); inc_my = ft.get("inc_my", {})
    moves = []
    for i in range(P_MAX):
        if not smask[i]:
            continue
        c = int(chosen[i])
        if c >= P_MAX:
            continue
        sid, tid = int(pid[i]), int(pid[c])
        if tid < 0 or tid == sid:
            continue
        src, tgt = by_id.get(sid), by_id.get(tid)
        if src is None or tgt is None or int(src[5]) < 1:
            continue
        avail = int(src[5])
        ships = max(1, min(avail, int(round(float(frac[i]) * avail))))
        if defend > 0:
            reserve = defend * max(0.0, inc_en.get(sid, 0.0) - inc_my.get(sid, 0.0))
            ships = min(ships, avail - int(math.ceil(reserve)))
            if ships < 1:
                continue
        ang = robust_aim(src, tgt, ships, planets, av, ms)
        if ang is None:
            continue
        moves.append([sid, float(ang), ships])
    return moves


def sample_turn(logits_i, smask, sample=True):
    """logits_i[P,P+1] -> chosen[P] (class per source), logp_src[P] (per-source
    selected log-prob, 0 for non-sources), entropy (mean). Per-source log-probs
    keep PPO ratios bounded (each source is its own PPO sample)."""
    chosen = np.full(P_MAX, -1, np.int64)
    logp_src = np.zeros(P_MAX, np.float32)
    src_idx = np.nonzero(smask)[0]
    if len(src_idx) == 0:
        return chosen, logp_src, 0.0
    rows = logits_i[src_idx]                      # [S, P+1]
    logp_all = F.log_softmax(rows, dim=-1)        # [S, P+1]
    p_all = logp_all.exp()
    if sample:
        c = torch.multinomial(p_all, 1).squeeze(-1)   # [S]
    else:
        c = rows.argmax(-1)
    sel = logp_all.gather(1, c.unsqueeze(1)).squeeze(1)   # [S]
    ent_s = -(p_all * logp_all).sum(-1)                   # [S]
    for k, si in enumerate(src_idx):
        chosen[si] = int(c[k].item())
        logp_src[si] = float(sel[k].item())
    return chosen, logp_src, float(ent_s.mean().item())


def compute_gae(rews, vals, gamma=0.997, lam=0.95):
    """rews[T], vals[T+1] (bootstrap 0 at terminal) -> adv[T], ret[T]."""
    adv = np.zeros(len(rews), np.float32)
    gae = 0.0
    for t in reversed(range(len(rews))):
        delta = rews[t] + gamma * vals[t + 1] - vals[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    ret = adv + np.array(vals[:-1], np.float32)
    return adv, ret


def _score(state):
    return sim.score(state, max(2, player_count(state)))


def _alive(state, seat):
    for p in state["planets"]:
        if len(p) >= 7 and int(p[0]) >= 0 and int(p[1]) == seat:
            return True
    for f in state["fleets"]:
        if len(f) >= 7 and int(f[0]) >= 0 and int(f[1]) == seat:
            return True
    return False


# --------------------------------------------------------------------------- #
# self-play rollout (2p): both seats = current policy, collect both trajectories
# --------------------------------------------------------------------------- #
@torch.no_grad()
def rollout_selfplay(net, init_states, max_steps, dev, ms, shape_w):
    """init_states: list of fresh 2p sim states. Returns a flat transition buffer
    and episode stats. Both seats are on-policy; we collect both."""
    n = len(init_states)
    states = [copy.deepcopy(s) for s in init_states]
    done = [False] * n
    # per (game,seat) trajectory lists
    traj = {(g, se): {"tok": [], "pm": [], "gv": [], "chosen": [], "sm": [],
                      "val": [], "logp": [], "sd": []} for g in range(n) for se in (0, 1)}
    prev_margin = {(g, se): 0.0 for g in range(n) for se in (0, 1)}

    for _step in range(max_steps):
        active = [g for g in range(n) if not done[g]]
        if not active:
            break
        items = [(states[g], se) for g in active for se in (0, 1)]
        logits, frac, value, fts = eval_policy(net, items, dev)
        logits_c = logits.float().cpu(); frac_c = frac.float().cpu().numpy()
        val_c = value.float().cpu().numpy()
        moves_by_game = {g: [None, None] for g in active}
        for k, (g, se) in enumerate([(g, se) for g in active for se in (0, 1)]):
            ft = fts[k]
            chosen, logp, _ent = sample_turn(logits_c[k], ft["smask"], sample=True)
            mv = materialize(states[g], se, chosen, frac_c[k], ft, ms)
            moves_by_game[g][se] = mv
            tj = traj[(g, se)]
            tj["tok"].append(ft["tokens"]); tj["pm"].append(ft["pmask"])
            tj["gv"].append(ft["gvec"]); tj["chosen"].append(chosen)
            tj["sm"].append(ft["smask"]); tj["val"].append(float(val_c[k]))
            tj["logp"].append(logp)
        for g in active:
            st = states[g]
            try:
                sim.step(st, [moves_by_game[g][0], moves_by_game[g][1]], 2, ms)
            except Exception:  # noqa: BLE001
                done[g] = True
                continue
            sc = _score(st)
            for se in (0, 1):
                m = sc[se] - sc[1 - se]
                traj[(g, se)]["sd"].append(m - prev_margin[(g, se)])
                prev_margin[(g, se)] = m
            # sim.step already incremented st["step"]
            if st["step"] >= max_steps or not _alive(st, 0) or not _alive(st, 1):
                done[g] = True

    # assemble transitions with terminal reward + shaping + GAE
    buf = {"tok": [], "pm": [], "gv": [], "chosen": [], "sm": [], "adv": [], "ret": [], "logp": []}
    wins = 0; ngames = 0
    for g in range(n):
        sc = _score(states[g])
        ngames += 1
        if sc[0] > sc[1]:
            wins += 1
        for se in (0, 1):
            tj = traj[(g, se)]
            T = len(tj["val"])
            if T == 0:
                continue
            term = 1.0 if sc[se] > sc[1 - se] else (-1.0 if sc[se] < sc[1 - se] else 0.0)
            rews = [0.0] * T
            for t in range(len(tj["sd"])):
                if t < T:
                    sd = tj["sd"][t]
                    rews[t] += shape_w * math.copysign(math.sqrt(abs(sd)), sd)
            rews[-1] += term
            vals = tj["val"] + [0.0]
            adv, ret = compute_gae(rews, vals)
            for t in range(T):
                buf["tok"].append(tj["tok"][t]); buf["pm"].append(tj["pm"][t])
                buf["gv"].append(tj["gv"][t]); buf["chosen"].append(tj["chosen"][t])
                buf["sm"].append(tj["sm"][t]); buf["adv"].append(adv[t])
                buf["ret"].append(ret[t]); buf["logp"].append(tj["logp"][t])
    stats = {"selfplay_wr_seat0": wins / max(1, ngames), "n_trans": len(buf["tok"])}
    return buf, stats


def ppo_update(net, opt, buf, dev, epochs=2, bs=2048, clip=0.2, vf=0.5,
               ent_coef=0.01, max_grad=1.0):
    tok = torch.from_numpy(np.stack(buf["tok"])).to(dev)
    pm = torch.from_numpy(np.stack(buf["pm"])).to(dev)
    gv = torch.from_numpy(np.stack(buf["gv"])).to(dev)
    chosen = torch.from_numpy(np.stack(buf["chosen"])).to(dev)         # [N,P]
    sm = torch.from_numpy(np.stack(buf["sm"])).to(dev)                 # [N,P] bool
    adv = torch.tensor(np.array(buf["adv"]), dtype=torch.float32, device=dev)
    ret = torch.tensor(np.array(buf["ret"]), dtype=torch.float32, device=dev)
    logp_old = torch.from_numpy(np.stack(buf["logp"])).to(dev)         # [N,P] per-source
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    N = tok.shape[0]
    last = {}
    for _ep in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            logits, _frac, value = net(tok[idx], pm[idx], gv[idx], return_value=True)
            lp = F.log_softmax(logits, dim=-1)                        # [b,P,P+1]
            ch = chosen[idx].clamp(min=0)                            # [b,P]
            sel = lp.gather(2, ch.unsqueeze(-1)).squeeze(-1)         # [b,P] per-source new
            m = sm[idx].float()                                      # [b,P]
            msum = m.sum().clamp(min=1)
            ent = -(lp.exp() * lp).sum(-1)                           # [b,P]
            # per-source PPO ratio (bounded), advantage shared across the turn
            ratio = (sel - logp_old[idx]).exp()                     # [b,P]
            a = adv[idx].unsqueeze(1)                               # [b,1]
            surr = torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)  # [b,P]
            pol_loss = -(surr * m).sum() / msum
            v_loss = F.mse_loss(value, ret[idx])
            ent_m = (ent * m).sum() / msum
            loss = pol_loss + vf * v_loss - ent_coef * ent_m
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad)
            opt.step()
            with torch.no_grad():
                kl = (((logp_old[idx] - sel) * m).sum() / msum).item()
                clipf = ((((ratio - 1).abs() > clip).float() * m).sum() / msum).item()
            last = {"pol": pol_loss.item(), "v": v_loss.item(),
                    "ent": ent_m.item(), "kl": kl, "clipf": clipf}
    return last


# --------------------------------------------------------------------------- #
# init fresh 2p game states via the kaggle env (real board layout)
# --------------------------------------------------------------------------- #
def fresh_states(n, seed0):
    import contextlib, io
    from kaggle_environments import make
    out = []
    for i in range(n):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            env = make("orbit_wars", configuration={"seed": seed0 + i}, debug=False)
            env.reset(2)
        out.append(sim.state_from_obs(env.steps[0][0].observation))
    return out


def gate_vs_producer(net, dev, ms, n=20, seed0=90000):
    """Play the deterministic (argmax) policy vs producer_v2s on the REAL env."""
    import contextlib, io
    from kaggle_environments import make
    prod = os.path.join(_ROOT, "submissions", "producer_v2s", "main.py")

    def agent(observation, configuration=None):
        st = sim.state_from_obs(observation)
        se = int(observation["player"])
        logits, frac, _v, fts = eval_policy(net, [(st, se)], dev)
        chosen, _lp, _e = sample_turn(logits[0].float().cpu(), fts[0]["smask"], sample=False)
        return materialize(st, se, chosen, frac[0].float().cpu().numpy(), fts[0], ms)

    wins = 0
    for g in range(n):
        seat = g % 2
        specs = [prod, prod]; specs[seat] = agent
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            env = make("orbit_wars", configuration={"seed": seed0 + g}, debug=False)
            env.run(specs)
        r = [s.reward for s in env.steps[-1]]
        if r[seat] > r[1 - seat]:
            wins += 1
    return wins / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="bc_v5")
    ap.add_argument("--out", default="ppo_v1")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--shape-w", type=float, default=0.02)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--gate-every", type=int, default=5)
    ap.add_argument("--gate-n", type=int, default=20)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(MODELS, f"{args.init}.pt"), map_location=dev, weights_only=False)
    net = BCPolicy(**ck["cfg"]).to(dev)
    missing, unexpected = net.load_state_dict(ck["state"], strict=False)
    print(f"[ppo] dev={dev} init={args.init} (missing={len(missing)} value-head keys)")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    ms = 6.0

    base = gate_vs_producer(net, dev, ms, n=args.gate_n)
    print(f"[ppo] iter0 gate WR vs producer = {base:.3f}")
    best = base
    for it in range(1, args.iters + 1):
        t0 = time.time()
        states = fresh_states(args.games, seed0=1000 + it * args.games)
        net.eval()
        buf, st = rollout_selfplay(net, states, args.max_steps, dev, ms, args.shape_w)
        net.train()
        info = ppo_update(net, opt, buf, dev, ent_coef=args.ent)
        line = (f"it{it:03d} {time.time()-t0:5.1f}s sp_wr={st['selfplay_wr_seat0']:.2f} "
                f"trans={st['n_trans']} pol={info.get('pol',0):.3f} v={info.get('v',0):.3f} "
                f"ent={info.get('ent',0):.2f} kl={info.get('kl',0):.3f} clipf={info.get('clipf',0):.2f}")
        if it % args.gate_every == 0:
            wr = gate_vs_producer(net, dev, ms, n=args.gate_n)
            line += f"  ||  GATE wr_vs_producer={wr:.3f}"
            if wr >= best:
                best = wr
                torch.save({"state": net.state_dict(), "cfg": ck["cfg"]},
                           os.path.join(MODELS, f"{args.out}.pt"))
                line += " *"
        print(line, flush=True)
    print(f"[ppo] best gate WR vs producer = {best:.3f}")


if __name__ == "__main__":
    main()

