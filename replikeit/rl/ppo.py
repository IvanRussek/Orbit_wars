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
import contextlib
import copy
import glob
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


def _autocast(dev):
    """bf16 autocast on CUDA (halves ppo_update activation VRAM + faster); no-op
    elsewhere. Logits/value are upcast to fp32 before the loss for PPO stability."""
    return (torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda"
            else contextlib.nullcontext())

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
    d.setdefault("episode_steps", 500)
    d.setdefault("remainingOverageTime", 10.0)
    return d


def load_agent(path):
    """Load a kaggle agent file's `agent(obs, config)` callable. Registers the
    module in sys.modules first so its @dataclass type-hint resolution works."""
    import importlib.util
    name = "_opp_" + str(abs(hash(path)))
    # the agent dir must be importable (sibling packages like orbit_lite)
    d = os.path.dirname(path)
    if d not in sys.path:
        sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.agent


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


def sample_turn(logits_i, smask, sample=True, temp=1.0):
    """logits_i[P,P+1] -> chosen[P] (class per source), logp_src[P] (per-source
    selected log-prob, 0 for non-sources), entropy (mean). Per-source log-probs
    keep PPO ratios bounded (each source is its own PPO sample). temp scales the
    logits for sampling-time exploration (T<1 greedier, T>1 more explore); the
    returned logp is under the SAME temp so PPO's ratio stays consistent (ppo_update
    must use the same temp). argmax (sample=False) is temp-invariant."""
    chosen = np.full(P_MAX, -1, np.int64)
    logp_src = np.zeros(P_MAX, np.float32)
    src_idx = np.nonzero(smask)[0]
    if len(src_idx) == 0:
        return chosen, logp_src, 0.0
    rows = logits_i[src_idx]                       # [S, P+1]
    if temp != 1.0:
        rows = rows / temp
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


def net_agent(net, dev, ms, defend=1.5):
    """Wrap a (frozen) net as an agent(obs, config) callable -> for PFSP snapshot
    opponents. argmax policy + defensive reserve (same as the gate)."""
    def agent(observation, configuration=None):
        st = sim.state_from_obs(observation)
        se = int(observation["player"])
        logits, frac, _v, fts = eval_policy(net, [(st, se)], dev)
        chosen, _lp, _e = sample_turn(logits[0].float().cpu(), fts[0]["smask"], sample=False)
        return materialize(st, se, chosen, frac[0].float().cpu().numpy(), fts[0], ms, defend)
    return agent


def snapshot_net(net, cfg, dev):
    snap = BCPolicy(**cfg).to(dev)
    snap.load_state_dict(net.state_dict())
    snap.eval()
    for p in snap.parameters():
        p.requires_grad_(False)
    return snap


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


def terminal_reward(margin, scale=15.0, cap=2.0):
    """Top-1's reward form: sign(dscore)*sqrt(|dscore|), scaled/capped. Valid at
    truncation OR elimination (no win/loss horizon bug), captures margin > bare
    win/loss while sqrt-squashing blowouts."""
    r = math.copysign(math.sqrt(abs(margin)), margin) / scale
    return max(-cap, min(cap, r))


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
def rollout_selfplay(net, init_states, max_steps, dev, ms, shape_w, sample=True, temp=1.0):
    """init_states: list of fresh 2p sim states. Returns a flat transition buffer
    and episode stats. Both seats are on-policy; we collect both. sample=False
    (argmax) makes the rollout deterministic -> used to check parallel==serial.
    temp = sampling exploration temperature (see sample_turn)."""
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
            chosen, logp, _ent = sample_turn(logits_c[k], ft["smask"], sample=sample, temp=temp)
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
            rews = [0.0] * T
            rews[-1] = terminal_reward(sc[se] - sc[1 - se])
            vals = tj["val"] + [0.0]
            adv, ret = compute_gae(rews, vals)
            for t in range(T):
                buf["tok"].append(tj["tok"][t]); buf["pm"].append(tj["pm"][t])
                buf["gv"].append(tj["gv"][t]); buf["chosen"].append(tj["chosen"][t])
                buf["sm"].append(tj["sm"][t]); buf["adv"].append(adv[t])
                buf["ret"].append(ret[t]); buf["logp"].append(tj["logp"][t])
    stats = {"selfplay_wr_seat0": wins / max(1, ngames), "n_trans": len(buf["tok"]),
             "wins": wins, "ngames": ngames}
    return buf, stats


@torch.no_grad()
def rollout_vs_agent(net, init_states, opp_agents, max_steps, dev, ms, shape_w, opp_seat=1, temp=1.0):
    """Learner (seat 1-opp_seat) = current net (sampling) vs per-game callable
    opponents (opp_agents[g]). Collects only learner transitions. Returns the buf
    plus per-game win flags (for PFSP opponent weighting)."""
    n = len(init_states)
    le = 1 - opp_seat
    states = [copy.deepcopy(s) for s in init_states]
    done = [False] * n
    traj = {g: {"tok": [], "pm": [], "gv": [], "chosen": [], "sm": [],
                "val": [], "logp": [], "sd": []} for g in range(n)}
    prev = {g: 0.0 for g in range(n)}
    cfg = {"shipSpeed": ms, "episodeSteps": max_steps}
    for _step in range(max_steps):
        active = [g for g in range(n) if not done[g]]
        if not active:
            break
        items = [(states[g], le) for g in active]
        logits, frac, value, fts = eval_policy(net, items, dev)
        logits_c = logits.float().cpu(); frac_c = frac.float().cpu().numpy()
        val_c = value.float().cpu().numpy()
        for k, g in enumerate(active):
            ft = fts[k]
            chosen, logp, _e = sample_turn(logits_c[k], ft["smask"], sample=True, temp=temp)
            mv_le = materialize(states[g], le, chosen, frac_c[k], ft, ms)
            ov = obs_view(states[g], opp_seat)
            try:
                mv_opp = opp_agents[g](ov, cfg)
            except TypeError:
                try:                                   # many kaggle agents take obs only
                    mv_opp = opp_agents[g](ov)
                except Exception:  # noqa: BLE001
                    mv_opp = []
            except Exception:  # noqa: BLE001
                mv_opp = []
            mv_opp = mv_opp or []
            acts = [None, None]; acts[le] = mv_le; acts[opp_seat] = mv_opp
            tj = traj[g]
            tj["tok"].append(ft["tokens"]); tj["pm"].append(ft["pmask"])
            tj["gv"].append(ft["gvec"]); tj["chosen"].append(chosen)
            tj["sm"].append(ft["smask"]); tj["val"].append(float(val_c[k])); tj["logp"].append(logp)
            try:
                sim.step(states[g], acts, 2, ms)
            except Exception:  # noqa: BLE001
                done[g] = True; continue
            sc = _score(states[g]); m = sc[le] - sc[opp_seat]
            tj["sd"].append(m - prev[g]); prev[g] = m
            if states[g]["step"] >= max_steps or not _alive(states[g], le) or not _alive(states[g], opp_seat):
                done[g] = True
    buf = {"tok": [], "pm": [], "gv": [], "chosen": [], "sm": [], "adv": [], "ret": [], "logp": []}
    wins = 0; wins_per_game = []
    for g in range(n):
        sc = _score(states[g])
        won = sc[le] > sc[opp_seat]
        wins_per_game.append(won)
        if won:
            wins += 1
        tj = traj[g]; T = len(tj["val"])
        if T == 0:
            continue
        rews = [0.0] * T
        rews[-1] = terminal_reward(sc[le] - sc[opp_seat])
        adv, ret = compute_gae(rews, tj["val"] + [0.0])
        for t in range(T):
            buf["tok"].append(tj["tok"][t]); buf["pm"].append(tj["pm"][t]); buf["gv"].append(tj["gv"][t])
            buf["chosen"].append(tj["chosen"][t]); buf["sm"].append(tj["sm"][t])
            buf["adv"].append(adv[t]); buf["ret"].append(ret[t]); buf["logp"].append(tj["logp"][t])
    return buf, {"vs_opp_wr": wins / max(1, n), "n_trans": len(buf["tok"]),
                 "wins_per_game": wins_per_game}


def merge_bufs(*bufs):
    out = {k: [] for k in bufs[0]}
    for b in bufs:
        for k in out:
            out[k].extend(b[k])
    return out


def ppo_update(net, opt, buf, dev, epochs=2, bs=2048, clip=0.2, vf=0.5,
               ent_coef=0.01, max_grad=1.0, teacher=None, beta_kl=0.0, temp=1.0):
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
            with _autocast(dev):
                logits, _frac, value = net(tok[idx], pm[idx], gv[idx], return_value=True)
            logits = logits.float(); value = value.float()            # fp32 loss math
            lp = F.log_softmax(logits / temp, dim=-1)                 # [b,P,P+1] same temp as rollout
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
            kl_t = torch.zeros((), device=dev)
            if teacher is not None and beta_kl > 0:
                with torch.no_grad(), _autocast(dev):
                    t_logits, _tf = teacher(tok[idx], pm[idx], gv[idx])
                t_lp = F.log_softmax(t_logits.float(), dim=-1)
                # KL(current || teacher) per source, masked (anchor to BC)
                kl_src = (lp.exp() * (lp - t_lp)).sum(-1)            # [b,P]
                kl_t = (kl_src * m).sum() / msum
            loss = pol_loss + vf * v_loss - ent_coef * ent_m + beta_kl * kl_t
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad)
            opt.step()
            with torch.no_grad():
                kl = (((logp_old[idx] - sel) * m).sum() / msum).item()
                clipf = ((((ratio - 1).abs() > clip).float() * m).sum() / msum).item()
            last = {"pol": pol_loss.item(), "v": v_loss.item(),
                    "ent": ent_m.item(), "kl": kl, "clipf": clipf,
                    "klT": float(kl_t.item()) if teacher is not None else 0.0}
    return last


# --------------------------------------------------------------------------- #
# init fresh 2p game states via the kaggle env (real board layout)
# --------------------------------------------------------------------------- #
def fresh_states_seeds(seeds):
    """Build fresh 2p sim states for an explicit list of seeds (so parallel shards
    get disjoint, reproducible boards)."""
    import contextlib, io
    from kaggle_environments import make
    out = []
    for s in seeds:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            env = make("orbit_wars", configuration={"seed": int(s)}, debug=False)
            env.reset(2)
        out.append(sim.state_from_obs(env.steps[0][0].observation))
    return out


def fresh_states(n, seed0):
    return fresh_states_seeds([seed0 + i for i in range(n)])


def gate_vs_producer(net, dev, ms, n=20, seed0=90000, opp_path=None):
    """Play the deterministic (argmax) policy vs a gate opponent on the REAL env.
    opp_path defaults to producer_v2s; pass a BC champion's main.py to gate by
    'beats our best BC' instead of 'beats producer' (avoids producer-overfit)."""
    import contextlib, io
    from kaggle_environments import make
    prod = opp_path or os.path.join(_ROOT, "submissions", "producer_v2s", "main.py")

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


def gate_vs_pool(net, dev, ms, pool_paths, n_per=2, seed0=90000):
    """Gate against a DIVERSE pool (avg win-rate over n_per games vs each bot).
    A wide pool is a far better ladder proxy than a single opponent -> selects for
    general strength, not overfit to one matchup (producer/self)."""
    wrs = [gate_vs_producer(net, dev, ms, n=n_per, seed0=seed0 + 1000 * i, opp_path=p)
           for i, p in enumerate(pool_paths)]
    return sum(wrs) / max(1, len(wrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="bc_v5")
    ap.add_argument("--out", default="ppo_v1")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--prod-games", type=int, default=0, help="vs-league-opp games/iter")
    ap.add_argument("--league-opp",
                    default=os.path.join(_ROOT, "opponents", "kuni05_producer_1240.py"),
                    help="rollout opponent (fast python producer-clone by default)")
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--shape-w", type=float, default=0.02)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--beta-kl", type=float, default=0.0, help="KL-to-BC anchor weight")
    ap.add_argument("--snap-every", type=int, default=0, help="add a PFSP self-snapshot every N iters (0=off)")
    ap.add_argument("--max-snaps", type=int, default=6)
    ap.add_argument("--gate-every", type=int, default=5)
    ap.add_argument("--gate-n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel CPU rollout workers (1=serial)")
    ap.add_argument("--gate-agent", default="",
                    help="gate opponent main.py (default producer_v2s; set to a BC "
                         "champion to gate by 'beats our best BC')")
    ap.add_argument("--ppo-bs", type=int, default=2048,
                    help="ppo_update minibatch (lower -> less VRAM, e.g. concurrent runs)")
    ap.add_argument("--league-pool", default="",
                    help="glob of opponent main.py files (e.g. 'opponents/*.py') -> "
                         "rollout league sampled from these + gate vs this diverse pool")
    ap.add_argument("--gate-n-per", type=int, default=2,
                    help="gate games per pool opponent when --league-pool set")
    ap.add_argument("--gate-k", type=int, default=0,
                    help="gate vs a FIXED random subset of k pool bots (0=all); cheaper "
                         "+ comparable across gates (vs random-per-gate which isn't)")
    ap.add_argument("--temp", type=float, default=1.0,
                    help="rollout sampling temperature (T<1 greedier/fewer bad moves, "
                         "T>1 more exploration); applied in rollout AND ppo_update")
    ap.add_argument("--ent-target", type=float, default=0.0,
                    help="dynamic exploration: if >0, adapt the entropy coef each iter to "
                         "hold mean per-source entropy near this target (fights collapse/drift; "
                         "0=fixed --ent). BC policy entropy is ~0.6-0.9, so ~0.8 is a sane floor")
    args = ap.parse_args()
    gate_opp = args.gate_agent or None
    pool_paths = sorted(glob.glob(os.path.join(_ROOT, args.league_pool))) if args.league_pool else None
    gate_pool = pool_paths
    if pool_paths and args.gate_k > 0 and args.gate_k < len(pool_paths):
        gate_pool = sorted(random.Random(0).sample(pool_paths, args.gate_k))  # fixed subset
    if pool_paths:
        print(f"[ppo] league={len(pool_paths)} bots, gate={len(gate_pool)} bots "
              f"({'fixed subset' if gate_pool is not pool_paths else 'full'})")

    def _gate(n):
        return (gate_vs_pool(net, dev, ms, gate_pool, n_per=args.gate_n_per)
                if pool_paths else gate_vs_producer(net, dev, ms, n=n, opp_path=gate_opp))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(MODELS, f"{args.init}.pt"), map_location=dev, weights_only=False)
    net = BCPolicy(**ck["cfg"]).to(dev)
    missing, unexpected = net.load_state_dict(ck["state"], strict=False)
    print(f"[ppo] dev={dev} init={args.init} (missing={len(missing)} value-head keys)")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    teacher = None
    if args.beta_kl > 0:
        teacher = BCPolicy(**ck["cfg"]).to(dev)
        teacher.load_state_dict(net.state_dict())
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[ppo] KL-to-BC anchor beta={args.beta_kl}")
    ms = 6.0

    # static league pool: kuni05 (producer-class) + frozen BC; PFSP self-snapshots
    # grow as the policy improves (always a real challenge -> a learning gradient).
    static_pool = []
    if args.prod_games > 0:
        static_pool.append(("kuni05", load_agent(args.league_opp)))
        static_pool.append(("bc", net_agent(snapshot_net(net, ck["cfg"], dev), dev, ms)))
        print(f"[ppo] league: kuni05 + frozen-BC + PFSP snaps (every {args.snap_every})")
    snapshots = []   # (name, callable) — serial-mode PFSP
    snap_dir = os.path.join(MODELS, "snaps")
    snap_paths = []  # parallel-mode PFSP: ckpt file paths shipped to workers

    pr = None
    if args.workers > 1:
        from .parallel import ParallelRollout
        opp_paths = pool_paths or ([args.league_opp] if args.prod_games > 0 else None)
        pr = ParallelRollout(ck["cfg"], args.workers, opp_paths=opp_paths)
        print(f"[ppo] parallel rollout: {args.workers} CPU workers"
              + (f"  + PFSP self-snapshots every {args.snap_every}"
                 if args.snap_every else ""))

    gate_name = "pool" if pool_paths else ("BC" if gate_opp else "producer")
    base = _gate(args.gate_n)
    print(f"[ppo] iter0 gate WR vs {gate_name} = {base:.3f}")
    best = base
    ent_coef = args.ent          # adapted each iter when --ent-target > 0
    for it in range(1, args.iters + 1):
        t0 = time.time()
        net.eval()
        vs_wr = -1.0
        if pr is not None:
            pr.broadcast(net)
            seeds = [1000 + it * args.games + i for i in range(args.games)]
            buf, st = pr.selfplay(seeds, args.max_steps, ms, args.shape_w, temp=args.temp)
            if args.prod_games > 0:
                pseeds = [500000 + it * args.prod_games + i for i in range(args.prod_games)]
                base = pool_paths or [args.league_opp]
                league = base + snap_paths                       # + PFSP self-snapshots
                w = [1.0] * len(base) + [2.0] * len(snap_paths)   # snapshots weighted up
                picks = random.choices(league, weights=w, k=args.prod_games)
                pbuf, pst = pr.vs_agents(pseeds, picks, args.max_steps, ms, args.shape_w, temp=args.temp)
                buf = merge_bufs(buf, pbuf); vs_wr = pst["vs_opp_wr"]
        else:
            states = fresh_states(args.games, seed0=1000 + it * args.games)
            buf, st = rollout_selfplay(net, states, args.max_steps, dev, ms, args.shape_w)
            if args.prod_games > 0:
                pool = static_pool + snapshots
                weights = [1.0, 1.0][:len(static_pool)] + [2.0] * len(snapshots)
                pick = random.choices(range(len(pool)), weights=weights, k=args.prod_games)
                opp_agents = [pool[i][1] for i in pick]
                pstates = fresh_states(args.prod_games, seed0=500000 + it * args.prod_games)
                pbuf, pst = rollout_vs_agent(net, pstates, opp_agents, args.max_steps, dev, ms, args.shape_w)
                buf = merge_bufs(buf, pbuf); vs_wr = pst["vs_opp_wr"]
        net.train()
        info = ppo_update(net, opt, buf, dev, bs=args.ppo_bs, ent_coef=ent_coef,
                          teacher=teacher, beta_kl=args.beta_kl, temp=args.temp)
        if args.ent_target > 0:   # dynamic exploration: nudge ent_coef toward the target
            ent_coef = float(min(0.2, max(1e-4,
                       ent_coef * math.exp(0.7 * (args.ent_target - info.get("ent", args.ent_target))))))
        line = (f"it{it:03d} {time.time()-t0:5.1f}s sp_wr={st['selfplay_wr_seat0']:.2f} "
                f"vsP={vs_wr:.2f} trans={len(buf['tok'])} pol={info.get('pol',0):.3f} "
                f"v={info.get('v',0):.3f} ent={info.get('ent',0):.2f} "
                f"entc={ent_coef:.3f} "
                f"kl={info.get('kl',0):.3f} klT={info.get('klT',0):.3f} clipf={info.get('clipf',0):.2f}")
        if it % args.gate_every == 0:
            wr = _gate(args.gate_n)
            line += f"  ||  GATE wr_vs_{gate_name}={wr:.3f}"
            if wr >= best:
                best = wr
                torch.save({"state": net.state_dict(), "cfg": ck["cfg"]},
                           os.path.join(MODELS, f"{args.out}.pt"))
                line += " *"
        print(line, flush=True)
        if args.snap_every and it % args.snap_every == 0:
            if pr is not None:                                    # parallel: ship snapshot as a ckpt file
                os.makedirs(snap_dir, exist_ok=True)
                sp = os.path.join(snap_dir, f"{args.out}_snap{it}.pt")
                torch.save({"state": net.state_dict(), "cfg": ck["cfg"]}, sp)
                snap_paths.append(sp)
                if len(snap_paths) > args.max_snaps:
                    old = snap_paths.pop(0)
                    try:
                        os.remove(old)
                    except OSError:
                        pass
                print(f"[ppo]   + PFSP snapshot {os.path.basename(sp)} (snaps={len(snap_paths)})", flush=True)
            else:                                                # serial: in-process callable
                snapshots.append((f"snap{it}", net_agent(snapshot_net(net, ck["cfg"], dev), dev, ms)))
                if len(snapshots) > args.max_snaps:
                    snapshots.pop(0)
                print(f"[ppo]   + PFSP snapshot (pool now {len(static_pool)+len(snapshots)})", flush=True)
    if pr is not None:
        pr.close()
    print(f"[ppo] best gate WR vs producer = {best:.3f}")


if __name__ == "__main__":
    main()

