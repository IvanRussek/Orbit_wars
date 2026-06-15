"""CRUX-ROLLOUT SEARCH bot (the oracle-validated edge, deployed).

Byte-identical to the base producer EXCEPT on a few CONTESTED "crux" turns per
game, where it spends deep rollout (the 60s overage pool on Kaggle) to choose
among K whole-board target-permutation plans by terminal value -- recovering the
producer's suboptimal target SELECTION (oracle: 31% of contested states flippable,
deep-rollout recovery 0.88).

Off-crux it returns the producer's own action -> cannot regress below base.

This module is the LOCAL prototype (imports producer + sim + value). Gated via
crux_gate.py before any packaging for Kaggle.
"""
import os, sys, copy, math, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROD = os.path.join(HERE, "submissions", os.environ.get("CRUX_BASE", "producer_v2s"))
sys.path.insert(0, HERE); sys.path.insert(0, PROD)

import sim as S
import orbital as OB
import main as pm
from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves
from oracle_gap import _row_features  # reuse the exact v3 featurizer

MAX_STEPS = 498

# ---- search params (tunable) ----
CRUX_LO, CRUX_HI = 0.34, 0.66      # value_mlp band = "contested" (crux candidate)
CRUX_MARGIN = 0.04                  # only deviate if best plan's value beats base by this
K_HORIZON = 24                      # rollout depth on crux turns
MAX_CRUX = 12                       # max crux turns to search per game (overage budget)
KEYS = ["base", "enemyprod", "streamcat", "cheapest", "neareta", "droplow", "native", "assign"]  # native/assign last
NKEYS = 6                           # how many of KEYS to evaluate per crux turn (deployable budget)

# env overrides for sweeping aggression (wider band + lower margin = deviate more = bigger edge vs producer)
CRUX_LO = float(os.environ.get("CRUX_LO", CRUX_LO))
CRUX_HI = float(os.environ.get("CRUX_HI", CRUX_HI))
CRUX_MARGIN = float(os.environ.get("CRUX_MARGIN", CRUX_MARGIN))

_VAL = None


def _val():
    global _VAL
    if _VAL is None:
        vd = json.load(open(os.path.join(HERE, "value_mlp_v3.json")))
        _VAL = {k: np.asarray(v, dtype=np.float64) for k, v in vd.items()}
    return _VAL


def value_of(state, me, players=2):
    row = {"t": state["step"], "planets": state["planets"],
           "fleets": [[f[1], f[6]] for f in state["fleets"]]}
    f = _row_features(row, me, players)
    if f is None:
        return 0.0
    V = _val()
    x = (np.asarray(f, dtype=np.float64) - V["mu"]) / V["sd"]
    h = np.maximum(0.0, V["w0"] @ x + V["b0"])
    h = np.maximum(0.0, V["w2"] @ h + V["b2"])
    o = float((V["w4"] @ h + V["b4"]).reshape(-1)[0])
    return 1.0 / (1.0 + math.exp(-o))


# ---- candidate target-permutation plans (re-aim producer's own full-drain launches) ----

def _reaim(src_p, ships, tgt_p, av, planets):
    si = OB.solve_intercept(src_p[2], src_p[3], tgt_p, ships, av)
    if si is None:
        return None
    ang = si[0]
    kind, pid, _ = OB.first_collision(src_p, ang, ships, planets, av)
    return ang if (kind == "planet" and pid == tgt_p[0]) else None


def _candidates(planets, me, mode):
    nonown = [p for p in planets if p[1] != me]
    if mode == "enemyprod":
        return sorted(nonown, key=lambda p: (p[1] == -1, -p[6], p[5]))
    if mode == "cheapest":
        return sorted(nonown, key=lambda p: p[5])
    if mode == "neareta":
        return nonown
    if mode == "streamcat":
        enemy = [p for p in nonown if p[1] != -1]
        pool = enemy if enemy else nonown
        return sorted(pool, key=lambda p: -p[6])[:1] or nonown[:1]
    return nonown


def _assign_plan(base_moves, planets, av, me, pmap):
    """COMBINATORIAL target assignment: keep producer's sources+ship-counts, but re-pick targets
    OPTIMALLY via Hungarian (one strong candidate vs 6 heuristics -> fewer rollouts = cheaper + smarter).
    cost[s,t] = ships_needed(t, eta); value[t] = production (+ enemy-deny bonus); maximize captured value."""
    targets = [p for p in planets if p[1] != me]
    if not targets or not base_moves:
        return [list(m) for m in base_moves]
    def tval(t):
        return float(t[6]) * (1.6 if t[1] >= 0 else 1.0)   # production; enemy worth more (denies opp)
    nS, nT = len(base_moves), len(targets); NEG = -1e6
    V = np.full((nS, nT), NEG, dtype=np.float64); etas = {}
    for i, (src_id, _, ships) in enumerate(base_moves):
        sp = pmap.get(src_id)
        if sp is None:
            continue
        for j, t in enumerate(targets):
            if t[0] == src_id:
                continue
            si = OB.solve_intercept(sp[2], sp[3], t, ships, av)
            if si is None:
                continue
            if ships >= OB.ships_needed(t, si[1], me):
                V[i, j] = tval(t)
    assign = {}
    try:
        from scipy.optimize import linear_sum_assignment
        ri, ci = linear_sum_assignment(-V)
        for r, c in zip(ri, ci):
            if V[r, c] > NEG / 2:
                assign[r] = c
    except Exception:
        used = set()
        for i in sorted(range(nS), key=lambda i: -V[i].max()):
            for j in sorted(range(nT), key=lambda j: -V[i, j]):
                if V[i, j] <= NEG / 2:
                    break
                if j not in used:
                    assign[i] = j; used.add(j); break
    out = [list(m) for m in base_moves]
    for i, (src_id, _, ships) in enumerate(base_moves):
        if i not in assign:
            continue
        sp = pmap.get(src_id); na = _reaim(sp, ships, targets[assign[i]], av, planets)
        if na is not None:
            out[i][1] = na
    return out


NATIVE_RESERVE = 2


def _native_plan(planets, av, me):
    """UN-ANCHORED native policy (ignores producer's launches entirely): from each owned planet,
    surgically capture the best value-per-ship target with EXACTLY ships_needed+reserve (not full-drain),
    keep a reserve, hold if nothing affordable. Frees ship-count + source + timing -> escapes producer."""
    targets = [p for p in planets if p[1] != me]
    if not targets:
        return []
    moves = []
    for s in planets:
        if s[1] != me:
            continue
        avail = int(s[5])
        if avail < FAST_MIN_SHIPS:
            continue
        best = None; bestval = -1.0; bestneed = 0; bestang = None
        for t in targets:
            if t[0] == s[0]:
                continue
            si = OB.solve_intercept(s[2], s[3], t, avail, av)
            if si is None:
                continue
            need = OB.ships_needed(t, si[1], me)
            if need + NATIVE_RESERVE > avail:
                continue
            val = float(t[6]) * (1.6 if t[1] >= 0 else 1.0) / max(need, 1)   # production value per ship
            if val > bestval:
                bestval = val; best = t; bestneed = need; bestang = si[0]
        if best is not None:
            moves.append([s[0], bestang, bestneed + NATIVE_RESERVE])
    return moves


def _make_plan(key, base_moves, state):
    planets = state["planets"]; av = state["angular_velocity"]; me = state.get("_me", 0)
    pmap = {p[0]: p for p in planets}
    if key == "base":
        return [list(m) for m in base_moves]
    if key == "native":
        return _native_plan(planets, av, me)
    if key == "assign":
        return _assign_plan(base_moves, planets, av, me, pmap)
    if key == "droplow":
        if len(base_moves) <= 1:
            return [list(m) for m in base_moves]
        j = min(range(len(base_moves)), key=lambda i: base_moves[i][2])
        return [list(m) for i, m in enumerate(base_moves) if i != j]
    cand = _candidates(planets, me, key)
    if not cand:
        return [list(m) for m in base_moves]
    order = sorted(range(len(base_moves)), key=lambda i: -base_moves[i][2])
    out = [list(m) for m in base_moves]
    for rank, i in enumerate(order):
        src_id, _, ships = base_moves[i]
        src_p = pmap.get(src_id)
        if src_p is None:
            continue
        if key == "streamcat":
            tgt = cand[0]
        elif key == "neareta":
            tgt = sorted(cand, key=lambda p: math.hypot(p[2] - src_p[2], p[3] - src_p[3]))[0]
        else:
            tgt = cand[rank % len(cand)]
        if tgt[0] == src_id:
            continue
        na = _reaim(src_p, ships, tgt, av, planets)
        if na is not None:
            out[i][1] = na
    return out


# ---- planner wrappers ----

def _obs_dict(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state["initial_planets"]], "comets": state["comets"],
            "comet_planet_ids": list(state["comet_planet_ids"]), "angular_velocity": state["angular_velocity"],
            "next_fleet_id": state["next_fleet_id"], "step": state["step"], "player": pid,
            "episode_steps": MAX_STEPS}


def _plan(state, pid, cfg, mem, players):
    o = _obs_dict(state, pid)
    ot = single_obs_to_tensor(o, player_id=pid)
    row = pm.run_turn(ot, config=cfg, player_count=players, memory=mem)
    return sparse_action_row_to_moves(row, o, player_id=pid)


import az_train as _AZ
_CLONE = {}
CLONE_MODEL = os.environ.get("CLONE_MODEL", "az_gd0.pt")


def _load_clone():
    if not _CLONE:
        import torch, torch.nn as nn
        torch.set_grad_enabled(False)
        d = torch.load(os.path.join(HERE, "models", CLONE_MODEL), map_location="cpu", weights_only=False)
        net = _AZ.make_net(torch, nn, **(d.get("cfg") or {})); net.load_state_dict(d["state"]); net.eval()
        _CLONE["net"] = net; _CLONE["torch"] = torch
    return _CLONE


def _clone_plan(state, me, players=2):
    """FAST producer-clone rollout policy (~2ms vs producer 17ms): az_gd0 BC net, greedy, solve_intercept aim.
    Weak as an actor (0.0) but a fast PRODUCER-LIKE rollout model -> 8x cheaper search within budget."""
    c = _load_clone(); torch = c["torch"]; net = c["net"]
    planets = state["planets"]; fleets = state["fleets"]; av = state["angular_velocity"]
    n = len(planets)
    if n == 0 or n > _AZ.MAX_P:
        return []
    P, M = _AZ._planet_feats(planets, me); G = _AZ._glob_feats(planets, fleets, me, state.get("step", 0))
    lg, sz, _ = net(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0), torch.tensor(G).unsqueeze(0))
    lg = lg[0].numpy(); sz = sz[0].numpy(); moves = []
    for i, p in enumerate(planets[:_AZ.MAX_P]):
        if p[1] != me or p[5] < 2:
            continue
        j = int(lg[i].argmax())
        if j >= n or j == _AZ.MAX_P:
            continue
        tgt = planets[j]; ships = min(int(p[5]), max(2, int(round(float(sz[i]) * p[5]))))
        si = OB.solve_intercept(p[2], p[3], tgt, ships, av)
        if si is not None:
            moves.append([p[0], si[0], ships])
    return moves


FAST_MIN_SHIPS = 4


def _fast_plan(state, me, players=2):
    """CHEAP rollout policy (~0.5ms vs producer 15ms): greedy nearest-cheapest capture, full-drain.
    Crude vs producer but LAUNCHES (frozen-rollout was dead) -> plausible dynamics at 30x the speed."""
    planets = state["planets"]; av = state["angular_velocity"]
    targets = [p for p in planets if p[1] != me]
    if not targets:
        return []
    moves = []
    for s in planets:
        if s[1] != me or s[5] < FAST_MIN_SHIPS:
            continue
        ships = int(s[5]); best = None; bestkey = 1e18
        for t in targets:
            if t[0] == s[0] or ships <= t[5]:
                continue                                   # can't capture (rough)
            d = (t[2] - s[2]) ** 2 + (t[3] - s[3]) ** 2
            key = d - (t[6] * 400.0 if t[1] >= 0 else 0.0)  # nearer + enemy-production preferred
            if key < bestkey:
                bestkey = key; best = t
        if best is not None:
            si = OB.solve_intercept(s[2], s[3], best, ships, av)
            if si is not None:
                moves.append([s[0], si[0], ships])
    return moves


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _winner(sc, me):
    mx = max(sc)
    if mx <= 0:
        return 0
    return 1 if sc[me] == mx else -1


ROLLOUT_MODE = "producer"     # "producer" (accurate) | "frozen" (cheap)
TERMINAL_MODE = "value"       # "value" (value_mlp_v3) | "margin" (ship-margin, no learned model)
OPP_CFG = None                # rollout opponent config (None = same as self). Set to vanilla
                              # v2s to model the dominant ladder clone class.


def _v2s_cfg():
    import dataclasses
    return dataclasses.replace(pm.ProducerLiteConfig(), max_offensive_targets=12,
                               min_ships_to_launch=4.0)


def _terminal(state, me, players):
    if TERMINAL_MODE == "margin":
        sc = S.score(state, players); tot = sum(sc) or 1.0
        return (sc[me] - max(sc[p] for p in range(players) if p != me)) / tot
    return value_of(state, me, players)


def _rollout(state0, t0, me, plan_action, cfg, players, horizon):
    """plan at t0 for `me`, base policy both sides after; terminal eval.
    mode 'frozen' = no further launches either side (cheap, deployable test)."""
    state = copy.deepcopy(state0)
    frozen = (ROLLOUT_MODE == "frozen"); fast = (ROLLOUT_MODE == "fast"); clone = (ROLLOUT_MODE == "clone")
    mems = None if (frozen or fast or clone) else [pm.ProducerLiteMemory() for _ in range(players)]
    end = min(MAX_STEPS, t0 + horizon)
    for t in range(t0, end):
        if frozen:
            acts = [plan_action if pid == me and t == t0 else [] for pid in range(players)]
        elif fast:
            acts = [plan_action if (pid == me and t == t0) else _fast_plan(state, pid, players)
                    for pid in range(players)]
        elif clone:
            acts = [plan_action if (pid == me and t == t0) else _clone_plan(state, pid, players)
                    for pid in range(players)]
        else:
            acts = [plan_action if (pid == me and t == t0)
                    else _plan(state, pid, (cfg if pid == me else (OPP_CFG or cfg)),
                               mems[pid], players) for pid in range(players)]
        S.step(state, acts, players)
        if _elim(state, me):
            return -1.0
        if all(_elim(state, p) for p in range(players) if p != me):
            return 1.0
    return _terminal(state, me, players)


PESS_LAMBDA = 0.15


def _rollout_pess(state0, t0, me, plan_action, cfg, players, horizon):
    """Pessimistic-ensemble judge (mirrors the deployed pcrux_pess): leaf scored by
    min(value_mlp, ship-margin) - PESS_LAMBDA*overcommit. Elimination -> -1/+1."""
    state = copy.deepcopy(state0)
    mems = [pm.ProducerLiteMemory() for _ in range(players)]
    end = min(MAX_STEPS, t0 + horizon)
    for t in range(t0, end):
        acts = [plan_action if (pid == me and t == t0)
                else _plan(state, pid, (cfg if pid == me else (OPP_CFG or cfg)), mems[pid], players)
                for pid in range(players)]
        S.step(state, acts, players)
        if _elim(state, me):
            return -1.0
        if all(_elim(state, p) for p in range(players) if p != me):
            return 1.0
    val = value_of(state, me, players)
    opp = [p for p in range(players) if p != me]
    sm = (sum(p[5] for p in state["planets"] if p[1] == me)
          + sum(f[6] for f in state["fleets"] if f[1] == me))
    so = max((sum(p[5] for p in state["planets"] if p[1] == o)
              + sum(f[6] for f in state["fleets"] if f[1] == o)) for o in opp) if opp else 0.0
    tot = sm + so + 1.0
    margin01 = 0.5 + 0.5 * (sm - so) / tot
    inflight = sum(f[6] for f in state["fleets"] if f[1] == me)
    overcommit = inflight / (sm + 1.0)
    return min(val, margin01) - PESS_LAMBDA * overcommit


def crux_decide(state, me, cfg, mem, players, budget):
    """Return (moves, used_crux_bool). state is a sim state dict."""
    base_moves = _plan(state, me, cfg, mem, players)
    if budget["used"] >= MAX_CRUX:
        return base_moves, False
    v = value_of(state, me, players)
    if not (CRUX_LO <= v <= CRUX_HI):
        return base_moves, False                 # not contested -> trust producer
    if not base_moves:
        return base_moves, False
    state = dict(state); state["_me"] = me
    best_plan, best_v = base_moves, None
    base_v = None
    for key in KEYS[:NKEYS]:
        plan = _make_plan(key, base_moves, state)
        rv = _rollout(state, state["step"], me, plan, cfg, players, K_HORIZON)
        if key == "base":
            base_v = rv
        if best_v is None or rv > best_v:
            best_v, best_plan = rv, plan
    budget["used"] += 1
    if base_v is not None and best_v > base_v + CRUX_MARGIN:
        return best_plan, True
    return base_moves, False
