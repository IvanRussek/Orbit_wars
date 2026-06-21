"""crux_v1 = combined_v1 (Producer V2 + flcombo 2p + mean4p 4p) + CRUX-ROLLOUT SEARCH (2p).

On a few CONTESTED 2p turns/game, spend the overage pool doing deep rollout over K whole-board
target-permutation plans (producer-both-sides, value_mlp_v3 terminal) and commit the argmax --
recovering producer's suboptimal target SELECTION (oracle: 31% of contested states flippable,
deep-rollout recovery 0.88). Byte-identical to combined_v1 off-crux and in 4p, with a hard
overage budget guard -> cannot time out or regress below combined_v1.

Local gate (vs producer, 2p): value-terminal 0.74-0.81, margin-terminal 0.65 (deep rollout
itself, no learned model) -- contention-immune sim gates.
"""
import os, sys, math, copy, json, time
import numpy as np

try:                       # kaggle exec's the agent with NO __file__ -> fall back to cwd
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
sys.path.insert(0, HERE)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch
torch.set_grad_enabled(False)
try:
    torch.set_num_threads(1)   # producer ~10.5ms (vs ~25ms default thread-thrash) -> crux fits budget
except Exception:
    pass
import producer_core as pm
import _cruxsim as S
import _cruxorb as OB
import random
try:
    import _polkit as POL
except Exception:
    POL = None

# ---------- crux params (env-overridable for sweeping; defaults == pcrux_v1) ----------
def _ef(n, d):
    try: return float(os.environ.get(n, d))
    except Exception: return float(d)
def _ei(n, d):
    try: return int(float(os.environ.get(n, d)))
    except Exception: return int(d)
MAX_CRUX = _ei("CX_MAXCRUX", 10)        # max deep searches per game (overage budget)
K_HORIZON = _ei("CX_KHOR", 18)
CRUX_LO, CRUX_HI = _ef("CX_LO", 0.34), _ef("CX_HI", 0.66)    # value_mlp band = contested
CRUX_MARGIN = _ef("CX_MARGIN", 0.04)            # deviate only if best plan beats base by this
KEYS = ["base", "enemyprod", "streamcat", "cheapest", "neareta", "droplow"]  # best alts first
NKEYS = _ei("CX_NKEYS", 3)               # full-depth REORDER candidates per turn
POL_M = _ei("CX_POLM", 8)                # strong-policy SAMPLES per turn (sparse-strike sets crux can't express)
# --- BULLETPROOF TIMING (Kaggle enforces actTimeout=1s + 60s overage pool) ---
OVERAGE_FLOOR = _ef("CX_FLOOR", 30.0)   # keep >=N s overage in reserve for base plans (never exhaust pool)
PER_TURN_CAP = _ef("CX_CAP", 3.5)       # HARD wall-clock cap per crux turn (deadline checked every rollout tick)
CRUX_STEP_MIN = 3       # no crux on cold-start turns (producer warmup)
CRUX_STEP_MAX = _ei("CX_STEPMAX", 230)  # no crux in late game (slow states, usually decided)
MAX_STEPS = 498

# ---------- value_mlp_v3 ----------
_VAL = None


def _val():
    global _VAL
    if _VAL is None:
        vd = json.load(open(os.path.join(HERE, "value_mlp_v3.json")))
        _VAL = {k: np.asarray(v, dtype=np.float64) for k, v in vd.items()}
    return _VAL


def _fleet_speed(s):
    return 1.0 + min(5.0, math.log2(max(s, 1.0)))


def _row_features(row, me, players):
    t = row["t"]; P = row["planets"]
    mine = [p for p in P if p[1] == me]
    opps = [p for p in P if p[1] >= 0 and p[1] != me]
    neut = [p for p in P if p[1] == -1]
    myfl = sum(f[1] for f in row["fleets"] if f[0] == me)
    oppfl = sum(f[1] for f in row["fleets"] if f[0] >= 0 and f[0] != me)
    if not mine and not myfl:
        return None
    ms = sum(p[5] for p in mine) + myfl
    os_ = sum(p[5] for p in opps) + oppfl
    mp = sum((p[6] if len(p) > 6 else 1.0) for p in mine)
    op = sum((p[6] if len(p) > 6 else 1.0) for p in opps)
    def centroid(pl):
        return (50.0, 50.0) if not pl else (sum(p[2] for p in pl) / len(pl), sum(p[3] for p in pl) / len(pl))
    mc, oc = centroid(mine), centroid(opps)
    def disp(pl, c):
        return 0.0 if not pl else sum(math.hypot(p[2] - c[0], p[3] - c[1]) for p in pl) / len(pl)
    base = [t / 500.0, 1.0 if players == 4 else 0.0,
            len(mine), ms, mp, max([p[5] for p in mine], default=0.0), myfl,
            len(opps), os_, op, max([p[5] for p in opps], default=0.0), oppfl,
            len(neut), sum(p[5] for p in neut), sum((p[6] if len(p) > 6 else 1.0) for p in neut),
            ms / max(os_, 1.0), mp / max(op, 1.0), len(mine) / max(len(opps), 1),
            myfl / max(ms, 1.0),
            math.hypot(mc[0] - 50, mc[1] - 50), math.hypot(oc[0] - 50, oc[1] - 50),
            math.hypot(mc[0] - oc[0], mc[1] - oc[1]), disp(mine, mc), disp(opps, oc)]
    def front_dist(pl, ec):
        if not pl:
            return 70.0
        wts = [(p[6] if len(p) > 6 else 1.0) for p in pl]; tot = sum(wts) or 1.0
        return sum(w * math.hypot(p[2] - ec[0], p[3] - ec[1]) for w, p in zip(wts, pl)) / tot
    def top3(pl):
        g = sorted((p[5] for p in pl), reverse=True); return (g + [0.0, 0.0, 0.0])[:3]
    def ready_mass(pl, en):
        if not pl or not en:
            return 0.0
        tot = 0.0
        for p in pl:
            s = p[5]
            if s <= 0:
                continue
            d = min(math.hypot(p[2] - e[2], p[3] - e[3]) for e in en)
            if d / _fleet_speed(s) <= 5.0:
                tot += s
        return tot
    def contested(pl, oc_, ec):
        return sum(1 for p in pl if math.hypot(p[2] - ec[0], p[3] - ec[1]) < math.hypot(p[2] - oc_[0], p[3] - oc_[1]))
    _, mg2, mg3 = top3(mine); _, og2, og3 = top3(opps)
    extra = [front_dist(mine, oc), front_dist(opps, mc), mg2, mg3, og2, og3,
             ready_mass(mine, opps), ready_mass(opps, mine),
             contested(mine, mc, oc), contested(opps, oc, mc),
             myfl / max(os_, 1.0), oppfl / max(ms, 1.0)]
    return base + extra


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


# ---------- candidate target-permutation plans ----------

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


def _make_plan(key, base_moves, state):
    planets = state["planets"]; av = state["angular_velocity"]; me = state.get("_me", 0)
    pmap = {p[0]: p for p in planets}
    if key == "base":
        return [list(m) for m in base_moves]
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


# ---------- planner wrappers + rollout ----------

def _obs_dict(state, pid, players):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state["initial_planets"]], "comets": state["comets"],
            "comet_planet_ids": list(state["comet_planet_ids"]), "angular_velocity": state["angular_velocity"],
            "next_fleet_id": state["next_fleet_id"], "step": state["step"], "player": pid,
            "episode_steps": MAX_STEPS, "remainingOverageTime": 2.0}


def _plan(state, pid, cfg, mem, players):
    o = _obs_dict(state, pid, players)
    ot = pm.single_obs_to_tensor(o, player_id=pid)
    row = pm.run_turn(ot, config=cfg, player_count=players, memory=mem)
    return pm.sparse_action_row_to_moves(row, o, player_id=pid)


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _rollout(state0, t0, me, plan_action, cfg, players, horizon, deadline=None):
    """Returns terminal eval, or None if the wall-clock deadline is hit mid-rollout
    (so the caller can abort safely and never overrun the per-turn budget)."""
    state = copy.deepcopy(state0)
    mems = [pm.ProducerLiteMemory() for _ in range(players)]
    end = min(MAX_STEPS, t0 + horizon)
    for t in range(t0, end):
        if deadline is not None and time.perf_counter() > deadline:
            return None
        acts = [plan_action if (pid == me and t == t0)
                else _plan(state, pid, cfg, mems[pid], players) for pid in range(players)]
        S.step(state, acts, players)
        if _elim(state, me):
            return -1.0
        if all(_elim(state, p) for p in range(players) if p != me):
            return 1.0
    return value_of(state, me, players)


# ---------- agent ----------

def _players_from_obs(obs):
    owners = [int(obs.get("player", 0))]
    for p in obs.get("planets", []):
        if len(p) > 1:
            owners.append(int(p[1]))
    for f in obs.get("fleets", []):
        if len(f) > 1:
            owners.append(int(f[1]))
    return 4 if max(owners, default=0) >= 2 else 2


_MEM = pm.ProducerLiteMemory()
_STATE = {"crux": 0, "last_step": -1}
_RNG = random.Random(12345)

try:                       # preload value_mlp weights at import (keep turn-0 fast)
    _val()
except Exception:
    pass

_POL = None
if POL is not None:        # load strong-BC policy (candidate proposer); None -> pure-crux fallback
    try:
        _POL = POL.load_policy(os.path.join(HERE, "policy.pt"))
    except Exception:
        _POL = None


def agent(obs):
    base_moves = []
    try:
        step = int(obs.get("step", 0))
        if step == 0 or step < _STATE["last_step"]:
            _MEM.reset(); _STATE["crux"] = 0
        _STATE["last_step"] = step
        me = int(obs.get("player", 0))
        players = _players_from_obs(obs)
        cfg = pm.CONFIG_4P if players >= 4 else pm.ProducerLiteConfig()
        ot = pm.single_obs_to_tensor(obs, player_id=me)
        base_row = pm.run_turn(ot, config=cfg, player_count=players, memory=_MEM)
        base_moves = pm.sparse_action_row_to_moves(base_row, obs, player_id=me)

        # crux search only in 2p, within overage budget
        if players != 2 or not base_moves:
            return base_moves
        overage = float(obs.get("remainingOverageTime", 60.0))
        if (overage < OVERAGE_FLOOR + 2.0 or _STATE["crux"] >= MAX_CRUX
                or step < CRUX_STEP_MIN or step > CRUX_STEP_MAX):
            return base_moves
        state = S.state_from_obs(obs); state["_me"] = me
        v = value_of(state, me, players)
        if not (CRUX_LO <= v <= CRUX_HI):
            return base_moves

        # HARD per-turn budget: small wall-cap AND only spend a fraction of spare overage,
        # so a single turn can never exhaust the pool (even on a slow container).
        budget = min(PER_TURN_CAP, max(0.0, (overage - OVERAGE_FLOOR) * 0.4))
        if budget < 0.6:
            return base_moves
        deadline = time.perf_counter() + budget
        best_plan, best_v, base_v = base_moves, None, None
        # candidate set: base (for base_v) -> POLICY samples (the lift) -> crux reorders -> HOLD.
        cand_plans = [("base", [list(m) for m in base_moves])]
        if _POL is not None:
            try:
                cand_plans.append(("polg", POL.policy_action(state, me, _POL, players)))
                for _ in range(POL_M):
                    cand_plans.append(("pols", POL.policy_action(state, me, _POL, players,
                                                                 sample=True, rng=_RNG)))
            except Exception:
                pass
        for key in KEYS[1:NKEYS]:          # reorders (skip "base")
            cand_plans.append((key, _make_plan(key, base_moves, state)))
        cand_plans.append(("hold", []))
        seen = set()
        for key, plan in cand_plans:
            if time.perf_counter() > deadline:
                break
            sig = tuple(sorted((m[0], round(m[1], 2), m[2]) for m in plan))
            if sig in seen:
                continue
            seen.add(sig)
            rv = _rollout(state, step, me, plan, cfg, players, K_HORIZON, deadline=deadline)
            if rv is None:                 # deadline hit mid-rollout -> stop, keep best-so-far
                break
            if key == "base":
                base_v = rv
            if best_v is None or rv > best_v:
                best_v, best_plan = rv, plan
        _STATE["crux"] += 1
        # deviate only if base was fully evaluated and a candidate clearly beats it
        if base_v is not None and best_v is not None and best_v > base_v + CRUX_MARGIN:
            return best_plan
        return base_moves
    except Exception:
        return base_moves
