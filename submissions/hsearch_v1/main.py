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

# ---------- hsearch (G2) params -- heavy-search / Jake-recipe via search ----------
# vs pcrux_v1: FULL overage budget (MAX_CRUX 10->60, FLOOR 30->12 = use the pool like bowwow),
# WIDER contested band (search more turns), + Jake candidate generators (strike/enemy-prod stream).
# Value-led terminal, ZERO conservatism (unchanged from pcrux_v1, the ladder-best selection).
MAX_CRUX = 60           # was 10 -- the untested lever: search MANY turns, drain overage as forward base
K_HORIZON = 18          # covers Jake's stream flip window (70% flip <=8t)
CRUX_LO, CRUX_HI = 0.30, 0.70    # was 0.34-0.66 -- wider "contested" band -> search more turns
CRUX_MARGIN = 0.04               # deviate only if best plan beats base by this
# Jake recipe = strike grammar (overwhelming single/double strike) + enemy-prod stream (sustained
# sub-floor waves at richest enemy production -- producer's beta-floor blocks these; the value-led
# rollout supplies the SELECTIVITY our crude grafts lacked).
KEYS = ["base", "enemyprod", "streamcat", "cheapest", "neareta", "droplow"]  # reorder keys
STRIKE_KEYS = ["strike1", "strike2", "strike3", "estream"]   # Jake concentration/stream candidates
NKEYS = 3                # full-depth REORDER candidates per turn
POL_M = 8                # strong-policy SAMPLES per turn (sparse-strike sets crux can't express)
STREAM_RESERVE = 0.15    # estream keeps this frac of garrison on source (less suicidal than full strike)
# --- EXTRA strike candidates for the UNBOUNDED TEACHER role (default OFF = the shipped floor
# stays byte-identical). Set HS_EXTRA_STRIKES=1 when running hsearch as the anchored-SP RL
# teacher so the search proposes richer concentration plans the producer/base never generates:
#   synccap    = minimum-winning consolidation onto the richest-production enemy (cheapest
#                WINNING force = enemy_at_arrival+1, fanned from the nearest sources)
#   leaderbash = full concentration onto the LARGEST enemy garrison (anti-snowball / leader-suppress)
#   cometgrab  = capture a comet planet reachable BEFORE it expires (comet-life aware)
# Stronger/odder candidates -> stronger distilled labels; the value-led rollout + CRUX_MARGIN
# guard still decide whether any candidate is actually committed, so this cannot regress play.
EXTRA_STRIKES = os.environ.get("HS_EXTRA_STRIKES", "0") == "1"
EXTRA_KEYS = ["synccap", "leaderbash", "cometgrab", "snipe", "finishweak"]
# --- BULLETPROOF TIMING (Kaggle enforces actTimeout=1s + 60s overage pool) ---
OVERAGE_FLOOR = 12.0    # was 30 -- keep >=12s reserve; spend the rest as a forward base (never exhaust)
PER_TURN_CAP = 3.5      # HARD wall-clock cap per crux turn (deadline checked every rollout tick)
CRUX_STEP_MIN = 3       # no crux on cold-start turns (producer warmup)
CRUX_STEP_MAX = 240     # no crux in late game (slow states, usually decided)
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


def _comet_life(state):
    """{planet_id: remaining ticks on its comet path}. Mirrors _cruxsim expiry
    (idx >= len(path) -> expired)."""
    out = {}
    for g in state.get("comets", []) or []:
        idx = g.get("path_index", 0)
        paths = g.get("paths", [])
        for i, pid in enumerate(g.get("planet_ids", [])):
            if i < len(paths):
                out[pid] = max(0, len(paths[i]) - idx)
    return out


def _incoming(planets, fleets, av):
    """(by, eta): by[pid][owner]=incoming ships, eta[pid][owner]=soonest arrival tick, from
    in-flight fleets. Powers the top-2-attacker gate (#1047: a 3rd attacker is erased) + snipe."""
    by, eta = {}, {}
    for f in (fleets or []):
        if len(f) < 7 or int(f[0]) < 0:
            continue
        owner, fx, fy, ang, fsh = int(f[1]), float(f[2]), float(f[3]), float(f[4]), float(f[6])
        if fsh < 1:
            continue
        try:
            kind, hid, tick = OB.first_collision([-1, owner, fx, fy, 0.0, fsh, 0], ang, fsh, planets, av)
        except Exception:
            continue
        if kind == "planet":
            hid = int(hid)
            by.setdefault(hid, {})[owner] = by.setdefault(hid, {}).get(owner, 0.0) + fsh
            e = eta.setdefault(hid, {}); e[owner] = min(e.get(owner, 1e9), tick)
    return by, eta


def _third_force(tgt_id, by, me):
    """True if >=2 OTHER owners are already attacking tgt -> our fleet would be the erased 3rd."""
    return sum(1 for o, s in by.get(int(tgt_id), {}).items() if o != me and s > 0) >= 2


def _minwin(planets, me, av, tgt, srcs, full=False, reserve=0.0, need_override=None):
    """Concentrate force from `srcs` onto `tgt`: minimum-winning (ships_needed at the nearest
    source's ETA, or `need_override` if given, filled across sources) or full-drain. Every launch
    is re-aimed and validated by first_collision (via _reaim) so it actually lands on tgt."""
    out = []
    need = None
    for src in srcs:
        if src[0] == tgt[0] or src[5] <= 1:
            continue
        si = OB.solve_intercept(src[2], src[3], tgt, src[5], av)
        if si is None:
            continue
        if full:
            ships = int(src[5] * (1.0 - reserve))
        else:
            if need is None:
                need = int(need_override) if need_override is not None else OB.ships_needed(tgt, si[1], me)
            ships = min(int(src[5]) - 1, need)
        if ships <= 0:
            continue
        na = _reaim(src, ships, tgt, av, planets)
        if na is not None:
            out.append([src[0], na, ships])
            if not full and need is not None:
                need -= ships
                if need <= 0:
                    break
    return out


def _make_plan(key, base_moves, state):
    planets = state["planets"]; av = state["angular_velocity"]; me = state.get("_me", 0)
    fleets = state.get("fleets", []) or []
    pmap = {p[0]: p for p in planets}
    if key == "base":
        return [list(m) for m in base_moves]
    if key == "droplow":
        if len(base_moves) <= 1:
            return [list(m) for m in base_moves]
        j = min(range(len(base_moves)), key=lambda i: base_moves[i][2])
        return [list(m) for i, m in enumerate(base_moves) if i != j]
    if key in ("strike1", "strike2", "strike3", "estream"):
        # Jake recipe: overwhelming concentration / sustained sub-floor stream at richest
        # ENEMY-PRODUCTION target (Jake = 86.8% of attacks on enemy, 20% below producer's floor).
        # Returns a FRESH launch set (not a re-aim of base) -> expresses moves the producer's
        # beta-floor suppresses. The value-led rollout decides if the cumulative stream is worth it.
        enemy = [p for p in planets if p[1] >= 0 and p[1] != me and p[5] >= 0]
        pool = enemy if enemy else [p for p in planets if p[1] != me]
        mine = [p for p in planets if p[1] == me and p[5] > 1]
        if not pool or not mine:
            return [list(m) for m in base_moves]
        tgt = sorted(pool, key=lambda p: -p[6])[0]            # richest enemy production
        if key == "estream":
            # sustained stream: 2 sources NEAREST the target (Jake fires single-source, but the
            # search re-commits each turn -> emergent stream), keep a small reserve (less suicidal).
            srcs = sorted(mine, key=lambda p: math.hypot(p[2] - tgt[2], p[3] - tgt[3]))[:2]
            frac = 1.0 - STREAM_RESERVE
        else:
            nsrc = {"strike1": 1, "strike2": 2, "strike3": 3}[key]
            srcs = sorted(mine, key=lambda p: -p[5])[:nsrc]   # biggest garrisons, full drain
            frac = 1.0
        out = []
        for src in srcs:
            if src[0] == tgt[0]:
                continue
            ships = int(src[5] * frac)
            if ships <= 0:
                continue
            na = _reaim(src, ships, tgt, av, planets)
            if na is not None:
                out.append([src[0], na, ships])
        return out if out else [list(m) for m in base_moves]
    if key == "synccap":          # minimum-winning consolidation on richest-prod enemy
        enemy = [p for p in planets if p[1] >= 0 and p[1] != me]
        mine = [p for p in planets if p[1] == me and p[5] > 1]
        if not enemy or not mine:
            return [list(m) for m in base_moves]
        by, _eta = _incoming(planets, fleets, av)             # top-2 gate (#1047: 3rd attacker erased)
        elig = [p for p in sorted(enemy, key=lambda p: -p[6]) if not _third_force(p[0], by, me)]
        if not elig:
            return [list(m) for m in base_moves]
        tgt = elig[0]
        srcs = sorted(mine, key=lambda p: math.hypot(p[2] - tgt[2], p[3] - tgt[3]))
        out = _minwin(planets, me, av, tgt, srcs, full=False)
        return out if out else [list(m) for m in base_moves]
    if key == "leaderbash":       # full concentration on the LARGEST enemy garrison (leader)
        enemy = [p for p in planets if p[1] >= 0 and p[1] != me]
        mine = [p for p in planets if p[1] == me and p[5] > 1]
        if not enemy or not mine:
            return [list(m) for m in base_moves]
        by, _eta = _incoming(planets, fleets, av)             # top-2 gate
        elig = [p for p in sorted(enemy, key=lambda p: -p[5]) if not _third_force(p[0], by, me)]
        if not elig:
            return [list(m) for m in base_moves]
        tgt = elig[0]
        srcs = sorted(mine, key=lambda p: -p[5])[:3]
        out = _minwin(planets, me, av, tgt, srcs, full=True)
        return out if out else [list(m) for m in base_moves]
    if key == "cometgrab":        # capture a comet planet reachable BEFORE it expires
        cids = set(state.get("comet_planet_ids", []) or [])
        mine = [p for p in planets if p[1] == me and p[5] > 1]
        cand_c = [p for p in planets if p[0] in cids and p[1] != me]
        if not cids or not mine or not cand_c:
            return [list(m) for m in base_moves]
        life = _comet_life(state)
        best = None
        for t in cand_c:
            src = min(mine, key=lambda p: math.hypot(p[2] - t[2], p[3] - t[3]))
            si = OB.solve_intercept(src[2], src[3], t, src[5], av)
            if si is None:
                continue
            # #1047 "black hole": a fleet ARRIVING the turn a comet expires is DELETED (zero
            # damage, garrison untouched). Require arriving >=1 turn early (off-by-one + the
            # comet/planet step-default desync) -> never propose a self-destructive grab.
            if si[1] + 1.0 < life.get(t[0], 1e9) and (best is None or si[1] < best[1]):
                best = (t, si[1])
        if best is None:
            return [list(m) for m in base_moves]
        tgt = best[0]
        srcs = sorted(mine, key=lambda p: math.hypot(p[2] - tgt[2], p[3] - tgt[3]))
        out = _minwin(planets, me, av, tgt, srcs, full=False)
        return out if out else [list(m) for m in base_moves]
    if key == "snipe":            # land AFTER an enemy flip, hit the depleted just-captured planet
        mine = [p for p in planets if p[1] == me and p[5] > 1]
        if not mine:
            return [list(m) for m in base_moves]
        by, eta = _incoming(planets, fleets, av)
        cands = []
        for pid, owners in by.items():
            tgt = pmap.get(int(pid))
            if tgt is None or tgt[1] == me:
                continue
            en = max((s for o, s in owners.items() if o != me), default=0.0)
            if en <= float(tgt[5]):                       # enemy won't flip it -> no snipe setup
                continue
            en_eta = min((eta[int(pid)][o] for o in owners if o != me), default=1e9)
            src = min(mine, key=lambda p: math.hypot(p[2] - tgt[2], p[3] - tgt[3]))
            si = OB.solve_intercept(src[2], src[3], tgt, src[5], av)
            if si is None or si[1] <= en_eta + 1.0:       # must arrive AFTER the flip (+margin)
                continue
            prod = tgt[6] if len(tgt) > 6 else 1.0
            est = max(1.0, en - float(tgt[5])) + prod * (si[1] - en_eta)   # depleted survivor + growth
            cands.append((si[1], tgt, int(math.ceil(est)) + 1))
        if not cands:
            return [list(m) for m in base_moves]
        cands.sort(key=lambda c: c[0])
        out = []
        for _e, tgt, need in cands[:2]:
            srcs = sorted(mine, key=lambda p: math.hypot(p[2] - tgt[2], p[3] - tgt[3]))
            out += _minwin(planets, me, av, tgt, srcs, full=False, need_override=need)
        return out if out else [list(m) for m in base_moves]
    if key == "finishweak":       # concentrate on the WEAKEST opponent; finish if nearly eliminated
        tot = {}
        for p in planets:
            if p[1] >= 0 and p[1] != me:
                tot[p[1]] = tot.get(p[1], 0.0) + p[5]
        for f in fleets:
            if len(f) >= 7 and int(f[1]) >= 0 and int(f[1]) != me:
                tot[int(f[1])] = tot.get(int(f[1]), 0.0) + f[6]
        mine = [p for p in planets if p[1] == me and p[5] > 1]
        if not tot or not mine:
            return [list(m) for m in base_moves]
        weak = min(tot, key=lambda o: tot[o])
        wpl = [p for p in planets if p[1] == weak]
        if not wpl:
            return [list(m) for m in base_moves]
        targets = wpl if tot[weak] < 110.0 else [sorted(wpl, key=lambda p: -p[6])[0]]   # finish if <110
        out = []
        for tgt in targets:
            srcs = sorted(mine, key=lambda p: math.hypot(p[2] - tgt[2], p[3] - tgt[3]))
            out += _minwin(planets, me, av, tgt, srcs, full=False)
        return out if out else [list(m) for m in base_moves]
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
        # candidate order = budget priority (loop breaks on deadline): base (for base_v) ->
        # JAKE strikes/stream (the gold lever, prioritized) -> reorders -> policy samples -> HOLD.
        cand_plans = [("base", [list(m) for m in base_moves])]
        for key in STRIKE_KEYS:            # Jake concentration / enemy-prod stream candidates
            try:
                cand_plans.append((key, _make_plan(key, base_moves, state)))
            except Exception:
                pass
        if EXTRA_STRIKES:                  # TEACHER mode: richer min-win / leader-bash / comet-grab candidates
            for key in EXTRA_KEYS:
                try:
                    cand_plans.append((key, _make_plan(key, base_moves, state)))
                except Exception:
                    pass
        for key in KEYS[1:NKEYS]:          # reorders (skip "base")
            cand_plans.append((key, _make_plan(key, base_moves, state)))
        if _POL is not None:
            try:
                cand_plans.append(("polg", POL.policy_action(state, me, _POL, players)))
                for _ in range(POL_M):
                    cand_plans.append(("pols", POL.policy_action(state, me, _POL, players,
                                                                 sample=True, rng=_RNG)))
            except Exception:
                pass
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
