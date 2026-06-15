"""ORACLE-GAP TEST (Jake-reproduce brainstorm, first move).

Question: holding producer's full-drain SIZING + SOURCES fixed, is there an
alternative whole-board TARGET assignment that scores better at terminal? i.e.
does the "no-seams" wall extend to target SELECTION, or is there an exploitable
target-reorder signal (Jake's two measured asymmetries: enemy-prod targeting +
stream-commitment)?

Method (deterministic, paired, NO gate noise):
  1. Play N producer_v2s mirror games in sim.py (comet-free). Snapshot CONTESTED
     mid-game states (tick 20..90, |score0-score1| < FRAC*total).
  2. For each state, take producer seat-0's actual move (BASE) and build K target-
     PERMUTATION plans by re-aiming the SAME (source, ships) launches at targets
     chosen by a different global key (enemy-prod-first / cheapest / nearest-eta /
     stream-concentrate / drop-lowest). Re-aim via solve_intercept, keep a launch
     only if first_collision confirms it hits that target first (sun/oob/block safe);
     else fall back to the original launch. Full-drain invariant preserved.
  3. Roll BASE + each alt to terminal with producer controlling BOTH seats from
     t0+1 (bit-exact, deterministic future). Label win/loss + terminal margin.
     Record score margin at t0+6 too (free H=6 budget-scorer signal).

Metrics:
  * ORACLE GAP = fraction of contested states where BASE loses but >=1 alt wins
    (the upside available to a perfect target-picker). Bootstrap 90% CI.
  * Per-key win-rate (which reorder helps).
  * H=6 RECOVERY = among flip states, does argmax-by-H6-margin pick a winning alt?
    + Spearman(H6_margin, terminal_margin) across all plans (is short rollout enough).

GO if oracle gap >= +0.06 (90% boot LB > 0) AND H6 recovery >= 55%.
KILL if oracle gap < +0.04 or CI includes 0 (target selection near-optimal ->
shelves the reorder thesis of brainstorm lenses #1 and #2).

  .venv/bin/python oracle_gap.py <n_games> <seed_base> [out.json] [jobs] [n_states]
"""
from __future__ import annotations
import os, sys, json, copy, time, math, random
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROD = os.path.join(HERE, "submissions", "producer_v2s")

MAX_STEPS = 498
NUM_AGENTS = 2
ROLLOUT_CAP = 220
SNAP_TICKS = list(range(20, 91, 7))   # candidate contested checkpoints
FRAC = 0.12                            # |margin| < FRAC * total ships => contested
H_BUDGET = 6                           # short-rollout horizon for the recovery test
KEYS = ["base", "enemyprod", "cheapest", "neareta", "streamcat", "droplow", "holdall", "strike1", "strike2"]


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


_G = {}


def _load():
    if _G:
        return _G
    sys.path.insert(0, HERE); sys.path.insert(0, PROD)
    import torch
    torch.set_grad_enabled(False); torch.set_num_threads(1)
    import sim as S
    import main as pm
    import orbital as OB
    from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves
    vd = json.load(open(os.path.join(HERE, "value_mlp_v3.json")))
    VAL = {k: np.asarray(v, dtype=np.float64) for k, v in vd.items()}
    _G.update(S=S, pm=pm, OB=OB, sot=single_obs_to_tensor, sam=sparse_action_row_to_moves,
              BASE=pm.ProducerLiteConfig(), torch=torch, VAL=VAL)
    return _G


def _fleet_speed(s):
    return 1.0 + min(5.0, math.log2(max(s, 1.0)))   # matches orbital.fleet_speed curve


def _row_features(row, me, players):
    """v3 36-feat vector (ported verbatim from value_train3._row_features).
    planets [id,owner,x,y,r,ships,prod], fleets [owner, ships]."""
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
    base = [
        t / 500.0, 1.0 if players == 4 else 0.0,
        len(mine), ms, mp, max([p[5] for p in mine], default=0.0), myfl,
        len(opps), os_, op, max([p[5] for p in opps], default=0.0), oppfl,
        len(neut), sum(p[5] for p in neut), sum((p[6] if len(p) > 6 else 1.0) for p in neut),
        ms / max(os_, 1.0), mp / max(op, 1.0), len(mine) / max(len(opps), 1),
        myfl / max(ms, 1.0),
        math.hypot(mc[0] - 50, mc[1] - 50), math.hypot(oc[0] - 50, oc[1] - 50),
        math.hypot(mc[0] - oc[0], mc[1] - oc[1]), disp(mine, mc), disp(opps, oc),
    ]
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


def _value(g, state, me, players=2):
    """value_mlp_v3 P(win) for `me` from a sim state. Returns 0.0 if dead."""
    row = {"t": state["step"], "planets": state["planets"],
           "fleets": [[f[1], f[6]] for f in state["fleets"]]}
    f = _row_features(row, me, players)
    if f is None:
        return 0.0
    V = g["VAL"]
    x = (np.asarray(f, dtype=np.float64) - V["mu"]) / V["sd"]
    h = np.maximum(0.0, V["w0"] @ x + V["b0"])
    h = np.maximum(0.0, V["w2"] @ h + V["b2"])
    o = float((V["w4"] @ h + V["b4"]).reshape(-1)[0])
    return 1.0 / (1.0 + math.exp(-o))


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]],
            "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state["initial_planets"]],
            "comets": state["comets"], "comet_planet_ids": list(state["comet_planet_ids"]),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state["next_fleet_id"],
            "step": state["step"], "player": pid, "episode_steps": MAX_STEPS}


def _plan(g, state, pid, mem):
    o = _obs(state, pid)
    ot = g["sot"](o, player_id=pid)
    row = g["pm"].run_turn(ot, config=g["BASE"], player_count=NUM_AGENTS, memory=mem)
    return g["sam"](row, o, player_id=pid)


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _winner(sc):
    mx = max(sc)
    if mx <= 0:
        return 0
    return 1 if sc[0] == mx else -1


def _initial_state(g, seed):
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.reset(NUM_AGENTS)
    return g["S"].state_from_obs(env.steps[0][0]["observation"])


# ---------- target-permutation plan generation ----------

def _reaim(g, src_p, ships, tgt_p, av, planets):
    """Return angle so `ships` from src_p hits tgt_p FIRST (engine-exact), else None."""
    si = g["OB"].solve_intercept(src_p[2], src_p[3], tgt_p, ships, av)
    if si is None:
        return None
    ang = si[0]
    kind, pid, _ = g["OB"].first_collision(src_p, ang, ships, planets, av)
    return ang if (kind == "planet" and pid == tgt_p[0]) else None


def _candidates(planets, me, mode):
    """Non-owned target planets ranked per key."""
    nonown = [p for p in planets if p[1] != me]
    if mode == "enemyprod":      # enemy first (owner>=0,!=me), then neutral; by prod desc
        return sorted(nonown, key=lambda p: (p[1] == -1, -p[6], p[5]))
    if mode in ("cheapest",):    # lowest garrison
        return sorted(nonown, key=lambda p: p[5])
    if mode == "neareta":        # placeholder; sorted per-source below
        return nonown
    if mode == "streamcat":      # single richest enemy (fallback richest non-own)
        enemy = [p for p in nonown if p[1] != -1]
        pool = enemy if enemy else nonown
        return sorted(pool, key=lambda p: -p[6])[:1] or nonown[:1]
    return nonown


def _make_plan(g, key, base_moves, state):
    """base_moves: list of [src_id, angle, ships]. Returns a re-aimed move list."""
    planets = state["planets"]; av = state["angular_velocity"]; me = 0
    pmap = {p[0]: p for p in planets}
    if key == "base":
        return [list(m) for m in base_moves]
    if key == "holdall":
        return []
    if key in ("strike1", "strike2"):
        planets = state["planets"]; av = state["angular_velocity"]; me = state.get("_me", 0)
        mine = sorted([p for p in planets if p[1] == me and p[5] > 1], key=lambda p: -p[5])
        enemy = [p for p in planets if p[1] >= 0 and p[1] != me]
        pool = enemy if enemy else [p for p in planets if p[1] != me]
        if not mine or not pool:
            return [list(m) for m in base_moves]
        tgt = sorted(pool, key=lambda p: -p[6])[0]
        nsrc = 1 if key == "strike1" else 2
        out = []
        for src in mine[:nsrc]:
            ships = int(src[5])
            na = _reaim(g, src, ships, tgt, av, planets)
            if na is not None:
                out.append([src[0], na, ships])
        return out if out else [list(m) for m in base_moves]
    if key == "droplow":
        if len(base_moves) <= 1:
            return [list(m) for m in base_moves]
        j = min(range(len(base_moves)), key=lambda i: base_moves[i][2])
        return [list(m) for i, m in enumerate(base_moves) if i != j]
    cand = _candidates(planets, me, key)
    if not cand:
        return [list(m) for m in base_moves]
    # biggest launches first -> highest-priority targets
    order = sorted(range(len(base_moves)), key=lambda i: -base_moves[i][2])
    out = [list(m) for m in base_moves]
    for rank, i in enumerate(order):
        src_id, ang0, ships = base_moves[i]
        src_p = pmap.get(src_id)
        if src_p is None:
            continue
        if key == "streamcat":
            tgt = cand[0]
        elif key == "neareta":
            ts = sorted(cand, key=lambda p: math.hypot(p[2] - src_p[2], p[3] - src_p[3]))
            tgt = ts[0]
        else:
            tgt = cand[rank % len(cand)]
        if tgt[0] == src_id:
            continue
        na = _reaim(g, src_p, ships, tgt, av, planets)
        if na is not None:
            out[i][1] = na   # keep src + ships, swap angle/target
    return out


# ---------- rollout ----------

HORIZONS = [6, 12, 24, 48]


def _rollout_plan(g, snap, t0, plan_action):
    """Apply plan_action at t0 (seat0), base policy after for both; return
    (terminal_winner, terminal_margin, {h: margin}, {h: value_mlp P(win)})."""
    state = copy.deepcopy(snap)
    m0, m1 = g["pm"].ProducerLiteMemory(), g["pm"].ProducerLiteMemory()
    end = min(MAX_STEPS, t0 + ROLLOUT_CAP)
    hmarg = {}; hval = {}
    last = 0.0; lastv = 0.0; dead = False
    for t in range(t0, end):
        a0 = plan_action if t == t0 else _plan(g, state, 0, m0)
        a1 = _plan(g, state, 1, m1)
        g["S"].step(state, [a0, a1], NUM_AGENTS)
        sc = g["S"].score(state, NUM_AGENTS); last = sc[0] - sc[1]
        h = t - t0
        if h in HORIZONS:
            hmarg[h] = round(last, 2)
            hval[h] = round(_value(g, state, 0, NUM_AGENTS), 4)
        if _elim(state, 0) or _elim(state, 1):
            dead = True
            break
    lastv = _value(g, state, 0, NUM_AGENTS)
    for h in HORIZONS:                # if game ended early, freeze final margin/value
        hmarg.setdefault(h, round(last, 2))
        hval.setdefault(h, round(lastv, 4))
    return _winner(sc), round(last, 2), hmarg, hval


# ---------- phase 1: harvest contested states ----------

def _harvest(args):
    seed, = args
    g = _load()
    state = _initial_state(g, seed)
    m0, m1 = g["pm"].ProducerLiteMemory(), g["pm"].ProducerLiteMemory()
    snaps = []
    want = set(SNAP_TICKS)
    for t in range(MAX_STEPS):
        if t in want:
            sc = g["S"].score(state, NUM_AGENTS); tot = sc[0] + sc[1]
            if tot > 0 and abs(sc[0] - sc[1]) < FRAC * tot:
                # base plan for seat0 from a FRESH memory (matches rollout's first step)
                base_moves = _plan(g, copy.deepcopy(state), 0, g["pm"].ProducerLiteMemory())
                if base_moves:
                    snaps.append({"seed": seed, "t": t,
                                  "state": copy.deepcopy(state),
                                  "base_moves": [list(m) for m in base_moves]})
        a0 = _plan(g, state, 0, m0)
        a1 = _plan(g, state, 1, m1)
        g["S"].step(state, [a0, a1], NUM_AGENTS)
        if _elim(state, 0) or _elim(state, 1):
            break
    return snaps


# ---------- phase 2: evaluate one state across all keys ----------

def _eval_state(st):
    g = _load()
    snap = st["state"]; t0 = st["t"]; base_moves = st["base_moves"]
    res = {"seed": st["seed"], "t": t0, "keys": {}}
    for key in KEYS:
        plan = _make_plan(g, key, base_moves, snap)
        w, term_m, hmarg, hval = _rollout_plan(g, snap, t0, plan)
        res["keys"][key] = {"win": w, "term_margin": term_m, "hmarg": hmarg,
                            "hval": hval, "n_launch": len(plan)}
    return res


# ---------- aggregate ----------

def _boot_ci(vals, reps=2000, lo=0.05, hi=0.95, seed=12345):
    rng = random.Random(seed); n = len(vals)
    if n == 0:
        return (0.0, 0.0)
    ms = []
    for _ in range(reps):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        ms.append(s)
    ms.sort()
    return (ms[int(lo * reps)], ms[int(hi * reps)])


def _spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    def ranks(a):
        order = sorted(range(n), key=lambda i: a[i])
        r = [0.0] * n; i = 0
        while i < n:
            j = i
            while j + 1 < n and a[order[j + 1]] == a[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / n; my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    seed_base = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    out_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "recon", "oracle_gap.json")
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    n_states = int(sys.argv[5]) if len(sys.argv) > 5 else 40

    t0 = time.time()
    # phase 1
    states = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for snaps in ex.map(_harvest, [(seed_base + i,) for i in range(n_games)], chunksize=1):
            states.extend(snaps)
    random.Random(7).shuffle(states)
    states = states[:n_states]
    print(f"phase1: harvested {len(states)} contested states from {n_games} games  {time.time()-t0:.0f}s", flush=True)
    if not states:
        print("NO contested states harvested -- widen FRAC/SNAP_TICKS"); return

    # phase 2
    results = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for k, r in enumerate(ex.map(_eval_state, states, chunksize=1)):
            results.append(r)
            if (k + 1) % 5 == 0:
                print(f"...{k+1}/{len(states)} states  {time.time()-t0:.0f}s", flush=True)

    # aggregate
    per_key_wins = {key: 0 for key in KEYS}
    state_flip = []          # 1 if base loses but >=1 alt wins
    alts = [key for key in KEYS if key != "base"]
    def _hget(d, h):
        return d.get(str(h), d.get(h, 0.0))
    recov = {h: [] for h in HORIZONS}       # recovery by margin@h
    recov_v = {h: [] for h in HORIZONS}     # recovery by value_mlp@h  <-- the cheap-exploit test
    rand_base = []
    sp = {h: ([], []) for h in HORIZONS}
    for r in results:
        ks = r["keys"]
        for key in KEYS:
            per_key_wins[key] += 1 if ks[key]["win"] == 1 else 0
            for h in HORIZONS:
                sp[h][0].append(_hget(ks[key]["hmarg"], h)); sp[h][1].append(ks[key]["term_margin"])
        base_win = ks["base"]["win"] == 1
        alt_wins = {key: (ks[key]["win"] == 1) for key in alts}
        flipped = (not base_win) and any(alt_wins.values())
        state_flip.append(1 if flipped else 0)
        if flipped:
            rand_base.append(sum(alt_wins.values()) / len(alts))
            for h in HORIZONS:
                bm = max(alts, key=lambda key: _hget(ks[key]["hmarg"], h))
                recov[h].append(1 if alt_wins[bm] else 0)
                bv = max(alts, key=lambda key: _hget(ks[key]["hval"], h))
                recov_v[h].append(1 if alt_wins[bv] else 0)

    n = len(results)
    gap = sum(state_flip) / n
    ci = _boot_ci([float(x) for x in state_flip])
    rec_by_h = {h: (sum(recov[h]) / len(recov[h]) if recov[h] else 0.0) for h in HORIZONS}
    recv_by_h = {h: (sum(recov_v[h]) / len(recov_v[h]) if recov_v[h] else 0.0) for h in HORIZONS}
    rho_by_h = {h: _spearman(sp[h][0], sp[h][1]) for h in HORIZONS}
    rand_recovery = (sum(rand_base) / len(rand_base)) if rand_base else 0.0
    best_h = max(HORIZONS, key=lambda h: rec_by_h[h])

    summary = {
        "n_states": n, "n_games": n_games, "seed_base": seed_base, "keys": KEYS,
        "oracle_gap": round(gap, 4), "gap_90ci": [round(ci[0], 4), round(ci[1], 4)],
        "per_key_winrate": {key: round(per_key_wins[key] / n, 4) for key in KEYS},
        "base_winrate": round(per_key_wins["base"] / n, 4),
        "n_flips": sum(state_flip),
        "recovery_by_horizon_margin": {h: round(rec_by_h[h], 4) for h in HORIZONS},
        "recovery_by_horizon_value": {h: round(recv_by_h[h], 4) for h in HORIZONS},
        "spearman_by_horizon": {h: round(rho_by_h[h], 4) for h in HORIZONS},
        "random_pick_recovery": round(rand_recovery, 4),
        "wall_s": round(time.time() - t0, 1),
    }
    json.dump({"summary": summary, "results": results}, open(out_path, "w"), indent=1)
    print("\n=== ORACLE-GAP ===")
    print(f"n_states={n}  base WR={summary['base_winrate']:.2f}  wall={summary['wall_s']}s")
    print(f"ORACLE GAP = {gap:.3f}   90% CI [{ci[0]:.3f}, {ci[1]:.3f}]   (flips {sum(state_flip)}/{n})")
    print(f"RANDOM-PICK recovery baseline (chance) = {rand_recovery:.2f}")
    print("RECOVERY by horizon  [margin@h] vs [value_mlp@h] (cheap-exploit test):")
    for h in HORIZONS:
        print(f"  H={h:3d}: margin {rec_by_h[h]:.2f}   VALUE {recv_by_h[h]:.2f}   spearman(margin,term) {rho_by_h[h]:.3f}")
    print("per-key win-rate (fixed reorder rules):")
    for key in KEYS:
        print(f"  {key:11s} {per_key_wins[key]/n:.3f}")
    best_rec = rec_by_h[best_h]
    go = (gap >= 0.06 and ci[0] > 0 and best_rec >= 0.55 and best_rec > rand_recovery + 0.1)
    kill = (gap < 0.04 or ci[0] <= 0 or best_rec <= rand_recovery + 0.05)
    print(f"\nbest horizon H={best_h} recovery {best_rec:.2f} vs chance {rand_recovery:.2f}")
    print(f"VERDICT: {'GO' if go else ('KILL (coin-reroll / not recoverable)' if kill else 'AMBIGUOUS -> widen n')}")
    print("saved", out_path)


if __name__ == "__main__":
    main()
