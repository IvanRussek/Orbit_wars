"""SIMULATED-ANNEALING action optimizer (the core operator of the full-path bot).

Per turn: optimize the launch-SET A = {[src, angle, ships]} to maximize value-after-rollout.
Neighborhood: add / remove / retarget / resize a launch (+ hold = empty A reachable). Warm-start
from producer's plan. Metropolis accept, geometric cooling. Escapes crux's re-aim-only straitjacket
(crux only retargets among 3-5 fixed perms; SA reaches sparse-strike sets crux can't express).

Objective = crux_search._rollout (apply A at t0, ROLLOUT_POLICY both sides H ticks, value terminal).
With producer rollout the eval is ~0.36s -> few steps (test/gate only). The DEPLOYED version swaps in
the fast policy net (policy_bc) for a cheap+meaningful rollout -> thousands of SA steps in budget.

  .venv/bin/python sa_search.py smoke [n_states] [n_steps] [H]
"""
import os, sys, math, copy, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import crux_search as cx     # value_of, _rollout, _plan, _reaim, OB, pm, _obs_dict, MAX_STEPS


def _alloc(A):
    d = {}
    for src, ang, sh in A:
        d[src] = d.get(src, 0) + sh
    return d


def _legal_targets(planets, me):
    return [p for p in planets if p[1] != me]


def _mutate(A, state, me, rng):
    """one neighborhood move -> new legal action list (per-source ships <= garrison)."""
    planets = state["planets"]; av = state["angular_velocity"]
    mine = {p[0]: p for p in planets if p[1] == me and p[5] > 0}
    tgts = _legal_targets(planets, me)
    if not mine or not tgts:
        return [list(m) for m in A]
    A = [list(m) for m in A]
    alloc = _alloc(A)
    ops = (["remove", "resize", "retarget"] if A else []) + ["add", "add"]
    op = rng.choice(ops)
    if op == "remove":
        del A[rng.randrange(len(A))]
    elif op == "resize":
        i = rng.randrange(len(A)); src_id = A[i][0]; cur = A[i][2]
        src = mine.get(src_id)
        if src is None:
            return A
        free = src[5] - (alloc.get(src_id, 0) - cur)
        new = max(1, min(int(free), int(round(cur * rng.uniform(0.4, 1.6)))))
        if new != cur:
            na = cx._reaim(src, new, _pick_tgt_for(A[i], planets, av, tgts), av, planets)
            A[i][2] = new
            if na is not None:
                A[i][1] = na
    elif op == "retarget":
        i = rng.randrange(len(A)); src = mine.get(A[i][0])
        if src is None:
            return A
        tgt = rng.choice(tgts)
        na = cx._reaim(src, A[i][2], tgt, av, planets)
        if na is not None:
            A[i][1] = na
    elif op == "add":
        free_srcs = [p for p in mine.values() if p[5] - alloc.get(p[0], 0) >= 2]
        if free_srcs:
            src = rng.choice(free_srcs); free = src[5] - alloc.get(src[0], 0)
            sh = rng.randint(2, int(free)); tgt = rng.choice(tgts)
            na = cx._reaim(src, sh, tgt, av, planets)
            if na is not None:
                A.append([src[0], na, int(sh)])
    return A


def _pick_tgt_for(move, planets, av, tgts):
    """resolve a move's current target planet (for re-aim after resize); fallback first tgt."""
    src = next((p for p in planets if p[0] == move[0]), None)
    if src is not None:
        kind, pid, _ = cx.OB.first_collision(src, move[1], move[2], planets, av)
        if kind == "planet":
            t = next((p for p in planets if p[0] == pid), None)
            if t is not None:
                return t
    return tgts[0]


def sa_optimize(state, me, cfg, players, H, n_steps, warm, rng, T0=0.08, Tend=0.005, deadline=None):
    """returns (best_action, best_value). objective = value after producer-both rollout H."""
    def f(A):
        v = cx._rollout(state, state["step"], me, A, cfg, players, H)
        return -1.0 if v is None else v
    A = [list(m) for m in warm]; cur = f(A)
    best, bestf = A, cur
    for s in range(n_steps):
        if deadline is not None and __import__("time").perf_counter() > deadline:
            break
        T = T0 * (Tend / T0) ** (s / max(1, n_steps - 1))
        A2 = _mutate(A, state, me, rng)
        f2 = f(A2)
        if f2 >= cur or rng.random() < math.exp((f2 - cur) / max(T, 1e-6)):
            A, cur = A2, f2
            if cur > bestf:
                best, bestf = A2, cur
    return best, bestf


# ---- smoke: does SA find higher-value actions than crux's fixed candidates? ----
def smoke():
    import time
    n_states = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    n_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    H = int(sys.argv[4]) if len(sys.argv) > 4 else 18
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch; torch.set_num_threads(1)
    cfg = cx.pm.ProducerLiteConfig(); players = 2
    import sim as S
    import contextlib, io
    rng = random.Random(7)
    # harvest a few contested mid-game states from a producer mirror
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    done = 0; seed = 7000
    while done < n_states:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
        mems = [cx.pm.ProducerLiteMemory() for _ in range(2)]
        for t in range(60):
            acts = [cx._plan(state, p, cfg, mems[p], 2) for p in range(2)]
            S.step(state, acts, 2)
        state["_me"] = 0
        warm = cx._plan(state, 0, cfg, mems[0], 2)
        base_v = cx._rollout(state, state["step"], 0, warm, cfg, 2, H)
        # crux's fixed-candidate best
        crux_best = base_v
        for key in ["enemyprod", "streamcat", "cheapest"]:
            pl = cx._make_plan(key, warm, state)
            v = cx._rollout(state, state["step"], 0, pl, cfg, 2, H)
            crux_best = max(crux_best, v)
        t0 = time.perf_counter()
        sa_a, sa_v = sa_optimize(state, 0, cfg, 2, H, n_steps, warm, rng)
        dt = time.perf_counter() - t0
        print(f"seed {seed}: base={base_v:.3f} crux3={crux_best:.3f} SA={sa_v:.3f} "
              f"(SA-crux {sa_v-crux_best:+.3f}, {len(sa_a)} launches, {n_steps} steps, {dt:.1f}s)")
        done += 1; seed += 1


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
