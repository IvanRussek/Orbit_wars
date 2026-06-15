"""R2 SEARCH BOT — sampled policy improvement (AlphaZero-lite, robust vs open-SA).

Per turn: the strong policy PROPOSES M launch-sets (sampled) + greedy + HOLD (+producer warm);
each is scored by a SHORT policy-rollout (policy both sides, sim.py exact dynamics) + value leaf;
pick argmax. Candidates are ON-POLICY (sampled from the net) -> in-distribution for value -> the
search does NOT exploit model error the way open-SA does. The lift over raw policy = picking the
best-by-lookahead among the policy's own proposals (policy improvement operator).

  .venv/bin/python search_bot.py test <policy.pt> [n_states] [M] [H]   # vs greedy + crux, H18-judge
"""
import os, sys, copy, math, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import crux_search as cx
import sim as S
import policy_infer as PI

MAXS = cx.MAX_STEPS


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def policy_rollout(state, t0, me, A, W, players, H, value_fn=None):
    """apply A at t0 for `me`, policy both sides H ticks, value leaf. -1/+1 on elimination."""
    st = copy.deepcopy(state)
    end = min(MAXS, t0 + H)
    for t in range(t0, end):
        acts = [A if (pid == me and t == t0) else PI.policy_action(st, pid, W, players)
                for pid in range(players)]
        S.step(st, acts, players)
        if _elim(st, me):
            return -1.0
        if all(_elim(st, p) for p in range(players) if p != me):
            return 1.0
    return (value_fn or cx.value_of)(st, me, players)


def _sig(A):
    return tuple(sorted((m[0], round(float(m[1]), 2), int(m[2])) for m in A))


def search_action(state, me, W, players, M=16, H=10, rng=None, warm=None, value_fn=None,
                  deadline=None):
    """sampled policy improvement: return (best_action, best_value, n_unique_cands)."""
    rng = rng or random.Random(0)
    t0 = state["step"]
    cands = [PI.policy_action(state, me, W, players), []]   # greedy + HOLD
    if warm is not None:
        cands.append([list(m) for m in warm])
    for _ in range(M):
        cands.append(PI.policy_action(state, me, W, players, sample=True, rng=rng))
    seen = set(); uniq = []
    for A in cands:
        s = _sig(A)
        if s in seen:
            continue
        seen.add(s); uniq.append(A)
    best = uniq[0]; bestv = -2.0
    import time as _t
    for A in uniq:
        if deadline is not None and _t.perf_counter() > deadline:
            break
        v = policy_rollout(state, t0, me, A, W, players, H, value_fn)
        if v > bestv:
            bestv = v; best = A
    return best, bestv, len(uniq)


def polcrux_action(state, me, W, players, cfg, M=12, Hj=18, rng=None, warm=None, deadline=None, pess=False):
    """crux_v2 mechanism: candidates = producer-warm + crux reorders + M policy-samples + HOLD,
    ALL judged by the ACCURATE H18-producer rollout (no cheap-model exploit). Returns
    (best_action, best_val, base_val, n_cands). The lift over crux = the policy proposes sparse
    strikes crux's fixed reorders cannot express, and the accurate judge picks them safely."""
    import time as _t
    rng = rng or random.Random(0)
    t0 = state["step"]
    J = ((lambda A: cx._rollout_pess(state, t0, me, A, cfg, players, Hj)) if pess
         else (lambda A: cx._rollout(state, t0, me, A, cfg, players, Hj)))
    base = [list(m) for m in warm] if warm is not None else PI.policy_action(state, me, W, players)
    cands = [base, []]
    for key in ["enemyprod", "streamcat", "cheapest"]:
        cands.append(cx._make_plan(key, base, state))
    cands.append(PI.policy_action(state, me, W, players))             # policy greedy
    for _ in range(M):
        cands.append(PI.policy_action(state, me, W, players, sample=True, rng=rng))
    seen = set(); uniq = []
    for A in cands:
        s = _sig(A)
        if s in seen:
            continue
        seen.add(s); uniq.append(A)
    base_v = J(base); best = base; best_v = base_v
    for A in uniq:
        if deadline is not None and _t.perf_counter() > deadline:
            break
        if A is base:
            continue
        v = J(A)
        if v > best_v:
            best_v = v; best = A
    return best, best_v, base_v, len(uniq)


def polcrux_test():
    """does adding policy-sampled candidates to crux's H18-judged search lift the best action?"""
    pol = sys.argv[2] if len(sys.argv) > 2 else "models/policy_bc.pt"
    n_states = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    M = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    import torch; torch.set_num_threads(1)
    W = PI.load_policy(pol)
    cfg = cx.pm.ProducerLiteConfig(); rng = random.Random(7)
    import contextlib, io, time, statistics as st
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    seed = 7000; done = 0
    agg = {"lift": [], "beat": 0, "pol_won": 0, "n": 0, "dt": []}
    while done < n_states:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
        mems = [cx.pm.ProducerLiteMemory() for _ in range(2)]
        for t in range(60):
            S.step(state, [cx._plan(state, p, cfg, mems[p], 2) for p in range(2)], 2)
        state["_me"] = 0
        warm = cx._plan(state, 0, cfg, mems[0], 2)
        J = lambda A: cx._rollout(state, state["step"], 0, A, cfg, 2, 18)
        crux = J(warm)
        for key in ["enemyprod", "streamcat", "cheapest"]:
            crux = max(crux, J(cx._make_plan(key, warm, state)))
        t0 = time.perf_counter()
        best, bv, base_v, nu = polcrux_action(state, 0, W, 2, cfg, M=M, rng=rng, warm=warm)
        dt = time.perf_counter() - t0
        lift = bv - crux                                   # vs crux's 3-reorder best (same H18 judge)
        # was the winner a policy-only candidate (not in crux's set)?
        crux_sigs = {_sig(warm)} | {_sig(cx._make_plan(k, warm, state)) for k in ["enemyprod","streamcat","cheapest"]}
        pol_won = _sig(best) not in crux_sigs
        agg["lift"].append(lift); agg["beat"] += lift > 1e-6; agg["pol_won"] += pol_won; agg["n"] += 1
        agg["dt"].append(dt)
        print(f"seed {seed}: crux3={crux:.3f} polcrux={bv:.3f} (lift {lift:+.3f}; "
              f"{'POL' if pol_won else 'crux'}-won; {len(best)}L {nu}cand {dt:.1f}s)", flush=True)
        done += 1; seed += 1
    print(f"\n=== POLCRUX vs CRUX3 (same H18 judge): mean lift {st.mean(agg['lift']):+.3f}, "
          f"lifted {agg['beat']}/{agg['n']}, policy-cand won {agg['pol_won']}/{agg['n']}, "
          f"{st.mean(agg['dt']):.1f}s/turn", flush=True)


# ---------- test: search vs greedy vs crux, judged by independent H18-producer rollout ----------
def test():
    pol = sys.argv[2] if len(sys.argv) > 2 else "models/policy_bc.pt"
    n_states = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    M = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    H = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    import torch; torch.set_num_threads(1)
    W = PI.load_policy(pol)
    cfg = cx.pm.ProducerLiteConfig(); rng = random.Random(7)
    import contextlib, io, time
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    seed = 7000; done = 0
    agg = {"sg": [], "sc": [], "beat_g": 0, "beat_c": 0, "n": 0, "dt": []}
    while done < n_states:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
        mems = [cx.pm.ProducerLiteMemory() for _ in range(2)]
        for t in range(60):
            S.step(state, [cx._plan(state, p, cfg, mems[p], 2) for p in range(2)], 2)
        state["_me"] = 0
        warm = cx._plan(state, 0, cfg, mems[0], 2)
        greedy = PI.policy_action(state, 0, W, 2)
        # independent judge = H18 producer-both rollout (NOT the policy value)
        J = lambda A: cx._rollout(state, state["step"], 0, A, cfg, 2, 18)
        crux = J(warm)
        for key in ["enemyprod", "streamcat", "cheapest"]:
            crux = max(crux, J(cx._make_plan(key, warm, state)))
        jg = J(greedy)
        t0 = time.perf_counter()
        sa, sv, nu = search_action(state, 0, W, 2, M=M, H=H, rng=rng, warm=warm)
        dt = time.perf_counter() - t0
        js = J(sa)   # judge the searched action by the independent H18
        agg["sg"].append(js - jg); agg["sc"].append(js - crux)
        agg["beat_g"] += js >= jg - 1e-9; agg["beat_c"] += js >= crux - 1e-9; agg["n"] += 1
        agg["dt"].append(dt)
        print(f"seed {seed}: greedy(H18)={jg:.3f} crux3={crux:.3f} | search(H18)={js:.3f} "
              f"(vs greedy {js-jg:+.3f}, vs crux {js-crux:+.3f}; {len(sa)}L {nu}cand {dt:.1f}s)", flush=True)
        done += 1; seed += 1
    import statistics as st
    print(f"\n=== SEARCH vs GREEDY: mean {st.mean(agg['sg']):+.3f}, beat {agg['beat_g']}/{agg['n']} | "
          f"vs CRUX: mean {st.mean(agg['sc']):+.3f}, beat {agg['beat_c']}/{agg['n']} | "
          f"{st.mean(agg['dt']):.1f}s/turn", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test()
    elif len(sys.argv) > 1 and sys.argv[1] == "polcrux":
        polcrux_test()
