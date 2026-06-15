"""De-risk: does SA with a FAST-POLICY rollout (cheap, deployable) find actions as good as SA with
a PRODUCER rollout (H18, the validated +0.18), in value terms? If yes -> the fast policy is a good
enough rollout model -> deploy deep-SA. Compares on contested mid-game states:
  base(producer) | crux 3-candidates | SA-producer(H18) | SA-fastpolicy(H6/H12)

  .venv/bin/python sa_fp_test.py [n_states] [sa_steps] [Hfp]
"""
import os, sys, math, copy, random, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import crux_search as cx
import sim as S
import policy_infer as PI
import sa_search as SA

_W = PI.load_policy(os.path.join(HERE, "models", "policy_bc.pt"))
MAXS = cx.MAX_STEPS


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _fp_rollout(state, t0, me, A, H, players=2):
    st = copy.deepcopy(state)
    end = min(MAXS, t0 + H)
    for t in range(t0, end):
        acts = []
        for pid in range(players):
            acts.append(A if (pid == me and t == t0) else PI.policy_action(st, pid, _W, players))
        S.step(st, acts, players)
        if _elim(st, me):
            return -1.0
        if all(_elim(st, p) for p in range(players) if p != me):
            return 1.0
    return cx.value_of(st, me, players)


def sa_fp(state, me, cfg, players, H, n_steps, warm, rng):
    f = lambda A: _fp_rollout(state, state["step"], me, A, H, players)
    A = [list(m) for m in warm]; cur = f(A); best, bestf = A, cur
    for s in range(n_steps):
        T = 0.08 * (0.005 / 0.08) ** (s / max(1, n_steps - 1))
        A2 = SA._mutate(A, state, me, rng); f2 = f(A2)
        if f2 >= cur or rng.random() < math.exp((f2 - cur) / max(T, 1e-6)):
            A, cur = A2, f2
            if cur > bestf:
                best, bestf = A2, cur
    return best, bestf


def sa_fp_dual(state, me, cfg, players, H, n_steps, warm, rng):
    """DUAL-EVAL anti-exploit picker (panel T0): SA explores with the cheap fast-policy rollout, but
    a candidate is only ACCEPTED as best if the accurate H18-producer re-judge ALSO improves it.
    Seeds with proven strike/HOLD keys. Returns (best_action, best_TRUE(H18), best_fp). The
    cheap model proposes; the accurate model disposes -> SA can't return an action that only fools fp."""
    t0 = state["step"]
    fp = lambda A: _fp_rollout(state, t0, me, A, H, players)
    true = lambda A: cx._rollout(state, t0, me, A, cfg, players, 18)
    st = dict(state); st["_me"] = me
    best = [list(m) for m in warm]; best_true = true(best); best_fp = fp(best)
    for key in ["holdall", "strike1", "strike2"]:           # seed proven candidates (oracle 0.31->0.39)
        cand = cx._make_plan(key, warm, st)
        tA = true(cand)
        if tA > best_true:
            best, best_true, best_fp = cand, tA, fp(cand)
    A = [list(m) for m in warm]; cur = fp(A)
    for s in range(n_steps):
        T = 0.08 * (0.005 / 0.08) ** (s / max(1, n_steps - 1))
        A2 = SA._mutate(A, state, me, rng); f2 = fp(A2)
        if f2 >= cur or rng.random() < math.exp((f2 - cur) / max(T, 1e-6)):
            A, cur = A2, f2
        if f2 > best_fp:                                     # candidate-for-best by cheap eval...
            t2 = true(A2)                                    # ...H18 disposes
            if t2 > best_true:
                best, best_true, best_fp = A2, t2, f2
    return best, best_true, best_fp


def main():
    n_states = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    sa_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    Hfp = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    import torch; torch.set_num_threads(1)
    cfg = cx.pm.ProducerLiteConfig(); rng = random.Random(7)
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
    seed = 7000; done = 0
    _AGG = {"gaps": [], "vs_crux": [], "beat": 0, "n": 0}
    while done < n_states:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
        state = S.state_from_obs(env.steps[0][0]["observation"])
        mems = [cx.pm.ProducerLiteMemory() for _ in range(2)]
        for t in range(60):
            S.step(state, [cx._plan(state, p, cfg, mems[p], 2) for p in range(2)], 2)
        state["_me"] = 0
        warm = cx._plan(state, 0, cfg, mems[0], 2)
        base_v = cx._rollout(state, state["step"], 0, warm, cfg, 2, 18)   # H18 producer = ground-truth-ish
        crux = base_v
        for key in ["enemyprod", "streamcat", "cheapest"]:
            crux = max(crux, cx._rollout(state, state["step"], 0, cx._make_plan(key, warm, state), cfg, 2, 18))
        # DUAL-EVAL picker: cheap fp explores, H18 disposes. best_true is already the H18 value.
        t0 = time.perf_counter()
        fp_a, fp_v_true, fp_vfp = sa_fp_dual(state, 0, cfg, 2, Hfp, sa_steps, warm, rng)
        dt = time.perf_counter() - t0
        gap = abs(fp_vfp - fp_v_true)
        _AGG["gaps"].append(gap); _AGG["vs_crux"].append(fp_v_true - crux)
        _AGG["beat"] += 1 if fp_v_true >= crux - 1e-9 else 0; _AGG["n"] += 1
        print(f"seed {seed}: base={base_v:.3f} crux3={crux:.3f} | dual-pick true(H18)={fp_v_true:.3f} "
              f"(vs crux {fp_v_true-crux:+.3f}; GAP|fp-true|={gap:.3f}; {len(fp_a)} launches, {dt:.1f}s)")
        done += 1; seed += 1
    import statistics as _st
    mg = _st.mean(_AGG["gaps"]); mv = _st.mean(_AGG["vs_crux"])
    print(f"\n=== DUAL-EVAL T0: mean GAP={mg:.3f} (PASS<0.10) | mean(true-crux)={mv:+.3f} | "
          f"beat-or-tie-crux {_AGG['beat']}/{_AGG['n']} (PASS>={int(0.6*_AGG['n'])})")
    print("VERDICT:", "PASS -> wall broken by PICKER; build crux_v2 + env_gate"
          if (mg < 0.10 and _AGG['beat'] >= 0.6 * _AGG['n']) else "FAIL -> need strong-BC / stronger value")


if __name__ == "__main__":
    main()
