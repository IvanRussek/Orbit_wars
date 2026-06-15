import contextlib, io
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make
import sim as S

def cmp_state(a_planets, a_fleets, st):
    # compare planets (by id) and fleets (by id) with tolerance
    def key_p(lst): return {p[0]: p for p in lst}
    ap, bp = key_p(a_planets), key_p(st["planets"])
    diffs = []
    if set(ap) != set(bp):
        diffs.append(f"planet ids differ: env{set(ap)-set(bp)} sim{set(bp)-set(ap)}")
    for pid in set(ap) & set(bp):
        e, s = ap[pid], bp[pid]
        for j,(ev,sv) in enumerate(zip(e, s)):
            if isinstance(ev,(int,float)) and abs(ev-sv) > 1e-6:
                diffs.append(f"planet {pid} field{j}: env={ev} sim={sv}")
    af = {f[0]: f for f in a_fleets}; bf = {f[0]: f for f in st["fleets"]}
    if set(af) != set(bf):
        diffs.append(f"fleet ids differ: env{set(af)-set(bf)} sim{set(bf)-set(af)}")
    for fid in set(af)&set(bf):
        e,s = af[fid], bf[fid]
        for j,(ev,sv) in enumerate(zip(e,s)):
            if isinstance(ev,(int,float)) and abs(ev-sv) > 1e-6:
                diffs.append(f"fleet {fid} field{j}: env={ev} sim={sv}")
    return diffs

def run(seed, agents=("starter","starter")):
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(list(agents))
    steps = env.steps
    n = len(steps[0])
    total_diffs = 0; first_diff_step = None; compared = 0
    for t in range(len(steps)-1):
        obs_t = steps[t][0].observation
        # stop comparing once comets exist (sim doesn't spawn them)
        if obs_t.get("comet_planet_ids"):
            break
        actions = [steps[t+1][i].action for i in range(n)]
        st = S.state_from_obs(obs_t)
        S.step(st, actions, n)
        nxt = steps[t+1][0].observation
        d = cmp_state(nxt["planets"], nxt["fleets"], st)
        compared += 1
        if d:
            total_diffs += len(d)
            if first_diff_step is None:
                first_diff_step = (t, d[:5])
    return compared, total_diffs, first_diff_step

if __name__ == "__main__":
    for seed in [42, 7, 123, 999, 2024]:
        compared, td, fd = run(seed)
        status = "OK" if td == 0 else "DIVERGENCE"
        print(f"seed {seed}: compared {compared} ticks, diffs={td}  [{status}]")
        if fd:
            print(f"   first diff at step {fd[0]}: {fd[1]}")
