"""Verify the verifier: does first_collision's prediction match what the engine
actually does when we launch that fleet? Compares predicted (kind,pid) vs real."""
import sys, warnings, os, math; warnings.filterwarnings("ignore")
os.chdir("/home/max/kaggle/orbit-wars"); sys.path.insert(0,".")
import contextlib, io
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make
from orbital import solve_intercept, first_collision

agree = pred_hit_real_hit = pred_hit_real_miss = pred_miss_real_hit = 0
total = 0
for seed in range(100, 130):
    env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(2)
    o = env.state[0].observation
    planets = o["planets"]; av = o["angular_velocity"]
    home = next((p for p in planets if p[1] == 0), None)
    if not home: continue
    neutrals = sorted([p for p in planets if p[1] == -1],
                      key=lambda p: math.hypot(p[2]-home[2], p[3]-home[3]))[:5]
    for tgt in neutrals:
        for size in [10, 200]:
            sol = solve_intercept(home[2], home[3], tgt, size, av)
            if sol is None: continue
            angle, eta, _, _ = sol
            if eta > 80: continue
            kind, pid, tick = first_collision(home, angle, size, planets, av, max_t=int(eta)+8)
            pred_hit = (kind == "planet" and pid == tgt[0])
            # real engine
            e = make("orbit_wars", configuration={"seed": seed}, debug=False); e.reset(2)
            oo = e.state[0].observation
            h = next(p for p in oo["planets"] if p[1] == 0); h[5] = size
            t0 = next(p for p in oo["planets"] if p[0] == tgt[0])[5]
            e.step([[[home[0], angle, size]], []])
            real_hit = False
            for _ in range(int(eta)+8):
                cur = next((p for p in e.state[0].observation["planets"] if p[0]==tgt[0]), None)
                if cur is None: break
                if cur[5] != t0 or cur[1] != -1: real_hit = True; break
                if e.done: break
                e.step([[],[]])
            total += 1
            if pred_hit == real_hit: agree += 1
            if pred_hit and real_hit: pred_hit_real_hit += 1
            elif pred_hit and not real_hit: pred_hit_real_miss += 1
            elif not pred_hit and real_hit: pred_miss_real_hit += 1
print(f"total={total} agree={agree} ({agree/max(1,total):.3f})")
print(f"  pred_hit&real_hit={pred_hit_real_hit}  pred_hit&real_MISS={pred_hit_real_miss}  pred_MISS&real_hit={pred_miss_real_hit}")
print("DONE")
