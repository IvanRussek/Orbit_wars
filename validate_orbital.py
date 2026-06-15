"""Validate the interception solver on the REAL engine: launch a single fleet
aimed (via solve_intercept) at a neutral target, simulate forward, and check
the target was actually struck (its ship count changed). Neutral planets don't
produce, so any change == our fleet hit it. Sweep fleet sizes (=speed) and
report hit-rate split by static vs orbital targets."""
import sys, warnings, os, math; warnings.filterwarnings("ignore")
os.chdir("/home/max/kaggle/orbit-wars")
import contextlib, io
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make
from orbital import solve_intercept, is_orbital, fleet_speed

def run_case(seed, ship_size):
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.reset(2)
    obs = env.state[0].observation
    planets = obs["planets"]; av = obs["angular_velocity"]
    home = next((p for p in planets if p[1] == 0), None)
    if home is None:
        return []
    results = []
    # candidate neutral targets, nearest first
    neutrals = [p for p in planets if p[1] == -1]
    neutrals = sorted(neutrals, key=lambda p: math.hypot(p[2]-home[2], p[3]-home[3]))[:6]
    for tgt in neutrals:
        sol = solve_intercept(home[2], home[3], tgt, ship_size, av)
        if sol is None:
            continue
        angle, eta, ax, ay = sol
        if eta > 120:
            continue
        # fresh env, set home ships to the test size, launch this one fleet
        e = make("orbit_wars", configuration={"seed": seed}, debug=False)
        e.reset(2)
        o = e.state[0].observation
        h = next(p for p in o["planets"] if p[1] == 0)
        h[5] = ship_size
        tgt_id = tgt[0]
        t0_ships = next(p for p in o["planets"] if p[0] == tgt_id)[5]
        action = [[home[0], angle, ship_size]]
        e.step([action, []])
        hit = False
        for _ in range(int(eta) + 8):
            cur = next((p for p in e.state[0].observation["planets"] if p[0] == tgt_id), None)
            if cur is None:  # target was a comet that expired; skip
                break
            if cur[5] != t0_ships or cur[1] != -1:
                hit = True
                break
            if e.done:
                break
            e.step([[], []])
        orb = is_orbital(tgt[2], tgt[3], tgt[4])
        results.append((orb, hit, eta))
    return results

sizes = [10, 50, 200, 800]
seeds = list(range(100, 140))
agg = {}  # (orbital, size) -> [hits, total]
for sz in sizes:
    for sd in seeds:
        for orb, hit, eta in run_case(sd, sz):
            k = (orb, sz)
            agg.setdefault(k, [0, 0])
            agg[k][0] += int(hit); agg[k][1] += 1

print(f"Interception hit-rate on real engine ({len(seeds)} seeds)\n")
print(f"{'target':>8} {'size':>5} {'speed':>6} {'hit-rate':>9} {'n':>4}")
for (orb, sz) in sorted(agg):
    h, n = agg[(orb, sz)]
    lbl = "orbital" if orb else "static"
    print(f"{lbl:>8} {sz:>5} {fleet_speed(sz):>6.2f} {h/max(1,n):>9.3f} {n:>4}")
# overall
th = sum(v[0] for v in agg.values()); tn = sum(v[1] for v in agg.values())
print(f"\nOVERALL hit-rate: {th}/{tn} = {th/max(1,tn):.3f}")
print("DONE")
