"""Profile per-step act() time for each agent vs the engine's actTimeout=1s.
Wrap each agent in a timer, run real games via the engine, report max/p95/mean."""
import sys, time, warnings, os; warnings.filterwarnings("ignore")
os.chdir("/home/max/kaggle/orbit-wars")
from kaggle_environments import make
from harness import load_agent  # reuse the harness loader

PATHS = {
    "safar1":  "opponents/safar1_lb-score-1101.py",
    "roman":   "opponents/romantamrazov.py",
    "suneet":  "opponents/suneetsaini.py",
    "ajay":    "opponents/ajayrao43_oribt-war-12.py",
    "shuming": "opponents/shummingfang_orbit-wars-exp30.py",
}

def timed(fn, store):
    def wrap(obs, cfg):
        t0 = time.perf_counter(); a = fn(obs, cfg); store.append(time.perf_counter() - t0); return a
    return wrap

def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs)-1, int(p/100*len(xs)))]

names = sys.argv[1:] or list(PATHS)
print(f"engine actTimeout=1.0s | profiling per-step act() over 1 game each vs safar1\n")
for nm in names:
    if nm == "safar1": continue
    times_a, times_b = [], []
    env = make("orbit_wars", configuration={"episodeSteps": 500}, debug=False)
    fa = load_agent(PATHS[nm]); fb = load_agent(PATHS["safar1"])
    env.run([timed(fa, times_a), timed(fb, times_b)])
    over = sum(1 for t in times_a if t > 1.0)
    print(f"{nm:8s}: steps={len(times_a):3d}  mean={sum(times_a)/len(times_a)*1000:6.1f}ms  "
          f"p95={pct(times_a,95)*1000:7.1f}ms  MAX={max(times_a)*1000:8.1f}ms  >1s_steps={over}")
    print(f"{'safar1':8s}: steps={len(times_b):3d}  mean={sum(times_b)/len(times_b)*1000:6.1f}ms  "
          f"p95={pct(times_b,95)*1000:7.1f}ms  MAX={max(times_b)*1000:8.1f}ms  >1s_steps={sum(1 for t in times_b if t>1.0)}")
    print()
print("DONE")
