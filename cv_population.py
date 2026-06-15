"""
Population round-robin CV. Given ladder non-transitivity (safar1 beats
romantamrazov 1-on-1 yet ranks below it on the LB), an agent's AVERAGE win-rate
vs a diverse population should predict ladder rank better than any single duel.
Validate by comparing this ranking to known LB scores.
"""
import sys, warnings, itertools, time; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/max/kaggle/orbit-wars"); import os; os.chdir("/home/max/kaggle/orbit-wars")
from harness import duel

AGENTS = {
    "safar1":  "opponents/safar1_lb-score-1101.py",
    "roman":   "opponents/romantamrazov.py",
    "suneet":  "opponents/suneetsaini.py",
    "marwan":  "opponents/marwanashref_agent-smith-1000lb.py",
    "shuming": "opponents/shummingfang_orbit-wars-exp30.py",
    "ajay":    "opponents/ajayrao43_oribt-war-12.py",
    "echloe":  "opponents/echloeprice_orbit-wars-advanced-heuristic-agent-800-elo.py",
    "starter": "starter",
}
LB = {"roman":1224,"suneet":1200,"safar1":1101,"shuming":1000,"marwan":1000,
      "ajay":900,"echloe":800,"starter":600}

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
names = list(AGENTS)
wr_sum = {k: 0.0 for k in names}; wr_cnt = {k: 0 for k in names}
t0 = time.time()
for a, b in itertools.combinations(names, 2):
    r = duel(AGENTS[a], AGENTS[b], n=N, players=2, verbose=False)
    wr = r["winrate"]
    print(f"  {a:8s} vs {b:8s}: WR(a)={wr:.3f}  ({r['secs']:.0f}s)", flush=True)
    wr_sum[a] += wr;        wr_cnt[a] += 1
    wr_sum[b] += (1 - wr);  wr_cnt[b] += 1
print(f"\n=== POPULATION AVG WIN-RATE (2p, n={N}/pair) — {time.time()-t0:.0f}s ===", flush=True)
rank = sorted(names, key=lambda k: wr_sum[k] / max(1, wr_cnt[k]), reverse=True)
for k in rank:
    print(f"  {k:8s}  avgWR={wr_sum[k]/max(1,wr_cnt[k]):.3f}   (LB~{LB.get(k,'?')})", flush=True)
print("DONE", flush=True)
