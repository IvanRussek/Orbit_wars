"""CV any agent given by FILE PATH (Kaggle-style load) vs the field."""
import sys, warnings, os; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
from harness import duel
P = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
opps = [("starter", "starter"),
        ("echloe~800", "opponents/echloeprice_orbit-wars-advanced-heuristic-agent-800-elo.py"),
        ("marwan~1000", "opponents/marwanashref_agent-smith-1000lb.py"),
        ("safar1~1101", "opponents/safar1_lb-score-1101.py"),
        ("shuming", "opponents/shummingfang_orbit-wars-exp30.py")]
print(f"=== CV {P} (path-load) n={n} ===")
tot = 0.0
for nm, opp in opps:
    r = duel(P, opp, n=n, players=2, verbose=False)
    print(f"  vs {nm:13s}: WR={r['winrate']:.2f} m={r['avg_margin']:+5.0f} "
          f"W/T/L={r['wins']:.0f}/{r['ties']:.0f}/{r['losses']:.0f} crash={r['crashes']}", flush=True)
    tot += r['winrate']
print(f"avgWR={tot/len(opps):.3f}")
print("DONE")
