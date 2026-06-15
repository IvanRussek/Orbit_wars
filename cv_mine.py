"""CV our bot loaded as a CALLABLE (correct import context) vs the field."""
import sys, warnings, os, importlib.util; warnings.filterwarnings("ignore")
os.chdir("/home/max/kaggle/orbit-wars"); sys.path.insert(0,".")
from harness import duel

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.agent

which = sys.argv[1] if len(sys.argv) > 1 else "v3"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
me = load(f"agents/greedy_{which}.py", f"g{which}")
opps = ["starter", "random",
        "opponents/safar1_lb-score-1101.py",
        "opponents/ajayrao43_oribt-war-12.py",
        "opponents/shummingfang_orbit-wars-exp30.py",
        "opponents/romantamrazov.py"]
print(f"=== greedy_{which} (callable) vs field, n={n} ===")
for opp in opps:
    r = duel(me, opp, n=n, players=2, verbose=False)
    nm = opp.split("/")[-1][:26]
    print(f"  vs {nm:26s}: WR={r['winrate']:.2f} margin={r['avg_margin']:+.0f} "
          f"W/T/L={r['wins']:.0f}/{r['ties']:.0f}/{r['losses']:.0f} crash={r['crashes']} {r['secs']/n:.2f}s/g")
print("DONE")
