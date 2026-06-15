"""CV the BC bot (callable) vs the field. Runs on beleriand (lgb+models+env)."""
import sys, warnings, os, importlib.util; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
from harness import duel

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.agent

n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
me = load("agents/bc_bot.py", "bc_bot")
opps = [("starter", "starter"),
        ("echloe~800", "opponents/echloeprice_orbit-wars-advanced-heuristic-agent-800-elo.py"),
        ("marwan~1000", "opponents/marwanashref_agent-smith-1000lb.py"),
        ("safar1~1101", "opponents/safar1_lb-score-1101.py"),
        ("shuming", "opponents/shummingfang_orbit-wars-exp30.py"),
        ("ajay", "opponents/ajayrao43_oribt-war-12.py"),
        ("suneet~1200", "opponents/suneetsaini.py")]
print(f"=== BC bot (prefix={os.environ.get('ORBIT_BC_PREFIX','bc_all')} "
      f"thresh={os.environ.get('ORBIT_BC_THRESH','0.5')}) vs field n={n} ===")
for nm, p in opps:
    r = duel(me, p, n=n, players=2, verbose=False)
    print(f"  vs {nm:13s}: WR={r['winrate']:.2f} m={r['avg_margin']:+5.0f} "
          f"W/T/L={r['wins']:.0f}/{r['ties']:.0f}/{r['losses']:.0f} crash={r['crashes']} {r['secs']/n:.1f}s/g", flush=True)
print("DONE")
