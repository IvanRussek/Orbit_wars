"""Quick relative h2h gate on the real orbit_wars engine. Usage:
   python gate.py A.py B.py [n] [players]"""
import sys, os, warnings, contextlib, io
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    from harness import duel

def _abs(p):
    return os.path.abspath(p) if p.endswith(".py") else p

def _label(p):
    if p.endswith(".py"):
        d = os.path.basename(os.path.dirname(p))
        return d if d not in ("submissions", "opponents", "") else os.path.basename(p)[:-3]
    return p

A, B = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
players = int(sys.argv[4]) if len(sys.argv) > 4 else 2
print(f"{_label(A)}  vs  {_label(B)}   (n={n}, {players}p)")
duel(_abs(A), _abs(B), n=n, players=players)
