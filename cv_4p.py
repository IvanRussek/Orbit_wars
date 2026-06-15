import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/max/kaggle/orbit-wars")
import os; os.chdir("/home/max/kaggle/orbit-wars")
from harness import duel
SAF = "opponents/safar1_lb-score-1101.py"
ROM = "opponents/romantamrazov.py"
SUN = "opponents/suneetsaini.py"
print(">>> 4p balanced: romantamrazov(1224) vs safar1(1101) — 2v2 n=8", flush=True)
duel(ROM, SAF, n=8, players=4)
print(">>> 4p balanced: suneetsaini(1200) vs safar1(1101) — 2v2 n=8", flush=True)
duel(SUN, SAF, n=8, players=4)
print("DONE", flush=True)
