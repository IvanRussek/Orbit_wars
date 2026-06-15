import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/max/kaggle/orbit-wars")
import os; os.chdir("/home/max/kaggle/orbit-wars")
from harness import duel
SAF = "opponents/safar1_lb-score-1101.py"
ROM = "opponents/romantamrazov.py"
SUN = "opponents/suneetsaini.py"
print(">>> KEY: romantamrazov(1224) vs safar1(1101) — 2p n=10", flush=True)
duel(ROM, SAF, n=10, players=2)
print(">>> romantamrazov(1224) vs suneetsaini(1200) — 2p n=10", flush=True)
duel(ROM, SUN, n=10, players=2)
print("DONE", flush=True)
