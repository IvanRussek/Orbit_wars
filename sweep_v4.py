"""Sweep v4 knobs vs the key opponents (safar1, shuming, starter)."""
import sys, warnings, os, importlib.util, itertools; warnings.filterwarnings("ignore")
os.chdir("/home/max/kaggle/orbit-wars"); sys.path.insert(0,".")
from harness import duel
spec = importlib.util.spec_from_file_location("v4", "agents/greedy_v4.py")
v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)

OPPS = {"starter":"starter",
        "safar1":"opponents/safar1_lb-score-1101.py",
        "shuming":"opponents/shummingfang_orbit-wars-exp30.py"}

import copy
base = dict(v4.KNOBS)
configs = {
    "base":        base,
    "lowReserve":  {**base, "reserve":1, "hold_base":2, "hold_prod":2.0},
    "highHold":    {**base, "reserve":4, "hold_base":8, "hold_prod":5.0},
    "fastExpand":  {**base, "reserve":1, "hold_base":2, "hold_prod":1.5, "eta_penalty":1.5},
    "balanced":    {**base, "reserve":3, "hold_base":5, "hold_prod":3.0, "eta_penalty":1.0},
}
n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
for cname, K in configs.items():
    me = lambda obs, config=None, _K=K: v4.agent(obs, config, _K)
    line = f"{cname:11s}"
    for oname, opath in OPPS.items():
        r = duel(me, opath, n=n, players=2, verbose=False)
        line += f" | {oname}: WR={r['winrate']:.2f} m={r['avg_margin']:+5.0f}"
    print(line, flush=True)
print("DONE")
