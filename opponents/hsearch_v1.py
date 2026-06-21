"""hsearch_v1 as a STRONG SEARCH training opponent (loadable via opponents/*.py).

Thin loader for the multi-file submission submissions/hsearch_v1/. In TRAINING there is
no 1s/turn ladder limit, so we let it search deeper than the deployed bot via the HS_*
env knobs (stronger teacher). Tune the depth/strength vs speed trade-off with the env:
  HS_MAX_CRUX (search budget, higher=stronger/slower), HS_PER_TURN_CAP (sec/turn cap),
  HS_POL_M, HS_K_HORIZON, HS_CRUX_LO/HI, HS_OVERAGE_FLOOR.
Defaults below = moderately-deep (stronger than the 1s ladder bot, not glacial). Set
HS_MAX_CRUX=500 HS_PER_TURN_CAP=2.5 for a near-oracle (slow) teacher.

CAVEAT: hsearch_v1 and crux_v1 share internal module names (producer_core, _cruxsim,
orbit_lite). Do NOT load both in the same process/league worker — use ONE strong search
bot per run (as the --prod sparring anchor). Single-use is collision-free.
"""
import os, sys, importlib.util

os.environ.setdefault("HS_CRUX_LO", "0.0")
os.environ.setdefault("HS_CRUX_HI", "1.0")
os.environ.setdefault("HS_MAX_CRUX", "150")        # 60=ladder, 500=near-oracle
os.environ.setdefault("HS_PER_TURN_CAP", "1.2")
os.environ.setdefault("HS_OVERAGE_FLOOR", "0")
os.environ.setdefault("HS_POL_M", "12")
os.environ.setdefault("HS_K_HORIZON", "24")

_SUB = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "submissions", "hsearch_v1"))
if _SUB not in sys.path:
    sys.path.insert(0, _SUB)
_spec = importlib.util.spec_from_file_location("_hsearch_v1_main", os.path.join(_SUB, "main.py"))
_m = importlib.util.module_from_spec(_spec)
sys.modules["_hsearch_v1_main"] = _m
_spec.loader.exec_module(_m)


def agent(obs, config=None):
    return _m.agent(obs)
