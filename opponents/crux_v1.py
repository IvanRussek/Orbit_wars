"""crux_v1 as a SEARCH training opponent (loadable via opponents/*.py).

Thin loader for the multi-file submission submissions/crux_v1/ (value-guided search bot,
the crux family that anchors ~silver on the ladder). Use as a strong sparring opponent.

CAVEAT: crux_v1 and hsearch_v1 share internal module names (producer_core, _cruxsim,
orbit_lite) -> do NOT load both in one process/league worker. Pick ONE search bot per run.
"""
import os, sys, importlib.util

_SUB = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "submissions", "crux_v1"))
if _SUB not in sys.path:
    sys.path.insert(0, _SUB)
_spec = importlib.util.spec_from_file_location("_crux_v1_main", os.path.join(_SUB, "main.py"))
_m = importlib.util.module_from_spec(_spec)
sys.modules["_crux_v1_main"] = _m
_spec.loader.exec_module(_m)


def agent(obs, config=None):
    return _m.agent(obs)
