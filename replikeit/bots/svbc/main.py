"""Bench/submission entry for the entity-transformer BC policy.

kaggle_environments exec's this file WITHOUT setting ``__file__`` (the crash
that silently killed crux twice), so we must locate the repo without it.
Checkpoint path comes from $SVBC_CKPT (default <root>/replikeit/models/bc.pt).
"""
import os
import sys


def _find_root():
    # $SVBC_ROOT wins; else walk up from cwd looking for orbital.py + replikeit/
    env = os.environ.get("SVBC_ROOT")
    if env and os.path.exists(os.path.join(env, "orbital.py")):
        return env
    d = os.getcwd()
    for _ in range(8):
        if os.path.exists(os.path.join(d, "orbital.py")) and \
           os.path.isdir(os.path.join(d, "replikeit")):
            return d
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return os.getcwd()


_ROOT = _find_root()
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from replikeit.sv.infer import get_agent  # noqa: E402


def agent(observation, configuration=None):
    return get_agent().act(observation, configuration)
