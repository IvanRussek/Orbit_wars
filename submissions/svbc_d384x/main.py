"""Self-contained entity-transformer BC submission (svbc d384x)."""
import os
import sys

# kaggle exec's this file with no __file__ and a foreign cwd, but adds the
# submission dir to sys.path -> the bundled ``svlib`` package IS importable, and
# its own __file__ tells us where the checkpoint lives.
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
except NameError:
    pass

import svlib
from svlib.infer import BCAgent

_CKPT = os.path.join(os.path.dirname(os.path.abspath(svlib.__file__)), "model.pt")
_AGENT = None


def agent(observation, configuration=None):
    global _AGENT
    if _AGENT is None:
        _AGENT = BCAgent(_CKPT, defend=1.5, noop_bias=0.0)
    return _AGENT.act(observation, configuration)
