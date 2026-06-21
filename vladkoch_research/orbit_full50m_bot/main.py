"""Parametrized d384 best-bot candidate (FEAT_V3, svlib).

Reads inference knobs from env so bench.py can sweep them without retraining:
  SVBC_NOOP_BIAS  add to NOOP logit (<0 = more aggressive, Dmitrii's trick)
  SVBC_DEFEND     garrison reserve multiplier (default 2.0, the bot's shipped value)
  SVBC_MINFRAC    floor on launched fraction (default 0.05)
FEAT_V=3 must be pinned before importing svlib (featurizer reads it at import).
"""
import os
import sys

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
except NameError:
    pass

os.environ["FEAT_V"] = "3"
import svlib  # noqa: E402
from svlib.infer import BCAgent  # noqa: E402

_CKPT = os.path.join(os.path.dirname(os.path.abspath(svlib.__file__)), "model.pt")
_AGENT = None


def agent(observation, configuration=None):
    global _AGENT
    if _AGENT is None:
        _AGENT = BCAgent(
            _CKPT,
            noop_bias=float(os.environ.get("SVBC_NOOP_BIAS", "0")),
            defend=float(os.environ.get("SVBC_DEFEND", "2.0")),
            min_frac=float(os.environ.get("SVBC_MINFRAC", "0.05")),
        )
    return _AGENT.act(observation, configuration)
