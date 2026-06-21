"""Per-source-planet action labels for behaviour cloning.

For each owned source planet we recover what the demonstrator did from the move
list: which target it launched at (mapped angle -> target via the engine-exact
``first_collision``) and what fraction of the source garrison it sent. Multiple
launches from one source collapse to the largest (covers the dominant move;
autoregressive multi-launch is a later upgrade).

Label arrays align with the featurizer's planet slots (``pid``):
    tgt  [P_MAX]  int64   class per source slot: target slot index, P_MAX=NOOP,
                          -100 = ignore (slot is not a source)
    frac [P_MAX]  float32 launched fraction of source ships in (0,1];
                          -1 = ignore (NOOP or non-source)
"""
from __future__ import annotations

import sys
import os
import numpy as np

# orbital.py lives at repo root (pure-python, math only)
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from orbital import first_collision  # noqa: E402

from .features import P_MAX  # noqa: E402

NOOP = P_MAX
IGNORE = -100


def make_labels(obs: dict, action: list, me: int, pid: np.ndarray,
                smask: np.ndarray, tmask: np.ndarray):
    """Return (tgt[P_MAX] int64, frac[P_MAX] float32, stats dict)."""
    planets = [p for p in obs.get("planets", []) if len(p) >= 7 and int(p[0]) >= 0]
    by_id = {int(p[0]): p for p in planets}
    slot_of = {int(pid[i]): i for i in range(P_MAX) if pid[i] >= 0}
    av = float(obs.get("angular_velocity", 0.03))
    cfg = obs.get("config") or {}
    ms = float(cfg.get("shipSpeed", 6.0)) if isinstance(cfg, dict) else 6.0

    tgt = np.full(P_MAX, IGNORE, np.int64)
    frac = np.full(P_MAX, -1.0, np.float32)

    # default every source -> NOOP; overwrite where a launch is found
    for i in range(P_MAX):
        if smask[i]:
            tgt[i] = NOOP
            frac[i] = -1.0

    # group launches by source, keep the largest
    best: dict[int, tuple] = {}  # src_id -> (ships, angle)
    for mv in action:
        if len(mv) < 3:
            continue
        sid, angle, ships = int(mv[0]), float(mv[1]), float(mv[2])
        src = by_id.get(sid)
        if src is None or int(src[1]) != me or ships < 1:
            continue
        if sid not in best or ships > best[sid][0]:
            best[sid] = (ships, angle)

    mapped = unmapped = 0
    for sid, (ships, angle) in best.items():
        si = slot_of.get(sid)
        if si is None or not smask[si]:
            continue
        src = by_id[sid]
        kind, hit_id, _ = first_collision(src, angle, ships, planets, av, ms)
        ti = slot_of.get(int(hit_id)) if kind == "planet" else None
        if ti is not None and ti != si and tmask[ti]:
            tgt[si] = ti
            frac[si] = float(min(1.0, ships / max(1.0, float(src[5]))))
            mapped += 1
        else:
            # launch we can't express as a target capture -> treat as NOOP
            unmapped += 1
    return tgt, frac, {"launches": len(best), "mapped": mapped, "unmapped": unmapped}
