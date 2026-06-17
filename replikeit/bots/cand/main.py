"""Candidate heuristic bot (autoresearch artifact).

Reuses the EXACT producer_v2s torch flow-engine (zero re-implementation risk) but
exposes the tuning knobs + a thin post-process OVERLAY on the emitted moves. v0 is
byte-equivalent in behaviour to producer_v2s (knobs match, overlay off) so it can
never hard-regress below the deployed base. The autoresearch loop edits KNOBS_2P /
KNOBS_4P / the OVERLAY_* params below, gated by replikeit/eval/bench.py.
"""
from __future__ import annotations
import os, sys, math, dataclasses

# --- locate repo + producer engine -----------------------------------------
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
_REPO = _HERE
for _ in range(6):
    if os.path.isdir(os.path.join(_REPO, "submissions")):
        break
    _REPO = os.path.dirname(_REPO)
_PV2S = os.path.join(_REPO, "submissions", "producer_v2s")
for _p in (_PV2S, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import main as base  # producer_v2s/main.py (engine + ProducerLiteConfig + run_turn)
from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves

# ---------------------------------------------------------------------------
# KNOBS — pure DELTAS over the real producer_v2s configs (empty = byte-identical
# to producer_v2s).  The autoresearch loop edits these.
# ---------------------------------------------------------------------------
KNOBS_2P = dict()
KNOBS_4P = dict()

# Overlay params (all OFF / neutral at v0).
OVERLAY = dict(
    enabled=False,
    # 4p border reserve: hold back this frac of a frontier source's launch in 4p.
    p4_reserve_frac=0.0,
    # endgame hoard: after this step, if winning by >= margin_frac of total, drop attacks
    # that target non-owned planets (keep ships rather than feed doomed late combat).
    hoard_after=500, hoard_margin_frac=0.15,
)


# Optional runtime override (for sweeps): CAND_CONFIG=/path/to.json with keys
# {"KNOBS_2P":{...patch}, "KNOBS_4P":{...patch}, "OVERLAY":{...patch}}.
_cfgpath = os.environ.get("CAND_CONFIG", "")
if _cfgpath and os.path.isfile(_cfgpath):
    import json as _json
    _ov = _json.load(open(_cfgpath))
    KNOBS_2P.update(_ov.get("KNOBS_2P", {}))
    KNOBS_4P.update(_ov.get("KNOBS_4P", {}))
    OVERLAY.update(_ov.get("OVERLAY", {}))


def _cfg(player_count):
    if player_count >= 4:
        return dataclasses.replace(base.CONFIG_4P, **KNOBS_4P)
    return dataclasses.replace(base.ProducerLiteConfig(), **KNOBS_2P)


class _Mem:
    def __init__(self):
        self.m = base.ProducerLiteMemory()
        self.pc = None


_MEM = _Mem()


def _overlay(moves, obs, player_id, player_count, step):
    """Post-process producer's moves. Returns (possibly modified) moves list."""
    if not OVERLAY["enabled"] or not moves:
        return moves
    planets = obs.get("planets", [])
    pmap = {p[0]: p for p in planets}
    me = player_id
    out = []

    # --- endgame ship-hoard: stop feeding doomed late attacks when comfortably ahead ---
    if step >= OVERLAY["hoard_after"]:
        my_ships = sum(p[5] for p in planets if p[1] == me) + \
            sum(f[6] for f in obs.get("fleets", []) if f[1] == me)
        opp_ships = 0
        for pl in range(player_count):
            if pl == me:
                continue
            s = sum(p[5] for p in planets if p[1] == pl) + \
                sum(f[6] for f in obs.get("fleets", []) if f[1] == pl)
            opp_ships = max(opp_ships, s)
        tot = my_ships + opp_ships + 1.0
        if (my_ships - opp_ships) / tot >= OVERLAY["hoard_margin_frac"]:
            # keep only reinforcements to own planets; drop attacks on non-owned
            moves = [m for m in moves if pmap.get(_target_of(m, obs, player_id), [0, me])[1] == me]

    # --- 4p border reserve: shave frontier full-drains ---
    if player_count >= 4 and OVERLAY["p4_reserve_frac"] > 0.0:
        frac = OVERLAY["p4_reserve_frac"]
        for m in moves:
            src = pmap.get(m[0])
            if src is None:
                out.append(m); continue
            # frontier = an enemy planet within reach radius
            enemy_near = any(p[1] >= 0 and p[1] != me and
                             math.hypot(p[2] - src[2], p[3] - src[3]) < 35.0
                             for p in planets)
            if enemy_near:
                keep = int(m[2] * (1.0 - frac))
                if keep >= 1:
                    out.append([m[0], m[1], keep])
            else:
                out.append(m)
        moves = out
    return moves


def _target_of(move, obs, player_id):
    """Best-effort: which planet id does this launch head toward (nearest along angle)?"""
    planets = obs.get("planets", [])
    pmap = {p[0]: p for p in planets}
    src = pmap.get(move[0])
    if src is None:
        return move[0]
    ang = move[1]
    best, bestd = move[0], 1e18
    for p in planets:
        if p[0] == move[0]:
            continue
        dx, dy = p[2] - src[2], p[3] - src[3]
        d = math.hypot(dx, dy)
        if d < 1e-6:
            continue
        # angular alignment (small cross-track) + distance
        align = abs(((math.atan2(dy, dx) - ang + math.pi) % (2 * math.pi)) - math.pi)
        score = d + align * 40.0
        if score < bestd:
            bestd, best = score, p[0]
    return best


def agent(obs):
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    pid = int(player)
    step = int(obs.get("step", 0)) if isinstance(obs, dict) else 0
    if step == 0:
        _MEM.m.reset(); _MEM.pc = None
    if _MEM.pc is None:
        ot0 = single_obs_to_tensor(obs, player_id=pid)
        _MEM.pc = base.largest_initial_player_count(ot0)
    pc = int(_MEM.pc)
    cfg = _cfg(pc)
    ot = single_obs_to_tensor(obs, player_id=pid)
    with torch.no_grad():
        row = base.run_turn(ot, config=cfg, player_count=pc, memory=_MEM.m)
    moves = sparse_action_row_to_moves(row, obs, player_id=pid)
    return _overlay(moves, obs, pid, pc, step)
