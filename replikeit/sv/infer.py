"""Inference: trained BC policy -> Orbit Wars move list.

Pure-torch forward (CPU at eval; torch IS available in the Kaggle runtime, as
the live pcrux/rlres submissions prove). Aiming uses the repo's engine-exact
``robust_aim`` so a chosen target maps to a guaranteed-hitting angle.
"""
from __future__ import annotations

import math
import os
import sys

import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from orbital import robust_aim  # noqa: E402

from .features import featurize, P_MAX  # noqa: E402
from .model import BCPolicy  # noqa: E402


def _player_count(planets, fleets, me):
    mx = me
    for p in planets:
        if len(p) >= 2 and int(p[0]) >= 0 and int(p[1]) >= 0:
            mx = max(mx, int(p[1]))
    for f in fleets:
        if len(f) >= 2 and int(f[0]) >= 0 and int(f[1]) >= 0:
            mx = max(mx, int(f[1]))
    return 4 if mx >= 2 else 2


def _ship_speed(config):
    if config is None:
        return 6.0
    if isinstance(config, dict):
        return float(config.get("shipSpeed", 6.0))
    return float(getattr(config, "shipSpeed", 6.0))


class BCAgent:
    def __init__(self, ckpt_path, device="cpu", noop_bias=0.0, min_frac=0.05,
                 defend=0.0):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.model = BCPolicy(**ck["cfg"]).to(device)
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.device = device
        self.noop_bias = noop_bias        # add to NOOP logit at infer (>0 = calmer)
        self.min_frac = min_frac
        self.defend = defend              # keep garrison >= defend*(incoming threat)
        torch.set_num_threads(1)

    @torch.no_grad()
    def act(self, obs, config=None):
        me = int(obs["player"])
        planets = [p for p in obs.get("planets", []) if len(p) >= 7]
        fleets = obs.get("fleets", []) or []
        pc = _player_count(planets, fleets, me)
        av = float(obs.get("angular_velocity", 0.03))
        ms = _ship_speed(config)

        ft = featurize(obs, me, pc)
        tokens = torch.from_numpy(ft["tokens"]).unsqueeze(0).to(self.device)
        pmask = torch.from_numpy(ft["pmask"]).unsqueeze(0).to(self.device)
        gvec = torch.from_numpy(ft["gvec"]).unsqueeze(0).to(self.device)
        logits, frac = self.model(tokens, pmask, gvec)
        logits = logits[0]                 # [P, P+1]
        frac = frac[0]                     # [P]
        if self.noop_bias:
            logits[:, P_MAX] = logits[:, P_MAX] + self.noop_bias

        pid = ft["pid"]
        by_id = {int(p[0]): p for p in planets if int(p[0]) >= 0}
        smask = ft["smask"]
        cls = logits.argmax(-1).cpu().numpy()
        moves = []
        for i in range(P_MAX):
            if not smask[i]:
                continue
            c = int(cls[i])
            if c >= P_MAX:                  # NOOP
                continue
            sid = int(pid[i]); tid = int(pid[c])
            if tid < 0 or tid == sid:
                continue
            src = by_id.get(sid); tgt = by_id.get(tid)
            if src is None or tgt is None:
                continue
            avail = int(src[5])
            if avail < 1:
                continue
            f = float(frac[i].item())
            ships = int(round(max(self.min_frac, f) * avail))
            ships = max(1, min(avail, ships))
            if self.defend > 0:
                reserve = self.defend * max(0.0, ft["inc_en"].get(sid, 0.0)
                                            - ft["inc_my"].get(sid, 0.0))
                cap = avail - int(math.ceil(reserve))
                ships = min(ships, cap)
                if ships < 1:
                    continue
            angle = robust_aim(src, tgt, ships, planets, av, ms)
            if angle is None:
                continue
            moves.append([sid, float(angle), ships])
        return moves


_AGENT = None


def get_agent(ckpt_path=None, **kw):
    global _AGENT
    if _AGENT is None:
        ckpt_path = ckpt_path or os.environ.get(
            "SVBC_CKPT", os.path.join(_ROOT, "replikeit", "models", "bc.pt"))
        kw.setdefault("defend", float(os.environ.get("SVBC_DEFEND", "0")))
        kw.setdefault("noop_bias", float(os.environ.get("SVBC_NOOP_BIAS", "0")))
        _AGENT = BCAgent(ckpt_path, **kw)
    return _AGENT
