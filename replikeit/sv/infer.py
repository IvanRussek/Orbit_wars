"""Inference: trained BC policy -> Orbit Wars move list.

Pure-torch forward (CPU at eval; torch IS available in the Kaggle runtime, as
the live pcrux/rlres submissions prove). Aiming uses the repo's engine-exact
``robust_aim`` so a chosen target maps to a guaranteed-hitting angle.
"""
from __future__ import annotations

import copy
import math
import os
import sys

import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from orbital import robust_aim  # noqa: E402
from sim import step as sim_step, score as sim_score, state_from_obs  # noqa: E402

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
                 defend=0.0, search=False, search_defends=(0.0, 1.0, 2.0, 3.0),
                 rollout=14):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.model = BCPolicy(**ck["cfg"]).to(device)
        self.model.load_state_dict(ck["state"], strict=False)  # tolerate value_head absence
        self.model.eval()
        self.device = device
        self.noop_bias = noop_bias        # add to NOOP logit at infer (>0 = calmer)
        self.min_frac = min_frac
        self.defend = defend              # keep garrison >= defend*(incoming threat)
        self.search = search              # rollout-pick the best defend level per turn
        self.search_defends = search_defends
        self.rollout = rollout            # sim steps to look ahead
        # Deployment runs ONE game/turn -> use cores for the forward (a 25M net is
        # ~180-360ms single-thread vs ~60-120ms multi). Local bench/selfplay run
        # many games/box -> set SVBC_THREADS=1 there to avoid oversubscription.
        torch.set_num_threads(int(os.environ.get("SVBC_THREADS", "4")))

    @torch.no_grad()
    def _decide(self, obs, config):
        """Run the policy once -> per-source decisions + board context."""
        me = int(obs["player"])
        planets = [p for p in obs.get("planets", []) if len(p) >= 7]
        fleets = obs.get("fleets", []) or []
        pc = _player_count(planets, fleets, me)
        av = float(obs.get("angular_velocity", 0.03))
        ms = _ship_speed(config)

        ft = featurize(obs, me, pc, ms=ms)   # threat ETAs at the real ship speed
        tokens = torch.from_numpy(ft["tokens"]).unsqueeze(0).to(self.device)
        pmask = torch.from_numpy(ft["pmask"]).unsqueeze(0).to(self.device)
        gvec = torch.from_numpy(ft["gvec"]).unsqueeze(0).to(self.device)
        logits, frac = self.model(tokens, pmask, gvec)
        logits, frac = logits[0], frac[0]
        if self.noop_bias:
            logits[:, P_MAX] = logits[:, P_MAX] + self.noop_bias

        pid = ft["pid"]; smask = ft["smask"]
        by_id = {int(p[0]): p for p in planets if int(p[0]) >= 0}
        cls = logits.argmax(-1).cpu().numpy()
        decisions = []   # (sid, src, tgt, avail, frac_pred)
        for i in range(P_MAX):
            if not smask[i]:
                continue
            c = int(cls[i])
            if c >= P_MAX:
                continue
            sid, tid = int(pid[i]), int(pid[c])
            if tid < 0 or tid == sid:
                continue
            src, tgt = by_id.get(sid), by_id.get(tid)
            if src is None or tgt is None or int(src[5]) < 1:
                continue
            decisions.append((sid, src, tgt, int(src[5]), float(frac[i].item())))
        return decisions, planets, av, ms, pc, me, ft

    def _materialize(self, decisions, planets, av, ms, ft, defend):
        """Decisions -> move list at a given defensive-reserve level."""
        moves = []
        for sid, src, tgt, avail, f in decisions:
            ships = int(round(max(self.min_frac, f) * avail))
            ships = max(1, min(avail, ships))
            if defend > 0:
                reserve = defend * max(0.0, ft["inc_en"].get(sid, 0.0)
                                       - ft["inc_my"].get(sid, 0.0))
                ships = min(ships, avail - int(math.ceil(reserve)))
                if ships < 1:
                    continue
            angle = robust_aim(src, tgt, ships, planets, av, ms)
            if angle is None:
                continue
            moves.append([sid, float(angle), ships])
        return moves

    def _rollout_margin(self, state, my_moves, me, pc, ms):
        """Apply my_moves then coast `rollout` ticks (opponents pass); return my
        score margin. Cheap evaluation that catches over-extension/wipes."""
        st = copy.deepcopy(state)
        acts = [[] for _ in range(pc)]
        acts[me] = my_moves
        try:
            sim_step(st, acts, pc, ms)
            empty = [[] for _ in range(pc)]
            for _ in range(self.rollout - 1):
                sim_step(st, empty, pc, ms)
        except Exception:  # noqa: BLE001 - never let sim kill the turn
            return -1e9
        sc = sim_score(st, pc)
        return sc[me] - max(sc[i] for i in range(pc) if i != me)

    def act(self, obs, config=None):
        decisions, planets, av, ms, pc, me, ft = self._decide(obs, config)
        if not self.search or not decisions:
            return self._materialize(decisions, planets, av, ms, ft, self.defend)
        state = state_from_obs(obs)
        best_moves, best_margin = None, -1e18
        for d in self.search_defends:
            mv = self._materialize(decisions, planets, av, ms, ft, d)
            m = self._rollout_margin(state, mv, me, pc, ms)
            if m > best_margin:
                best_margin, best_moves = m, mv
        return best_moves if best_moves is not None else []


_AGENT = None


def get_agent(ckpt_path=None, **kw):
    global _AGENT
    if _AGENT is None:
        ckpt_path = ckpt_path or os.environ.get(
            "SVBC_CKPT", os.path.join(_ROOT, "replikeit", "models", "bc.pt"))
        kw.setdefault("defend", float(os.environ.get("SVBC_DEFEND", "0")))
        kw.setdefault("noop_bias", float(os.environ.get("SVBC_NOOP_BIAS", "0")))
        kw.setdefault("search", os.environ.get("SVBC_SEARCH", "0") == "1")
        if os.environ.get("SVBC_ROLLOUT"):
            kw.setdefault("rollout", int(os.environ["SVBC_ROLLOUT"]))
        _AGENT = BCAgent(ckpt_path, **kw)
    return _AGENT
