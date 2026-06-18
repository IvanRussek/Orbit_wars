"""rlres_v1 = RESIDUAL-over-Producer (RL): producer plays by default; a small entity-attention macro-net
picks an OVERRIDE only when its predicted advantage over base exceeds a margin. First learned actor to
beat producer (offline: 0.58-0.62 vs producer, 0.98 vs penguin). Greedy net + producer, NO search -> fast.
2p only; 4p = pure producer (net trained on 2p). Byte-safe: no __file__ (cwd fallback)."""
import os, sys, math, json
import numpy as np

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
sys.path.insert(0, HERE)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch
torch.set_grad_enabled(False)
try:
    torch.set_num_threads(1)
except Exception:
    pass
import torch.nn as nn
import producer_core as pm
import _cruxsim as S
import _cruxorb as OB

MAX_P = 32; PF = 10; GF = 8
MACROS = ["base", "hold", "strike1", "strike2", "strike3", "estream", "enemyprod"]
NMACRO = len(MACROS)
DEV_MARGIN = float(os.environ.get("DEV_MARGIN", "0.10"))            # deviate from producer only if predicted advantage > this (else BASE)


# ---- featurizer (matches az_train) ----
def _planet_feats(planets, me):
    P = np.zeros((MAX_P, PF), dtype=np.float32); M = np.zeros(MAX_P, dtype=np.float32)
    for i, p in enumerate(planets[:MAX_P]):
        own = p[1]; ships = float(p[5]); prod = float(p[6]) if len(p) > 6 else 1.0
        dsun = math.hypot(p[2] - 50.0, p[3] - 50.0)
        P[i] = [p[2] / 100.0, p[3] / 100.0, 1.0 if own == me else 0.0,
                1.0 if (own >= 0 and own != me) else 0.0, 1.0 if own == -1 else 0.0,
                ships / 100.0, math.log1p(ships) / 8.0, prod / 5.0, dsun / 50.0,
                1.0 if (own == me and ships >= 2) else 0.0]
        M[i] = 1.0
    return P, M


def _glob_feats(planets, fleets, me, step):
    mine = [p for p in planets if p[1] == me]; opps = [p for p in planets if p[1] >= 0 and p[1] != me]
    myfl = sum(f[6] for f in fleets if f[1] == me); opfl = sum(f[6] for f in fleets if f[1] >= 0 and f[1] != me)
    ms = sum(p[5] for p in mine) + myfl; os_ = sum(p[5] for p in opps) + opfl
    return np.array([step / 500.0, len(mine) / 10.0, len(opps) / 10.0, ms / 1000.0, os_ / 1000.0,
                     ms / max(os_, 1.0) / 3.0, myfl / max(ms, 1.0), opfl / max(os_, 1.0)], dtype=np.float32)


def _make_net():
    d = 64
    class MacroNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Linear(PF + GF, d)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, batch_first=True, dropout=0.0), 2)
            self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, NMACRO))
            self.val = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        def forward(self, P, M, G):
            B, N, _ = P.shape
            x = torch.cat([P, G.unsqueeze(1).expand(B, N, G.shape[-1])], -1)
            h = self.enc(self.emb(x), src_key_padding_mask=(M == 0))
            hm = (h * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
            return self.head(hm), torch.sigmoid(self.val(hm)).squeeze(-1)
    return MacroNet()


_NET = None
try:
    _d = torch.load(os.path.join(HERE, "macro_net.pt"), map_location="cpu", weights_only=False)
    _NET = _make_net(); _NET.load_state_dict(_d["state"]); _NET.eval()
except Exception:
    _NET = None


# ---- macro -> plan ----
def _reaim(src_p, ships, tgt_p, av, planets):
    si = OB.solve_intercept(src_p[2], src_p[3], tgt_p, ships, av)
    if si is None:
        return None
    ang = si[0]; kind, pid, _ = OB.first_collision(src_p, ang, ships, planets, av)
    return ang if (kind == "planet" and pid == tgt_p[0]) else None


def _make_plan(key, base_moves, state):
    planets = state["planets"]; av = state["angular_velocity"]; me = state.get("_me", 0)
    pmap = {p[0]: p for p in planets}
    if key == "base":
        return [list(m) for m in base_moves]
    if key == "hold":
        return []
    if key in ("strike1", "strike2", "strike3", "estream"):
        enemy = [p for p in planets if p[1] >= 0 and p[1] != me and p[5] >= 0]
        pool = enemy if enemy else [p for p in planets if p[1] != me]
        mine = [p for p in planets if p[1] == me and p[5] > 1]
        if not pool or not mine:
            return [list(m) for m in base_moves]
        tgt = sorted(pool, key=lambda p: -p[6])[0]
        if key == "estream":
            srcs = sorted(mine, key=lambda p: math.hypot(p[2] - tgt[2], p[3] - tgt[3]))[:2]; frac = 0.85
        else:
            srcs = sorted(mine, key=lambda p: -p[5])[:{"strike1": 1, "strike2": 2, "strike3": 3}[key]]; frac = 1.0
        out = []
        for src in srcs:
            if src[0] == tgt[0]:
                continue
            ships = int(src[5] * frac)
            if ships <= 0:
                continue
            na = _reaim(src, ships, tgt, av, planets)
            if na is not None:
                out.append([src[0], na, ships])
        return out if out else [list(m) for m in base_moves]
    if key == "enemyprod":
        cand = sorted([p for p in planets if p[1] != me], key=lambda p: (p[1] == -1, -p[6], p[5]))
        if not cand:
            return [list(m) for m in base_moves]
        order = sorted(range(len(base_moves)), key=lambda i: -base_moves[i][2]); out = [list(m) for m in base_moves]
        for rank, i in enumerate(order):
            src_id, _, ships = base_moves[i]; src_p = pmap.get(src_id)
            if src_p is None:
                continue
            tgt = cand[rank % len(cand)]
            if tgt[0] == src_id:
                continue
            na = _reaim(src_p, ships, tgt, av, planets)
            if na is not None:
                out[i][1] = na
        return out
    return [list(m) for m in base_moves]


def _players_from_obs(obs):
    owners = [int(obs.get("player", 0))]
    for p in obs.get("planets", []):
        if len(p) > 1:
            owners.append(int(p[1]))
    for f in obs.get("fleets", []):
        if len(f) > 1:
            owners.append(int(f[1]))
    return 4 if max(owners, default=0) >= 2 else 2


_MEM = pm.ProducerLiteMemory()
_STATE = {"last_step": -1}


def agent(obs):
    base_moves = []
    try:
        step = int(obs.get("step", 0))
        if step == 0 or step < _STATE["last_step"]:
            _MEM.reset()
        _STATE["last_step"] = step
        me = int(obs.get("player", 0))
        players = _players_from_obs(obs)
        cfg = pm.CONFIG_4P if players >= 4 else pm.ProducerLiteConfig()
        ot = pm.single_obs_to_tensor(obs, player_id=me)
        base_row = pm.run_turn(ot, config=cfg, player_count=players, memory=_MEM)
        base_moves = pm.sparse_action_row_to_moves(base_row, obs, player_id=me)
        # residual override only in 2p with the net loaded
        if players != 2 or _NET is None or not base_moves:
            return base_moves
        state = S.state_from_obs(obs); state["_me"] = me
        planets = state["planets"]
        if not planets or len(planets) > MAX_P:
            return base_moves
        P, M = _planet_feats(planets, me); G = _glob_feats(planets, state["fleets"], me, step)
        adv, _ = _NET(torch.tensor(P).unsqueeze(0), torch.tensor(M).unsqueeze(0), torch.tensor(G).unsqueeze(0))
        a = adv[0].numpy()
        i = int(a[1:].argmax()) + 1
        if a[i] > DEV_MARGIN:
            plan = _make_plan(MACROS[i], base_moves, state)
            return plan if plan is not None else base_moves
        return base_moves
    except Exception:
        return base_moves
