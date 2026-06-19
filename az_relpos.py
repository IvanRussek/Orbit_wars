"""Relative positional encoding (PairPose-style) for the AZ entity-transformer.

WHY: the learned policy caps at silver/0.0 because absolute per-planet features
(x,y,owner,ships,prod) can't express the pair predicate that actually drives a move:
"can source i take target j" — a nonlinear function of orbital intercept geometry +
sun-crossing + defenders-at-arrival. We inject that as a RELATIVE-ATTENTION BIAS on the
policy head's existing O(N^2) source->target pointer einsum (az_train.make_net L142).

We use an additive relative-bias (Shaw-style), NOT RoPE, because the bias can carry
FEASIBILITY (reach/eta from the exact solve_intercept solver) which RoPE cannot express,
and because it drops onto the pair matrix we already own (~no surgery on the encoder).

Drop-in: train with `make_net_relpos` instead of `make_net`, thread an R tensor
[B,N,N,RF] (from `compute_R`) into forward(P,M,G,R). Featurize/gen must save R; az_actor
must compute R at inference. See A/B plan in beleriand_search_distill notes.
"""
import math
import numpy as np

try:
    from az_train import MAX_P, PF, GF
except Exception:
    MAX_P, PF, GF = 32, 10, 8

from orbital import solve_intercept

RF = 11         # relative-pair feature dim (8 geometry/feasibility + 3 comet)
CENTER = 50.0


def _comet_life(comet_ids, comets):
    """{planet_id: remaining_turns_on_board} from the comet groups' paths/path_index.
    Comets are temporary (leave the board -> garrison lost), so 'remaining life' is the
    decisive value signal: long-lived comet = worth capturing, short = a trap."""
    life = {}
    try:
        cset = set(int(c) for c in (comet_ids or []))
        for g in (comets or []):
            pids = g.get("planet_ids", []); paths = g.get("paths", []); pidx = int(g.get("path_index", 0))
            for k, pid in enumerate(pids):
                if int(pid) in cset and k < len(paths):
                    life[int(pid)] = max(0, len(paths[k]) - pidx)
    except Exception:
        pass
    return life


def compute_R(planets, av, me, max_p=MAX_P, comet_ids=None, comets=None):
    """Pairwise relative geometry, FEASIBILITY-AWARE + COMET-AWARE. [max_p,max_p,RF] f32.

    R[i,j] for source planet i -> target planet j:
      [ log1p(d)/4, sin/cos bear, sin/cos dphi,   # geometry (relative, orbit-phase)
        reach,                                     # solve_intercept sun-safe (the unlock)
        tanh((src_ships - tgt_ships)/20),          # net-ships-to-take proxy
        1.0,                                       # base-offset indicator
        is_comet(j),                               # COMET: target is a comet
        tanh(remaining_life(j)/50),                # COMET: turns before it leaves (value gate)
        capturable_before_expiry(j) ]              # COMET: can reach it AND hold it (not a trap)
    The learned net is NOT no-seams-bound (unlike the producer, which break-evens on comets),
    so these let it decide WHEN a comet is a real free-economy capture vs a departing trap.
    Pads to max_p.
    """
    P = planets[:max_p]
    n = len(P)
    R = np.zeros((max_p, max_p, RF), dtype=np.float32)
    life = _comet_life(comet_ids, comets)
    for i in range(n):
        si = P[i]
        sx, sy, s_ships = si[2], si[3], si[5]
        phi_i = math.atan2(sy - CENTER, sx - CENTER)
        for j in range(n):
            if i == j:
                continue
            tj = P[j]
            tx, ty = tj[2], tj[3]
            dx, dy = tx - sx, ty - sy
            d = math.hypot(dx, dy)
            bear = math.atan2(dy, dx)
            dphi = math.atan2(ty - CENTER, tx - CENTER) - phi_i
            reach = 0.0
            try:
                sol = solve_intercept(sx, sy, tj, max(s_ships, 2.0), av)
                if sol is not None:
                    reach = 1.0
            except Exception:
                pass
            R[i, j, 0] = math.log1p(d) / 4.0
            R[i, j, 1] = math.sin(bear); R[i, j, 2] = math.cos(bear)
            R[i, j, 3] = math.sin(dphi); R[i, j, 4] = math.cos(dphi)
            R[i, j, 5] = reach
            R[i, j, 6] = math.tanh((s_ships - tj[5]) / 20.0)
            R[i, j, 7] = 1.0
            # --- comet features (target is a comet) ---
            rem = life.get(int(tj[0]))
            if rem is not None:
                R[i, j, 8] = 1.0
                R[i, j, 9] = math.tanh(rem / 50.0)
                # rough reachable-before-expiry: travel time (d / ~mid-fleet-speed) < remaining life
                R[i, j, 10] = 1.0 if (reach > 0.0 and (d / 3.0) < rem) else 0.0
    return R


def make_net_relpos(torch, nn, d_model=64, nhead=4, layers=2, pf=PF, gf=GF,
                    ff_mult=2, dropout=0.0, arch="base"):
    """AZNet + relative-attention bias on the pointer head. Same interface as
    az_train.make_net but forward takes an extra R [B,N,N,RF]. pf/gf parameterize the
    feature dims so this drops onto EITHER az_train (PF=10) OR az_train3 (PF=20, the net
    the RL loops az_pg4/az_pg5 use) — pass pf=az_train3.PF, gf=az_train3.GF for the RL stack.
    ff_mult/dropout mirror az_train3.make_net so a d256/ff_mult=4 BC warm-start state_dict loads
    cleanly (only the fresh `rel` head missing). arch is accepted for cfg-passing compatibility;
    relpos always overrides the pointer with the base+relbias head."""
    dh = d_model // nhead

    class AZNetRel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(pf + gf, d_model)
            enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=ff_mult * d_model,
                                             batch_first=True, dropout=dropout)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.wq = nn.Linear(d_model, d_model); self.wk = nn.Linear(d_model, d_model)
            self.rel = nn.Sequential(nn.Linear(RF, d_model), nn.ReLU(),
                                     nn.Linear(d_model, nhead))    # R -> per-head pair bias
            nn.init.zeros_(self.rel[-1].weight); nn.init.zeros_(self.rel[-1].bias)  # relbias=0 at init: net == warm-start, rel learns additively (random init corrupts the pretrained pointer; a strict=False frozen teacher's random rel-head makes KL anchor to garbage -> collapse)
            self.noop = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.size = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.val = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            self.scale = dh ** -0.5

        def forward(self, P, M, G, R):
            B, N, _ = P.shape
            x = torch.cat([P, G.unsqueeze(1).expand(B, N, G.shape[-1])], -1)
            h = self.embed(x)
            pad = (M == 0)
            h = self.enc(h, src_key_padding_mask=pad)                       # [B,N,D]
            q = self.wq(h).view(B, N, nhead, dh).permute(0, 2, 1, 3)        # [B,H,N,dh]
            k = self.wk(h).view(B, N, nhead, dh).permute(0, 2, 1, 3)
            content = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale    # [B,H,N,N]
            relbias = self.rel(R).permute(0, 3, 1, 2)                       # [B,H,N,N]
            tgt = (content + relbias).mean(1)                              # [B,N,N] combine heads
            eye = torch.eye(N, device=P.device, dtype=torch.bool).unsqueeze(0)
            badj = pad.unsqueeze(1) | eye
            tgt = tgt.masked_fill(badj, -1e9)
            noop = self.noop(h)                                            # [B,N,1]
            logits = torch.cat([tgt, noop], -1)                           # [B,N,N+1]
            size = torch.sigmoid(self.size(h)).squeeze(-1)                # [B,N]
            hm = (h * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
            value = torch.sigmoid(self.val(hm)).squeeze(-1)               # [B]
            return logits, size, value
    return AZNetRel()


if __name__ == "__main__":
    # self-test: architecture forward + shape check (no training)
    import torch, torch.nn as nn
    B, N = 4, MAX_P
    net = make_net_relpos(torch, nn)
    P = torch.randn(B, N, PF); M = (torch.rand(B, N) > 0.3).float()
    G = torch.randn(B, GF); R = torch.randn(B, N, N, RF)
    logits, size, value = net(P, M, G, R)
    nparams = sum(p.numel() for p in net.parameters())
    print(f"OK forward: logits={tuple(logits.shape)} (want {(B,N,N+1)}), "
          f"size={tuple(size.shape)} (want {(B,N)}), value={tuple(value.shape)} (want {(B,)}); "
          f"params={nparams}")
    # compute_R smoke on a synthetic planet set, with a COMET (planet id 2)
    planets = [[0, 0, 30.0, 30.0, 2.0, 50, 3], [1, 1, 70.0, 70.0, 2.0, 40, 4],
               [2, -1, 55.0, 20.0, 1.0, 8, 1]]    # id 2 = the comet
    comet_ids = [2]
    comets = [{"planet_ids": [2], "paths": [[[0, 0]] * 40], "path_index": 10}]  # 30 turns of life left
    Rr = compute_R(planets, 0.03, me=0, comet_ids=comet_ids, comets=comets)
    print(f"compute_R: shape={Rr.shape} (RF={RF}), reach[0,2]={Rr[0,2,5]}, "
          f"is_comet[0,2]={Rr[0,2,8]}, comet_life[0,2]={Rr[0,2,9]:.3f}, capturable[0,2]={Rr[0,2,10]}, "
          f"is_comet[0,1](non-comet)={Rr[0,1,8]}")
