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

RF = 8          # relative-pair feature dim
CENTER = 50.0


def compute_R(planets, av, me, max_p=MAX_P):
    """Pairwise relative geometry, FEASIBILITY-AWARE. Returns [max_p, max_p, RF] float32.

    R[i,j] for source planet i -> target planet j:
      [ log1p(d)/4,            # multi-scale distance
        sin(bear), cos(bear),  # absolute bearing i->j
        sin(dphi), cos(dphi),  # relative orbital phase (i vs j around the sun)
        reach,                 # 1 if solve_intercept finds a sun-safe interception (the unlock)
        tanh((src_ships - tgt_ships)/20) ]   # rough net-ships-to-take proxy
    Index axis = planet slot order (same as P/M). Pads to max_p.
    """
    P = planets[:max_p]
    n = len(P)
    R = np.zeros((max_p, max_p, RF), dtype=np.float32)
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
            R[i, j, 7] = 1.0   # bias/intercept indicator (lets the MLP learn a base offset)
    return R


def make_net_relpos(torch, nn, d_model=64, nhead=4, layers=2):
    """AZNet + relative-attention bias on the pointer head. Same interface as
    az_train.make_net but forward takes an extra R [B,N,N,RF]."""
    dh = d_model // nhead

    class AZNetRel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(PF + GF, d_model)
            enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2 * d_model,
                                             batch_first=True, dropout=0.0)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.wq = nn.Linear(d_model, d_model); self.wk = nn.Linear(d_model, d_model)
            self.rel = nn.Sequential(nn.Linear(RF, d_model), nn.ReLU(),
                                     nn.Linear(d_model, nhead))    # R -> per-head pair bias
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
    # compute_R smoke on a synthetic planet set
    planets = [[0, 0, 30.0, 30.0, 2.0, 50, 3], [1, 1, 70.0, 70.0, 2.0, 40, 4],
               [2, -1, 55.0, 20.0, 1.5, 10, 2]]
    Rr = compute_R(planets, 0.03, me=0)
    print(f"compute_R: shape={Rr.shape}, reach[0,2]={Rr[0,2,5]}, nonzero_pairs={(Rr.any(-1)).sum()}")
