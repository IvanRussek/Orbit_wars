"""Relational policy for Orbit Wars — the architecture the flat token model lacks.

Three levers, all fed by relfeat.py:
  1. EDGE-BIASED ATTENTION. The [P,P,DE] relational matrix (ETA / reachability /
     ships-needed / feasible / dispatch / race) is MLP'd to a per-head additive bias and
     added to the attention logits in EVERY encoder layer AND the pointer. The model
     relates planets by time-to-arrive, not euclidean distance (key in an orbital game).
  2. FLEET-AGGREGATION BRANCH. Per planet, the top-K incoming fleets [P,K,DF] are embedded
     and pooled by a learnable query (cross-attention) into a per-planet fleet-context
     vector that is fused into the node embedding.
  3. FORWARD-STATE NODE FEATURES. relfeat's node_extra (N-step forward ownership/ships,
     flip time, reach degrees, value) is concatenated into the token before embedding.

Output interface matches BCPolicy exactly:
  logits [B,P,P+1]  (per source: P send-targets + NOOP at index P)
  frac   [B,P]      (sigmoid launched fraction per source)
  value  [B]        (tanh, for PPO; optional)
so the existing labels, pointer-sampling, selfplay and deploy code work unchanged.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn

NEG = -1e4   # fp16-safe attention mask fill


class EdgeAttn(nn.Module):
    """Multi-head self-attention with an additive per-head edge bias [B,H,L,L]."""
    def __init__(self, d, heads, drop=0.1):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d); self.drop = nn.Dropout(drop)

    def forward(self, x, ebias, key_pad):
        B, L, d = x.shape
        q = self.q(x).view(B, L, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, L, self.h, self.dh).transpose(1, 2)
        v = self.v(x).view(B, L, self.h, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh) + ebias        # [B,H,L,L]
        att = att.masked_fill(key_pad[:, None, None, :], NEG)
        att = self.drop(att.softmax(-1))
        out = (att @ v).transpose(1, 2).reshape(B, L, d)
        return self.o(out)


class EdgeLayer(nn.Module):
    """Pre-norm transformer layer with edge-biased attention + GELU FFN."""
    def __init__(self, d, heads, ff, drop=0.1):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.attn = EdgeAttn(d, heads, drop)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, ebias, key_pad):
        x = x + self.drop(self.attn(self.n1(x), ebias, key_pad))
        x = x + self.drop(self.ff(self.n2(x)))
        return x


class FleetPool(nn.Module):
    """Per-planet learnable-query pool over its top-K incoming fleets -> context vector."""
    def __init__(self, fdim, d, heads=4, drop=0.1):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(fdim, d), nn.GELU(), nn.LayerNorm(d))
        self.q = nn.Parameter(torch.randn(d) * 0.02)
        self.h, self.dh = heads, d // heads
        self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, fleets):                       # fleets [B,P,K,F]
        B, P, K, F = fleets.shape
        present = (fleets.abs().sum(-1) > 0)         # [B,P,K] real fleet slots
        x = self.embed(fleets)                       # [B,P,K,d]
        k = self.k(x).view(B, P, K, self.h, self.dh)
        v = self.v(x).view(B, P, K, self.h, self.dh)
        q = self.q.view(self.h, self.dh)
        att = torch.einsum("hd,bpkhd->bphk", q, k) / math.sqrt(self.dh)   # [B,P,h,K]
        att = att.masked_fill(~present[:, :, None, :], NEG).softmax(-1)
        ctx = torch.einsum("bphk,bpkhd->bphd", att, v).reshape(B, P, -1)
        ctx = self.o(ctx)
        ctx = ctx * present.any(-1, keepdim=True).float()   # zero planets with no incoming
        return self.drop(ctx)


class RelPolicy(nn.Module):
    def __init__(self, d_model=384, layers=8, heads=6, ff=1536, dropout=0.1,
                 node_dim=27, node_extra=12, gdim=14, edge_dim=7, fleet_dim=6, **_):
        super().__init__()
        self.d = d_model
        self.tok = nn.Sequential(nn.Linear(node_dim + node_extra, d_model), nn.GELU(),
                                 nn.LayerNorm(d_model))
        self.glob = nn.Sequential(nn.Linear(gdim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.fleet = FleetPool(fleet_dim, d_model, heads=4, drop=dropout)
        # edge -> per-head attention bias (shared across layers) + a CLS row/col of zeros
        self.ebias = nn.Sequential(nn.Linear(edge_dim, edge_dim * 2), nn.GELU(),
                                   nn.Linear(edge_dim * 2, heads))
        self.layers = nn.ModuleList([EdgeLayer(d_model, heads, ff, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model); self.k = nn.Linear(d_model, d_model)
        self.noop = nn.Linear(d_model, 1)
        # pointer edge bias: per (src,tgt) edge -> scalar logit
        self.pbias = nn.Sequential(nn.Linear(edge_dim, 32), nn.GELU(), nn.Linear(32, 1))
        self.frac = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                                  nn.Linear(d_model // 2, 1))
        self.value_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                                        nn.Linear(d_model // 2, 1))
        self.heads = heads

    def forward(self, tokens, node_extra, pmask, gvec, edge, fleets, return_value=False):
        """tokens[B,P,Dn] node_extra[B,P,Dx] pmask[B,P] gvec[B,Dg] edge[B,P,P,De] fleets[B,P,K,Df]"""
        B, P, _ = tokens.shape
        node = self.tok(torch.cat([tokens, node_extra], -1)) + self.fleet(fleets)   # [B,P,d]
        g = self.glob(gvec).unsqueeze(1)                                            # [B,1,d]
        seq = torch.cat([g, node], 1)                                              # [B,P+1,d]
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=tokens.device),
                         ~pmask], 1)                                               # True=pad
        # per-head edge bias [B,H,P+1,P+1] with a zero CLS row/col
        eb = self.ebias(edge).permute(0, 3, 1, 2)                                  # [B,H,P,P]
        ebias = torch.zeros(B, self.heads, P + 1, P + 1, device=tokens.device, dtype=eb.dtype)
        ebias[:, :, 1:, 1:] = eb
        x = seq
        for lyr in self.layers:
            x = lyr(x, ebias, kpm)
        x = self.norm(x)
        e = x[:, 1:, :]                                                            # [B,P,d] per-planet
        q = self.q(e); k = self.k(e)
        attn = torch.einsum("bpd,bqd->bpq", q, k) / math.sqrt(self.d)              # [B,P,P]
        attn = attn + self.pbias(edge).squeeze(-1)                                 # ETA/feasible edge bias
        noop = self.noop(e)                                                        # [B,P,1]
        logits = torch.cat([attn, noop], -1)                                       # [B,P,P+1]
        frac = torch.sigmoid(self.frac(e)).squeeze(-1)                             # [B,P]
        if return_value:
            value = torch.tanh(self.value_head(x[:, 0, :])).squeeze(-1)            # CLS
            return logits, frac, value
        return logits, frac
