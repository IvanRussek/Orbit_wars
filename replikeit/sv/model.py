"""Entity-transformer behaviour-cloning policy.

Fixes the three modelling failures of the repo's dead flat-MLP BC:
  * entity tokens + self-attention  (vs flat 24-dim per-pair, no relations)
  * per-source pointer over *all* planets + NOOP  (vs per-pair Bernoulli)
  * reinforce + capture in one target space  (vs capture-only)

Per source planet s the model emits a distribution over [every planet t != s
as a send-target] + [NOOP], plus a launched-fraction. Geometry (s->t distance)
is injected as an attention-independent logit bias from the token x,y, so the
pointer is spatially grounded without a stored dense pair tensor.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import DP, DG

NEG = -1e4   # fp16-safe mask (-1e9 overflows Half under AMP); still ~0 prob after softmax

# pair-bias head: per-(source,target) features DERIVED from the per-planet tokens
# (no stored dense P*P tensor -> no 288GB blowup at 9M states). Cols are the v1
# base layout (present for every FEAT_V): src contributes its launchable mass,
# tgt its owner-type (capture vs reinforce) / garrison / production / threat.
PAIR_SRC_COLS = [9, 10, 11]                 # src: log-ships, ships, production
PAIR_TGT_COLS = [0, 1, 2, 9, 10, 11, 14, 15, 16]  # tgt: owner3, ships2, prod, inc-enemy, inc-own, urgency


class BCPolicy(nn.Module):
    def __init__(self, d_model=128, layers=3, heads=4, ff=256, dropout=0.1,
                 pair_bias=False):
        super().__init__()
        self.d = d_model
        self.pair_bias = pair_bias
        self.tok = nn.Sequential(nn.Linear(DP, d_model), nn.GELU(),
                                 nn.LayerNorm(d_model))
        self.glob = nn.Sequential(nn.Linear(DG, d_model), nn.GELU(),
                                  nn.LayerNorm(d_model))
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout,
                                         activation="gelu", batch_first=True,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.noop = nn.Linear(d_model, 1)
        if pair_bias:
            # richer pointer bias: Δx,Δy,dist + src/tgt token features -> the
            # pointer sees garrison/threat/owner of each (s,t) pair, not just q.k.
            pf_in = 3 + len(PAIR_SRC_COLS) + len(PAIR_TGT_COLS)
            self.pair = nn.Sequential(nn.Linear(pf_in, 32), nn.GELU(),
                                      nn.Linear(32, 1))
        else:
            self.geo = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        self.frac = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                                  nn.Linear(d_model // 2, 1))
        # value head (used by PPO; absent from BC checkpoints -> loads strict=False)
        self.value_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                                        nn.Linear(d_model // 2, 1))

    def forward(self, tokens, pmask, gvec, return_value=False):
        """tokens[B,P,DP] pmask[B,P] gvec[B,DG] ->
        logits[B,P,P+1]  (per source: P target slots + NOOP at index P)
        frac[B,P]        (sigmoid launched fraction, per source)
        value[B]         (only if return_value=True; tanh win-margin estimate)
        """
        B, P, _ = tokens.shape
        x = self.tok(tokens)                       # [B,P,d]
        g = self.glob(gvec).unsqueeze(1)           # [B,1,d]
        seq = torch.cat([g, x], 1)                 # [B,P+1,d] (CLS=global at 0)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=tokens.device),
                         ~pmask], 1)               # True = pad/ignore
        h = self.enc(seq, src_key_padding_mask=kpm)
        e = h[:, 1:, :]                            # [B,P,d] per-planet contextual

        q = self.q(e)                              # [B,P(src),d]
        k = self.k(e)                              # [B,P(tgt),d]
        attn = torch.einsum("bpd,bqd->bpq", q, k) / math.sqrt(self.d)  # [B,P,P]

        # pointer bias from token x,y (cols 3,4 = x/100, y/100) + optional pair feats
        pos = tokens[:, :, 3:5]                    # [B,P,2]
        d_st = pos.unsqueeze(2) - pos.unsqueeze(1)  # [B,P(src),P(tgt),2]
        dist = d_st.norm(dim=-1, keepdim=True)      # [B,P,P,1]
        if self.pair_bias:
            src_f = tokens[:, :, PAIR_SRC_COLS]                       # [B,P,|src|]
            tgt_f = tokens[:, :, PAIR_TGT_COLS]                       # [B,P,|tgt|]
            src_b = src_f.unsqueeze(2).expand(B, P, P, src_f.shape[-1])  # broadcast over tgt
            tgt_b = tgt_f.unsqueeze(1).expand(B, P, P, tgt_f.shape[-1])  # broadcast over src
            geo = self.pair(torch.cat([d_st, dist, src_b, tgt_b], -1)).squeeze(-1)
        else:
            geo = self.geo(torch.cat([d_st, dist], -1)).squeeze(-1)  # [B,P,P]
        tlogit = attn + geo                         # [B,P(src),P(tgt)]

        # mask invalid targets: padded planets, and self (s==t)
        tmask = pmask.unsqueeze(1).expand(B, P, P)          # valid target slots
        eye = torch.eye(P, dtype=torch.bool, device=tokens.device).unsqueeze(0)
        tlogit = tlogit.masked_fill(~tmask | eye, NEG)

        noop = self.noop(e)                         # [B,P,1]
        logits = torch.cat([tlogit, noop], -1)      # [B,P,P+1]
        frac = torch.sigmoid(self.frac(e)).squeeze(-1)  # [B,P]
        if return_value:
            value = torch.tanh(self.value_head(h[:, 0, :])).squeeze(-1)  # [B]
            return logits, frac, value
        return logits, frac


def policy_loss(logits, frac, tgt, frac_lab, smask, launch_w=3.0):
    """tgt[B,P] int64 (slot, P=NOOP, -100 ignore); frac_lab[B,P] (>=0 launched).
    Per-source CE (launched sources upweighted) + frac MSE on launched."""
    B, P, C = logits.shape
    flat = logits.reshape(B * P, C)
    t = tgt.reshape(B * P).clamp(min=-100)
    valid = smask.reshape(B * P)
    # cross entropy, ignore non-sources
    ce = F.cross_entropy(flat, t.clamp(min=0), reduction="none")
    ce = ce * valid.float()
    launched = (t >= 0) & (t < P)                   # launch (not NOOP, not ignore)
    w = torch.where(launched, torch.full_like(ce, launch_w), torch.ones_like(ce))
    w = w * valid.float()
    tgt_loss = (ce * w).sum() / w.sum().clamp(min=1.0)

    fl = frac_lab.reshape(B * P)
    fpred = frac.reshape(B * P)
    fm = (fl >= 0) & valid
    frac_loss = F.mse_loss(fpred[fm], fl[fm].float()) if fm.any() else logits.new_zeros(())
    return tgt_loss, frac_loss


@torch.no_grad()
def accuracy(logits, tgt, smask):
    """Top-1 target accuracy over launched sources, and NOOP/launch split acc."""
    B, P, C = logits.shape
    pred = logits.argmax(-1).reshape(B * P)
    t = tgt.reshape(B * P)
    valid = smask.reshape(B * P)
    launched = valid & (t >= 0) & (t < P)
    noop = valid & (t == P)
    acc_all = ((pred == t) & valid).float().sum() / valid.float().sum().clamp(min=1)
    acc_launch = ((pred == t) & launched).float().sum() / launched.float().sum().clamp(min=1)
    acc_noop = ((pred == t) & noop).float().sum() / noop.float().sum().clamp(min=1)
    # fire detection: predicted launch vs true launch (ignoring which target)
    pred_launch = (pred >= 0) & (pred < P)
    fire_recall = (pred_launch & launched).float().sum() / launched.float().sum().clamp(min=1)
    return {"acc": acc_all.item(), "acc_launch": acc_launch.item(),
            "acc_noop": acc_noop.item(), "fire_recall": fire_recall.item()}
