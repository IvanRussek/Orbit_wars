"""
model.py — enc2dec NETWORK (S4 + S8 of SPEC.md, FROZEN contract).

Implements PDF Section 4 (encoder-decoder transformer, ~10.5M params, pre-norm,
GELU) and the Section 8 `stop_bias` aggression lever.

ARCHITECTURE (faithful to SPEC.md §5/§6):

  ENCODER  — builds a representation of the situation from planet/fleet tokens
    + global context.
      * each planet slot  -> Linear(N_PLANET_FEATS -> d_model)
      * global vector     -> Linear(N_GLOBAL_FEATS -> d_model), appended as ONE
                             extra "global" token  => encoder sees MAX_P+1 tokens
      * `enc_layers` pre-norm GELU TransformerEncoder blocks (bidirectional
        self-attention; alive_mask gates the planet tokens). Entity attention:
        the encoder attends over the planet/fleet/global token SET.
      * GEOMETRY-IN-MODEL (S3.c): an OPTIONAL additive attention bias computed
        on-the-fly from the canonical token coords already inside the planet
        features (x_norm,y_norm cols 8,9). We do NOT store a dense PxP tensor;
        the bias is recomputed each forward from coords -> pairwise distance +
        a crude ETA, projected per head. Toggle with cfg["geom_bias"].

  DECODER  — builds the move AUTOREGRESSIVELY, one launch at a time
    (SOURCE -> TARGET -> SIZE) until STOP (SPEC §5). Each launch conditions on
    the launches already chosen THIS turn (we feed the chosen launch tokens back
    in as a growing decoder sequence). `dec_layers` pre-norm GELU blocks with
    causal self-attention over the launch sequence + cross-attention to encoder
    memory.
      * SOURCE head : POINTER head. dot(decoder query, per-planet encoder
                      embedding) -> [MAX_P] logits, plus a learned STOP vector
                      appended -> [MAX_P + 1] logits (index MAX_P == STOP).
      * TARGET head : POINTER head conditioned on the chosen source embedding ->
                      [MAX_P] logits.
      * SIZE head   : small MLP Linear(d_model->64)->GELU->Linear(64->1); a
                      scalar log-fraction parameter `u` (sigmoid at inference).
      * PER-ENEMY accounting (S4) is carried in the features (enemy_idx / per-
                      enemy threat cols); the decoder query also fuses a learned
                      per-enemy summary pooled from the encoder memory.

  VALUE head — pooled-token -> sigmoid scalar (used by PPO, S12).

stop_bias (S8) is a forward(...) kwarg (default 0.0) ADDED post-hoc to the
non-STOP source logits (equivalently SUBTRACTED from STOP) at INFERENCE only.
It is NOT a trained parameter.

Two decode modes:
  * greedy_decode(...)   deterministic argmax, proactive=False  (DEPLOY)
  * sample_decode(...)   temperature sampling                   (PPO / data-aug)

A training-style teacher-forced forward (`forward(...)`) consumes the canonical
launch label sequence and returns per-step source/target/size logits for the
S5 cross-entropy + send-fraction loss.

build_model(cfg) factory + exact param-count print. The __main__ builds the net
on RANDOM features, runs greedy decode + a teacher-forced forward, and prints
the param count + output shapes.

Run the self-test:

    python model.py
"""
from __future__ import annotations

import os
import math
import argparse
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# vendored constants ONLY (mirror features.py / SPEC.md §0).  We import the
# feature-module constants so shapes can NEVER drift from the locked contract.
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # kaggle execs without __file__
    HERE = os.getcwd()
import sys
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from features import (  # noqa: E402
    FEAT_VERSION, MAX_P, MAX_FLEETS, N_PLANET_FEATS, N_GLOBAL_FEATS,
    MAX_ENEMIES, SIZE_PARAM,
)

# log-fraction parametrization (SPEC §5 step 3): frac = exp(LOG_FRAC_MIN*(1-u))
LOG_FRAC_MIN = math.log(0.02)             # frac in [~0.02, 1.0], log-uniform
STOP_INDEX = MAX_P                          # source head index MAX_P == STOP
MAX_LAUNCHES_PER_TURN = MAX_P               # safety floor (SPEC §5)
NEG_INF = -1e9                              # additive mask value (pre-softmax)

# token-type ids for the decoder launch sequence (BOS + per-launch summary token)
_TT_BOS = 0
_TT_LAUNCH = 1


# ===========================================================================
# Default cfg — sizes chosen to land at ~10.5M params (SPEC §6, FROZEN).
# ===========================================================================
def default_cfg():
    return {
        "d_model": 256,
        "nhead": 8,
        "enc_layers": 6,
        "dec_layers": 4,
        "ffn_mult": 4,            # FFN hidden = 4 * d_model = 1024
        "dropout": 0.1,
        "geom_bias": True,        # S3.c geometry-in-model attention bias
        # capacity constants (FROZEN — mirror features.py)
        "MAX_P": MAX_P,
        "MAX_FLEETS": MAX_FLEETS,
        "n_planet_feats": N_PLANET_FEATS,
        "n_global_feats": N_GLOBAL_FEATS,
        "max_enemies": MAX_ENEMIES,
        "feat_version": FEAT_VERSION,
        # flags (FROZEN — copied into checkpoint["flags"])
        "per_enemy": True,
        "autoreg": True,
        "decoder": True,
        "num_size_bins": 0,        # 0 == continuous log_fraction head
        "size_param": SIZE_PARAM,  # "log_fraction"
        "stop_bias": 1.5,          # DEPLOY default aggression (S8 knee 1.0-1.5)
        "proactive": False,        # S10: proactivity OFF in submit
        "deterministic": True,     # argmax, no sampling at deploy
        "canon_home_angle": 0.0,
    }


# ===========================================================================
# Geometry-in-model attention bias (S3.c)
# ===========================================================================
class GeomBias(nn.Module):
    """Recompute a pairwise distance/ETA additive attention bias from the
    canonical token coords carried in the planet features (cols 8,9 = x_norm,
    y_norm), projected to a per-head scalar. NO dense PxP tensor is stored: the
    [B, H, T, T] bias is materialized transiently per forward and freed.

    The global token (last token) has no coords -> its bias rows/cols are 0.
    Dead planet slots are gated by the alive padding mask separately.
    """

    def __init__(self, nhead):
        super().__init__()
        self.nhead = nhead
        # 2 geometric channels (distance, crude-eta) -> per-head bias scalar
        self.proj = nn.Linear(2, nhead)

    def forward(self, coords, valid):
        # coords: [B, MAX_P, 2] in normalized board units (~[-1,1])
        # valid : [B, MAX_P]  bool (alive planet token)
        B, P, _ = coords.shape
        # pairwise euclidean distance in board units (x_norm*50)
        xy = coords * 50.0
        d = torch.cdist(xy, xy)                       # [B, P, P]
        # crude ETA proxy: distance / nominal mover speed (~6) -> ticks/50
        eta = d / (6.0 * 50.0)
        feat = torch.stack([d / 100.0, eta], dim=-1)  # [B, P, P, 2]
        bias = self.proj(feat).permute(0, 3, 1, 2)    # [B, H, P, P]
        # zero out bias to/from dead planet tokens (they are masked anyway, but
        # keep the bias finite there)
        m = valid.float()
        gate = (m[:, None, :, None] * m[:, None, None, :])  # [B,1,P,P]
        bias = bias * gate
        # pad one row+col of zeros for the appended global token
        bias = F.pad(bias, (0, 1, 0, 1), value=0.0)   # [B, H, P+1, P+1]
        return bias


# ===========================================================================
# Pre-norm GELU transformer blocks (encoder + decoder)
# ===========================================================================
class MHA(nn.Module):
    """Multi-head attention supporting an additive attention bias and a key
    padding mask. Returns [B, Tq, D]."""

    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        assert d_model % nhead == 0
        self.h = nhead
        self.dk = d_model // nhead
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def _split(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dk).transpose(1, 2)  # [B,H,T,dk]

    def forward(self, q, kv, attn_bias=None, key_padding_mask=None,
                causal=False):
        B, Tq, _ = q.shape
        Q = self._split(self.q(q))
        K = self._split(self.k(kv))
        V = self._split(self.v(kv))
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.dk)
        if attn_bias is not None:
            scores = scores + attn_bias
        if causal:
            Tk = K.shape[2]
            cm = torch.triu(torch.ones(Tq, Tk, device=q.device, dtype=torch.bool),
                            diagonal=1)
            scores = scores.masked_fill(cm[None, None], NEG_INF)
        if key_padding_mask is not None:
            # key_padding_mask: [B, Tk] True == PAD (masked out)
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], NEG_INF)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, V)                            # [B,H,Tq,dk]
        out = out.transpose(1, 2).reshape(B, Tq, self.h * self.dk)
        return self.o(out)


class FFN(nn.Module):
    def __init__(self, d_model, ffn_mult, dropout):
        super().__init__()
        hid = ffn_mult * d_model
        self.fc1 = nn.Linear(d_model, hid)
        self.fc2 = nn.Linear(hid, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class EncoderLayer(nn.Module):
    """Pre-norm self-attention + FFN."""

    def __init__(self, d_model, nhead, ffn_mult, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d_model)
        self.attn = MHA(d_model, nhead, dropout)
        self.n2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, ffn_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_bias, key_padding_mask):
        h = self.n1(x)
        x = x + self.drop(self.attn(h, h, attn_bias=attn_bias,
                                    key_padding_mask=key_padding_mask))
        x = x + self.drop(self.ffn(self.n2(x)))
        return x


class DecoderLayer(nn.Module):
    """Pre-norm causal self-attention + cross-attention to memory + FFN."""

    def __init__(self, d_model, nhead, ffn_mult, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d_model)
        self.self_attn = MHA(d_model, nhead, dropout)
        self.n2 = nn.LayerNorm(d_model)
        self.cross_attn = MHA(d_model, nhead, dropout)
        self.n3 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, ffn_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, mem_key_padding_mask, causal=True):
        h = self.n1(x)
        x = x + self.drop(self.self_attn(h, h, causal=causal))
        h = self.n2(x)
        x = x + self.drop(self.cross_attn(h, memory,
                                          key_padding_mask=mem_key_padding_mask))
        x = x + self.drop(self.ffn(self.n3(x)))
        return x


# ===========================================================================
# enc2dec network
# ===========================================================================
class Enc2Dec(nn.Module):
    """Encoder-decoder transformer (S4/S6). See module docstring for the full
    autoregressive launch protocol."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        d = cfg["d_model"]
        self.d_model = d
        self.nhead = cfg["nhead"]
        self.max_p = cfg["MAX_P"]
        self.max_enemies = cfg["max_enemies"]
        self.geom_bias_on = bool(cfg.get("geom_bias", True))
        drop = cfg.get("dropout", 0.1)

        # --- input projections -------------------------------------------
        self.planet_proj = nn.Linear(cfg["n_planet_feats"], d)
        self.global_proj = nn.Linear(cfg["n_global_feats"], d)
        # learned token-type embeddings (planet vs global) so the encoder can
        # tell the appended global token apart.
        self.type_planet = nn.Parameter(torch.zeros(d))
        self.type_global = nn.Parameter(torch.zeros(d))

        # --- geometry-in-model bias --------------------------------------
        self.geom = GeomBias(self.nhead) if self.geom_bias_on else None

        # --- encoder ------------------------------------------------------
        self.enc_layers = nn.ModuleList([
            EncoderLayer(d, self.nhead, cfg["ffn_mult"], drop)
            for _ in range(cfg["enc_layers"])
        ])
        self.enc_norm = nn.LayerNorm(d)

        # --- decoder ------------------------------------------------------
        # launch-token embedding: a chosen launch (src_emb, tgt_emb, size) is
        # compressed back into a single decoder token so the next launch
        # conditions on it. 2-layer MLP — this is the heart of the
        # "each next launch conditions on the launches already chosen" coupling
        # (SPEC §5), so we give it real capacity.
        self.launch_in = nn.Sequential(
            nn.Linear(2 * d + 1, 2 * d), nn.GELU(), nn.Linear(2 * d, d),
        )
        self.bos = nn.Parameter(torch.zeros(d))     # start-of-turn token
        self.type_emb = nn.Embedding(2, d)          # BOS / launch token types
        self.dec_layers = nn.ModuleList([
            DecoderLayer(d, self.nhead, cfg["ffn_mult"], drop)
            for _ in range(cfg["dec_layers"])
        ])
        self.dec_norm = nn.LayerNorm(d)

        # --- per-enemy summary fused into the decoder query (S4) ----------
        # pool encoder memory into one summary per relative-enemy slot, project
        # back to d and add to the decoder hidden before the heads.
        self.enemy_pool = nn.Linear(d, self.max_enemies * d)
        self.enemy_fuse = nn.Linear((self.max_enemies + 1) * d, d)

        # --- pointer heads ------------------------------------------------
        # SOURCE: project decoder hidden to a query, dot with per-planet memory.
        self.src_q = nn.Linear(d, d)
        self.stop_vec = nn.Parameter(torch.zeros(d))   # learned STOP candidate
        # TARGET: query conditioned on (decoder hidden + chosen source emb).
        self.tgt_q = nn.Linear(2 * d, d)
        # pointer key projection of encoder memory (shared planet key space)
        self.ptr_key = nn.Linear(d, d)

        # --- SIZE head (compact log-fraction; SIZE_PARAM="log_fraction") --
        # SPEC §6: Linear(d->64)->GELU->Linear(64->1). We condition on
        # (dec_h | tgt_emb) so the send-fraction sees the chosen target.
        self.size_mlp = nn.Sequential(
            nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1),
        )

        # --- VALUE head (pooled sigmoid scalar for PPO, S12) --------------
        self.value_head = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(),
            nn.Linear(d, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.stop_vec, std=0.02)
        nn.init.normal_(self.bos, std=0.02)
        nn.init.normal_(self.type_planet, std=0.02)
        nn.init.normal_(self.type_global, std=0.02)

    # -------------------------------------------------------------------
    # ENCODER
    # -------------------------------------------------------------------
    def encode(self, planets, glob, mask_alive):
        """planets [B,MAX_P,Fp] ; glob [B,Fg] ; mask_alive [B,MAX_P] bool.

        Returns:
          memory   [B, MAX_P+1, d]  (planet tokens + global token)
          mem_pad  [B, MAX_P+1]     True == PAD (dead planet); global never pad
          planet_mem [B, MAX_P, d]  view of planet tokens (pointer candidates)
        """
        B = planets.shape[0]
        pt = self.planet_proj(planets) + self.type_planet           # [B,P,d]
        gt = self.global_proj(glob) + self.type_global              # [B,d]
        tokens = torch.cat([pt, gt[:, None, :]], dim=1)             # [B,P+1,d]

        # padding mask: dead planet tokens are PAD; the global token is real.
        global_real = torch.ones(B, 1, dtype=torch.bool, device=planets.device)
        mem_pad = torch.cat([~mask_alive, ~global_real], dim=1)     # [B,P+1]

        attn_bias = None
        if self.geom is not None:
            coords = planets[:, :, 8:10]          # x_norm,y_norm cols (S3 §2)
            attn_bias = self.geom(coords, mask_alive)              # [B,H,P+1,P+1]

        x = tokens
        for layer in self.enc_layers:
            x = layer(x, attn_bias, mem_pad)
        x = self.enc_norm(x)
        memory = x
        planet_mem = memory[:, :self.max_p, :]
        return memory, mem_pad, planet_mem

    def _enemy_summary(self, memory, mem_pad):
        """Pool encoder memory into per-relative-enemy summaries (S4 per-enemy
        accounting). We use a soft attention pool with the enemy_pool projection
        as logits over tokens. Returns [B, max_enemies*d]."""
        B, T, d = memory.shape
        logits = self.enemy_pool(memory)                  # [B,T,Ke*d]
        logits = logits.view(B, T, self.max_enemies, d)
        # mask pad tokens
        pad = mem_pad[:, :, None, None]
        logits = logits.masked_fill(pad, NEG_INF)
        w = torch.softmax(logits, dim=1)                  # over tokens
        summ = (w * memory[:, :, None, :]).sum(dim=1)     # [B,Ke,d]
        return summ.reshape(B, self.max_enemies * d)

    # -------------------------------------------------------------------
    # POINTER HEADS
    # -------------------------------------------------------------------
    def _source_logits(self, dec_h, planet_mem, ptr_keys, mask_src,
                       stop_bias=0.0):
        """dec_h [B,d] -> source logits [B,MAX_P+1] (index MAX_P == STOP).

        stop_bias (S8) is added to the NON-STOP logits at inference (equivalently
        subtracted from STOP) -> higher == more aggressive. NOT a weight."""
        q = self.src_q(dec_h)                              # [B,d]
        planet_logits = torch.einsum("bd,bpd->bp", q, ptr_keys)  # [B,MAX_P]
        stop_logit = (q * self.stop_vec).sum(-1, keepdim=True)   # [B,1]
        # aggression: add stop_bias to all planet (non-STOP) logits
        if stop_bias != 0.0:
            planet_logits = planet_logits + stop_bias
        logits = torch.cat([planet_logits, stop_logit], dim=1)   # [B,MAX_P+1]
        # legality mask (additive -inf on illegal sources; STOP always legal)
        big = torch.full_like(logits, NEG_INF)
        legal = torch.cat([mask_src,
                           torch.ones(mask_src.shape[0], 1, dtype=torch.bool,
                                      device=mask_src.device)], dim=1)
        logits = torch.where(legal, logits, big)
        return logits

    def _target_logits(self, dec_h, src_emb, planet_mem, ptr_keys, mask_tgt):
        """dec_h [B,d], src_emb [B,d] -> target logits [B,MAX_P]."""
        q = self.tgt_q(torch.cat([dec_h, src_emb], dim=-1))      # [B,d]
        logits = torch.einsum("bd,bpd->bp", q, ptr_keys)         # [B,MAX_P]
        big = torch.full_like(logits, NEG_INF)
        logits = torch.where(mask_tgt, logits, big)
        return logits

    def _size_u(self, dec_h, tgt_emb):
        """Continuous log-fraction parameter u in (0,1) after sigmoid.
        Returns the RAW logit (caller applies sigmoid); shape [B]."""
        raw = self.size_mlp(torch.cat([dec_h, tgt_emb], dim=-1)).squeeze(-1)
        return raw                                                # [B]

    def value(self, memory, mem_pad):
        """Pooled-token sigmoid scalar (PPO critic). Returns [B] in (0,1)."""
        m = (~mem_pad).float()[:, :, None]
        pooled = (memory * m).sum(1) / m.sum(1).clamp_min(1.0)
        return torch.sigmoid(self.value_head(pooled).squeeze(-1))

    # -------------------------------------------------------------------
    # DECODER CORE — run dec_layers over a launch-token sequence and return the
    # hidden state at every position (fused with the per-enemy summary).
    # -------------------------------------------------------------------
    def _decode_seq(self, seq_tokens, memory, mem_pad, enemy_summary, causal=True):
        """seq_tokens [B,L,d] -> dec hidden [B,L,d] (post enemy-fusion)."""
        x = seq_tokens
        for layer in self.dec_layers:
            x = layer(x, memory, mem_pad, causal=causal)
        x = self.dec_norm(x)
        B, L, d = x.shape
        es = enemy_summary[:, None, :].expand(B, L, -1)
        x = self.enemy_fuse(torch.cat([x, es], dim=-1))
        return x

    def _launch_token(self, src_emb, tgt_emb, size_u):
        """Compress a chosen launch into a decoder token (fed back in)."""
        t = self.launch_in(torch.cat([src_emb, tgt_emb, size_u[:, None]], dim=-1))
        return t + self.type_emb.weight[_TT_LAUNCH]

    def _bos_token(self, B, device):
        return self.bos[None, :].expand(B, -1) + self.type_emb.weight[_TT_BOS]

    # -------------------------------------------------------------------
    # TRAINING — teacher-forced forward (S5 loss inputs)
    # -------------------------------------------------------------------
    def forward(self, planets, glob, mask_alive, mask_src, mask_tgt,
                tgt_src=None, tgt_tgt=None, tgt_size_u=None, seq_mask=None,
                stop_bias=0.0):
        """Teacher-forced forward over a canonical launch label sequence.

        planets [B,MAX_P,Fp]; glob [B,Fg]; masks [B,MAX_P] bool.
        tgt_src   [B,L] int64  : label source slot per step (STOP_INDEX==MAX_P
                                 for the terminal STOP step).
        tgt_tgt   [B,L] int64  : label target slot per step (ignored on STOP).
        tgt_size_u[B,L] float  : label log-fraction u per step (ignored on STOP).
        seq_mask  [B,L] bool   : True where the step is a real label (for loss).

        Returns dict of per-step head outputs:
          src_logits  [B,L,MAX_P+1]
          tgt_logits  [B,L,MAX_P]
          size_u      [B,L]            (raw size logit; sigmoid -> u)
          value       [B]             (critic; for PPO)

        If tgt_* are None, runs ONE decode step from BOS (handy for shape tests).
        `stop_bias` is normally 0.0 during training (the lever is inference-only,
        S8) but is exposed for completeness.
        """
        B = planets.shape[0]
        device = planets.device
        memory, mem_pad, planet_mem = self.encode(planets, glob, mask_alive)
        ptr_keys = self.ptr_key(planet_mem)                       # [B,MAX_P,d]
        enemy_summary = self._enemy_summary(memory, mem_pad)

        if tgt_src is None:
            # single BOS step (shape probe)
            seq = self._bos_token(B, device)[:, None, :]          # [B,1,d]
            dec_h = self._decode_seq(seq, memory, mem_pad, enemy_summary)[:, -1]
            src_logits = self._source_logits(dec_h, planet_mem, ptr_keys,
                                             mask_src, stop_bias)
            # for shape completeness, target/size from a dummy (no source chosen)
            zero = torch.zeros(B, self.d_model, device=device)
            tgt_logits = self._target_logits(dec_h, zero, planet_mem, ptr_keys,
                                             mask_tgt)
            size_u = self._size_u(dec_h, zero)
            return {
                "src_logits": src_logits[:, None, :],
                "tgt_logits": tgt_logits[:, None, :],
                "size_u": size_u[:, None],
                "value": self.value(memory, mem_pad),
            }

        L = tgt_src.shape[1]
        # Build the teacher-forced launch-token input sequence:
        #   position 0 = BOS; position i (i>=1) = launch token of label step i-1.
        bos = self._bos_token(B, device)[:, None, :]               # [B,1,d]
        prev_tokens = [bos]
        for i in range(L - 1):
            # gather the embeddings of the labelled src/tgt at step i
            src_i = tgt_src[:, i].clamp(0, self.max_p - 1)         # STOP -> 0 (unused)
            tgt_i = tgt_tgt[:, i].clamp(0, self.max_p - 1)
            src_emb = _gather(planet_mem, src_i)                   # [B,d]
            tgt_emb = _gather(planet_mem, tgt_i)
            u_i = tgt_size_u[:, i] if tgt_size_u is not None else torch.zeros(B, device=device)
            tok = self._launch_token(src_emb, tgt_emb, u_i)        # [B,d]
            # zero-out the launch token where the prior step was STOP/pad
            if seq_mask is not None:
                keep = seq_mask[:, i].float()[:, None]
                tok = tok * keep
            prev_tokens.append(tok[:, None, :])
        seq = torch.cat(prev_tokens, dim=1)                        # [B,L,d]

        dec_h = self._decode_seq(seq, memory, mem_pad, enemy_summary)  # [B,L,d]

        # heads per step
        src_logits = []
        tgt_logits = []
        size_u = []
        for i in range(L):
            h = dec_h[:, i]                                        # [B,d]
            sl = self._source_logits(h, planet_mem, ptr_keys, mask_src, stop_bias)
            src_logits.append(sl[:, None, :])
            # target conditions on the LABEL source embedding (teacher forcing)
            src_i = tgt_src[:, i].clamp(0, self.max_p - 1)
            src_emb = _gather(planet_mem, src_i)
            tl = self._target_logits(h, src_emb, planet_mem, ptr_keys, mask_tgt)
            tgt_logits.append(tl[:, None, :])
            tgt_i = tgt_tgt[:, i].clamp(0, self.max_p - 1)
            tgt_emb = _gather(planet_mem, tgt_i)
            size_u.append(self._size_u(h, tgt_emb)[:, None])

        return {
            "src_logits": torch.cat(src_logits, dim=1),           # [B,L,MAX_P+1]
            "tgt_logits": torch.cat(tgt_logits, dim=1),           # [B,L,MAX_P]
            "size_u": torch.cat(size_u, dim=1),                   # [B,L]
            "value": self.value(memory, mem_pad),                 # [B]
        }

    # -------------------------------------------------------------------
    # INFERENCE — autoregressive decode (greedy + sampling)
    # -------------------------------------------------------------------
    @torch.no_grad()
    def _decode(self, planets, glob, mask_alive, mask_src, mask_tgt,
                garrison, stop_bias=0.0, sample=False, temperature=1.0,
                generator=None, max_launches=MAX_LAUNCHES_PER_TURN):
        """Shared autoregressive decode. Returns a list (len B) of launch lists,
        each launch a dict {src_slot,tgt_slot,ships,size_u}. `garrison` [B,MAX_P]
        is the running ship count per source (subtracted as launches commit).

        proactive=False is the only mode: we never invent launches the running
        legality forbids; STOP ends the turn. Deterministic when sample=False.
        """
        B = planets.shape[0]
        device = planets.device
        memory, mem_pad, planet_mem = self.encode(planets, glob, mask_alive)
        ptr_keys = self.ptr_key(planet_mem)
        enemy_summary = self._enemy_summary(memory, mem_pad)

        garr = garrison.clone().float()                            # [B,MAX_P]
        live_src = mask_src.clone()                                # running legal sources
        results = [[] for _ in range(B)]
        active = torch.ones(B, dtype=torch.bool, device=device)

        seq_tokens = self._bos_token(B, device)[:, None, :]        # [B,1,d]

        for _step in range(max_launches):
            if not active.any():
                break
            dec_h = self._decode_seq(seq_tokens, memory, mem_pad,
                                     enemy_summary)[:, -1]          # [B,d]
            # running source legality: own & garrison>=2
            cur_src_mask = live_src & (garr >= 2.0)
            src_logits = self._source_logits(dec_h, planet_mem, ptr_keys,
                                             cur_src_mask, stop_bias)  # [B,MAX_P+1]
            if sample:
                probs = torch.softmax(src_logits / temperature, dim=-1)
                src_choice = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            else:
                src_choice = src_logits.argmax(dim=-1)             # [B]

            is_stop = (src_choice == STOP_INDEX) | (~active)
            active = active & (~is_stop)
            if not active.any():
                break

            src_slot = src_choice.clamp(0, self.max_p - 1)
            src_emb = _gather(planet_mem, src_slot)                # [B,d]
            tgt_logits = self._target_logits(dec_h, src_emb, planet_mem,
                                             ptr_keys, mask_tgt)   # [B,MAX_P]
            if sample:
                tprobs = torch.softmax(tgt_logits / temperature, dim=-1)
                tgt_slot = torch.multinomial(tprobs, 1, generator=generator).squeeze(-1)
            else:
                tgt_slot = tgt_logits.argmax(dim=-1)               # [B]

            tgt_emb = _gather(planet_mem, tgt_slot)
            u_raw = self._size_u(dec_h, tgt_emb)                   # [B]
            u = torch.sigmoid(u_raw)                               # [B] in (0,1)
            # log-fraction map: frac = exp(LOG_FRAC_MIN * (1 - u))
            frac = torch.exp(LOG_FRAC_MIN * (1.0 - u))             # [~0.02,1]

            # commit per active batch element
            for b in range(B):
                if not bool(active[b]):
                    continue
                ss = int(src_slot[b]); ts = int(tgt_slot[b])
                avail = float(garr[b, ss])
                ships = int(round(avail * float(frac[b])))
                ships = max(1, min(ships, int(avail)))
                if avail < 2.0:
                    # ran out -> drop this source for the rest of the turn
                    live_src[b, ss] = False
                    continue
                results[b].append({
                    "src_slot": ss, "tgt_slot": ts,
                    "ships": ships, "size_u": float(u[b]),
                })
                garr[b, ss] = avail - ships
                if garr[b, ss] < 2.0:
                    live_src[b, ss] = False

            # feed the chosen launch back in as the next decoder token
            tok = self._launch_token(src_emb, tgt_emb, u)          # [B,d]
            # zero token for inactive elements (keeps seq aligned)
            tok = tok * active.float()[:, None]
            seq_tokens = torch.cat([seq_tokens, tok[:, None, :]], dim=1)

        return results

    @torch.no_grad()
    def greedy_decode(self, planets, glob, mask_alive, mask_src, mask_tgt,
                      garrison, stop_bias=0.0):
        """DEPLOY decode: deterministic argmax, proactive=False (SPEC §5/§8)."""
        return self._decode(planets, glob, mask_alive, mask_src, mask_tgt,
                            garrison, stop_bias=stop_bias, sample=False)

    @torch.no_grad()
    def sample_decode(self, planets, glob, mask_alive, mask_src, mask_tgt,
                      garrison, stop_bias=0.0, temperature=1.0, generator=None):
        """PPO / data-aug decode: temperature sampling (SPEC §5/S12)."""
        return self._decode(planets, glob, mask_alive, mask_src, mask_tgt,
                            garrison, stop_bias=stop_bias, sample=True,
                            temperature=temperature, generator=generator)


def _gather(planet_mem, slot):
    """Gather per-batch planet embedding at `slot`. planet_mem [B,P,d],
    slot [B] -> [B,d]."""
    B, P, d = planet_mem.shape
    idx = slot.view(B, 1, 1).expand(B, 1, d)
    return planet_mem.gather(1, idx).squeeze(1)


# ===========================================================================
# factory + param count
# ===========================================================================
def build_model(cfg=None, verbose=True):
    """Build the enc2dec net from cfg (defaults to default_cfg()). Prints the
    exact parameter count (target ~10.5M, SPEC §6)."""
    if cfg is None:
        cfg = default_cfg()
    net = Enc2Dec(cfg)
    n_params = sum(p.numel() for p in net.parameters())
    if verbose:
        print(f"[build_model] enc2dec params = {n_params:,} "
              f"(~{n_params/1e6:.2f}M)  target ~10.5M")
        print(f"  d_model={cfg['d_model']} nhead={cfg['nhead']} "
              f"enc_layers={cfg['enc_layers']} dec_layers={cfg['dec_layers']} "
              f"ff={cfg['ffn_mult']*cfg['d_model']} "
              f"MAX_P={cfg['MAX_P']} num_size_bins={cfg['num_size_bins']} "
              f"geom_bias={cfg.get('geom_bias')}")
    return net, n_params


def checkpoint_dict(net, cfg, meta=None):
    """Assemble the FROZEN checkpoint dict (SPEC §6). main.py reads this back."""
    c = net.cfg
    return {
        "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "cfg": {
            "d_model": c["d_model"], "enc_layers": c["enc_layers"],
            "dec_layers": c["dec_layers"], "nhead": c["nhead"],
            "ffn_mult": c["ffn_mult"],
            "MAX_P": c["MAX_P"], "MAX_FLEETS": c["MAX_FLEETS"],
            "n_planet_feats": c["n_planet_feats"],
            "n_global_feats": c["n_global_feats"],
            "feat_version": c["feat_version"],
            "geom_bias": c.get("geom_bias", True),
        },
        "flags": {
            "per_enemy": c["per_enemy"],
            "autoreg": c["autoreg"],
            "decoder": c["decoder"],
            "num_size_bins": c["num_size_bins"],
            "size_param": c["size_param"],
            "stop_bias": c["stop_bias"],
            "proactive": c["proactive"],
            "deterministic": c["deterministic"],
            "max_enemies": c["max_enemies"],
            "canon_home_angle": c["canon_home_angle"],
        },
        "meta": meta or {},
    }


def load_model(ckpt, verbose=False):
    """Rebuild the net from a checkpoint dict and load weights. main.py uses
    this. Hard-errors on feat_version mismatch (S10 trap: never silently make
    zero moves)."""
    cfg_in = ckpt["cfg"]
    flags = ckpt.get("flags", {})
    if cfg_in["feat_version"] != FEAT_VERSION:
        raise RuntimeError(
            f"feat_version mismatch: ckpt={cfg_in['feat_version']} "
            f"code={FEAT_VERSION} (S10 trap — refusing to load)")
    cfg = default_cfg()
    cfg.update({
        "d_model": cfg_in["d_model"], "nhead": cfg_in["nhead"],
        "enc_layers": cfg_in["enc_layers"], "dec_layers": cfg_in["dec_layers"],
        "ffn_mult": cfg_in["ffn_mult"],
        "MAX_P": cfg_in["MAX_P"], "MAX_FLEETS": cfg_in["MAX_FLEETS"],
        "n_planet_feats": cfg_in["n_planet_feats"],
        "n_global_feats": cfg_in["n_global_feats"],
        "feat_version": cfg_in["feat_version"],
        "geom_bias": cfg_in.get("geom_bias", True),
    })
    for k in ("per_enemy", "autoreg", "decoder", "num_size_bins", "size_param",
              "stop_bias", "proactive", "deterministic", "max_enemies",
              "canon_home_angle"):
        if k in flags:
            cfg[k] = flags[k]
    net = Enc2Dec(cfg)
    net.load_state_dict(ckpt["state"])
    net.eval()
    if verbose:
        print(f"[load_model] loaded feat_version={cfg['feat_version']} "
              f"stop_bias={cfg['stop_bias']} per_enemy={cfg['per_enemy']}")
    return net, cfg


# ===========================================================================
# __main__ — build on random features, greedy decode + teacher-forced forward
# ===========================================================================
def _random_batch(B, cfg, seed=0):
    g = torch.Generator().manual_seed(seed)
    mp = cfg["MAX_P"]
    planets = torch.randn(B, mp, cfg["n_planet_feats"], generator=g)
    glob = torch.randn(B, cfg["n_global_feats"], generator=g)
    # random alive count 8..32 per game
    mask_alive = torch.zeros(B, mp, dtype=torch.bool)
    mask_src = torch.zeros(B, mp, dtype=torch.bool)
    mask_tgt = torch.zeros(B, mp, dtype=torch.bool)
    garrison = torch.zeros(B, mp)
    for b in range(B):
        n = int(torch.randint(8, 33, (1,), generator=g).item())
        mask_alive[b, :n] = True
        # ~ half are mine & have ships -> valid source
        src = torch.rand(n, generator=g) < 0.4
        mask_src[b, :n] = src
        mask_tgt[b, :n] = ~src
        garrison[b, :n] = torch.randint(2, 200, (n,), generator=g).float()
        garrison[b, :n] = torch.where(src, garrison[b, :n], torch.zeros(n))
    return planets, glob, mask_alive, mask_src, mask_tgt, garrison


def _random_labels(B, cfg, mask_src, mask_tgt, L=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    mp = cfg["MAX_P"]
    tgt_src = torch.full((B, L), STOP_INDEX, dtype=torch.long)
    tgt_tgt = torch.zeros(B, L, dtype=torch.long)
    tgt_size_u = torch.rand(B, L, generator=g)
    seq_mask = torch.zeros(B, L, dtype=torch.bool)
    for b in range(B):
        src_slots = mask_src[b].nonzero(as_tuple=True)[0]
        tgt_slots = mask_tgt[b].nonzero(as_tuple=True)[0]
        if len(src_slots) == 0 or len(tgt_slots) == 0:
            tgt_src[b, 0] = STOP_INDEX
            seq_mask[b, 0] = True
            continue
        nl = int(torch.randint(0, min(L - 1, len(src_slots)) + 1, (1,), generator=g).item())
        for i in range(nl):
            tgt_src[b, i] = src_slots[i % len(src_slots)]
            tgt_tgt[b, i] = tgt_slots[i % len(tgt_slots)]
            seq_mask[b, i] = True
        tgt_src[b, nl] = STOP_INDEX     # terminal STOP step
        seq_mask[b, nl] = True
    return tgt_src, tgt_tgt, tgt_size_u, seq_mask


def main():
    ap = argparse.ArgumentParser(description="enc2dec model.py self-test")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_geom", action="store_true",
                    help="disable the geometry-in-model attention bias")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = default_cfg()
    if args.no_geom:
        cfg["geom_bias"] = False
    net, n_params = build_model(cfg)
    net.eval()

    B = args.batch
    planets, glob, ma, ms, mt, garr = _random_batch(B, cfg, seed=args.seed)

    print("\n--- ENCODE shapes ---")
    memory, mem_pad, planet_mem = net.encode(planets, glob, ma)
    print(f"  memory      : {tuple(memory.shape)}   (expect [{B},{cfg['MAX_P']+1},{cfg['d_model']}])")
    print(f"  planet_mem  : {tuple(planet_mem.shape)} (expect [{B},{cfg['MAX_P']},{cfg['d_model']}])")
    print(f"  value       : {tuple(net.value(memory, mem_pad).shape)} (expect [{B}])")

    print("\n--- GREEDY decode (deterministic, proactive=False) ---")
    for sb in (0.0, 1.0, 1.5):
        res = net.greedy_decode(planets, glob, ma, ms, mt, garr, stop_bias=sb)
        nlaunch = [len(r) for r in res]
        print(f"  stop_bias={sb:>3}: launches/game={nlaunch}  "
              f"(higher stop_bias -> more launches, S8 knee)")
        if sb == 1.5 and res[0]:
            print(f"    example launch[0]: {res[0][0]}")

    print("\n--- SAMPLE decode (PPO/data-aug) ---")
    gen = torch.Generator().manual_seed(args.seed)
    res = net.sample_decode(planets, glob, ma, ms, mt, garr, stop_bias=1.5,
                            temperature=1.0, generator=gen)
    print(f"  launches/game={[len(r) for r in res]}")

    print("\n--- TEACHER-FORCED forward (S5 loss inputs) ---")
    tsrc, ttgt, tu, smask = _random_labels(B, cfg, ms, mt, L=args.seq_len,
                                           seed=args.seed + 1)
    out = net(planets, glob, ma, ms, mt, tgt_src=tsrc, tgt_tgt=ttgt,
              tgt_size_u=tu, seq_mask=smask, stop_bias=0.0)
    print(f"  src_logits : {tuple(out['src_logits'].shape)} "
          f"(expect [{B},{args.seq_len},{cfg['MAX_P']+1}])")
    print(f"  tgt_logits : {tuple(out['tgt_logits'].shape)} "
          f"(expect [{B},{args.seq_len},{cfg['MAX_P']}])")
    print(f"  size_u     : {tuple(out['size_u'].shape)} "
          f"(expect [{B},{args.seq_len}])")
    print(f"  value      : {tuple(out['value'].shape)} (expect [{B}])")

    # checkpoint round-trip (schema + load) — S10 trap guard
    print("\n--- CHECKPOINT round-trip ---")
    ck = checkpoint_dict(net, cfg, meta={"epoch": 16, "selected_by": "matches"})
    net2, cfg2 = load_model(ck, verbose=True)
    n2 = sum(p.numel() for p in net2.parameters())
    assert n2 == n_params, (n2, n_params)
    print(f"  reload OK, params match = {n2:,}")
    print(f"  flags = {ck['flags']}")

    print("\n=== SELF-TEST PASS ===")


if __name__ == "__main__":
    main()
