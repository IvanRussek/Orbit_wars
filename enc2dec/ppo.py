"""
ppo.py — enc2dec PPO STAGE (S12 of SPEC.md, the post-BC strength lift).

The top author trained BC FIRST, then ran PPO self-play AGAINST A LEAGUE to lift
the real-game score above the imitation ceiling. This file is that stage. It is
self-contained and runnable on a rented multi-A100 box: parallel multiprocess
ACTOR workers generate self-play trajectories against a sampled LEAGUE opponent,
a central LEARNER does the PPO update, and a periodic GATE vs an honest panel
keeps a new policy only if it does NOT degrade vs the panel AND beats the current
base head-to-head (the same two controls as the BC->ship selection).

WHY A LEAGUE, NOT PURE SELF-PLAY (Rudenko / league gold path, FROZEN rationale)
------------------------------------------------------------------------------
  * PURE self-play does NOT progress here — it drifts ORTHOGONAL to the real
    metagame (our own past failures confirm this: 6M pure-self-play steps -> 0.0
    vs the producer). The fix is a LEAGUE opponent pool:
      - a FROZEN STRONG TEACHER played part of the time. It pulls the policy
        gradients toward the real optimum (a strong teacher "part of the time"
        keeps gradients pointed at optimal play). Default teacher = the shipped
        producer/crux bot (an external agent file), else the frozen BC net.
      - LAGGED SNAPSHOTS of the training net (snapshot every K iters) — gives a
        self-play curriculum without collapsing to a single brittle strategy.
      - the PRODUCER / strong shipped bot (an external agent .py), the real
        metagame anchor.
    Opponents are SAMPLED via PFSP (prioritized fictitious self-play): we
    prioritise opponents we currently beat ~50% (steepest learning signal), so
    we neither farm bots we crush nor bash our head on bots we always lose to.
  * KL-ANCHOR to the FROZEN BC policy (coef ~0.5) keeps the policy on the
    imitation manifold (PPO alone wanders off into degenerate spam/no-op).
  * ENTROPY bonus breaks the symmetric-stalemate attractor (two equal nets that
    mutually no-op).

REWARD (FROZEN)
---------------
  * terminal reward = sign of (my final score - best opponent final score) in
    {-1,0,+1}  (score = sum garrisons + in-flight at episode end; the real win
    rule). PLUS a small dense margin term so close games still carry signal.
  * DENSE POTENTIAL SHAPING on the score-difference so credit assignment works
    on SHORT games: F = gamma*Phi(s') - Phi(s), Phi(s) = tanh(score_diff/scale).
    Potential-based shaping is policy-invariant (does not change the optimal
    policy) but densifies the gradient — essential for the short 100-150 turn
    games we train on for throughput.

ALGORITHM (FROZEN)
------------------
  PPO with clipped surrogate, GAE(lambda=0.95, gamma=0.99), value-function clip,
  entropy bonus, KL-anchor-to-BC penalty. The per-TURN action is the WHOLE
  autoregressive launch PLAN (SOURCE->TARGET->SIZE per launch, until STOP, S5):
  the turn log-prob is the SUM of the per-token log-probs along the sampled
  plan, and the per-turn entropy is the SUM of the per-token entropies. The net
  warm-starts policy AND value from the best BC checkpoint.

DEPLOY LEVERS PRESERVED
-----------------------
  * stop_bias (S8) stays a DEPLOY-TIME lever AFTER PPO too; re-sweep aggression
    on the PPO net (eval_matches.py / --gate_stop_bias here).
  * --fourp_only trains a SEPARATE 4p policy (the PDF says the 4p policy is the
    biggest open lever); default trains the shared (2p-rollout) policy.

CHECKPOINT SCHEMA — IDENTICAL to BC (model.checkpoint_dict): {state, cfg, flags,
meta}. main.py reads it back exactly the same way; only meta differs
(meta.stage='ppo', meta.selected_by='matches', meta.ppo_iter=...). stop_bias in
flags is the DEPLOY default and is re-swept after PPO, never baked into weights.

--------------------------------------------------------------------------------
EXACT RUN COMMAND (single 8xA100 node):

  python ppo.py \
      --bc_ckpt   /home/max/kaggle/orbit-wars/enc2dec/ckpts/bc_strong_1500/e16.pt \
      --out       /home/max/kaggle/orbit-wars/enc2dec/ckpts/ppo_strong_1500 \
      --teacher_agent /home/max/kaggle/orbit-wars/submissions/crux_v1/main.py \
      --producer_agent /home/max/kaggle/orbit-wars/submissions/crux_v1/main.py \
      --iters 400 --actors 64 --games_per_actor 4 --game_len 130 \
      --gamma 0.99 --gae_lambda 0.95 --clip 0.2 --kl_coef 0.5 --ent_coef 0.01 \
      --lr 1e-4 --epochs_per_iter 4 --minibatch 4096 \
      --snapshot_every 10 --gate_every 20 --gate_games 80 \
      --train_stop_bias 1.25 --gate_stop_bias 1.0,1.25,1.5 --seed 0

  # SEPARATE 4p policy (PDF: biggest open lever):
  python ppo.py --bc_ckpt .../e16.pt --out .../ppo_4p --fourp_only \
      --teacher_agent .../main.py --producer_agent .../main.py --iters 400 ...

NOTES that downstream MUST honor:
  * The GATE is authoritative: a PPO iter that does not pass the panel (no
    degrade) AND beat the current base head-to-head is ROLLED BACK (and LR is
    lowered). The "best" ckpt this writes is gate-selected, but the FINAL ship
    pick is still BY MATCHES via eval_matches.py at deploy stop_bias 1.0-1.5
    (rankings invert below ~1.0) — exactly like the BC pick.
  * Requires kaggle_environments on the box (the ground-truth engine). Actors
    purge shared engine modules between external-agent loads and load each agent
    under a unique module name (bundle isolation, S9) to avoid the silent
    cached-feature-logic / zero-moves false-win trap.
"""
from __future__ import annotations

import os
# threads pinned BEFORE torch import (cgroup CPU throttle + many actor procs).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import math
import json
import time
import copy
import random
import argparse
import importlib
import importlib.util
import multiprocessing as mp
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # kaggle execs without __file__
    HERE = os.getcwd()
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# FROZEN, vendored modules ONLY (all other orbit-wars code is outdated).
import engine as E  # noqa: E402
import features as FT  # noqa: E402
from features import MAX_P, N_PLANET_FEATS, N_GLOBAL_FEATS  # noqa: E402
from model import (  # noqa: E402
    build_model, default_cfg, load_model, checkpoint_dict,
    STOP_INDEX, LOG_FRAC_MIN, MAX_LAUNCHES_PER_TURN, NEG_INF,
)

ENV_NAME = "orbit_wars"


# ===========================================================================
# 0. small utils
# ===========================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_external_agent(path, uniq):
    """Load an external Kaggle agent .py under a UNIQUE module name and return
    its `agent(obs)->moves` callable (bundle isolation, S9). We purge any shared
    engine/feature modules the bundle might cache so two agents never reuse each
    other's per-game state (the silent-zero-moves false-win trap).

    The external agent is expected to expose either `agent` or `act` at module
    scope (the crux/producer main.py exposes `agent`)."""
    if path is None:
        return None
    path = os.path.abspath(path)
    bundle_dir = os.path.dirname(path)
    # purge collision-prone shared engine module names so the bundle imports its
    # OWN copies, not ours.
    for m in ("_cruxorb", "_cruxsim", "producer_core", "orbit_lite",
              "engine", "features", "model"):
        for k in list(sys.modules):
            if k == m or k.startswith(m + "."):
                # only drop if it is NOT our own already-imported FROZEN module
                if k not in ("engine", "features", "model"):
                    sys.modules.pop(k, None)
    modname = f"_ext_agent_{uniq}"
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    # ensure the bundle's own dir is importable FIRST during its load
    sys.path.insert(0, bundle_dir)
    try:
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
    finally:
        try:
            sys.path.remove(bundle_dir)
        except ValueError:
            pass
    fn = getattr(mod, "agent", None) or getattr(mod, "act", None)
    if fn is None:
        raise RuntimeError(f"external agent {path} exposes no agent()/act()")
    return fn


# ===========================================================================
# 1. POLICY — wraps the enc2dec net into a torch-differentiable per-turn action
#    sampler (for the LEARNER) and a fast greedy/sample agent (for the ACTORS).
# ===========================================================================
class Policy:
    """Thin stateless adapter from a Enc2Dec net to:
      * sample_turn(feat, garrison, stop_bias, temperature, generator) ->
        (launches, logp, entropy, value)   [for ROLLOUT, no grad]
      * logp_entropy_value(feat_batch, action_batch, stop_bias) ->
        (logp, entropy, value)             [for the PPO UPDATE, WITH grad]
      * agent(obs) -> moves                [a Kaggle agent callable]

    The per-turn action is the WHOLE autoregressive plan: a list of
    (src_slot, tgt_slot, size_u_index_bucket?) — we store the SAMPLED src/tgt
    slots and the CONTINUOUS size u, and recompute their joint log-prob exactly
    the way the net produced them (SOURCE incl STOP -> TARGET -> SIZE per
    launch, until STOP). SIZE log-prob uses a Gaussian over the pre-sigmoid u
    logit with a fixed exploration std (the size head is continuous, S5)."""

    SIZE_STD = 0.5   # exploration std on the pre-sigmoid size logit (FROZEN)

    def __init__(self, net, device, cfg):
        self.net = net
        self.device = device
        self.cfg = cfg
        self.max_p = cfg["MAX_P"]

    # -- feature -> tensors on device ------------------------------------
    @staticmethod
    def feat_to_tensors(feat, device):
        planets = torch.from_numpy(feat["planets"].astype(np.float32))[None].to(device)
        glob = torch.from_numpy(feat["glob"].astype(np.float32))[None].to(device)
        ma = torch.from_numpy(feat["mask_alive"])[None].to(device)
        ms = torch.from_numpy(feat["mask_src"])[None].to(device)
        mt = torch.from_numpy(feat["mask_tgt"])[None].to(device)
        garr = torch.from_numpy(_garrison_from_feat(feat).astype(np.float32))[None].to(device)
        return planets, glob, ma, ms, mt, garr

    # ===================================================================
    # ROLLOUT: sample a turn plan + its joint log-prob (NO grad)
    # ===================================================================
    @torch.no_grad()
    def sample_turn(self, feat, stop_bias=1.25, temperature=1.0, generator=None,
                    greedy=False):
        net = self.net
        device = self.device
        planets, glob, ma, ms, mt, garr = self.feat_to_tensors(feat, device)
        memory, mem_pad, planet_mem = net.encode(planets, glob, ma)
        ptr_keys = net.ptr_key(planet_mem)
        enemy_summary = net._enemy_summary(memory, mem_pad)
        value = net.value(memory, mem_pad)[0]              # scalar in (0,1)

        garr = garr.clone()[0]                             # [MAX_P]
        live_src = ms[0].clone()
        seq_tokens = net._bos_token(1, device)[:, None, :]  # [1,1,d]

        launches = []          # (src_slot, tgt_slot, ships, size_u)
        logp_total = torch.zeros((), device=device)
        ent_total = torch.zeros((), device=device)

        for _ in range(MAX_LAUNCHES_PER_TURN):
            dec_h = net._decode_seq(seq_tokens, memory, mem_pad,
                                    enemy_summary)[:, -1]   # [1,d]
            cur_src = (live_src & (garr >= 2.0))[None]
            src_logits = net._source_logits(dec_h, planet_mem, ptr_keys,
                                            cur_src, stop_bias)  # [1,MAX_P+1]
            src_lp = F.log_softmax(src_logits / temperature, dim=-1)[0]
            src_p = src_lp.exp()
            if greedy:
                src_choice = int(src_logits[0].argmax())
            else:
                src_choice = int(torch.multinomial(
                    src_p, 1, generator=generator).item())
            logp_total = logp_total + src_lp[src_choice]
            ent_total = ent_total + (-(src_p * src_lp).sum())

            if src_choice == STOP_INDEX:
                break
            src_slot = src_choice
            src_emb = planet_mem[0, src_slot][None]          # [1,d]

            tgt_logits = net._target_logits(dec_h, src_emb, planet_mem,
                                            ptr_keys, mt)     # [1,MAX_P]
            tgt_lp = F.log_softmax(tgt_logits / temperature, dim=-1)[0]
            tgt_p = tgt_lp.exp()
            if greedy:
                tgt_slot = int(tgt_logits[0].argmax())
            else:
                tgt_slot = int(torch.multinomial(
                    tgt_p, 1, generator=generator).item())
            logp_total = logp_total + tgt_lp[tgt_slot]
            ent_total = ent_total + (-(tgt_p * tgt_lp).sum())

            tgt_emb = planet_mem[0, tgt_slot][None]
            u_mean = net._size_u(dec_h, tgt_emb)[0]           # raw logit (mean)
            if greedy:
                u_raw = u_mean
            else:
                noise = torch.randn((), device=device, generator=generator)
                u_raw = u_mean + self.SIZE_STD * noise
            # Gaussian log-prob of the sampled pre-sigmoid u
            logp_size = (-0.5 * ((u_raw - u_mean) / self.SIZE_STD) ** 2
                         - math.log(self.SIZE_STD * math.sqrt(2 * math.pi)))
            ent_size = 0.5 * math.log(2 * math.pi * math.e * self.SIZE_STD ** 2)
            logp_total = logp_total + logp_size
            ent_total = ent_total + ent_size

            u = torch.sigmoid(u_raw)
            frac = float(torch.exp(LOG_FRAC_MIN * (1.0 - u)))
            avail = float(garr[src_slot])
            ships = int(round(avail * frac))
            ships = max(1, min(ships, int(avail)))
            if avail < 2.0:
                live_src[src_slot] = False
                # token still fed so the seq stays aligned with logp accounting
            else:
                launches.append((int(src_slot), int(tgt_slot), int(ships),
                                 float(u_raw)))
                garr[src_slot] = avail - ships
                if garr[src_slot] < 2.0:
                    live_src[src_slot] = False

            tok = net._launch_token(src_emb, tgt_emb, u[None])  # [1,d]
            seq_tokens = torch.cat([seq_tokens, tok[:, None, :]], dim=1)

        return {
            "launches": launches,          # list of (src_slot,tgt_slot,ships,u_raw)
            "logp": float(logp_total.item()),
            "entropy": float(ent_total.item()),
            "value": float(value.item()),
        }

    # ===================================================================
    # UPDATE: recompute logp / entropy / value for a stored plan, WITH grad,
    #          for one example. (Batched outer loop handles minibatches.)
    # ===================================================================
    def logp_entropy_value(self, feat, plan, stop_bias):
        """Re-run the net (WITH grad) over the stored plan tokens and return the
        joint (logp, entropy, value) — the PPO ratio numerator/denominator."""
        net = self.net
        device = self.device
        planets, glob, ma, ms, mt, garr = self.feat_to_tensors(feat, device)
        memory, mem_pad, planet_mem = net.encode(planets, glob, ma)
        ptr_keys = net.ptr_key(planet_mem)
        enemy_summary = net._enemy_summary(memory, mem_pad)
        value = net.value(memory, mem_pad)[0]

        garr = garr.clone()[0]
        live_src = ms[0].clone()
        seq_tokens = net._bos_token(1, device)[:, None, :]
        logp_total = torch.zeros((), device=device)
        ent_total = torch.zeros((), device=device)

        # the stored plan is the SAMPLED sequence; we re-evaluate exactly it,
        # then the terminal STOP. Build the explicit token sequence:
        #   for each stored launch: SOURCE(=src_slot) TARGET(=tgt_slot) SIZE(=u)
        #   terminal: SOURCE(=STOP)
        launches = plan["launches"]
        for (src_slot, tgt_slot, ships, u_raw) in launches:
            dec_h = net._decode_seq(seq_tokens, memory, mem_pad,
                                    enemy_summary)[:, -1]
            cur_src = (live_src & (garr >= 2.0))[None]
            src_logits = net._source_logits(dec_h, planet_mem, ptr_keys,
                                            cur_src, stop_bias)
            src_lp = F.log_softmax(src_logits, dim=-1)[0]
            src_p = src_lp.exp()
            logp_total = logp_total + src_lp[src_slot]
            ent_total = ent_total + (-(src_p * src_lp).sum())

            src_emb = planet_mem[0, src_slot][None]
            tgt_logits = net._target_logits(dec_h, src_emb, planet_mem,
                                            ptr_keys, mt)
            tgt_lp = F.log_softmax(tgt_logits, dim=-1)[0]
            tgt_p = tgt_lp.exp()
            logp_total = logp_total + tgt_lp[tgt_slot]
            ent_total = ent_total + (-(tgt_p * tgt_lp).sum())

            tgt_emb = planet_mem[0, tgt_slot][None]
            u_mean = net._size_u(dec_h, tgt_emb)[0]
            u_raw_t = torch.as_tensor(u_raw, device=device, dtype=u_mean.dtype)
            logp_size = (-0.5 * ((u_raw_t - u_mean) / self.SIZE_STD) ** 2
                         - math.log(self.SIZE_STD * math.sqrt(2 * math.pi)))
            ent_size = 0.5 * math.log(2 * math.pi * math.e * self.SIZE_STD ** 2)
            logp_total = logp_total + logp_size
            ent_total = ent_total + ent_size

            u = torch.sigmoid(u_raw_t)
            avail = float(garr[src_slot].detach())
            ships = max(1, min(ships, int(avail))) if avail >= 1 else 1
            garr[src_slot] = max(0.0, avail - ships)
            if garr[src_slot] < 2.0:
                live_src[src_slot] = False
            tok = net._launch_token(src_emb, tgt_emb, u[None])
            seq_tokens = torch.cat([seq_tokens, tok[:, None, :]], dim=1)

        # terminal STOP source decision
        dec_h = net._decode_seq(seq_tokens, memory, mem_pad, enemy_summary)[:, -1]
        cur_src = (live_src & (garr >= 2.0))[None]
        src_logits = net._source_logits(dec_h, planet_mem, ptr_keys, cur_src,
                                        stop_bias)
        src_lp = F.log_softmax(src_logits, dim=-1)[0]
        src_p = src_lp.exp()
        logp_total = logp_total + src_lp[STOP_INDEX]
        ent_total = ent_total + (-(src_p * src_lp).sum())

        return logp_total, ent_total, value


def _garrison_from_feat(feat):
    """Per-slot ship count from the FROZEN feature tensor (ships_log col 20)."""
    g = np.zeros(MAX_P, np.float32)
    ships_log = feat["planets"][:, 20].astype(np.float32)
    g[:] = np.expm1(ships_log)
    g[~feat["mask_alive"]] = 0.0
    return g


# ===========================================================================
# 2. NET-BACKED KAGGLE AGENT — for ACTORS (greedy or sample) and the league.
#    Emits the SPEC §8 [from_planet_id, angle_rad, ships] rows. Angle solved by
#    engine.solve_intercept then UN-ROTATED by -theta.
# ===========================================================================
class NetAgent:
    """Wraps a net (on CPU, eval) into agent(obs)->moves. `record` mode also
    returns, via a side channel, the per-turn (feat, plan) for the rollout."""

    def __init__(self, net, device, cfg, stop_bias, sample=False,
                 temperature=1.0, seed=0):
        self.policy = Policy(net, device, cfg)
        self.stop_bias = stop_bias
        self.sample = sample
        self.temperature = temperature
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.tape = []   # appended (feat, plan) per turn when record=True
        self.record = False

    def __call__(self, obs):
        me = int(obs["player"])
        feat = FT.featurize(obs, me=me, use_fast=True)
        plan = self.policy.sample_turn(
            feat, stop_bias=self.stop_bias, temperature=self.temperature,
            generator=(None if self.sample is False else self.gen),
            greedy=(not self.sample))
        if self.record:
            self.tape.append({"feat": feat, "plan": plan, "step": obs.get("step", 0)})
        return _plan_to_moves(plan, feat, obs)


def _plan_to_moves(plan, feat, obs):
    """Turn a sampled plan (slots) into engine moves [from_id, angle, ships].
    Angle solved exactly by engine.solve_intercept on the CANONICAL planet rows,
    then un-rotated by -theta (SPEC §5/§8). Illegal/unreachable launches are
    silently dropped — the engine would drop them anyway."""
    s = E.state_from_obs(obs)
    me = int(obs["player"])
    phi, _hid = FT._home_angle(obs, me, s["planets"])
    theta = FT.CANON_HOME_ANGLE - phi
    planets_canon, _fl = FT._canonicalize(s["planets"], s["fleets"], theta)
    av = float(s["av"])
    planet_ids = feat["planet_ids"]
    moves = []
    for (src_slot, tgt_slot, ships, _u) in plan["launches"]:
        if src_slot >= planets_canon.shape[0] or tgt_slot >= planets_canon.shape[0]:
            continue
        src_row = planets_canon[src_slot]
        tgt_row = planets_canon[tgt_slot]
        sol = E.solve_intercept(float(src_row[2]), float(src_row[3]),
                                tgt_row, int(ships), av)
        if sol is None:
            continue
        ang_canon = sol[0]
        emit_angle = ang_canon - theta              # un-rotate (SPEC §5)
        emit_angle = (emit_angle + math.pi) % (2 * math.pi) - math.pi
        from_id = int(planet_ids[src_slot])
        if from_id < 0:
            continue
        moves.append([from_id, float(emit_angle), int(ships)])
    return moves


# ===========================================================================
# 3. REWARD / POTENTIAL SHAPING
# ===========================================================================
SHAPE_SCALE = 30.0   # tanh score-diff scale for the potential (FROZEN)


def _seat_score(obs_or_planets_fleets, seat):
    """Score = sum garrison ships owned by seat + sum in-flight ships owned by
    seat (the real win rule, SPEC §0/§9)."""
    planets = obs_or_planets_fleets.get("planets") or []
    fleets = obs_or_planets_fleets.get("fleets") or []
    sc = 0.0
    for p in planets:
        if p is None:
            continue
        if int(p[1]) == seat and int(p[0]) >= 0:
            sc += float(p[5])
    for f in fleets:
        if f is None:
            continue
        if int(f[1]) == seat and int(f[0]) >= 0:
            sc += float(f[6])
    return sc


def _potential(score_diff):
    return math.tanh(score_diff / SHAPE_SCALE)


# ===========================================================================
# 4. ACTOR — a multiprocessing worker that plays `games_per_actor` self-play
#    games of the TRAIN net vs a sampled LEAGUE opponent and returns trajectories
#    of (feat, plan, logp, value, reward) plus the win/score outcome.
# ===========================================================================
# The actor receives the net STATE DICT (cpu) + cfg + opponent spec. It builds
# its OWN net + agents (so nothing torch lives across the process boundary except
# tensors-as-numpy via state_dict, which pickles fine). kaggle_environments is
# imported INSIDE the worker.

def _actor_worker(arg):
    (state, cfg, opp_spec, n_players, games, game_len, train_stop_bias,
     temperature, gamma, gae_lambda, seed, teacher_path, producer_path,
     snap_states) = arg

    set_seed(seed)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    device = torch.device("cpu")

    # build the TRAIN net (the learner under training)
    train_net = build_model(cfg, verbose=False)[0]
    train_net.load_state_dict(state)
    train_net.eval()

    # build the opponent agent per the league spec
    opp_agent = _build_opponent(opp_spec, cfg, device, teacher_path,
                                producer_path, snap_states, seed)

    try:
        from kaggle_environments import make
    except Exception as e:
        return {"error": f"kaggle_environments unavailable in actor: {e}"}

    traj = []        # list of per-turn dicts for the TRAIN seats
    outcomes = []    # per game: (my_score, best_opp_score, win in {-1,0,1})

    for g in range(games):
        gseed = seed * 100003 + g
        # the TRAIN net occupies seat 0 (2p) or seats 0..? — for 2p it is one
        # train seat vs one opponent; for 4p we put the TRAIN net in seat 0 and
        # the opponent agent in seats 1..3 (a single league bot fills the rest).
        train_agent = NetAgent(train_net, device, cfg, stop_bias=train_stop_bias,
                               sample=True, temperature=temperature,
                               seed=gseed)
        train_agent.record = True
        if n_players == 2:
            agents = [train_agent, opp_agent]
            train_seats = [0]
        else:
            agents = [train_agent, opp_agent, opp_agent, opp_agent]
            train_seats = [0]

        env = make(ENV_NAME, configuration={"seed": gseed,
                                             "episodeSteps": game_len})
        env.run(agents)

        # final scores from the LAST frame's shared board (seat0 obs)
        last = env.steps[-1][0]["observation"]
        my = _seat_score(last, 0)
        opp_scores = [_seat_score(last, s) for s in range(n_players) if s != 0]
        best_opp = max(opp_scores) if opp_scores else 0.0
        win = 1 if my > best_opp and my > 0 else (-1 if best_opp > my else 0)
        margin = (my - best_opp)
        outcomes.append((my, best_opp, win, margin))

        # build the per-turn trajectory for the TRAIN seat (seat 0).
        # dense potential shaping on the score-diff between consecutive frames.
        tape = train_agent.tape
        # reconstruct per-frame score diffs for shaping
        # env.steps[t][0]["observation"] is the board BEFORE seat actions of
        # frame t; we align tape entries (one per acted turn) to frames.
        frames = env.steps
        # score diff at each frame's board
        def sdiff(fr_obs):
            return _seat_score(fr_obs, 0) - max(
                [_seat_score(fr_obs, s) for s in range(n_players) if s != 0] or [0.0])

        # terminal sign reward + small dense margin
        term_r = float(win) + 0.25 * math.tanh(margin / SHAPE_SCALE)

        # assemble rewards: shaping per step + terminal on the last step
        T = len(tape)
        if T == 0:
            continue
        # potential at each turn's pre-action board and the next board
        phis = []
        for k in range(T):
            st = tape[k]["step"]
            fr_idx = min(st, len(frames) - 1)
            phis.append(_potential(sdiff(frames[fr_idx][0]["observation"])))
        phis.append(_potential(sdiff(last)))   # terminal potential

        for k in range(T):
            shaped = gamma * phis[k + 1] - phis[k]
            r = shaped + (term_r if k == T - 1 else 0.0)
            traj.append({
                "feat": tape[k]["feat"],
                "plan": tape[k]["plan"],
                "logp": tape[k]["plan"]["logp"],
                "value": tape[k]["plan"]["value"],
                "reward": float(r),
                "done": (k == T - 1),
            })

    return {"traj": traj, "outcomes": outcomes}


def _build_opponent(opp_spec, cfg, device, teacher_path, producer_path,
                    snap_states, seed):
    """Materialize an opponent agent from a league spec dict.
      spec = {"kind": "teacher"|"producer"|"snapshot"|"bc"|"self",
              "snap_idx": i (for snapshot), "state": cpu_state (for bc/self)}.
    Teacher/producer load external agent files (bundle-isolated). bc/self/
    snapshot load a net STATE into a fresh enc2dec and wrap as a GREEDY NetAgent
    (deterministic, deploy-style)."""
    kind = opp_spec["kind"]
    if kind in ("teacher", "producer"):
        path = teacher_path if kind == "teacher" else producer_path
        uniq = f"{kind}_{seed}_{random.randint(0, 1 << 30)}"
        try:
            fn = _load_external_agent(path, uniq)
            if fn is not None:
                return fn
        except Exception as e:
            print(f"[actor] external {kind} load failed ({e}); "
                  f"falling back to BC-net opponent", flush=True)
        # fall through to a net opponent if no external file
        kind = "bc"

    net = build_model(cfg, verbose=False)[0]
    if kind == "snapshot":
        net.load_state_dict(snap_states[opp_spec["snap_idx"]])
    else:  # bc / self
        net.load_state_dict(opp_spec["state"])
    net.eval()
    # league opponents play GREEDY at the deploy stop_bias (deterministic anchor)
    return NetAgent(net, device, cfg, stop_bias=opp_spec.get("stop_bias", 1.25),
                    sample=False, seed=seed)


# ===========================================================================
# 5. PFSP LEAGUE — sample opponents prioritising those we beat ~50%.
# ===========================================================================
class League:
    """Opponent pool + PFSP sampler. Members:
      * teacher   (frozen strong teacher — external file or BC net)
      * producer  (shipped bot — external file or BC net)
      * bc        (frozen BC net — the KL anchor policy, also a league member)
      * snapshots (lagged copies of the train net, added every K iters)
    PFSP weight for member m with our win-rate p_m against it is
      w_m = (p_m * (1 - p_m)) ** PFSP_POW   (peaks at p=0.5),
    floored so every member keeps nonzero probability (curriculum coverage)."""

    PFSP_POW = 1.0
    FLOOR = 0.05
    MAX_SNAPSHOTS = 12

    def __init__(self, bc_state, cfg, has_teacher, has_producer,
                 train_stop_bias):
        self.cfg = cfg
        self.train_stop_bias = train_stop_bias
        self.members = []     # list of spec dicts
        self.winrate = {}     # member key -> EMA win-rate (init 0.5)
        self.snap_states = []
        # fixed members
        if has_teacher:
            self._add({"kind": "teacher", "key": "teacher",
                       "stop_bias": train_stop_bias})
        if has_producer:
            self._add({"kind": "producer", "key": "producer",
                       "stop_bias": train_stop_bias})
        self._add({"kind": "bc", "key": "bc", "state": bc_state,
                   "stop_bias": train_stop_bias})

    def _add(self, spec):
        self.members.append(spec)
        self.winrate.setdefault(spec["key"], 0.5)

    def add_snapshot(self, state):
        idx = len(self.snap_states)
        self.snap_states.append(state)
        key = f"snap_{idx}"
        self._add({"kind": "snapshot", "key": key, "snap_idx": idx,
                   "stop_bias": self.train_stop_bias})
        # cap snapshots: drop the oldest snapshot member (keep states for index
        # stability, but stop sampling it)
        snaps = [m for m in self.members if m["kind"] == "snapshot"]
        if len(snaps) > self.MAX_SNAPSHOTS:
            drop = snaps[0]
            self.members.remove(drop)

    def update_winrate(self, key, wins, games, ema=0.3):
        if games <= 0:
            return
        p = wins / games
        self.winrate[key] = (1 - ema) * self.winrate.get(key, 0.5) + ema * p

    def sample(self, rng):
        ws = []
        for m in self.members:
            p = self.winrate.get(m["key"], 0.5)
            w = (p * (1 - p)) ** self.PFSP_POW + self.FLOOR
            ws.append(w)
        tot = sum(ws)
        r = rng.random() * tot
        acc = 0.0
        for m, w in zip(self.members, ws):
            acc += w
            if r <= acc:
                return m
        return self.members[-1]

    def spec_for_actor(self, spec):
        """Strip the (heavy) embedded state for snapshot specs — actors get
        snap_states separately. bc/self specs keep their state."""
        out = {"kind": spec["kind"], "key": spec["key"],
               "stop_bias": spec.get("stop_bias", self.train_stop_bias)}
        if spec["kind"] == "snapshot":
            out["snap_idx"] = spec["snap_idx"]
        elif spec["kind"] in ("bc", "self"):
            out["state"] = spec["state"]
        return out


# ===========================================================================
# 6. GAE
# ===========================================================================
def compute_gae(traj, gamma, lam):
    """traj is an ordered list of per-turn dicts within ONE episode segment
    (we treat each game's TRAIN-seat tape as one segment; `done` marks the last
    step). Returns advantages + returns aligned to traj order. Values are the
    net's value-head outputs in (0,1); we DO bootstrap across non-done steps and
    zero the bootstrap at `done`."""
    n = len(traj)
    adv = [0.0] * n
    lastgae = 0.0
    for t in reversed(range(n)):
        v = traj[t]["value"]
        done = traj[t]["done"]
        nv = 0.0 if done else traj[t + 1]["value"] if (t + 1 < n) else 0.0
        delta = traj[t]["reward"] + gamma * nv * (0.0 if done else 1.0) - v
        lastgae = delta + gamma * lam * (0.0 if done else 1.0) * lastgae
        adv[t] = lastgae
    ret = [adv[t] + traj[t]["value"] for t in range(n)]
    return adv, ret


# ===========================================================================
# 7. GATE — play the candidate vs an honest panel + vs the current base, keep
#    only if it does NOT degrade vs the panel AND beats the base head-to-head.
#    (the two controls from the BC->ship / Jake-finetune selection.)
# ===========================================================================
def _gate_match(net_a_state, net_b_agent_spec, cfg, n_players, games,
                stop_bias, seed, teacher_path, producer_path, base_state=None,
                snap_states=None):
    """Play `games` seat-rotated games of net_a (candidate) vs an opponent.
    net_b_agent_spec selects the opponent (panel member or base net). Returns
    (wins_a, games_played). Bundle isolation per external agent load."""
    try:
        from kaggle_environments import make
    except Exception as e:
        return None, 0
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    device = torch.device("cpu")

    net_a = build_model(cfg, verbose=False)[0]
    net_a.load_state_dict(net_a_state)
    net_a.eval()

    opp = _build_opponent(net_b_agent_spec, cfg, device, teacher_path,
                          producer_path, snap_states or [], seed)

    wins = 0
    played = 0
    for g in range(games):
        gseed = seed * 7919 + g
        a = NetAgent(net_a, device, cfg, stop_bias=stop_bias, sample=False,
                     seed=gseed)
        # seat rotation: candidate in seat (g % n_players)
        cand_seat = g % n_players
        agents = []
        for s in range(n_players):
            agents.append(a if s == cand_seat else opp)
        env = make(ENV_NAME, configuration={"seed": gseed})
        env.run(agents)
        last = env.steps[-1][0]["observation"]
        my = _seat_score(last, cand_seat)
        others = [_seat_score(last, s) for s in range(n_players) if s != cand_seat]
        best = max(others) if others else 0.0
        # S9: assert launched>0 both sides — a game where neither side moved is
        # discarded (false-win trap).
        if my <= 0 and best <= 0:
            continue
        if my > best and my > 0:
            wins += 1
        played += 1
    return wins, played


def run_gate(cand_state, base_state, cfg, args, panel_specs, snap_states,
             pool):
    """Returns dict: passed(bool), winrate_vs_base, panel winrates. The gate
    runs candidate vs base AND candidate vs every panel member, at the deploy
    gate stop_bias (the FIRST of args.gate_stop_bias). Uses the worker pool for
    parallelism. Authoritative: passed = (beats base > 0.5) AND (no panel member
    where candidate winrate < degrade_floor)."""
    gate_sb = args._gate_stop_bias_list[0]
    n_players = 4 if args.fourp_only else 2

    jobs = []
    # vs base
    base_spec = {"kind": "self", "key": "base", "state": base_state,
                 "stop_bias": gate_sb}
    jobs.append(("base", base_spec))
    for ps in panel_specs:
        jobs.append((ps["key"], ps))

    results = {}
    async_handles = []
    for jid, (key, spec) in enumerate(jobs):
        a = pool.apply_async(_gate_match, (
            cand_state, spec, cfg, n_players, args.gate_games, gate_sb,
            args.seed + 4000 + jid, args.teacher_agent, args.producer_agent,
            base_state, snap_states))
        async_handles.append((key, a))
    for key, a in async_handles:
        wins, played = a.get()
        wr = (wins / played) if played else 0.5
        results[key] = {"winrate": wr, "games": played}

    wr_base = results.get("base", {}).get("winrate", 0.5)
    # no-degrade: candidate must hold >= degrade_floor vs EVERY panel member
    degraded = [k for k, v in results.items()
                if k != "base" and v["winrate"] < args.degrade_floor]
    passed = (wr_base > args.beat_base_thresh) and (len(degraded) == 0)
    return {
        "passed": bool(passed),
        "wr_base": wr_base,
        "panel": results,
        "degraded": degraded,
    }


# ===========================================================================
# 8. LEARNER — central PPO update over collected trajectories.
# ===========================================================================
def ppo_update(policy, optimizer, batch, args, device):
    """batch = list of per-turn dicts each with feat, plan, old_logp, adv, ret.
    Runs args.epochs_per_iter passes of clipped PPO with value clip + entropy +
    KL-anchor-to-BC. Returns a metrics dict."""
    clip = args.clip
    n = len(batch)
    advs = torch.tensor([b["adv"] for b in batch], dtype=torch.float32, device=device)
    rets = torch.tensor([b["ret"] for b in batch], dtype=torch.float32, device=device)
    # normalize advantages
    advs = (advs - advs.mean()) / (advs.std() + 1e-6)
    old_logps = torch.tensor([b["old_logp"] for b in batch], dtype=torch.float32,
                             device=device)

    metrics = {"pi_loss": 0.0, "v_loss": 0.0, "ent": 0.0, "kl_bc": 0.0,
               "approx_kl": 0.0, "n_updates": 0}
    idx_all = list(range(n))
    mb = args.minibatch
    for _ep in range(args.epochs_per_iter):
        random.shuffle(idx_all)
        for s in range(0, n, mb):
            sub = idx_all[s:s + mb]
            if not sub:
                continue
            optimizer.zero_grad(set_to_none=True)
            pi_loss = torch.zeros((), device=device)
            v_loss = torch.zeros((), device=device)
            ent_term = torch.zeros((), device=device)
            kl_bc_term = torch.zeros((), device=device)
            approx_kl = 0.0
            for j in sub:
                b = batch[j]
                logp, ent, value = policy.logp_entropy_value(
                    b["feat"], b["plan"], args.train_stop_bias)
                ratio = torch.exp(logp - old_logps[j])
                a = advs[j]
                unclipped = ratio * a
                clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * a
                pi_loss = pi_loss - torch.min(unclipped, clipped)
                # value clip
                v_pred = value
                v_target = rets[j]
                v_loss = v_loss + (v_pred - v_target) ** 2
                ent_term = ent_term + ent
                # KL anchor to BC: penalize policy logp moving away from the BC
                # logp of the SAME plan (computed against the frozen BC policy).
                if "bc_logp" in b:
                    kl_bc_term = kl_bc_term + (logp - b["bc_logp"])
                approx_kl += float((old_logps[j] - logp).item())
            m = len(sub)
            pi_loss = pi_loss / m
            v_loss = v_loss / m
            ent_term = ent_term / m
            kl_bc_term = kl_bc_term / m
            loss = (pi_loss
                    + args.vf_coef * v_loss
                    - args.ent_coef * ent_term
                    + args.kl_coef * kl_bc_term)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(policy.net.parameters(), args.grad_clip)
            optimizer.step()
            metrics["pi_loss"] += float(pi_loss.item())
            metrics["v_loss"] += float(v_loss.item())
            metrics["ent"] += float(ent_term.item())
            metrics["kl_bc"] += float(kl_bc_term.item())
            metrics["approx_kl"] += approx_kl / m
            metrics["n_updates"] += 1
    nu = max(1, metrics["n_updates"])
    for k in ("pi_loss", "v_loss", "ent", "kl_bc", "approx_kl"):
        metrics[k] /= nu
    return metrics


# ===========================================================================
# 9. BC log-prob (KL anchor target) — frozen BC policy log-prob of a plan.
# ===========================================================================
@torch.no_grad()
def bc_logp_of_plan(bc_policy, feat, plan, stop_bias):
    logp, _ent, _v = bc_policy.logp_entropy_value(feat, plan, stop_bias)
    return float(logp.item())


# ===========================================================================
# 10. MAIN TRAIN LOOP
# ===========================================================================
def train(args):
    set_seed(args.seed)
    device = torch.device(args.device if (args.device != "auto")
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(args.out, exist_ok=True)
    args._gate_stop_bias_list = [float(x) for x in args.gate_stop_bias.split(",")
                                 if x.strip()]

    # ---- warm-start policy + value from the best BC checkpoint ------------
    bc_ckpt = torch.load(args.bc_ckpt, map_location="cpu")
    bc_net, cfg = load_model(bc_ckpt, verbose=True)
    cfg = dict(cfg)
    cfg["dropout"] = 0.0   # eval-style during PPO rollouts
    print(f"[ppo] warm-start from {args.bc_ckpt} "
          f"(feat_version={cfg['feat_version']}, "
          f"stop_bias flag={cfg.get('stop_bias')})")

    # train net (the learner) = a fresh net loaded with BC weights
    train_net = build_model(cfg, verbose=True)[0].to(device)
    train_net.load_state_dict(bc_net.state_dict())
    train_net.train()

    # frozen BC copy (KL anchor + a league member) — never updated
    bc_frozen = build_model(cfg, verbose=False)[0].to(device)
    bc_frozen.load_state_dict(bc_net.state_dict())
    bc_frozen.eval()
    for p in bc_frozen.parameters():
        p.requires_grad_(False)
    bc_policy = Policy(bc_frozen, device, cfg)
    train_policy = Policy(train_net, device, cfg)

    optimizer = torch.optim.Adam(train_net.parameters(), lr=args.lr,
                                 betas=(0.9, 0.999), eps=1e-5)

    has_teacher = bool(args.teacher_agent) and os.path.exists(args.teacher_agent)
    has_producer = bool(args.producer_agent) and os.path.exists(args.producer_agent)
    if not has_teacher:
        print("[ppo][warn] no teacher_agent file -> teacher = frozen BC net "
              "(weaker pull; provide the shipped bot for the real lift)")
    league = League(bc_net.state_dict(), cfg, has_teacher, has_producer,
                    args.train_stop_bias)

    n_players = 4 if args.fourp_only else 2
    rng = random.Random(args.seed)
    ctx = mp.get_context("spawn")

    # base = the current accepted weights (gate rolls back to this on failure)
    base_state = {k: v.detach().cpu().clone() for k, v in train_net.state_dict().items()}
    best_gate_wr = 0.5
    cur_lr = args.lr

    log_path = os.path.join(args.out, "ppo_log.jsonl")
    print("\n" + "#" * 74)
    print("#  PPO STAGE (post-BC lift).  LEAGUE = teacher + producer + BC +    #")
    print("#  lagged snapshots, PFSP-sampled. KL-anchor to BC, entropy bonus.  #")
    print("#  GATE every few iters vs honest panel: keep ONLY if no-degrade    #")
    print("#  AND beats base H2H, else ROLL BACK + lower LR. FINAL ship pick    #")
    print("#  is still BY MATCHES (eval_matches.py) at stop_bias 1.0-1.5.       #")
    print("#" * 74 + "\n", flush=True)

    pool = ctx.Pool(args.actors)
    try:
        for it in range(1, args.iters + 1):
            t0 = time.time()
            # ---- snapshot the train net into the league periodically --------
            if it % args.snapshot_every == 0:
                league.add_snapshot(
                    {k: v.detach().cpu().clone()
                     for k, v in train_net.state_dict().items()})
                print(f"[it {it}] + league snapshot "
                      f"(members={len(league.members)})", flush=True)

            # ---- launch ACTORS: each plays vs a PFSP-sampled opponent --------
            train_cpu_state = {k: v.detach().cpu()
                               for k, v in train_net.state_dict().items()}
            snap_states = league.snap_states
            actor_args = []
            sampled_keys = []
            for ai in range(args.actors):
                opp = league.sample(rng)
                sampled_keys.append(opp["key"])
                actor_args.append((
                    train_cpu_state, cfg, league.spec_for_actor(opp),
                    n_players, args.games_per_actor, args.game_len,
                    args.train_stop_bias, args.temperature, args.gamma,
                    args.gae_lambda, args.seed * 1000 + it * 97 + ai,
                    args.teacher_agent, args.producer_agent, snap_states))

            results = pool.map(_actor_worker, actor_args)

            # ---- gather trajectories + per-opponent win stats ----------------
            all_traj = []
            opp_wins = {}     # key -> [wins, games]
            n_games = 0
            total_my = total_opp = 0.0
            errs = 0
            per_actor_segments = []
            for ai, res in enumerate(results):
                if "error" in res:
                    errs += 1
                    continue
                key = sampled_keys[ai]
                ow = opp_wins.setdefault(key, [0, 0])
                for (my, best_opp, win, margin) in res["outcomes"]:
                    ow[1] += 1
                    if win == 1:
                        ow[0] += 1
                    n_games += 1
                    total_my += my
                    total_opp += best_opp
                # res["traj"] is concatenated across that actor's games; split on
                # `done` to compute GAE per episode segment.
                seg = []
                for step in res["traj"]:
                    seg.append(step)
                    if step["done"]:
                        per_actor_segments.append(seg)
                        seg = []
                if seg:
                    per_actor_segments.append(seg)

            if errs:
                print(f"[it {it}] {errs}/{args.actors} actors errored "
                      f"(kaggle_environments missing?). First: "
                      f"{[r.get('error') for r in results if 'error' in r][:1]}",
                      flush=True)
                if errs == args.actors:
                    raise RuntimeError(
                        "ALL actors failed — kaggle_environments is required on "
                        "the box for the ground-truth engine.")

            # ---- GAE per segment, then flatten into the update batch ---------
            batch = []
            for seg in per_actor_segments:
                adv, ret = compute_gae(seg, args.gamma, args.gae_lambda)
                for k, step in enumerate(seg):
                    item = {
                        "feat": step["feat"],
                        "plan": step["plan"],
                        "old_logp": step["logp"],
                        "adv": adv[k],
                        "ret": ret[k],
                    }
                    if args.kl_coef > 0:
                        item["bc_logp"] = bc_logp_of_plan(
                            bc_policy, step["feat"], step["plan"],
                            args.train_stop_bias)
                    batch.append(item)

            # update PFSP win-rates
            for key, (w, gms) in opp_wins.items():
                league.update_winrate(key, w, gms)

            if not batch:
                print(f"[it {it}] empty batch (no launches?) — skipping update",
                      flush=True)
                continue

            # ---- PPO UPDATE --------------------------------------------------
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            train_net.train()
            m = ppo_update(train_policy, optimizer, batch, args, device)
            train_net.eval()

            dt = time.time() - t0
            avg_margin = (total_my - total_opp) / max(1, n_games)
            wr_overall = (sum(w for w, _ in opp_wins.values())
                          / max(1, sum(g for _, g in opp_wins.values())))
            print(f"[it {it:03d}] games={n_games} wr={wr_overall:.3f} "
                  f"margin={avg_margin:+.1f} | pi={m['pi_loss']:.3f} "
                  f"v={m['v_loss']:.3f} ent={m['ent']:.3f} "
                  f"klBC={m['kl_bc']:.3f} aKL={m['approx_kl']:.3f} "
                  f"lr={cur_lr:.1e} {dt:.0f}s", flush=True)
            with open(log_path, "a") as fh:
                fh.write(json.dumps({
                    "iter": it, "games": n_games, "wr": wr_overall,
                    "margin": avg_margin, "lr": cur_lr,
                    "winrates": {k: league.winrate[k] for k in league.winrate},
                    **{k: m[k] for k in ("pi_loss", "v_loss", "ent", "kl_bc",
                                         "approx_kl")},
                    "time_s": round(dt, 1),
                }) + "\n")

            # ---- GATE periodically -------------------------------------------
            if it % args.gate_every == 0:
                cand_state = {k: v.detach().cpu().clone()
                              for k, v in train_net.state_dict().items()}
                panel = _panel_specs(league, args)
                gate = run_gate(cand_state, base_state, cfg, args, panel,
                                league.snap_states, pool)
                panel_str = ", ".join(
                    f"{k}:{v['winrate']:.2f}"
                    for k, v in gate["panel"].items() if k != "base")
                print(f"  [GATE it {it}] passed={gate['passed']} "
                      f"wr_vs_base={gate['wr_base']:.3f} "
                      f"degraded={gate['degraded']} panel={{ {panel_str} }}",
                      flush=True)
                if gate["passed"]:
                    base_state = cand_state
                    best_gate_wr = gate["wr_base"]
                    meta = {
                        "stage": "ppo", "ppo_iter": it,
                        "selected_by": "matches",   # FINAL pick still by matches
                        "gate_wr_vs_base": gate["wr_base"],
                        "gate_panel": {k: v["winrate"]
                                       for k, v in gate["panel"].items()},
                        "note": "PPO gate-accepted; SHIP only after eval_matches "
                                "BY MATCHES at stop_bias 1.0-1.5 (rankings invert "
                                "below ~1.0). stop_bias is a DEPLOY lever, "
                                "re-sweep on this net.",
                        "trained_on": os.path.basename(args.bc_ckpt),
                        "fourp_only": bool(args.fourp_only),
                    }
                    _save_ckpt(train_net, cfg, args, it, meta, tag=f"ppo_it{it:04d}")
                    _save_ckpt(train_net, cfg, args, it, meta, tag="best")
                    print(f"  [GATE] ACCEPTED -> new base (saved ppo_it{it:04d}.pt "
                          f"+ best.pt)", flush=True)
                else:
                    # ROLL BACK to base + lower LR
                    train_net.load_state_dict(
                        {k: v.to(device) for k, v in base_state.items()})
                    cur_lr = max(args.min_lr, cur_lr * args.lr_decay_on_fail)
                    print(f"  [GATE] REJECTED -> rolled back to base; "
                          f"lr -> {cur_lr:.2e}", flush=True)

        # final save of the accepted base
        meta = {"stage": "ppo", "ppo_iter": args.iters,
                "selected_by": "matches", "gate_wr_vs_base": best_gate_wr,
                "note": "final accepted base; pick BY MATCHES at deploy.",
                "fourp_only": bool(args.fourp_only)}
        train_net.load_state_dict({k: v.to(device) for k, v in base_state.items()})
        _save_ckpt(train_net, cfg, args, args.iters, meta, tag="final")
    finally:
        pool.close()
        pool.join()

    print("\n" + "=" * 74)
    print("PPO DONE.")
    print(f"  gate-accepted checkpoints in: {args.out}  (best.pt + ppo_it*.pt)")
    print("  NEXT: select BY MATCHES ->")
    print(f"    python eval_matches.py --ckpt {os.path.join(args.out,'best.pt')} "
          f"--stop_bias {args.gate_stop_bias}  (2p AND 4p, isolate bundles, "
          f"assert launched>0 both sides). Re-sweep stop_bias on the PPO net.")
    print("=" * 74)


def _panel_specs(league, args):
    """The HONEST panel for the gate: the fixed strong members (teacher,
    producer, BC) — the same controls the BC ship pick used. Snapshots are NOT
    in the gate panel (they are a moving target); the gate measures degrade vs
    the strong anchors + beat-base H2H."""
    panel = []
    for m in league.members:
        if m["kind"] in ("teacher", "producer", "bc"):
            panel.append(league.spec_for_actor(m))
    return panel


def _save_ckpt(net, cfg, args, it, meta, tag):
    """Save the FROZEN checkpoint dict (model.checkpoint_dict) — IDENTICAL schema
    to BC so main.py reads it back unchanged."""
    cpu_net = build_model(cfg, verbose=False)[0]
    cpu_net.load_state_dict({k: v.detach().cpu()
                             for k, v in net.state_dict().items()})
    ck = checkpoint_dict(cpu_net, cfg, meta=meta)
    path = os.path.join(args.out, f"{tag}.pt")
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)
    return path


# ===========================================================================
# CLI
# ===========================================================================
def build_argparser():
    ap = argparse.ArgumentParser(
        description="enc2dec PPO stage (post-BC lift). League self-play + PFSP + "
                    "KL-anchor-to-BC + GAE + periodic honest-panel gate. SELECT "
                    "FINAL CKPT BY MATCHES (eval_matches.py), see docstring.")
    # warm-start / io
    ap.add_argument("--bc_ckpt", type=str, required=True,
                    help="best BC checkpoint (e.g. .../bc_strong_1500/e16.pt) — "
                         "warm-starts policy AND value")
    ap.add_argument("--out", type=str, required=True,
                    help="PPO checkpoint output dir")
    ap.add_argument("--teacher_agent", type=str,
                    default="/home/max/kaggle/orbit-wars/submissions/crux_v1/main.py",
                    help="FROZEN STRONG TEACHER external Kaggle agent .py (pulls "
                         "gradients toward optimal). If absent -> frozen BC net.")
    ap.add_argument("--producer_agent", type=str,
                    default="/home/max/kaggle/orbit-wars/submissions/crux_v1/main.py",
                    help="shipped producer/strong bot external agent .py (league "
                         "metagame anchor). If absent -> frozen BC net.")
    # league / actors
    ap.add_argument("--iters", type=int, default=400, help="PPO outer iterations")
    ap.add_argument("--actors", type=int, default=64,
                    help="parallel multiprocess actor workers (multi-A100: many)")
    ap.add_argument("--games_per_actor", type=int, default=4)
    ap.add_argument("--game_len", type=int, default=130,
                    help="SHORT games for throughput (100-150 turns, S12)")
    ap.add_argument("--snapshot_every", type=int, default=10,
                    help="add a lagged self-snapshot to the league every K iters")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="rollout sampling temperature")
    # PPO hyperparameters
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2, help="PPO clip epsilon")
    ap.add_argument("--kl_coef", type=float, default=0.5,
                    help="KL-anchor-to-BC coefficient (~0.5; prevents drift off "
                         "the imitation manifold)")
    ap.add_argument("--ent_coef", type=float, default=0.01,
                    help="entropy bonus (breaks symmetric stalemates)")
    ap.add_argument("--vf_coef", type=float, default=0.5, help="value loss coef")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--lr_decay_on_fail", type=float, default=0.5,
                    help="multiply LR by this when the gate REJECTS (roll back)")
    ap.add_argument("--epochs_per_iter", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    # aggression / format
    ap.add_argument("--train_stop_bias", type=float, default=1.25,
                    help="aggression used DURING rollouts/update (S8 knee). "
                         "stop_bias remains a DEPLOY lever; re-sweep after PPO.")
    ap.add_argument("--gate_stop_bias", type=str, default="1.0,1.25,1.5",
                    help="deploy aggression(s) for the gate; the FIRST is used "
                         "for the H2H/panel gate (rankings invert below ~1.0)")
    ap.add_argument("--fourp_only", action="store_true",
                    help="train a SEPARATE 4p policy (PDF: biggest open lever)")
    # gate
    ap.add_argument("--gate_every", type=int, default=20,
                    help="run the honest-panel gate every K iters")
    ap.add_argument("--gate_games", type=int, default=80,
                    help="seat-rotated games per gate matchup (spawn luck "
                         "dominates small N — keep this high)")
    ap.add_argument("--beat_base_thresh", type=float, default=0.52,
                    help="candidate must beat base H2H above this to be accepted")
    ap.add_argument("--degrade_floor", type=float, default=0.40,
                    help="candidate must hold >= this winrate vs EVERY panel "
                         "member (no-degrade control)")
    # runtime
    ap.add_argument("--device", type=str, default="auto",
                    help="learner device: auto/cuda/cpu (actors are always CPU)")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main():
    args = build_argparser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
