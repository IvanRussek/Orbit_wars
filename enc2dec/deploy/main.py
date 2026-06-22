"""
main.py — enc2dec KAGGLE AGENT (SPEC.md §10 + §11 deployment, FROZEN contract).

This is the submitted agent. It is SELF-CONTAINED: it imports ONLY the vendored
copies of engine.py / features.py / model.py that `pack.py` copies into the same
directory. It NEVER imports the parent training tree (all of which is outdated).

WHAT THIS FILE DOES (and the S10 traps it guards against):

  1. __file__ guard — Kaggle execs this module WITHOUT __file__; fall back to
     getcwd() and insert HERE on sys.path so the vendored modules import.
  2. THREADS PINNED BEFORE torch import — OMP/MKL/OPENBLAS=1 set at the very top,
     before `import torch` anywhere in the import chain. A cgroup-throttled box
     with oversubscribed BLAS pools blows the 1s/turn budget otherwise.
  3. torch.set_grad_enabled(False); torch.set_num_threads(1); net.eval().
  4. Load the FROZEN checkpoint dict {state, cfg, flags[, meta]}; rebuild the net
     from cfg via model.load_model (which HARD-ERRORS on feat_version mismatch —
     the canonical "silent no-move" bug); ASSERT every required flag is present
     (per_enemy / autoreg / num_size_bins / size_param / stop_bias) — a missing
     flag is the silent-no-move bug, so we refuse to start rather than emit [].
  5. agent(obs): featurize at the checkpoint's feat_version, greedy argmax
     autoregressive decode with the deploy stop_bias (default from flags ~1.5,
     overridable by env ORBIT_STOP_BIAS or --stop_bias when run as a script),
     proactive=False, deterministic. Angles solved by engine.solve_intercept and
     un-rotated by -theta. Emits [[from_id, angle, ships_int], ...].
  6. PER-TURN WALL BUDGET — respect obs['remainingOverageTime']: keep a hard
     floor in the pool, cap the per-turn spend, and fall back to a cheap safe
     move (engine-only greedy capture, or []) if we are over budget.
  7. The WHOLE agent body is wrapped in try/except -> returns [] on ANY error so
     a bug never crashes the episode (a crash = "Validation Episode failed" = 0).

CHECKPOINT DISCOVERY: the agent loads the first `*.pt` it finds next to this
file (pack.py copies exactly one). Override with env ORBIT_CKPT.

Run a local smoke (needs the venv kaggle_environments + a ckpt next to this file):

    python main.py --selftest --ckpt /path/to/e16.pt --games 1
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# (2) PIN THREADS BEFORE ANY torch IMPORT. This block MUST stay at the very top,
#     before `import torch` is reachable through any later import (engine/features
#     are numpy-only; model.py imports torch). Kaggle / a throttled box will
#     thrash BLAS pools and blow the 1s budget if these are unset.
# ---------------------------------------------------------------------------
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import sys
import glob
import math
import time
import argparse

# ---------------------------------------------------------------------------
# (1) __file__ GUARD + sys.path insert HERE (Kaggle execs without __file__).
# ---------------------------------------------------------------------------
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # pragma: no cover - kaggle exec path
    HERE = os.getcwd()
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

# vendored, self-contained physics + featurizer + net (copied in by pack.py)
import engine as E  # noqa: E402
import features as FT  # noqa: E402

# (3) torch config — grads off, single intra-op thread, BEFORE building the net.
import torch  # noqa: E402
torch.set_grad_enabled(False)
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass  # already set elsewhere in-process; harmless

from model import load_model, LOG_FRAC_MIN, STOP_INDEX  # noqa: E402


# ===========================================================================
# WALL-BUDGET CONSTANTS (S10/§11). Kaggle gives ~1s soft per turn + a ~60s
# overage pool exposed as obs['remainingOverageTime']. We keep a hard FLOOR in
# the pool and cap how much we will spend on any single turn, then fall back to
# a cheap engine-only move if we are over budget.
# ===========================================================================
OVERAGE_FLOOR = 12.0       # never let the pool drop below this (seconds)
PER_TURN_CAP = 0.85        # soft per-turn spend target (seconds) under the 1s soft
LATE_TURN_CAP = 2.5        # allow a little overage spend when the pool is healthy


# ===========================================================================
# Agent — loaded ONCE at import; the net + flags are module-global so the
# per-turn agent(obs) call is allocation-light.
# ===========================================================================
class _Agent:
    """Holds the loaded net + deploy flags. One instance per process."""

    def __init__(self, ckpt_path=None, stop_bias=None):
        self.net = None
        self.cfg = None
        self.flags = {}
        self.stop_bias = 1.5
        self.feat_version = FT.FEAT_VERSION
        self.ckpt_path = ckpt_path or self._discover_ckpt()
        self._load(self.ckpt_path, stop_bias_override=stop_bias)

    # -- checkpoint discovery -------------------------------------------------
    def _discover_ckpt(self):
        env_ck = os.environ.get("ORBIT_CKPT")
        if env_ck and os.path.exists(env_ck):
            return env_ck
        # first *.pt sitting next to this file (pack.py copies exactly one)
        cands = sorted(glob.glob(os.path.join(HERE, "*.pt")))
        if not cands:
            raise RuntimeError(
                "no checkpoint (*.pt) found next to main.py and ORBIT_CKPT unset "
                "(S10 trap — refusing to start rather than emit silent [] moves)")
        return cands[0]

    # -- load + FLAG ASSERTS --------------------------------------------------
    def _load(self, path, stop_bias_override=None):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "state" not in ckpt or "cfg" not in ckpt:
            raise RuntimeError(f"checkpoint {path} is not the FROZEN dict "
                               "{state,cfg,flags} (S10 trap)")
        flags = ckpt.get("flags", {})

        # (4) ASSERT every required flag is present. A MISSING flag is the
        # silent-no-move bug (e.g. stop_bias absent -> 0.0 -> ~no launches). We
        # refuse to start rather than silently emit [].
        required = ("per_enemy", "autoreg", "num_size_bins", "size_param",
                    "stop_bias")
        missing = [k for k in required if k not in flags]
        if missing:
            raise RuntimeError(
                f"checkpoint flags missing {missing} (S10 silent-no-move bug — "
                f"flags present: {sorted(flags)}). Refusing to start.")

        # cfg feat_version must match the vendored features.py (load_model also
        # hard-errors; we assert here too for a clearer message).
        cfg_fv = ckpt["cfg"].get("feat_version")
        if cfg_fv != FT.FEAT_VERSION:
            raise RuntimeError(
                f"feat_version mismatch ckpt={cfg_fv} code={FT.FEAT_VERSION} "
                "(S10 trap — refusing to load)")

        # rebuild net from cfg, load weights (load_model re-checks feat_version)
        net, cfg = load_model(ckpt, verbose=False)
        net.eval()                                   # (3) eval mode
        self.net = net
        self.cfg = cfg
        self.flags = dict(flags)
        self.feat_version = cfg["feat_version"]

        # (5) DEPLOY stop_bias: flags default, overridable by env/CLI (S8 sweep).
        sb = float(flags["stop_bias"])
        env_sb = os.environ.get("ORBIT_STOP_BIAS")
        if env_sb is not None:
            try:
                sb = float(env_sb)
            except ValueError:
                pass
        if stop_bias_override is not None:
            sb = float(stop_bias_override)
        self.stop_bias = sb

        # sanity: this build is the autoregressive log-fraction decoder we expect
        if not flags.get("autoreg", False):
            raise RuntimeError("flags.autoreg is False — main.py only supports the "
                               "autoregressive decoder (S5). Refusing to start.")
        if flags.get("size_param") != "log_fraction" or flags.get("num_size_bins", 0) != 0:
            raise RuntimeError(
                f"unexpected size head: size_param={flags.get('size_param')} "
                f"num_size_bins={flags.get('num_size_bins')} (expected continuous "
                "log_fraction). Refusing to start.")

    # -- feature -> tensors ---------------------------------------------------
    def _tensorize(self, feat):
        """featurize() numpy dict -> the batch-of-1 tensors greedy_decode wants.
        garrison[slot] = ships per source slot (running-garrison legality)."""
        planets = torch.from_numpy(np.ascontiguousarray(feat["planets"]))[None]      # [1,MAX_P,Fp]
        glob = torch.from_numpy(np.ascontiguousarray(feat["glob"]))[None]            # [1,Fg]
        ma = torch.from_numpy(feat["mask_alive"])[None]
        ms = torch.from_numpy(feat["mask_src"])[None]
        mt = torch.from_numpy(feat["mask_tgt"])[None]
        # per-slot ship count: ships_log is planet feature col 20 -> expm1
        ships_log = feat["planets"][:, 20].astype(np.float32)
        garr = np.expm1(ships_log)
        garr[~feat["mask_alive"]] = 0.0
        garrison = torch.from_numpy(np.ascontiguousarray(garr))[None]                # [1,MAX_P]
        return planets.float(), glob.float(), ma, ms, mt, garrison.float()

    # -- decode -> engine action rows ----------------------------------------
    def _decode_to_moves(self, obs, me, time_budget):
        """Featurize + greedy decode + solve angles -> [[from_id,angle,ships],...].

        Respects `time_budget` seconds: if featurization/decode/angle-solving
        runs over, we stop emitting further launches (what we have so far is
        still legal and engine-droppable-safe). Returns [] only if the model
        chose STOP immediately or nothing was legal."""
        t0 = time.time()
        feat = FT.featurize(obs, me=me, use_fast=True)
        theta = float(feat["theta"])
        planet_ids = feat["planet_ids"]

        planets, glob, ma, ms, mt, garrison = self._tensorize(feat)

        # (5) greedy argmax, deterministic, proactive=False (the only deploy mode)
        results = self.net.greedy_decode(planets, glob, ma, ms, mt, garrison,
                                         stop_bias=self.stop_bias)
        launches = results[0]  # list of {src_slot,tgt_slot,ships,size_u}
        if not launches:
            return []

        # need the CANONICALIZED planet rows for solve_intercept (same frame the
        # decoder reasoned in); rebuild them exactly as featurize did.
        s = E.state_from_obs(obs)
        av = float(s["av"])
        planets_canon, _fl = FT._canonicalize(s["planets"], s["fleets"], theta)
        pid_to_canon_slot = {int(planets_canon[i, 0]): i
                             for i in range(planets_canon.shape[0])}

        moves = []
        for lz in launches:
            # (6) per-turn wall budget: stop solving more launches if over budget
            if (time.time() - t0) > time_budget:
                break
            ss = int(lz["src_slot"])
            ts = int(lz["tgt_slot"])
            ships = int(lz["ships"])
            if ships < 1:
                continue
            from_pid = int(planet_ids[ss])
            tgt_pid = int(planet_ids[ts])
            if from_pid < 0 or tgt_pid < 0:
                continue
            csrc = pid_to_canon_slot.get(from_pid)
            ctgt = pid_to_canon_slot.get(tgt_pid)
            if csrc is None or ctgt is None:
                continue
            src_row = planets_canon[csrc]
            tgt_row = planets_canon[ctgt]
            sol = E.solve_intercept(float(src_row[2]), float(src_row[3]),
                                   tgt_row, ships, av)
            if sol is None:
                continue  # unreachable / crosses sun — engine would drop it
            ang_canon = sol[0]
            # un-rotate the canonical angle back to the RAW emit frame (§5/§8)
            emit_angle = ang_canon - theta
            emit_angle = (emit_angle + math.pi) % (2.0 * math.pi) - math.pi
            moves.append([int(from_pid), float(emit_angle), int(ships)])
        return moves

    # -- cheap safe fallback (engine-only, no net) ---------------------------
    def _safe_move(self, obs, me):
        """A cheap, allocation-light engine-only move used when we are over the
        wall budget. Sends ~half the garrison from our single biggest planet to
        the cheapest reachable capture (or reinforce); never crosses the sun. If
        nothing clean is found, returns [] (a legal no-op)."""
        try:
            s = E.state_from_obs(obs)
            planets = s["planets"]
            av = float(s["av"])
            if planets.shape[0] == 0:
                return []
            mine = [planets[i] for i in range(planets.shape[0])
                    if int(planets[i, 1]) == me and planets[i, 5] >= 4]
            if not mine:
                return []
            # biggest garrison source
            src = max(mine, key=lambda p: float(p[5]))
            best = None  # (cost, tgt_row, angle)
            for i in range(planets.shape[0]):
                tgt = planets[i]
                if int(tgt[0]) == int(src[0]):
                    continue
                if int(tgt[1]) == me:
                    continue  # only capture in the safe path
                ships_try = max(1, int(src[5] * 0.5))
                sol = E.solve_intercept(float(src[2]), float(src[3]), tgt,
                                       ships_try, av)
                if sol is None:
                    continue
                need = E.ships_needed(tgt, sol[1], me, margin=1)
                if need < best[0] if best else True:
                    best = (need, tgt, sol[0])
            if best is None:
                return []
            need, tgt, ang = best
            ships = int(min(float(src[5]) - 1, max(need, int(src[5] * 0.5))))
            if ships < 1:
                return []
            return [[int(src[0]), float(ang), int(ships)]]
        except Exception:
            return []

    # -- public per-turn entry ------------------------------------------------
    def act(self, obs):
        """(7) Whole body wrapped in try/except -> [] on ANY error. Never crash
        the episode (a crash = Validation Episode failed = 0 score)."""
        try:
            me = int(obs.get("player", 0))
            # (6) wall budget from the overage pool
            pool = float(obs.get("remainingOverageTime", 0.0) or 0.0)
            if pool <= OVERAGE_FLOOR:
                # pool nearly exhausted — spend almost nothing; cheap safe move
                budget = PER_TURN_CAP
                if pool <= OVERAGE_FLOOR * 0.5:
                    return self._safe_move(obs, me)
            else:
                # healthy pool: allow a little overage so a busy 4p board still
                # gets a full decode, but never dip below the floor.
                spare = pool - OVERAGE_FLOOR
                budget = min(LATE_TURN_CAP, PER_TURN_CAP + 0.5 * spare)

            t0 = time.time()
            moves = self._decode_to_moves(obs, me, time_budget=budget)
            # if the decode itself blew the budget AND produced nothing, fall
            # back to a cheap engine move so we are not silently passive.
            if not moves and (time.time() - t0) > budget:
                return self._safe_move(obs, me)
            return moves
        except Exception as e:  # pragma: no cover - never crash the episode
            # last-ditch: a legal no-op is always safe.
            try:
                sys.stderr.write(f"[enc2dec agent] caught {type(e).__name__}: {e}\n")
            except Exception:
                pass
            return []


# ===========================================================================
# Module-global agent — built ONCE at import (Kaggle imports the module, then
# calls agent(obs) each turn). Build lazily on first call so an import-time
# failure surfaces inside the try/except as [] rather than failing the import.
# ===========================================================================
_AGENT = None
_AGENT_ERR = None


def _get_agent():
    global _AGENT, _AGENT_ERR
    if _AGENT is None and _AGENT_ERR is None:
        try:
            _AGENT = _Agent()
        except Exception as e:
            _AGENT_ERR = e
            try:
                sys.stderr.write(f"[enc2dec agent] LOAD FAILED: "
                                 f"{type(e).__name__}: {e}\n")
            except Exception:
                pass
    return _AGENT


def agent(obs):
    """Kaggle entry point. Returns [[from_id, angle_rad, ships_int], ...] or []."""
    a = _get_agent()
    if a is None:
        return []   # load failed — emit a legal no-op, never crash the episode
    # obs may be a dict-like; pass through. _Agent.act is fully guarded.
    return a.act(dict(obs) if not isinstance(obs, dict) else obs)


# ===========================================================================
# Local self-test (NOT used by Kaggle) — run a full CPU game and assert the
# agent emits launches. Requires the venv kaggle_environments + a ckpt.
# ===========================================================================
def _selftest(ckpt, games, stop_bias):
    from kaggle_environments import make
    if ckpt:
        os.environ["ORBIT_CKPT"] = ckpt
    if stop_bias is not None:
        os.environ["ORBIT_STOP_BIAS"] = str(stop_bias)
    # force a fresh agent with these env vars
    global _AGENT, _AGENT_ERR
    _AGENT = None
    _AGENT_ERR = None
    a = _get_agent()
    if a is None:
        raise SystemExit(f"agent load failed: {_AGENT_ERR}")
    print(f"[selftest] loaded {a.ckpt_path} stop_bias={a.stop_bias} "
          f"feat_version={a.feat_version}")

    for n_players in (2, 4):
        for g in range(games):
            env = make("orbit_wars", configuration={"seed": 100 + g})
            launched = [0, 0]
            t_max = [0.0]

            def me_agent(obs):
                t0 = time.time()
                mv = agent(obs)
                t_max[0] = max(t_max[0], time.time() - t0)
                launched[0] += len(mv)
                return mv

            def foe(obs):
                # cheap engine baseline so the game progresses
                return _AGENT._safe_move(obs, int(obs.get("player", 0)))

            agents = [me_agent] + [foe] * (n_players - 1)
            env.run(agents)
            print(f"  [{n_players}p seed={100+g}] our_launches={launched[0]} "
                  f"max_turn={t_max[0]*1000:.0f}ms")
            assert launched[0] > 0, "agent emitted ZERO launches over a game (S7 trap)"
    print("[selftest] PASS — agent launches>0 in both 2p and 4p")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="enc2dec deploy agent (main.py)")
    ap.add_argument("--selftest", action="store_true",
                    help="run a full CPU game in 2p AND 4p, assert launches>0")
    ap.add_argument("--ckpt", type=str, default=None,
                    help="checkpoint path (else ORBIT_CKPT or first *.pt here)")
    ap.add_argument("--stop_bias", type=float, default=None,
                    help="override deploy stop_bias (S8 sweep; else flags default)")
    ap.add_argument("--games", type=int, default=1)
    args = ap.parse_args()
    if args.selftest:
        _selftest(args.ckpt, args.games, args.stop_bias)
    else:
        print("main.py is the Kaggle agent module. Use --selftest to run a "
              "local CPU game. (Kaggle imports it and calls agent(obs).)")
