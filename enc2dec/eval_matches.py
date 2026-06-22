"""
eval_matches.py — enc2dec HONEST MATCH VALIDATION (SPEC.md §7 + §8, FROZEN).

Implements PDF Section 7 (validation invariants) + Section 8 (aggression lever):
REAL games via kaggle_environments.make("orbit_wars"), in BOTH 2p and 4p,
between two agents, with HARD bundle isolation and the S7 anti-trap asserts.

WHY THIS FILE EXISTS (the S5/S6 plateau, the S7 trap):
  * BC imitation loss falls monotonically while real game strength PLATEAUS and
    can slightly REGRESS — the reference run peaked at EPOCH 16, not the
    lowest-loss e30. The final checkpoint MUST be picked BY MATCHES, never by
    loss. This script is that selector.
  * S7 bundle-bleed: every shipped opponent (crux_v1, pcrux_v1, greedy_v1,
    rlres_v1, producer_v3, ...) vendors the SAME bare module names
    (`producer_core`, `_cruxsim`, `_cruxorb`, the `orbit_lite` package). Loading
    two of them in ONE python process makes the second silently reuse the
    first's cached modules -> wrong/zero moves -> FALSE wins. We therefore run
    EACH agent in its OWN dedicated subprocess (a "proxy agent" forwards each
    obs to that worker over a pipe); inside each worker, sys.path is pinned to
    that agent's own dir and all shared engine modules are purged before its
    main.py is imported. Zero module bleed by construction.
  * S7 zero-move trap: after every game we ASSERT launched>0 for BOTH sides.
    A game where either side made 0 launches is flagged INVALID and is NOT
    counted as a win for anyone (a silent-zero opponent fabricates wins).

WHAT IT DOES:
  * Wraps our enc2dec checkpoint(s) as an in-process-per-worker agent
    parametrized by stop_bias (the S8 aggression lever, added post-hoc to the
    source head — NOT a weight). main.py-style deploy contract: OMP/MKL/OPENBLAS
    threads=1 BEFORE torch, grad disabled, single thread, net.eval(), features
    rebuilt at feat_version, angle un-rotated by -theta, [from_id, angle, ships].
  * SWEEPS stop_bias in {0.5,1.0,1.5} (CLI --stop_bias). Compares checkpoints
    head-to-head (e8/e12/e16/e20/e25/e30, CLI --epochs) AND vs a panel of strong
    opponents (CLI --opponents = submission dirs: our best shipped + foreign
    kernels + old RL). RANKS checkpoints at aggression 1.0-1.5 ONLY (warns that
    low aggression inverts rankings — SPEC §7/§8).
  * Fixed seeds, seat-balanced pairs (CLI --pairs), BOTH 2p and 4p. In 4p the
    extra two seats are filled by the opponent pool (the checkpoint plays seat 0
    against 3 opponents, seat-rotated for balance).
  * Outputs a table: per-checkpoint x per-aggression x per-format win-rate +-
    stderr, with an INVALID-game column. Prints the recommended (checkpoint,
    stop_bias) pick (best mean win-rate over the panel, restricted to aggression
    in [1.0, 1.5]).

--------------------------------------------------------------------------------
EXACT RUN COMMAND (run on the rented multi-A100 / many-core box; eval is CPU,
torch is single-threaded per worker, parallelism is across games):

  .venv/bin/python eval_matches.py \
      --ckpt_dir /home/max/kaggle/orbit-wars/enc2dec/ckpts/bc_strong_1500 \
      --epochs 8,12,16,20,25,30 \
      --stop_bias 0.5,1.0,1.5 \
      --opponents pcrux_v1,greedy_v1,producer_v3,rlres_v1,jake_bc \
      --subs_dir /home/max/kaggle/orbit-wars/submissions \
      --pairs 24 --formats 2p,4p --jobs 16 --seed 100000

  # quick smoke (1 ckpt, 1 opponent, few pairs, both formats):
  .venv/bin/python eval_matches.py --ckpt_dir .../ckpts/bc_strong_1500 \
      --epochs 16 --stop_bias 1.0,1.5 --opponents pcrux_v1 --pairs 4 --jobs 8

  # head-to-head ONLY between checkpoints (no foreign panel):
  .venv/bin/python eval_matches.py --ckpt_dir .../ckpts/bc_strong_1500 \
      --epochs 8,12,16,20 --stop_bias 1.0,1.5 --h2h --pairs 16

ASSUMPTIONS downstream must honor:
  * The deploy wrapper here IS the reference enc2dec agent contract: same
    featurize(feat_version), same greedy_decode, same -theta un-rotation, same
    [from_id, angle, ships] emission as a future deploy/main.py MUST produce.
    If you ship a deploy/main.py, it must be byte-equivalent in behavior to
    `_Enc2DecAgent` below (then you can pass it as an --opponents dir too).
  * Each opponent is a directory under --subs_dir containing a main.py exposing
    `def agent(obs)`. (All shipped submissions follow this.)
  * RANK ONLY at stop_bias in [1.0, 1.5]; 0.5 is included for the S8 knee curve
    but is EXCLUDED from the recommendation (it inverts rankings).
"""
from __future__ import annotations

import os
# threads pinned BEFORE any heavy import (deploy contract / S10 trap).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import math
import time
import argparse
import traceback
import multiprocessing as mp
from collections import defaultdict

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # kaggle execs without __file__
    HERE = os.getcwd()
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DEFAULT_SUBS = "/home/max/kaggle/orbit-wars/submissions"

# Engine/feature module names that EVERY opponent bundle vendors under the same
# bare name -> these are the bleed sources we purge before loading any agent
# (SPEC §7 bundle isolation). enc2dec's own modules are also purged so a worker
# that loads BOTH a checkpoint agent and an opponent agent (never happens — one
# agent per worker — but belt-and-suspenders) cannot cross-contaminate.
_BLEED_PREFIXES = (
    "producer_core", "_cruxsim", "_cruxorb", "_polkit", "orbit_lite",
    "orbital", "value_mlp", "macro_net",
    # enc2dec's own vendored modules:
    "engine", "features", "model", "data",
)


# ===========================================================================
# AGENT WORKER PROCESSES (one dedicated subprocess per agent per game).
# A worker imports EXACTLY ONE agent (checkpoint or opponent dir) in a pinned,
# purged module namespace, then serves obs->moves over a Pipe. The parent's
# `env.run` calls a thin proxy that forwards each obs to the worker. This makes
# bundle bleed impossible: the two agents in a game never share an interpreter.
# ===========================================================================
def _purge_bleed_modules():
    """Drop cached shared engine modules so the next agent import is fresh."""
    for name in list(sys.modules.keys()):
        for pref in _BLEED_PREFIXES:
            if name == pref or name.startswith(pref + "."):
                del sys.modules[name]
                break


def _pin_threads():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def _plain(obj):
    """Recursively convert a kaggle Struct/dotdict (and nested lists) into plain
    python dict/list/scalars so it pickles cleanly across the worker Pipe and the
    worker's `.get()`-based feature code sees a vanilla dict."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


# --- opponent (submission dir) agent loader --------------------------------
def _load_opponent_agent(sub_dir):
    """Import a submission dir's main.py in ISOLATION and return its agent fn.

    sys.path is pinned to THIS sub's dir at the FRONT and shared engine modules
    are purged first, so its bare `import producer_core` etc. resolve to ITS OWN
    copy (SPEC §7). Returns the `agent` callable."""
    import importlib.util
    _purge_bleed_modules()
    # pin this sub's dir to the front of sys.path so bare imports resolve locally
    sys.path = [sub_dir] + [p for p in sys.path if p != sub_dir]
    main_path = os.path.join(sub_dir, "main.py")
    spec = importlib.util.spec_from_file_location("sub_main", main_path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["sub_main"] = m
    spec.loader.exec_module(m)
    if not hasattr(m, "agent"):
        raise RuntimeError(f"{main_path} exposes no `agent(obs)` callable")
    return m.agent


# --- enc2dec checkpoint agent ----------------------------------------------
class _Enc2DecAgent:
    """In-worker deploy wrapper for an enc2dec checkpoint (the REFERENCE deploy
    contract; a future deploy/main.py MUST behave identically).

    Loads the FROZEN checkpoint, rebuilds the net at its feat_version, and on
    each turn: featurize(obs, me) -> greedy_decode(stop_bias) -> for each launch
    solve_intercept(src,tgt,ships) -> un-rotate angle by -theta -> emit
    [from_planet_id, angle, ships]. Deterministic argmax (flags.deterministic).
    """

    def __init__(self, ckpt_path, stop_bias):
        _pin_threads()
        _purge_bleed_modules()
        # enc2dec's own dir must be the import root for engine/features/model.
        sys.path = [HERE] + [p for p in sys.path if p != HERE]
        import torch
        torch.set_grad_enabled(False)
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        import engine as E
        import features as FT
        import model as M

        self.torch = torch
        self.E = E
        self.FT = FT
        ck = torch.load(ckpt_path, map_location="cpu")
        net, cfg = M.load_model(ck, verbose=False)
        net.eval()
        self.net = net
        self.cfg = cfg
        self.stop_bias = float(stop_bias)
        self.MAX_P = FT.MAX_P

    def __call__(self, obs):
        torch = self.torch
        E = self.E
        FT = self.FT
        try:
            me = int(obs.get("player", 0))
            feat = FT.featurize(obs, me=me, use_fast=True)
            planets = torch.from_numpy(feat["planets"]).float()[None]      # [1,P,Fp]
            glob = torch.from_numpy(feat["glob"]).float()[None]            # [1,Fg]
            mask_alive = torch.from_numpy(feat["mask_alive"])[None]
            mask_src = torch.from_numpy(feat["mask_src"])[None]
            mask_tgt = torch.from_numpy(feat["mask_tgt"])[None]
            # running garrison per slot (ships of each alive planet)
            garr = torch.zeros(1, self.MAX_P)
            s = E.state_from_obs(obs)
            phi, _hid = FT._home_angle(obs, me, s["planets"])
            theta = FT.CANON_HOME_ANGLE - phi
            planets_canon, _fl = FT._canonicalize(s["planets"], s["fleets"], theta)
            av = float(s["av"])
            for i in range(min(planets_canon.shape[0], self.MAX_P)):
                garr[0, i] = float(planets_canon[i, 5])

            plans = self.net.greedy_decode(
                planets, glob, mask_alive, mask_src, mask_tgt, garr,
                stop_bias=self.stop_bias)
            launches = plans[0]
            planet_ids = feat["planet_ids"]

            moves = []
            for lc in launches:
                ss = int(lc["src_slot"])
                ts = int(lc["tgt_slot"])
                ships = int(lc["ships"])
                if ships <= 0:
                    continue
                if ss < 0 or ss >= self.MAX_P or ts < 0 or ts >= self.MAX_P:
                    continue
                from_pid = int(planet_ids[ss])
                if from_pid < 0:
                    continue
                tgt_row = planets_canon[ts]
                sol = E.solve_intercept(float(planets_canon[ss, 2]),
                                        float(planets_canon[ss, 3]),
                                        tgt_row, ships, av)
                if sol is None:
                    continue            # engine would drop it; skip (SPEC §5)
                ang_canon = sol[0]
                # un-rotate the canonical angle back to the raw deploy frame
                emit_angle = ang_canon - theta
                emit_angle = (emit_angle + math.pi) % (2 * math.pi) - math.pi
                moves.append([from_pid, float(emit_angle), ships])
            return moves
        except Exception:
            # never crash the engine ("Validation Episode failed" with no detail,
            # S10/agent-no-__file__ trap). A safe noop is a legal action; the
            # post-game launched>0 assert will flag it as INVALID anyway.
            traceback.print_exc()
            return []


def _agent_worker(spec, conn):
    """Dedicated per-agent subprocess. `spec` selects the agent; serves
    obs->moves over `conn` until it receives None (shutdown). One agent only ->
    no bundle bleed."""
    _pin_threads()
    try:
        if spec["kind"] == "ckpt":
            agent = _Enc2DecAgent(spec["path"], spec["stop_bias"])
        else:  # opponent submission dir
            agent = _load_opponent_agent(spec["dir"])
    except Exception:
        # report the construction failure to the parent so the game is INVALID
        traceback.print_exc()
        try:
            conn.send(("INIT_FAIL", traceback.format_exc()))
        except Exception:
            pass
        conn.close()
        return
    try:
        conn.send(("READY", None))
    except Exception:
        conn.close()
        return
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        obs = msg
        try:
            moves = agent(obs)
        except Exception:
            traceback.print_exc()
            moves = []
        # normalize to a plain list of [int, float, int]
        clean = []
        for row in (moves or []):
            try:
                if row is None or len(row) < 3:
                    continue
                clean.append([int(row[0]), float(row[1]), int(row[2])])
            except Exception:
                continue
        try:
            conn.send(clean)
        except Exception:
            break
    conn.close()


class _ProxyAgent:
    """A callable the parent passes to env.run; forwards each obs to a dedicated
    per-agent worker subprocess and returns its moves. Counts launches for the
    S7 launched>0 assert. `ok` is False if the worker failed to construct
    (-> game INVALID)."""

    def __init__(self, spec, ctx):
        self.spec = spec
        self.parent_conn, child_conn = ctx.Pipe()
        self.proc = ctx.Process(target=_agent_worker, args=(spec, child_conn),
                                daemon=True)
        self.proc.start()
        child_conn.close()
        self.launched = 0
        self.turns = 0
        self.ok = True
        self.init_err = None
        # wait for READY (or INIT_FAIL)
        try:
            tag, payload = self.parent_conn.recv()
            if tag == "INIT_FAIL":
                self.ok = False
                self.init_err = payload
            elif tag != "READY":
                self.ok = False
        except Exception:
            self.ok = False

    def __call__(self, obs, *rest):
        # kaggle_environments calls a non-function agent with BOTH
        # (observation, configuration) because a class instance has no
        # __code__.co_argcount to trim by — accept and ignore the extra arg.
        if not self.ok:
            return []
        self.turns += 1
        try:
            # send a PLAIN dict (kaggle wraps obs in a Struct dotdict; pickle it
            # as a vanilla dict so the worker's .get()-based code is unaffected).
            self.parent_conn.send(_plain(obs))
            moves = self.parent_conn.recv()
        except Exception:
            self.ok = False
            return []
        if moves:
            self.launched += len(moves)
        return moves

    def close(self):
        try:
            self.parent_conn.send(None)
        except Exception:
            pass
        try:
            self.proc.join(timeout=5)
        except Exception:
            pass
        if self.proc.is_alive():
            self.proc.terminate()


# ===========================================================================
# ONE GAME (runs inside a pool worker process; spins up N per-agent workers).
# ===========================================================================
def _play_game(task):
    """Run ONE real orbit_wars game. `task` is a dict:
        seed         : int
        n_players    : 2 or 4
        ckpt_seat    : seat (0..n-1) our checkpoint plays
        ckpt_spec    : {"kind":"ckpt","path":...,"stop_bias":...}
        opp_specs    : list of opponent specs (len n_players-1), filling the
                       OTHER seats in order.
    Returns a result dict: win(1/0 for the checkpoint), invalid(bool),
    reason(str), launched(dict seat->count), steps, status.
    """
    import contextlib
    import io
    _pin_threads()
    with contextlib.redirect_stderr(io.StringIO()), \
         contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make

    ctx = mp.get_context("spawn")
    seed = task["seed"]
    n = task["n_players"]
    cs = task["ckpt_seat"]

    # build the seat->spec assignment (checkpoint at cs, opponents fill the rest)
    seat_specs = [None] * n
    seat_specs[cs] = task["ckpt_spec"]
    oi = 0
    for seat in range(n):
        if seat == cs:
            continue
        seat_specs[seat] = task["opp_specs"][oi]
        oi += 1

    proxies = []
    try:
        for seat in range(n):
            proxies.append(_ProxyAgent(seat_specs[seat], ctx))

        # if any worker failed to construct, the game is INVALID
        bad_init = [seat for seat, p in enumerate(proxies) if not p.ok]
        if bad_init:
            return {
                "seed": seed, "n_players": n, "ckpt_seat": cs,
                "win": 0, "invalid": True,
                "reason": f"worker init failed seats={bad_init}",
                "launched": {seat: 0 for seat in range(n)},
                "steps": 0, "status": "INIT_FAIL",
            }

        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        with contextlib.redirect_stderr(io.StringIO()), \
             contextlib.redirect_stdout(io.StringIO()):
            env.run([p for p in proxies])

        last = env.steps[-1]
        rewards = [c.get("reward") for c in last]
        statuses = [c.get("status") for c in last]
        launched = {seat: proxies[seat].launched for seat in range(n)}

        # --- S7 launched>0 assert for BOTH (ALL) sides ---------------------
        zero_sides = [seat for seat in range(n) if proxies[seat].launched == 0]
        non_done = [seat for seat, s in enumerate(statuses) if s != "DONE"]
        invalid = bool(zero_sides) or bool(non_done)
        reason = ""
        if zero_sides:
            reason = f"zero-launch seats={zero_sides}"
        elif non_done:
            reason = f"non-DONE seats={[(s, statuses[s]) for s in non_done]}"

        # win = checkpoint has the strict max non-zero reward
        valid_rew = [r for r in rewards if r is not None]
        my_rew = rewards[cs]
        win = 0
        if (not invalid) and valid_rew and my_rew is not None:
            mx = max(valid_rew)
            if my_rew == mx and mx > 0:
                # strict-ish: if tied at the top, not a clean win
                if sum(1 for r in valid_rew if r == mx) == 1:
                    win = 1

        return {
            "seed": seed, "n_players": n, "ckpt_seat": cs,
            "win": win, "invalid": invalid, "reason": reason,
            "launched": launched, "steps": len(env.steps),
            "status": statuses[cs], "rewards": rewards,
        }
    except Exception:
        return {
            "seed": seed, "n_players": n, "ckpt_seat": cs,
            "win": 0, "invalid": True,
            "reason": "exception: " + traceback.format_exc().splitlines()[-1],
            "launched": {}, "steps": 0, "status": "EXC",
        }
    finally:
        for p in proxies:
            p.close()


# ===========================================================================
# MATCH SCHEDULING — seat-balanced pairs, both formats, vs a panel.
# ===========================================================================
def _opp_spec(subs_dir, name):
    return {"kind": "opp", "dir": os.path.join(subs_dir, name), "name": name}


def _ckpt_spec(ckpt_dir, epoch, stop_bias):
    return {"kind": "ckpt",
            "path": os.path.join(ckpt_dir, f"e{int(epoch):02d}.pt"),
            "stop_bias": float(stop_bias),
            "name": f"e{int(epoch):02d}@sb{stop_bias:g}"}


def _build_tasks(args, epochs, biases, opponents, formats):
    """Build the full seat-balanced task list.

    For each (epoch, stop_bias, opponent, format, pair): the checkpoint plays
    each seat in turn (seat-balanced) against the opponent panel. In 2p the
    single opponent fills the other seat. In 4p the named opponent fills one
    seat and the remaining 2 seats are filled round-robin from the opponent
    pool (so the checkpoint always faces a MIX, never 3 clones of one bot — a
    fairer 4p field). Fixed seeds derived from --seed.
    """
    tasks = []
    meta = []   # parallel list of (epoch, stop_bias, opp_name, fmt) per task
    pool = opponents if opponents else []
    for epoch in epochs:
        for sb in biases:
            ckpt_spec = _ckpt_spec(args.ckpt_dir, epoch, sb)
            for fmt in formats:
                n = 2 if fmt == "2p" else 4
                for opp in pool:
                    for pair in range(args.pairs):
                        seed = args.seed + pair * 101 + (0 if fmt == "2p" else 50000)
                        # seat-balanced: rotate the checkpoint's seat across pairs
                        cs = pair % n
                        # opponents filling the OTHER n-1 seats:
                        opp_specs = [_opp_spec(args.subs_dir, opp)]
                        if n == 4:
                            # fill the remaining 2 seats from the pool round-robin
                            others = [o for o in pool if o != opp] or pool
                            opp_specs.append(_opp_spec(args.subs_dir,
                                                       others[pair % len(others)]))
                            opp_specs.append(_opp_spec(args.subs_dir,
                                                       others[(pair + 1) % len(others)]))
                        tasks.append({
                            "seed": seed, "n_players": n, "ckpt_seat": cs,
                            "ckpt_spec": ckpt_spec, "opp_specs": opp_specs,
                        })
                        meta.append((epoch, sb, opp, fmt))
    return tasks, meta


def _build_h2h_tasks(args, epochs, biases, formats):
    """Head-to-head between checkpoints: every UNORDERED pair of epochs plays at
    each stop_bias / format, seat-balanced. The 'win' is recorded for BOTH
    orientations (each epoch is the 'checkpoint' once). In 4p, epochs e_i vs e_j
    fill seats 0/2 with e_i and 1/3 with e_j (2-vs-2 mirror, seat-balanced)."""
    tasks = []
    meta = []
    for sb in biases:
        for fmt in formats:
            n = 2 if fmt == "2p" else 4
            for a_idx in range(len(epochs)):
                for b_idx in range(len(epochs)):
                    if a_idx == b_idx:
                        continue
                    ea = epochs[a_idx]
                    eb = epochs[b_idx]
                    a_spec = _ckpt_spec(args.ckpt_dir, ea, sb)
                    b_spec = _ckpt_spec(args.ckpt_dir, eb, sb)
                    for pair in range(args.pairs):
                        seed = args.seed + pair * 101 + (0 if fmt == "2p" else 50000)
                        cs = pair % n
                        if n == 2:
                            opp_specs = [b_spec]
                        else:
                            # ea on even seats, eb on odd seats; cs is ea's seat
                            cs = (pair % 2) * 2   # 0 or 2 -> an even (ea) seat
                            opp_specs = [b_spec, a_spec, b_spec]  # fills odd,even,odd
                        tasks.append({
                            "seed": seed, "n_players": n, "ckpt_seat": cs,
                            "ckpt_spec": a_spec, "opp_specs": opp_specs,
                        })
                        meta.append((ea, sb, f"e{eb:02d}", fmt))
    return tasks, meta


# ===========================================================================
# RUN + AGGREGATE + REPORT
# ===========================================================================
def _wilson_stderr(wins, n):
    """Plain binomial stderr of the win-rate (clamped n>=1)."""
    n = max(1, n)
    p = wins / n
    return math.sqrt(max(0.0, p * (1.0 - p)) / n)


def run(args):
    epochs = [int(x) for x in args.epochs.split(",") if x.strip()]
    biases = [float(x) for x in args.stop_bias.split(",") if x.strip()]
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    opponents = [o.strip() for o in args.opponents.split(",") if o.strip()] \
        if args.opponents else []

    # validate checkpoint files exist
    missing = [e for e in epochs
               if not os.path.exists(os.path.join(args.ckpt_dir, f"e{e:02d}.pt"))]
    if missing:
        print(f"[warn] missing checkpoint files for epochs {missing} in "
              f"{args.ckpt_dir}; they will be skipped.")
        epochs = [e for e in epochs if e not in missing]
    if not epochs:
        print("[fatal] no checkpoints to evaluate."); return

    if args.h2h:
        tasks, meta = _build_h2h_tasks(args, epochs, biases, formats)
        mode_desc = "HEAD-TO-HEAD between checkpoints"
    else:
        if not opponents:
            print("[fatal] no --opponents given and --h2h not set; nothing to do.")
            return
        # validate opponent dirs
        opponents = [o for o in opponents
                     if os.path.exists(os.path.join(args.subs_dir, o, "main.py"))
                     or print(f"[warn] opponent '{o}' has no main.py; skipping") ]
        opponents = [o for o in opponents if isinstance(o, str)]
        tasks, meta = _build_tasks(args, epochs, biases, opponents, formats)
        mode_desc = f"vs PANEL {opponents}"

    print("=" * 78)
    print(f"eval_matches: {mode_desc}")
    print(f"  checkpoints : {epochs}   stop_bias sweep : {biases}")
    print(f"  formats     : {formats}   pairs/cell : {args.pairs}   "
          f"total games : {len(tasks)}")
    print(f"  jobs        : {args.jobs}   subs_dir : {args.subs_dir}")
    print(f"  RANK at stop_bias in [1.0,1.5] ONLY (low aggression INVERTS — "
          f"SPEC §7/§8).")
    print("=" * 78)

    # aggregate buckets keyed by (epoch, stop_bias, opp, fmt)
    agg = defaultdict(lambda: {"win": 0, "n": 0, "invalid": 0})
    t0 = time.time()
    done = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.jobs) as pool:
        for res, mt in zip(pool.imap(_play_game, tasks, chunksize=1), meta):
            key = mt
            b = agg[key]
            if res["invalid"]:
                b["invalid"] += 1
            else:
                b["n"] += 1
                b["win"] += res["win"]
            done += 1
            if done % max(1, len(tasks) // 40) == 0 or done == len(tasks):
                el = time.time() - t0
                print(f"  ...{done}/{len(tasks)} games  {el:.0f}s  "
                      f"({done/max(1e-6,el):.1f} g/s)", flush=True)

    _report(agg, epochs, biases, opponents if not args.h2h else None,
            formats, args)


def _report(agg, epochs, biases, opponents, formats, args):
    print("\n" + "=" * 78)
    print("RESULTS  (win-rate +- stderr   [INVALID games in brackets])")
    print("  INVALID = a side made 0 launches OR a non-DONE status -> NOT a win "
          "for anyone (S7 anti-trap).")
    print("=" * 78)

    # group keys
    if opponents is not None:
        opp_axis = opponents
    else:
        # h2h: the 'opp' field is the other-epoch label; collect them
        opp_axis = sorted({k[2] for k in agg.keys()})

    hdr = f"{'ckpt':>6} {'stop_bias':>9} {'format':>6} {'opponent':>14} " \
          f"{'win-rate':>16} {'games':>7} {'INVALID':>8}"
    print(hdr)
    print("-" * len(hdr))
    for epoch in epochs:
        for sb in biases:
            for fmt in formats:
                for opp in opp_axis:
                    b = agg.get((epoch, sb, opp, fmt))
                    if not b:
                        continue
                    n = b["n"]
                    wr = b["win"] / n if n else float("nan")
                    se = _wilson_stderr(b["win"], n) if n else float("nan")
                    print(f"e{epoch:02d}".rjust(6)
                          + f"{sb:>10g}"
                          + f"{fmt:>7}"
                          + f"{opp:>15}"
                          + f"   {wr:6.3f} +-{se:5.3f}"
                          + f"{n:>7}"
                          + f"{b['invalid']:>8}")

    # ----- per (checkpoint, stop_bias) summary across the panel+formats -----
    print("\n" + "-" * 78)
    print("PER (checkpoint, stop_bias) MEAN win-rate over panel x formats:")
    print(f"{'ckpt':>6} {'stop_bias':>9} {'mean-wr':>9} {'stderr':>8} "
          f"{'games':>7} {'INVALID':>8}  rankable?")
    summary = {}
    for epoch in epochs:
        for sb in biases:
            tot_w = tot_n = tot_inv = 0
            for fmt in formats:
                for opp in opp_axis:
                    b = agg.get((epoch, sb, opp, fmt))
                    if not b:
                        continue
                    tot_w += b["win"]; tot_n += b["n"]; tot_inv += b["invalid"]
            wr = tot_w / tot_n if tot_n else float("nan")
            se = _wilson_stderr(tot_w, tot_n) if tot_n else float("nan")
            rankable = (1.0 <= sb <= 1.5)
            summary[(epoch, sb)] = (wr, se, tot_n, tot_inv, rankable)
            tag = "yes" if rankable else "NO (low-aggr inverts)"
            print(f"e{epoch:02d}".rjust(6)
                  + f"{sb:>10g}"
                  + f"   {wr:6.3f}"
                  + f"  +-{se:5.3f}"
                  + f"{tot_n:>7}"
                  + f"{tot_inv:>8}  {tag}")

    # ----- recommendation: best mean-wr at rankable aggression --------------
    rankable = {k: v for k, v in summary.items()
                if v[4] and v[2] > 0 and not math.isnan(v[0])}
    print("\n" + "=" * 78)
    if not rankable:
        print("RECOMMENDATION: no rankable (stop_bias in [1.0,1.5]) cells with "
              "valid games. Re-run with --stop_bias including 1.0-1.5 and check "
              "INVALID counts (zero-launch -> aggression too low / bundle bleed).")
        print("=" * 78)
        return
    best_key = max(rankable, key=lambda k: rankable[k][0])
    wr, se, n, inv, _ = rankable[best_key]
    print(f"RECOMMENDED PICK:  checkpoint e{best_key[0]:02d}  @  stop_bias="
          f"{best_key[1]:g}")
    print(f"  mean win-rate over panel x formats = {wr:.3f} +- {se:.3f}  "
          f"(n={n} valid games, {inv} invalid)")
    # report the per-format split of the winner
    for fmt in formats:
        fw = fn = 0
        oax = opponents if opponents is not None else \
            sorted({k[2] for k in agg.keys()})
        for opp in oax:
            b = agg.get((best_key[0], best_key[1], opp, fmt))
            if b:
                fw += b["win"]; fn += b["n"]
        if fn:
            print(f"    {fmt}: {fw/fn:.3f} (n={fn})")
    print("  NOTE (SPEC §5/§6): pick BY MATCHES, not loss — reference peak ~e16.")
    print("  NOTE (SPEC §8): rankings were taken at stop_bias in [1.0,1.5]; the "
          "0.5 cells (if present) are for the knee curve only and were EXCLUDED.")
    print("=" * 78)


# ===========================================================================
# CLI
# ===========================================================================
def build_argparser():
    ap = argparse.ArgumentParser(
        description="enc2dec honest match validation (SPEC §7/§8). Real games, "
                    "2p AND 4p, per-agent process isolation, launched>0 assert, "
                    "stop_bias sweep, select BY MATCHES.")
    ap.add_argument("--ckpt_dir", type=str, required=True,
                    help="dir of eNN.pt checkpoints (train_bc.py --out)")
    ap.add_argument("--epochs", type=str, default="8,12,16,20,25,30",
                    help="comma list of checkpoint epochs to evaluate")
    ap.add_argument("--stop_bias", type=str, default="0.5,1.0,1.5",
                    help="S8 aggression sweep (rank ONLY 1.0-1.5; 0.5 = knee)")
    ap.add_argument("--opponents", type=str,
                    default="pcrux_v1,greedy_v1,producer_v3,rlres_v1",
                    help="comma list of submission dir names (panel of strong "
                         "opponents: best shipped + foreign kernels + old RL)")
    ap.add_argument("--subs_dir", type=str, default=DEFAULT_SUBS,
                    help="dir containing the opponent submission directories")
    ap.add_argument("--formats", type=str, default="2p,4p",
                    help="comma list of formats to play (2p,4p)")
    ap.add_argument("--pairs", type=int, default=24,
                    help="seat-balanced pairs per (ckpt,stop_bias,opp,format) "
                         "cell (spawn luck dominates small N — keep >=16)")
    ap.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) // 2),
                    help="parallel games (each game spawns n_players agent "
                         "workers, so keep jobs*~4 <= cores)")
    ap.add_argument("--seed", type=int, default=100000,
                    help="base seed (fixed; per-pair seeds derived from it)")
    ap.add_argument("--h2h", action="store_true",
                    help="head-to-head between the --epochs checkpoints ONLY "
                         "(ignore --opponents panel)")
    return ap


def main():
    args = build_argparser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
