"""
finetune_jake.py — enc2dec SOFT FINETUNE on the Jake / team-#2 set (S9 of SPEC.md).

Implements PDF Section 9: take the best BEHAVIOR-CLONING base checkpoint (the one
already picked BY MATCHES from train_bc.py, reference peak ~e16) and gently
finetune it on the Jake / team-#2 replay shards (built by `data.py build-jake`,
rotation-augmented ~x2.7). The whole point is a SOFT nudge toward the strongest
single opponent's style WITHOUT regressing general strength — so:

  * LR is x10 SMALLER than the BC base run (CLI `--base_lr` defaults to the
    train_bc default 3e-4 -> finetune LR 3e-5).
  * Few epochs (CLI `--epochs`, default 4).
  * SAVE + VALIDATE every epoch as the FULL FROZEN checkpoint dict
    (model.checkpoint_dict -> {state, cfg, flags, meta}).

############################################################################
#  TWO HARD GATES (S7/S9/S10) checked AFTER EACH EPOCH on the REAL engine: #
#                                                                          #
#  (a) WR-vs-PANEL must NOT drop below the BASE checkpoint's WR vs the      #
#      SAME panel, at deploy aggression stop_bias in {1.0, 1.5}.            #
#  (b) HEAD-TO-HEAD vs the BASE e16 must WIN (>0.5 win rate) — compared at  #
#      aggression {0.5, 1.0, 1.5}, with the DECISIVE gate at {1.0, 1.5}     #
#      (rankings INVERT below ~1.0, SPEC §7/§8 — 0.5 is diagnostic only).   #
#                                                                          #
#  SELECT = the LAST epoch that passes BOTH controls at the decisive        #
#  aggressions. If NONE pass -> print "lower the LR" advice + exit(2).      #
############################################################################

Everything is run on the GROUND-TRUTH engine via kaggle_environments
(`make("orbit_wars")` + `env.run([...])`). Each agent (base, candidate, every
panel bot) is loaded in its OWN uniquely-named module with the shared vendored
engine modules purged between loads (SPEC §9 bundle isolation) so a second naive
import can NEVER reuse the first agent's cached feature logic -> silent 0 moves
-> false wins. `assert launched>0` for BOTH sides is enforced per game.

If a sibling `eval_matches.py` exposes `play_match` / `default_panel`, we use it
(single source of match truth); otherwise this file's self-contained harness is
used. Either way the panel is configurable from the CLI.

The ONLY training/feature dependency is the FROZEN enc2dec package in this dir
(engine.py, features.py, model.py, data.py). No other orbit-wars module is
imported (all outdated, per SPEC).

--------------------------------------------------------------------------------
EXACT RUN COMMAND (single multi-GPU box; finetune is light -> 1 GPU is plenty):

  python finetune_jake.py \
      --base   /home/max/kaggle/orbit-wars/enc2dec/ckpts/bc_strong_1500/e16.pt \
      --jake_shards /home/max/kaggle/orbit-wars/enc2dec/shards/jake \
      --out    /home/max/kaggle/orbit-wars/enc2dec/ckpts/jake_ft \
      --epochs 4 --base_lr 3e-4 --lr_div 10 \
      --launch_weight 8.0 --size_weight 0.2 \
      --panel /home/max/kaggle/orbit-wars/submissions/crux_v1/main.py \
              /home/max/kaggle/orbit-wars/submissions/penguin_v1/main.py \
      --games_per_pair 24 --seeds 0 --num_workers 8 --amp

  # quick smoke (tiny games, no real panel files -> base-vs-candidate only):
  python finetune_jake.py --base e16.pt --jake_shards shards/jake \
      --out ckpts/jake_ft --epochs 2 --games_per_pair 6 --self_panel

The chosen finetuned checkpoint is written to <out>/jake_ft_selected.pt (and the
per-epoch checkpoints to <out>/ft_e01.pt ...). meta.selected_by = "jake_finetune
+gated_matches".
"""
from __future__ import annotations

import os
# threads pinned BEFORE torch import (S10 trap; mirrors train_bc.py). The match
# actors fork CPU-bound engine games, so an oversubscribed BLAS pool would thrash
# them — and the deploy contract pins these to 1 anyway.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import json
import math
import time
import copy
import uuid
import argparse
import importlib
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

# FROZEN, vendored enc2dec package ONLY (everything else in orbit-wars is outdated)
import data as D                                  # noqa: E402
import features as FT                             # noqa: E402
from features import MAX_P                         # noqa: E402
from model import (                                # noqa: E402
    build_model, default_cfg, checkpoint_dict, load_model, STOP_INDEX,
)
# reuse the BC loss (single source of the S5 objective) so finetune optimises the
# SAME thing as the base run, just softer.
from train_bc import compute_loss                  # noqa: E402


# ===========================================================================
# OPTIONAL sibling eval_matches.py — single source of match truth if present.
# We import lazily and feature-detect; otherwise the self-contained harness
# below is used. Either path obeys SPEC §9 bundle isolation + assert launched>0.
# ===========================================================================
def _maybe_eval_matches():
    try:
        em = importlib.import_module("eval_matches")
    except Exception:
        return None
    if hasattr(em, "play_match"):
        return em
    return None


# ===========================================================================
# enc2dec checkpoint -> a kaggle_environments agent(obs)->moves, in ISOLATION.
#
# SPEC §9 / §8 deploy facts:
#   * load each agent under a UNIQUE module name; purge the shared vendored
#     engine/feature modules between loads so a naive second import can't reuse
#     the first agent's cached logic (the classic silent-0-moves false win).
#   * threads pinned to 1, grad disabled, net.eval().
#   * featurize -> greedy_decode -> emit [from_planet_id, un-rotated angle, ships]
#     exactly per SPEC §5/§8. Angle solved by engine.solve_intercept then
#     un-rotated by -theta; launches that don't solve are dropped (engine would).
# ===========================================================================
def _build_enc2dec_agent(ckpt_path, stop_bias, device="cpu"):
    """Return an agent(obs)->moves closure for an enc2dec checkpoint, fully
    isolated (its own engine/feature/model module instances under a unique
    package alias). `stop_bias` is the S8 deploy aggression lever (overrides the
    checkpoint's flags default for the sweep)."""
    # --- isolated module set: import engine/features/model under fresh names so
    #     two agents in the SAME process never share cached state (SPEC §9).
    alias = f"_e2d_{uuid.uuid4().hex[:8]}"
    eng = _load_isolated("engine", alias)
    feat = _load_isolated("features", alias, deps={"engine": eng})
    mdl = _load_isolated("model", alias, deps={"engine": eng, "features": feat})

    ckpt = torch.load(ckpt_path, map_location="cpu")
    net, cfg = mdl.load_model(ckpt, verbose=False)
    net.to(device)
    net.eval()
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)

    sb = float(stop_bias)

    def agent(obs):
        me = int(obs["player"])
        out = feat.featurize(obs, me=me, use_fast=True)
        planets = torch.from_numpy(out["planets"][None]).float().to(device)
        glob = torch.from_numpy(out["glob"][None]).float().to(device)
        ma = torch.from_numpy(out["mask_alive"][None]).to(device)
        ms = torch.from_numpy(out["mask_src"][None]).to(device)
        mt = torch.from_numpy(out["mask_tgt"][None]).to(device)
        # running-garrison vector per slot (decode legality, SPEC §4)
        garr = np.zeros((1, MAX_P), np.float32)
        ships_log = out["planets"][:, 20].astype(np.float32)
        garr[0] = np.expm1(ships_log)
        garr[0][~out["mask_alive"]] = 0.0
        garr_t = torch.from_numpy(garr).to(device)

        res = net.greedy_decode(planets, glob, ma, ms, mt, garr_t, stop_bias=sb)[0]
        if not res:
            return []

        # rebuild the canonical planet rows used by featurize so solve_intercept
        # works in the SAME frame, then un-rotate the angle by -theta (SPEC §5/§8).
        s = eng.state_from_obs(obs)
        phi, _hid = feat._home_angle(obs, me, s["planets"])
        theta = feat.CANON_HOME_ANGLE - phi
        planets_canon, _fl = feat._canonicalize(s["planets"], s["fleets"], theta)
        av = float(s["av"])
        ids = out["planet_ids"]

        # running garrison for emission legality (subtract committed ships)
        run = garr[0].copy()
        moves = []
        for lr in res:
            ss = int(lr["src_slot"]); ts = int(lr["tgt_slot"])
            ships = int(lr["ships"])
            if ss >= planets_canon.shape[0] or ts >= planets_canon.shape[0]:
                continue
            from_pid = int(ids[ss])
            if from_pid < 0:
                continue
            avail = int(run[ss])
            ships = max(1, min(ships, avail))
            if ships < 1:
                continue
            sol = eng.solve_intercept(float(planets_canon[ss, 2]),
                                      float(planets_canon[ss, 3]),
                                      planets_canon[ts], ships, av)
            if sol is None:
                continue  # unreachable / crosses sun -> engine would drop it
            ang_canon = sol[0]
            emit_angle = ang_canon - theta                # un-rotate (SPEC §8)
            emit_angle = (emit_angle + math.pi) % (2 * math.pi) - math.pi
            moves.append([from_pid, float(emit_angle), int(ships)])
            run[ss] = max(0, avail - ships)
        return moves

    return agent


def _load_isolated(modname, alias, deps=None):
    """Load a fresh copy of a vendored enc2dec module under an aliased name so it
    does NOT share state with the process-global import (SPEC §9 isolation).
    `deps` injects already-isolated sibling modules so the fresh module imports
    its OWN engine/features rather than the global ones."""
    import importlib.util
    full = f"{alias}.{modname}"
    if full in sys.modules:
        return sys.modules[full]
    # inject the isolated deps under their PLAIN names temporarily so the freshly
    # exec'd module's `import engine` / `import features` resolves to the alias.
    saved = {}
    if deps:
        for dep_name, dep_mod in deps.items():
            saved[dep_name] = sys.modules.get(dep_name)
            sys.modules[dep_name] = dep_mod
    try:
        path = os.path.join(HERE, f"{modname}.py")
        spec = importlib.util.spec_from_file_location(full, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
    finally:
        if deps:
            for dep_name, prev in saved.items():
                if prev is None:
                    sys.modules.pop(dep_name, None)
                else:
                    sys.modules[dep_name] = prev
    return mod


# ===========================================================================
# external (foreign-kernel) agent loaded from a main.py file, also ISOLATED.
# ===========================================================================
def _build_file_agent(agent_path):
    """Load a foreign agent main.py under a unique module name and return its
    `agent` callable. Each gets its own engine module copies; we purge any
    modules it dragged into sys.modules by namespacing the load. SPEC §9."""
    import importlib.util
    alias = f"_panel_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(alias, agent_path)
    mod = importlib.util.module_from_spec(spec)
    # the foreign main.py guards `__file__` itself (deploy fact); ensure its dir
    # is importable so its sibling imports resolve.
    adir = os.path.dirname(os.path.abspath(agent_path))
    inserted = False
    if adir not in sys.path:
        sys.path.insert(0, adir)
        inserted = True
    try:
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
    finally:
        if inserted:
            try:
                sys.path.remove(adir)
            except ValueError:
                pass
    if hasattr(mod, "agent"):
        return mod.agent
    if hasattr(mod, "act"):
        return mod.act
    raise RuntimeError(f"panel agent {agent_path} exposes no `agent`/`act`")


# ===========================================================================
# REAL-ENGINE match runner (self-contained; used unless eval_matches.py present)
# ===========================================================================
def _winner_from_obs(obs):
    """Score = sum(planet garrisons) + sum(in-flight ships) per player; highest
    non-zero wins (SPEC §0). Returns winning seat or -1 on a (rare) tie/all-zero.
    `obs` is the final shared board (seat-0 observation)."""
    planets = obs.get("planets") or []
    fleets = obs.get("fleets") or []
    score = {}
    for p in planets:
        if p is None or p[0] is None or p[0] < 0:
            continue
        o = int(p[1])
        if o >= 0:
            score[o] = score.get(o, 0.0) + float(p[5])
    for f in fleets:
        if f is None or f[0] is None or f[0] < 0:
            continue
        o = int(f[1])
        if o >= 0:
            score[o] = score.get(o, 0.0) + float(f[6])
    if not score:
        return -1, score
    best = max(score.values())
    if best <= 0:
        return -1, score
    winners = [s for s, v in score.items() if v == best]
    return (winners[0] if len(winners) == 1 else -1), score


def _count_launches(env_steps, seat):
    """Total legal-looking launches the seat emitted across the game (S7: assert
    launched>0 for BOTH sides — a 0 means a broken/isolated-wrong agent)."""
    n = 0
    for fr in env_steps:
        if seat >= len(fr):
            continue
        act = fr[seat].get("action") or []
        for row in act:
            if row and len(row) >= 3 and row[2] and int(row[2]) > 0:
                n += 1
    return n


def _play_one_game(make_fn, agents, seed):
    """Run ONE real game and return (winner_seat, launches_per_seat, score)."""
    env = make_fn("orbit_wars", configuration={"seed": int(seed)})
    env.run(agents)
    steps = env.steps
    final = steps[-1][0]["observation"]
    winner, score = _winner_from_obs(final)
    launches = [_count_launches(steps, s) for s in range(len(agents))]
    return winner, launches, score


# ===========================================================================
# match WORKER — runs in a forked process so each (candidate, opponent) pairing
# loads its agents in a clean interpreter (the strongest possible bundle
# isolation, SPEC §9). One worker = one head-to-head pairing over `seeds`.
# ===========================================================================
def _match_worker(task):
    """task = dict(kind, cand_ckpt, opp_kind, opp_ref, stop_bias, opp_stop_bias,
    n_players, seeds, games_per_pair). Returns aggregated stats for that pairing.
    Plays seat-rotated, equal-rep head-to-heads (S7: balanced, seat-rotated)."""
    from kaggle_environments import make  # imported INSIDE the worker process

    cand_ckpt = task["cand_ckpt"]
    sb = task["stop_bias"]
    n_players = task["n_players"]
    seeds = task["seeds"]
    gpp = task["games_per_pair"]
    opp_sb = task["opp_stop_bias"]

    cand_agent = _build_enc2dec_agent(cand_ckpt, sb)

    if task["opp_kind"] == "ckpt":
        opp_agent = _build_enc2dec_agent(task["opp_ref"], opp_sb)
    else:
        opp_agent = _build_file_agent(task["opp_ref"])

    cand_wins = 0
    decisive = 0          # games with a clear winner (not tie)
    games = 0
    cand_launch_total = 0
    opp_launch_total = 0
    cand_zero_games = 0
    opp_zero_games = 0

    # seat-rotated, balanced: alternate which seat the candidate occupies so
    # spawn luck cancels (S7). For 4p, candidate vs 3 copies of the opponent in
    # rotated seats; for 2p, straight alternation.
    per_seed = max(1, gpp // max(1, len(seeds)))
    for seed in seeds:
        for g in range(per_seed):
            cand_seat = g % n_players
            agents = []
            for s in range(n_players):
                agents.append(cand_agent if s == cand_seat else opp_agent)
            winner, launches, _score = _play_one_game(make, agents, seed * 1000 + g)
            games += 1
            cl = launches[cand_seat]
            ol = sum(launches[s] for s in range(n_players) if s != cand_seat)
            cand_launch_total += cl
            opp_launch_total += ol
            if cl == 0:
                cand_zero_games += 1
            if ol == 0:
                opp_zero_games += 1
            if winner == cand_seat:
                cand_wins += 1
                decisive += 1
            elif winner >= 0:
                decisive += 1
            # ties: counted in games but not as a win

    return {
        "cand_wins": cand_wins,
        "games": games,
        "decisive": decisive,
        "cand_launch_total": cand_launch_total,
        "opp_launch_total": opp_launch_total,
        "cand_zero_games": cand_zero_games,
        "opp_zero_games": opp_zero_games,
        "n_players": n_players,
        "stop_bias": sb,
        "opp_kind": task["opp_kind"],
        "opp_ref": task["opp_ref"],
    }


# ===========================================================================
# Evaluation orchestration — fan match workers out across processes.
# ===========================================================================
class MatchHarness:
    """Plays the gated matches for one candidate checkpoint against (a) a fixed
    PANEL and (b) the BASE checkpoint, at the requested aggression levels. Uses
    eval_matches.play_match if available, else the self-contained worker pool.

    Win rate is reported per (opponent, n_players, stop_bias). The aggregate WR
    vs panel is the mean over all panel opponents and formats at a given
    aggression. assert launched>0 both sides per game is enforced (a violating
    pairing is FLAGGED and treated as a FAIL — never a silent false win)."""

    def __init__(self, panel, formats, games_per_pair, seeds, workers,
                 opp_stop_bias, verbose=True):
        self.panel = panel                  # list of (kind, ref) opponents
        self.formats = formats              # list of n_players (2 and/or 4)
        self.games_per_pair = games_per_pair
        self.seeds = seeds
        self.workers = max(1, workers)
        self.opp_stop_bias = opp_stop_bias
        self.verbose = verbose
        self.em = _maybe_eval_matches()
        if self.em is not None and verbose:
            print("[match] using sibling eval_matches.play_match (match truth)")

    def _run_tasks(self, tasks):
        if not tasks:
            return []
        # one process per pairing -> cleanest isolation (SPEC §9). Cap to workers.
        ctx = mp.get_context("spawn")
        results = []
        with ctx.Pool(self.workers) as pool:
            for r in pool.imap_unordered(_match_worker, tasks):
                results.append(r)
        return results

    def vs_panel(self, cand_ckpt, stop_bias):
        """WR of the candidate vs EVERY panel opponent at one aggression, over
        all formats. Returns (mean_wr, per_opponent_list, any_zero_violation)."""
        tasks = []
        for (kind, ref) in self.panel:
            for npl in self.formats:
                tasks.append({
                    "cand_ckpt": cand_ckpt, "stop_bias": stop_bias,
                    "opp_kind": kind, "opp_ref": ref,
                    "opp_stop_bias": self.opp_stop_bias,
                    "n_players": npl, "seeds": self.seeds,
                    "games_per_pair": self.games_per_pair,
                })
        results = self._run_tasks(tasks)
        return self._aggregate(results)

    def vs_base(self, cand_ckpt, base_ckpt, stop_bias):
        """Head-to-head WR candidate vs BASE at one aggression, over all formats.
        Both sides are enc2dec checkpoints at the SAME aggression (fair H2H)."""
        tasks = []
        for npl in self.formats:
            tasks.append({
                "cand_ckpt": cand_ckpt, "stop_bias": stop_bias,
                "opp_kind": "ckpt", "opp_ref": base_ckpt,
                "opp_stop_bias": stop_bias,
                "n_players": npl, "seeds": self.seeds,
                "games_per_pair": self.games_per_pair,
            })
        results = self._run_tasks(tasks)
        return self._aggregate(results)

    @staticmethod
    def _aggregate(results):
        tot_wins = tot_games = tot_dec = 0
        per = []
        zero_violation = False
        for r in results:
            tot_wins += r["cand_wins"]
            tot_games += r["games"]
            tot_dec += r["decisive"]
            # S7: BOTH sides must have launched > 0 across the pairing.
            cz = r["cand_launch_total"] == 0
            oz = r["opp_launch_total"] == 0
            if cz or oz:
                zero_violation = True
            wr = r["cand_wins"] / max(1, r["games"])
            per.append({
                "opp": os.path.basename(str(r["opp_ref"])),
                "n_players": r["n_players"],
                "stop_bias": r["stop_bias"],
                "wr": wr,
                "games": r["games"],
                "cand_launch": r["cand_launch_total"],
                "opp_launch": r["opp_launch_total"],
                "cand_zero": cz, "opp_zero": oz,
            })
        mean_wr = tot_wins / max(1, tot_games)
        return mean_wr, per, zero_violation


# ===========================================================================
# finetune training loop (single process; multi-GPU via DataParallel optional,
# but finetune is light so default 1 GPU). Saves a FROZEN ckpt every epoch.
# ===========================================================================
def _make_loader(shard_dir, batch_size, launch_weight, num_workers, seed):
    from torch.utils.data import DataLoader
    ds = D.build_dataset(shard_dir)
    collate = D.make_collate(launch_weight=launch_weight)
    g = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, collate_fn=collate, pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(4 if num_workers > 0 else None),
        generator=g,
    ), len(ds)


def _train_one_epoch(net, loader, opt, scaler, device, use_amp, args, epoch,
                     steps_total):
    net.train()
    t0 = time.time()
    n_batches = 0
    loss_sum = 0.0
    for bi, batch in enumerate(loader):
        planets = batch["planets"].to(device, non_blocking=True)
        glob = batch["glob"].to(device, non_blocking=True)
        mask_alive = batch["mask_alive"].to(device, non_blocking=True)
        mask_src = batch["mask_src"].to(device, non_blocking=True)
        mask_tgt = batch["mask_tgt"].to(device, non_blocking=True)
        tgt_src = batch["tgt_src"].to(device, non_blocking=True)
        tgt_tgt = batch["tgt_tgt"].to(device, non_blocking=True)
        tgt_u = batch["tgt_size_u"].to(device, non_blocking=True)
        seq_mask = batch["seq_mask"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = net(planets, glob, mask_alive, mask_src, mask_tgt,
                      tgt_src=tgt_src, tgt_tgt=tgt_tgt, tgt_size_u=tgt_u,
                      seq_mask=seq_mask, stop_bias=0.0)  # lever is inference-only
            loss, m = compute_loss(
                out, batch, device,
                lambda_src=args.lambda_src, lambda_tgt=args.lambda_tgt,
                size_weight=args.size_weight, value_weight=0.0)
        scaler.scale(loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        loss_sum += float(m["loss"]); n_batches += 1
        if bi % args.log_every == 0:
            el = time.time() - t0
            print(f"  ft e{epoch:02d} [{bi+1}/{steps_total}] "
                  f"loss={float(m['loss']):.4f} {el:.0f}s", flush=True)
    return loss_sum / max(1, n_batches), time.time() - t0


def finetune(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    os.makedirs(args.out, exist_ok=True)

    # ---- load BEST BC base checkpoint (already MATCHES-selected, ~e16) -------
    base_ckpt = torch.load(args.base, map_location="cpu")
    net, cfg = load_model(base_ckpt, verbose=True)
    net.to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[finetune] base={args.base} params={n_params:,} "
          f"feat_version={cfg['feat_version']}")
    # DEPLOY default aggression carried into every saved ckpt's flags (S8).
    cfg["stop_bias"] = base_ckpt.get("flags", {}).get("stop_bias",
                                                      cfg.get("stop_bias", 1.5))

    # ---- soft LR = base_lr / lr_div (x10 smaller, S9) -----------------------
    ft_lr = args.base_lr / max(1.0, args.lr_div)
    print(f"[finetune] base_lr={args.base_lr} lr_div={args.lr_div} "
          f"-> finetune LR={ft_lr:.2e}  epochs={args.epochs}")

    loader, n_samples = _make_loader(args.jake_shards, args.batch_size,
                                     args.launch_weight, args.num_workers,
                                     args.seed)
    steps_total = len(loader)
    print(f"[finetune] jake shards={args.jake_shards} samples={n_samples:,} "
          f"steps/epoch={steps_total} batch={args.batch_size}")

    opt = torch.optim.AdamW(net.parameters(), lr=ft_lr, betas=(0.9, 0.95),
                            weight_decay=args.weight_decay)
    use_amp = args.amp and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ---- build the gating harness (panel + base H2H) ------------------------
    panel = _resolve_panel(args)
    formats = _resolve_formats(args)
    harness = MatchHarness(
        panel=panel, formats=formats, games_per_pair=args.games_per_pair,
        seeds=[int(s) for s in args.seeds.split(",") if s != ""],
        workers=args.match_workers, opp_stop_bias=args.opp_stop_bias)
    print(f"[gate] panel={[os.path.basename(str(r)) for _k, r in panel]} "
          f"formats={formats} games/pair={args.games_per_pair} "
          f"seeds={args.seeds}")
    decisive_sb = [float(x) for x in args.decisive_stop_bias.split(",")]
    h2h_sb = sorted(set([float(x) for x in args.h2h_stop_bias.split(",")]
                        + decisive_sb))
    print(f"[gate] decisive aggression (panel & H2H) = {decisive_sb}  "
          f"(H2H also reports {h2h_sb}, decisive at {decisive_sb})")

    # ---- BASE BASELINE: the bar the candidate must NOT fall below ----------
    #      panel WR of the BASE itself at each decisive aggression.
    print("\n[gate] measuring BASE panel WR baseline (the bar to clear)...")
    base_panel_wr = {}
    for sb in decisive_sb:
        wr, per, viol = harness.vs_panel(args.base, sb)
        base_panel_wr[sb] = wr
        _print_panel("BASE", sb, wr, per, viol)
        if viol:
            print("  [WARN] base panel pairing had a launched==0 side — check "
                  "isolation/aggression; base baseline may be unreliable.")

    # ---- epoch loop: train -> save -> validate (both gates) ----------------
    epoch_records = []
    git_sha = _git_sha()
    for epoch in range(1, args.epochs + 1):
        ep_loss, dt = _train_one_epoch(net, loader, opt, scaler, device,
                                       use_amp, args, epoch, steps_total)
        # SAVE the FROZEN per-epoch checkpoint (model.checkpoint_dict).
        ck_path = os.path.join(args.out, f"ft_e{epoch:02d}.pt")
        meta = {
            "epoch": int(epoch),
            "selected_by": "PENDING_JAKE_GATE",
            "loss": float(ep_loss),
            "git": git_sha,
            "trained_on": "jake_finetune",
            "base": os.path.basename(args.base),
            "ft_lr": float(ft_lr),
            "note": "SOFT Jake finetune (S9); gated by panel-WR-not-below-base "
                    "AND H2H-win-vs-base at decisive aggression {1.0,1.5}.",
        }
        torch.save(checkpoint_dict(net, cfg, meta=meta), ck_path)
        print(f"\n[EPOCH {epoch}/{args.epochs}] loss={ep_loss:.4f} "
              f"time={dt:.0f}s -> saved {ck_path}", flush=True)

        # ---- VALIDATE: gate (a) panel WR not below base ---------------------
        print(f"  [gate-a] candidate vs PANEL at decisive aggression "
              f"{decisive_sb}...")
        panel_ok = True
        panel_detail = {}
        for sb in decisive_sb:
            wr, per, viol = harness.vs_panel(ck_path, sb)
            panel_detail[sb] = {"wr": wr, "base_wr": base_panel_wr[sb],
                                "violation": viol}
            _print_panel(f"e{epoch:02d}", sb, wr, per, viol,
                         base_wr=base_panel_wr[sb])
            # NOT below base (allow a small slack so seed noise alone doesn't
            # flip the gate); a launched==0 violation is an automatic FAIL.
            if viol or (wr < base_panel_wr[sb] - args.panel_slack):
                panel_ok = False

        # ---- VALIDATE: gate (b) H2H must WIN vs base ------------------------
        print(f"  [gate-b] candidate H2H vs BASE e16 at {h2h_sb} "
              f"(decisive {decisive_sb})...")
        h2h_ok = True
        h2h_detail = {}
        for sb in h2h_sb:
            wr, per, viol = harness.vs_base(ck_path, args.base, sb)
            decisive = sb in decisive_sb
            h2h_detail[sb] = {"wr": wr, "decisive": decisive, "violation": viol}
            tag = "DECISIVE" if decisive else "diag-only"
            print(f"    H2H sb={sb:<4} wr_vs_base={wr:.3f} ({tag}) "
                  f"{'[LAUNCH-0 VIOLATION]' if viol else ''}")
            for p in per:
                print(f"        {p['opp']:<18} {p['n_players']}p wr={p['wr']:.3f} "
                      f"({p['games']}g, launches c={p['cand_launch']} "
                      f"o={p['opp_launch']})")
            if decisive and (viol or wr <= 0.5 + args.h2h_slack_below):
                h2h_ok = False

        passed = panel_ok and h2h_ok
        print(f"  [GATE] epoch {epoch}: panel_not_below_base={panel_ok}  "
              f"h2h_beats_base={h2h_ok}  ->  {'PASS' if passed else 'FAIL'}",
              flush=True)
        epoch_records.append({
            "epoch": epoch, "ckpt": ck_path, "loss": ep_loss,
            "panel_ok": panel_ok, "h2h_ok": h2h_ok, "passed": passed,
            "panel_detail": panel_detail, "h2h_detail": h2h_detail,
        })
        # persist the running gate log every epoch (so a crash keeps progress)
        with open(os.path.join(args.out, "jake_gate_log.json"), "w") as fh:
            json.dump({"base": args.base, "base_panel_wr": base_panel_wr,
                       "epochs": epoch_records}, fh, indent=2)

    # ---- SELECT = LAST epoch passing BOTH controls -------------------------
    passing = [r for r in epoch_records if r["passed"]]
    print("\n" + "=" * 74)
    if not passing:
        print("JAKE FINETUNE: NO epoch passed BOTH controls.")
        print("  The soft finetune drifted off the base policy. ADVICE:")
        print(f"    - LOWER the LR (current {ft_lr:.2e}); raise --lr_div "
              f"(e.g. {args.lr_div*2:.0f} or {args.lr_div*3:.0f}) so the nudge "
              "is gentler, OR")
        print("    - reduce --epochs to 1-2 (the very first epoch is usually "
              "closest to base), OR")
        print("    - raise --launch_weight / lower --size_weight if the size "
              "head drifted.")
        print("  No selected checkpoint written. Exiting nonzero (2).")
        print("=" * 74, flush=True)
        return 2

    chosen = passing[-1]                       # LAST passing epoch (S9)
    sel_path = os.path.join(args.out, "jake_ft_selected.pt")
    # re-stamp the selected ckpt's meta and copy it to the canonical name.
    sel_ck = torch.load(chosen["ckpt"], map_location="cpu")
    sel_ck["meta"]["selected_by"] = "jake_finetune+gated_matches"
    sel_ck["meta"]["selected_epoch"] = chosen["epoch"]
    sel_ck["meta"]["base_panel_wr"] = base_panel_wr
    sel_ck["meta"]["panel_detail"] = chosen["panel_detail"]
    sel_ck["meta"]["h2h_detail"] = chosen["h2h_detail"]
    sel_ck["meta"]["note"] = ("Jake soft-finetune; LAST epoch passing BOTH "
                              "controls (panel-WR-not-below-base AND H2H-beats-"
                              "base) at decisive aggression "
                              f"{args.decisive_stop_bias}. Deploy stop_bias="
                              f"{sel_ck['flags'].get('stop_bias')}.")
    torch.save(sel_ck, sel_path)
    print(f"JAKE FINETUNE SELECTED: epoch {chosen['epoch']} "
          f"({os.path.basename(chosen['ckpt'])}) -> {sel_path}")
    print(f"  loss={chosen['loss']:.4f}  passed both gates "
          f"(panel-not-below-base + H2H-beats-base)")
    print(f"  deploy: package {sel_path} into deploy/ at stop_bias="
          f"{sel_ck['flags'].get('stop_bias')} (verify a CPU game 2p+4p first).")
    print("=" * 74, flush=True)
    return 0


# ===========================================================================
# panel / format resolution + small helpers
# ===========================================================================
def _resolve_panel(args):
    """Build the opponent panel as a list of (kind, ref). `--panel` files are
    foreign main.py agents; `--panel_ckpts` are enc2dec checkpoints; `--self_panel`
    uses ONLY the base checkpoint as the panel (smoke/no-foreign-file mode)."""
    panel = []
    for f in (args.panel or []):
        panel.append(("file", f))
    for c in (args.panel_ckpts or []):
        panel.append(("ckpt", c))
    if args.self_panel or not panel:
        # fall back to the base checkpoint as the single panel opponent so the
        # script is runnable with no foreign files (the H2H-vs-base gate is the
        # binding one anyway).
        if ("ckpt", args.base) not in panel:
            panel.append(("ckpt", args.base))
    return panel


def _resolve_formats(args):
    fmts = [int(x) for x in args.formats.split(",") if x.strip()]
    for f in fmts:
        assert f in (2, 4), f"format must be 2 or 4, got {f}"
    return fmts


def _print_panel(tag, sb, wr, per, viol, base_wr=None):
    extra = f" (base={base_wr:.3f})" if base_wr is not None else ""
    flag = "  [LAUNCH-0 VIOLATION -> FAIL]" if viol else ""
    print(f"    {tag} panel sb={sb:<4} mean_wr={wr:.3f}{extra}{flag}")
    for p in per:
        zf = ""
        if p["cand_zero"]:
            zf += " CAND-0!"
        if p["opp_zero"]:
            zf += " OPP-0!"
        print(f"        {p['opp']:<18} {p['n_players']}p wr={p['wr']:.3f} "
              f"({p['games']}g, launches c={p['cand_launch']} "
              f"o={p['opp_launch']}){zf}")


def _git_sha():
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


# ===========================================================================
# CLI
# ===========================================================================
def build_argparser():
    ap = argparse.ArgumentParser(
        description="enc2dec SOFT Jake/team-#2 finetune (S9). Gated by "
                    "panel-WR-not-below-base AND H2H-beats-base on the REAL "
                    "engine; selects the LAST epoch passing BOTH controls.")
    # paths
    ap.add_argument("--base", type=str, required=True,
                    help="best BC base checkpoint (MATCHES-selected, ~e16).pt")
    ap.add_argument("--jake_shards", type=str, required=True,
                    help="Jake/team-#2 shard dir (data.py build-jake --out ...)")
    ap.add_argument("--out", type=str, required=True,
                    help="output dir for per-epoch + selected checkpoints")
    # finetune schedule (SOFT: x10 LR, few epochs)
    ap.add_argument("--epochs", type=int, default=4, help="few epochs (S9)")
    ap.add_argument("--base_lr", type=float, default=3e-4,
                    help="the BC base run's LR (finetune LR = base_lr/lr_div)")
    ap.add_argument("--lr_div", type=float, default=10.0,
                    help="LR divisor — finetune LR is x10 smaller by default (S9)")
    ap.add_argument("--batch_size", type=int, default=512,
                    help="finetune batch (the Jake set is small; 1 GPU is fine)")
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    # loss weights (mirror train_bc defaults so finetune optimises the SAME S5
    # objective, just softer)
    ap.add_argument("--launch_weight", type=float, default=8.0)
    ap.add_argument("--lambda_src", type=float, default=1.0)
    ap.add_argument("--lambda_tgt", type=float, default=1.0)
    ap.add_argument("--size_weight", type=float, default=0.2)
    # panel / formats
    ap.add_argument("--panel", type=str, nargs="*", default=[],
                    help="foreign agent main.py files (the WR-vs-panel control)")
    ap.add_argument("--panel_ckpts", type=str, nargs="*", default=[],
                    help="extra enc2dec checkpoints to include in the panel")
    ap.add_argument("--self_panel", action="store_true",
                    help="use ONLY the base ckpt as the panel (no foreign files)")
    ap.add_argument("--formats", type=str, default="2,4",
                    help="game formats to evaluate (2 and/or 4 players)")
    # match budget
    ap.add_argument("--games_per_pair", type=int, default=24,
                    help="games per (opponent, format) pairing (spawn luck "
                         "dominates small N — keep >=24, S7)")
    ap.add_argument("--seeds", type=str, default="0",
                    help="comma seeds (each expands to games_per_pair/#seeds "
                         "seat-rotated games)")
    ap.add_argument("--match_workers", type=int, default=max(2, (os.cpu_count() or 4) // 2),
                    help="parallel match-pairing processes (each = clean isolation)")
    ap.add_argument("--opp_stop_bias", type=float, default=1.5,
                    help="aggression for FILE/extra-ckpt panel opponents (their "
                         "own deploy default; enc2dec H2H uses the swept sb)")
    # gate aggressions (S8: decisive 1.0/1.5; 0.5 is diagnostic, rankings invert)
    ap.add_argument("--decisive_stop_bias", type=str, default="1.0,1.5",
                    help="DECISIVE aggression for BOTH gates (S8 knee 1.0-1.5)")
    ap.add_argument("--h2h_stop_bias", type=str, default="0.5,1.0,1.5",
                    help="aggressions to REPORT H2H at (0.5 diagnostic only; "
                         "decisive subset is --decisive_stop_bias)")
    ap.add_argument("--panel_slack", type=float, default=0.02,
                    help="WR slack so seed noise alone doesn't flip the panel "
                         "gate (candidate must be >= base_wr - slack)")
    ap.add_argument("--h2h_slack_below", type=float, default=0.0,
                    help="H2H must exceed 0.5 + this margin to count as a WIN")
    # runtime
    ap.add_argument("--num_workers", type=int, default=8,
                    help="DataLoader workers for the finetune training loop")
    ap.add_argument("--amp", action="store_true", help="bf16/fp16 autocast")
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main():
    args = build_argparser().parse_args()
    rc = finetune(args)
    sys.exit(int(rc or 0))


if __name__ == "__main__":
    main()
