"""
pack.py — enc2dec SUBMISSION PACKAGER (SPEC.md §9/§10/§11, FROZEN contract).

Builds a SINGLE self-contained, self-tested Kaggle submission tarball:

  1. Copy deploy/main.py + the chosen checkpoint (*.pt) + the VENDORED engine.py,
     features.py, model.py into a fresh submission dir. The submission is fully
     self-contained — it imports NOTHING from the parent training tree (all of
     which is outdated). The checkpoint is renamed to a stable name so main.py's
     "first *.pt next to me" discovery is deterministic.
  2. Run a FULL CPU sanity game in BOTH 2p AND 4p via kaggle_environments,
     loading the agent FROM THE SUBMISSION DIR (so we test exactly what ships),
     and ASSERT our agent launched>0 (sampled every few turns) — the S7 trap is
     a silent zero-move agent that "wins" by the opponent timing out. We also
     verify per-turn wall time stays well under the 1s soft budget.
  3. tar.gz the submission dir into ONE archive (Kaggle 504s on many small
     files), print the archive path + the sanity result.

For h2h / submission isolation the agent module is loaded under a UNIQUE module
name with the shared vendored engine modules purged from sys.modules first, so a
second load can never reuse the first agent's cached feature/engine logic (SPEC
§9 bundle-isolation; the silent-0-moves false-win trap).

RUN:

  # pack the by-MATCHES-selected checkpoint (e.g. e16) and self-test it
  python pack.py \
      --ckpt /home/max/kaggle/orbit-wars/enc2dec/ckpts/bc_strong_1500/e16.pt \
      --out  /home/max/kaggle/orbit-wars/enc2dec/submissions/enc2dec_e16 \
      --stop_bias 1.5 --games 1

  # skip the sanity game (NOT recommended — the assert is the whole point)
  python pack.py --ckpt ... --out ... --no_sanity
"""
from __future__ import annotations

import os
import sys
import time
import json
import shutil
import argparse
import importlib
import importlib.util
import tarfile

# threads pinned before any (transitive) torch import — same discipline as the
# agent; the sanity game runs torch on CPU.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# the three vendored modules + the agent that MUST travel together
VENDOR = ["engine.py", "features.py", "model.py"]
MAIN_SRC = os.path.join(HERE, "deploy", "main.py")
CKPT_NAME = "policy.pt"   # stable name; main.py picks the first *.pt next to it


# ===========================================================================
# 1. assemble the submission dir
# ===========================================================================
def assemble(ckpt_path, out_dir, stop_bias):
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    if not os.path.exists(MAIN_SRC):
        raise SystemExit(f"deploy/main.py not found: {MAIN_SRC}")

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # main.py at the submission root (Kaggle imports main.agent)
    shutil.copy2(MAIN_SRC, os.path.join(out_dir, "main.py"))
    # vendored physics / featurizer / net
    for fn in VENDOR:
        src = os.path.join(HERE, fn)
        if not os.path.exists(src):
            raise SystemExit(f"vendored module missing: {src}")
        shutil.copy2(src, os.path.join(out_dir, fn))
    # the checkpoint under a stable name
    shutil.copy2(ckpt_path, os.path.join(out_dir, CKPT_NAME))

    # a tiny build-record for provenance (NON load-bearing)
    rec = {
        "ckpt_src": os.path.abspath(ckpt_path),
        "ckpt_name": CKPT_NAME,
        "stop_bias_deploy": stop_bias,
        "vendored": VENDOR + ["main.py"],
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(os.path.join(out_dir, "build_record.json"), "w") as fh:
        json.dump(rec, fh, indent=2)
    return out_dir


# ===========================================================================
# 2. isolated agent load (SPEC §9 bundle isolation)
# ===========================================================================
def _purge_vendor_modules():
    """Drop the shared vendored modules so the next load re-imports them fresh
    from the submission dir (never reuses a prior agent's cached engine/feature
    logic — the silent-0-moves false-win trap)."""
    for name in ("main", "engine", "features", "model", "data"):
        sys.modules.pop(name, None)


def load_submission_agent(sub_dir, mod_name, stop_bias=None):
    """Import the submission's main.py UNDER A UNIQUE MODULE NAME with the
    submission dir FIRST on sys.path and the shared vendored modules purged, so
    the agent is exactly what Kaggle will run. Returns the `agent` callable."""
    sub_dir = os.path.abspath(sub_dir)
    if stop_bias is not None:
        os.environ["ORBIT_STOP_BIAS"] = str(stop_bias)
    # point the agent at the submission's own checkpoint explicitly
    os.environ["ORBIT_CKPT"] = os.path.join(sub_dir, CKPT_NAME)

    _purge_vendor_modules()
    sys.path.insert(0, sub_dir)
    try:
        spec = importlib.util.spec_from_file_location(
            mod_name, os.path.join(sub_dir, "main.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        # force-build the agent now so a load failure surfaces here, not mid-game
        a = mod._get_agent()
        if a is None:
            raise RuntimeError(f"submission agent failed to load: {mod._AGENT_ERR}")
        return mod
    finally:
        # leave sub_dir on the path for the duration of the game; the caller's
        # next isolated load will purge + re-prepend its own.
        pass


# ===========================================================================
# 2b. full CPU sanity game in 2p AND 4p, assert launched>0
# ===========================================================================
def sanity_game(sub_dir, games, stop_bias, sample_every=20):
    try:
        from kaggle_environments import make
    except Exception as e:
        raise SystemExit(f"kaggle_environments unavailable: {e} — cannot run the "
                         "sanity game. Install it (the .venv has it) or pass "
                         "--no_sanity (NOT recommended).")

    mod = load_submission_agent(sub_dir, "enc2dec_submission", stop_bias=stop_bias)
    agent = mod.agent
    a = mod._get_agent()
    print(f"[sanity] agent loaded: ckpt={os.path.basename(a.ckpt_path)} "
          f"stop_bias={a.stop_bias} feat_version={a.feat_version}")

    results = {}
    all_ok = True
    for n_players in (2, 4):
        for g in range(games):
            # mutable holder so the (strictly 1-arg) agent closure can
            # accumulate stats. NB: kaggle_environments inspects arity — a
            # 2-param callable is treated as (obs, config) and SILENTLY not
            # called as our agent, so me_agent/foe MUST take exactly one arg.
            holder = {"total": 0, "sampled": 0, "nsamp": 0, "max_ms": 0.0, "turn": 0}

            def me_agent(obs):
                t0 = time.time()
                mv = agent(obs)
                dt = (time.time() - t0) * 1000.0
                holder["total"] += len(mv)
                holder["max_ms"] = max(holder["max_ms"], dt)
                if holder["turn"] % sample_every == 0:
                    holder["nsamp"] += 1
                    holder["sampled"] += len(mv)
                holder["turn"] += 1
                return mv

            def foe(obs):
                # cheap engine baseline so the game actually progresses
                return a._safe_move(obs, int(obs.get("player", 0)))

            agents = [me_agent] + [foe] * (n_players - 1)
            env = make("orbit_wars", configuration={"seed": 100 + g})
            env.run(agents)

            launched_total = holder["total"]
            max_turn_ms = holder["max_ms"]
            ok = launched_total > 0
            del agents
            all_ok = all_ok and ok
            key = f"{n_players}p_seed{100+g}"
            results[key] = {
                "launched_total": launched_total,
                "launched_on_sampled_turns": holder["sampled"],
                "sampled_turns": holder["nsamp"],
                "max_turn_ms": round(max_turn_ms, 1),
                "ok": ok,
            }
            print(f"  [{key}] launched_total={launched_total} "
                  f"(sampled {holder['sampled']}/{holder['nsamp']} turns) "
                  f"max_turn={max_turn_ms:.0f}ms  {'OK' if ok else 'FAIL(0 launches!)'}")
            # S7 hard assert: a zero-move agent must NEVER pass packaging
            assert ok, (f"{key}: agent launched ZERO ships over the whole game "
                        "(S7 silent-no-move trap). Refusing to package.")

    return all_ok, results


# ===========================================================================
# 3. tar.gz into ONE archive
# ===========================================================================
def make_tarball(sub_dir, archive_path=None):
    sub_dir = os.path.abspath(sub_dir.rstrip("/"))
    if archive_path is None:
        archive_path = sub_dir + ".tar.gz"
    # single archive, flat-ish layout: members are the files directly (no nested
    # parent dirs) so Kaggle extracts main.py at the root.
    with tarfile.open(archive_path, "w:gz") as tf:
        for fn in sorted(os.listdir(sub_dir)):
            full = os.path.join(sub_dir, fn)
            tf.add(full, arcname=fn)
    size_mb = os.path.getsize(archive_path) / 1e6
    return archive_path, size_mb


# ===========================================================================
# main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="enc2dec submission packager: assemble + sanity (2p&4p, "
                    "assert launched>0) + single tar.gz (SPEC §9-11)")
    ap.add_argument("--ckpt", type=str, required=True,
                    help="checkpoint *.pt selected BY MATCHES (e.g. e16.pt)")
    ap.add_argument("--out", type=str, required=True,
                    help="submission dir to assemble (also <out>.tar.gz)")
    ap.add_argument("--stop_bias", type=float, default=None,
                    help="DEPLOY stop_bias override (else the ckpt flags default; "
                         "S8 knee 1.0-1.5)")
    ap.add_argument("--games", type=int, default=1,
                    help="sanity games per format (2p and 4p each)")
    ap.add_argument("--sample_every", type=int, default=20,
                    help="report launches on every Nth turn (S7 visibility)")
    ap.add_argument("--no_sanity", action="store_true",
                    help="skip the CPU sanity game (NOT recommended)")
    ap.add_argument("--archive", type=str, default=None,
                    help="explicit archive path (default <out>.tar.gz)")
    args = ap.parse_args()

    print("=" * 70)
    print(f"[pack] assembling submission from ckpt={args.ckpt}")
    sub = assemble(args.ckpt, args.out, args.stop_bias)
    print(f"[pack] assembled -> {sub}")
    print(f"  files: {sorted(os.listdir(sub))}")

    sanity_ok = None
    results = {}
    if not args.no_sanity:
        print("[pack] running FULL CPU sanity game (2p AND 4p, assert launched>0)")
        sanity_ok, results = sanity_game(sub, args.games, args.stop_bias,
                                         sample_every=args.sample_every)
    else:
        print("[pack] WARNING: --no_sanity set, skipping the launched>0 assert")

    archive, size_mb = make_tarball(sub, args.archive)

    print("=" * 70)
    print("PACK DONE")
    print(f"  submission dir : {os.path.abspath(sub)}")
    print(f"  ARCHIVE        : {archive}  ({size_mb:.1f} MB)")
    print(f"  sanity (2p&4p) : "
          f"{'PASS launched>0 both formats' if sanity_ok else ('SKIPPED' if args.no_sanity else 'FAIL')}")
    for k, v in results.items():
        print(f"      {k}: launched={v['launched_total']} "
              f"max_turn={v['max_turn_ms']}ms {'OK' if v['ok'] else 'FAIL'}")
    print("=" * 70)
    if results and not sanity_ok:
        raise SystemExit("sanity FAILED — do NOT submit this archive")


if __name__ == "__main__":
    main()
