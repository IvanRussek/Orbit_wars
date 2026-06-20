"""Build padded BC training shards from raw replays.

Streams replays -> per-(turn,seat) entity-token features + per-source labels,
splits train/val by GAME (file) to avoid leaking correlated consecutive turns,
and saves compressed npz. Rating is stored per sample so the rating threshold
becomes a train-time knob (no re-featurising to sweep it).

Run in the base conda env (needs nothing but numpy + repo):
    python -m replikeit.sv.dataset --max-files 0 --val-frac 0.06 --min-rating 0
"""
from __future__ import annotations

import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np

from .parse import iter_replay
from .features import featurize, P_MAX, DP, DG
from .labels import make_labels
from .ratings import load_ratings

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
RAW = os.path.join(DATA, "replays", "raw")
OUT = os.path.join(DATA, "bc")

_RATINGS = {}


def _worker(args):
    path, min_rating, min_step = args
    out = {k: [] for k in ("tokens", "pmask", "smask", "gvec", "tgt", "frac",
                           "won", "rating", "pc", "step")}
    try:
        for s in iter_replay(path, ratings=_RATINGS, winners_only=True,
                             min_rating=min_rating, min_step=min_step):
            try:
                ft = featurize(s.obs, s.seat, s.pc)
                if not ft["smask"].any():
                    continue
                tgt, frac, st = make_labels(s.obs, s.action, s.seat,
                                            ft["pid"], ft["smask"], ft["tmask"])
                out["tokens"].append(ft["tokens"].astype(np.float16))
                out["pmask"].append(ft["pmask"])
                out["smask"].append(ft["smask"])
                out["gvec"].append(ft["gvec"].astype(np.float16))
                out["tgt"].append(tgt.astype(np.int16))
                out["frac"].append(frac.astype(np.float16))
                out["won"].append(np.int8(s.won))
                out["rating"].append(np.float16(s.rating if s.rating == s.rating else 0.0))
                out["pc"].append(np.int8(s.pc))
                out["step"].append(np.int16(min(s.step, 32760)))
            except Exception:
                continue   # malformed sample -> skip
    except Exception:
        pass               # generator crashed on a malformed episode/file -> keep what we have
    if not out["tokens"]:
        return None
    return {
        "tokens": np.stack(out["tokens"]),
        "pmask": np.stack(out["pmask"]),
        "smask": np.stack(out["smask"]),
        "gvec": np.stack(out["gvec"]),
        "tgt": np.stack(out["tgt"]),
        "frac": np.stack(out["frac"]),
        "won": np.array(out["won"], np.int8),
        "rating": np.array(out["rating"], np.float16),
        "pc": np.array(out["pc"], np.int8),
        "step": np.array(out["step"], np.int16),
    }


def _init(ratings):
    global _RATINGS
    _RATINGS = ratings


def _concat(parts):
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-files", type=int, default=0, help="0 = all")
    ap.add_argument("--val-frac", type=float, default=0.06)
    ap.add_argument("--min-rating", type=float, default=0.0)
    ap.add_argument("--min-step", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(RAW, "*", "*.json")))
    if args.max_files:
        files = files[:args.max_files]
    print(f"[ds] {len(files)} replay files")
    ratings = load_ratings()

    # split by game: deterministic hash on filename
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(files))
    n_val = int(len(files) * args.val_frac)
    val_idx = set(perm[:n_val].tolist())
    train_f = [f for i, f in enumerate(files) if i not in val_idx]
    val_f = [f for i, f in enumerate(files) if i in val_idx]
    print(f"[ds] train games={len(train_f)} val games={len(val_f)}")

    os.makedirs(OUT, exist_ok=True)
    for name, fl in (("train", train_f), ("val", val_f)):
        jobs = [(f, args.min_rating, args.min_step) for f in fl]
        parts = []
        with Pool(args.workers, initializer=_init, initargs=(ratings,)) as pool:
            for i, r in enumerate(pool.imap_unordered(_worker, jobs, chunksize=4)):
                if r is not None:
                    parts.append(r)
                if (i + 1) % 100 == 0:
                    print(f"[ds:{name}] {i+1}/{len(jobs)} files")
        if not parts:
            print(f"[ds:{name}] no samples")
            continue
        data = _concat(parts)
        path = os.path.join(OUT, f"{name}_{args.tag}.npz")
        np.savez(path, **data)
        n = len(data["won"])
        lr = ((data["tgt"] >= 0) & (data["tgt"] < P_MAX)).sum() / max(1, data["smask"].sum())
        print(f"[ds:{name}] saved {path}  samples={n}  launch-rate={lr:.3f}  "
              f"size={os.path.getsize(path)/1e6:.0f}MB  DP={DP} DG={DG}")


if __name__ == "__main__":
    main()
