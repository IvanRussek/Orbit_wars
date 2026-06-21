"""Build RELATIONAL BC shards (relfeat) from raw replays — same as dataset.py but stores
the edge[P,P,DE] matrix, node_extra[P,DNX] and fleets[P,K,DF] alongside the base token/labels.

Storage note: edge is the heavy field (~P*P*DE*2 bytes ~ 22KB/state). Use --max-files /
--min-rating to build a FOCUSED high-quality dataset; relfeat is ~12ms/state so building
is fast, storage is the cost.

  python -m replikeit.sv.reldataset --tag relv1 --min-rating 1300 --workers 12
"""
from __future__ import annotations
import argparse, glob, os
from multiprocessing import Pool
import numpy as np

from .parse import iter_replay
from .relfeat import featurize_rel
from .features import P_MAX
from .labels import make_labels
from .ratings import load_ratings

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
RAW = os.path.join(DATA, "replays", "raw")
OUT = os.path.join(DATA, "bc")
_RATINGS = {}
KEYS = ("tokens", "node_extra", "edge", "fleets", "pmask", "smask", "gvec",
        "tgt", "frac", "won", "rating", "pc", "step")


def _worker(args):
    path, min_rating, min_step = args
    out = {k: [] for k in KEYS}
    try:
        for s in iter_replay(path, ratings=_RATINGS, winners_only=True,
                             min_rating=min_rating, min_step=min_step):
            try:
                ft = featurize_rel(s.obs, s.seat, s.pc)
                if not ft["smask"].any():
                    continue
                tgt, frac, st = make_labels(s.obs, s.action, s.seat, ft["pid"], ft["smask"], ft["tmask"])
                out["tokens"].append(ft["tokens"].astype(np.float16))
                out["node_extra"].append(ft["node_extra"].astype(np.float16))
                out["edge"].append(ft["edge"].astype(np.float16))
                out["fleets"].append(ft["fleets"].astype(np.float16))
                out["pmask"].append(ft["pmask"]); out["smask"].append(ft["smask"])
                out["gvec"].append(ft["gvec"].astype(np.float16))
                out["tgt"].append(tgt.astype(np.int16)); out["frac"].append(frac.astype(np.float16))
                out["won"].append(np.int8(s.won))
                out["rating"].append(np.float16(s.rating if s.rating == s.rating else 0.0))
                out["pc"].append(np.int8(s.pc)); out["step"].append(np.int16(min(s.step, 32760)))
            except Exception:
                continue
    except Exception:
        pass
    if not out["tokens"]:
        return None
    r = {}
    for k in KEYS:
        if k in ("won", "rating", "pc", "step"):
            r[k] = np.array(out[k], {"won": np.int8, "rating": np.float16, "pc": np.int8, "step": np.int16}[k])
        else:
            r[k] = np.stack(out[k])
    return r


def _init(ratings):
    global _RATINGS
    _RATINGS = ratings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.06)
    ap.add_argument("--min-rating", type=float, default=0.0)
    ap.add_argument("--min-step", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--tag", default="relv1")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(RAW, "*", "*.json")))
    if args.max_files:
        files = files[:args.max_files]
    print(f"[rds] {len(files)} replay files", flush=True)
    ratings = load_ratings()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(files))
    n_val = int(len(files) * args.val_frac)
    val_idx = set(perm[:n_val].tolist())
    train_f = [f for i, f in enumerate(files) if i not in val_idx]
    val_f = [f for i, f in enumerate(files) if i in val_idx]
    print(f"[rds] train games={len(train_f)} val games={len(val_f)}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    for name, fl in (("train", train_f), ("val", val_f)):
        jobs = [(f, args.min_rating, args.min_step) for f in fl]
        parts = []
        with Pool(args.workers, initializer=_init, initargs=(ratings,)) as pool:
            for i, r in enumerate(pool.imap_unordered(_worker, jobs, chunksize=4)):
                if r is not None:
                    parts.append(r)
                if (i + 1) % 100 == 0:
                    print(f"[rds:{name}] {i+1}/{len(jobs)} files", flush=True)
        if not parts:
            print(f"[rds:{name}] no samples"); continue
        data = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
        path = os.path.join(OUT, f"{name}_{args.tag}.npz")
        np.savez(path, **data)
        n = len(data["won"])
        print(f"[rds:{name}] saved {path} samples={n} size={os.path.getsize(path)/1e9:.1f}GB", flush=True)


if __name__ == "__main__":
    main()
