"""
Build grouped BC data for a source-target ranker.

Each training group is one (state, source planet). The label is either:
  - the target row launched by the teacher from this source, or
  - noop when the teacher did not launch from this source.

This keeps the target choices in competition with each other and avoids the
independent per-pair Bernoulli assumption used by featurize_bc.py.
"""
import glob
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import numpy as np

from bc_features import global_feats, pair_row
from orbital import first_collision


def target_of_move(src, angle, ships, planets, av, ms=6.0):
    kind, pid, _ = first_collision(src, angle, ships, planets, av, ms, max_t=120)
    return pid if kind == "planet" else None


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "scrape_data/rank_shift.npz"
    pattern = sys.argv[2] if len(sys.argv) > 2 else "scrape_data/top_shift.pkl"
    files = sorted(glob.glob(pattern))

    X = []
    starts, labels, scores, teachers = [], [], [], []
    n_states = n_groups = n_pos_groups = 0

    for fp in files:
        data = pickle.load(open(fp, "rb"))
        for samp in data:
            st = samp["state"]
            me = st["player"]
            planets = st["planets"]
            av = st["av"]
            step = st.get("step", 0)
            fleets = st.get("fleets", [])
            my = [p for p in planets if p[1] == me and p[5] > 0]
            targets = [p for p in planets if p[1] != me]
            if not my or not targets:
                continue

            by_id = {p[0]: p for p in planets}
            pos_by_src = {}
            ship_by_src = {}
            for mv in (samp.get("action") or []):
                if not (isinstance(mv, list) and len(mv) == 3):
                    continue
                sid, angle, ships = mv
                src = by_id.get(sid)
                if src is None or src[1] != me:
                    continue
                pid = target_of_move(src, float(angle), int(ships), planets, av)
                if pid is None or pid == sid:
                    continue
                # If a teacher launches multiple moves from one source, keep the
                # largest move as this ranker's single target label.
                if int(ships) > ship_by_src.get(sid, -1):
                    pos_by_src[sid] = pid
                    ship_by_src[sid] = int(ships)

            g = global_feats(planets, fleets, me, step)
            sc = float(samp.get("score", 0.0))
            tch = str(samp.get("teacher", samp.get("sub", "scrape")))

            for src in my:
                start = len(X)
                label = -1
                for tgt in targets:
                    r = pair_row(src, tgt, g, av, 6.0)
                    if r is None:
                        continue
                    row, angle, eta, need = r
                    if pos_by_src.get(src[0]) == tgt[0]:
                        label = len(X) - start
                    X.append(row)
                if len(X) == start:
                    continue
                starts.append(start)
                labels.append(label)
                scores.append(sc)
                teachers.append(tch)
                n_groups += 1
                n_pos_groups += int(label >= 0)

            n_states += 1
            if n_states % 20000 == 0:
                print(
                    f"  states={n_states} groups={n_groups} "
                    f"pos_groups={n_pos_groups} rows={len(X)}",
                    flush=True,
                )

    starts = np.asarray(starts, dtype=np.int64)
    ends = np.empty_like(starts)
    if len(starts):
        ends[:-1] = starts[1:]
        ends[-1] = len(X)
    np.savez_compressed(
        out,
        X=np.asarray(X, dtype=np.float32),
        starts=starts,
        ends=ends,
        labels=np.asarray(labels, dtype=np.int64),
        score=np.asarray(scores, dtype=np.float32),
        teacher=np.asarray(teachers),
    )
    print(
        f"DONE states={n_states} groups={n_groups} pos_groups={n_pos_groups} "
        f"rows={len(X)} -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
