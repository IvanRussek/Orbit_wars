"""
Turn collected teacher trajectories into BC training rows.

Trick: a teacher move is [src, ANGLE, ships]. We replay that angle through
first_collision to recover WHICH planet it was aimed at -> (src, target, ships).
That converts "imitate the move list" into per-(src,target) supervised learning:
  label = 1 if the teacher launched src->target this step (else 0), plus ships.

For each state we emit all positive (launched) pairs and a sample of negatives.
Features describe the (src, target, global) context. Output: npz with X, y,
ships, meta (teacher, won).
"""
import sys, os, pickle, glob, warnings, math, random
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import numpy as np
from orbital import solve_intercept, first_collision, ships_needed, garrison_at, \
    is_orbital, fleet_speed, CENTER

NEG_PER_POS = 4
random.seed(0)

FEATS = [  # keep in sync with bc_bot.py
    "eta", "ships_needed", "dist", "tgt_ships", "tgt_prod", "tgt_is_enemy",
    "tgt_is_orbital", "delta", "src_ships", "src_prod", "src_is_orbital",
    "src_r", "tgt_r", "budget_frac", "step_frac", "my_planets", "my_ships",
    "my_prod", "en_planets", "en_ships", "ship_ratio", "n_my_fleets",
    "n_en_fleets", "tgt_dist_center",
]


def planet_target_of_move(src, angle, ships, planets, av, ms):
    kind, pid, tick = first_collision(src, angle, ships, planets, av, ms, max_t=120)
    return (pid, tick) if kind == "planet" else (None, None)


def state_features(st, me):
    planets = st["planets"]; av = st["av"]; step = st["step"]; fleets = st["fleets"]
    my = [p for p in planets if p[1] == me]
    en = [p for p in planets if p[1] != me and p[1] != -1]
    g = {
        "step_frac": step / 500.0,
        "my_planets": len(my), "my_ships": sum(p[5] for p in my),
        "my_prod": sum(p[6] for p in my),
        "en_planets": len(en), "en_ships": sum(p[5] for p in en),
        "n_my_fleets": sum(1 for f in fleets if f[1] == me),
        "n_en_fleets": sum(1 for f in fleets if f[1] != me),
    }
    g["ship_ratio"] = g["my_ships"] / max(1.0, g["en_ships"])
    return g


def pair_features(src, tgt, g, av, ms):
    size = max(2, int(src[5]))
    sol = solve_intercept(src[2], src[3], tgt, size, av, ms)
    if sol is None:
        return None
    angle, eta, _, _ = sol
    need = ships_needed(tgt, eta, src[1], margin=1)
    gar = max(0.0, garrison_at(tgt, eta, src[1]))
    delta = tgt[6] * (max(0, 70 - eta)) - gar
    return [
        eta, need, math.hypot(tgt[2]-src[2], tgt[3]-src[3]),
        tgt[5], tgt[6], 1.0 if tgt[1] != -1 else 0.0,
        1.0 if is_orbital(tgt[2], tgt[3], tgt[4]) else 0.0, delta,
        src[5], src[6], 1.0 if is_orbital(src[2], src[3], src[4]) else 0.0,
        src[4], tgt[4], min(1.0, need / max(1.0, src[5])),
        g["step_frac"], g["my_planets"], g["my_ships"], g["my_prod"],
        g["en_planets"], g["en_ships"], g["ship_ratio"],
        g["n_my_fleets"], g["n_en_fleets"],
        math.hypot(tgt[2]-CENTER, tgt[3]-CENTER),
    ]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "bc_data/features.npz"
    pattern = sys.argv[2] if len(sys.argv) > 2 else "bc_data/shard_*.pkl"
    files = sorted(glob.glob(pattern))
    X, Y, S, T, W, SC = [], [], [], [], [], []
    n_states = 0
    for fp in files:
        data = pickle.load(open(fp, "rb"))
        for samp in data:
            st = samp["state"]; me = st["player"]; av = st["av"]
            tch = samp.get("teacher", "scrape")
            sc = float(samp.get("score", 1100.0 if samp.get("won", True) else 900.0))
            wn = 1 if samp.get("won", sc >= 1100) else 0
            planets = st["planets"]; ms = 6.0
            my = [p for p in planets if p[1] == me and p[5] > 0]
            others = [p for p in planets if p[0] != None and p[1] != me]
            if not my or not others:
                continue
            by_id = {p[0]: p for p in planets}
            g = state_features(st, me)
            # positives: which (src,tgt) did the teacher launch?
            pos_pairs = {}
            for mv in (samp["action"] or []):
                if not (isinstance(mv, list) and len(mv) == 3):
                    continue
                sid, angle, ships = mv
                src = by_id.get(sid)
                if src is None or src[1] != me:
                    continue
                pid, _ = planet_target_of_move(src, angle, int(ships), planets, av, ms)
                if pid is not None and pid != sid:
                    pos_pairs[(sid, pid)] = int(ships)
            # emit positives
            emitted_src = set()
            for (sid, pid), ships in pos_pairs.items():
                src = by_id[sid]; tgt = by_id.get(pid)
                if tgt is None:
                    continue
                fr = pair_features(src, tgt, g, av, ms)
                if fr is None:
                    continue
                X.append(fr); Y.append(1); S.append(ships)
                T.append(tch); W.append(wn); SC.append(sc)
                emitted_src.add(sid)
            # negatives: sample (src,tgt) pairs not launched
            negs = []
            for src in my:
                for tgt in others:
                    if (src[0], tgt[0]) in pos_pairs:
                        continue
                    negs.append((src, tgt))
            random.shuffle(negs)
            n_neg = max(NEG_PER_POS, NEG_PER_POS * len(pos_pairs))
            for src, tgt in negs[:n_neg]:
                fr = pair_features(src, tgt, g, av, ms)
                if fr is None:
                    continue
                X.append(fr); Y.append(0); S.append(0)
                T.append(tch); W.append(wn); SC.append(sc)
            n_states += 1
            if n_states % 20000 == 0:
                print(f"  states={n_states} rows={len(X)}", flush=True)
    X = np.array(X, dtype=np.float32); Y = np.array(Y, dtype=np.int8)
    S = np.array(S, dtype=np.float32); W = np.array(W, dtype=np.int8)
    SC = np.array(SC, dtype=np.float32); Tarr = np.array(T)
    np.savez_compressed(out, X=X, Y=Y, ships=S, teacher=Tarr, won=W, score=SC, feats=np.array(FEATS))
    print(f"DONE rows={len(X)} pos={int(Y.sum())} neg={int((Y==0).sum())} -> {out}")


if __name__ == "__main__":
    main()
