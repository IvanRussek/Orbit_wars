"""Move-match: how well does agents/jake_hand reproduce Jake's actual per-turn
target choices across his 2p replays? Tunes the hand-clone toward his policy.

For each (game, turn): run jake_hand on the board from Jake's seat, resolve its
launches to target planets (first_collision), compare to Jake's actual launches.
Metrics: per-source launch agreement, target agreement | both launch, and a
turn-level Jaccard over (src,tgt) pairs.

  .venv/bin/python jake_match.py [n_games] [override_params_json]
"""
import os, sys, json, math, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agents"))
from orbital import first_collision
import jake_hand

BULK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recon", "intel", "jake_bulk")
JAKE = 53236656


def resolve(acts, planets, av):
    """[(src,tgt),...] for launches that hit a planet."""
    pmap = {p[0]: p for p in planets}
    out = []
    for l in acts or []:
        if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None:
            continue
        kind, pid, _ = first_collision(pmap[l[0]], l[1], l[2], planets, av, max_t=90)
        if kind == "planet":
            out.append((l[0], pid))
    return out


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    params = None
    if len(sys.argv) > 2:
        params = dict(jake_hand.PARAMS); params.update(json.load(open(sys.argv[2])))
    meta = json.load(open(os.path.join(BULK, "meta.json")))
    games = [m for m in meta if len(m["agents"]) == 2
             and any(a.get("submissionId") == JAKE for a in m["agents"])]
    games = games[:n_games]

    src_tp = src_fp = src_fn = 0          # launch-decision confusion (per source)
    tgt_hit = tgt_tot = 0                 # target agreement | both launch same source
    jac_sum = 0.0; jac_n = 0
    turns = 0
    for m in games:
        fp = os.path.join(BULK, f"{m['id']}.json")
        if not os.path.exists(fp):
            continue
        rep = json.load(open(fp)); steps = rep["steps"]
        seat = None
        for i, a in enumerate(m["agents"]):
            if a.get("submissionId") == JAKE:
                seat = a.get("index", i)
        if seat is None or steps[0][0]["observation"].get("planets") is None:
            continue
        av = steps[0][0]["observation"].get("angular_velocity", 0.05)
        for t in range(len(steps) - 1):
            board = steps[t][0]["observation"]
            planets = board.get("planets")
            if not planets:
                continue
            obs = dict(board); obs["player"] = seat
            mine = jake_hand.jake_move(obs, params=params) if params else jake_hand.jake_move(obs)
            mine_tp = set(resolve(mine, planets, av))
            jake_tp = set(resolve(steps[t + 1][seat].get("action"), planets, av))
            turns += 1
            # per-source decision: who launched from which source
            my_src = {s for s, _ in mine_tp}; jk_src = {s for s, _ in jake_tp}
            src_tp += len(my_src & jk_src); src_fp += len(my_src - jk_src); src_fn += len(jk_src - my_src)
            # target agreement on shared sources
            my_map = dict(mine_tp); jk_map = dict(jake_tp)
            for s in (my_src & jk_src):
                tgt_tot += 1
                if my_map.get(s) == jk_map.get(s):
                    tgt_hit += 1
            # turn jaccard on (src,tgt)
            if mine_tp or jake_tp:
                jac_sum += len(mine_tp & jake_tp) / max(1, len(mine_tp | jake_tp)); jac_n += 1

    src_prec = src_tp / max(1, src_tp + src_fp)
    src_rec = src_tp / max(1, src_tp + src_fn)
    print(f"games={len(games)} turns={turns}")
    print(f"SOURCE launch agreement: prec={src_prec:.3f} recall={src_rec:.3f} "
          f"(tp={src_tp} fp={src_fp} fn={src_fn})")
    print(f"TARGET agreement | both launch same source: {tgt_hit}/{tgt_tot} = {tgt_hit/max(1,tgt_tot):.3f}")
    print(f"turn (src,tgt) Jaccard: {jac_sum/max(1,jac_n):.3f}  over {jac_n} turns")


if __name__ == "__main__":
    main()
