"""Measure per-turn / per-game move (launch) counts for packaged agents — to
objectively check whether a model over-launches (vs eyeballing replays).

  python -m replikeit.eval.movecount svbc_rl1 svbc_hf23 svbc_d384x svbc_hf11 \
      --opp submissions/producer_v2s/main.py --games 16

Reports, per model (played as seat 0 vs a fixed opponent, N seeds):
  moves/game, turns/game, moves/turn (incl NOOP turns), active% (turns with >=1 move),
  moves/active-turn.
"""
import argparse
import contextlib
import io
import os
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SUBS = os.path.join(ROOT, "submissions")
_OPP = None


def _init(opp):
    global _OPP
    _OPP = opp


def _play(args):
    model_path, seed = args
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run([model_path, _OPP])
    # seat 0 = model; count its action-list length each step it acted
    counts = []
    for s in env.steps:
        a = s[0].action
        if a is not None:
            counts.append(len(a))
    total = sum(counts)
    turns = len(counts)
    active = sum(1 for c in counts if c > 0)
    return total, turns, active


def _resolve(name):
    p = name if os.path.isabs(name) else os.path.join(SUBS, name, "main.py")
    if not os.path.exists(p):
        p = os.path.join(ROOT, name)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="submission dir names or main.py paths")
    ap.add_argument("--opp", default="submissions/producer_v2s/main.py")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=80000)
    args = ap.parse_args()
    opp = _resolve(args.opp)

    print(f"opponent={os.path.relpath(opp, ROOT)}  games={args.games}")
    print(f"{'model':<16} {'mv/game':>8} {'turns/game':>11} {'mv/turn':>8} "
          f"{'active%':>8} {'mv/act-turn':>11}")
    with Pool(args.jobs, initializer=_init, initargs=(opp,)) as pool:
        for m in args.models:
            mp = _resolve(m)
            jobs = [(mp, args.seed0 + i) for i in range(args.games)]
            res = pool.map(_play, jobs)
            tot = sum(r[0] for r in res); turns = sum(r[1] for r in res)
            act = sum(r[2] for r in res); ng = len(res)
            print(f"{m:<16} {tot/ng:8.1f} {turns/ng:11.1f} {tot/max(1,turns):8.2f} "
                  f"{100*act/max(1,turns):8.1f} {tot/max(1,act):11.2f}")


if __name__ == "__main__":
    main()
