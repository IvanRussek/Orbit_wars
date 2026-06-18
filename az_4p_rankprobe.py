"""4p opening behavioral probe: does aggressive CONFIG_4P (lower beta/roi) reduce
'falling behind by t60' — the measured #1 4p loss pattern (11/16 losses = rank 3-4 @t60)?
Measures our RANK@t60 (mechanism, NOT anti-correlated WR). cand (env config) in seat 0
vs producer_v2s in seats 1-3, on the real engine.

  CAND=sweep/cand/main.py  G4_BETA=2.2 G4_ROI=1.2 python az_4p_rankprobe.py [n=24] [jobs=8]
"""
import os, sys, warnings, contextlib, io
import multiprocessing as mp
warnings.filterwarnings("ignore")
REPO = os.path.dirname(os.path.abspath(__file__))
CAND = os.path.join(REPO, "sweep", "cand", "main.py")
PROD = os.path.join(REPO, "submissions", "producer_v2s", "main.py")


def _one(seed):
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run([CAND, PROD, PROD, PROD])
    except Exception:
        return None

    def score_at(step, p):
        o = env.steps[min(step, len(env.steps) - 1)][0]["observation"]
        return (sum(pl[5] for pl in o["planets"] if pl[1] == p)
                + sum(f[6] for f in o["fleets"] if f[1] == p))
    sc60 = [score_at(60, p) for p in range(4)]
    my = sc60[0]
    rank60 = 1 + sum(1 for p in range(4) if sc60[p] > my) if my > 0 else 99
    rew = [s.reward for s in env.steps[-1]]
    win = 1.0 if rew[0] is not None and rew[0] == max(r for r in rew if r is not None) else 0.0
    # eliminated turn (our score 0)
    elim = len(env.steps)
    for t in range(len(env.steps)):
        if score_at(t, 0) == 0:
            elim = t; break
    return rank60, win, elim


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    cfg = {k: os.environ[k] for k in os.environ if k.startswith("G4_")}
    print(f"cfg={cfg or '(CONFIG_4P defaults: beta4.47 roi1.5)'}  n={n}")
    ctx = mp.get_context("spawn")
    res = []
    with ctx.Pool(jobs) as pool:
        for r in pool.imap_unordered(_one, [2000 + i for i in range(n)]):
            if r:
                res.append(r)
    ranks = [r[0] for r in res]; wins = [r[1] for r in res]; elims = [r[2] for r in res]
    import statistics as st
    rank_ahead = sum(1 for x in ranks if x <= 2)          # rank 1-2 @t60 = NOT falling behind
    rank_behind = sum(1 for x in ranks if x >= 3)
    print(f"  rank@t60: mean {st.mean(ranks):.2f} | ahead(1-2) {rank_ahead}/{len(res)} "
          f"({rank_ahead/len(res):.0%}) | behind(3-4) {rank_behind}/{len(res)}")
    print(f"  4p WR (vs 3x producer): {sum(wins)/len(res):.3f}  | elim turn median {int(st.median(elims))}")


if __name__ == "__main__":
    main()
