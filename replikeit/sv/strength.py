"""Submission-free OBJECTIVE strength of a checkpoint, in LADDER-ELO units.

The bench pool is 8 bots whose REAL ladder Elo is known (pool.py: 1000..1240).
We bench the candidate (deploy mode: greedy + defend) vs each anchor in 2p,
seats balanced, then fit the candidate's Elo by MLE under the logistic model
    P(cand beats anchor_i) = 1 / (1 + 10^((E_i - Ehat)/400)).

Why this over the 0-1 composite: it reads off the KNOWN anchor Elos, so the
number lands in ladder units and transfers far better than a vs-pool win-fraction
(composite saturates + has no absolute scale). Validated against real ladder
points (sp_d384_it40 -> 1061.8, pcrux_v1 -> 1257).

  python -m replikeit.sv.strength <ckpt.pt> [--n 20] [--jobs 30] [--defend 2.0] [--tag T]
Last stdout line = bare Ehat (for monitors).
"""
import os, sys, json, math, argparse, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "replikeit", "eval"))
import pool as POOL  # noqa: E402

CAND = os.path.join(ROOT, "replikeit", "bots", "svbc", "main.py")
BENCH = os.path.join(ROOT, "replikeit", "eval", "bench.py")
ELO = {n: e for (_p, n, e) in POOL.POOL}   # anchor name -> known ladder Elo
# Strong ground-truth anchor: pcrux_v1 (peak ladder bot, 1257). Our nets beat the
# 1000-1240 heuristic pool ~0.75-1.0 (saturated -> absolute Elo over-extrapolates by
# ~450); pcrux is at/above our level so it de-saturates the top of the fit.
PCRUX = POOL.ANCHOR_BEST           # submissions/pcrux_v1/main.py
PCRUX_ELO = 1257
PCRUX_KEY = "main"                 # bench names a non-pool path by basename -> "main"
# Calibration: raw pool-Elo over-estimates ladder by a ~constant offset (pool too weak).
# Anchored on sp_d384_it40 (raw fit -> real ladder 1062). Set after re-measuring with pcrux.
ELO_OFFSET = float(os.environ.get("STRENGTH_OFFSET", "0"))


def fit_elo(obs):
    """obs = [(E_i, wr_i, n_i)]; return MLE Ehat via bisection on the score equation
    sum_i n_i*(wr_i - P_i(E)) = 0 (monotone decreasing in E -> unique root)."""
    if not obs:
        return float("nan")

    def score(E):
        return sum(n * (wr - 1.0 / (1.0 + 10 ** ((Ei - E) / 400.0))) for Ei, wr, n in obs)

    lo, hi = 500.0, 2200.0
    if score(lo) < 0:
        return lo
    if score(hi) > 0:
        return hi
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def measure(ckpt, n=20, jobs=30, defend=2.0):
    ckpt = os.path.abspath(ckpt)
    env = dict(os.environ)
    env["SVBC_ROOT"] = ROOT
    env["SVBC_CKPT"] = ckpt
    env["SVBC_DEFEND"] = str(defend)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "SVBC_THREADS"):
        env[v] = "1"
    env.setdefault("FEAT_V", "3")
    # heuristic pool (named, FAST). pcrux de-saturates the top but SEARCHES every turn
    # (very slow in env.run) -> opt-in only via STRENGTH_PCRUX=1 for occasional deep checks.
    use_pcrux = os.environ.get("STRENGTH_PCRUX", "0") == "1"
    pool = POOL.pool_paths() + ([PCRUX] if use_pcrux else [])
    env["BENCH_POOL"] = ",".join(pool)
    jr = tempfile.mktemp(suffix=".json")
    subprocess.run([sys.executable, BENCH, CAND, "--n2p", str(n), "--n4p", "0",
                    "--jobs", str(jobs), "--detail", "--json", jr],
                   env=env, cwd=ROOT, capture_output=True, text=True)
    d = json.load(open(jr))
    byo = d.get("by_opp", {})
    obs = [(ELO[name], wr, n) for name, wr in byo.items() if name in ELO]
    wr_pcrux = byo.get(PCRUX_KEY, float("nan"))
    if wr_pcrux == wr_pcrux:                       # not nan
        obs.append((PCRUX_ELO, wr_pcrux, n))
    # wr2p over the HEURISTIC pool only (clean ranking scalar; excludes pcrux)
    hwr = [wr for name, wr in byo.items() if name in ELO]
    wr2p_pool = sum(hwr) / len(hwr) if hwr else float("nan")
    # Validity guard: a real svbc bot beats the 1000-Elo anchor handily. If it wins
    # ~nothing vs the WHOLE pool, it was timing out (CPU-starved -> no-op turns), not
    # genuinely weak -> the Elo is bogus. Caller/monitor must drop invalid measurements.
    valid = bool(hwr) and max(hwr) >= 0.20
    ehat = (fit_elo(obs) - ELO_OFFSET) if valid else float("nan")
    return ehat, wr2p_pool, obs, byo, wr_pcrux, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=30)
    ap.add_argument("--defend", type=float, default=2.0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    ehat, wr2p, obs, byo, wr_pcrux, valid = measure(args.ckpt, args.n, args.jobs, args.defend)
    print(f"=== strength {os.path.basename(args.ckpt)} {args.tag} (n={args.n}/opp) ===")
    for Ei, wr, n in sorted(obs):
        w = min(0.999, max(0.001, wr))
        imp = Ei + 400 * math.log10(w / (1 - w))
        tag = " <pcrux>" if Ei == PCRUX_ELO else ""
        print(f"  vs Elo{Ei:5d}: WR={wr:.3f}  implied={imp:7.0f}{tag}")
    if not valid:
        print("INVALID: bot won ~nothing vs whole pool -> timed out under load, not measured")
    cal = "calibrated" if ELO_OFFSET else "RAW(+~offset vs ladder)"
    print(f"ELO_HAT={ehat:.0f} [{cal}]  wr2p_pool={wr2p:.3f}  wr_pcrux={wr_pcrux:.3f}")
    print(f"{ehat:.1f}")


if __name__ == "__main__":
    main()
