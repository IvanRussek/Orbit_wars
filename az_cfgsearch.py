"""Broad JOINT random search over the producer 2p config, gated on the DIVERSE FIELD
(not the clone). One-knob-at-a-time was flat; this hunts knob INTERACTIONS. If even a
joint search over the whole space finds nothing > baseline on the field, the config space
is definitively closed.

  python az_cfgsearch.py <n_configs> <n_games> [jobs]
"""
import os, sys, re, subprocess, random

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = os.path.join(HERE, "sweep", "p2agg", "main.py")
OPPS = {  # non-clone field (the ladder-faithful signal) + clone for reference
    "penguin": "opponents/penguin069_vk_edits.py",
    "shuming": "opponents/shuming_exp48.py",
    "roman":   "opponents/roman_better.py",
    "kuni05":  "opponents/kuni05_producer_1240.py",   # clone (reference only; anti-correlated)
}
KNOBS = {  # env -> (lo, hi, is_int)
    "P2_ROI": (0.8, 2.0, False), "P2_MINSHIPS": (2.0, 8.0, False), "P2_WAVES": (4, 9, True),
    "P2_OFF": (10, 20, True), "P2_HOR": (12, 24, True), "P2_SRC": (8, 16, True),
    "P2_BETA": (1.0, 4.5, False), "P2_ETAF": (1.0, 5.0, False), "P2_ETAS": (6.0, 16.0, False),
}


def run_cfg(env_extra, n, jobs, seed0):
    env = dict(os.environ); env.update({k: str(v) for k, v in env_extra.items()})
    cmd = ["python3", os.path.join(HERE, "field_gate.py"), CAND, "--opps",
           OPPS["penguin"], OPPS["shuming"], OPPS["roman"], OPPS["kuni05"],
           "-n", str(n), "--players", "2", "--jobs", str(jobs), "--seed0", str(seed0)]
    out = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True).stdout
    wr = {}
    for line in out.splitlines():
        m = re.search(r"(penguin069_vk_edits|shuming_exp48|roman_better|kuni05_producer_1240)\s+WR=([0-9.]+)", line)
        if m:
            wr[m.group(1)] = float(m.group(2))
    nc = [wr.get("penguin069_vk_edits"), wr.get("shuming_exp48"), wr.get("roman_better")]
    nc = [x for x in nc if x is not None]
    nonclone = sum(nc) / len(nc) if nc else float("nan")
    return nonclone, wr.get("kuni05_producer_1240", float("nan"))


def main():
    nconf = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    rng = random.Random(12345)
    # baseline first
    base_nc, base_cl = run_cfg({}, n, jobs, 1800000)
    print(f"BASELINE: non-clone={base_nc:.3f} clone={base_cl:.3f}", flush=True)
    results = [("baseline", {}, base_nc, base_cl)]
    for c in range(nconf):
        cfg = {}
        for k, (lo, hi, isint) in KNOBS.items():
            v = rng.uniform(lo, hi)
            cfg[k] = int(round(v)) if isint else round(v, 3)
        nc, cl = run_cfg(cfg, n, jobs, 1800000)
        flag = "  <-- BEATS BASE" if nc > base_nc + 0.03 else ""
        print(f"cfg{c}: non-clone={nc:.3f} clone={cl:.3f}  {cfg}{flag}", flush=True)
        results.append((f"cfg{c}", cfg, nc, cl))
    results.sort(key=lambda r: -r[2])
    print("\n=== TOP 5 by non-clone field WR ===", flush=True)
    for name, cfg, nc, cl in results[:5]:
        print(f"  {name}: non-clone={nc:.3f} clone={cl:.3f}  {cfg}", flush=True)
    print(f"\nbaseline non-clone={base_nc:.3f}. If top <= baseline+0.03, the config space is CLOSED.", flush=True)


if __name__ == "__main__":
    main()
