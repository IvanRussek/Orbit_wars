#!/usr/bin/env python
"""Monotonic-strength monitor (the 'RL must not worsen the bot' guard).

Every CYCLE secs, benches the latest checkpoint of every ACTIVE experiment with
strength.py (greedy Elo vs the known-Elo anchor pool, 2p) and appends a row to
strength.tsv:  ts  exp  mtime_age_min  elo_hat  wr2p

Read the per-exp Elo column over time: it MUST be non-decreasing for a healthy RL
run. A persistent drop = RL is degrading the bot (forgetting / over-exploration)
-> that config/anchor is bad. Snapshots the checkpoint first (atomic) so an
in-progress torch.save doesn't corrupt the bench. CPU-only, pinned 1 thread/worker.
"""
import os, time, glob, subprocess, re

EXP = os.path.expanduser("~/owexp")
MODELS = EXP + "/replikeit/models"
PY = "/home/manushinma/miniconda3/envs/orbit-rl/bin/python"
TSV = EXP + "/logs/strength.tsv"
CYCLE = 1500          # ~25 min/cycle
N = 14                # 2p games per anchor (×8 anchors = 112 games)
JOBS = 20
ACTIVE_AGE = 7200     # consider a ckpt active if written in the last 2h


def log(m):
    with open(EXP + "/logs/strength_mon.log", "a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M')} {m}\n")


def strength(snap):
    env = {**os.environ, "FEAT_V": "3", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "SVBC_THREADS": "1"}
    try:
        r = subprocess.run([PY, "-m", "replikeit.sv.strength", snap, "--n", str(N),
                            "--jobs", str(JOBS), "--defend", "2.0"],
                           cwd=EXP, env=env, capture_output=True, text=True, timeout=1200)
    except Exception as e:
        log(f"bench fail {snap}: {e}"); return None, None
    elo = wr = None
    invalid = False
    for line in r.stdout.splitlines():
        if line.startswith("INVALID"):
            invalid = True
        if line.startswith("ELO_HAT="):
            m = re.search(r"ELO_HAT=(nan|[\d.]+).*?wr2p_pool=([\d.]+)", line)
            if m:
                wr = float(m.group(2))
                elo = None if m.group(1) == "nan" else float(m.group(1))
    if invalid:          # timed out under load -> bogus, drop
        return None, None
    return elo, wr


if not os.path.exists(TSV):
    with open(TSV, "w") as f:
        f.write("ts\texp\tage_min\telo_hat\twr2p\n")
log("STRENGTH-MON START")
while True:
    now = time.time()
    cands = []
    for p in (glob.glob(MODELS + "/sp_*.pt") + glob.glob(MODELS + "/rl_*.pt")
              + glob.glob(MODELS + "/bc_x*.pt") + glob.glob(MODELS + "/diag*.pt")):
        n = os.path.basename(p)[:-3]
        if any(s in n for s in ("_cur", "_lag", "_bench", "_reg", "_snap")):
            continue
        if now - os.path.getmtime(p) < ACTIVE_AGE:
            cands.append((n, p))
    for n, p in sorted(set(cands)):
        age = (now - os.path.getmtime(p)) / 60.0
        snap = f"{MODELS}/{n}_snap.pt"
        try:
            subprocess.run(["cp", p, snap], timeout=60, check=True)
        except Exception:
            continue
        elo, wr = strength(snap)
        try:
            os.remove(snap)
        except Exception:
            pass
        if wr is None:          # invalid (timed out) -> drop, don't log a bogus row
            log(f"{n} INVALID (timeout under load), skipped")
            continue
        es = f"{elo:.0f}" if elo is not None else "na"
        with open(TSV, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{n}\t{age:.0f}\t{es}\t{wr:.3f}\n")
        log(f"{n} wr2p={wr:.3f} elo={es} age={age:.0f}m")
    time.sleep(CYCLE)
