"""Run one BC experiment end-to-end and log the bench composite.

Trains a model (unless --skip-train + existing ckpt) then benches it vs the
diverse pool, appending a row to results/sv/loop.tsv. Inference knobs
(defend / noop_bias) are passed via env so the same checkpoint can be re-gated
without retraining.

    conda run -n ml_env python -m replikeit.sv.exp --name v3_def1 \
        --out bc_v3 --skip-train --defend 1.0 --n2p 8 --n4p 24
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TSV = os.path.join(ROOT, "replikeit", "results", "sv", "loop.tsv")
CAND = os.path.join(ROOT, "replikeit", "bots", "svbc", "main.py")
BENCH = os.path.join(ROOT, "replikeit", "eval", "bench.py")


def run(cmd, env=None):
    return subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="bc_exp")        # checkpoint name (models/<out>.pt)
    ap.add_argument("--data", default="v1")
    ap.add_argument("--skip-train", action="store_true")
    # train passthrough
    ap.add_argument("--min-rating", type=float, default=1300)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--ff", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--launch-w", type=float, default=4.0)
    ap.add_argument("--max-step", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--pair-bias", action="store_true")
    # infer knobs
    ap.add_argument("--defend", type=float, default=0.0)
    ap.add_argument("--noop-bias", type=float, default=0.0)
    # bench
    ap.add_argument("--n2p", type=int, default=8)
    ap.add_argument("--n4p", type=int, default=24)
    ap.add_argument("--jobs", type=int, default=24)
    args = ap.parse_args()

    env = dict(os.environ)
    env["SVBC_ROOT"] = ROOT
    env["SVBC_CKPT"] = os.path.join(ROOT, "replikeit", "models", f"{args.out}.pt")
    env["SVBC_DEFEND"] = str(args.defend)
    env["SVBC_NOOP_BIAS"] = str(args.noop_bias)

    acc = "-"
    if not args.skip_train:
        train_cmd = [sys.executable, "-m", "replikeit.sv.train", "--data", args.data,
                     "--out", args.out, "--min-rating", str(args.min_rating),
                     "--d-model", str(args.d_model), "--layers", str(args.layers),
                     "--ff", str(args.ff), "--epochs", str(args.epochs),
                     "--lr", str(args.lr), "--launch-w", str(args.launch_w),
                     "--max-step", str(args.max_step), "--dropout", str(args.dropout)]
        if args.pair_bias:
            train_cmd.append("--pair-bias")
        tr = run(train_cmd, env)
        for line in tr.stdout.splitlines():
            if "best acc_launch" in line:
                acc = line.split("best acc_launch=")[1].split()[0]
        if tr.returncode != 0:
            print("TRAIN FAILED:\n", tr.stderr[-2000:]); sys.exit(1)

    env_bench = dict(env)
    env_bench["BENCH_N2P"] = str(args.n2p); env_bench["BENCH_N4P"] = str(args.n4p)
    jr = os.path.join(ROOT, "replikeit", "results", "sv", f"bench_{args.name}.json")
    bn = run([sys.executable, BENCH, CAND, "--n2p", str(args.n2p),
              "--n4p", str(args.n4p), "--jobs", str(args.jobs),
              "--detail", "--json", jr], env_bench)
    comp = wr2 = pl4 = "nan"
    try:
        import json
        d = json.load(open(jr))
        comp = f"{d['composite']:.4f}"; wr2 = f"{d['wr2p']:.3f}"; pl4 = f"{d['place4p']:.3f}"
        by = " ".join(f"{k}:{v:.2f}" for k, v in sorted(d.get("by_opp", {}).items()))
    except Exception as e:  # noqa: BLE001
        by = f"(no json: {e}) stderr={bn.stderr[-400:]}"
    notes = f"r>={args.min_rating} d{args.d_model}L{args.layers} ep{args.epochs} " \
            f"lw{args.launch_w} def{args.defend} nb{args.noop_bias} acc={acc} | {by}"
    with open(TSV, "a") as f:
        f.write(f"-\t{time.strftime('%Y-%m-%d')}\t{args.out}\t{args.data}\t-\t"
                f"{comp}\t{wr2}\t{pl4}\t{args.name}: {notes}\n")
    print(f"[exp {args.name}] composite={comp} wr2p={wr2} place4p={pl4} acc={acc}")
    print(f"  by_opp: {by}")


if __name__ == "__main__":
    main()
