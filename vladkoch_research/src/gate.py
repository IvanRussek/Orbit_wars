"""Gate a BC/RL checkpoint on the REAL engine vs producer_v2s (the §8 metric) and append a row to
results/experiments.csv (the experiment table). The gate WR is the only trusted strength signal
(val-acc lies; bc_exp2i hit val-F1 0.787 -> ladder 441).

  gate.py <model.pt> [n=96] [jobs=32] [--tag NAME] [--data DATATAG] [--note "..."]
"""
import os, sys, csv, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root: az_train3/sim/orbital/az_actor3
import az_actor3 as A3

CSV = os.environ.get("OW_RESULTS") or os.path.join(HERE, "results", "experiments.csv")
FIELDS = ["ts", "tag", "model", "data", "d_model", "layers", "heads", "val_bal",
          "n", "wr_2p", "launch_per_turn", "note"]


def _append_row(row):
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    new = not os.path.exists(CSV)
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    model = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 96
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 32
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else os.path.basename(model)
    data = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else ""
    note = sys.argv[sys.argv.index("--note") + 1] if "--note" in sys.argv else ""
    import torch
    ck = torch.load(model, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg") or {}
    val_bal = round(float(ck.get("bal", 0.0)), 4)

    from concurrent.futures import ProcessPoolExecutor
    tasks = [(model, 7000 + i, i % 2) for i in range(n)]
    res = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs, initializer=A3._init) as ex:
        for r in ex.map(A3._game, tasks):
            res.append(r)
    wins = sum(r["win"] for r in res); N = len(res)
    wr = wins / max(1, N); lpt = sum(r["launch_per_turn"] for r in res) / max(1, N)
    row = {"ts": time.strftime("%Y-%m-%d %H:%M"), "tag": tag, "model": os.path.basename(model),
           "data": data, "d_model": cfg.get("d_model"), "layers": cfg.get("layers"),
           "heads": cfg.get("nhead"), "val_bal": val_bal, "n": N, "wr_2p": round(wr, 4),
           "launch_per_turn": round(lpt, 3), "note": note}
    _append_row(row)
    print(f"GATE {tag}: WR_2p {wr:.3f} ({wins}/{N}) val_bal {val_bal} laun/turn {lpt:.2f} "
          f"[{time.time()-t0:.0f}s] -> {CSV}", flush=True)


if __name__ == "__main__":
    main()
