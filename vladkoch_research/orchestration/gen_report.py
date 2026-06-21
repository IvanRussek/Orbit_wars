"""Scan box_results/*/logs for trained models + gates -> scaling results table (markdown).
Run after finisher signals ALL_SETTLED. Emits a table + raw rows; prose added by hand.
"""
import glob, json, os, re

BR = "/home/vlad/development/Orbit_wars/vladkoch_research/box_results"
rows = []

for boxdir in sorted(glob.glob(f"{BR}/*/")):
    box = os.path.basename(boxdir.rstrip("/"))
    logs = os.path.join(boxdir, "logs")
    for tl in sorted(glob.glob(f"{logs}/train_*.log")):
        size = re.search(r"train_(s\w+)\.log", tl).group(1)
        txt = open(tl, errors="ignore").read()
        done = re.findall(r"DONE params=([\d.]+)M best_acc_launch=([\d.]+) final_val_loss=([\d.]+) final_val_tgt=([\d.]+)", txt)
        eps = re.findall(r"^ep\d+.*launch=([\d.]+)", txt, re.M)
        oom = "OutOfMemory" in txt
        params = best_acc = vloss = vtgt = None
        if done:
            params, best_acc, vloss, vtgt = (float(x) for x in done[-1])
        elif eps:
            best_acc = max(float(e) for e in eps)
        # gate vs pcrux
        gj = os.path.join(logs, f"gate_{size}.json")
        g = json.load(open(gj)) if os.path.exists(gj) else {}
        # field composite (best of nb 0 / -0.25)
        comps = []
        for bj in glob.glob(f"{logs}/bench_{size}_nb*.json"):
            try:
                c = json.load(open(bj)).get("composite")
                if c == c:  # not NaN
                    comps.append((os.path.basename(bj), c))
            except Exception:
                pass
        comp = max((c for _, c in comps), default=None)
        rows.append(dict(box=box, size=size, params=params, best_acc=best_acc,
                         val_loss=vloss, oom=oom,
                         pcrux_wr2p=g.get("wr2p"), pcrux_lcb2p=g.get("lcb2p"),
                         pcrux_place4p=g.get("place4p"), n2p=g.get("n2p"),
                         composite=comp))

rows.sort(key=lambda r: (r["params"] or 0))
print("| box | size | params(M) | val_loss | acc_launch | composite | pcrux 2p WR | LCB | 4p place | n | OOM |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
def f(x, d=3):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
for r in rows:
    print(f"| {r['box']} | {r['size']} | {f(r['params'],1)} | {f(r['val_loss'],4)} | {f(r['best_acc'])} | "
          f"{f(r['composite'])} | {f(r['pcrux_wr2p'])} | {f(r['pcrux_lcb2p'])} | {f(r['pcrux_place4p'])} | "
          f"{f(r['n2p'],0)} | {'YES' if r['oom'] else ''} |")
print("\nraw:", json.dumps(rows, indent=0))
