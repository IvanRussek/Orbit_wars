"""DIVERSE-POOL gate — the ladder-correlated metric (replaces the producer-only gate).

WHY: local WR vs producer-MIRROR anti-correlates with the real Kaggle ladder
(Spearman ~= -1; two independent confirmations — our SESSION_REPORT proxy-inversion +
Dmitrii's "winning vs one agent doesn't mean stronger" RPS warning). So gating a net by
"WR vs producer" optimizes a misleading signal. Instead gate vs a DIVERSE pool of real
scraped ladder bots spanning ~800-1240 ELO and report a per-opponent breakdown + an
equal-weight composite. Composite WR is the trusted strength signal going forward.

  python gate_pool.py <model.pt> [n_per_opp=24] [jobs=16] [--tag NAME] [--note "..."] [--csv PATH]

Reuses az_actor3.load/act for the AZNet; plays real engine games via kaggle_environments.
"""
import os, sys, csv, time, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repo root
sys.path.insert(0, ROOT)
import az_actor3 as A3

OPP_DIR = os.path.join(ROOT, "opponents")

# Diverse pool: real scraped ladder bots, spread across the ELO range, avoiding
# near-duplicates. (filename in opponents/, short_name, approx_elo).
POOL = [
    ("kuni05_producer_1240.py",                                   "kuni05",   1240),
    ("roman_stronger.py",                                         "roman_s",  1230),
    ("romantamrazov.py",                                          "roman",    1224),
    ("safar1_lb-score-1101.py",                                   "safar1",   1101),
    ("vickimar_1110.py",                                          "vickimar", 1110),
    ("marwanashref_agent-smith-1000lb.py",                        "smith",    1000),
    ("penguin069_vk_edits.py",                                    "penguin",  1050),
    ("echloeprice_orbit-wars-advanced-heuristic-agent-800-elo.py","echloe",    800),
]


def _load_opp(path):
    # Unique module name + register in sys.modules BEFORE exec so dataclass/enum
    # machinery (which looks up sys.modules[cls.__module__]) works.
    modname = "opp_" + os.path.splitext(os.path.basename(path))[0].replace("-", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    for name in ("agent", "act", "main", "my_agent"):
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    raise RuntimeError(f"no agent callable in {path}")


def _game_pool(args):
    """One 2P game: AZNet(model) vs opponent at opp_path. az_seat in {0,1}."""
    model, opp_path, seed, az_seat = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
        A3.load(model)
        opp = _load_opp(opp_path)
        stats = {"launches": 0, "turns": 0}

        def az_agent(obs):
            a = A3.act(obs)
            stats["launches"] += len(a); stats["turns"] += 1
            return a

        agents = [az_agent, opp] if az_seat == 0 else [opp, az_agent]
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run(agents)
        st = env.steps[-1]; rew = [s.get("reward") for s in st]
    valid = [r for r in rew if r is not None]
    win = 1 if (valid and rew[az_seat] == max(valid) and max(valid) > 0) else 0
    return {"opp": os.path.basename(opp_path), "win": win,
            "lpt": stats["launches"] / max(1, stats["turns"])}


def main():
    model = sys.argv[1]
    args = sys.argv[2:]
    n_per = int(args[0]) if args and not args[0].startswith("--") else 24
    jobs = int(args[1]) if len(args) > 1 and not args[1].startswith("--") else 16
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else os.path.basename(model)
    note = sys.argv[sys.argv.index("--note") + 1] if "--note" in sys.argv else ""
    csv_path = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else \
        os.path.join(HERE, "..", "results", "pool_gate.csv")
    csv_path = os.path.abspath(csv_path)

    pool = [(os.path.join(OPP_DIR, f), nm, e) for (f, nm, e) in POOL if os.path.exists(os.path.join(OPP_DIR, f))]
    miss = [f for (f, _n, _e) in POOL if not os.path.exists(os.path.join(OPP_DIR, f))]
    if miss:
        print("WARN missing opponents:", miss, flush=True)

    tasks = []
    for (path, nm, e) in pool:
        for i in range(n_per):
            tasks.append((model, path, 9000 + i, i % 2))  # split seats

    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    by_opp = {nm: [] for (_p, nm, _e) in pool}
    name_of = {os.path.basename(p): nm for (p, nm, _e) in pool}
    res = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=A3._init) as ex:
        for r in ex.map(_game_pool, tasks):
            res.append(r)
            by_opp[name_of[r["opp"]]].append(r["win"])

    print(f"\n=== POOL GATE  {tag}  (n={n_per}/opp, {len(pool)} opps) ===", flush=True)
    per = {}
    for (_p, nm, e) in pool:
        w = by_opp[nm]; wr = sum(w) / max(1, len(w)); per[nm] = wr
        print(f"  {nm:10s} (~{e}): WR {wr:.3f} ({sum(w)}/{len(w)})", flush=True)
    comp = sum(per.values()) / max(1, len(per))   # equal-weight composite
    lpt = sum(r["lpt"] for r in res) / max(1, len(res))
    print(f"  --> COMPOSITE WR {comp:.4f}   laun/turn {lpt:.2f}   [{time.time()-t0:.0f}s]", flush=True)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    new = not os.path.exists(csv_path)
    fields = ["ts", "tag", "model", "composite", "lpt", "n_per_opp", "note"] + [nm for (_p, nm, _e) in pool]
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        row = {"ts": time.strftime("%Y-%m-%d %H:%M"), "tag": tag, "model": os.path.basename(model),
               "composite": round(comp, 4), "lpt": round(lpt, 3), "n_per_opp": n_per, "note": note}
        row.update({nm: round(per[nm], 3) for nm in per})
        w.writerow(row)
    print(f"  appended -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
