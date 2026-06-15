"""Optimize the BC bot: train per-teacher models (stratify) + sweep launch
threshold, CV each variant vs a quick opponent subset, report best."""
import sys, os, warnings, importlib.util, subprocess
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import numpy as np, lightgbm as lgb
from harness import duel
bc = importlib.util.spec_from_file_location("bc_bot", "agents/bc_bot.py")
bcm = importlib.util.module_from_spec(bc)  # for _pair_row/_global_feats
# avoid bc_bot's module-level model load (it would need a prefix); patch env first
os.environ.setdefault("ORBIT_BC_PREFIX", "bc_data/bc_all")
bc.loader.exec_module(bcm)

PY = sys.executable
TEACHERS = ["safar1", "suneet", "ajay", "shuming"]

def ensure_model(teacher):
    prefix = f"bc_data/bc_{teacher}"
    if not os.path.exists(prefix + "_clf.txt"):
        print(f"training {teacher}...", flush=True)
        subprocess.run([PY, "train_bc.py", "bc_data/features.npz", prefix, teacher, "1"],
                       capture_output=True)
    return prefix

def make_agent(prefix, thresh):
    clf = lgb.Booster(model_file=prefix + "_clf.txt")
    reg = lgb.Booster(model_file=prefix + "_reg.txt")
    def agent(obs, config=None):
        me = obs["player"]; planets = obs["planets"]; av = obs["angular_velocity"]
        step = obs.get("step", 0); fleets = obs.get("fleets", [])
        ms = bcm._cfg_speed(config)
        my = [p for p in planets if p[1] == me and p[5] > 0]
        targets = [p for p in planets if p[1] != me]
        if not my or not targets: return []
        g = bcm._global_feats(planets, fleets, me, step)
        rows, meta = [], []
        for src in my:
            for tgt in targets:
                r = bcm._pair_row(src, tgt, g, av, ms)
                if r is None: continue
                row, angle, eta, need = r
                rows.append(row); meta.append((src[0], tgt[0], need))
        if not rows: return []
        X = np.array(rows, dtype=np.float32)
        probs = clf.predict(X); ships = reg.predict(X)
        order = np.argsort(-probs)
        from orbital import solve_intercept, first_collision
        avail = {p[0]: int(p[5]) for p in my}; by_id = {p[0]: p for p in planets}
        moves, taken = [], set()
        for i in order:
            if probs[i] < thresh: break
            sid, tid, need = meta[i]
            if tid in taken: continue
            size = int(max(need, round(ships[i])))
            if size < 1 or avail.get(sid, 0) < size: continue
            src = by_id[sid]; tgt = by_id[tid]
            sol = solve_intercept(src[2], src[3], tgt, size, av, ms)
            if sol is None: continue
            ang, et, _, _ = sol
            k, pid, _ = first_collision(src, ang, size, planets, av, ms, max_t=int(et)+8)
            if k != "planet" or pid != tid: continue
            moves.append([sid, ang, size]); avail[sid] -= size; taken.add(tid)
        return moves
    return agent

OPPS = [("echloe", "opponents/echloeprice_orbit-wars-advanced-heuristic-agent-800-elo.py"),
        ("marwan", "opponents/marwanashref_agent-smith-1000lb.py"),
        ("safar1", "opponents/safar1_lb-score-1101.py")]

variants = [("all", 0.5), ("all", 0.35), ("all", 0.65)]
for t in TEACHERS:
    ensure_model(t)
    variants.append((t, 0.5))

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
print(f"=== BC variant sweep (n={n}) ===", flush=True)
for teacher, thr in variants:
    ag = make_agent(f"bc_data/bc_{teacher}", thr)
    line = f"{teacher:8s} thr={thr:.2f}"; tot = 0.0
    for onm, opath in OPPS:
        r = duel(ag, opath, n=n, players=2, verbose=False)
        line += f" | {onm}:WR={r['winrate']:.2f} m={r['avg_margin']:+5.0f}"
        tot += r["winrate"]
    print(line + f"  || avgWR={tot/len(OPPS):.3f}", flush=True)
print("DONE")
