"""
Behavioral diff of top bots vs our bases, from full replays.

Cohorts: replay dirs (recon/intel/<name>/ with meta.json) and locally generated
selfplay dumps (same step structure). For each target player we classify every
launch via orbital.first_collision (exact engine-rule projection) and aggregate
behavioral fingerprints.

  .venv/bin/python analyze_replays.py
"""
import json, os, glob, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orbital import first_collision

INTEL = "recon/intel"


def analyze_episode(steps, seats, av):
    """Raw counters for the given seats in one episode."""
    c = defaultdict(float)
    n_steps = len(steps)
    c["turns"] = (n_steps - 1) * len(seats)
    c["games"] = len(seats)
    first_launch = None
    arrivals = defaultdict(set)
    for t in range(n_steps - 1):
        board = steps[t][0]["observation"]
        planets = board.get("planets", [])
        pmap = {p[0]: p for p in planets}
        for seat in seats:
            cell = steps[t + 1][seat] if seat < len(steps[t + 1]) else {}
            act = (cell.get("action") or [])
            for launch in act:
                if not isinstance(launch, (list, tuple)) or len(launch) < 3:
                    continue
                src_id, angle, ships = launch[0], launch[1], launch[2]
                src = pmap.get(src_id)
                if src is None or not ships:
                    continue
                c["launches"] += 1
                c["ships_sent"] += ships
                c["frac_sum"] += min(1.0, ships / max(src[5], 1))
                if first_launch is None:
                    first_launch = t
                if t >= n_steps - 40:
                    c["endgame_launches"] += 1
                kind, pid, eta = first_collision(src, angle, ships, planets, av)
                if kind == "sun":
                    c["tgt_sun"] += 1
                elif kind in ("oob", "none"):
                    c["tgt_oob"] += 1
                else:
                    tgt = pmap.get(pid)
                    owner = tgt[1] if tgt else -1
                    if owner == seat:
                        c["tgt_own"] += 1
                    elif owner == -1:
                        c["tgt_neutral"] += 1
                    else:
                        c["tgt_enemy"] += 1
                    if owner != seat:
                        arrivals[(pid, (t + eta) // 2, seat)].add(src_id)
    c["coord_strikes"] = sum(1 for v in arrivals.values() if len(v) >= 2)
    c["coord_3plus"] = sum(1 for v in arrivals.values() if len(v) >= 3)
    c["first_launch"] = first_launch if first_launch is not None else n_steps
    c["steps"] = n_steps - 1
    return c


def cohort(name, episodes):
    T = defaultdict(float)
    n_ep = 0
    for steps, seats, av, nplayers in episodes:
        c = analyze_episode(steps, seats, av)
        n_ep += 1
        for k, v in c.items():
            T[k] += v
    if not n_ep:
        return None
    L = max(T["launches"], 1e-9)
    cls = max(T["tgt_neutral"] + T["tgt_enemy"] + T["tgt_own"] + T["tgt_sun"] + T["tgt_oob"], 1e-9)
    return {
        "cohort": name, "eps": n_ep,
        "launch/turn": round(T["launches"] / max(T["turns"], 1), 3),
        "fleet_sz": round(T["ships_sent"] / L, 1),
        "frac_garr": round(T["frac_sum"] / L, 3),
        "%neut": round(100 * T["tgt_neutral"] / cls, 1),
        "%enemy": round(100 * T["tgt_enemy"] / cls, 1),
        "%own": round(100 * T["tgt_own"] / cls, 1),
        "%sun/oob": round(100 * (T["tgt_sun"] + T["tgt_oob"]) / cls, 1),
        "coord/100t": round(100 * T["coord_strikes"] / max(T["turns"], 1), 2),
        "coord3+/100t": round(100 * T["coord_3plus"] / max(T["turns"], 1), 2),
        "endgame_l/t": round(T["endgame_launches"] / max(40.0 * T["games"], 1), 3),
        "first_l": round(T["first_launch"] / n_ep, 1),
        "avg_len": round(T["steps"] / n_ep, 0),
    }


def load_intel(dirname, mode=None):
    meta = json.load(open(os.path.join(INTEL, dirname, "meta.json")))
    out = []
    for m in meta:
        fp = os.path.join(INTEL, dirname, f"{m['id']}.json")
        if not os.path.exists(fp):
            continue
        rep = json.load(open(fp))
        steps = rep["steps"]
        nplayers = len(steps[0])
        if mode and nplayers != mode:
            continue
        seat = None
        for i, a in enumerate(m["agents"]):
            if a.get("submissionId") == m["target_sub"]:
                seat = a.get("index", i)
        if seat is None:
            continue
        av = steps[0][0]["observation"].get("angular_velocity", 0.05)
        out.append((steps, [seat], av, nplayers))
    return out


def load_selfplay(pattern, mode=None):
    out = []
    for fp in glob.glob(pattern):
        rep = json.load(open(fp))
        steps = rep["steps"]
        nplayers = len(steps[0])
        if mode and nplayers != mode:
            continue
        av = steps[0][0]["observation"].get("angular_velocity", 0.05)
        out.append((steps, list(range(nplayers)), av, nplayers))
    return out


if __name__ == "__main__":
    rows = []
    for mode in (2, 4):
        for d in ("vickimar", "slawekbiel"):
            if os.path.isdir(os.path.join(INTEL, d)):
                r = cohort(f"{d}_{mode}p", load_intel(d, mode))
                if r:
                    rows.append(r)
        for tag in ("producer", "penguin"):
            r = cohort(f"{tag}_self_{mode}p", load_selfplay(f"recon/selfplay/{tag}_*.json", mode))
            if r:
                rows.append(r)
    keys = list(rows[0].keys())
    widths = {k: max(len(k), *(len(str(r.get(k, ''))) for r in rows)) for k in keys}
    print("  ".join(k.ljust(widths[k]) for k in keys))
    for r in rows:
        print("  ".join(str(r.get(k, '')).ljust(widths[k]) for k in keys))
