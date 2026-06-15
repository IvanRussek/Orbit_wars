"""
Precision fingerprint: how exactly does a bot size and distribute launches?

Per cohort: overkill ratio on capture attempts (sent / needed-at-arrival),
multi-target splitting (one source firing at 2+ targets same turn), tempo
(planets owned over time vs opponent), and parallel capture pressure.

  .venv/bin/python precision_analysis.py
"""
import json, os, glob, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orbital import first_collision

NEUTRAL_PROD = 0.0  # neutral garrisons are static (verified)


def episode_metrics(steps, seats, av):
    c = defaultdict(float)
    overkill = []
    split_turns = 0
    src_turns = 0
    tempo = {}
    n = len(steps)
    for t in range(n - 1):
        board = steps[t][0]["observation"]
        planets = board.get("planets", [])
        pmap = {p[0]: p for p in planets}
        prod = {p[0]: (p[6] if len(p) > 6 else 1.0) for p in planets}
        for seat in seats:
            if t in (20, 40, 60, 90, 130):
                mine = sum(1 for p in planets if p[1] == seat)
                opp = sum(1 for p in planets if p[1] >= 0 and p[1] != seat)
                tempo.setdefault(t, []).append(mine - opp / max(1, len(steps[0]) - 1))
            act = (steps[t + 1][seat].get("action") or [])
            by_src = defaultdict(list)
            for l in act:
                if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None:
                    continue
                src, ang, ships = l[0], l[1], l[2]
                kind, pid, eta = first_collision(pmap[src], ang, ships, planets, av)
                tgt = pmap.get(pid)
                by_src[src].append(pid if tgt is not None else None)
                if tgt is None or tgt[1] == seat:
                    continue
                # capture attempt: needed = garrison at arrival (+prod growth if owned)
                g = tgt[5]
                growth = prod.get(pid, 1.0) * eta if tgt[1] >= 0 else 0.0
                needed = g + growth + 1.0
                if needed > 0 and ships >= 2:
                    overkill.append(ships / needed)
            for src, tgts in by_src.items():
                src_turns += 1
                distinct = set(x for x in tgts if x is not None)
                if len(distinct) >= 2:
                    split_turns += 1
    c["overkill"] = overkill
    c["split_frac"] = split_turns / max(1, src_turns)
    c["tempo"] = tempo
    return c


def cohort(name, episodes):
    ok_all, split, tempo_all = [], [], defaultdict(list)
    for steps, seats, av, npl in episodes:
        m = episode_metrics(steps, seats, av)
        ok_all += m["overkill"]
        split.append(m["split_frac"])
        for t, vals in m["tempo"].items():
            tempo_all[t] += vals
    if not ok_all:
        return None
    ok_all.sort()
    q = lambda p: ok_all[int(p * (len(ok_all) - 1))]
    print(f"{name:24s} eps={len(episodes):3d} capture_attempts={len(ok_all):5d} "
          f"overkill p25={q(.25):.2f} p50={q(.5):.2f} p75={q(.75):.2f} p90={q(.9):.2f} "
          f"| split_frac={sum(split)/len(split):.3f} "
          f"| tempo(planet adv) t40={sum(tempo_all[40])/max(1,len(tempo_all[40])):+.1f} "
          f"t90={sum(tempo_all[90])/max(1,len(tempo_all[90])):+.1f}")


def load_intel(dirname, mode=2):
    meta = json.load(open(f"recon/intel/{dirname}/meta.json"))
    out = []
    for m in meta:
        fp = f"recon/intel/{dirname}/{m['id']}.json"
        if not os.path.exists(fp):
            continue
        rep = json.load(open(fp))
        steps = rep["steps"]
        if len(steps[0]) != mode:
            continue
        seat = None
        for i, a in enumerate(m["agents"]):
            if a.get("submissionId") == m["target_sub"]:
                seat = a.get("index", i)
        if seat is None:
            continue
        av = steps[0][0]["observation"].get("angular_velocity", 0.05)
        out.append((steps, [seat], av, len(steps[0])))
    return out


def load_selfplay(pattern, mode=2):
    out = []
    for fp in glob.glob(pattern):
        rep = json.load(open(fp))
        steps = rep["steps"]
        if len(steps[0]) != mode:
            continue
        av = steps[0][0]["observation"].get("angular_velocity", 0.05)
        out.append((steps, list(range(len(steps[0]))), av, len(steps[0])))
    return out


if __name__ == "__main__":
    for d in ("jakewill", "vickimar", "slawekbiel"):
        if os.path.exists(f"recon/intel/{d}/meta.json"):
            cohort(d + "_2p", load_intel(d, 2))
    cohort("producer_self_2p", load_selfplay("recon/selfplay/producer_2p_*.json", 2))
