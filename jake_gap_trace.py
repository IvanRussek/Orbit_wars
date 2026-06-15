"""Divergence trace: run producer_v2s on Jake's obs each turn; catalog deltas.

  .venv/bin/python jake_gap_trace.py <epid> [epid...]
"""
import json, os, sys, math, collections, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jake_gap as jg   # reuses producer import + helpers
from orbital import first_collision

import torch


def trace_game(m, verbose_turns=()):
    rep = json.load(open(os.path.join(jg.BULK, f"{m['id']}.json")))
    steps = rep["steps"]
    seat = jg.jake_seat(m)
    av = steps[0][0]["observation"].get("angular_velocity", 0.05)
    runtime = jg.pm.ProducerLiteRuntime()
    cat = collections.Counter()
    events = []
    planets_t = []   # (jake_planets, opp_planets, jake_ships, opp_ships)
    for t in range(len(steps) - 1):
        board = steps[t][0]["observation"]
        planets = board.get("planets", [])
        fleets = board.get("fleets", [])
        jp = sum(1 for p in planets if p[1] == seat)
        op = sum(1 for p in planets if p[1] >= 0 and p[1] != seat)
        js = sum(p[5] for p in planets if p[1] == seat) + sum(f[6] for f in fleets if f[1] == seat)
        os_ = sum(p[5] for p in planets if p[1] >= 0 and p[1] != seat) + sum(
            f[6] for f in fleets if f[1] >= 0 and f[1] != seat)
        planets_t.append((jp, op, js, os_))
        obs = dict(board); obs["player"] = seat
        with torch.no_grad():
            prod_moves = jg.pm.agent(obs) if False else None
        # use a fresh-runtime call (module _RUNTIME memory would leak across games)
        with torch.no_grad():
            ot = jg.single_obs_to_tensor(obs, player_id=seat)
            row = runtime.tensor_action(ot)
            prod_moves = jg.sparse_action_row_to_moves(row, obs, player_id=seat)
        jake = jg.resolve_action(steps[t + 1][seat].get("action") or [], planets, av)
        prod = jg.resolve_action(prod_moves, planets, av)
        jt = {(x[0], x[4]) for x in jake if x[3] == "planet"}
        pt = {(x[0], x[4]) for x in prod if x[3] == "planet"}
        pmap = {p[0]: p for p in planets}
        own_t_j = {x[4] for x in jake if x[3] == "planet" and pmap[x[4]][1] == seat}
        own_t_p = {x[4] for x in prod if x[3] == "planet" and pmap[x[4]][1] == seat}
        atk_t_j = {x[4] for x in jake if x[3] == "planet" and pmap[x[4]][1] != seat}
        atk_t_p = {x[4] for x in prod if x[3] == "planet" and pmap[x[4]][1] != seat}
        if not jake and not prod:
            cat["both_noop"] += 1
        elif jake and not prod:
            cat["jake_only_launch"] += 1
            events.append((t, "jake_only", jake, []))
        elif prod and not jake:
            cat["prod_only_launch"] += 1
            events.append((t, "prod_only", [], prod))
        else:
            if atk_t_j == atk_t_p and own_t_j == own_t_p:
                # same targets; size deltas?
                szj = {(x[0], x[4]): x[2] for x in jake if x[3] == "planet"}
                szp = {(x[0], x[4]): x[2] for x in prod if x[3] == "planet"}
                same_pair = set(szj) & set(szp)
                if same_pair and any(abs(szj[k] - szp[k]) > max(2, 0.15 * szp[k]) for k in same_pair):
                    cat["same_tgt_diff_size"] += 1
                    events.append((t, "size", jake, prod))
                else:
                    cat["agree"] += 1
            elif atk_t_j != atk_t_p:
                cat["diff_attack_tgt"] += 1
                events.append((t, "atk_tgt", jake, prod))
            else:
                cat["diff_own_logistics"] += 1
                events.append((t, "logi", jake, prod))
        if t in verbose_turns:
            print(f"t={t} JAKE: {[(x[0],x[4],int(x[2]),x[3],round(x[5],1)) for x in jake]}")
            print(f"      PROD: {[(x[0],x[4],int(x[2]),x[3],round(x[5],1)) for x in prod]}")
    return cat, events, planets_t


if __name__ == "__main__":
    ids = [int(x) for x in sys.argv[1:]]
    metas = {m["id"]: m for m in jg.two_p_games()}
    agg = collections.Counter()
    for epid in ids:
        m = metas[epid]
        t0 = time.time()
        cat, events, ptr = trace_game(m)
        agg.update(cat)
        n = sum(cat.values())
        opp = [a for a in m["agents"] if a.get("submissionId") != m.get("target_sub")][0]
        print(f"\n=== game {epid} (jake vs {opp['initialScore']:.0f}, reward={[a['reward'] for a in m['agents'] if a.get('submissionId')==m.get('target_sub')][0]}) "
              f"{n} turns, {time.time()-t0:.0f}s ===")
        for c, k in cat.most_common():
            print(f"  {c:22s} {k:5d} {k/n:.1%}")
        # tempo: planets at t30/60/90/120
        for tt in (30, 60, 90, 150):
            if tt < len(ptr):
                jp, op, js, os_ = ptr[tt]
                print(f"  t={tt}: planets {jp}v{op}, ships {int(js)}v{int(os_)}")
        # dump first 12 interesting events
        ev_path = os.path.join(jg.HERE, "recon", f"jake_trace_{epid}.json")
        json.dump([(t, k, j, p) for (t, k, j, p) in events], open(ev_path, "w"))
        print("  events saved:", ev_path, len(events))
    print("\n=== AGGREGATE over traced games ===")
    n = sum(agg.values())
    for c, k in agg.most_common():
        print(f"  {c:22s} {k:5d} {k/n:.1%}")
