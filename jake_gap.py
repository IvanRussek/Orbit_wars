"""JAKE GAP forensics: divergence trace + out-of-candidate-space launch taxonomy.

Subcommands:
  taxonomy [N]      classify every Jake launch in N sampled 2p games against the
                    EXACT producer_v2s candidate space (sources/targets/floor/drain)
  trace <epid>...   per-turn divergence catalog: run producer_v2s on Jake's obs,
                    compare its action with Jake's actual action
  overage           remainingOverageTime drain: Jake vs opponents (search signal)
"""
import json, os, sys, math, collections, importlib.util, time

HERE = os.path.dirname(os.path.abspath(__file__))
BULK = os.path.join(HERE, "recon", "intel", "jake_bulk")
PROD = os.path.join(HERE, "submissions", "producer_v2s")
sys.path.insert(0, HERE)
sys.path.insert(0, PROD)

from orbital import first_collision  # noqa: E402

import torch  # noqa: E402
from orbit_lite.obs import parse_obs  # noqa: E402
from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves  # noqa: E402
from orbit_lite.movement_step import ensure_planet_movement  # noqa: E402
from orbit_lite.distance_cache import build_distance_cache  # noqa: E402
from orbit_lite.planner_core import (  # noqa: E402
    build_target_shortlist, _candidate_indices, safe_drain, capture_floor,
    reinforcement_timing_factor,
)

spec = importlib.util.spec_from_file_location("producer_main", os.path.join(PROD, "main.py"))
pm = importlib.util.module_from_spec(spec)
sys.modules["producer_main"] = pm
spec.loader.exec_module(pm)


def load_meta():
    return json.load(open(os.path.join(BULK, "meta.json")))


def jake_seat(m):
    for i, a in enumerate(m["agents"]):
        if a.get("submissionId") == m.get("target_sub"):
            return a.get("index", i)
    return None


def two_p_games():
    out = []
    for m in load_meta():
        fp = os.path.join(BULK, f"{m['id']}.json")
        if not os.path.exists(fp) or len(m["agents"]) != 2:
            continue
        out.append(m)
    return out


def resolve_action(acts, planets, av):
    """[(src, angle, ships, kind, tgt, eta), ...] via exact swept-collision replay."""
    pmap = {p[0]: p for p in planets}
    out = []
    for l in acts or []:
        if not isinstance(l, (list, tuple)) or len(l) < 3:
            continue
        src = pmap.get(l[0])
        if src is None or l[2] <= 0:
            continue
        kind, pid, eta = first_collision(src, l[1], l[2], planets, av)
        out.append((l[0], l[1], float(l[2]), kind, pid, eta))
    return out


class Gates:
    """Exact producer_v2s candidate-space gates for one obs (2p config)."""

    def __init__(self, obs_tensors, config, movement, seat):
        self.config = config
        obs = parse_obs(obs_tensors)
        self.obs = obs
        P = obs.P
        pid = int(seat)
        cache = build_distance_cache(movement, max_k=int(config.horizon))
        H = int(config.horizon)
        status = movement.garrison_status(max_horizon=H)
        H_axis = int(status.ships.shape[-1])
        Hh = max(H_axis - 1, 0)
        K_eta = max(1, min(int(config.horizon), Hh))
        self.K_eta = K_eta

        source_mask = obs.owned & obs.alive & (obs.ships >= float(config.min_ships_to_launch))
        S_cap = max(1, min(int(config.max_sources_per_lane), P))
        src_idx, src_exists = _candidate_indices(obs.ships, source_mask, S_cap)
        self.source_set = set(src_idx[src_exists].tolist()) if bool(src_exists.any()) else set()

        tgt_idx, tgt_exists = build_target_shortlist(
            obs, obs_tensors, status, cache, config=config, K_eta=K_eta, H=Hh,
            prod=movement.planet_prod, source_mask=source_mask)
        n_attack = max(1, min(int(config.max_offensive_targets), P))
        atk = tgt_idx[:n_attack][tgt_exists[:n_attack]]
        dfn = tgt_idx[n_attack:][tgt_exists[n_attack:]]
        self.attack_set = set(atk.tolist())
        self.def_set = set(dfn.tolist())

        # safe_drain for ALL planets (we'll index by src slot)
        all_idx = torch.arange(P)
        H_eff = torch.full((), float(Hh), dtype=obs.ships.dtype)
        self.drain = safe_drain(status, source_idx=all_idx, source_ships=obs.ships,
                                H_eff=H_eff, player_id=pid)

        # capture floor (with v2s reinforcement margin) for ALL planets
        beta = float(config.reinforce_size_beta)
        reinforcement = None
        if beta > 0.0:
            em = pm.cheap_enemy_pressure(obs, cache, horizon=float(K_eta), player_id=pid)
            k_arange = torch.arange(1, K_eta + 1, dtype=obs.ships.dtype)
            rho = reinforcement_timing_factor(
                k_arange, eta_free=float(config.reinforce_eta_free),
                eta_scale=float(config.reinforce_eta_scale))
            reinforcement = beta * rho.view(1, K_eta) * em.view(P, 1)
        self.floor = capture_floor(status, target_idx=all_idx, k_max=K_eta,
                                   capture_overhead=1.0, player_id=pid,
                                   reinforcement=reinforcement)  # [P, K]
        # bare floor (no reinforcement margin) for "is it undersized vs raw defenders"
        self.floor_bare = capture_floor(status, target_idx=all_idx, k_max=K_eta,
                                        capture_overhead=1.0, player_id=pid,
                                        reinforcement=None)

    def floor_at(self, tgt, eta, bare=False):
        K = self.floor.shape[-1]
        k = min(max(int(math.ceil(eta)), 1), K) - 1
        f = self.floor_bare if bare else self.floor
        return float(f[tgt, k])


def slot_of(planets, pid):
    for i, p in enumerate(planets):
        if p[0] == pid:
            return i
    return None


def classify_game(m, sample_stride=1, max_steps=None):
    """Run gate classification for one 2p game. Returns per-launch records."""
    rep = json.load(open(os.path.join(BULK, f"{m['id']}.json")))
    steps = rep["steps"]
    seat = jake_seat(m)
    av = steps[0][0]["observation"].get("angular_velocity", 0.05)
    config = pm.ProducerLiteConfig()
    mcfg = pm._movement_config(config, player_count=2)
    movement = None
    recs = []
    T = len(steps) - 1 if max_steps is None else min(len(steps) - 1, max_steps)
    recent_strikes = {}  # tgt_pid -> last strike turn (double-tap detection)
    for t in range(0, T, sample_stride):
        board = steps[t][0]["observation"]
        planets = board.get("planets", [])
        acts = steps[t + 1][seat].get("action") or []
        if not acts:
            continue
        obs = dict(board)
        obs["player"] = seat
        ot = single_obs_to_tensor(obs, player_id=seat)
        movement = ensure_planet_movement(obs_tensors=ot, expected_cfg=mcfg,
                                          cached_movement=movement)
        g = Gates(ot, config, movement, seat)
        launches = resolve_action(acts, planets, av)
        pmap = {p[0]: p for p in planets}
        # group by target for combo detection
        by_tgt = collections.defaultdict(list)
        for L in launches:
            if L[3] == "planet":
                by_tgt[L[4]].append(L)
        for (src, ang, ships, kind, tgt, eta) in launches:
            r = {"game": m["id"], "t": t, "src": src, "tgt": tgt, "ships": ships,
                 "eta": eta, "kind": kind}
            if kind != "planet":
                r["cat"] = "lost_" + kind
                recs.append(r)
                continue
            sslot = slot_of(planets, src)
            tslot = slot_of(planets, tgt)
            towner = pmap[tgt][1]
            sships = pmap[src][5]
            r["frac"] = ships / max(sships, 1.0)
            r["towner"] = "own" if towner == seat else ("neut" if towner == -1 else "enemy")
            r["src_ok"] = sslot in g.source_set
            r["src_small"] = sships < config.min_ships_to_launch
            r["eta_ok"] = eta <= g.K_eta
            r["drain"] = float(g.drain[sslot])
            r["over_drain"] = ships > r["drain"] + 0.5
            r["n_co"] = len(by_tgt[tgt])           # same-turn same-target sources
            r["co_sum"] = sum(x[2] for x in by_tgt[tgt])
            r["dtap"] = (t - recent_strikes.get(tgt, -99)) <= 5
            if towner == seat:
                r["tgt_ok"] = tslot in g.def_set
                r["cat"] = ("own_def_shortlist" if tslot in g.def_set else
                            ("own_regroup_like" if eta <= config.max_regroup_time
                             else "own_long_chain"))
            else:
                r["tgt_ok"] = tslot in g.attack_set
                fl = g.floor_at(tslot, eta)
                flb = g.floor_at(tslot, eta, bare=True)
                r["floor"] = fl
                r["floor_bare"] = flb
                r["under_floor"] = ships < fl
                r["under_bare"] = ships < flb
                r["combo_clears"] = r["co_sum"] >= flb
                if not r["src_ok"]:
                    r["cat"] = "atk_src_out"
                elif not r["tgt_ok"]:
                    r["cat"] = "atk_tgt_out"
                elif not r["eta_ok"]:
                    r["cat"] = "atk_eta_out"
                elif r["under_floor"]:
                    r["cat"] = "atk_under_floor"
                elif r["drain"] + 0.5 < fl:
                    r["cat"] = "atk_drain_below_floor"   # pair invalid for producer
                else:
                    r["cat"] = "atk_in_space"
                recent_strikes[tgt] = t
            recs.append(r)
    return recs


def cmd_taxonomy(n_games=60, stride=1):
    games = two_p_games()
    games.sort(key=lambda m: m["id"])
    import random
    random.seed(0)
    sample = random.sample(games, min(n_games, len(games)))
    allrec = []
    t0 = time.time()
    for i, m in enumerate(sample):
        try:
            allrec.extend(classify_game(m, sample_stride=stride))
        except Exception as e:
            print("FAIL", m["id"], repr(e))
        if (i + 1) % 5 == 0:
            print(f"...{i+1}/{len(sample)} games, {len(allrec)} launches, {time.time()-t0:.0f}s",
                  flush=True)
    out = os.path.join(HERE, "recon", "jake_taxonomy.json")
    json.dump(allrec, open(out, "w"))
    print("saved", out, len(allrec), "launch records")
    summarize(allrec)


def summarize(recs):
    cats = collections.Counter(r["cat"] for r in recs)
    n = len(recs)
    print(f"\n=== {n} Jake launches ===")
    for c, k in cats.most_common():
        print(f"  {c:24s} {k:6d}  {k/n:.1%}")
    atk = [r for r in recs if r["cat"].startswith("atk")]
    own = [r for r in recs if r["cat"].startswith("own")]
    print(f"\nattack={len(atk)} own-target={len(own)} ({len(own)/max(n,1):.1%})")
    import numpy as np
    if atk:
        fr = np.array([r["frac"] for r in atk])
        print(f"attack frac-of-garrison: p25={np.percentile(fr,25):.2f} p50={np.percentile(fr,50):.2f} p75={np.percentile(fr,75):.2f}")
        uf = [r for r in atk if r.get("under_floor")]
        ub = [r for r in atk if r.get("under_bare")]
        print(f"under v2s-floor: {len(uf)}/{len(atk)} ({len(uf)/len(atk):.1%}); under bare floor: {len(ub)}/{len(atk)} ({len(ub)/len(atk):.1%})")
        combo = [r for r in atk if r["n_co"] > 1]
        print(f"same-turn multi-source strikes: {len(combo)}/{len(atk)} ({len(combo)/len(atk):.1%})")
        ub_solo = [r for r in ub if r["n_co"] == 1]
        ub_combo_ok = [r for r in ub if r["n_co"] > 1 and r.get("combo_clears")]
        print(f"  under-bare solo: {len(ub_solo)}; under-bare but combo clears: {len(ub_combo_ok)}")
        dt = [r for r in atk if r["dtap"]]
        print(f"double-tap (<=5t): {len(dt)}/{len(atk)} ({len(dt)/len(atk):.1%})")
    if own:
        fr = np.array([r["frac"] for r in own])
        print(f"own-target frac: p50={np.percentile(fr,50):.2f}; eta p50={np.percentile([r['eta'] for r in own],50):.0f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "taxonomy"
    if cmd == "taxonomy":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        st = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        cmd_taxonomy(n, st)
    elif cmd == "one":
        m = [x for x in two_p_games() if x["id"] == int(sys.argv[2])][0]
        t0 = time.time()
        recs = classify_game(m, max_steps=int(sys.argv[3]) if len(sys.argv) > 3 else None)
        print(f"{time.time()-t0:.1f}s for {m['id']}")
        summarize(recs)
