"""Action-interface diagnostic: is the learned path stuck on a LABEL bug, not features?

The az BC label pipeline (az_distill._labels) does NOT use the producer's intended target;
it RE-DERIVES it via first_collision(from, angle, ships). Producers aim where a planet WILL
be (orbit), so first_collision can miss -> the launch is dropped from the labels. If a large
fraction of the producer's real launches are dropped, the net is trained on a corrupted
target distribution -> caps near 0 regardless of architecture.

This probe plays producer-vs-producer and measures, per move:
  issued   = producer launches with ships>0 from an owned planet
  labeled  = of those, how many first_collision maps to a valid target-planet index
  -> launch-label SURVIVAL rate. Low survival = the bug. ~1.0 = labels are clean (so the
     cap is features/credit, and relpos/RL is the right path).

  python az_label_probe.py [n_games=8] [jobs=8]
"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim as S
from orbital import first_collision

_PM = None; _MAXS = 498


def _init():
    global _PM
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import importlib.util, warnings
    warnings.filterwarnings("ignore")
    sp = importlib.util.spec_from_file_location("prod", os.path.join(HERE, "submissions", "producer_v2s", "main.py"))
    m = importlib.util.module_from_spec(sp); sys.modules["prod"] = m; sp.loader.exec_module(m); _PM = m


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state.get("initial_planets", [])],
            "comets": state.get("comets", []), "comet_planet_ids": list(state.get("comet_planet_ids", [])),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state.get("next_fleet_id", 0),
            "step": state.get("step", 0), "player": pid, "episode_steps": _MAXS, "remainingOverageTime": 2.0}


def _probe_move(planets, av, action):
    """Returns (issued, labeled_planet, hit_self, hit_other_kind, dropped_none)."""
    pmap = {p[0]: p for p in planets}; idx_of = {p[0]: i for i, p in enumerate(planets)}
    issued = labeled = hit_self = other = dropped = 0
    for l in action or []:
        if not isinstance(l, (list, tuple)) or len(l) < 3 or pmap.get(l[0]) is None or l[2] <= 0:
            continue
        issued += 1
        kind, pid, _ = first_collision(pmap[l[0]], l[1], l[2], planets, av)
        if kind == "planet" and pid in idx_of:
            if pid == l[0]:
                hit_self += 1
            else:
                labeled += 1
        elif kind == "planet":
            other += 1          # hit a planet not in index (shouldn't happen)
        else:
            dropped += 1        # None / sun / out-of-bounds -> launch lost as a label
    return issued, labeled, hit_self, other, dropped


def _gen(args):
    seed, players = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    try:
        env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(players)
        state = S.state_from_obs(env.steps[0][0]["observation"])
    except Exception:
        return None
    av = state["angular_velocity"]
    mems = [_PM.ProducerLiteMemory() for _ in range(players)]
    cfg = lambda: (_PM.CONFIG_4P if players >= 4 else _PM.ProducerLiteConfig())
    agg = np.zeros(5, dtype=np.int64)
    for t in range(0, 250):
        if not any(p[1] >= 0 for p in state["planets"]):
            break
        acts = []
        for pid in range(players):
            o = _obs(state, pid)
            ot = _PM.single_obs_to_tensor(o, player_id=pid)
            row = _PM.run_turn(ot, config=cfg(), player_count=players, memory=mems[pid])
            mv = _PM.sparse_action_row_to_moves(row, o, player_id=pid)
            acts.append(mv)
            if pid < 2:
                agg += np.array(_probe_move(state["planets"], av, mv))
        S.step(state, acts, players)
    return agg


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    from multiprocessing import get_context
    tot = np.zeros(5, dtype=np.int64)
    with get_context("spawn").Pool(jobs, initializer=_init) as pool:
        for r in pool.imap_unordered(_gen, [(700000 + i, 2) for i in range(n)]):
            if r is not None:
                tot += r
    issued, labeled, hit_self, other, dropped = tot
    print(f"\n=== producer launch-label survival ({n} games) ===")
    print(f"issued launches:        {issued}")
    print(f"labeled (valid target): {labeled}  ({labeled/max(1,issued):.1%})  <-- SURVIVAL")
    print(f"hit own planet (self):  {hit_self}  ({hit_self/max(1,issued):.1%})")
    print(f"dropped (None/sun/oob): {dropped}  ({dropped/max(1,issued):.1%})  <-- lost as labels")
    print(f"hit non-indexed planet: {other}")
    surv = labeled / max(1, issued)
    print(f"\nVERDICT: survival={surv:.1%} -> " +
          ("LABEL BUG: most producer launches don't map to a target -> corrupted BC labels (cheap unlock: use exact target)."
           if surv < 0.70 else
           "labels are CLEAN -> the cap is features/credit-assignment, not the label pipeline (relpos/RL is the right path)."))


if __name__ == "__main__":
    main()
