"""Quick STRENGTH gate: agents/jake_hand vs producer_v2s in sim.py, 2p,
seat-balanced. Tells us if a from-scratch enemy-prod stream bot can compete
(orthogonal to move-match). win = reward[seat]==max.

  .venv/bin/python jh_gate.py [n_pairs] [seed_base] [jobs] [params_json]
"""
import os, sys, json, copy, time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROD = os.path.join(HERE, "submissions", "producer_v2s")
MAX_STEPS = 498; NA = 2
_PARAMS = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


_G = {}


def _load():
    if _G:
        return _G
    sys.path.insert(0, HERE); sys.path.insert(0, PROD); sys.path.insert(0, os.path.join(HERE, "agents"))
    import torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    import sim as S, main as pm, jake_hand as jh
    from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves
    p = dict(jh.PARAMS)
    if _PARAMS:
        p.update(_PARAMS)
    _G.update(S=S, pm=pm, jh=jh, sot=single_obs_to_tensor, sam=sparse_action_row_to_moves,
              BASE=pm.ProducerLiteConfig(), JP=p)
    return _G


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state["initial_planets"]], "comets": state["comets"],
            "comet_planet_ids": list(state["comet_planet_ids"]), "angular_velocity": state["angular_velocity"],
            "next_fleet_id": state["next_fleet_id"], "step": state["step"], "player": pid, "episode_steps": MAX_STEPS}


def _prod(g, state, pid, mem):
    o = _obs(state, pid); ot = g["sot"](o, player_id=pid)
    row = g["pm"].run_turn(ot, config=g["BASE"], player_count=NA, memory=mem)
    return g["sam"](row, o, player_id=pid)


def _jh(g, state, pid):
    try:
        return g["jh"].jake_move(_obs(state, pid), params=g["JP"])
    except Exception:
        return []


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _initial(g, seed):
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(NA)
    return g["S"].state_from_obs(env.steps[0][0]["observation"])


def _game(args):
    seed, jh_seat = args
    g = _load(); state = _initial(g, seed)
    mem = g["pm"].ProducerLiteMemory()
    for t in range(MAX_STEPS):
        if jh_seat == 0:
            a0 = _jh(g, state, 0); a1 = _prod(g, state, 1, mem)
        else:
            a0 = _prod(g, state, 0, mem); a1 = _jh(g, state, 1)
        g["S"].step(state, [a0, a1], NA)
        if _elim(state, 0) or _elim(state, 1):
            break
    sc = g["S"].score(state, NA); mx = max(sc)
    jh_score = sc[jh_seat]
    res = 1 if (mx > 0 and jh_score == mx) else (0 if mx <= 0 else -1)
    return {"seed": seed, "jh_seat": jh_seat, "jh_win": 1 if res == 1 else 0, "score": [round(x, 1) for x in sc]}


def main():
    n_pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    seed_base = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    tasks = []
    for i in range(n_pairs):
        tasks.append((seed_base + i, 0)); tasks.append((seed_base + i, 1))
    t0 = time.time(); games = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for r in ex.map(_game, tasks, chunksize=1):
            games.append(r)
    wins = sum(x["jh_win"] for x in games); n = len(games)
    print(f"jake_hand vs producer_v2s  2p seat-balanced  n={n} ({n_pairs} pairs)")
    print(f"jake_hand WIN-RATE = {wins/n:.3f}  ({wins}/{n})   wall={time.time()-t0:.0f}s")
    # eliminations of jake_hand
    elim = sum(1 for x in games if x["jh_win"] == 0)
    print(f"non-wins {elim}/{n}")


if __name__ == "__main__":
    main()
