"""Generate self-play REPLAYS for policy-BC + value training (the full-path foundation).

Plays diverse games (producer self-play + producer-vs-penguin, 2p AND 4p) on sim.py, saving per
turn: the raw obs (planets/fleets/...) from each live seat's perspective, the ACTION each seat took
(producer/penguin moves), and the final per-seat reward. Feeds:
  - policy-BC: (state, seat-action) -> fast policy net (distill producer).
  - value: (state, eventual outcome) -> value net.
Compute: sim.py 0.03ms/step; producer ~10.5ms/call (threads=1) -> ~5s/game -> thousands/night local.

  .venv/bin/python gen_replays.py [n_games] [seed_base] [jobs] [out_dir]
"""
from __future__ import annotations
import os, sys, json, copy, time, pickle, random
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROD = os.path.join(HERE, "submissions", "producer_v2s")
PENG = os.path.join(HERE, "submissions", "penguin_v1")
MAX_STEPS = 498
SAVE_EVERY = 2          # store every 2nd turn's state (compact)


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings; warnings.filterwarnings("ignore")


_G = {}


def _load():
    if _G:
        return _G
    sys.path.insert(0, HERE); sys.path.insert(0, PROD)
    import torch; torch.set_grad_enabled(False); torch.set_num_threads(1)
    import sim as S
    import main as pm
    from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves
    _G.update(S=S, pm=pm, sot=single_obs_to_tensor, sam=sparse_action_row_to_moves,
              BASE=pm.ProducerLiteConfig(), C4=pm.CONFIG_4P)
    return _G


def _obs(state, pid, players):
    return {"planets": [list(p) for p in state["planets"]], "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state["initial_planets"]], "comets": state["comets"],
            "comet_planet_ids": list(state["comet_planet_ids"]), "angular_velocity": state["angular_velocity"],
            "next_fleet_id": state["next_fleet_id"], "step": state["step"], "player": pid,
            "episode_steps": MAX_STEPS, "remainingOverageTime": 2.0}


def _producer(g, state, pid, mem, players):
    o = _obs(state, pid, players)
    ot = g["sot"](o, player_id=pid)
    cfg = g["C4"] if players >= 4 else g["BASE"]
    row = g["pm"].run_turn(ot, config=cfg, player_count=players, memory=mem)
    return g["sam"](row, o, player_id=pid)


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _initial(g, seed, players):
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": seed}, debug=False); env.reset(players)
    return g["S"].state_from_obs(env.steps[0][0]["observation"])


def _one_game(args):
    seed, players = args
    g = _load(); state = _initial(g, seed, players)
    mems = [g["pm"].ProducerLiteMemory() for _ in range(players)]
    turns = []   # list of {t, planets, fleets, actions:[per-seat]}
    for t in range(MAX_STEPS):
        acts = [_producer(g, state, pid, mems[pid], players) for pid in range(players)]
        if t % SAVE_EVERY == 0:
            turns.append({"t": t,
                          "planets": [list(p) for p in state["planets"]],
                          "fleets": [[f[1], f[6]] for f in state["fleets"]],   # [owner, ships]
                          "actions": [list(a) for a in acts]})
        g["S"].step(state, acts, players)
        if sum(1 for p in range(players) if not _elim(state, p)) <= 1:
            break
    sc = g["S"].score(state, players); mx = max(sc)
    rewards = [1 if (mx > 0 and sc[i] == mx) else (-1 if mx > 0 else 0) for i in range(players)]
    return {"seed": seed, "players": players, "rewards": rewards,
            "final_score": [round(x, 1) for x in sc], "turns": turns}


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seed_base = int(sys.argv[2]) if len(sys.argv) > 2 else 500000
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    out_dir = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, "data", "replays")
    os.makedirs(out_dir, exist_ok=True)
    # mix 2p and 4p
    tasks = [(seed_base + i, (2 if i % 3 else 4)) for i in range(n_games)]
    t0 = time.time(); games = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for k, gm in enumerate(ex.map(_one_game, tasks, chunksize=1)):
            games.append(gm)
            if (k + 1) % 20 == 0:
                print(f"...{k+1}/{n_games}  {time.time()-t0:.0f}s", flush=True)
                pickle.dump(games, open(os.path.join(out_dir, f"replays_{seed_base}.pkl"), "wb"))
    pickle.dump(games, open(os.path.join(out_dir, f"replays_{seed_base}.pkl"), "wb"))
    nstates = sum(len(g["turns"]) for g in games)
    print(f"DONE {len(games)} games, {nstates} states, wall={time.time()-t0:.0f}s -> {out_dir}/replays_{seed_base}.pkl")


if __name__ == "__main__":
    main()
