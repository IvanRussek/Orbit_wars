"""
Value-distillation data generator: diverse-pool games, per-turn compact
snapshots + final outcome per player. Output: one jsonl.gz per game.

  python gen_value_data3.py <outdir> <n_games> [--jobs 20]

v3: pool extended with beta4p_3_2 and v5_mirror; seed base 20_000 so games
never collide with the v2 dataset (base 10_000).
"""
import os, sys, json, gzip, random, argparse, warnings
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
POOL = [
    ("v2s", os.path.join(HERE, "producer_v2s/main.py")),
    ("vanilla", os.path.join(HERE, "kuni05_producer_1240.py")),
    ("penguin", os.path.join(HERE, "penguin069_vk_edits.py")),
    ("beta4p32", os.path.join(HERE, "beta4p_3_2/main.py")),
    ("v5mirror", os.path.join(HERE, "v5_mirror/main.py")),
]


def one_game(task):
    seed, players, agent_ids = task
    import warnings, contextlib, io
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    try:
        env.run([POOL[i][1] for i in agent_ids])
    except Exception as e:
        return None
    steps = env.steps
    final = steps[-1]
    rewards = [s.reward if s.reward is not None else -1 for s in final]
    rows = []
    for t in range(0, len(steps), 2):                       # every 2nd turn is plenty
        board = steps[t][0].observation
        planets = [[p[0], p[1], round(p[2], 2), round(p[3], 2), round(p[4], 2),
                    round(p[5], 1)] + ([round(p[6], 2)] if len(p) > 6 else [])
                   for p in board["planets"]]
        fleets = [[f[1], round(f[6], 1)] for f in board.get("fleets", [])]  # owner, ships only
        rows.append({"t": t, "planets": planets, "fleets": fleets})
    return {"seed": seed, "players": players,
            "agents": [POOL[i][0] for i in agent_ids],
            "rewards": rewards, "n_steps": len(steps), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("n_games", type=int)
    ap.add_argument("--jobs", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rng = random.Random(123)
    tasks = []
    for g in range(args.n_games):
        players = 2 if g % 2 == 0 else 4
        # v2s always present; opponents drawn from pool (mirror allowed)
        ids = [0] + [rng.randrange(len(POOL)) for _ in range(players - 1)]
        rng.shuffle(ids)
        tasks.append((20_000 + g, players, ids))
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for res in ex.map(one_game, tasks, chunksize=1):
            done += 1
            if res is not None:
                fp = os.path.join(args.outdir, f"g{res['seed']}.jsonl.gz")
                with gzip.open(fp, "wt") as f:
                    f.write(json.dumps(res))
            if done % 50 == 0:
                print(f"{done}/{len(tasks)}", flush=True)
    print("VALUE_DATA_DONE")


if __name__ == "__main__":
    main()
