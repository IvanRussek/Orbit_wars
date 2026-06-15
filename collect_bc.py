"""
Behavior-cloning trajectory collector. Runs strong teacher bots head-to-head on
the real engine and records (state, expert_action) per step, tagged with teacher
id and eventual game winner so we can stratify / filter to winning play.

Usage: collect_bc.py <seed_start> <n_games> <out.pkl>
Runs as one shard; launch several with disjoint seed ranges for throughput.
"""
import sys, os, pickle, importlib.util, warnings, itertools, random
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import contextlib, io
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make

TEACHERS = {
    "safar1":  "opponents/safar1_lb-score-1101.py",
    "shuming": "opponents/shummingfang_orbit-wars-exp30.py",
    "marwan":  "opponents/marwanashref_agent-smith-1000lb.py",
    "suneet":  "opponents/suneetsaini.py",
    "ajay":    "opponents/ajayrao43_oribt-war-12.py",
    "roman":   "opponents/romantamrazov.py",
}

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.agent

def snapshot(obs):
    return {
        "player": obs["player"], "step": obs.get("step", 0),
        "av": obs["angular_velocity"],
        "planets": [list(p) for p in obs["planets"]],
        "fleets": [list(f) for f in obs.get("fleets", [])],
    }

def main():
    seed_start = int(sys.argv[1]); n_games = int(sys.argv[2]); out = sys.argv[3]
    funcs = {k: load(v, k) for k, v in TEACHERS.items()}
    pairs = list(itertools.permutations(TEACHERS.keys(), 2))  # ordered: seat matters
    samples = []
    games_done = 0
    for g in range(n_games):
        seed = seed_start + g
        ta, tb = pairs[seed % len(pairs)]
        rec = [[], []]  # per-seat (state, action) lists
        def wrap(fn, seat):
            def w(obs, config=None):
                a = fn(obs, config)
                rec[seat].append((snapshot(obs), a))
                return a
            return w
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        try:
            env.run([wrap(funcs[ta], 0), wrap(funcs[tb], 1)])
        except Exception:
            continue
        final = env.steps[-1]
        rewards = [s.reward for s in final]
        winner = 0 if rewards[0] > rewards[1] else (1 if rewards[1] > rewards[0] else -1)
        teach = [ta, tb]
        for seat in (0, 1):
            won = (winner == seat)
            for st, act in rec[seat]:
                samples.append({"teacher": teach[seat], "won": won,
                                "state": st, "action": act, "seed": seed})
        games_done += 1
        if games_done % 10 == 0:
            with open(out, "wb") as f:
                pickle.dump(samples, f)
            print(f"[{out}] games={games_done}/{n_games} samples={len(samples)}", flush=True)
    with open(out, "wb") as f:
        pickle.dump(samples, f)
    print(f"[{out}] DONE games={games_done} samples={len(samples)}", flush=True)

if __name__ == "__main__":
    main()
