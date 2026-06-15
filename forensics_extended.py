import os, sys, json, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = "/home/max/kaggle/orbit-wars"
sys.path.insert(0, HERE)

def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"

def _load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

def _game_detail(args):
    seed, seat_idx = args
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    
    pcrux = _load(os.path.join(HERE, "submissions/pcrux_pess/main.py"), "pcrux_main")
    prod = _load(os.path.join(HERE, "submissions/producer_v2s/main.py"), "prod_main")
    
    agents = [pcrux.agent, prod.agent] if seat_idx == 0 else [prod.agent, pcrux.agent]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    
    st = env.steps[-1]
    rew = [s.get("reward") for s in st]
    valid = [r for r in rew if r is not None]
    pcrux_seat = seat_idx
    pcrux_win = 1 if (valid and rew[pcrux_seat] == max(valid) and max(valid) > 0) else 0
    
    planets_traj = []
    ships_traj = []
    action_counts = []
    
    for step_idx, step in enumerate(env.steps):
        obs = step[pcrux_seat].get("observation", {})
        planets = obs.get("planets", [])
        fleets = obs.get("fleets", [])
        
        my_planets = sum(1 for p in planets if len(p) > 1 and p[1] == pcrux_seat)
        my_ships = (sum(p[5] for p in planets if len(p) > 1 and p[1] == pcrux_seat) +
                    sum(f[6] for f in fleets if len(f) > 1 and f[1] == pcrux_seat))
        planets_traj.append(my_planets)
        ships_traj.append(my_ships)
        
        if step_idx < len(env.steps) - 1:
            cell = env.steps[step_idx][pcrux_seat] if pcrux_seat < len(env.steps[step_idx]) else {}
            act = cell.get("action", [])
            action_counts.append(len(act) if act else 0)
    
    first_loss_step = None
    if ships_traj and max(ships_traj) > 0:
        peak = max(ships_traj)
        for t, s in enumerate(ships_traj):
            if s < peak * 0.5:
                first_loss_step = t
                break
    
    comet_pattern = {}
    for comet_t in [50, 150, 250, 350, 450]:
        if comet_t < len(ships_traj):
            before = ships_traj[max(0, comet_t-2)]
            after = ships_traj[min(len(ships_traj)-1, comet_t+5)]
            comet_pattern[comet_t] = {"before": before, "after": after, "drop": before - after}
    
    return {
        "seed": seed,
        "seat": seat_idx,
        "win": pcrux_win,
        "steps": len(env.steps),
        "ships_start": ships_traj[0] if ships_traj else 0,
        "ships_end": ships_traj[-1] if ships_traj else 0,
        "ships_peak": max(ships_traj) if ships_traj else 0,
        "planets_start": planets_traj[0] if planets_traj else 0,
        "planets_end": planets_traj[-1] if planets_traj else 0,
        "first_loss_step": first_loss_step,
        "avg_launches_per_turn": np.mean(action_counts) if action_counts else 0,
        "comet_impacts": comet_pattern,
    }

def main():
    n_pairs = 10
    seed_base = 700000
    jobs = 8
    
    tasks = []
    for i in range(n_pairs):
        tasks.append((seed_base + i, 0))
        tasks.append((seed_base + i, 1))
    
    print(f"Extended forensics: {n_pairs} pairs (both seats)...")
    games = []
    t0 = time.time()
    
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for r in ex.map(_game_detail, tasks, chunksize=1):
            games.append(r)
            if len(games) % 4 == 0:
                w = sum(x["win"] for x in games)
                print(f"  ...{len(games)}/{len(tasks)} wr={w/len(games):.1%}", flush=True)
    
    losses = [g for g in games if not g["win"]]
    wins = [g for g in games if g["win"]]
    
    print(f"\n{'='*70}")
    print(f"EXTENDED FORENSICS: {len(wins)} wins, {len(losses)} losses (WR={len(wins)/len(games):.1%})")
    print(f"Wall time: {time.time()-t0:.0f}s\n")
    
    print(f"WINS (n={len(wins)}):")
    print(f"  Avg game length: {np.mean([g['steps'] for g in wins]):.0f}")
    print(f"  Avg ships spawned (peak): {np.mean([g['ships_peak'] for g in wins]):.0f}")
    print(f"  Avg launches/turn: {np.mean([g['avg_launches_per_turn'] for g in wins]):.2f}")
    
    if losses:
        print(f"\nLOSSES (n={len(losses)}):")
        print(f"  Avg game length: {np.mean([g['steps'] for g in losses]):.0f}")
        print(f"  Avg ships spawned (peak): {np.mean([g['ships_peak'] for g in losses]):.0f}")
        print(f"  Avg launches/turn: {np.mean([g['avg_launches_per_turn'] for g in losses]):.2f}")
        
        first_losses = [g['first_loss_step'] for g in losses if g['first_loss_step'] is not None]
        if first_losses:
            print(f"  When ship collapse starts: {np.mean(first_losses):.0f} (median {np.median(first_losses):.0f})")
        
        comet_impacts = defaultdict(list)
        for g in losses:
            for comet_t, info in g['comet_impacts'].items():
                if info['before'] > 0:
                    comet_impacts[comet_t].append(info['drop'])
        
        print(f"\n  COMET WINDOW IMPACTS:")
        for comet_t in [50, 150, 250, 350, 450]:
            if comet_t in comet_impacts and comet_impacts[comet_t]:
                avg_drop = np.mean(comet_impacts[comet_t])
                print(f"    t={comet_t}: avg ship drop = {avg_drop:.0f}")
        
        print(f"\n  INDIVIDUAL LOSS CASES:")
        for g in sorted(losses, key=lambda x: x['steps']):
            print(f"    Seed {g['seed']:6d} seat {g['seat']}: "
                  f"len={g['steps']:3d}, peak_ships={g['ships_peak']:4.0f}, "
                  f"first_loss_t={g['first_loss_step']}, launches/t={g['avg_launches_per_turn']:.2f}")

if __name__ == "__main__":
    main()
