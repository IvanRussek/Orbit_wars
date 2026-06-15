"""
LOSS FORENSICS for pcrux_pess vs producer_v2s.
Runs small n=12 games (both seats, real kaggle engine) and analyzes loss patterns.
"""
import os, sys, json, time, pickle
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

def _game(args):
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
    
    # Analyze trajectory: planet/ship counts over time
    planets_trajectory = []
    ships_trajectory = []
    step_range = []
    
    for step_idx, step in enumerate(env.steps):
        if step_idx > len(env.steps) - 1:
            break
        obs = step[pcrux_seat].get("observation", {})
        planets = obs.get("planets", [])
        fleets = obs.get("fleets", [])
        
        # My (pcrux) resources
        my_planets = sum(1 for p in planets if len(p) > 1 and p[1] == pcrux_seat)
        my_ships = (sum(p[5] for p in planets if len(p) > 1 and p[1] == pcrux_seat) +
                    sum(f[6] for f in fleets if len(f) > 1 and f[1] == pcrux_seat))
        planets_trajectory.append(my_planets)
        ships_trajectory.append(my_ships)
        step_range.append(obs.get("step", step_idx))
    
    # Detect loss phase: when did we start losing resources?
    early_loss = False
    mid_loss = False
    late_loss = False
    if len(ships_trajectory) > 1:
        peak = max(ships_trajectory)
        final = ships_trajectory[-1]
        if peak > 0 and final / peak < 0.2:
            # Lost >80% of ships at some point
            for t in range(min(50, len(ships_trajectory))):
                if ships_trajectory[t] < 50:
                    early_loss = True
                    break
            for t in range(50, min(200, len(ships_trajectory))):
                if ships_trajectory[t] < 20:
                    mid_loss = True
                    break
            if not early_loss and not mid_loss:
                late_loss = True
    
    # Detect comet windows (t in 50,150,250,350,450)
    comet_loss = False
    for comet_t in [50, 150, 250, 350, 450]:
        if comet_t < len(ships_trajectory):
            before = ships_trajectory[max(0, comet_t - 2)]
            after = ships_trajectory[min(len(ships_trajectory)-1, comet_t + 5)]
            if before > 0 and after / before < 0.5:
                comet_loss = True
    
    # Passivity: count HOLDs in the moves
    holds = 0
    launches = 0
    for step_idx in range(len(env.steps) - 1):
        cell = env.steps[step_idx][pcrux_seat] if pcrux_seat < len(env.steps[step_idx]) else {}
        act = cell.get("action", [])
        if not act or len(act) == 0:
            holds += 1
        else:
            launches += len(act)
    
    return {
        "seed": seed,
        "pcrux_seat": seat_idx,
        "win": pcrux_win,
        "steps": len(env.steps),
        "final_reward": rew[pcrux_seat] if pcrux_seat < len(rew) else None,
        "planets_start": planets_trajectory[0] if planets_trajectory else 0,
        "planets_end": planets_trajectory[-1] if planets_trajectory else 0,
        "ships_start": ships_trajectory[0] if ships_trajectory else 0,
        "ships_peak": max(ships_trajectory) if ships_trajectory else 0,
        "ships_end": ships_trajectory[-1] if ships_trajectory else 0,
        "early_loss": early_loss,
        "mid_loss": mid_loss,
        "late_loss": late_loss,
        "comet_loss": comet_loss,
        "holds": holds,
        "launches": launches,
    }

def main():
    n_pairs = 6
    seed_base = 700000
    jobs = 8
    
    tasks = []
    for i in range(n_pairs):
        tasks.append((seed_base + i, 0))
        tasks.append((seed_base + i, 1))
    
    print(f"Running forensics: {n_pairs} pairs (both seats), {jobs} workers...")
    games = []
    t0 = time.time()
    
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for r in ex.map(_game, tasks, chunksize=1):
            games.append(r)
            if len(games) % 4 == 0:
                w = sum(x["win"] for x in games)
                print(f"  ...{len(games)}/{len(tasks)} games  wr={w/len(games):.2%}", flush=True)
    
    # Analyze patterns
    losses = [g for g in games if not g["win"]]
    wins = [g for g in games if g["win"]]
    
    print(f"\n{'='*70}")
    print(f"FORENSICS SUMMARY: {len(wins)} wins, {len(losses)} losses (WR={len(wins)/len(games):.1%})")
    print(f"Wall time: {time.time()-t0:.0f}s")
    
    if losses:
        print(f"\n{'-'*70}")
        print(f"LOSS PATTERNS (n={len(losses)})")
        early = sum(1 for g in losses if g["early_loss"])
        mid = sum(1 for g in losses if g["mid_loss"])
        late = sum(1 for g in losses if g["late_loss"])
        comet = sum(1 for g in losses if g["comet_loss"])
        print(f"  EARLY (t<50):  {early}/{len(losses)}")
        print(f"  MID (50<t<200): {mid}/{len(losses)}")
        print(f"  LATE (t>200):  {late}/{len(losses)}")
        print(f"  COMET-CORR:    {comet}/{len(losses)}")
        
        print(f"\n  Trajectory stats:")
        print(f"    Avg final steps:     {np.mean([g['steps'] for g in losses]):.0f}")
        print(f"    Avg ships at end:    {np.mean([g['ships_end'] for g in losses]):.0f}")
        pass_rate = np.mean([g['holds']/(g['holds']+g['launches']+1) for g in losses])
        print(f"    Avg passivity (hold rate): {pass_rate:.2%}")
        
        # Show examples
        print(f"\n  LOSS EXAMPLES (sorted by game length):")
        for g in sorted(losses, key=lambda x: x['steps'])[:5]:
            pass_pct = 100*g['holds']/(g['holds']+g['launches']+1)
            print(f"    Seed {g['seed']:6d} (steps={g['steps']:3d}): "
                  f"planets {g['planets_start']}->{g['planets_end']}, "
                  f"ships {g['ships_start']:.0f}->{g['ships_end']:.0f} (pk {g['ships_peak']:.0f}), "
                  f"hold_rate={pass_pct:.0f}%, early={g['early_loss']} mid={g['mid_loss']} late={g['late_loss']}")
    
    if wins:
        print(f"\n{'-'*70}")
        print(f"WIN PATTERNS (n={len(wins)})")
        print(f"  Avg final steps:     {np.mean([g['steps'] for g in wins]):.0f}")
        print(f"  Avg ships at end:    {np.mean([g['ships_end'] for g in wins]):.0f}")
    
    print(f"\n{'-'*70}")
    print("Detailed raw data:")
    for g in games:
        print(f"  Seed {g['seed']:6d}, seat {g['pcrux_seat']}: "
              f"{'WIN' if g['win'] else 'LOSS':4s}, steps={g['steps']:3d}, "
              f"ships end={g['ships_end']:.0f}, final_rew={g['final_reward']}")

if __name__ == "__main__":
    main()
