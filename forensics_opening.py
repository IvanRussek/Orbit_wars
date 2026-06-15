"""
Deep dive: what happens in the OPENING of loss games?
Sample 1-2 loss cases, run them, and inspect the first 20 turns' boards.
"""
import os, sys, json
import contextlib, io

HERE = "/home/max/kaggle/orbit-wars"
sys.path.insert(0, HERE)

def _load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

def run_and_analyze(seed, seat_idx):
    print(f"\nAnalyzing loss seed={seed}, seat={seat_idx}")
    print("="*70)
    
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    
    pcrux = _load(os.path.join(HERE, "submissions/pcrux_pess/main.py"), "pcrux_main")
    prod = _load(os.path.join(HERE, "submissions/producer_v2s/main.py"), "prod_main")
    
    agents = [pcrux.agent, prod.agent] if seat_idx == 0 else [prod.agent, pcrux.agent]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    
    st = env.steps[-1]
    rew = [s.get("reward") for s in st]
    pcrux_win = 1 if (rew[seat_idx] == max(rew) and max(rew) > 0) else 0
    print(f"Result: {'WIN' if pcrux_win else 'LOSS'}, steps={len(env.steps)}")
    
    # Analyze first 25 turns
    print(f"\nOPENING GAME STATE (first 25 turns for pcrux at seat {seat_idx}):")
    print(f"{'T':3s} {'planets':8s} {'ships':8s} {'fleet_sz':8s} {'actions':8s} {'opp_acts':8s}")
    print("-" * 60)
    
    for t in range(min(25, len(env.steps))):
        obs = env.steps[t][seat_idx].get("observation", {})
        planets = obs.get("planets", [])
        fleets = obs.get("fleets", [])
        
        # Count my resources
        my_planets = sum(1 for p in planets if len(p) > 1 and p[1] == seat_idx)
        my_ships = (sum(p[5] for p in planets if len(p) > 1 and p[1] == seat_idx) +
                    sum(f[6] for f in fleets if len(f) > 1 and f[1] == seat_idx))
        
        # Avg fleet size
        my_fleets = [f for f in fleets if len(f) > 1 and f[1] == seat_idx]
        avg_fleet_sz = (sum(f[6] for f in my_fleets) / len(my_fleets)) if my_fleets else 0
        
        # My actions this turn
        my_act = env.steps[t][seat_idx].get("action", [])
        my_actions = len(my_act) if my_act else 0
        
        # Opponent actions
        opp_seat = 1 - seat_idx
        opp_act = env.steps[t][opp_seat].get("action", []) if opp_seat < len(env.steps[t]) else []
        opp_actions = len(opp_act) if opp_act else 0
        
        print(f"{t:3d} {my_planets:8d} {my_ships:8.0f} {avg_fleet_sz:8.1f} {my_actions:8d} {opp_actions:8d}")
    
    # Find when producer starts dominating
    print(f"\nOPPONENT (producer_v2s) resource trajectory:")
    print(f"{'T':3s} {'planets':8s} {'ships':8s}")
    print("-" * 25)
    
    opp_seat = 1 - seat_idx
    for t in range(min(25, len(env.steps))):
        obs = env.steps[t][opp_seat].get("observation", {})
        planets = obs.get("planets", [])
        fleets = obs.get("fleets", [])
        
        opp_planets = sum(1 for p in planets if len(p) > 1 and p[1] == opp_seat)
        opp_ships = (sum(p[5] for p in planets if len(p) > 1 and p[1] == opp_seat) +
                     sum(f[6] for f in fleets if len(f) > 1 and f[1] == opp_seat))
        
        print(f"{t:3d} {opp_planets:8d} {opp_ships:8.0f}")

if __name__ == "__main__":
    # Run the 3 shortest loss cases from our extended run
    loss_seeds = [700000, 700003, 700007]
    loss_seats = [1, 0, 0]
    
    for seed, seat in zip(loss_seeds[:2], loss_seats[:2]):
        run_and_analyze(seed, seat)
