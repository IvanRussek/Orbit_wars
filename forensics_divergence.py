"""
Track when pcrux starts to lose vs producer in the same seed, both seats.
"""
import os, sys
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

def analyze_seed(seed):
    print(f"\nSEED {seed}: pcrux_pess SEAT 0 vs producer_v2s SEAT 1")
    print("="*80)
    
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    
    pcrux = _load(os.path.join(HERE, "submissions/pcrux_pess/main.py"), "pcrux_main")
    prod = _load(os.path.join(HERE, "submissions/producer_v2s/main.py"), "prod_main")
    
    # Seed 0: pcrux at seat 0
    agents = [pcrux.agent, prod.agent]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    
    rew = [s.get("reward") for s in env.steps[-1]]
    pcrux_win_seat0 = 1 if (rew[0] == max(rew) and max(rew) > 0) else 0
    
    print(f"pcrux (seat 0) vs prod (seat 1): {'WIN' if pcrux_win_seat0 else 'LOSS'}, {len(env.steps)} steps")
    print(f"{'Turn':5s} {'pcrux_p':7s} {'pcrux_s':9s} {'prod_p':7s} {'prod_s':9s} {'pcrux_acts':10s} {'prod_acts':10s}")
    print("-"*70)
    
    for t in range(min(50, len(env.steps))):
        # pcrux at seat 0
        obs0 = env.steps[t][0].get("observation", {})
        planets0 = obs0.get("planets", [])
        fleets0 = obs0.get("fleets", [])
        pcrux_p = sum(1 for p in planets0 if len(p) > 1 and p[1] == 0)
        pcrux_s = (sum(p[5] for p in planets0 if len(p) > 1 and p[1] == 0) +
                   sum(f[6] for f in fleets0 if len(f) > 1 and f[1] == 0))
        pcrux_acts = len(env.steps[t][0].get("action", []) or [])
        
        # prod at seat 1
        obs1 = env.steps[t][1].get("observation", {})
        planets1 = obs1.get("planets", [])
        fleets1 = obs1.get("fleets", [])
        prod_p = sum(1 for p in planets1 if len(p) > 1 and p[1] == 1)
        prod_s = (sum(p[5] for p in planets1 if len(p) > 1 and p[1] == 1) +
                  sum(f[6] for f in fleets1 if len(f) > 1 and f[1] == 1))
        prod_acts = len(env.steps[t][1].get("action", []) or [])
        
        print(f"{t:5d} {pcrux_p:7d} {pcrux_s:9.0f} {prod_p:7d} {prod_s:9.0f} {pcrux_acts:10d} {prod_acts:10d}")
        
        # Stop when one side has 0 planets
        if pcrux_p == 0 or prod_p == 0:
            break
    
    print(f"\nSEED {seed}: pcrux_pess SEAT 1 vs producer_v2s SEAT 0")
    print("="*80)
    
    # Seed 1: pcrux at seat 1
    agents = [prod.agent, pcrux.agent]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    
    rew = [s.get("reward") for s in env.steps[-1]]
    pcrux_win_seat1 = 1 if (rew[1] == max(rew) and max(rew) > 0) else 0
    
    print(f"prod (seat 0) vs pcrux (seat 1): pcrux {'WIN' if pcrux_win_seat1 else 'LOSS'}, {len(env.steps)} steps")
    print(f"{'Turn':5s} {'prod_p':7s} {'prod_s':9s} {'pcrux_p':7s} {'pcrux_s':9s} {'prod_acts':10s} {'pcrux_acts':10s}")
    print("-"*70)
    
    for t in range(min(50, len(env.steps))):
        # prod at seat 0
        obs0 = env.steps[t][0].get("observation", {})
        planets0 = obs0.get("planets", [])
        fleets0 = obs0.get("fleets", [])
        prod_p = sum(1 for p in planets0 if len(p) > 1 and p[1] == 0)
        prod_s = (sum(p[5] for p in planets0 if len(p) > 1 and p[1] == 0) +
                  sum(f[6] for f in fleets0 if len(f) > 1 and f[1] == 0))
        prod_acts = len(env.steps[t][0].get("action", []) or [])
        
        # pcrux at seat 1
        obs1 = env.steps[t][1].get("observation", {})
        planets1 = obs1.get("planets", [])
        fleets1 = obs1.get("fleets", [])
        pcrux_p = sum(1 for p in planets1 if len(p) > 1 and p[1] == 1)
        pcrux_s = (sum(p[5] for p in planets1 if len(p) > 1 and p[1] == 1) +
                   sum(f[6] for f in fleets1 if len(f) > 1 and f[1] == 1))
        pcrux_acts = len(env.steps[t][1].get("action", []) or [])
        
        print(f"{t:5d} {prod_p:7d} {prod_s:9.0f} {pcrux_p:7d} {pcrux_s:9.0f} {prod_acts:10d} {pcrux_acts:10d}")
        
        if pcrux_p == 0 or prod_p == 0:
            break

if __name__ == "__main__":
    analyze_seed(700000)
