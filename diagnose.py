"""
Diagnostic: where does an agent leave value on the table?
Runs games, replays the step-by-step observations, and measures per-player:
  - ships wasted to sun/out-of-bounds (fleet vanished without reaching a planet)
  - production captured over time (sum of owned-planet production)
  - idle garrison (ships sitting on planets, time-averaged)
Uses the exact movement formula to classify fleet disappearances.
"""
import contextlib, io, math
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make

BOARD = 100.0; CENTER = 50.0; SUN_R = 10.0; MAXSPEED = 6.0

def _speed(ships):
    s = 1.0 + (MAXSPEED - 1.0) * (math.log(ships) / math.log(1000)) ** 1.5
    return min(s, MAXSPEED)

def _seg_sun_hit(x0, y0, x1, y1):
    # min distance from sun center to segment < SUN_R
    dx, dy = x1 - x0, y1 - y0
    l2 = dx*dx + dy*dy
    if l2 == 0:
        return math.hypot(x0-CENTER, y0-CENTER) < SUN_R
    t = max(0, min(1, ((CENTER-x0)*dx + (CENTER-y0)*dy)/l2))
    px, py = x0+t*dx, y0+t*dy
    return math.hypot(px-CENTER, py-CENTER) < SUN_R

def analyze_game(specs, seed, players):
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(specs)
    steps = env.steps
    wasted = [0]*players          # ships lost to sun/OOB
    prod_area = [0]*players       # sum over time of owned production
    garrison_area = [0]*players   # sum over time of ships on planets
    fleet_area = [0]*players      # sum over time of ships in fleets
    for t in range(len(steps)-1):
        obs = steps[t][0].observation
        nxt = steps[t+1][0].observation
        fleets = {f[0]: f for f in obs["fleets"]}
        next_ids = {f[0] for f in nxt["fleets"]}
        for fid, f in fleets.items():
            _, owner, x, y, ang, _, ships = f
            # owned-planet & fleet accounting (this step)
            if fid in next_ids:
                continue
            # fleet vanished this tick: classify
            sp = _speed(ships)
            nx, ny = x + math.cos(ang)*sp, y + math.sin(ang)*sp
            oob = not (0 <= nx <= BOARD and 0 <= ny <= BOARD)
            sun = _seg_sun_hit(x, y, nx, ny)
            if oob or sun:
                wasted[owner] += ships
        for p in obs["planets"]:
            if p[1] != -1:
                prod_area[p[1]] += p[6]
                garrison_area[p[1]] += p[5]
        for f in obs["fleets"]:
            fleet_area[f[1]] += f[6]
    final = steps[-1][0].observation
    fsc = [0]*players
    for p in final["planets"]:
        if p[1] != -1: fsc[p[1]] += p[5]
    for f in final["fleets"]:
        fsc[f[1]] += f[6]
    n = len(steps)
    return {
        "wasted": wasted, "final_score": fsc, "nsteps": n,
        "avg_prod": [a/n for a in prod_area],
        "avg_garrison": [a/n for a in garrison_area],
        "avg_fleet": [a/n for a in fleet_area],
    }

if __name__ == "__main__":
    S = "submissions/baseline_safar1_main.py"
    import statistics
    agg = {"wasted":[], "wasted_frac":[], "avg_prod":[], "final":[]}
    NG = 12
    print(f"safar1 mirror, {NG} games (2p), per-player diagnostics:")
    for g in range(NG):
        r = analyze_game([S, S], 7777+g, 2)
        for pl in range(2):
            total_made = r["avg_prod"][pl]*r["nsteps"]  # rough total ships produced
            agg["wasted"].append(r["wasted"][pl])
            agg["wasted_frac"].append(r["wasted"][pl]/max(1,total_made))
            agg["avg_prod"].append(r["avg_prod"][pl])
            agg["final"].append(r["final_score"][pl])
    print(f"  ships wasted to sun/OOB per player/game: mean={statistics.mean(agg['wasted']):.0f}  max={max(agg['wasted']):.0f}")
    print(f"  wasted as frac of ~ships produced:        mean={statistics.mean(agg['wasted_frac'])*100:.1f}%")
    print(f"  avg owned production:                     mean={statistics.mean(agg['avg_prod']):.1f}")
    print(f"  final score:                              mean={statistics.mean(agg['final']):.0f}")
