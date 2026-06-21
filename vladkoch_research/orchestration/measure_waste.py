"""Measure ship waste (fleets lost to out-of-bounds / sun) for the full-50M bot
vs pcrux_4pagg on the REAL kaggle engine.

The engine (orbit_wars.py) is instrumented with two module globals:
  _LAUNCHED  list of (owner, ships) per launched fleet
  _VOID      list of (owner, ships, cause) for fleets removed to OOB / sun
We reset them each game and read them back. Waste% = void_ships / launched_ships.

  FEAT_V=3 python vladkoch_research/orchestration/measure_waste.py --n 24
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import statistics
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# deployed inference config for the full-50M bot (must be set BEFORE loading it)
os.environ.setdefault("FEAT_V", "3")
os.environ.setdefault("SVBC_NOOP_BIAS", "-0.25")
os.environ.setdefault("SVBC_DEFEND", "2.0")


def load_agent(path, modname):
    d = os.path.dirname(path)
    if d not in sys.path:
        sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod.agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=90000)
    ap.add_argument("--our", default=os.path.join(ROOT, "vladkoch_research", "orbit_full50m_bot", "main.py"))
    ap.add_argument("--opp", default=os.path.join(ROOT, "submissions", "pcrux_4pagg", "main.py"))
    ap.add_argument("--json", default=os.path.join(ROOT, "vladkoch_research", "box_results", "waste_full50m_vs_pcrux.json"))
    a = ap.parse_args()

    from kaggle_environments import make
    import kaggle_environments.envs.orbit_wars.orbit_wars as ow
    assert hasattr(ow, "_VOID"), "engine not instrumented (run the patch first)"

    our = load_agent(a.our, "_our_bot")
    opp = load_agent(a.opp, "_opp_bot")
    print(f"[waste] our={a.our}\n        opp={a.opp}\n"
          f"        noop_bias={os.environ['SVBC_NOOP_BIAS']} defend={os.environ['SVBC_DEFEND']} FEAT_V={os.environ['FEAT_V']}",
          flush=True)

    games = []
    wins = 0
    for g in range(a.n):
        our_seat = g % 2
        ow._LAUNCHED.clear()
        ow._VOID.clear()
        specs = [None, None]
        specs[our_seat] = our
        specs[1 - our_seat] = opp
        t0 = time.time()
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            env = make("orbit_wars", configuration={"seed": a.seed0 + g}, debug=False)
            env.run(specs)
        launched = ow._LAUNCHED[:]
        void = ow._VOID[:]
        rew = [s.reward for s in env.steps[-1]]

        def L(seat):
            return sum(s for o, s in launched if o == seat)

        def V(seat, cause=None):
            return sum(s for o, s, c in void if o == seat and (cause is None or c == cause))

        our_L, our_V = L(our_seat), V(our_seat)
        our_oob, our_sun = V(our_seat, "oob"), V(our_seat, "sun")
        opp_L, opp_V = L(1 - our_seat), V(1 - our_seat)
        won = (rew[our_seat] is not None and rew[1 - our_seat] is not None
               and rew[our_seat] > rew[1 - our_seat])
        wins += int(won)
        wpct = 100.0 * our_V / our_L if our_L else 0.0
        opp_wpct = 100.0 * opp_V / opp_L if opp_L else 0.0
        games.append(dict(seat=our_seat, our_L=our_L, our_V=our_V, our_oob=our_oob,
                          our_sun=our_sun, our_wpct=wpct, opp_L=opp_L, opp_V=opp_V,
                          opp_wpct=opp_wpct, steps=len(env.steps), won=won))
        print(f"g{g:02d} seat{our_seat} steps{len(env.steps):3d} "
              f"our_launch={our_L:5d} void={our_V:4d} ({our_oob} oob/{our_sun} sun) "
              f"waste={wpct:5.1f}% | pcrux launch={opp_L:5d} void={opp_V:4d} waste={opp_wpct:5.1f}% "
              f"| {'W' if won else 'L'} {time.time()-t0:4.1f}s", flush=True)

    tot_our_L = sum(x["our_L"] for x in games)
    tot_our_V = sum(x["our_V"] for x in games)
    tot_our_oob = sum(x["our_oob"] for x in games)
    tot_our_sun = sum(x["our_sun"] for x in games)
    tot_opp_L = sum(x["opp_L"] for x in games)
    tot_opp_V = sum(x["opp_V"] for x in games)
    per_game = [x["our_wpct"] for x in games]
    summary = dict(
        n=a.n, win_rate=round(wins / a.n, 3),
        our_micro_waste_pct=round(100.0 * tot_our_V / max(1, tot_our_L), 2),
        our_macro_waste_pct=round(statistics.mean(per_game), 2),
        our_waste_median=round(statistics.median(per_game), 2),
        our_waste_min=round(min(per_game), 2), our_waste_max=round(max(per_game), 2),
        our_oob_share=round(100.0 * tot_our_oob / max(1, tot_our_V), 1),
        our_sun_share=round(100.0 * tot_our_sun / max(1, tot_our_V), 1),
        our_avg_launched_per_game=round(tot_our_L / a.n, 1),
        our_avg_void_per_game=round(tot_our_V / a.n, 1),
        pcrux_micro_waste_pct=round(100.0 * tot_opp_V / max(1, tot_opp_L), 2),
        pcrux_avg_launched_per_game=round(tot_opp_L / a.n, 1),
    )
    print("\n=== WASTE SUMMARY (full-50M vs pcrux_4pagg, real engine) ===")
    print(json.dumps(summary, indent=2))
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    json.dump({"summary": summary, "games": games}, open(a.json, "w"), indent=2)
    print(f"\n[waste] wrote {a.json}")


if __name__ == "__main__":
    main()
