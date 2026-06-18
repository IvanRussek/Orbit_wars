"""Time the rollout-search agent vs no-search; confirm <1s/turn budget."""
import os, sys, time, contextlib, io, warnings
warnings.filterwarnings("ignore")
os.chdir(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.getcwd())
sys.path.insert(0, "replikeit/eval")
import pool as POOL  # noqa: E402
from replikeit.sv.infer import BCAgent  # noqa: E402

ckpt = os.path.join("replikeit", "models", "bc_v5.pt")
opp = next(p for p in POOL.pool_paths() if "kuni05" in os.path.basename(p))
from kaggle_environments import make  # noqa: E402

for label, kw in [("nosearch def1.5", dict(defend=1.5)),
                  ("search", dict(search=True, search_defends=(0.0, 1.0, 2.0, 3.0), rollout=14))]:
    ag = BCAgent(ckpt, **kw)
    # build an env, drive seat 0 with our agent manually to time act()
    with contextlib.redirect_stderr(io.StringIO()):
        env = make("orbit_wars", configuration={"seed": 777}, debug=False)
        env.reset(2)
    times = []
    # play ~60 turns using the env's running state via env.run is opaque; instead
    # just time act() on a sequence of observations from a self-play vs producer.
    # Simplerun: use env.run with our agent as a function.
    calls = {"n": 0, "t": 0.0, "mx": 0.0}

    def timed(observation, configuration=None, _ag=ag, _c=calls):
        t0 = time.perf_counter()
        mv = _ag.act(observation, configuration)
        dt = time.perf_counter() - t0
        _c["n"] += 1; _c["t"] += dt; _c["mx"] = max(_c["mx"], dt)
        return mv

    with contextlib.redirect_stderr(io.StringIO()):
        env = make("orbit_wars", configuration={"seed": 777}, debug=False)
        env.run([timed, opp])
    n = calls["n"]
    print(f"{label}: turns={n} mean={1000*calls['t']/max(1,n):.0f}ms/turn "
          f"max={1000*calls['mx']:.0f}ms")
