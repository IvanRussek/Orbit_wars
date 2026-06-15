"""Record an Orbit Wars game (EXACT engine) to JSON for the Streamlit visualizer.

  python record_game.py <out.json> <A> <B> [seed=12345] [players=2]

Agent spec:
  "producer_v2s" / "penguin_v1" / "hsearch_v1" / ...   -> submissions/<name>/main.py
  "net:models/pg4_s1_it11.pt"                          -> an az_train3 net (greedy, via az_actor3.act)
"""
import os, sys, json, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim as S


def make_agent(spec):
    if spec.startswith("net:"):
        import az_actor3 as A
        A.load(spec[4:])
        def agent(obs):
            try:
                return A.act(obs)
            except Exception:
                return []
        return agent
    sp = importlib.util.spec_from_file_location("a_" + spec.replace("/", "_"),
                                                os.path.join(HERE, "submissions", spec, "main.py"))
    m = importlib.util.module_from_spec(sp); sys.modules["a_" + spec] = m; sp.loader.exec_module(m)
    return m.agent


def per_owner_score(state, players):
    sc = {}
    for pl in range(players):
        sc[pl] = sum(p[5] for p in state["planets"] if p[1] == pl) + \
                 sum(f[6] for f in state["fleets"] if f[1] == pl)
    return sc


def main():
    out = sys.argv[1]; A = sys.argv[2]; B = sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 12345
    players = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    specs = [A, B] if players == 2 else [A, B, A, B]
    agents = [make_agent(s) for s in specs]
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(agents)
    frames = []
    for st in env.steps:
        obs = st[0]["observation"]
        try:
            state = S.state_from_obs(obs)
        except Exception:
            continue
        planets = [[int(p[0]), int(p[1]), round(float(p[2]), 2), round(float(p[3]), 2),
                    round(float(p[4]), 2), int(p[5]), int(p[6])] for p in state["planets"]]
        fleets = [[int(f[1]), round(float(f[2]), 2), round(float(f[3]), 2), int(f[6])]
                  for f in state["fleets"]]                       # owner, x, y, ships
        frames.append({"step": int(state.get("step", 0)), "planets": planets, "fleets": fleets,
                       "score": per_owner_score(state, players)})
    final = [st.get("reward") for st in env.steps[-1]]
    json.dump({"meta": {"A": A, "B": B, "seed": seed, "players": players, "steps": len(frames),
                        "final_reward": final, "specs": specs}, "frames": frames}, open(out, "w"))
    print("saved %s  frames=%d  final=%s" % (out, len(frames), final))


if __name__ == "__main__":
    main()
