"""Generate selfplay replay dumps (same step structure as Kaggle replays).
  .venv/bin/python gen_selfplay.py <agent_path> <tag> <n2p> <n4p>
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
import contextlib, io
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    from kaggle_environments import make

agent, tag, n2, n4 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs("recon/selfplay", exist_ok=True)

for players, n in ((2, n2), (4, n4)):
    for g in range(n):
        seed = 7000 + g
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run([agent] * players)
        steps = [[{"observation": dict(cell.observation), "action": cell.action}
                  for cell in step] for step in env.steps]
        # board obs lives in player 0's observation; ensure it has angular_velocity
        out = {"steps": steps}
        with open(f"recon/selfplay/{tag}_{players}p_{seed}.json", "w") as f:
            json.dump(out, f)
        print(f"{tag} {players}p seed={seed} steps={len(steps)}", flush=True)
