"""DataSphere CPU self-play job wrapper for the entity-transformer BC value-GAE self-play.
Extracts bundle (replikeit/sv + sim + orbital + opponents/<opp> + bc base), sets the env knobs,
runs replikeit.sv.selfplay.train_loop, captures the per-iter it-lines -> result.json + final_net.pt.
"""
import os, sys, json, argparse, glob, tarfile, io, contextlib, shutil, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="bc_V3_d256.pt")
ap.add_argument("--iters", default="40"); ap.add_argument("--games", default="24"); ap.add_argument("--jobs", default="8")
ap.add_argument("--feat_v", default="3")
ap.add_argument("--league_p", default="0.3"); ap.add_argument("--opp", default="kuni05_producer_1240")
ap.add_argument("--kl_c", default="0.05"); ap.add_argument("--ent_c", default="0.01"); ap.add_argument("--vf_c", default="0.5")
ap.add_argument("--lr", default="1e-4"); ap.add_argument("--ep_len", default="150"); ap.add_argument("--scale", default="20")
ap.add_argument("--gamma", default="0.99"); ap.add_argument("--epochs", default="3"); ap.add_argument("--bs", default="512")
ap.add_argument("--lag_every", default="4")
ap.add_argument("--shape", default="0.3"); ap.add_argument("--turn_pen", default="0.0")
ap.add_argument("--output", default="result.json")
a, _ = ap.parse_known_args()

# 1) extract the bundle (code + base + opponent)
for tb in set(glob.glob("*.tar.gz") + glob.glob("**/*.tar.gz", recursive=True)):
    try:
        with tarfile.open(tb) as t:
            t.extractall(".")
        print("extracted", tb, flush=True)
    except Exception as e:
        print("extract fail", tb, repr(e), flush=True)

# 2) env knobs MUST be set before importing replikeit.sv.features (reads FEAT_V at import)
os.environ.update({
    "FEAT_V": a.feat_v, "LEAGUE_P": a.league_p, "OPP": a.opp,
    "KL_C": a.kl_c, "ENT_C": a.ent_c, "VF_C": a.vf_c, "LR": a.lr,
    "EP_LEN": a.ep_len, "SCALE": a.scale, "GAMMA": a.gamma,
    "EPOCHS": a.epochs, "BS": a.bs, "LAG_EVERY": a.lag_every,
    "SHAPE": a.shape, "TURN_PEN": a.turn_pen,
    "OMP_NUM_THREADS": "1", "SVBC_THREADS": "1", "PYTHONUNBUFFERED": "1",
})
sys.path.insert(0, os.getcwd())

base = a.base
if not os.path.exists(base):
    f = glob.glob("**/" + os.path.basename(base), recursive=True)
    base = f[0] if f else base
print("base=%s exists=%s cwd=%s ls=%s" % (base, os.path.exists(base), os.getcwd(), os.listdir(".")[:25]), flush=True)

from replikeit.sv import selfplay as SP  # noqa: E402

buf = io.StringIO(); err = None; out_prefix = "sp_ds"
try:
    with contextlib.redirect_stdout(buf):
        SP.train_loop(base, out_prefix, int(a.iters), int(a.games), int(a.jobs))
except Exception:
    err = traceback.format_exc()[:3000]
lines = buf.getvalue().splitlines()
traj = [l for l in lines if l.startswith("it")]
if os.path.exists(out_prefix + ".pt"):
    shutil.copy(out_prefix + ".pt", "final_net.pt")
json.dump({"config": vars(a), "n_iters": len(traj), "traj": traj,
           "stdout_tail": "\n".join(lines[-40:]), "error": err}, open(a.output, "w"), indent=2)
print("\n".join(traj[-20:]) if traj else "NO TRAJ", flush=True)
print("DONE err=%s n_iters=%d" % (err is not None, len(traj)), flush=True)
sys.stdout.flush(); sys.stderr.flush()
os._exit(0)   # force clean exit 0 (multiprocessing.Pool atexit can leave non-zero -> DataSphere ERROR)
