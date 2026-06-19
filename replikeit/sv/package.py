"""Package a trained BC checkpoint into a self-contained Kaggle submission.

Produces ``submissions/svbc_<tag>/`` = main.py + svlib/ (orbital, features,
model, infer with rewritten imports) + model.pt. torch IS available in the eval
runtime (pcrux/rlres run it on the ladder), so we ship torch inference directly.

Self-tests by running a real game from a foreign cwd (simulating the eval
sandbox: no $SVBC_ROOT, no __file__).

    conda run -n ml_env python -m replikeit.sv.package --ckpt bc_v4 --tag v1 --defend 2.0
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SUBS = os.path.join(ROOT, "submissions")
MODELS = os.path.join(ROOT, "replikeit", "models")

MAIN_TEMPLATE = '''\
"""Self-contained entity-transformer BC submission (svbc {tag})."""
import os
import sys

# kaggle exec's this file with no __file__ and a foreign cwd, but adds the
# submission dir to sys.path -> the bundled ``svlib`` package IS importable, and
# its own __file__ tells us where the checkpoint lives.
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
except NameError:
    pass

os.environ["FEAT_V"] = "{feat_v}"   # eval env has no FEAT_V -> features.py defaults to 1 (DP17); pin the ckpt's version BEFORE importing svlib

import svlib
from svlib.infer import BCAgent

_CKPT = os.path.join(os.path.dirname(os.path.abspath(svlib.__file__)), "model.pt")
_AGENT = None


def agent(observation, configuration=None):
    global _AGENT
    if _AGENT is None:
        _AGENT = BCAgent(_CKPT, defend={defend}, noop_bias={noop_bias})
    return _AGENT.act(observation, configuration)
'''


def _copy_rewrite(src, dst, subs):
    with open(src) as f:
        txt = f.read()
    for pat, rep in subs:
        txt = re.sub(pat, rep, txt, flags=re.DOTALL)
    with open(dst, "w") as f:
        f.write(txt)


def build(ckpt, tag, defend, noop_bias, feat_v):
    out = os.path.join(SUBS, f"svbc_{tag}")
    lib = os.path.join(out, "svlib")
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(lib)
    open(os.path.join(lib, "__init__.py"), "w").close()

    # orbital.py + sim.py: standalone (math only) -> copy verbatim
    shutil.copy(os.path.join(ROOT, "orbital.py"), os.path.join(lib, "orbital.py"))
    shutil.copy(os.path.join(ROOT, "sim.py"), os.path.join(lib, "sim.py"))

    # features.py: drop the repo-root sys.path hack, use package-relative orbital
    _copy_rewrite(
        os.path.join(HERE, "features.py"), os.path.join(lib, "features.py"),
        [(r"_ROOT = os\.path\.abspath.*?from orbital import first_collision",
          "from .orbital import first_collision", )],
    )
    # model.py: relative imports already fine
    shutil.copy(os.path.join(HERE, "model.py"), os.path.join(lib, "model.py"))
    # infer.py: drop repo-root hack, package-relative orbital + sim
    _copy_rewrite(
        os.path.join(HERE, "infer.py"), os.path.join(lib, "infer.py"),
        [(r"_ROOT = os\.path\.abspath.*?from orbital import robust_aim  # noqa: E402\n"
          r"from sim import step as sim_step, score as sim_score, state_from_obs  # noqa: E402",
          "from .orbital import robust_aim\n"
          "from .sim import step as sim_step, score as sim_score, state_from_obs", )],
    )

    shutil.copy(os.path.join(MODELS, f"{ckpt}.pt"), os.path.join(lib, "model.pt"))
    with open(os.path.join(out, "main.py"), "w") as f:
        f.write(MAIN_TEMPLATE.format(tag=tag, defend=defend, noop_bias=noop_bias, feat_v=feat_v))
    print(f"[pkg] built {out}")
    return out


def selftest(out):
    """Run one real game from a foreign cwd; assert no crash + makes moves."""
    import subprocess
    code = f'''
import os, sys, contextlib, io, warnings
warnings.filterwarnings("ignore")
os.chdir({SUBS!r})                       # foreign cwd (not repo root)
sys.path.insert(0, os.path.join({ROOT!r}, "replikeit", "eval"))
import pool as POOL
opp = next(p for p in POOL.pool_paths() if "kuni05" in os.path.basename(p))
cand = os.path.join({out!r}, "main.py")
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make
    env = make("orbit_wars", configuration={{"seed": 31337}}, debug=True)
    env.run([cand, opp])
final = env.steps[-1]
st = [str(s.status) for s in final]
nmoves = sum(len(s[0].action or []) for s in env.steps)
print("STATUS", st, "TOTAL_MOVES", nmoves, "STEPS", len(env.steps))
assert "DONE" in st[0] or "ACTIVE" in st[0], "agent crashed: " + st[0]
assert nmoves > 15, "agent made too few moves (inert?): " + str(nmoves)
print("SELFTEST OK")
'''
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    tail = "\n".join(l for l in (r.stdout + r.stderr).splitlines()
                     if "OpenSpiel" not in l and "INFO" not in l)[-1500:]
    print(tail)
    return "SELFTEST OK" in r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="bc_v4")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--defend", type=float, default=2.0)
    ap.add_argument("--noop-bias", type=float, default=0.0)
    ap.add_argument("--feat-v", default="3")   # MUST match the ckpt's training FEAT_V (v3=DP27)
    ap.add_argument("--no-test", action="store_true")
    args = ap.parse_args()
    out = build(args.ckpt, args.tag, args.defend, args.noop_bias, args.feat_v)
    if not args.no_test:
        ok = selftest(out)
        print("[pkg]", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
