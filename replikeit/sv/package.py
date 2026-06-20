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


def _ckpt_extra(path):
    """Detect whether the checkpoint expects DP20 (extra features). The kaggle
    sandbox has no SVBC_FEAT_EXTRA env, so we bake an explicit _EXTRA into the
    bundled featurizer to match the model's first-layer input dim."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    w = [v for k, v in ck["state"].items() if k.endswith("tok.0.weight")]
    dp = int(w[0].shape[1]) if w else 17
    return dp == 20


def build(ckpt, tag, defend, noop_bias):
    out = os.path.join(SUBS, f"svbc_{tag}")
    lib = os.path.join(out, "svlib")
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(lib)
    open(os.path.join(lib, "__init__.py"), "w").close()

    # orbital.py + sim.py: standalone (math only) -> copy verbatim
    shutil.copy(os.path.join(ROOT, "orbital.py"), os.path.join(lib, "orbital.py"))
    shutil.copy(os.path.join(ROOT, "sim.py"), os.path.join(lib, "sim.py"))

    # features.py: drop the repo-root sys.path hack, use package-relative orbital,
    # and BAKE _EXTRA (DP) to match the ckpt (sandbox has no SVBC_FEAT_EXTRA env)
    extra = _ckpt_extra(os.path.join(MODELS, f"{ckpt}.pt"))
    print(f"[pkg] {ckpt}: DP={'20 (extra feats)' if extra else '17 (legacy)'} -> bake _EXTRA={extra}")
    _copy_rewrite(
        os.path.join(HERE, "features.py"), os.path.join(lib, "features.py"),
        [(r"_ROOT = os\.path\.abspath.*?from orbital import first_collision",
          "from .orbital import first_collision"),
         (r'_EXTRA = os\.environ\.get\("SVBC_FEAT_EXTRA"\) == "1"',
          f"_EXTRA = {extra}")],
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
        f.write(MAIN_TEMPLATE.format(tag=tag, defend=defend, noop_bias=noop_bias))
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
    r = subprocess.run(["python", "-c", code], capture_output=True, text=True,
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
    ap.add_argument("--no-test", action="store_true")
    args = ap.parse_args()
    out = build(args.ckpt, args.tag, args.defend, args.noop_bias)
    if not args.no_test:
        ok = selftest(out)
        print("[pkg]", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
