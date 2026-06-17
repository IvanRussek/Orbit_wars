"""Package a tuned-config submission from producer_v2s.

Copies submissions/producer_v2s -> replikeit/submit/<name>/, patches the
ProducerLiteConfig default constants (they propagate to CONFIG_4P, which inherits
any field it doesn't override), self-tests it imports + plays a game, and builds
submission.tar.gz with main.py + orbit_lite at the archive root.

Usage:
  conda run -n ml_env python replikeit/eval/package.py <name> '{"reinforce_size_beta":6.0,"min_ships_to_launch":8.0}'
"""
import sys, os, re, json, shutil, subprocess, contextlib, io

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "submissions", "producer_v2s")


def patch_main(path, knobs):
    txt = open(path).read()
    for k, v in knobs.items():
        # match e.g.  "    reinforce_size_beta: float = 2.2"
        pat = re.compile(rf"(^\s*{re.escape(k)}\s*:\s*\w+\s*=\s*)([0-9.]+)", re.M)
        new, n = pat.subn(rf"\g<1>{v}", txt)
        if n != 1:
            raise SystemExit(f"patch FAILED for {k}: matched {n} times (expected 1)")
        txt = new
    open(path, "w").write(txt)


def main():
    name, knobs_json = sys.argv[1], sys.argv[2]
    knobs = json.loads(knobs_json)
    dst = os.path.join(REPO, "replikeit", "submit", name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns("submission.tar.gz", "__pycache__"))
    patch_main(os.path.join(dst, "main.py"), knobs)

    # verify the patched constants
    mt = open(os.path.join(dst, "main.py")).read()
    for k, v in knobs.items():
        assert re.search(rf"{re.escape(k)}\s*:\s*\w+\s*=\s*{v}", mt), f"verify failed {k}={v}"

    # self-test: import + play one game vs producer base
    with contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make
        env = make("orbit_wars", configuration={"seed": 7}, debug=False)
        env.run([os.path.join(dst, "main.py"), os.path.join(SRC, "main.py")])
    st = [s.status for s in env.steps[-1]]
    assert all("DONE" in str(s) or "ACTIVE" in str(s) for s in st), f"bad status {st}"

    # tar with main.py + orbit_lite at root
    tarpath = os.path.join(dst, "submission.tar.gz")
    subprocess.run(["tar", "-czf", tarpath, "-C", dst, "main.py", "orbit_lite"], check=True)
    sz = os.path.getsize(tarpath)
    print(f"OK packaged {name}: {tarpath} ({sz} bytes); knobs={knobs}; selftest status={st}")


if __name__ == "__main__":
    main()
