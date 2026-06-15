"""Inline orbital.py into a chosen agent -> a single self-contained main.py.
Kaggle (and the path-loading harness) exec the file in a context where
`from orbital import ...` fails, so the submission must carry its own code."""
import sys, os, re
os.chdir(os.path.dirname(os.path.abspath(__file__)))

which = sys.argv[1] if len(sys.argv) > 1 else "v3"
out = sys.argv[2] if len(sys.argv) > 2 else f"submissions/greedy_{which}/main.py"

orbital = open("orbital.py").read()
# drop the module docstring of orbital
orbital = re.sub(r'^""".*?"""\n', "", orbital, count=1, flags=re.S)

ag = open(f"agents/greedy_{which}.py").read()
# strip the import shim lines (sys.path + from orbital import ...)
lines = []
skip_import = False
for ln in ag.split("\n"):
    if ln.startswith("import os, sys") or ln.startswith("sys.path.insert"):
        continue
    if ln.startswith("from orbital import"):
        skip_import = True
        continue
    if skip_import and (ln.startswith("                     ") or ln.strip().endswith(")")):
        # continuation of the multi-line import
        if ln.strip().endswith(")"):
            skip_import = False
        continue
    skip_import = False
    lines.append(ln)
ag_body = "\n".join(lines)

os.makedirs(os.path.dirname(out), exist_ok=True)
header = ("# AUTO-GENERATED self-contained Orbit Wars agent (orbital toolkit inlined)\n"
          f"# source: agents/greedy_{which}.py + orbital.py\n")
with open(out, "w") as f:
    f.write(header)
    f.write(orbital.strip() + "\n\n\n")
    f.write("# ===== agent =====\n")
    f.write(ag_body.strip() + "\n")
print(f"wrote {out} ({os.path.getsize(out)} bytes)")
