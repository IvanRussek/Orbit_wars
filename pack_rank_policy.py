"""
Pack a grouped source-target rank policy into self-contained Kaggle main.py.
"""
import base64
import io
import os
import re
import sys

import numpy as np
import torch

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def main():
    pt = sys.argv[1] if len(sys.argv) > 1 else "scrape_data/rank_shift.pt"
    out = sys.argv[2] if len(sys.argv) > 2 else "submissions/bc_rank/main.py"
    margin = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0

    ck = torch.load(pt, map_location="cpu", weights_only=False)
    sd = ck["state"]
    keys = [
        "enc.0.weight",
        "enc.0.bias",
        "enc.2.weight",
        "enc.2.bias",
        "enc.4.weight",
        "enc.4.bias",
        "launch.weight",
        "launch.bias",
        "noop",
    ]
    W = {k: sd[k].cpu().numpy().astype(np.float32) for k in keys}
    W["mu"] = np.asarray(ck["mu"], dtype=np.float32)
    W["sd"] = np.asarray(ck["sd"], dtype=np.float32)
    buf = io.BytesIO()
    np.savez_compressed(buf, **W)
    blob = base64.b64encode(buf.getvalue()).decode()

    orbital = re.sub(r'^""".*?"""\n', "", open("orbital.py").read(), count=1, flags=re.S)
    feat = open("bc_features.py").read()
    feat = re.sub(r'^""".*?"""\n', "", feat, count=1, flags=re.S)
    feat = "\n".join(
        l for l in feat.split("\n")
        if not l.startswith("from orbital import") and not l.startswith("import math")
    )

    header = f'''# AUTO-GENERATED self-contained Orbit Wars grouped rank bot
import math, base64, io
import numpy as np
_MARGIN = {margin}
_BLOB = "{blob}"
_W = dict(np.load(io.BytesIO(base64.b64decode(_BLOB))))

def _score(X):
    X = (X - _W["mu"]) / _W["sd"]
    h = np.maximum(0, X @ _W["enc.0.weight"].T + _W["enc.0.bias"])
    h = np.maximum(0, h @ _W["enc.2.weight"].T + _W["enc.2.bias"])
    h = np.maximum(0, h @ _W["enc.4.weight"].T + _W["enc.4.bias"])
    return (h @ _W["launch.weight"].T + _W["launch.bias"]).reshape(-1)
'''
    agent_src = '''
def agent(obs, config=None):
    me = obs["player"]; planets = obs["planets"]; av = obs["angular_velocity"]
    rows, meta, av2, ms, g = candidates(obs, me, config)
    if not rows:
        return []
    import numpy as _np
    score = _score(_np.array(rows, dtype=_np.float32))
    noop = float(_W["noop"])
    by_src = {}
    for i, m in enumerate(meta):
        by_src.setdefault(m[0], []).append(i)
    choices = []
    for sid, idxs in by_src.items():
        best = max(idxs, key=lambda i: score[i])
        edge = float(score[best] - noop)
        if edge > _MARGIN:
            choices.append((edge, best))
    choices.sort(reverse=True)
    by_id = {pp[0]: pp for pp in planets}
    avail = {pp[0]: int(pp[5]) for pp in planets if pp[1] == me}
    moves, taken = [], set()
    for edge, i in choices:
        sid, tid, angle, eta, need = meta[i]
        if tid in taken or avail.get(sid, 0) < need:
            continue
        size = int(need)
        src = by_id[sid]
        k, pid, _ = first_collision(src, angle, size, planets, av, ms, max_t=int(eta)+8)
        if k != "planet" or pid != tid:
            continue
        moves.append([sid, angle, size])
        avail[sid] -= size
        taken.add(tid)
    return moves
'''
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(
            header
            + "\n\n# ===== orbital toolkit =====\n"
            + orbital.strip()
            + "\n\n# ===== features =====\n"
            + feat.strip()
            + "\n\n# ===== agent =====\n"
            + agent_src
        )
    print(f"wrote {out} ({os.path.getsize(out)} bytes)")


if __name__ == "__main__":
    main()
