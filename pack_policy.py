"""
Pack a torch policy (.pt) into a SELF-CONTAINED main.py for Kaggle: inlines the
orbital toolkit + feature code + the MLP weights (base64) + a pure-numpy forward
pass + the agent. No torch / no lightgbm at inference — only numpy.

  pack_policy.py <policy.pt> <out_main.py> [thresh=0.5]
"""
import sys, os, re, base64, io
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch

def main():
    pt = sys.argv[1] if len(sys.argv) > 1 else "bc_data/policy_all.pt"
    out = sys.argv[2] if len(sys.argv) > 2 else "submissions/bc_mlp/main.py"
    thresh = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5

    ck = torch.load(pt, map_location="cpu", weights_only=False)
    sd = ck["state"]
    # collect weights we need for the numpy forward
    keys = ["enc.0.weight","enc.0.bias","enc.2.weight","enc.2.bias",
            "enc.4.weight","enc.4.bias","launch.weight","launch.bias",
            "size.weight","size.bias"]
    W = {k: sd[k].cpu().numpy().astype(np.float32) for k in keys if k in sd}
    W["mu"] = np.asarray(ck["mu"], dtype=np.float32)
    W["sd"] = np.asarray(ck["sd"], dtype=np.float32)

    buf = io.BytesIO(); np.savez_compressed(buf, **W)
    blob = base64.b64encode(buf.getvalue()).decode()

    # inline orbital.py (strip docstring) + bc_features.py (strip imports)
    orbital = re.sub(r'^""".*?"""\n', "", open("orbital.py").read(), count=1, flags=re.S)
    feat = open("bc_features.py").read()
    feat = re.sub(r'^""".*?"""\n', "", feat, count=1, flags=re.S)
    feat = "\n".join(l for l in feat.split("\n")
                     if not l.startswith("from orbital import") and not l.startswith("import math"))

    header = f'''# AUTO-GENERATED self-contained Orbit Wars policy bot (numpy MLP, weights inlined)
import math, base64, io
import numpy as np
_THRESH = {thresh}
_BLOB = "{blob}"
_W = dict(np.load(io.BytesIO(base64.b64decode(_BLOB))))

def _mlp(X):
    X = (X - _W["mu"]) / _W["sd"]
    h = np.maximum(0, X @ _W["enc.0.weight"].T + _W["enc.0.bias"])
    h = np.maximum(0, h @ _W["enc.2.weight"].T + _W["enc.2.bias"])
    h = np.maximum(0, h @ _W["enc.4.weight"].T + _W["enc.4.bias"])
    logit = h @ _W["launch.weight"].T + _W["launch.bias"]
    return logit.reshape(-1)
'''
    agent_src = '''
def agent(obs, config=None):
    me = obs["player"]; planets = obs["planets"]; av = obs["angular_velocity"]
    rows, meta, av2, ms, g = candidates(obs, me, config)
    if not rows:
        return []
    import numpy as _np
    logit = _mlp(_np.array(rows, dtype=_np.float32))
    p = 1.0 / (1.0 + _np.exp(-logit))
    order = _np.argsort(-p)
    by_id = {pp[0]: pp for pp in planets}
    avail = {pp[0]: int(pp[5]) for pp in planets if pp[1] == me}
    moves, taken = [], set()
    for i in order:
        if p[i] < _THRESH:
            break
        sid, tid, angle, eta, need = meta[i]
        if tid in taken or avail.get(sid, 0) < need:
            continue
        size = int(need)
        src = by_id[sid]; tgt = by_id[tid]
        k, pid, _ = first_collision(src, angle, size, planets, av, ms, max_t=int(eta)+8)
        if k != "planet" or pid != tid:
            continue
        moves.append([sid, angle, size]); avail[sid] -= size; taken.add(tid)
    return moves
'''
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(header + "\n\n# ===== orbital toolkit =====\n" + orbital.strip()
                + "\n\n# ===== features =====\n" + feat.strip()
                + "\n\n# ===== agent =====\n" + agent_src)
    print(f"wrote {out} ({os.path.getsize(out)} bytes)")

if __name__ == "__main__":
    main()
