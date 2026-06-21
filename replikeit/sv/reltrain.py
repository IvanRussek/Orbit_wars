"""Train the RELATIONAL policy (relmodel.RelPolicy) on relational BC shards (reldataset).

Same labels / loss / metric as train.py (acc_launch), but the model also consumes the
edge[P,P,DE] matrix, node_extra[P,DNX] and fleets[P,K,DF] that relfeat produces.

  python -m replikeit.sv.reltrain --data relv1 --epochs 12 --d-model 384 --layers 8 --out rel_d384
"""
from __future__ import annotations
import argparse, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .model import policy_loss, accuracy
from .relmodel import RelPolicy

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data", "bc"))
MODELS = os.path.abspath(os.path.join(HERE, "..", "models"))


def load_split(tag, name, min_rating, max_step=0):
    d = np.load(os.path.join(DATA, f"{name}_{tag}.npz"))
    keep = np.ones(len(d["won"]), bool)
    if min_rating > 0:
        keep &= (d["rating"].astype(np.float32) >= min_rating)
    if max_step > 0:
        keep &= (d["step"].astype(np.int32) <= max_step)
    idx = np.where(keep)[0]
    t = lambda a, dt: torch.tensor(d[a][idx].astype(dt))  # noqa: E731
    ds = TensorDataset(
        t("tokens", np.float32), t("node_extra", np.float32), t("pmask", np.bool_),
        t("smask", np.bool_), t("gvec", np.float32), t("edge", np.float32),
        t("fleets", np.float32), t("tgt", np.int64), t("frac", np.float32),
    )
    return ds, len(idx)


def evaluate(model, loader, dev, launch_w):
    model.eval()
    agg = {"acc": 0, "acc_launch": 0, "acc_noop": 0, "fire_recall": 0}
    tl = n = 0
    with torch.no_grad():
        for tok, nx, pm, sm, gv, ed, fl, tgt, frac in loader:
            tok, nx, pm, gv, ed, fl, tgt, frac, sm = [x.to(dev) for x in (tok, nx, pm, gv, ed, fl, tgt, frac, sm)]
            logits, fpred = model(tok, nx, pm, gv, ed, fl)
            t_loss, _ = policy_loss(logits, fpred, tgt, frac, sm, launch_w)
            a = accuracy(logits, tgt, sm)
            for k in agg:
                agg[k] += a[k]
            tl += t_loss.item(); n += 1
    for k in agg:
        agg[k] /= max(1, n)
    agg["tgt_loss"] = tl / max(1, n)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="relv1"); ap.add_argument("--out", default="rel_d384")
    ap.add_argument("--min-rating", type=float, default=0.0); ap.add_argument("--max-step", type=int, default=0)
    ap.add_argument("--launch-w", type=float, default=4.0)
    ap.add_argument("--d-model", type=int, default=384); ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6); ap.add_argument("--ff", type=int, default=1536)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--bs", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--frac-w", type=float, default=0.3)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, ntr = load_split(args.data, "train", args.min_rating, args.max_step)
    va, nva = load_split(args.data, "val", args.min_rating, args.max_step)
    print(f"[reltrain] dev={dev} train={ntr} val={nva}", flush=True)
    trl = DataLoader(tr, batch_size=args.bs, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)
    val = DataLoader(va, batch_size=512, shuffle=False, num_workers=0)

    s = tr.tensors
    cfg = dict(d_model=args.d_model, layers=args.layers, heads=args.heads, ff=args.ff,
               dropout=args.dropout, node_dim=s[0].shape[-1], node_extra=s[1].shape[-1],
               gdim=s[4].shape[-1], edge_dim=s[5].shape[-1], fleet_dim=s[6].shape[-1])
    model = RelPolicy(**cfg).to(dev)
    print(f"[reltrain] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M cfg={cfg}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(trl))
    _amp = os.environ.get("AMP", "1") == "1"
    scaler = torch.cuda.amp.GradScaler(enabled=_amp)
    os.makedirs(MODELS, exist_ok=True)
    best = -1.0
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); run = runt = 0.0
        for tok, nx, pm, sm, gv, ed, fl, tgt, frac in trl:
            tok, nx, pm, sm, gv, ed, fl, tgt, frac = [x.to(dev, non_blocking=True) for x in
                                                      (tok, nx, pm, sm, gv, ed, fl, tgt, frac)]
            opt.zero_grad()
            with torch.autocast("cuda", enabled=_amp):
                logits, fpred = model(tok, nx, pm, gv, ed, fl)
                t_loss, f_loss = policy_loss(logits, fpred, tgt, frac, sm, args.launch_w)
                loss = t_loss + args.frac_w * f_loss
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); runt += float(t_loss.detach())
        m = evaluate(model, val, dev, args.launch_w)
        flag = ""
        if m["acc_launch"] > best:
            best = m["acc_launch"]
            torch.save({"state": model.state_dict(), "cfg": cfg, "args": vars(args), "val": m},
                       os.path.join(MODELS, f"{args.out}.pt"))
            flag = " *"
        gap = m["tgt_loss"] - runt / len(trl)
        print(f"ep{ep:02d} {time.time()-t0:4.1f}s trTGT={runt/len(trl):.3f} valTGT={m['tgt_loss']:.3f} "
              f"GAP={gap:+.3f} | acc={m['acc']:.3f} launch={m['acc_launch']:.3f} fire={m['fire_recall']:.3f}{flag}",
              flush=True)
    print(f"[reltrain] best acc_launch={best:.4f} -> {MODELS}/{args.out}.pt", flush=True)


if __name__ == "__main__":
    main()
