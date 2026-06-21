"""Train the entity-transformer BC policy on the GPU (run in ml_env).

    conda run -n ml_env python -m replikeit.sv.train --data dev --epochs 12

Key val metric = acc_launch (top-1 target accuracy on turns the demonstrator
actually launched); fire_recall and acc_noop are secondary. Checkpoint stores
the model config so inference can rebuild it without args.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .model import BCPolicy, policy_loss, accuracy

import contextlib  # noqa: E402


def _autocast(dev):
    return (torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda"
            else contextlib.nullcontext())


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
    # tokens kept float16 (cast to float per-batch on GPU) — float32 here OOMs on 9M rows
    return TensorDataset(
        t("tokens", np.float16), t("pmask", np.bool_), t("smask", np.bool_),
        t("gvec", np.float32), t("tgt", np.int64), t("frac", np.float32),
    ), len(idx)


def evaluate(model, loader, dev, launch_w):
    model.eval()
    agg = {"acc": 0, "acc_launch": 0, "acc_noop": 0, "fire_recall": 0}
    tl = fl = n = 0
    with torch.no_grad():
        for tokens, pmask, smask, gvec, tgt, frac in loader:
            tokens, pmask, smask, gvec, tgt, frac = [x.to(dev) for x in
                                                     (tokens, pmask, smask, gvec, tgt, frac)]
            tokens = tokens.float()
            with _autocast(dev):
                logits, fpred = model(tokens, pmask, gvec)
            t_loss, f_loss = policy_loss(logits, fpred, tgt, frac, smask, launch_w)
            a = accuracy(logits, tgt, smask)
            for k in agg:
                agg[k] += a[k]
            tl += t_loss.item(); fl += f_loss.item(); n += 1
    for k in agg:
        agg[k] /= max(1, n)
    agg["tgt_loss"] = tl / max(1, n); agg["frac_loss"] = fl / max(1, n)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dev")
    ap.add_argument("--out", default="bc")
    ap.add_argument("--min-rating", type=float, default=0.0)
    ap.add_argument("--max-step", type=int, default=0)
    ap.add_argument("--launch-w", type=float, default=3.0)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--frac-w", type=float, default=0.3)
    ap.add_argument("--init-ckpt", default="",
                    help="warm-start weights from models/<name>.pt (resume/continue "
                         "training; pair with fewer --epochs + lower --lr for a warm restart)")
    args = ap.parse_args()

    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    tr, ntr = load_split(args.data, "train", args.min_rating, args.max_step)
    va, nva = load_split(args.data, "val", args.min_rating, args.max_step)
    print(f"[train] dev={dev} train={ntr} val={nva} min_rating={args.min_rating}")
    trl = DataLoader(tr, batch_size=args.bs, shuffle=True, drop_last=True,
                     num_workers=8, pin_memory=True, persistent_workers=True)
    val = DataLoader(va, batch_size=2048, shuffle=False, num_workers=2,
                     pin_memory=True, persistent_workers=True)

    model = BCPolicy(args.d_model, args.layers, args.heads, args.ff, args.dropout).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[train] params={nparam/1e6:.2f}M")
    if args.init_ckpt:
        ick = torch.load(os.path.join(MODELS, f"{args.init_ckpt}.pt"),
                         map_location=dev, weights_only=False)
        model.load_state_dict(ick["state"])
        print(f"[train] warm-start from {args.init_ckpt} "
              f"(val acc_launch={ick.get('val', {}).get('acc_launch', 0):.4f})")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(trl))

    os.makedirs(MODELS, exist_ok=True)
    best = -1.0
    cfg = dict(d_model=args.d_model, layers=args.layers, heads=args.heads,
               ff=args.ff, dropout=args.dropout)
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); run = 0.0
        for tokens, pmask, smask, gvec, tgt, frac in trl:
            tokens, pmask, smask, gvec, tgt, frac = [x.to(dev, non_blocking=True) for x in
                                                     (tokens, pmask, smask, gvec, tgt, frac)]
            tokens = tokens.float()
            with _autocast(dev):
                logits, fpred = model(tokens, pmask, gvec)
                t_loss, f_loss = policy_loss(logits, fpred, tgt, frac, smask, args.launch_w)
                loss = t_loss + args.frac_w * f_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); run += loss.item()
        m = evaluate(model, val, dev, args.launch_w)
        flag = ""
        if m["acc_launch"] > best:
            best = m["acc_launch"]
            torch.save({"state": model.state_dict(), "cfg": cfg, "args": vars(args),
                        "val": m}, os.path.join(MODELS, f"{args.out}.pt"))
            flag = " *"
        print(f"ep{ep:02d} {time.time()-t0:4.1f}s loss={run/len(trl):.3f} "
              f"val: acc={m['acc']:.3f} launch={m['acc_launch']:.3f} "
              f"noop={m['acc_noop']:.3f} fire={m['fire_recall']:.3f} "
              f"floss={m['frac_loss']:.3f}{flag}")
    print(f"[train] best acc_launch={best:.4f} -> {MODELS}/{args.out}.pt")


if __name__ == "__main__":
    main()
