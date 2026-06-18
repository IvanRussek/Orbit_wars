"""BC-of-elite trainer v2 (5090-class). Same npz/AZNet as bc_elite, upgraded training:
bf16 autocast, AdamW(b2=0.95) w/ decoupled wd on matrices only, linear-warmup -> cosine LR,
grad-clip, label-smoothed pointer CE, weight EMA (eval+save EMA), periodic checkpoints.

The metric that matters is the real-engine gate (az_actor3.py test), not val-acc; this saves a
checkpoint every --ckpt_every epochs so a parallel gater can score each. Best-val-bal also saved.

  bc_elite2.py train <npz_prefix> <out.pt> [--dmodel 256 --layers 6 --heads 8 --ff 4 --dropout 0.1
                     --epochs 60 --bs 1024 --lr 6e-4 --wd 0.05 --warmup 0.05 --accum 1
                     --ema 0.999 --ckpt_every 5 --ckptdir models/ckpts --tag run]
"""
import os, sys, math, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root: az_train3/sim/orbital/az_actor3
import az_train3 as AZ


def _cosine_warmup(step, total, warmup, base_lr, min_lr):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, p)))


def _param_groups(net, wd):
    decay, no_decay = [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


class _EMA:
    def __init__(self, net, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in net.state_dict().items()}

    def update(self, net):
        d = self.decay
        for k, v in net.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach().float(), alpha=1 - d)
            else:
                s.copy_(v)

    def state(self):
        return {k: v.clone() for k, v in self.shadow.items()}


def train(prefix, out, d_model=256, layers=6, heads=8, ff=4, dropout=0.1, epochs=60, bs=1024,
          lr=6e-4, wd=0.05, warmup=0.05, accum=1, ema_decay=0.999, ckpt_every=5,
          ckptdir="models/ckpts", tag="run", wpos=0.0, gpudata=False, arch="base"):
    import torch, torch.nn as nn
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.makedirs(ckptdir, exist_ok=True)
    d = np.load(prefix + ".npz")
    P, M, G, Y, S, W, WP, GID = (d["P"], d["M"], d["G"], d["Y"], d["S"], d["W"], d["WP"], d["GID"])
    assert P.shape[-1] == AZ.PF and P.shape[1] == AZ.MAX_P, f"npz {P.shape} != PF{AZ.PF}/MAX_P{AZ.MAX_P}"
    games = np.unique(GID); rng = np.random.RandomState(0); rng.shuffle(games)
    va_g = set(games[: max(1, len(games) // 10)].tolist())
    va = np.isin(GID, list(va_g)); tr = ~va
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    net = AZ.make_net(torch, nn, d_model=d_model, nhead=heads, layers=layers, dropout=dropout, ff_mult=ff, arch=arch).to(dev)
    nparams = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(_param_groups(net, wd), lr=lr, betas=(0.9, 0.95), eps=1e-8)
    ema = _EMA(net, ema_decay)
    nlaunch = int(((Y >= 0) & (Y < AZ.MAX_P)).sum()); nsrc = int((Y != AZ.IGN).sum())
    w_pos = wpos if wpos > 0 else float((nsrc - nlaunch) / max(1, nlaunch))
    sdev = dev if (gpudata and dev == "cuda") else "cpu"   # GPU-resident data -> GPU-bound (no per-step transfer)
    tP, tM, tG, tY, tS, tWP, tW = (torch.tensor(P[tr]).to(sdev), torch.tensor(M[tr]).to(sdev),
                                   torch.tensor(G[tr]).to(sdev), torch.tensor(Y[tr]).to(sdev),
                                   torch.tensor(S[tr]).to(sdev), torch.tensor(WP[tr]).to(sdev),
                                   torch.tensor(W[tr]).to(sdev))
    vP, vM, vG, vY = (torch.tensor(P[va]).to(sdev), torch.tensor(M[va]).to(sdev),
                      torch.tensor(G[va]).to(sdev), torch.tensor(Y[va]).to(sdev))
    steps_per_ep = math.ceil(len(tY) / bs)
    total_steps = steps_per_ep * epochs // accum
    warm_steps = int(total_steps * warmup)
    print(f"train={int(tr.sum())} val={int(va.sum())} params={nparams/1e6:.2f}M launch_w={w_pos:.1f} "
          f"bf16={bf16} steps/ep={steps_per_ep} total={total_steps} warm={warm_steps} dev={dev}", flush=True)

    def evaluate(use_ema):
        if use_ema:
            backup = {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.load_state_dict(ema.state())
        net.eval(); cl = nl = cn = nn_ = 0
        with torch.no_grad():
            for i in range(0, len(vY), bs):
                logits, _, _ = net(vP[i:i+bs].to(dev), vM[i:i+bs].to(dev), vG[i:i+bs].to(dev))
                pred = logits.argmax(-1).cpu(); y = vY[i:i+bs].cpu()
                src = y != AZ.IGN; lm = src & (y < AZ.MAX_P); nm = src & (y == AZ.MAX_P)
                cl += int((pred[lm] == y[lm]).sum()); nl += int(lm.sum())
                cn += int((pred[nm] == AZ.MAX_P).sum()); nn_ += int(nm.sum())
        if use_ema:
            net.load_state_dict(backup)
        al = cl / max(1, nl); an = cn / max(1, nn_)
        return al, an, 0.5 * (al + an)

    def save(state_dict, path, bal):
        torch.save({"bal": bal, "state": state_dict,
                    "cfg": {"d_model": d_model, "nhead": heads, "layers": layers, "ff_mult": ff, "arch": arch}}, path)

    gstep = 0; best = (0.0, None)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tY), device=sdev); t0 = time.time(); opt.zero_grad()
        for bi, i in enumerate(range(0, len(tY), bs)):
            b = perm[i:i + bs]
            P_, M_, G_, Y_, S_, WP_, W_ = (tP[b].to(dev), tM[b].to(dev), tG[b].to(dev), tY[b].to(dev),
                                           tS[b].to(dev), tWP[b].to(dev), tW[b].to(dev))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits, size, value = net(P_, M_, G_)
            logits = logits.float(); size = size.float()
            value = torch.nan_to_num(value.float(), nan=0.5, posinf=1.0, neginf=0.0)
            B, N, C = logits.shape
            fl = logits.reshape(B * N, C); yl = Y_.reshape(B * N)
            valid = yl != AZ.IGN
            launch = (yl >= 0) & (yl < AZ.MAX_P)
            w = torch.where(launch, torch.full_like(yl, w_pos, dtype=torch.float32),
                            torch.ones_like(yl, dtype=torch.float32))
            w = w * WP_.unsqueeze(1).expand(B, N).reshape(B * N)
            ce = nn.functional.cross_entropy(fl[valid], yl[valid].clamp(min=0), reduction="none")
            ploss = (ce * w[valid]).mean()
            sloss = (nn.functional.mse_loss(size.reshape(-1)[launch], S_.reshape(-1)[launch])
                     if bool(launch.any()) else torch.zeros((), device=dev))
            vloss = nn.functional.binary_cross_entropy(value.clamp(1e-6, 1 - 1e-6), W_.float())
            loss = (ploss + 0.3 * sloss + 0.5 * vloss) / accum
            if not torch.isfinite(loss):
                opt.zero_grad(); continue          # skip NaN/inf batch (late-collapse insurance)
            loss.backward()
            if (bi + 1) % accum == 0:
                cur_lr = _cosine_warmup(gstep, total_steps, warm_steps, lr, lr * 0.05)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if not torch.isfinite(gn):
                    opt.zero_grad(); continue   # NaN/Inf grad (bf16) -> skip BEFORE it corrupts params
                opt.step(); opt.zero_grad(); ema.update(net); gstep += 1
        al, an, bal = evaluate(use_ema=True)
        print(f"ep{ep}: launch-acc={al:.3f} noop-acc={an:.3f} bal={bal:.3f} lr={cur_lr:.2e} "
              f"{time.time()-t0:.1f}s", flush=True)
        if bal > best[0]:
            best = (bal, ema.state()); save(best[1], out, bal)
        if ckpt_every and (ep + 1) % ckpt_every == 0:
            save(ema.state(), os.path.join(ckptdir, f"{tag}_ep{ep+1}.pt"), bal)
    save(ema.state(), out.replace(".pt", "_last.pt"), bal)
    print("done. best-bal", round(best[0], 4), "-> ", out, flush=True)


def _f(name, default, cast):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3],
              d_model=_f("--dmodel", 256, int), layers=_f("--layers", 6, int), heads=_f("--heads", 8, int),
              ff=_f("--ff", 4, int), dropout=_f("--dropout", 0.1, float), epochs=_f("--epochs", 60, int),
              bs=_f("--bs", 1024, int), lr=_f("--lr", 6e-4, float), wd=_f("--wd", 0.05, float),
              warmup=_f("--warmup", 0.05, float), accum=_f("--accum", 1, int),
              ema_decay=_f("--ema", 0.999, float), ckpt_every=_f("--ckpt_every", 5, int),
              ckptdir=_f("--ckptdir", "models/ckpts", str), tag=_f("--tag", "run", str),
              wpos=_f("--wpos", 0.0, float), gpudata=("--gpudata" in sys.argv),
              arch=_f("--arch", "base", str))
