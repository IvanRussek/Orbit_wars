"""
train_bc.py — enc2dec BEHAVIOR-CLONING TRAINER (S5 + S6 of SPEC.md, FROZEN).

Implements PDF Section 5 (TRAINING) and Section 6 (model & checkpoint schema):
DDP / torchrun multi-A100 behavior cloning of the top-20 replay corpus built by
`data.py build`. The loss is the cross-entropy of the AUTOREGRESSIVE target
selection — SOURCE (incl. the STOP decision) + TARGET — with an UPWEIGHT on
launch turns (fights the do-nothing imbalance, S2/S5), PLUS a small send-fraction
(size-head) term, PLUS an OPTIONAL tiny value-head aux loss (OFF by default).

  * Net is built from `model.build_model(cfg)` (pre-norm, GELU, ~10.3M params).
  * AdamW, ~30 epochs (CLI), GLOBAL batch 2048 (split across the DDP world),
    LR schedule = linear warmup -> cosine decay.
  * Per-row launch upweighting flows through the DataLoader's `sample_w`
    (`data.make_collate(launch_weight)`); the SOURCE/TARGET/SIZE losses are all
    scaled by `sample_w` so launch turns dominate the gradient.
  * Checkpoints are saved at the epochs in `--ckpt_epochs` (default
    8,12,16,20,25,30) as the FULL FROZEN dict from `model.checkpoint_dict(...)`
    — {state, cfg, flags, meta}. `flags` carries the DEPLOY `stop_bias` default
    (S8) so `main.py` can read it back and never silently make zero moves (S10).
  * Per-epoch metrics logged: loss, source-acc, target-acc, launch-recall,
    STOP-acc, time/epoch (see _EpochMeters).

############################################################################
#  !!!  LOUD REMINDER — SELECT THE FINAL CHECKPOINT *BY MATCHES*  !!!       #
#  !!!  (run eval_matches.py), *NOT* BY LOSS.                              #
#                                                                          #
#  S5/S6 PLATEAU: imitation loss falls monotonically (~2.05 -> ~1.10 over  #
#  ~20 epochs) but REAL GAME STRENGTH plateaus and can slightly REGRESS.   #
#  In the reference run strength PEAKED at EPOCH 16 — e16 beats e8, e12    #
#  AND the lower-loss e20 head-to-head. DO NOT pick the lowest-loss ckpt.  #
#  After training, sweep e8/e12/e16/e20/e25/e30 with eval_matches.py at    #
#  deploy aggression stop_bias in {1.0..1.5} (rankings INVERT below ~1.0)  #
#  and ship the best-BY-MATCHES one (expect ~e16).                         #
############################################################################

Loss = lambda_src * CE(source incl STOP)
     + lambda_tgt * CE(target | launch steps)
     + size_weight * send-fraction term (BCE on the log-fraction u)
     + value_weight * value aux (OFF by default; value_weight=0.0)
all per-step terms reduced with the per-row launch upweight `sample_w`.

--------------------------------------------------------------------------------
EXACT RUN COMMAND (single 8xA100 node; --nproc_per_node = #GPUs):

  torchrun --standalone --nproc_per_node=8 train_bc.py \
      --shards /home/max/kaggle/orbit-wars/enc2dec/shards/strong_1500 \
      --out    /home/max/kaggle/orbit-wars/enc2dec/ckpts/bc_strong_1500 \
      --epochs 30 --global_batch 2048 --lr 3e-4 --warmup_frac 0.03 \
      --launch_weight 8.0 --size_weight 0.2 --value_weight 0.0 \
      --ckpt_epochs 8,12,16,20,25,30 --num_workers 8 --amp --seed 0

  # multi-node (N nodes x 8 GPUs): launch per node, rendezvous on the master:
  torchrun --nnodes=$NN --node_rank=$RANK --nproc_per_node=8 \
      --rdzv_backend=c10d --rdzv_endpoint=$MASTER:29500 train_bc.py ... (same flags)

  # single GPU (no DDP — torchrun still fine with --nproc_per_node=1):
  torchrun --standalone --nproc_per_node=1 train_bc.py --shards ... --out ...

  # RESUME from a saved checkpoint (epoch/optim/sched/scaler restored):
  torchrun --standalone --nproc_per_node=8 train_bc.py --shards ... --out ... \
      --resume /home/max/kaggle/orbit-wars/enc2dec/ckpts/bc_strong_1500/train_state.pt

~37 min/epoch on ONE GPU in the reference run; an 8xA100 node is ~8x faster
(DDP data-parallel, global batch held at 2048). After it finishes, select BY
MATCHES (eval_matches.py), NOT by loss — see the LOUD REMINDER above.
"""
from __future__ import annotations

import os
# threads pinned BEFORE torch import (S10 trap: cgroup CPU throttle caps usable
# cores ~30; oversubscribed BLAS pools thrash DataLoader workers). DDP ranks
# share the box, so keep each rank's intra-op pool to 1.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import math
import time
import json
import argparse
import datetime
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # kaggle execs without __file__
    HERE = os.getcwd()
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# FROZEN, vendored modules ONLY (all other orbit-wars code is outdated).
import data as D  # noqa: E402
from model import (  # noqa: E402
    build_model, default_cfg, checkpoint_dict, STOP_INDEX,
)
from features import MAX_P  # noqa: E402


# ===========================================================================
# DDP boilerplate
# ===========================================================================
def ddp_setup():
    """Initialise the process group from torchrun env vars. Returns
    (rank, world_size, local_rank, device, is_dist)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(
            backend=backend, rank=rank, world_size=world,
            timeout=datetime.timedelta(minutes=30),
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            device = torch.device("cuda", local)
        else:
            device = torch.device("cpu")
        return rank, world, local, device, True
    # plain single-process run (no torchrun)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device, False


def ddp_cleanup(is_dist):
    if is_dist and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main(rank):
    return rank == 0


def _log(rank, msg):
    if is_main(rank):
        print(msg, flush=True)


# ===========================================================================
# LR schedule — linear warmup then cosine decay to lr_min (S5)
# ===========================================================================
def lr_at(step, total_steps, base_lr, warmup_steps, lr_min_frac=0.05):
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, prog))
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    lr_min = base_lr * lr_min_frac
    return lr_min + (base_lr - lr_min) * cos


# ===========================================================================
# LOSS (S5) — autoregressive CE on (source incl STOP) + (target) + size term
# ===========================================================================
def compute_loss(out, batch, device, lambda_src=1.0, lambda_tgt=1.0,
                 size_weight=0.2, value_weight=0.0):
    """Cross-entropy of the autoregressive target selection (SPEC §5).

    out: dict from model.forward -> src_logits [B,L,MAX_P+1], tgt_logits
         [B,L,MAX_P], size_u [B,L] (raw logit), value [B].
    batch: collate dict -> tgt_src/tgt_tgt [B,L] int64, tgt_size_u [B,L] float,
           seq_mask [B,L] bool, sample_w [B] (launch upweight, S5).

    Per-row `sample_w` UPWEIGHTS launch turns against the do-nothing majority.
    SOURCE CE is taken over EVERY real step (incl. the terminal STOP decision so
    the model learns when to stop). TARGET CE and the SIZE term are taken only
    over the NON-STOP launch steps (STOP steps carry no target/size label).
    Returns (total_loss, metrics_dict)."""
    src_logits = out["src_logits"]                       # [B,L,MAX_P+1]
    tgt_logits = out["tgt_logits"]                       # [B,L,MAX_P]
    size_u = out["size_u"]                               # [B,L] raw logit
    B, L, _ = src_logits.shape

    tgt_src = batch["tgt_src"].to(device)                # [B,L]
    tgt_tgt = batch["tgt_tgt"].to(device)                # [B,L]
    tgt_u = batch["tgt_size_u"].to(device)               # [B,L]
    seq_mask = batch["seq_mask"].to(device)              # [B,L] real step
    sample_w = batch["sample_w"].to(device)              # [B] launch upweight

    step_w = seq_mask.float() * sample_w[:, None]        # [B,L] per-step weight
    is_stop = (tgt_src == STOP_INDEX) & seq_mask         # terminal STOP steps
    is_launch_step = seq_mask & (~is_stop)               # real launch steps

    # ---- SOURCE CE (over all real steps incl STOP) ----------------------
    src_ce = F.cross_entropy(
        src_logits.reshape(B * L, -1),
        tgt_src.reshape(B * L).clamp(0, MAX_P),          # STOP_INDEX == MAX_P, in range
        reduction="none",
    ).reshape(B, L)
    src_loss = (src_ce * step_w).sum() / step_w.sum().clamp_min(1.0)

    # ---- TARGET CE (over launch steps only) -----------------------------
    tw = is_launch_step.float() * sample_w[:, None]      # [B,L]
    tgt_ce = F.cross_entropy(
        tgt_logits.reshape(B * L, -1),
        tgt_tgt.reshape(B * L).clamp(0, MAX_P - 1),
        reduction="none",
    ).reshape(B, L)
    tgt_loss = (tgt_ce * tw).sum() / tw.sum().clamp_min(1.0)

    # ---- SIZE / send-fraction term (launch steps only) ------------------
    # The size head predicts the log-fraction parameter u in [0,1] (sigmoid).
    # The label tgt_u is the achieved fraction inverted through the log-frac map
    # (data.encode_action). BCE-with-logits is the natural loss for a [0,1]
    # target of a sigmoid head and is well-behaved at the 0/1 rails.
    size_bce = F.binary_cross_entropy_with_logits(
        size_u, tgt_u.clamp(0.0, 1.0), reduction="none"
    )                                                    # [B,L]
    size_loss = (size_bce * tw).sum() / tw.sum().clamp_min(1.0)

    total = lambda_src * src_loss + lambda_tgt * tgt_loss + size_weight * size_loss

    # ---- optional value aux (OFF by default; S12/PPO bootstrap only) -----
    val_loss = torch.zeros((), device=device)
    if value_weight > 0.0 and "value_target" in batch:
        vt = batch["value_target"].to(device).float()
        val_loss = F.binary_cross_entropy(out["value"].clamp(1e-6, 1 - 1e-6), vt)
        total = total + value_weight * val_loss

    # ---- metrics (computed on the masked steps) -------------------------
    with torch.no_grad():
        src_pred = src_logits.argmax(-1)                 # [B,L]
        tgt_pred = tgt_logits.argmax(-1)                 # [B,L]
        # source-acc over ALL real steps; target-acc over launch steps;
        # STOP-acc = did we correctly predict STOP on STOP steps (and not
        # predict STOP on launch steps).
        real = seq_mask
        src_correct = ((src_pred == tgt_src) & real).sum().float()
        src_total = real.sum().float().clamp_min(1.0)
        tgt_correct = ((tgt_pred == tgt_tgt) & is_launch_step).sum().float()
        tgt_total = is_launch_step.sum().float().clamp_min(1.0)
        pred_stop = (src_pred == STOP_INDEX)
        stop_correct = ((pred_stop == is_stop) & real).sum().float()
        # launch-recall: of the launch steps, how often did the model NOT
        # wrongly emit STOP (i.e. it kept firing when it should) — the metric
        # that tracks the under-aggression failure (S8).
        launch_recall = ((~pred_stop) & is_launch_step).sum().float()
        launch_recall = launch_recall / tgt_total

    metrics = {
        "loss": total.detach(),
        "src_loss": src_loss.detach(),
        "tgt_loss": tgt_loss.detach(),
        "size_loss": size_loss.detach(),
        "val_loss": val_loss.detach(),
        "src_correct": src_correct, "src_total": src_total,
        "tgt_correct": tgt_correct, "tgt_total": tgt_total,
        "stop_correct": stop_correct, "stop_total": src_total,
        "launch_recall_num": launch_recall * tgt_total, "launch_recall_den": tgt_total,
        "n_steps": real.sum().float(),
    }
    return total, metrics


# ===========================================================================
# per-epoch meters (DDP-reduced)
# ===========================================================================
class _EpochMeters:
    KEYS = ["loss_sum", "src_loss_sum", "tgt_loss_sum", "size_loss_sum",
            "val_loss_sum", "n_batches",
            "src_correct", "src_total", "tgt_correct", "tgt_total",
            "stop_correct", "stop_total",
            "launch_recall_num", "launch_recall_den"]

    def __init__(self, device):
        self.device = device
        self.t = {k: torch.zeros((), device=device) for k in self.KEYS}

    def update(self, m):
        self.t["loss_sum"] += m["loss"]
        self.t["src_loss_sum"] += m["src_loss"]
        self.t["tgt_loss_sum"] += m["tgt_loss"]
        self.t["size_loss_sum"] += m["size_loss"]
        self.t["val_loss_sum"] += m["val_loss"]
        self.t["n_batches"] += 1
        for k in ("src_correct", "src_total", "tgt_correct", "tgt_total",
                  "stop_correct", "stop_total",
                  "launch_recall_num", "launch_recall_den"):
            self.t[k] += m[k]

    def reduce(self, is_dist):
        if is_dist:
            for k in self.KEYS:
                dist.all_reduce(self.t[k], op=dist.ReduceOp.SUM)
        out = {k: float(v.item()) for k, v in self.t.items()}
        nb = max(1.0, out["n_batches"])
        return {
            "loss": out["loss_sum"] / nb,
            "src_loss": out["src_loss_sum"] / nb,
            "tgt_loss": out["tgt_loss_sum"] / nb,
            "size_loss": out["size_loss_sum"] / nb,
            "val_loss": out["val_loss_sum"] / nb,
            "src_acc": out["src_correct"] / max(1.0, out["src_total"]),
            "tgt_acc": out["tgt_correct"] / max(1.0, out["tgt_total"]),
            "stop_acc": out["stop_correct"] / max(1.0, out["stop_total"]),
            "launch_recall": out["launch_recall_num"] / max(1.0, out["launch_recall_den"]),
        }


# ===========================================================================
# checkpoint helpers
# ===========================================================================
def _unwrap(net):
    return net.module if isinstance(net, DDP) else net


def save_epoch_ckpt(net, cfg, out_dir, epoch, ep_metrics, args, git_sha=""):
    """Save the FROZEN model checkpoint (model.checkpoint_dict) for `epoch`.

    The dict is {state, cfg, flags, meta}; `flags` carries the DEPLOY stop_bias
    default so main.py reads it back (S10). `meta.selected_by` is written as
    'PENDING_MATCHES' — a deliberate flag that the FINAL pick is made by
    eval_matches.py, NOT by loss (S5/S6 plateau)."""
    core = _unwrap(net)
    meta = {
        "epoch": int(epoch),
        "selected_by": "PENDING_MATCHES",      # S5/S6: pick by matches, NOT loss
        "loss": float(ep_metrics["loss"]),
        "src_acc": float(ep_metrics["src_acc"]),
        "tgt_acc": float(ep_metrics["tgt_acc"]),
        "stop_acc": float(ep_metrics["stop_acc"]),
        "launch_recall": float(ep_metrics["launch_recall"]),
        "git": git_sha,
        "trained_on": os.path.basename(args.shards.rstrip("/")),
        "launch_weight": float(args.launch_weight),
        "size_weight": float(args.size_weight),
        "deploy_stop_bias_default": float(cfg.get("stop_bias", 1.5)),
        "note": "SELECT BY MATCHES (eval_matches.py) NOT loss; expect ~e16 peak",
    }
    ck = checkpoint_dict(core, cfg, meta=meta)
    path = os.path.join(out_dir, f"e{int(epoch):02d}.pt")
    torch.save(ck, path)
    return path


def save_train_state(net, opt, scaler, epoch, gstep, out_dir, args):
    """Resumable training state (optim/sched/scaler/epoch). Separate from the
    deploy checkpoints so it is never confused with a ship candidate."""
    core = _unwrap(net)
    state = {
        "model": core.state_dict(),
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "gstep": int(gstep),
        "args": vars(args),
    }
    path = os.path.join(out_dir, "train_state.pt")
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path


# ===========================================================================
# git sha (best-effort, for the checkpoint meta)
# ===========================================================================
def _git_sha():
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


# ===========================================================================
# train
# ===========================================================================
def train(args):
    rank, world, local, device, is_dist = ddp_setup()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ---- per-rank batch size so the GLOBAL batch == args.global_batch ----
    if args.global_batch % world != 0:
        _log(rank, f"[warn] global_batch {args.global_batch} not divisible by "
                   f"world {world}; rounding down per-rank batch")
    per_rank_bs = max(1, args.global_batch // world)
    _log(rank, f"[ddp] world={world} per_rank_batch={per_rank_bs} "
               f"global_batch={per_rank_bs*world} device={device}")

    # ---- data: DistributedSampler shards the corpus across ranks ----------
    from torch.utils.data import DataLoader, DistributedSampler
    ds = D.build_dataset(args.shards)
    _log(rank, f"[data] {len(ds):,} samples from {args.shards}")
    sampler = (DistributedSampler(ds, num_replicas=world, rank=rank,
                                  shuffle=True, seed=args.seed, drop_last=True)
               if is_dist else None)
    collate = D.make_collate(launch_weight=args.launch_weight)
    loader = DataLoader(
        ds, batch_size=per_rank_bs, sampler=sampler,
        shuffle=(sampler is None), drop_last=True,
        num_workers=args.num_workers, collate_fn=collate,
        pin_memory=True, persistent_workers=(args.num_workers > 0),
        prefetch_factor=(args.prefetch if args.num_workers > 0 else None),
    )
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(args.warmup_frac * total_steps))
    _log(rank, f"[sched] steps/epoch={steps_per_epoch} total_steps={total_steps} "
               f"warmup_steps={warmup_steps} base_lr={args.lr} "
               f"lr_min_frac={args.lr_min_frac}")

    # ---- model -----------------------------------------------------------
    cfg = default_cfg()
    cfg["dropout"] = args.dropout
    cfg["stop_bias"] = args.deploy_stop_bias   # DEPLOY default written to flags
    net, n_params = build_model(cfg, verbose=is_main(rank))
    net.to(device)
    if is_dist:
        ddp_kwargs = {}
        if torch.cuda.is_available():
            ddp_kwargs["device_ids"] = [local]
        net = DDP(net, find_unused_parameters=(args.value_weight == 0.0),
                  **ddp_kwargs)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=args.weight_decay)
    use_amp = args.amp and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ---- resume ----------------------------------------------------------
    start_epoch = 1
    gstep = 0
    if args.resume and os.path.exists(args.resume):
        st = torch.load(args.resume, map_location="cpu")
        _unwrap(net).load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if scaler is not None and st.get("scaler") is not None:
            scaler.load_state_dict(st["scaler"])
        start_epoch = int(st["epoch"]) + 1
        gstep = int(st["gstep"])
        _log(rank, f"[resume] from {args.resume} -> start_epoch={start_epoch} "
                   f"gstep={gstep}")

    out_dir = args.out
    if is_main(rank):
        os.makedirs(out_dir, exist_ok=True)
    if is_dist:
        dist.barrier()

    ckpt_epochs = set(int(x) for x in args.ckpt_epochs.split(",") if x.strip())
    git_sha = _git_sha()
    log_path = os.path.join(out_dir, "train_log.jsonl")

    if is_main(rank):
        print("\n" + "#" * 74)
        print("#  TRAINING enc2dec BC.  REMINDER: SELECT FINAL CKPT *BY MATCHES*  #")
        print("#  (eval_matches.py), NOT BY LOSS.  Real strength PLATEAUS/regresses #")
        print("#  while loss keeps falling — reference peak was EPOCH 16, not e30. #")
        print("#  Sweep e8/e12/e16/e20/e25/e30 at deploy stop_bias 1.0-1.5.        #")
        print("#" * 74 + "\n")
        print(f"[params] {n_params:,} (~{n_params/1e6:.2f}M)  ckpt_epochs={sorted(ckpt_epochs)}")

    # ---- epoch loop ------------------------------------------------------
    for epoch in range(start_epoch, args.epochs + 1):
        if is_dist:
            sampler.set_epoch(epoch)
        net.train()
        meters = _EpochMeters(device)
        t0 = time.time()

        for bi, batch in enumerate(loader):
            lr = lr_at(gstep, total_steps, args.lr, warmup_steps, args.lr_min_frac)
            for pg in opt.param_groups:
                pg["lr"] = lr

            planets = batch["planets"].to(device, non_blocking=True)
            glob = batch["glob"].to(device, non_blocking=True)
            mask_alive = batch["mask_alive"].to(device, non_blocking=True)
            mask_src = batch["mask_src"].to(device, non_blocking=True)
            mask_tgt = batch["mask_tgt"].to(device, non_blocking=True)
            tgt_src = batch["tgt_src"].to(device, non_blocking=True)
            tgt_tgt = batch["tgt_tgt"].to(device, non_blocking=True)
            tgt_u = batch["tgt_size_u"].to(device, non_blocking=True)
            seq_mask = batch["seq_mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = net(planets, glob, mask_alive, mask_src, mask_tgt,
                          tgt_src=tgt_src, tgt_tgt=tgt_tgt, tgt_size_u=tgt_u,
                          seq_mask=seq_mask, stop_bias=0.0)   # lever is inference-only
                loss, m = compute_loss(
                    out, batch, device,
                    lambda_src=args.lambda_src, lambda_tgt=args.lambda_tgt,
                    size_weight=args.size_weight, value_weight=args.value_weight)

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            gstep += 1
            meters.update(m)

            if is_main(rank) and (bi % args.log_every == 0):
                el = time.time() - t0
                rate = (bi + 1) * per_rank_bs * world / max(1e-6, el)
                print(f"  e{epoch:02d} [{bi+1}/{steps_per_epoch}] "
                      f"loss={float(m['loss']):.4f} lr={lr:.2e} "
                      f"{rate:.0f} samp/s", flush=True)

        # ---- epoch reduce + log ------------------------------------------
        em = meters.reduce(is_dist)
        dt = time.time() - t0
        if is_main(rank):
            print(f"[EPOCH {epoch:02d}/{args.epochs}] "
                  f"loss={em['loss']:.4f} "
                  f"(src={em['src_loss']:.3f} tgt={em['tgt_loss']:.3f} "
                  f"size={em['size_loss']:.3f}) "
                  f"src_acc={em['src_acc']:.3f} tgt_acc={em['tgt_acc']:.3f} "
                  f"launch_recall={em['launch_recall']:.3f} "
                  f"stop_acc={em['stop_acc']:.3f} "
                  f"time={dt:.0f}s", flush=True)
            with open(log_path, "a") as fh:
                fh.write(json.dumps({
                    "epoch": epoch, "time_s": round(dt, 1),
                    "loss": em["loss"], "src_loss": em["src_loss"],
                    "tgt_loss": em["tgt_loss"], "size_loss": em["size_loss"],
                    "val_loss": em["val_loss"],
                    "src_acc": em["src_acc"], "tgt_acc": em["tgt_acc"],
                    "launch_recall": em["launch_recall"],
                    "stop_acc": em["stop_acc"], "lr": lr,
                }) + "\n")

            # always refresh the resumable state; save the deploy ckpt on the
            # scheduled epochs (FROZEN dict).
            save_train_state(net, opt, scaler, epoch, gstep, out_dir, args)
            if epoch in ckpt_epochs:
                p = save_epoch_ckpt(net, cfg, out_dir, epoch, em, args, git_sha)
                print(f"  [ckpt] saved {p}  (selected_by=PENDING_MATCHES — "
                      f"DO NOT pick by loss)", flush=True)
        if is_dist:
            dist.barrier()

    if is_main(rank):
        print("\n" + "=" * 74)
        print("TRAINING DONE.")
        print(f"  deploy checkpoints in: {out_dir}  (e{sorted(ckpt_epochs)})")
        print("  NEXT: select BY MATCHES ->")
        print(f"    python eval_matches.py --ckpt_dir {out_dir} "
              f"--epochs {','.join(str(e) for e in sorted(ckpt_epochs))} "
              f"--stop_bias 1.0,1.25,1.5  (2p AND 4p, isolate bundles, "
              f"assert launched>0 both sides)")
        print("  Pick the best-BY-MATCHES checkpoint (reference peak ~e16), set "
              "its flags.selected_by='matches', deploy at stop_bias~1.5.")
        print("=" * 74)

    ddp_cleanup(is_dist)


# ===========================================================================
# CLI
# ===========================================================================
def build_argparser():
    ap = argparse.ArgumentParser(
        description="enc2dec BC trainer (S5/S6, DDP). SELECT FINAL CKPT BY "
                    "MATCHES (eval_matches.py), NOT loss — see module docstring.")
    ap.add_argument("--shards", type=str,
                    default="/home/max/kaggle/orbit-wars/enc2dec/shards/strong_1500",
                    help="built BC shard dir (data.py build --out ...)")
    ap.add_argument("--out", type=str,
                    default="/home/max/kaggle/orbit-wars/enc2dec/ckpts/bc_strong_1500",
                    help="checkpoint output dir")
    ap.add_argument("--epochs", type=int, default=30, help="~30 epochs (S5)")
    ap.add_argument("--global_batch", type=int, default=2048,
                    help="GLOBAL batch across all DDP ranks (S5 batch 2048)")
    ap.add_argument("--lr", type=float, default=3e-4, help="AdamW base/peak LR")
    ap.add_argument("--lr_min_frac", type=float, default=0.05,
                    help="cosine floor as a fraction of base LR")
    ap.add_argument("--warmup_frac", type=float, default=0.03,
                    help="warmup as a fraction of total steps")
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0, help="0 disables")
    ap.add_argument("--dropout", type=float, default=0.1)
    # loss weights (S5)
    ap.add_argument("--launch_weight", type=float, default=8.0,
                    help="UPWEIGHT launch turns vs do-nothing (S2/S5 imbalance "
                         "knob -> data.make_collate sample_w)")
    ap.add_argument("--lambda_src", type=float, default=1.0,
                    help="source(+STOP) CE weight")
    ap.add_argument("--lambda_tgt", type=float, default=1.0,
                    help="target CE weight")
    ap.add_argument("--size_weight", type=float, default=0.2,
                    help="send-fraction (size head) term (S5 ~0.1-0.3)")
    ap.add_argument("--value_weight", type=float, default=0.0,
                    help="value-head aux loss (OFF by default; needs "
                         "batch['value_target'] from a value-labelled corpus)")
    # checkpoints / schedule
    ap.add_argument("--ckpt_epochs", type=str, default="8,12,16,20,25,30",
                    help="epochs to save the FROZEN deploy ckpt (S5)")
    ap.add_argument("--deploy_stop_bias", type=float, default=1.5,
                    help="DEPLOY aggression written to flags.stop_bias (S8 knee "
                         "1.0-1.5; tuned AFTER training, overridable at deploy)")
    # runtime
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="bf16/fp16 autocast")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--resume", type=str, default="",
                    help="path to train_state.pt to resume from")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main():
    args = build_argparser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
