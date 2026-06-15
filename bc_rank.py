"""
Train a grouped source-target ranker for Orbit Wars BC.

For each source planet in a state, the model scores all legal targets plus a
learned noop logit. Cross-entropy is over that variable-size group.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

import numpy as np
import torch
import torch.nn as nn

N_FEAT = 24


class RankPolicy(nn.Module):
    def __init__(self, n_feat=N_FEAT, hid=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_feat, hid),
            nn.ReLU(),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Linear(hid, hid),
            nn.ReLU(),
        )
        self.launch = nn.Linear(hid, 1)
        self.noop = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return self.launch(self.enc(x)).squeeze(-1)


def group_loss(logits, starts, ends, labels, noop, pos_weight=1.0):
    losses = []
    weights = []
    correct = launched = 0
    pos_total = pos_correct = noop_total = noop_correct = 0
    for s, e, lab in zip(starts.tolist(), ends.tolist(), labels.tolist()):
        vals = torch.cat([noop.reshape(1), logits[s:e]])
        target = 0 if lab < 0 else lab + 1
        losses.append(nn.functional.cross_entropy(vals.reshape(1, -1), torch.tensor([target], device=logits.device)))
        weights.append(float(pos_weight if lab >= 0 else 1.0))
        pred = int(torch.argmax(vals).item())
        correct += int(pred == target)
        launched += int(pred != 0)
        if lab >= 0:
            pos_total += 1
            pos_correct += int(pred == target)
        else:
            noop_total += 1
            noop_correct += int(pred == target)
    loss_t = torch.stack(losses)
    weight_t = torch.tensor(weights, dtype=loss_t.dtype, device=loss_t.device)
    loss = (loss_t * weight_t).sum() / weight_t.sum().clamp_min(1.0)
    return loss, correct, launched, pos_total, pos_correct, noop_total, noop_correct


def main():
    npz = sys.argv[1] if len(sys.argv) > 1 else "scrape_data/rank_shift.npz"
    out = sys.argv[2] if len(sys.argv) > 2 else "scrape_data/rank_shift.pt"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    min_score = float(sys.argv[4]) if len(sys.argv) > 4 else 1300.0
    max_groups = int(sys.argv[5]) if len(sys.argv) > 5 else 220000
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    d = np.load(npz, allow_pickle=True)
    X = d["X"].astype(np.float32)
    starts, ends, labels = d["starts"], d["ends"], d["labels"]
    score = d["score"] if "score" in d.files else np.zeros(len(starts), dtype=np.float32)
    groups = np.nonzero(score >= min_score)[0]
    n_pos = int((labels[groups] >= 0).sum())
    n_noop = int((labels[groups] < 0).sum())
    pos_weight = min(25.0, n_noop / max(1, n_pos))
    print(
        f"groups kept={len(groups)} / {len(starts)} rows={len(X)} "
        f"min_score={min_score} pos={n_pos} noop={n_noop} pos_weight={pos_weight:.2f}"
    )

    row_mask = np.zeros(len(X), dtype=bool)
    for gi in groups:
        row_mask[starts[gi] : ends[gi]] = True
    mu = X[row_mask].mean(0)
    sd = X[row_mask].std(0) + 1e-6
    Xn = (X - mu) / sd

    rng = np.random.RandomState(7)
    groups = rng.permutation(groups)
    cut = int(0.9 * len(groups))
    train_g, val_g = groups[:cut], groups[cut:]

    net = RankPolicy().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=7e-4, weight_decay=1e-5)
    best_bal = -1.0
    best_state = None
    bs_groups = 1024

    for ep in range(epochs):
        net.train()
        tr = rng.permutation(train_g)
        if max_groups > 0 and len(tr) > max_groups:
            tr = tr[:max_groups]
        total_loss = total_correct = total_launched = total_groups = 0
        tr_pos = tr_pos_ok = tr_noop = tr_noop_ok = 0
        for j in range(0, len(tr), bs_groups):
            bg = tr[j : j + bs_groups]
            rs, re = int(starts[bg].min()), int(ends[bg].max())
            xb = torch.tensor(Xn[rs:re], dtype=torch.float32, device=dev)
            logits = net(xb)
            bs = torch.tensor(starts[bg] - rs, dtype=torch.long, device=dev)
            be = torch.tensor(ends[bg] - rs, dtype=torch.long, device=dev)
            bl = torch.tensor(labels[bg], dtype=torch.long, device=dev)
            loss, corr, launched, pt, pc, nt, nc = group_loss(logits, bs, be, bl, net.noop, pos_weight)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * len(bg)
            total_correct += corr
            total_launched += launched
            total_groups += len(bg)
            tr_pos += pt; tr_pos_ok += pc; tr_noop += nt; tr_noop_ok += nc

        net.eval()
        val = val_g[: min(len(val_g), 20000)]
        vc = vl = vg = vp = vpc = vn = vnc = 0
        with torch.no_grad():
            for j in range(0, len(val), bs_groups):
                bg = val[j : j + bs_groups]
                rs, re = int(starts[bg].min()), int(ends[bg].max())
                xb = torch.tensor(Xn[rs:re], dtype=torch.float32, device=dev)
                logits = net(xb)
                bs = torch.tensor(starts[bg] - rs, dtype=torch.long, device=dev)
                be = torch.tensor(ends[bg] - rs, dtype=torch.long, device=dev)
                bl = torch.tensor(labels[bg], dtype=torch.long, device=dev)
                _, corr, launched, pt, pc, nt, nc = group_loss(logits, bs, be, bl, net.noop, pos_weight)
                vc += corr
                vl += launched
                vg += len(bg)
                vp += pt; vpc += pc; vn += nt; vnc += nc
        val_acc = vc / max(1, vg)
        val_pos_acc = vpc / max(1, vp)
        val_noop_acc = vnc / max(1, vn)
        val_bal = 0.5 * (val_pos_acc + val_noop_acc)
        if val_bal > best_bal:
            best_bal = val_bal
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(
            f"epoch {ep} loss={total_loss/max(1,total_groups):.4f} "
            f"tr_acc={total_correct/max(1,total_groups):.4f} "
            f"tr_pos={tr_pos_ok/max(1,tr_pos):.3f} tr_noop={tr_noop_ok/max(1,tr_noop):.3f} "
            f"tr_launch={total_launched/max(1,total_groups):.3f} "
            f"val_acc={val_acc:.4f} val_bal={val_bal:.4f} "
            f"val_pos={val_pos_acc:.3f} val_noop={val_noop_acc:.3f} "
            f"val_launch={vl/max(1,vg):.3f} "
            f"noop={float(net.noop.detach().cpu()):.3f}",
            flush=True,
        )

    torch.save({"state": best_state, "mu": mu, "sd": sd, "bal_acc": float(best_bal)}, out)
    print(f"saved {out} best_bal={best_bal:.4f}")


if __name__ == "__main__":
    main()
