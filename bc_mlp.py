"""
BC as a torch MLP — the differentiable policy backbone for PPO.
Per-(src,target) features -> launch logit + size. Same data as the LightGBM BC,
but a net we can policy-gradient. PPO later adds a value head + RL fine-tune.

  bc_mlp.py <features.npz> <out.pt> [teacher=all] [epochs=8]
"""
import sys, os, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
import numpy as np, torch, torch.nn as nn

N_FEAT = 24

class PairPolicy(nn.Module):
    """Per-pair encoder shared across all (src,target) candidates.
    launch head -> Bernoulli logit; size head -> ships (>=0). (value head added in PPO)"""
    def __init__(self, n_feat=N_FEAT, hid=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_feat, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU())
        self.launch = nn.Linear(hid, 1)
        self.size = nn.Linear(hid, 1)
    def forward(self, x):
        h = self.enc(x)
        return self.launch(h).squeeze(-1), self.size(h).squeeze(-1)


def main():
    npz = sys.argv[1] if len(sys.argv) > 1 else "bc_data/features.npz"
    out = sys.argv[2] if len(sys.argv) > 2 else "bc_data/policy_all.pt"
    teacher = sys.argv[3] if len(sys.argv) > 3 else "all"
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    min_score = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    d = np.load(npz, allow_pickle=True)
    X, Y, ships, T, W = d["X"], d["Y"], d["ships"], d["teacher"], d["won"]
    SC = d["score"] if "score" in d.files else None
    if min_score > 0 and SC is not None:
        m = (SC >= min_score)          # train only on strong-agent rows
    else:
        m = (W == 1)
    if teacher != "all":
        m &= (T == teacher)
    print(f"filter: min_score={min_score} teacher={teacher} -> rows kept={int(m.sum())}")
    X, Y, ships = X[m].astype(np.float32), Y[m].astype(np.float32), ships[m].astype(np.float32)
    # normalize features (store stats for inference)
    mu = X.mean(0); sd = X.std(0) + 1e-6
    Xn = (X - mu) / sd
    n = len(Y); idx = np.random.RandomState(0).permutation(n); cut = int(0.9*n)
    tr, va = idx[:cut], idx[cut:]
    Xt = torch.tensor(Xn).to(dev); Yt = torch.tensor(Y).to(dev)
    St = torch.tensor(ships).to(dev)
    pos_w = torch.tensor([(Y == 0).sum() / max(1, (Y == 1).sum())], device=dev)

    net = PairPolicy().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    bs = 8192
    best_auc = -1.0
    best_state = None
    for ep in range(epochs):
        net.train(); perm = torch.tensor(np.random.permutation(tr))
        tl = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i+bs]
            logit, sz = net(Xt[b])
            loss = bce(logit, Yt[b])
            pmask = Yt[b] > 0.5
            if pmask.any():
                loss = loss + 0.01 * ((sz[pmask] - St[b][pmask]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item()
        # val AUC
        net.eval()
        with torch.no_grad():
            vlogit, _ = net(Xt[torch.tensor(va)])
            vp = torch.sigmoid(vlogit).cpu().numpy(); vy = Y[va]
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(vy, vp)
        if auc > best_auc:
            best_auc = float(auc)
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"epoch {ep} loss={tl:.1f} val_auc={auc:.4f}", flush=True)
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    torch.save({"state": best_state, "mu": mu, "sd": sd,
                "teacher": teacher, "auc": float(best_auc)}, out)
    print(f"saved {out} best_auc={best_auc:.4f}")

if __name__ == "__main__":
    main()
