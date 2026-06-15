"""EXPERT-ITERATION fine-tune: warm-start from the strong-BC policy and nudge it toward the
SEARCH's chosen actions (expert labels from expert_gen.py), with anti-forgetting replay of the
original imitation data. LOW LR + few epochs so the 9M-group base proposer is preserved while the
policy learns to LAUNCH the decisive sparse strikes the search found (fixes proposer->actor gap).

  python expert_finetune.py <base.pt> <expert.npz> <strong.npz> <out.pt> [epochs=12] [lr=1e-4] [replay_mult=3.0]

Reports bal + launch-rate so you can confirm it got MORE decisive; env_gate is the real judge.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jake_policy as JP


def main():
    base_pt = sys.argv[1]; expert_npz = sys.argv[2]; strong_npz = sys.argv[3]; out = sys.argv[4]
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    lr = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-4
    replay_mult = float(sys.argv[7]) if len(sys.argv) > 7 else 3.0
    bs = 4096
    import torch, torch.nn as nn
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    MT = JP.MAX_T
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def load(npz):
        d = np.load(npz)
        return (d["G"].astype(np.float32), d["C"].astype(np.float32), d["Y"].astype(np.int64),
                d["S"].astype(np.float32), d["GIDS"].astype(np.int64))

    eG, eC, eY, eS, eGID = load(expert_npz)
    sG, sC, sY, sS, sGID = load(strong_npz)
    n_expert = len(eY)
    # anti-forgetting replay: random subsample of strong-BC, replay_mult x expert size, by GAME
    n_replay = int(replay_mult * n_expert)
    sgames = np.unique(sGID); rs = np.random.RandomState(0); rs.shuffle(sgames)
    keep, acc = [], 0
    for g in sgames:
        m = sGID == g; keep.append(g); acc += int(m.sum())
        if acc >= n_replay:
            break
    smask = np.isin(sGID, keep)
    rG, rC, rY, rS, rGID = sG[smask], sC[smask], sY[smask], sS[smask], sGID[smask]
    # offset replay GIDs so they never collide with expert GIDs in the val split
    rGID = rGID + (eGID.max() + 1000)
    G = np.concatenate([eG, rG]); C = np.concatenate([eC, rC]); Y = np.concatenate([eY, rY])
    S = np.concatenate([eS, rS]); GID = np.concatenate([eGID, rGID])
    is_exp = np.concatenate([np.ones(n_expert, bool), np.zeros(len(rY), bool)])
    print(f"mix: expert={n_expert} ({(eY<MT).mean():.1%} launch) replay={len(rY)} "
          f"({(rY<MT).mean():.1%} launch) total={len(Y)}", flush=True)

    games = np.unique(GID); rng = np.random.RandomState(1); rng.shuffle(games)
    va_games = set(games[: max(1, len(games) // 10)].tolist())
    va = np.isin(GID, list(va_games)); tr = ~va

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.cand = nn.Sequential(nn.Linear(JP.N_CAND_F + JP.N_GLOB_F, 96), nn.ReLU(),
                                      nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 1))
            self.noop = nn.Sequential(nn.Linear(JP.N_GLOB_F, 64), nn.ReLU(), nn.Linear(64, 1))
            self.size = nn.Sequential(nn.Linear(JP.N_CAND_F + JP.N_GLOB_F, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, g, c):
            B, T, F = c.shape
            x = torch.cat([c, g.unsqueeze(1).expand(B, T, g.shape[-1])], -1)
            logits = self.cand(x).squeeze(-1)
            logits = logits.masked_fill(c.abs().sum(-1) == 0, -1e9)
            return torch.cat([logits, self.noop(g)], -1), self.size(x).squeeze(-1)

    net = Net().to(dev)
    sd = torch.load(base_pt, map_location=dev, weights_only=False)["state"]
    net.load_state_dict(sd); print("warm-started from", base_pt, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)

    Gt = torch.tensor(G[tr]); Ct = torch.tensor(C[tr]); Yt = torch.tensor(Y[tr]); St = torch.tensor(S[tr])
    Gv = torch.tensor(G[va]); Cv = torch.tensor(C[va]); Yv = torch.tensor(Y[va])
    expv = torch.tensor(is_exp[va])
    w_pos = float((Y[tr] == MT).sum() / max(1, (Y[tr] < MT).sum()))
    print(f"train={len(Yt)} val={len(Yv)} (expert-val={int(expv.sum())}) pos_w={w_pos:.1f} dev={dev}", flush=True)

    best = (-1.0, None)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Yt))
        for i in range(0, len(Yt), bs):
            b = perm[i:i + bs]
            g = Gt[b].to(dev); c = Ct[b].to(dev); y = Yt[b].to(dev); sz = St[b].to(dev)
            opt.zero_grad()
            logits, size_pred = net(g, c)
            w = torch.where(y < MT, torch.full_like(y, w_pos, dtype=torch.float32),
                            torch.ones_like(y, dtype=torch.float32))
            loss = (nn.functional.cross_entropy(logits, y, reduction="none") * w).mean()
            launch = y < MT
            if bool(launch.any()):
                sp = size_pred[torch.arange(len(y), device=dev)[launch], y[launch]]
                loss = loss + 0.3 * nn.functional.mse_loss(torch.sigmoid(sp), sz[launch])
            loss.backward(); opt.step()
        net.eval(); cl = nl = cn = nnt = ecl = enl = 0
        with torch.no_grad():
            for i in range(0, len(Yv), bs):
                g = Gv[i:i + bs].to(dev); c = Cv[i:i + bs].to(dev); y = Yv[i:i + bs].to(dev)
                pred = net(g, c)[0].argmax(-1); lm = y < MT; em = expv[i:i + bs].to(dev)
                cl += int((pred[lm] == y[lm]).sum()); nl += int(lm.sum())
                cn += int((pred[~lm] == MT).sum()); nnt += int((~lm).sum())
                elm = lm & em
                ecl += int((pred[elm] == y[elm]).sum()); enl += int(elm.sum())
        acc_l = cl / max(1, nl); acc_n = cn / max(1, nnt); bal = 0.5 * (acc_l + acc_n)
        exp_l = ecl / max(1, enl)
        print(f"ep{ep}: launch-acc={acc_l:.3f} noop-acc={acc_n:.3f} bal={bal:.3f} "
              f"EXPERT-launch-acc={exp_l:.3f}", flush=True)
        # save by bal but require it not collapse noop; expert-launch-acc is the decisiveness signal
        score = bal
        if score > best[0]:
            best = (score, {k: v.cpu().clone() for k, v in net.state_dict().items()})
    torch.save({"bal": best[0], "state": best[1]}, out)
    print("saved", out, "best bal", round(best[0], 4), flush=True)


if __name__ == "__main__":
    main()
