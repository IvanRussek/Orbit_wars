"""
Train the BC policy: P(launch | src,target,global) + ships regressor, from the
featurized teacher trajectories. LightGBM on tabular (src,target) features.

  train_bc.py <features.npz> <model_prefix> [teacher=all] [won_only=1]

Stratify option: train on one teacher (coherent strategy) or all (blended).
Split train/val by holding out a teacher-balanced random slice.
"""
import sys, os, warnings, json
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
import numpy as np
import lightgbm as lgb

def main():
    npz = sys.argv[1] if len(sys.argv) > 1 else "bc_data/features.npz"
    prefix = sys.argv[2] if len(sys.argv) > 2 else "bc_data/bc_all"
    teacher = sys.argv[3] if len(sys.argv) > 3 else "all"
    won_only = (sys.argv[4] if len(sys.argv) > 4 else "1") == "1"

    d = np.load(npz, allow_pickle=True)
    X, Y, ships, T, W = d["X"], d["Y"], d["ships"], d["teacher"], d["won"]
    feats = list(d["feats"])
    mask = np.ones(len(Y), dtype=bool)
    if teacher != "all":
        mask &= (T == teacher)
    if won_only:
        mask &= (W == 1)
    X, Y, ships = X[mask], Y[mask], ships[mask]
    print(f"rows={len(Y)} pos={int(Y.sum())} neg={int((Y==0).sum())} "
          f"teacher={teacher} won_only={won_only}")

    rng = np.random.RandomState(0)
    idx = rng.permutation(len(Y))
    cut = int(0.9 * len(idx))
    tr, va = idx[:cut], idx[cut:]

    # classifier: launch?
    dtr = lgb.Dataset(X[tr], label=Y[tr])
    dva = lgb.Dataset(X[va], label=Y[va])
    params = dict(objective="binary", metric="auc", learning_rate=0.05,
                  num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=16)
    clf = lgb.train(params, dtr, num_boost_round=600, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(40), lgb.log_evaluation(0)])
    clf.save_model(prefix + "_clf.txt")
    auc = clf.best_score["valid_0"]["auc"]
    print(f"CLF best AUC={auc:.4f} iters={clf.best_iteration}")

    # ships regressor on positives
    pm = Y == 1
    Xp, Sp = X[pm], ships[pm]
    pidx = rng.permutation(len(Sp)); pc = int(0.9 * len(pidx))
    rtr, rva = pidx[:pc], pidx[pc:]
    rparams = dict(objective="regression", metric="l1", learning_rate=0.05,
                   num_leaves=63, min_data_in_leaf=100, verbose=-1, num_threads=16)
    reg = lgb.train(rparams, lgb.Dataset(Xp[rtr], label=Sp[rtr]),
                    num_boost_round=400, valid_sets=[lgb.Dataset(Xp[rva], label=Sp[rva])],
                    callbacks=[lgb.early_stopping(40), lgb.log_evaluation(0)])
    reg.save_model(prefix + "_reg.txt")
    print(f"REG best L1={reg.best_score['valid_0']['l1']:.2f}")

    imp = sorted(zip(feats, clf.feature_importance()), key=lambda x: -x[1])
    print("top features:", [(f, int(i)) for f, i in imp[:10]])
    json.dump({"feats": feats, "auc": float(auc), "teacher": teacher,
               "won_only": won_only}, open(prefix + "_meta.json", "w"))
    print(f"saved {prefix}_clf.txt / _reg.txt")

if __name__ == "__main__":
    main()
