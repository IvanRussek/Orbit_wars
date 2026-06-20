"""Correctness + speedup check for parallel rollout.

  python -m replikeit.rl.test_parallel --init bc_v5 --games 8 --steps 50 --workers 4

Correctness: argmax (sample=False) rollouts are deterministic, so serial and
parallel must produce the SAME transition set for the same seeds (order may
differ -> compare order-independent aggregates). Speedup: time both with
sampling on the same game count.
"""
import argparse
import os
import time

import numpy as np
import torch

from .ppo import fresh_states_seeds, rollout_selfplay
from .parallel import ParallelRollout
from replikeit.sv.model import BCPolicy

MODELS = os.path.join(os.path.dirname(__file__), "..", "models")


def _agg(buf):
    # sort everything -> order-independent (shards return games interleaved, and
    # float32 sum is not associative so a bare sum would differ by ~1e-2 spuriously)
    tok = np.sort(np.concatenate([t.ravel().astype(np.float64) for t in buf["tok"]])) \
        if buf["tok"] else np.zeros(0)
    return (len(buf["tok"]), tok,
            np.sort(np.array(buf["adv"], np.float64)),
            np.sort(np.array(buf["ret"], np.float64)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="bc_v5")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ms, shape_w = 6.0, 0.02

    ck = torch.load(os.path.join(MODELS, f"{args.init}.pt"),
                    map_location="cpu", weights_only=False)
    net = BCPolicy(**ck["cfg"]); net.load_state_dict(ck["state"], strict=False); net.eval()
    seeds = list(range(7000, 7000 + args.games))

    # ---- correctness: deterministic argmax, serial vs parallel ----
    states = fresh_states_seeds(seeds)
    buf_s, st_s = rollout_selfplay(net, states, args.steps, "cpu", ms, shape_w, sample=False)
    pr = ParallelRollout(ck["cfg"], args.workers)
    pr.broadcast(net)
    buf_p, st_p = pr.selfplay(seeds, args.steps, ms, shape_w, sample=False)

    n_s, tok_s, adv_s, ret_s = _agg(buf_s)
    n_p, tok_p, adv_p, ret_p = _agg(buf_p)
    same_shape = tok_s.shape == tok_p.shape and adv_s.shape == adv_p.shape
    ok = (n_s == n_p and same_shape
          and abs(st_s["selfplay_wr_seat0"] - st_p["selfplay_wr_seat0"]) < 1e-9
          and np.allclose(tok_s, tok_p, atol=1e-5)
          and np.allclose(adv_s, adv_p, atol=1e-5)
          and np.allclose(ret_s, ret_p, atol=1e-5))
    tdmax = np.abs(tok_s - tok_p).max() if same_shape and n_s else float("nan")
    print(f"[correctness] serial n_trans={n_s} wr={st_s['selfplay_wr_seat0']:.3f} | "
          f"parallel n_trans={n_p} wr={st_p['selfplay_wr_seat0']:.3f}")
    print(f"[correctness] {'PASS' if ok else 'FAIL'} (sorted tok_max d={tdmax:.2e})")

    # ---- speedup: sampling rollout, serial vs parallel ----
    t0 = time.time()
    rollout_selfplay(net, fresh_states_seeds(seeds), args.steps, "cpu", ms, shape_w)
    t_ser = time.time() - t0
    pr.broadcast(net)
    t0 = time.time()
    _, stp = pr.selfplay(seeds, args.steps, ms, shape_w)
    t_par = time.time() - t0
    pr.close()
    print(f"[speedup] serial {t_ser:.1f}s | parallel({args.workers}w) {t_par:.1f}s | "
          f"{t_ser / max(1e-6, t_par):.2f}x  (n_trans={stp['n_trans']})")


if __name__ == "__main__":
    main()
