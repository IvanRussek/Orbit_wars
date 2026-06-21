"""Multiprocess rollout for PPO self-play.

The rollout's GPU forward is already batched, so the GPU is not the bottleneck;
the cost is the per-game CPU work (featurize -> first_collision per fleet,
materialize -> robust_aim per move, sim.step), which runs serially in the main
process. This splits that work across worker processes: each worker runs CPU
rollouts on a slice of games and returns a transition buffer; the main process
keeps the GPU for ppo_update.

Weights are broadcast each iteration through a RAM-backed file (/dev/shm) with a
version counter, so workers reload lazily only when the policy actually changed.
Workers are CPU-only and spawned (no CUDA context inherited) -> fork/CUDA-safe.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import torch
import torch.multiprocessing as mp

from .ppo import (fresh_states_seeds, load_agent, net_agent, rollout_selfplay,
                  rollout_vs_agent)
from replikeit.sv.model import BCPolicy

_W = {}  # per-worker process-global state (net, cfg, version, opponents)


def _init_worker(cfg, opp_paths):
    torch.set_num_threads(1)                 # N workers each single-threaded
    net = BCPolicy(**cfg)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    _W.update(net=net, cfg=cfg, ver=-1,
              opps={p: load_agent(p) for p in (opp_paths or [])})


def _opp_for(path, ms):
    """Resolve an opponent path to a callable, cached. A .pt is a PFSP self-snapshot
    (load as a frozen BCPolicy -> net_agent on CPU); a .py is a kaggle file agent."""
    a = _W["opps"].get(path)
    if a is None:
        if path.endswith(".pt"):
            ck = torch.load(path, map_location="cpu", weights_only=False)
            snet = BCPolicy(**_W["cfg"])
            snet.load_state_dict(ck["state"])
            snet.eval()
            for p in snet.parameters():
                p.requires_grad_(False)
            a = net_agent(snet, "cpu", ms)
        else:
            a = load_agent(path)
        _W["opps"][path] = a
    return a


def _refresh(shm_path):
    blob = torch.load(shm_path, map_location="cpu", weights_only=False)
    if blob["ver"] != _W["ver"]:
        _W["net"].load_state_dict(blob["sd"])
        _W["ver"] = blob["ver"]


def _run_shard(seeds, max_steps, ms, shape_w, shm_path, opp_path, sample, temp=1.0):
    """Worker entry: refresh weights, build this shard's boards, run a rollout."""
    _refresh(shm_path)
    net = _W["net"]
    states = fresh_states_seeds(seeds)
    if opp_path is None:
        buf, st = rollout_selfplay(net, states, max_steps, "cpu", ms, shape_w,
                                   sample=sample, temp=temp)
    else:
        opp = _opp_for(opp_path, ms)
        buf, st = rollout_vs_agent(net, states, [opp] * len(states),
                                   max_steps, "cpu", ms, shape_w, temp=temp)
    return buf, st


def _chunk(items, k):
    out = [[] for _ in range(k)]
    for i, x in enumerate(items):
        out[i % k].append(x)
    return [c for c in out if c]


def _merge(bufs):
    out = {k: [] for k in bufs[0]}
    for b in bufs:
        for k in out:
            out[k].extend(b[k])
    return out


class ParallelRollout:
    """Persistent pool of CPU rollout workers + a /dev/shm weight channel."""

    def __init__(self, cfg, workers, opp_paths=None):
        self.workers = workers
        self.ver = 0
        self.shm = os.path.join("/dev/shm", f"ppo_w_{os.getpid()}.pt")
        self.ex = ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn"),
            initializer=_init_worker, initargs=(cfg, opp_paths))

    def broadcast(self, net):
        """Publish current weights for the next round of shards (atomic replace)."""
        self.ver += 1
        sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        tmp = self.shm + ".tmp"
        torch.save({"ver": self.ver, "sd": sd}, tmp)
        os.replace(tmp, self.shm)

    def selfplay(self, seeds, max_steps, ms, shape_w, sample=True, temp=1.0):
        shards = _chunk(list(seeds), self.workers)
        futs = [self.ex.submit(_run_shard, sh, max_steps, ms, shape_w,
                               self.shm, None, sample, temp) for sh in shards]
        bufs, wins, ng = [], 0, 0
        for f in futs:
            buf, st = f.result()
            bufs.append(buf); wins += st["wins"]; ng += st["ngames"]
        return _merge(bufs), {"selfplay_wr_seat0": wins / max(1, ng),
                              "n_trans": sum(len(b["tok"]) for b in bufs)}

    def vs_agents(self, seeds, opp_picks, max_steps, ms, shape_w, temp=1.0):
        """opp_picks: list (len==len(seeds)) of opponent paths (.py file agents or
        .pt PFSP self-snapshots). Games sharing an opponent are batched into a shard."""
        by_opp = {}
        for s, opp in zip(seeds, opp_picks):
            by_opp.setdefault(opp, []).append(s)
        futs = []
        for opp, sds in by_opp.items():
            for sh in _chunk(sds, max(1, self.workers // max(1, len(by_opp)))):
                futs.append((opp, self.ex.submit(_run_shard, sh, max_steps, ms,
                                                 shape_w, self.shm, opp, True, temp)))
        bufs, wins, n = [], 0, 0
        for _, f in futs:
            buf, st = f.result()
            bufs.append(buf)
            wins += sum(1 for w in st["wins_per_game"] if w); n += len(st["wins_per_game"])
        return _merge(bufs), {"vs_opp_wr": wins / max(1, n),
                              "n_trans": sum(len(b["tok"]) for b in bufs)}

    def close(self):
        self.ex.shutdown(wait=True, cancel_futures=True)
        try:
            os.remove(self.shm)
        except OSError:
            pass
