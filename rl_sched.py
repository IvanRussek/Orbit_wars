#!/usr/bin/env python
"""Diverse RL experiment scheduler. Dispatches a broad matrix of self-play/RL runs
(reward-shaping x teacher x KL-anchor x league x base) onto free OUR GPUs (5,2,6,3).
Each run is a SHORT screen (60 iters) -> strength_mon ranks them by greedy wr2p; we
extend the winners later. Polite: never touches GPU 0/1/4; a GPU is free only when
mem<500MiB AND not assigned by us."""
import os, time, subprocess, shlex

PY = "/home/manushinma/miniconda3/envs/orbit-rl/bin/python"
EXP = os.path.expanduser("~/owexp")
LOG = EXP + "/logs"
M = EXP + "/replikeit/models"
ENVP = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SVBC_THREADS=1 FEAT_V=3"
ELIGIBLE = [5, 2, 6, 3]
HS = ("HS_CRUX_LO=0.0 HS_CRUX_HI=1.0 HS_MAX_CRUX=500 HS_PER_TURN_CAP=2.5 "
      "HS_OVERAGE_FLOOR=0 HS_POL_M=12 HS_K_HORIZON=24 ")

BC = f"{M}/bc_b4_d384_nopb.pt"
BEST = f"{M}/registry/rl_hs_kl3_d384_0.8885.pt"
SPKL = f"{M}/spkl3_it43.pt"   # healthy pure-self-play it43 (wr2p 0.885)


def rl(name, base, opp, lp, kl, shape=0.3, tpen=0.0, ep_len=150, scale=20,
       lr="5e-5", iters=60, games=24, jobs=8):
    hs = HS if opp == "hsearch_v1" else ""
    return (f"cd {EXP} && {ENVP} {hs}PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            f"VF_C=0.5 KL_C={kl} ENT_C=0 LR={lr} EP_LEN={ep_len} LEAGUE_P={lp} OPP={opp} "
            f"GAMMA=0.99 EPOCHS=4 BS=512 LAG_EVERY=4 SCALE={scale} SHAPE={shape} TURN_PEN={tpen} "
            f"CUDA_VISIBLE_DEVICES={{gpu}} {PY} -m replikeit.sv.selfplay "
            f"{base} {M}/{name} {iters} {games} {jobs}")


PROD = "kuni05_producer_1240"
# ---- DIVERSE RL MATRIX (rl_term=SHAPE0 already done separately) ----
QUEUE = [
    # A) reward-shaping sweep (producer teacher fixed, KL0.3) -> isolates reward effect
    dict(name="rlr_shape15",   cmd=rl("rlr_shape15",   BC, PROD, 0.5, 0.3, shape=0.15)),
    dict(name="rlr_shape30",   cmd=rl("rlr_shape30",   BC, PROD, 0.5, 0.3, shape=0.30)),  # control
    dict(name="rlr_shape50",   cmd=rl("rlr_shape50",   BC, PROD, 0.5, 0.3, shape=0.50)),
    dict(name="rlr_turnpen3",  cmd=rl("rlr_turnpen3",  BC, PROD, 0.5, 0.3, shape=0.15, tpen=0.003)),
    dict(name="rlr_turnpen6",  cmd=rl("rlr_turnpen6",  BC, PROD, 0.5, 0.3, shape=0.0,  tpen=0.006)),
    # B) teacher / anchor / league sweep (shape 0.3)
    dict(name="rlt_kl2",       cmd=rl("rlt_kl2",       BC, PROD, 0.5, 0.2)),
    dict(name="rlt_kl7",       cmd=rl("rlt_kl7",       BC, PROD, 0.5, 0.7)),
    dict(name="rlt_lp3",       cmd=rl("rlt_lp3",       BC, PROD, 0.3, 0.3)),
    dict(name="rlt_lp7",       cmd=rl("rlt_lp7",       BC, PROD, 0.7, 0.3)),
    dict(name="rlt_selfplay",  cmd=rl("rlt_selfplay",  BC, PROD, 0.0, 0.5)),   # pure lag self-play
    dict(name="rlt_hsearch",   cmd=rl("rlt_hsearch",   BC, "hsearch_v1", 0.4, 0.3, iters=40)),  # strong, slow
    # C) continue-from-strong (the gold path: keep climbing from our best)
    dict(name="rlc_best_sp",   cmd=rl("rlc_best_sp",   BEST, PROD, 0.0, 0.5)),       # self-play from best
    dict(name="rlc_best_prod", cmd=rl("rlc_best_prod", BEST, PROD, 0.5, 0.3)),       # more producer from best
    dict(name="rlc_spkl3_sp",  cmd=rl("rlc_spkl3_sp",  SPKL, PROD, 0.0, 0.5)),       # continue healthy self-play
    # D) reward x dynamics extremes
    dict(name="rle_eplen300",  cmd=rl("rle_eplen300",  BC, PROD, 0.5, 0.3, ep_len=300)),
    dict(name="rle_scale10",   cmd=rl("rle_scale10",   BC, PROD, 0.5, 0.3, scale=10)),  # sharper reward
]
MAX_PAR = 3   # cap concurrent RL runs (CPU rollouts + benches share the box)
assigned = {}


def gpu_mem(idx):
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                        "-i", str(idx)], capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split("\n")[0])
    except Exception:
        return 99999


def alive(token):
    return subprocess.run(["pgrep", "-f", token], capture_output=True).returncode == 0


def log(m):
    with open(f"{LOG}/rl_sched.log", "a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {m}\n")


log(f"RL-SCHED START queue={[j['name'] for j in QUEUE]}")
while QUEUE or assigned:
    for g in list(assigned):
        if not alive("models/" + assigned[g]):
            log(f"GPU{g} freed (job {assigned[g]} done)")
            del assigned[g]
    if len(assigned) < MAX_PAR:
        for g in ELIGIBLE:
            if g in assigned or gpu_mem(g) > 500 or not QUEUE:
                continue
            job = QUEUE.pop(0)
            cmd = job["cmd"].format(gpu=g)
            logf = f"{LOG}/{job['name']}.log"
            subprocess.Popen(f"setsid bash -c {shlex.quote(cmd)} </dev/null > {logf} 2>&1 &",
                             shell=True, start_new_session=True)
            assigned[g] = job["name"]
            log(f"GPU{g} <- {job['name']} ; remaining={len(QUEUE)}")
            if len(assigned) >= MAX_PAR:
                break
    time.sleep(45)
log("RL-SCHED DONE")
