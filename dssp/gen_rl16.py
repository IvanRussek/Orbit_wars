#!/usr/bin/env python
"""Generate 16 DataSphere g1.1 (V100) RL job cfgs = diverse matrix
(reward-shaping x teacher x KL-anchor x league x continue-from-strong).
Mirrors the beleriand rl_sched matrix so the two compute planes run in parallel."""
BC = "bc_b4_d384_nopb.pt"
BEST = "rl_hs_kl3_d384_0.8885.pt"
SPKL = "spkl3_it43.pt"
PROD = "kuni05_producer_1240"

# (name, base, opp, league_p, kl, shape, turn_pen, ep_len, scale, iters)
M = [
    ("shape00",  BC, PROD, 0.5, 0.3, 0.0,  0.0,   150, 20, 60),
    ("shape15",  BC, PROD, 0.5, 0.3, 0.15, 0.0,   150, 20, 60),
    ("shape30",  BC, PROD, 0.5, 0.3, 0.3,  0.0,   150, 20, 60),
    ("shape50",  BC, PROD, 0.5, 0.3, 0.5,  0.0,   150, 20, 60),
    ("turnpen3", BC, PROD, 0.5, 0.3, 0.15, 0.003, 150, 20, 60),
    ("turnpen6", BC, PROD, 0.5, 0.3, 0.0,  0.006, 150, 20, 60),
    ("kl2",      BC, PROD, 0.5, 0.2, 0.3,  0.0,   150, 20, 60),
    ("kl7",      BC, PROD, 0.5, 0.7, 0.3,  0.0,   150, 20, 60),
    ("lp3",      BC, PROD, 0.3, 0.3, 0.3,  0.0,   150, 20, 60),
    ("lp7",      BC, PROD, 0.7, 0.3, 0.3,  0.0,   150, 20, 60),
    ("selfplay", BC, PROD, 0.0, 0.5, 0.3,  0.0,   150, 20, 60),
    ("hsearch",  BC, "hsearch_v1", 0.4, 0.3, 0.3, 0.0, 150, 20, 40),
    ("best_sp",  BEST, PROD, 0.0, 0.5, 0.3, 0.0,  150, 20, 60),
    ("best_prod",BEST, PROD, 0.5, 0.3, 0.3, 0.0,  150, 20, 60),
    ("spkl3_sp", SPKL, PROD, 0.0, 0.5, 0.3, 0.0,  150, 20, 60),
    ("eplen300", BC, PROD, 0.5, 0.3, 0.3,  0.0,   300, 20, 60),
]

CFG = """name: orbit-rl16-{name}
desc: RL16 {name} base={base} opp={opp} lp={lp} kl={kl} shape={shape} tpen={tpen} ep{ep} it{it} CPU c1.8
cmd: python run_ds_sp.py --base {base} --iters {it} --games 16 --jobs 8 --league_p {lp} --kl_c {kl} --ent_c 0 --lr 5e-5 --ep_len {ep} --scale {scale} --shape {shape} --turn_pen {tpen} --opp {opp} --output ${{OUTPUT}}
env:
  python:
    type: manual
    version: '3.11'
    requirements-file: requirements.txt
    local-paths:
    - run_ds_sp.py
inputs:
- bundle_rl.tar.gz
outputs:
- result.json: OUTPUT
- final_net.pt: NETOUT
cloud-instance-type: c1.8
flags:
- attach-project-disk
"""

names = []
for (name, base, opp, lp, kl, shape, tpen, ep, scale, it) in M:
    y = CFG.format(name=name, base=base, opp=opp, lp=lp, kl=kl, shape=shape,
                   tpen=tpen, ep=ep, scale=scale, it=it)
    open(f"cfg_rl16_{name}.yaml", "w").write(y)
    names.append(name)
print(f"wrote {len(names)} cfgs:", " ".join(names))
