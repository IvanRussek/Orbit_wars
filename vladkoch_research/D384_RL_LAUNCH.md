# RL the d384 base with the fixed relpos pipeline — launch recipe (2026-06-20)

The relpos RL stack is fixed (branch `vladkoch`). Our d256 base caps ~0.35 vs pcrux (base too weak).
**The gold shot = run this exact recipe on the d384 base** (R2/replikeit, ~0.65 vs producer, on beleriand).

## 0. Prereq — pull the fix (CRITICAL)
`git pull` branch `vladkoch`. You need `az_relpos.py` (fixed), `az_pg5_relpos.py`, `az_actor_relpos.py`,
`vladkoch_research/src/h2h_gate.py`. **Without the fix, relpos RL trains on a destroyed warm-start.**

3 bugs that were silently breaking it (all fixed):
1. relpos pointer was multi-head; az_train3 is single-head `einsum("bid,bjd->bij")*d^-0.5` -> BC weights scrambled.
2. `TransformerEncoder` defaulted `enable_nested_tensor=True` -> diverged under padding.
3. eval passed raw `act()`; kaggle calls `agent(obs,config)` -> config bound to `me=` -> 0 moves.

**Verify before training:** fixed relpos net logits == az_train3 (max diff ~0.0); a net's deployed-greedy
via the 1-arg `az_actor_relpos.agent`. (`it81` went 0.000 -> 0.417 vs producer after the fix.)

## 1. Lineage rule (or it won't load)
Warm-start MUST be `az_train3` lineage: `PF=20`, and **`MAX_P` identical** between the BC and the RL run
(vladkoch=40 vs main=32 misaligns padded tokens). cfg must carry `ff_mult` (d384 is ff_mult=4) — the
fixed `make_net_relpos` accepts it. If the d384 BC is replikeit's `sv/` lineage (different featurizer),
either RL in that lineage or distill it into az_train3 first.

## 2. Launch (per GOLD_SCALE_PLAN anchored-SP, verified knobs)
```
KL_C=0.5 ENT_C=0 EP_LEN=150 LR=5e-5 GAMMA=0.99 LAM=0.95 BS=512 SHAPE=0.3 \
OPP="producer_v2s,penguin_v1" TEACHER=<d384_bc.pt> LEAGUE_FRAC=0.7 \
  python -u az_pg5_relpos.py <d384_bc.pt> models/d384_asp <iters> <eps> <jobs> <seed>
```
TEACHER = the frozen d384 BC (KL anchor). One GPU run only (d384 ~OOMs a 2nd on small VRAM; extra runs
`CUDA_VISIBLE_DEVICES=""` on high-CPU).

## 3. Gate (the ONLY trustworthy signal)
- **Gate deployed-greedy, NOT gen-WR** — gen drifts down while the deployed policy climbs (measured:
  gen-vs-producer 0.17 while deployed 0.50).
- `python vladkoch_research/src/h2h_gate.py models/d384_asp_it<N>.pt pcrux_4pagg 70 14 2,4`
  (antithetic, n=140, 2p+4p, LCB).
- **Peak is early (~it8-12) then declines** (specialist drift; value head collapses). Gate densely
  it4-it14, **keep BEST snapshot, never last**.
- **n>=120 is mandatory.** n=40 lies: our it10 read 0.525 at n=40 but 0.364 at n=140 (a false positive
  the n>=120 gate caught). A real upgrade = beats pcrux n>=120 (2p) AND holds 4p (>0.25).

## 4. Why this should clear pcrux where d256 didn't
Our d256 (it81) is 0.34 vs producer; pcrux > producer; RL saturated ~0.36 vs pcrux. The d384 is **0.65 vs
producer** — comfortably above producer, so RL from it has real headroom to pass pcrux. Same recipe,
stronger base. Submit the best-laddered checkpoint as the moonshot probe; `pcrux_4pagg` (1328) is the floor.
