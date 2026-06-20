# relpos RL — what was broken & how it's fixed

**TL;DR.** Every relpos RL run (`az_pg5_relpos`) "collapsed" (deployed WR 0.35→0.04). It was **not RL** —
**3 load/eval bugs silently destroyed the BC warm-start**: the relpos net was *not equal* to the
`az_train3` net it loaded, and the evaluator *never called the policy correctly*. Fixed on branch
`vladkoch` (`6f4489b`, `f435bb4`). After the fix the relpos net is **numerically identical** to
`az_train3` (max logit diff **0.0**) and `it81` deployed goes **0.000 → 0.417 vs producer**.

> **Anyone running relpos RL on the az_train3 lineage was training on a destroyed warm-start.** Pull the
> fix before any d384 run.

## Where each bug breaks the pipeline

```mermaid
flowchart LR
  BC["BC checkpoint<br/>single-head wq/wk, ff_mult=4"] --> LOAD["make_net_relpos<br/>load_state_dict"]
  LOAD --> ENC["TransformerEncoder"]
  ENC --> PTR["pointer (q·k)"]
  PTR --> FWD["forward → logits"]
  FWD --> ACT["act() → env.run"]
  ACT --> RES(["game result"])

  B1["BUG1 multi-head split<br/>→ single-head weights reinterpreted<br/>→ scrambled pointer → argmax=NOOP"]:::bad -.corrupts.-> PTR
  B2["BUG2 enable_nested_tensor=True (default)<br/>→ encoder diverges under padding<br/>→ 8.79 logit diff"]:::bad -.corrupts.-> ENC
  B3["BUG3 env.run(act); kaggle calls agent(obs,config)<br/>→ config bound to me= → owner!=me → 0 launches"]:::bad -.corrupts.-> ACT

  classDef bad fill:#fde,stroke:#c33,color:#900;
```

All three compound into the same symptom: the policy emits ~no launches → "NOOP collapse" → looks like RL
failing, but the network was broken on load and never evaluated right.

## The 3 bugs

| # | Symptom | Root cause | Fix | File |
|---|---------|-----------|-----|------|
| 1 | argmax → NOOP; policy won't launch | `make_net_relpos` scored targets **multi-head** (`q.view(N,H,dh)`, `dh^-0.5`, mean over heads), but `az_train3` is **single-head** `einsum("bid,bjd->bij")·d^-0.5`. Loading the single-head BC `wq/wk` into the multi-head module **reinterprets the weight blocks** → scrambled pointer. | single-head content + `rel(R)→[N,N]` additive bias, **zero-init** (so net == warm-start at it0, relpos learns from 0) | `az_relpos.py` |
| 2 | 8.79 max logit diff vs `az_train3` even with bug1 fixed | `nn.TransformerEncoder` defaults `enable_nested_tensor=True`; the nested fast-path returns **different outputs under key-padding** than the dense path. `az_train3` sets it `False`. | `enable_nested_tensor=False` | `az_relpos.py` |
| 3 | 0 wins even when the net is correct | `env.run` got the raw `act()`; kaggle calls `agent(obs, config)`, so **`config` was bound to the seat arg `me`** → `planet.owner != me` always → **0 launches every turn**. | wrap in a 1-arg `agent(obs)` (used by harness + gate) | `az_actor_relpos.py`, `src/h2h_gate.py` |

## Verify (30 sec, before trusting any relpos run)
```python
# fixed relpos net must equal az_train3 numerically:
import torch, torch.nn as nn, az_train3 as AZ, az_relpos as RP
d = torch.load("<bc.pt>", map_location="cpu", weights_only=False); cfg = d["cfg"]
n3 = AZ.make_net(torch, nn, **cfg);          n3.load_state_dict(d["state"]);             n3.eval()
nr = RP.make_net_relpos(torch, nn, **cfg, pf=AZ.PF, gf=AZ.GF); nr.load_state_dict(d["state"], strict=False); nr.eval()
# feed identical P,M,G (+R for nr); on finite logits: max|l3 - lr| must be ~0.0
```
Plus: the deployed actor must be the **1-arg** `az_actor_relpos.agent` (not raw `act`), or kaggle feeds
`config` as `me` → 0 launches. Quick check: `python az_actor_relpos.py test <net.pt> 16 16` should be
nonzero vs producer (a real BC base ~0.3-0.4, not 0.000).

## Also worth carrying
- **Gate deployed-greedy, not gen/rollout WR.** Gen WR drifts *down* while the deployed policy climbs
  (measured: gen-vs-producer 0.17 while deployed 0.50). Peak is mid-training (~it8-10) → **keep best
  snapshot, never last**.
- **n≥120, antithetic seeds.** n=40 lies: our peak read 0.525 vs pcrux at n=40 but **0.364 at n=140**.
- **Lineage:** warm-start must be `az_train3` (PF=20); `MAX_P` must match between BC and RL; `ff_mult` must
  be passed (the fixed `make_net_relpos` accepts it).

Full results + the d384 recipe: `RL_RESULTS_2026-06-20.tex`, `D384_RL_LAUNCH.md`.
