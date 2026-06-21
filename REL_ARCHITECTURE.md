# Relational architecture for Orbit Wars BC (the features that "сильно накидывают")

Our tournament proved BC **param-scaling is flat** (15M ≈ 73M ≈ 118M in 2p). The lever is
**relational features + architecture**, not size — because the flat token model relates
planets by **euclidean distance**, but Orbit Wars is **orbital** (planets move, fleet speed
scales with size) so the real relation is **time-to-arrive / reachability**. This package
gives the attention that signal directly.

Files (all in `replikeit/sv/`):
- `relfeat.py` — relational featurizer (vectorized, ~12 ms/state)
- `relmodel.py` — `RelPolicy` (edge-biased transformer + fleet pool + ETA-bias pointer)
- `reldataset.py` — builds relational BC shards
- `reltrain.py` — trains `RelPolicy` (same labels/metric as `train.py`)

## The levers (Rudenko's top-30 insights + our additions)

**EDGE matrix `[P,P,7]`** — per (source j → target i), fed as a **per-head additive attention
bias in every encoder layer AND the pointer** (so the policy relates planets by ETA, not distance):
| # | feature | source |
|---|---|---|
| 0 | `eta` — turns for j's FULL garrison to intercept moving i (vectorized fixed-point intercept) | Rudenko #1 |
| 1 | `reachable` — finite intercept & path clear of the sun | Rudenko |
| 2 | `ships_needed` — ships to CAPTURE i on arrival (enemy garrison grows over eta) | ours |
| 3 | `feasible` — j.garrison ≥ ships_needed (can take it NOW, full fleet) | ours |
| 4 | `sun_blocked` — straight launch path crosses the sun | ours |
| 5 | `dispatch` — in-flight ships resolving onto i, signed me-vs-enemy | Rudenko |
| 6 | `race` — min_own_eta − min_enemy_eta to i (who arrives first) | ours |

**NODE extras `[P,12]`** — concatenated into each planet token:
- **forward ownership / ship-count at horizons {5,10,20}** (engine top-2 combat rolled forward
  over in-flight fleets + production growth), **soonest flip tick**, **contested** — *Rudenko*
- **out-degree** (#planets j can capture now), **in-degree** (#enemies that can take it),
  **reachable production value**, **defendability** — *ours (graph degrees off the reach matrix)*

**FLEET-aggregation branch `[P,K=8,6]`** — top-K incoming fleets per planet
`[owner_rel, ships, eta, ·, ·, ships_vs_garrison]`, pooled by a **learnable query** (cross-attn)
into a per-planet fleet-context vector fused into the node embedding. *Rudenko*

## Model (`RelPolicy`)

```
tokens+node_extra ─┐
                   ├─Linear─► node ─(+ FleetPool(fleets)) ─┐
gvec ──────────────┘                                       ├─► [CLS | planets]
edge ─►MLP─►per-head bias ──────────────────────────────────┘   │
                                          N × EdgeLayer (edge-biased attn + FFN)
                                                         │
                          pointer: q·k/√d + pbias(edge)  ├─► logits [P,P+1] (targets+NOOP)
                                          frac head      ├─► frac   [P]
                                          value head(CLS)└─► value  [B]   (for PPO)
```
Output interface = **identical to `BCPolicy`** → existing labels, pointer-sampling, self-play
and the deploy bot work unchanged once they featurize with `relfeat`.

## Run (big iron)

```bash
# 1) build a FOCUSED relational dataset (edge ~22KB/state -> use high-rating subset)
python -m replikeit.sv.reldataset --tag relv1 --min-rating 1300 --workers 24

# 2) train BC (d384 ~15M; scaling is flat so start small, the WIN is the features)
AMP=1 FEAT_V=3 python -m replikeit.sv.reltrain --data relv1 --epochs 14 \
    --d-model 384 --layers 8 --heads 6 --ff 1536 --bs 384 --out rel_d384

# watch valTGT (down) + GAP (~0 = no overfit) + launch acc (up). Compare vs the flat d384.
```

Then RL on top (self-play, anchored) and deploy — both reuse `RelPolicy`'s identical output
interface; the deploy bot must call `relfeat.featurize_rel` (12ms/turn, well within 1s budget).

## Next features to add (same spirit — the file is built to extend)
- choke/occlusion degree (how often a planet blocks others' straight paths), mutual-reach edges,
- time-to-lose / time-to-defend per planet, production-weighted expansion potential at horizon T,
- second-order: "if I take i, what does it then let me reach" (2-hop reachability).
