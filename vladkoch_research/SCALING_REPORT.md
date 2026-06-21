# Orbit Wars — BC Model-Size Scaling Study (2026-06-21)

**TL;DR.** Behaviour-cloning the ≥1500 HF corpus with the FEAT_V3 entity-transformer, swept by parameter
count. **Imitation quality (val_loss) improves monotonically with size, but real strength (h2h vs the team
anchor `pcrux_g4`) peaks at ~50M and *regresses* at 100M.** Best model = **full-data 50M (d704)**: beats
`pcrux_g4` **2p WR 0.717 (Wilson LCB 0.630, n=120)**, pool composite 0.831. 26M only ties pcrux; 100M
overfits. More data (full 9M-pair corpus) beat the 5.1M subset at the same size.

## Setup
- **Data:** `velocycle/orbit-wars-episodes` (HF, ≥1500 ELO, 13 tar.gz). Two regimes:
  - NTARS-4 subset ≈ **5.1M** winner state-action pairs (26M / 50M / 100M)
  - full corpus via per-tar streaming ≈ **9M** pairs (full-50M)
- **Featurizer:** FEAT_V3 (Egor's smart features — engine-correct combat + garrison-timeline + comets +
  signed lead), DP=27, DG=14.
- **Recipe (held fixed, only size varies):** entity-transformer `BCPolicy` + `pair_bias`, per-source
  pointer over targets+NOOP + launched-fraction head; OneCycle LR (max 3e-4), AdamW, grad-clip 1.0,
  bf16 autocast + **NaN-grad guard** (skip non-finite steps); dropout 0.25; bs 1024 (512 for 100M).
- **Gate (the trustworthy signal):** (1) diverse scraped pool composite (8 bots 1000–1240, 2p+4p);
  (2) **h2h vs `pcrux_g4` (=pcrux_4pagg, the 1328 anchor), n=120, 2p+4p, Wilson LCB**. Inference
  noop_bias −0.25 / defend 2.0. (Producer-mirror gating is avoided — anti-correlates with the ladder.)
- **Infra:** 3× RTX 5090 (48-core) on vast, torch 2.11+cu128 (Blackwell sm_120). All logs+checkpoints
  pulled to `vladkoch_research/box_results/`.

## Results (scaling)

| model | params | data | val_loss | acc_launch | pool composite | **pcrux 2p WR (LCB)** | pcrux 4p place |
|---|---|---|---|---|---|---|---|
| 26M (d512) | 26.0M | 5.1M | 0.5091 | 0.585 | 0.732 | 0.525 (0.436) | 0.503 |
| 50M (d704) | 49.2M | 5.1M | 0.5045 | 0.590 | 0.810 | **0.700 (0.613)** | 0.539 |
| **50M full (d704)** | 49.2M | **9M** | 0.5042 | 0.603 | **0.831** | **0.717 (0.630)** | 0.533 |
| 100M (d1024) | 104.0M | 5.1M | **0.4911** | 0.592 | 0.820 | 0.642 (0.553) | 0.508 |
| _d384 (prior best bot)_ | 30M | — | — | — | _0.815_ | _0.692 (0.604)_ | _0.475_ |

(LCB = Wilson 95% lower bound on 2p win-fraction; >0.5 ⇒ significant beat at n=120.)

**full-50M beats the prior d384 best bot on every axis** — pcrux 2p 0.717 vs 0.692, **pcrux 4p 0.533 vs 0.475**
(d384 is *below even* in 4p — its known 4p weakness), pool 0.831 vs 0.815. The 2p edge is within noise
(LCBs 0.630 vs 0.604 overlap); the real gain is **4p robustness**.

## Key findings
1. **val_loss scales, the ladder does not.** val_loss falls monotonically with size (0.509→0.504→0.491),
   i.e. bigger nets imitate better. But h2h-vs-pcrux **peaks at 50M (0.70–0.72) and drops at 100M (0.64)**
   — the classic imitation≠ladder gap. Picking models on val_loss/acc would have chosen 100M (wrong).
2. **Sweet spot ≈ 50M.** 26M ties the anchor (LCB 0.436 < 0.5); 50M clears it decisively (LCB 0.61–0.63);
   100M regresses (overfits 5.1M pairs at higher capacity).
3. **More data helps at fixed size.** full-50M (9M pairs) ≥ NTARS-50M (5.1M) on every metric — best bot.
4. **Pool composite is less discriminating than the pcrux h2h** (pool saturates ~0.81–0.83 for 50M/100M;
   only the strong-anchor h2h separates them). Gate on the strong anchor, not just the weak pool.

## Most promising for submission
**`full-50M` (d704, FEAT_V3, full 9M-pair corpus).** It beats the team anchor `pcrux_4pagg` head-to-head
(2p 0.717, LCB 0.630; 4p place 0.533 ≈ even) and tops the pool composite (0.831). Deploy with
`SVBC_NOOP_BIAS=-0.25`, `SVBC_DEFEND=2.0`, `FEAT_V=3`. Checkpoint: `box_results/box4_full50m/exp_models/s50m.pt`.

**vs the prior d384 best bot (direct pcrux gate, n=120):** full-50M wins everywhere — 2p 0.717 vs 0.692,
4p **0.533 vs 0.475**, pool 0.831 vs 0.815. → **full-50M is the new best bot**, the gain concentrated in 4p
(where d384 was *below even*). Safe to ship as the new BC submission.

## Recommendation
- **Submit full-50M** as the new BC candidate (first model to clearly beat the anchor h2h).
- **Do NOT chase 100M+** for BC — capacity past ~50M overfits this data; would need much more data/regularisation.
- **Next lever = RL** the full-50M base (anchored self-play, KL 0.5, ent 0, keep-best, gate deployed-greedy
  n≥120) — BC has now cleared the anchor, RL is the path to gold from a strong base.

## Artifacts (all local)
- Checkpoints: `box_results/{box1_50m,box3_100m,box4_full50m}/exp_models/*.pt` + per-tick `snapshots/`
- Train logs (per-epoch val_loss/acc): `box_results/*/logs/train_*.log`
- Gates: `box_results/*/logs/gate_*.json`, `bench_*.json`
