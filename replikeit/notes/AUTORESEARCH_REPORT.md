# Autoresearch report — BC scaling, scraping, findings (2026-06-19)

Overnight autoresearch on the entity-transformer BC. TL;DR: **data scaling lifts the
offline composite (0.68 → 0.7578, best yet); pair-bias feature is neutral; self-play
degrades BC; DataSphere GPU now works.**

## 1. How to scrape training data (episodes)

No public dataset exists — episodes are scraped live from Kaggle's internal episode API.
Scrapers are on branch `max/scrapers` (`scrapers/`) + on beleriand `~/orbit-wars2/`.

**Auth:** `~/.kaggle/access_token` (raw token) → sent as `Authorization: Bearer <tok>`.

**Endpoints:**
- `ListEpisodes` — `POST https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes`
  body `{"submissionId": <id>}` → episodes + each agent's `submissionId`/`teamId`/`updatedScore`.
- replay JSON — `https://www.kaggleusercontent.com/episodes/{episode_id}.json`

Both crawl UP the ladder (always expand the highest-scored submission seen).

**Daily workflow:**
```bash
# strong-only (both agents >=1500), the BC-bootstrap puller:
python scrape_strong.py ./ep/$(date +%m-%d) 3000 1500
# then point the dataset build at the collected replay dirs (FEAT_V=3):
python -m replikeit.sv.dataset --tag v3<N> --workers 40
```
Re-run daily with a fresh outdir to accumulate dates. Current cache: `~/orbit-wars2/ep/`
(~29k strong 2p episodes across 7 dates) → de-duped → ~6M (state,action) samples = `v3full`.

## 2. Data-scaling formula (how much data)

Composite = mean winrate vs the diverse 8-bot real-engine pool {kuni05, penguin, roman,
safar1, shuming, suneet, vickimar, producer}. Same arch (d256 entity-transformer), FEAT_V3,
14 epochs, defend 2.0:

| data (strong states) | composite |
|---|---|
| ~978k (v3)   | ~0.70   |
| **6.0M (v3full)** | **0.7578** |

Roughly **log-linear**: `composite ≈ 0.70 + 0.073 · log10(N_states / 978k)`.
Extrapolations (same arch, more data — UNVERIFIED beyond 6M):
- 12M → ~0.78
- **27M → ~0.80**  (the friend's vkhydras-scale data point)
- 50M → ~0.82 (diminishing)

So: **to push composite higher, scale data; ~27M states ≈ 0.80 composite.** Pair with a
bigger net (data ~ params; 6M ↔ d256-d384, 27M ↔ d512). Scrape more dates + DAgger the
hard-to-imitate launches to climb the curve.

⚠️ **CAVEAT — composite ≠ ladder.** The friend's svbc_v1 (composite 0.68) laddered only
**777** (vs pcrux 1257). The offline composite/round-robin anti-correlates with the ladder
(Spearman ~−1 on config tweaks). So the scaling formula is for the PROXY; the ladder must
be read directly (blind-submit). We submitted B2 (0.7578) as the first ladder probe of the
scaled BC — pending.

## 3. Key findings

- **Pair-bias head: NEUTRAL at d256** (B1 pb 0.7526 vs B2 control 0.7578 — within noise,
  acc identical 0.5917). The +464-param per-(src,tgt) bias MLP doesn't help; the lift is
  DATA, not the feature. d384/d512 pairs in flight to confirm.
- **Self-play DEGRADES BC** (9-cell league×KL grid, value-GAE): critic learns (ev +0.9) but
  policy collapses — entropy explodes (5-9.5 → random), launch → noop (0.04-0.09), KL drifts
  (anchor doesn't hold), WR_lag<0.5 everywhere. Producer-league + strong KL didn't save it.
  → **BC scaling is the lift, not self-play.** Only RL that ever beat producer = residual-
  over-producer.
- **DataSphere GPU recipe** (was the blocker): default `torch` = cu130 (CUDA 13.0) but the
  V100 node driver 535 = max CUDA 12.2 → cuda_avail=FALSE. Fix = `torch==2.5.1+cu121`. NOT a
  machine choice. (Large-file upload, e.g. 86MB d512 base, hangs on the VPN → small bundles
  only; BC data 14GB won't bundle → BC stays on beleriand.)

## 4. Ops lessons (cost hours)
- beleriand per-user **disk quota** (400G) exceeded → torch can't mkstemp → all jobs crash +
  DataLoader workers wedge. Free with `rm` redundant npz.
- train.py DataLoader `num_workers=4` **fork-deadlocks** under multi-job CPU contention →
  `num_workers=0` (data is in-RAM TensorDataset, no loss).
- `pkill -f X` matches its own ssh shell → use bracket trick `pkill -f '[X]...'`.
- package.py must pin `FEAT_V` in main.py (eval env has none → defaults to DP17 → mismatch).
