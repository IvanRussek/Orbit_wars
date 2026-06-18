# Orbit Wars episode scrapers

Pull real top-ladder match replays from Kaggle's episode API for behavior cloning
("воруем у лучших"). No public dataset link exists — the data is scraped live from
the competition's internal episode graph, so each puller needs their own Kaggle token.

## Auth
Put a Kaggle access token at `~/.kaggle/access_token` (raw token string). The scripts
send it as `Authorization: Bearer <token>`.

## Source endpoints
- `ListEpisodes`  — `POST https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes`
  body `{"submissionId": <id>}` → that submission's episodes with each agent's
  `submissionId`, `teamId`, `updatedScore`.
- Replay JSON — `https://www.kaggleusercontent.com/episodes/{episode_id}.json`

Both crawl UP the rating ladder: always expand the highest-scored submission seen, so
you climb from low seeds to the true top.

## Scripts
- **`scrape_strong.py <outdir> [max_episodes=2000] [min_score=1500] [seed_sub=53236656]`**
  Strong-only puller. Keeps **2p** episodes where **both** agents are `>= min_score`
  (pure strong play). Writes replay JSONs + a `meta.json` (same format the BC build
  consumes). This is the one to use for a strong-BC bootstrap.

- **`scrape_episodes.py <out.pkl> [max_replays=400] [min_keep=1250]`**
  Greedy ladder crawl from our seeds; downloads episodes whose best agent
  `>= MIN_DL_SCORE`, keeps `(state, action)` samples from agents `>= min_keep`, tags
  each sample with the agent's ladder score so training can filter to the strong.

- **`intel_scrape.py`** — recon over top submissions (opponent intel).

## Quick start
```bash
python scrapers/scrape_strong.py ./ep/$(date +%m-%d) 3000 1500
```
Re-run daily with a fresh outdir to accumulate dates; point the BC dataset build at
the collected replay dirs.
