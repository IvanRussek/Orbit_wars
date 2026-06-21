"""Resilient strong-replay scraper: accumulate across ListEpisodes throttle
windows. Each round probes the API; when open, runs one gentle early-stop crawl
+ CDN download (idempotent, skips existing); when 429, waits. The CDN download is
unlimited — only ListEpisodes (discovery) is rate-limited, so we gate on it.

    python -m replikeit.sv.scrape_resilient <outdir> <min_score> <max_hours>
"""
from __future__ import annotations
import os, sys, time, glob, json, subprocess, requests, warnings
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
H = {"Authorization": f"Bearer {TOK}", "Content-Type": "application/json"}
API = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
SEEDS = [53429481, 53430128, 53431630, 53433062]


def api_open():
    try:
        r = requests.post(API, headers=H, json={"submissionId": SEEDS[0]}, timeout=30)
        return r.status_code == 200 and len((r.json() or {}).get("episodes", [])) > 0
    except Exception:
        return False


def count(outdir):
    return len([f for f in glob.glob(os.path.join(outdir, "*.json")) if "meta" not in f])


def main():
    outdir = sys.argv[1]
    min_score = sys.argv[2] if len(sys.argv) > 2 else "1400"
    max_hours = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    os.makedirs(outdir, exist_ok=True)
    t_end = time.time() + max_hours * 3600
    rnd = 0
    while time.time() < t_end:
        rnd += 1
        if api_open():
            seed = SEEDS[rnd % len(SEEDS)]
            print(f"[res] round {rnd} OPEN seed={seed} have={count(outdir)}", flush=True)
            # one gentle crawl+download (early-stop keeps it ~30-80 calls)
            subprocess.run([sys.executable, os.path.join(HERE, "scrape_strong.py"),
                            outdir, "15000", min_score, str(seed), "400"],
                           timeout=3600)
            print(f"[res] round {rnd} done have={count(outdir)}", flush=True)
            time.sleep(900)   # rest the API after a crawl
        else:
            print(f"[res] round {rnd} closed (429) have={count(outdir)}; wait 900s", flush=True)
            time.sleep(900)
    print(f"[res] DONE have={count(outdir)} rounds={rnd}", flush=True)


if __name__ == "__main__":
    main()
