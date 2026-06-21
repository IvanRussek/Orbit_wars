"""Fetch Orbit Wars replay episodes + the leaderboard rating map.

Data source = Kaggle's *published* daily episode datasets
(``kaggle/orbit-wars-episodes-<date>``). These are ToS-safe (CC0, posted by
Kaggle staff) so we avoid the rate-limited ``ListEpisodes`` scraping path and
the associated ban risk entirely.

Each episode is one JSON file named ``<episode_id>.json`` (~1.5-15 MB). We do
NOT download the whole 21 GB/day; we list filenames, sample K, and pull those.

Per-episode replays carry only agent *names* (no rating), so we separately
download the public leaderboard CSV -> ``data/meta/leaderboard.csv`` and build
a name->Elo map used downstream to keep only strong winners' moves.

Usage (base conda env, which has the kaggle pkg):
    python -m replikeit.sv.fetch --dates 2026-06-16,2026-06-15 --per-date 250
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
RAW = os.path.join(DATA, "replays", "raw")
META = os.path.join(DATA, "meta")


def _api():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def fetch_leaderboard(api) -> str:
    """Download the public leaderboard CSV; return its path."""
    os.makedirs(META, exist_ok=True)
    api.competition_leaderboard_download("orbit-wars", path=META)
    # the call drops a zip; unzip + normalise name
    import zipfile
    for z in glob.glob(os.path.join(META, "*.zip")):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(META)
        os.remove(z)
    csvs = sorted(glob.glob(os.path.join(META, "*publicleaderboard*.csv")))
    if not csvs:
        csvs = sorted(glob.glob(os.path.join(META, "*.csv")))
    dst = os.path.join(META, "leaderboard.csv")
    if csvs and os.path.abspath(csvs[-1]) != os.path.abspath(dst):
        import shutil
        shutil.copy(csvs[-1], dst)
    print(f"[lb] leaderboard -> {dst}")
    return dst


def list_filenames(api, slug: str, want: int, page_size: int = 200) -> list[str]:
    """Page through a dataset's file list, collecting up to ~want*3 names."""
    names: list[str] = []
    token = None
    target = max(want * 3, want + 50)
    while len(names) < target:
        resp = api.dataset_list_files(slug, page_token=token, page_size=page_size)
        files = getattr(resp, "files", None) or []
        for f in files:
            nm = getattr(f, "name", None) or str(f)
            if nm.endswith(".json"):
                names.append(nm)
        token = getattr(resp, "nextPageToken", None) or getattr(resp, "token", None)
        if not token or not files:
            break
        time.sleep(0.15)
    return names


def _dl_one(api, slug, nm, outdir):
    try:
        api.dataset_download_file(slug, nm, path=outdir, quiet=True)
        zp = os.path.join(outdir, nm + ".zip")
        if os.path.exists(zp):
            import zipfile
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(outdir)
            os.remove(zp)
        return True
    except Exception as e:  # noqa: BLE001
        return f"{e}"


def fetch_date(api, date: str, per_date: int, seed: int = 0, workers: int = 8) -> int:
    slug = f"kaggle/orbit-wars-episodes-{date}"
    outdir = os.path.join(RAW, date)
    os.makedirs(outdir, exist_ok=True)
    have = {os.path.basename(p) for p in glob.glob(os.path.join(outdir, "*.json"))}
    if len(have) >= per_date:
        print(f"[{date}] already have {len(have)} >= {per_date}, skip")
        return 0
    names = list_filenames(api, slug, per_date)
    rng = random.Random(seed + hash(date) % 10_000)
    rng.shuffle(names)
    todo = [nm for nm in names if nm not in have][:max(0, per_date - len(have))]
    got = 0
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_dl_one, api, slug, nm, outdir): nm for nm in todo}
        for fu in as_completed(futs):
            r = fu.result()
            if r is True:
                got += 1
                if got % 50 == 0:
                    print(f"[{date}] {got}/{len(todo)} downloaded", flush=True)
    print(f"[{date}] done: +{got} (total {len(have)+got})", flush=True)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default="2026-06-16,2026-06-15,2026-06-14",
                    help="comma-separated YYYY-MM-DD episode dataset dates")
    ap.add_argument("--per-date", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-leaderboard", action="store_true")
    args = ap.parse_args()

    api = _api()
    if not args.no_leaderboard:
        fetch_leaderboard(api)
    total = 0
    for d in [x.strip() for x in args.dates.split(",") if x.strip()]:
        total += fetch_date(api, d, args.per_date, args.seed, args.workers)
    print(f"[fetch] TOTAL new episodes: {total}")
    print(f"[fetch] raw dir: {RAW}")


if __name__ == "__main__":
    sys.exit(main())
