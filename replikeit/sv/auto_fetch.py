"""Ban-safe opportunistic replay fetcher (delayed auto-retry for data scaling).

The kaggle daily download quota is exhausted; it resets after some hours. This
runs unattended: each round it PROBES with a single download — only if that
succeeds (quota open) does it batch-fetch; if it 429s (closed) it just waits
longer. So when closed it makes ~1 request / long-interval (no hammering, no ban
escalation); when open it accumulates toward --target, then exits (-> notifies).

    python -m replikeit.sv.auto_fetch --target 3000 --initial-sleep 3600 --max-hours 12
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import time

from .fetch import _api, list_filenames, _dl_one, fetch_date, RAW

# fresh/untouched dates FIRST (06-13..16 already capped at 450) so open windows
# land on new data instead of re-hitting full datasets.
DATES = ["2026-06-11", "2026-06-10", "2026-06-09", "2026-06-08", "2026-06-07",
         "2026-06-06", "2026-06-05", "2026-06-04", "2026-06-03", "2026-06-02",
         "2026-06-01", "2026-05-31", "2026-05-30", "2026-05-29", "2026-05-28",
         "2026-05-27", "2026-05-26", "2026-05-25", "2026-05-24", "2026-05-23",
         "2026-06-12", "2026-06-13", "2026-06-14", "2026-06-15", "2026-06-16"]


def _count():
    return len(glob.glob(os.path.join(RAW, "*", "*.json")))


def _probe(api, date):
    ns = list_filenames(api, f"kaggle/orbit-wars-episodes-{date}", 2)
    if not ns:
        return False
    r = _dl_one(api, f"kaggle/orbit-wars-episodes-{date}", ns[0], "/tmp/_probe")
    shutil.rmtree("/tmp/_probe", ignore_errors=True)
    return r is True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=3000)
    ap.add_argument("--per-date", type=int, default=500)
    ap.add_argument("--initial-sleep", type=int, default=3600)
    ap.add_argument("--open-sleep", type=int, default=600)
    ap.add_argument("--closed-sleep", type=int, default=1800)
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    api = _api()
    print(f"[auto] start files={_count()} target={args.target}; initial wait {args.initial_sleep}s", flush=True)
    time.sleep(args.initial_sleep)
    t_end = time.time() + args.max_hours * 3600
    rnd = 0
    while _count() < args.target and time.time() < t_end:
        rnd += 1
        pdate = DATES[rnd % len(DATES)]
        if _probe(api, pdate):
            before = _count()
            for d in DATES:
                if _count() >= args.target:
                    break
                try:
                    fetch_date(api, d, args.per_date, workers=args.workers)
                except Exception as e:  # noqa: BLE001
                    print(f"[auto] {d} err {e}", flush=True)
            print(f"[auto] round {rnd} OPEN: {before}->{_count()} files", flush=True)
            time.sleep(args.open_sleep)
        else:
            print(f"[auto] round {rnd} closed (429); files={_count()}; wait {args.closed_sleep}s", flush=True)
            time.sleep(args.closed_sleep)
    print(f"[auto] DONE files={_count()} rounds={rnd}", flush=True)


if __name__ == "__main__":
    main()
