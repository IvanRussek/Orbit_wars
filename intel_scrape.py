"""
Intel scraper v2: find target TEAMS' current submissions by crawling the
episode graph up the rating ladder, then download their recent FULL replays.

  intel_scrape.py <teamId> <outdir> [max_replays=40] [seed_sub=53334488]
"""
import sys, os, json, time, heapq, requests, warnings
warnings.filterwarnings("ignore")

TOK = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
H = {"Authorization": f"Bearer {TOK}", "Content-Type": "application/json"}
API = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
REPLAY = "https://www.kaggleusercontent.com/episodes/{}.json"
THROTTLE = 0.25


def list_episodes(sub_id):
    for _ in range(3):
        try:
            r = requests.post(API, headers=H, json={"submissionId": sub_id}, timeout=40)
            if r.status_code == 200:
                return r.json()
            time.sleep(1.0)
        except Exception:
            time.sleep(1.0)
    return {}


def main():
    team_id = int(sys.argv[1])
    outdir = sys.argv[2]
    max_replays = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 53334488
    os.makedirs(outdir, exist_ok=True)

    # Phase 1: crawl up the ladder until we find the target team's submissions
    frontier = [(-1240.0, seed)]
    seen = set()
    target_subs = {}  # submissionId -> best updatedScore seen
    expansions = 0
    while frontier and expansions < 60 and len(target_subs) < 3:
        negsc, sub = heapq.heappop(frontier)
        if sub in seen:
            continue
        seen.add(sub)
        expansions += 1
        j = list_episodes(sub)
        time.sleep(THROTTLE)
        for e in j.get("episodes", []):
            for a in e.get("agents", []):
                sid, tid = a.get("submissionId"), a.get("teamId")
                sc = a.get("updatedScore") or 0
                if tid == team_id and sid:
                    if sc > target_subs.get(sid, -1):
                        target_subs[sid] = sc
                elif sid and sid not in seen:
                    heapq.heappush(frontier, (-sc, sid))
        if expansions % 10 == 0:
            print(f"crawl: expanded={expansions} frontier={len(frontier)} found={len(target_subs)}", flush=True)
    print(f"target team {team_id} submissions found: {target_subs}")
    if not target_subs:
        print("NOT FOUND — increase expansions or better seed")
        return

    # Phase 2: download recent replays of the target's best/most recent subs
    n = 0
    meta = []
    for sid in sorted(target_subs, key=lambda s: -target_subs[s]):
        j = list_episodes(sid)
        time.sleep(THROTTLE)
        eps = j.get("episodes", [])
        eps.sort(key=lambda e: (e.get("endTime") or {}).get("seconds", 0) if isinstance(e.get("endTime"), dict) else (e.get("endTime") or 0), reverse=True)
        print(f"sub {sid} (score~{target_subs[sid]:.0f}): {len(eps)} episodes")
        for e in eps:
            if n >= max_replays:
                break
            eid = e.get("id")
            fp = os.path.join(outdir, f"{eid}.json")
            if os.path.exists(fp):
                continue
            try:
                r = requests.get(REPLAY.format(eid), timeout=90)
                if r.status_code != 200:
                    continue
                rep = r.json()
            except Exception:
                continue
            time.sleep(THROTTLE)
            with open(fp, "w") as f:
                json.dump(rep, f)
            meta.append({"id": eid, "target_sub": sid, "agents": e.get("agents", [])})
            n += 1
        if n >= max_replays:
            break
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"DONE: {n} replays -> {outdir}")


if __name__ == "__main__":
    main()
