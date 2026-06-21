"""Scrape STRONG-PLAYER replays (>=1500 rating) for strong-BC bootstrap. Crawls the episode graph
up the ladder from a high seed, collects submissions with updatedScore >= MIN_SCORE, gathers their
2p episodes where BOTH agents are >=MIN_SCORE (pure strong play), downloads the replay JSONs
(parallel) + a meta.json (same format as jake_bulk -> reusable by the BC build).

  .venv/bin/python scrape_strong.py <outdir> [max_episodes=2000] [min_score=1500] [seed_sub=53236656]
"""
import sys, os, json, time, requests, warnings
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings("ignore")

TOK = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
H = {"Authorization": f"Bearer {TOK}", "Content-Type": "application/json"}
API = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
REPLAY = "https://www.kaggleusercontent.com/episodes/{}.json"


def list_episodes(sub_id):
    for _ in range(3):
        try:
            r = requests.post(API, headers=H, json={"submissionId": sub_id}, timeout=40)
            if r.status_code == 200:
                return r.json()
            time.sleep(0.8)
        except Exception:
            time.sleep(0.8)
    return {}


def main():
    outdir = sys.argv[1]
    max_eps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    min_score = float(sys.argv[3]) if len(sys.argv) > 3 else 1500.0
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 53236656
    os.makedirs(outdir, exist_ok=True)

    max_crawl = int(sys.argv[5]) if len(sys.argv) > 5 else 600

    # Phase 1: crawl the graph, collect >=min_score submissions + their episodes
    frontier = [seed]; crawled = set(); subs_hi = {}
    episodes = {}   # ep_id -> {id, agents:[...]}
    t0 = time.time()
    stall = 0; last_eps = 0
    while frontier and len(episodes) < max_eps * 2 and len(crawled) < max_crawl:
        # early-stop: if no new strong episodes for many subs, the reachable pool
        # is exhausted -> stop crawling and go download.
        if len(episodes) == last_eps:
            stall += 1
            if stall >= 80 and len(episodes) > 0:
                print(f"crawl stalled at {len(episodes)} eps (pool exhausted), stop", flush=True)
                break
        else:
            stall = 0; last_eps = len(episodes)
        # priority climb: always expand the highest-scored frontier sub
        frontier.sort(key=lambda s: subs_hi.get(s, 0.0))
        sub = frontier.pop()
        if sub in crawled:
            continue
        crawled.add(sub)
        j = list_episodes(sub)
        eps = j.get("episodes", []) if isinstance(j, dict) else []
        for e in eps:
            ags = e.get("agents", [])
            info = []
            ok = (len(ags) == 2)   # 2p only
            for i, a in enumerate(ags):
                sid = a.get("submissionId"); tid = a.get("teamId")
                sc = a.get("updatedScore") or 0.0
                if sid:
                    subs_hi[sid] = max(subs_hi.get(sid, 0.0), sc)
                    if sc < min_score:
                        ok = False
                info.append({"submissionId": sid, "teamId": tid, "index": a.get("index", i),
                             "reward": a.get("reward"), "updatedScore": sc})
            eid = e.get("id")
            if ok and eid and eid not in episodes:
                episodes[eid] = {"id": eid, "agents": info}
        # greedy CLIMB: queue the highest-scored unseen subs (reach the top from
        # any seed, even a low one — collection stays gated at >=min_score below)
        added = 0
        for sid, sc in sorted(subs_hi.items(), key=lambda x: -x[1]):
            if sid not in crawled and sid not in frontier:
                frontier.append(sid); added += 1
                if added >= 16:
                    break
        print(f"crawl: crawled={len(crawled)} hi_subs={sum(1 for v in subs_hi.values() if v>=min_score)} "
              f"strong_eps={len(episodes)} {time.time()-t0:.0f}s", flush=True)

    ep_list = list(episodes.values())[:max_eps]
    print(f"phase1 done: {len(ep_list)} strong 2p episodes to download")

    # Phase 2: download replays (parallel)
    def dl(ep):
        fp = os.path.join(outdir, f"{ep['id']}.json")
        if os.path.exists(fp) and os.path.getsize(fp) > 1000:
            return 1
        try:
            r = requests.get(REPLAY.format(ep["id"]), timeout=60)
            if r.status_code == 200 and len(r.content) > 1000:
                open(fp, "wb").write(r.content)
                return 1
        except Exception:
            pass
        return 0
    done = 0
    with ThreadPoolExecutor(max_workers=24) as ex:
        for k, ok in enumerate(ex.map(dl, ep_list)):
            done += ok
            if (k + 1) % 100 == 0:
                print(f"download {k+1}/{len(ep_list)} ok={done} {time.time()-t0:.0f}s", flush=True)
    # keep only successfully downloaded
    ep_list = [e for e in ep_list if os.path.exists(os.path.join(outdir, f"{e['id']}.json"))]
    json.dump(ep_list, open(os.path.join(outdir, "meta.json"), "w"))
    print(f"DONE: {len(ep_list)} replays in {outdir}, wall={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
