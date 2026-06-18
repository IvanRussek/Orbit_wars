"""
Scrape REAL top-ladder episodes for behavior cloning ("воруем у лучших").

ListEpisodes(submissionId) reveals each episode's agents (submissionId,
updatedScore, teamId). We greedy-crawl UP the rating ladder: always expand the
highest-scored submission seen, so we climb from our ~1010 seeds to the true top
(TonyK 1641, Isaiah 1772). Replays download from kaggleusercontent. We only
download episodes whose best agent >= MIN_DL_SCORE, and only keep (state,action)
samples from agents with score >= MIN_KEEP_SCORE. Every sample is tagged with
the agent's ladder score so training can filter to the strong.

  scrape_episodes.py <out.pkl> [max_replays=400] [min_keep=1250]
"""
import sys, os, json, time, pickle, heapq, requests, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)

TOK = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
H = {"Authorization": f"Bearer {TOK}", "Content-Type": "application/json"}
API = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
REPLAY = "https://www.kaggleusercontent.com/episodes/{}.json"
SEEDS = [53686224, 53721898, 53721033, 53706717, 53664975]  # current subs (2026-06-15)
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


def get_replay(eid):
    try:
        r = requests.get(REPLAY.format(eid), timeout=90)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def snapshot(obs):
    return {"player": obs.get("player", 0), "step": obs.get("step", 0),
            "av": obs.get("angular_velocity"),
            "planets": [list(p) for p in obs.get("planets", [])],
            "fleets": [list(f) for f in obs.get("fleets", [])]}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "scrape_data/top.pkl"
    max_replays = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    min_keep = float(sys.argv[3]) if len(sys.argv) > 3 else 1250.0
    min_dl = min_keep - 50
    os.makedirs(os.path.dirname(out), exist_ok=True)

    frontier = []  # max-heap by score: (-score, sub_id)
    sub_score = {}
    for s in SEEDS:
        heapq.heappush(frontier, (-1010.0, s)); sub_score[s] = 1010.0
    expanded = set(); dl_eps = set()
    samples = []; n_dl = 0; best_seen = 0.0

    while frontier and n_dl < max_replays:
        negscore, sub = heapq.heappop(frontier)
        if sub in expanded:
            continue
        expanded.add(sub)
        j = list_episodes(sub); time.sleep(THROTTLE)
        eps = j.get("episodes", [])
        # update scores of all submissions seen in these episodes
        for e in eps:
            agents = e.get("agents", [])
            for a in agents:
                sid = a.get("submissionId"); sc = a.get("updatedScore")
                if sid and sc is not None:
                    if sc > sub_score.get(sid, -1):
                        sub_score[sid] = sc
                    if sid not in expanded:
                        heapq.heappush(frontier, (-sc, sid))
                    best_seen = max(best_seen, sc)
            # download replay if this episode has a strong agent
            eid = e.get("id")
            emax = max([a.get("updatedScore") or 0 for a in agents], default=0)
            if eid in dl_eps or emax < min_dl:
                continue
            rep = get_replay(eid); time.sleep(THROTTLE)
            dl_eps.add(eid)
            if not rep:
                continue
            n_dl += 1
            steps = rep.get("steps", [])
            # map agent index -> score (agents list order = player index)
            ascore = {}
            for a in agents:
                ascore[a.get("index", 0)] = a.get("updatedScore") or 0
            # per-seat game outcome (final reward: +1 win / -1 loss / 0 tie) for
            # outcome-weighted BC ("learn from games that went well").
            final = steps[-1] if steps else []
            outc = {p: (final[p].get("reward") if p < len(final) and isinstance(final[p], dict) else None)
                    for p in range(len(final))}
            # Kaggle replays store the action alongside the resulting state:
            # action[t + 1] is the move chosen from observation[t].
            for t in range(max(0, len(steps) - 1)):
                for p in range(len(steps[t])):
                    if ascore.get(p, 0) < min_keep:
                        continue
                    cell = steps[t][p]
                    next_cell = steps[t + 1][p] if p < len(steps[t + 1]) else {}
                    obs = cell.get("observation") or {}
                    act = next_cell.get("action")
                    if not obs.get("planets"):
                        continue
                    samples.append({"score": ascore.get(p, 0), "sub": sub, "eid": eid,
                                    "won": outc.get(p), "state": snapshot(obs), "action": act})
            if n_dl % 10 == 0:
                with open(out, "wb") as f:
                    pickle.dump(samples, f)
                print(f"dl={n_dl} samples={len(samples)} frontier={len(frontier)} "
                      f"best_seen={best_seen:.0f} cur_sub_score={-negscore:.0f}", flush=True)
    with open(out, "wb") as f:
        pickle.dump(samples, f)
    print(f"DONE dl={n_dl} samples={len(samples)} best_seen={best_seen:.0f}")


if __name__ == "__main__":
    main()
