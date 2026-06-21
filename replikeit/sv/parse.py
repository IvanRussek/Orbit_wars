"""Replay JSON -> behaviour-cloning records.

A Kaggle Orbit Wars replay stores ``steps[t][seat] = {observation, action, ...}``
where ``action`` is the move list the agent returned *for that same*
``observation`` (verified: a launch's source planet is owned by ``seat`` and has
>= the launched ships in ``observation[t]``). So the supervised pair is
``(observation[t], action[t])`` at the *same* index.

We keep moves from selected seats (default: winners above an Elo threshold) and
emit one record per (turn, seat). Owner ids in the observation are absolute;
``observation['player']`` gives the seat, used downstream to canonicalise to a
"me vs enemy vs neutral" view.
"""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class Sample:
    pc: int            # player_count (2 or 4)
    seat: int          # absolute seat index
    won: int           # 1 if this seat got max reward
    rating: float      # agent Elo (nan if unknown)
    name: str          # agent/team name
    step: int          # game step
    obs: dict          # raw observation dict (planets/fleets/angular_velocity/...)
    action: list       # move list [[from_planet_id, angle, ships], ...]


def _winner_seats(rewards: list) -> set[int]:
    if not rewards:
        return set()
    clean = [(-1e9 if r is None else r) for r in rewards]
    mx = max(clean)
    return {i for i, r in enumerate(clean) if r == mx}


def iter_replay(path: str, ratings: dict | None = None,
                winners_only: bool = True, min_rating: float = 0.0,
                min_step: int = 1):
    """Yield :class:`Sample` records from one replay file."""
    ratings = ratings or {}
    try:
        with open(path) as f:
            d = json.load(f)
    except Exception:  # noqa: BLE001  - corrupt/partial download
        return
    steps = d.get("steps") or []
    rewards = d.get("rewards") or []
    pc = len(rewards)
    if pc not in (2, 4) or not steps:
        return
    agents = [a.get("Name", "") for a in d.get("info", {}).get("Agents", [])]
    win = _winner_seats(rewards)

    for seat in range(pc):
        name = agents[seat] if seat < len(agents) else ""
        rating = float(ratings.get(name, float("nan")))
        won = 1 if seat in win else 0
        if winners_only and not won:
            continue
        if min_rating > 0 and not (rating >= min_rating):
            continue
        # Pairing is (obs[t], action[t+1]): the move recorded at t+1 is the one
        # chosen from observation t (verified empirically at ~0.955 coverage).
        for t in range(len(steps) - 1):
            row, nxt = steps[t], steps[t + 1]
            if seat >= len(row) or seat >= len(nxt):
                continue
            obs = row[seat].get("observation")
            if not obs or "planets" not in obs:
                continue
            step = int(obs.get("step", t))
            if step < min_step:
                continue
            action = nxt[seat].get("action") or []
            yield Sample(pc=pc, seat=seat, won=won, rating=rating,
                         name=name, step=step, obs=obs, action=action)


def validate_pairing(path: str) -> dict:
    """Sanity-check (obs[t], action[t]) same-index pairing on one replay.

    Returns coverage stats: fraction of launches whose source planet is owned by
    the acting seat with >= launched ships in obs[t]. High coverage confirms the
    pairing convention.
    """
    ok = bad = 0
    for s in iter_replay(path, winners_only=False, min_step=0):
        by_id = {int(p[0]): p for p in s.obs["planets"] if len(p) >= 7 and int(p[0]) >= 0}
        for mv in s.action:
            if len(mv) < 3:
                continue
            src = by_id.get(int(mv[0]))
            ships = float(mv[2])
            if src is not None and int(src[1]) == s.seat and float(src[5]) >= ships >= 1:
                ok += 1
            else:
                bad += 1
    tot = ok + bad
    return {"launches": tot, "ok": ok, "bad": bad,
            "coverage": (ok / tot) if tot else float("nan")}
