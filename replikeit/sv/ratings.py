"""Leaderboard name -> Elo map (built from data/meta/leaderboard.csv)."""
from __future__ import annotations

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LB = os.path.abspath(os.path.join(HERE, "..", "data", "meta", "leaderboard.csv"))


def load_ratings(path: str | None = None) -> dict[str, float]:
    """Return {TeamName: Score}. TeamName matches replay info.Agents[i].Name."""
    path = path or LB
    out: dict[str, float] = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = (row.get("TeamName") or "").strip()
            try:
                out[name] = float(row.get("Score") or "nan")
            except ValueError:
                continue
    return out
