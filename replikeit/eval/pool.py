"""Diverse opponent pool for ladder-correlated benchmarking.

Rationale (see replikeit/notes/strategy.md): gating new bots vs producer-MIRROR
anti-correlates with the real Kaggle ladder (Spearman ~ -1, our own SESSION_REPORT
+ Dmitrii's talk both confirm the rock-paper-scissors / proxy-inversion trap).
So we gate vs a DIVERSE pool of real scraped ladder bots spanning ~1000-1240 ELO,
in BOTH 2p and 4p, and additionally require no-regression vs our own anchor.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _p(rel):
    return os.path.join(REPO, rel)


# Strongest + most DIVERSE scraped opponents (avoid near-duplicates).
# (path, short_name, approx_elo)
POOL = [
    (_p("opponents/kuni05_producer_1240.py"),        "kuni05_1240",   1240),
    (_p("opponents/romantamrazov.py"),               "roman",         1224),
    (_p("opponents/roman_stronger.py"),              "roman_strong",  1230),
    (_p("opponents/suneetsaini.py"),                 "suneet",        1200),
    (_p("opponents/vickimar_1110.py"),               "vickimar",      1110),
    (_p("opponents/safar1_lb-score-1101.py"),        "safar1",        1101),
    (_p("opponents/penguin069_vk_edits.py"),         "penguin",       1050),
    (_p("opponents/shuming_exp48.py"),               "shuming",       1000),
]

# Our own anchors (no-regression checks).
ANCHOR_BASE = _p("submissions/producer_v2s/main.py")   # deployed heuristic base
ANCHOR_BEST = _p("submissions/pcrux_v1/main.py")       # peak ladder bot (1257), slow (search)


def pool_paths():
    return [p for (p, _n, _e) in POOL]


def pool_names():
    return {p: n for (p, n, _e) in POOL}
