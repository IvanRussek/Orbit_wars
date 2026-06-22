"""
features.py — enc2dec FEATURE BUILDER (S3 of SPEC.md, FROZEN contract).

Implements PDF Section 3 EXACTLY:
  (a) CANONICALIZATION by rotational symmetry — rotate positions, velocity
      vectors AND fleet headings so the observer's home sector lands on the
      canonical +x axis. Rotation ONLY, never mirror (a mirror flips orbit
      direction and breaks physics). angular_velocity is invariant.
  (b) PHYSICALLY-ACCURATE THREATS — every in-flight fleet is driven through the
      vendored engine (engine.first_collision_batch, bit-exact mirror of
      engine.first_collision) to the planet it ACTUALLY hits; per target planet
      we aggregate incoming friendly/enemy ship counts + nearest arrival ETA,
      plus per-enemy accounting (4p hooks).
  (c) GEOMETRY-IN-MODEL — raw (canonicalized) token coords stay in the planet
      tokens so the encoder can recompute pairwise distance/ETA in-attention.
      We do NOT emit a dense PxP tensor.

Public API:
    featurize(obs, me=None) -> dict of numpy arrays:
        planets    : [MAX_P, N_PLANET_FEATS] float32
        glob       : [N_GLOBAL_FEATS]        float32
        mask_alive : [MAX_P]                  bool
        mask_src   : [MAX_P]                  bool   (legal "from")
        mask_tgt   : [MAX_P]                  bool   (legal "to")
        planet_ids : [MAX_P]                  int64  (engine planet id per slot, -1 pad)
        theta      : float (canonicalization rotation; emit_angle = canon - theta)
        meta       : dict (n_players, me, home_id, enemy_seats)

The ONLY physics dependency is engine.py (vendored, bit-exact). No other
orbit-wars module is imported (all of it is outdated, per SPEC).

A fast path (first_collision_batch) is asserted bit-exact against the slow
scalar path (engine.first_collision) in the __main__ smoke test.

Run the smoke test (featurize real strong_1500 states, shape + NaN/inf check +
bit-exact assert):

    python features.py --intel /home/max/kaggle/orbit-wars/recon/intel/strong_1500 \
        --n_files 6 --per_file 8
"""
from __future__ import annotations

import os
import math
import argparse

import numpy as np

# vendored bit-exact physics ONLY
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # kaggle execs without __file__
    HERE = os.getcwd()
import sys
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import engine as E  # noqa: E402

# ===========================================================================
# FROZEN constants (mirror SPEC.md §0; bump FEAT_VERSION on any change here).
# ===========================================================================
FEAT_VERSION = 1

MAX_P = 64
MAX_FLEETS = 96
N_PLANET_FEATS = 90
N_GLOBAL_FEATS = 46
MAX_ENEMIES = 3
SIZE_PARAM = "log_fraction"

CENTER = E.CENTER          # 50.0
SUN_RADIUS = E.SUN_RADIUS  # 10.0
CANON_HOME_ANGLE = 0.0     # home sector rotated onto +x axis

# nominal mid-flight ETA used for static capture-cost features (ticks)
_NOMINAL_ETA = 20.0
_FRONTIER_DIST = 25.0      # "is_frontier": nearest enemy planet within ~25 units


# ===========================================================================
# helpers
# ===========================================================================
def _wrap_pi(a):
    """Wrap angle(s) to (-pi, pi]."""
    return (np.asarray(a) + math.pi) % (2.0 * math.pi) - math.pi


def _home_angle(obs, me, planets):
    """Observer home angle phi = atan2(home_y-50, home_x-50).

    Home = the observer's planet of LARGEST initial production (tie-break
    smallest id), read from obs['initial_planets'] filtered to owner==me. If the
    observer owns none initially, fall back to current planet of max production;
    else phi=0. Returns (phi, home_id)."""
    init = obs.get("initial_planets") or []
    best = None  # (-(prod), id, x, y)
    for p in init:
        if p is None or len(p) < 7:
            continue
        pid, owner, x, y, _r, _ships, prod = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
        if owner != me:
            continue
        key = (-float(prod), float(pid))
        if best is None or key < best[0]:
            best = (key, int(pid), float(x), float(y))
    if best is None:
        # fall back to current planets owned by me
        mine = planets[(planets[:, 1] == me)] if planets.shape[0] else planets
        if mine.shape[0]:
            # max production, tie-break smallest id
            order = np.lexsort((mine[:, 0], -mine[:, 6]))
            row = mine[order[0]]
            phi = math.atan2(row[3] - CENTER, row[2] - CENTER)
            return phi, int(row[0])
        return 0.0, -1
    _key, home_id, hx, hy = best
    return math.atan2(hy - CENTER, hx - CENTER), home_id


def _rotate_xy(x, y, theta):
    """Rigid rotation about the sun center (50,50)."""
    ct, st = math.cos(theta), math.sin(theta)
    dx = x - CENTER
    dy = y - CENTER
    return (CENTER + ct * dx - st * dy, CENTER + st * dx + ct * dy)


def _canonicalize(planets, fleets, theta):
    """Return rotated copies of planets/fleets arrays.

    planets [P,7] [id,owner,x,y,r,ships,prod] -> rotate (x,y) about center.
    fleets  [F,7] [id,owner,x,y,angle,from_id,ships] -> rotate (x,y) AND heading.
    angular_velocity is UNCHANGED (rotation preserves spin)."""
    ct, st = math.cos(theta), math.sin(theta)
    P = planets.copy()
    if P.shape[0]:
        dx = P[:, 2] - CENTER
        dy = P[:, 3] - CENTER
        P[:, 2] = CENTER + ct * dx - st * dy
        P[:, 3] = CENTER + st * dx + ct * dy
    Fl = fleets.copy()
    if Fl.shape[0]:
        dx = Fl[:, 2] - CENTER
        dy = Fl[:, 3] - CENTER
        Fl[:, 2] = CENTER + ct * dx - st * dy
        Fl[:, 3] = CENTER + st * dx + ct * dy
        Fl[:, 4] = _wrap_pi(Fl[:, 4] + theta)
    return P, Fl


def _enemy_seats(me, n_players):
    """FROZEN ordering (SPEC §3): enemy slot k = seat (me+1+k) mod n, first n-1
    enemies; remaining padded with -1."""
    seats = []
    for k in range(n_players - 1):
        seats.append((me + 1 + k) % n_players)
    while len(seats) < MAX_ENEMIES:
        seats.append(-1)
    return seats[:MAX_ENEMIES]


# ===========================================================================
# THREAT physics (S3.b) — drive every in-flight fleet to its REAL impact planet
# ===========================================================================
def _fleet_impacts(planets, fleets, av, use_fast=True):
    """For every in-flight fleet, return its real impact (kind, slot, pid, tick)
    by driving it through the engine first-contact.

    `planets` is in CANONICAL SLOT ORDER (row index = engine tie-break slot).
    Fleet position is the CURRENT (canonicalized) fleet location; the fleet is
    ALREADY in flight, so its trajectory must start EXACTLY at its obs position
    with NO launch-surface offset. The engine first-contact unconditionally
    advances the start by dx*(srcr + LAUNCH_SURFACE_OFFSET) (that +0.1 is only
    correct for a fresh launch leaving a planet surface). To cancel it for an
    in-flight fleet we pass srcr = -LAUNCH_SURFACE_OFFSET, giving a net
    start = (fx, fy) exactly. (Passing srcr=0 would inject a spurious +0.1
    forward nudge and mis-report grazing fleets — kind='planet' vs the true
    'oob' for a fleet skimming a planet edge.)

    use_fast=True -> engine.first_collision_batch (vectorized); else the scalar
    engine.first_collision per fleet. The two are bit-exact (asserted in
    __main__)."""
    F = fleets.shape[0]
    if F == 0:
        return (np.zeros(0, np.int64), np.full(0, -1, np.int64),
                np.full(0, -1, np.int64), np.zeros(0, np.int64))
    fx = fleets[:, 2]
    fy = fleets[:, 3]
    fang = fleets[:, 4]
    fsh = fleets[:, 6]
    # already in flight: cancel the engine's +LAUNCH_SURFACE_OFFSET nudge so the
    # trajectory starts EXACTLY at (fx, fy) (net surface offset = 0).
    srcr = np.full(F, -E.LAUNCH_SURFACE_OFFSET, np.float64)

    if use_fast and planets.shape[0] > 0:
        res = E.first_collision_batch(fx, fy, srcr, fang, fsh, planets, av)
        return res["kind"], res["slot"], res["pid"], res["tick"]

    # scalar fallback (also used to build the bit-exact ground truth)
    kind = np.full(F, 3, np.int64)
    slot = np.full(F, -1, np.int64)
    pid = np.full(F, -1, np.int64)
    tick = np.full(F, 300, np.int64)
    pid_to_slot = {int(planets[i, 0]): i for i in range(planets.shape[0])}
    kmap = {"planet": 0, "sun": 1, "oob": 2, "none": 3}
    plist = [planets[i] for i in range(planets.shape[0])]
    for j in range(F):
        # synthesize a src row at the fleet's current point whose radius cancels
        # the engine's +LAUNCH_SURFACE_OFFSET nudge (net start = (fx, fy)).
        src = np.array([-1.0, fleets[j, 1], fx[j], fy[j],
                        -E.LAUNCH_SURFACE_OFFSET, fsh[j], 0.0])
        k, hpid, t = E.first_collision(src, float(fang[j]), int(fsh[j]), plist, av)
        kind[j] = kmap[k]
        tick[j] = t
        if k == "planet":
            pid[j] = hpid
            slot[j] = pid_to_slot.get(int(hpid), -1)
    return kind, slot, pid, tick


# ===========================================================================
# MAIN FEATURIZER
# ===========================================================================
def featurize(obs, me=None, use_fast=True, n_players=None):
    """Build the FROZEN feature dict for a single observation.

    obs       : raw orbit_wars observation dict.
    me        : observer seat (defaults to obs['player']).
    n_players : optional authoritative seat count override. The data builder
                passes len(steps[0]) here so the canonical enemy-seat ordering
                and is_2p/is_4p flags are exact for training labels instead of
                relying on the owner heuristic (which mislabels a 4p board as 2p
                when seats 2/3 are eliminated). Deploy leaves this None.
    Returns the dict described in the module docstring.
    """
    s = E.state_from_obs(obs, n_players=n_players)
    if me is None:
        me = s["player"]
    me = int(me)
    n_players = int(s["n_players"])
    av = float(s["av"])
    step = s["step"] if s["step"] is not None else 0

    planets0 = s["planets"]           # [P,7] alive only, slot order
    fleets0 = s["fleets"]             # [F,7]
    P = planets0.shape[0]

    # ---- (a) canonicalization -------------------------------------------
    phi, home_id = _home_angle(obs, me, planets0)
    theta = CANON_HOME_ANGLE - phi
    planets, fleets = _canonicalize(planets0, fleets0, theta)
    F = fleets.shape[0]

    enemy_seats = _enemy_seats(me, n_players)
    seat_to_eslot = {seat: i for i, seat in enumerate(enemy_seats) if seat >= 0}

    # ---- (b) physically-accurate threats --------------------------------
    f_kind, f_slot, f_pid, f_tick = _fleet_impacts(planets, fleets, av, use_fast=use_fast)
    # only fleets that actually hit a planet contribute to threat aggregation
    hit = (f_kind == 0) & (f_slot >= 0)

    # per-planet-slot aggregates
    inc_fr_ships = np.zeros(P, np.float64)
    inc_en_ships = np.zeros(P, np.float64)
    inc_fr_cnt = np.zeros(P, np.float64)
    inc_en_cnt = np.zeros(P, np.float64)
    near_fr_eta = np.full(P, 1e9, np.float64)
    near_en_eta = np.full(P, 1e9, np.float64)
    inbound_from_me = np.zeros(P, np.float64)
    max_en_wave = np.zeros(P, np.float64)        # biggest single enemy fleet
    max_tick = np.zeros(P, np.float64)           # latest arrival among inbound
    # per-enemy inbound ships + nearest eta
    en_inc_ships = np.zeros((P, MAX_ENEMIES), np.float64)
    en_near_eta = np.full((P, MAX_ENEMIES), 1e9, np.float64)

    for j in range(F):
        if not hit[j]:
            continue
        sl = int(f_slot[j])
        owner = int(fleets[j, 1])
        sh = float(fleets[j, 6])
        tk = float(f_tick[j])
        max_tick[sl] = max(max_tick[sl], tk)
        if owner == me:
            inc_fr_ships[sl] += sh
            inc_fr_cnt[sl] += 1.0
            near_fr_eta[sl] = min(near_fr_eta[sl], tk)
            inbound_from_me[sl] += sh
        elif owner >= 0:
            inc_en_ships[sl] += sh
            inc_en_cnt[sl] += 1.0
            near_en_eta[sl] = min(near_en_eta[sl], tk)
            max_en_wave[sl] = max(max_en_wave[sl], sh)
            es = seat_to_eslot.get(owner)
            if es is not None:
                en_inc_ships[sl, es] += sh
                en_near_eta[sl, es] = min(en_near_eta[sl, es], tk)

    # ---- ranks / nearest-planet geometry (canonical frame) --------------
    px = planets[:, 2] if P else np.zeros(0)
    py = planets[:, 3] if P else np.zeros(0)
    owners = planets[:, 1].astype(np.int64) if P else np.zeros(0, np.int64)
    ships = planets[:, 5] if P else np.zeros(0)
    prods = planets[:, 6] if P else np.zeros(0)
    rads = planets[:, 4] if P else np.zeros(0)

    if P:
        prod_rank = np.argsort(np.argsort(-prods, kind="stable"), kind="stable")
        ships_rank = np.argsort(np.argsort(-ships, kind="stable"), kind="stable")
        # pairwise distances (P x P) — used ONLY for cheap scalar nearest-*
        # summaries, NOT emitted as a tensor.
        dxx = px[:, None] - px[None, :]
        dyy = py[:, None] - py[None, :]
        dist = np.hypot(dxx, dyy)
        np.fill_diagonal(dist, np.inf)
        is_mine = (owners == me)
        is_enemy = (owners >= 0) & (owners != me)
        is_neutral = (owners == -1)

        def _nearest_eta_to(mask):
            """Nearest straight-line ETA (dist / fleet_speed of a nominal 50-ship
            fleet) from each planet to any planet in `mask`."""
            if not mask.any():
                return np.full(P, 1e9)
            dsub = dist[:, mask]
            dmin = dsub.min(axis=1)
            v = E.fleet_speed(50)  # nominal mover speed
            return dmin / v

        near_enemy_planet_eta = _nearest_eta_to(is_enemy)
        near_neutral_eta = _nearest_eta_to(is_neutral)
        near_my_eta = _nearest_eta_to(is_mine)
        nearest_enemy_dist = (dist[:, is_enemy].min(axis=1)
                              if is_enemy.any() else np.full(P, 1e9))
    else:
        prod_rank = ships_rank = np.zeros(0, np.int64)
        is_mine = is_enemy = is_neutral = np.zeros(0, bool)
        near_enemy_planet_eta = near_neutral_eta = near_my_eta = np.zeros(0)
        nearest_enemy_dist = np.zeros(0)

    # observer home position (canonical) for eta_from_home
    home_xy = None
    if home_id >= 0 and P:
        hrow = planets[planets[:, 0] == home_id]
        if hrow.shape[0]:
            home_xy = (float(hrow[0, 2]), float(hrow[0, 3]))

    # enemy homeworld proxy: max enemy production
    enemy_max_prod = prods[is_enemy].max() if (P and is_enemy.any()) else 0.0

    # source affordances: reachable-target count (no-sun-cross) per source.
    # cheap geometric proxy: straight segment src->tgt does not cross sun.
    n_reach = np.zeros(P, np.float64)
    best_cap_val = np.zeros(P, np.float64)
    if P:
        for i in range(P):
            if owners[i] != me or ships[i] < 2:
                continue
            cnt = 0
            best = 0.0
            for k in range(P):
                if k == i:
                    continue
                if E.crosses_sun(px[i], py[i], px[k], py[k]):
                    continue
                cnt += 1
                tgt = planets[k]
                need = E.ships_needed(tgt, _NOMINAL_ETA, me, margin=1)
                if need > 0:
                    val = prods[k] / need
                    if val > best:
                        best = val
            n_reach[i] = cnt
            best_cap_val[i] = best

    # ---- assemble per-planet feature matrix -----------------------------
    feats = np.zeros((MAX_P, N_PLANET_FEATS), np.float32)
    planet_ids = np.full(MAX_P, -1, np.int64)
    nslot = min(P, MAX_P)

    for i in range(nslot):
        owner = int(owners[i])
        sh = float(ships[i])
        pr = float(prods[i])
        x = float(px[i])
        y = float(py[i])
        rad = float(rads[i])
        orb_r = math.hypot(x - CENTER, y - CENTER)
        is_orb = E.is_orbital(x, y, rad)
        phase = math.atan2(y - CENTER, x - CENTER)

        own_mine = owner == me
        own_enemy = (owner >= 0) and (owner != me)
        own_neutral = owner == -1

        nf_eta = near_fr_eta[i] if near_fr_eta[i] < 1e8 else None
        ne_eta = near_en_eta[i] if near_en_eta[i] < 1e8 else None
        f_in = inc_fr_ships[i]
        e_in = inc_en_ships[i]
        defense = sh  # current garrison as defense baseline
        # projected enemy garrison-busting wave by nearest enemy eta
        proj_enemy = e_in
        # future garrison_at for owner-flip prediction
        ga_enemy = E.garrison_at(planets[i], ne_eta, me) if ne_eta is not None else 0.0
        ga_friend = E.garrison_at(planets[i], nf_eta, me) if nf_eta is not None else 0.0
        will_flip_to_enemy = bool(own_mine and (e_in > sh) and
                                  (ne_eta is not None) and
                                  (nf_eta is None or ne_eta <= nf_eta))
        will_flip_to_me = bool((not own_mine) and (f_in > E.garrison_at(planets[i], nf_eta, me))
                               if nf_eta is not None else False)
        under_attack = e_in > sh

        row = feats[i]
        # identity / ownership [0..7]
        row[0] = 1.0
        row[1] = float(own_mine)
        row[2] = float(own_enemy)
        row[3] = float(own_neutral)
        row[4] = 0.0  # own_dead reserved
        if own_enemy:
            es = seat_to_eslot.get(owner)
            if es is not None and es < 3:
                row[5 + es] = 1.0
        # geometry [8..19]
        row[8] = (x - CENTER) / 50.0
        row[9] = (y - CENTER) / 50.0
        row[10] = rad / 5.0
        row[11] = orb_r / 50.0
        row[12] = float(is_orb)
        row[13] = math.cos(phase)
        row[14] = math.sin(phase)
        row[15] = av * 100.0
        row[16] = (orb_r - SUN_RADIUS) / 50.0
        row[17] = abs(av) * orb_r
        row[18] = math.cos(phase)   # reserved dup
        row[19] = math.sin(phase)   # reserved dup
        # economy [20..29]
        row[20] = math.log1p(sh)
        row[21] = sh / 100.0
        row[22] = pr
        row[23] = math.log1p(pr)
        row[24] = sh / (sh + 1.0)
        row[25] = float(sh < 5)
        row[26] = float(prod_rank[i]) / MAX_P
        row[27] = float(ships_rank[i]) / MAX_P
        row[28] = pr * 10.0 / 100.0
        row[29] = float(pr >= 4)
        # threats [30..59]
        row[30] = math.log1p(f_in)
        row[31] = math.log1p(e_in)
        row[32] = inc_fr_cnt[i] / 8.0
        row[33] = inc_en_cnt[i] / 8.0
        row[34] = (nf_eta / 50.0) if nf_eta is not None else 1.0
        row[35] = (ne_eta / 50.0) if ne_eta is not None else 1.0
        net = f_in - e_in
        row[36] = math.copysign(math.log1p(abs(net)), net) if net != 0 else 0.0
        for es in range(MAX_ENEMIES):
            row[37 + es] = math.log1p(en_inc_ships[i, es])
            ee = en_near_eta[i, es]
            row[40 + es] = (ee / 50.0) if ee < 1e8 else 1.0
        row[43] = float(will_flip_to_enemy)
        row[44] = float(will_flip_to_me)
        row[45] = abs(ga_enemy) / 100.0
        row[46] = abs(ga_friend) / 100.0
        row[47] = (defense - max_en_wave[i]) / 100.0
        row[48] = float((f_in > 0) and (e_in > 0))
        row[49] = float(under_attack)
        row[50] = math.log1p(max(0.0, proj_enemy - defense))
        row[51] = math.log1p(max(0.0, sh - max_en_wave[i]))
        row[52] = (ne_eta / 50.0) if (under_attack and ne_eta is not None) else 1.0
        row[53] = math.log1p(inbound_from_me[i])
        row[54] = (sh + f_in - e_in) / 100.0
        row[55] = float((inc_fr_cnt[i] + inc_en_cnt[i]) > 0)
        row[56] = max_tick[i] / 50.0
        row[57] = float(P and (nearest_enemy_dist[i] < _FRONTIER_DIST))
        # 58,59 reserved -> 0
        # source affordances [60..71]
        is_valid_src = own_mine and sh >= 2
        row[60] = float(is_valid_src)
        row[61] = math.log1p(max(0.0, sh - 1.0))
        row[62] = E.fleet_speed(max(1, int(sh))) / 6.0
        row[63] = n_reach[i] / MAX_P
        row[64] = (near_enemy_planet_eta[i] / 50.0
                   if near_enemy_planet_eta[i] < 1e8 else 1.0)
        row[65] = (near_neutral_eta[i] / 50.0
                   if near_neutral_eta[i] < 1e8 else 1.0)
        row[66] = (near_my_eta[i] / 50.0 if near_my_eta[i] < 1e8 else 1.0)
        row[67] = min(best_cap_val[i] / 10.0, 5.0)  # normalized
        row[68] = math.log1p(inbound_from_me[i])     # outbound pressure proxy
        row[69] = float(own_mine and P and (nearest_enemy_dist[i] < _FRONTIER_DIST))
        # 70,71 reserved
        # target affordances [72..83]
        is_valid_tgt = (not own_mine) or under_attack
        row[72] = float(is_valid_tgt)
        cap_cost = E.ships_needed(planets[i], _NOMINAL_ETA, me, margin=1)
        row[73] = math.log1p(max(0, cap_cost))
        row[74] = min(pr / max(1.0, cap_cost), 5.0)
        row[75] = float(own_enemy)
        row[76] = float(own_neutral)
        row[77] = float(own_mine and under_attack)
        if home_xy is not None:
            d_home = math.hypot(x - home_xy[0], y - home_xy[1])
            row[78] = (d_home / E.fleet_speed(50)) / 50.0
        else:
            row[78] = 1.0
        row[79] = float(own_enemy and pr >= enemy_max_prod and enemy_max_prod > 0)
        nfe = nf_eta if nf_eta is not None else 50.0
        row[80] = (sh + pr * nfe) / 100.0
        row[81] = 1.0 - (orb_r / 50.0)
        # 82,83 reserved
        # 84..89 reserved -> 0
        planet_ids[i] = int(planets[i, 0])

    # ---- masks ----------------------------------------------------------
    mask_alive = np.zeros(MAX_P, bool)
    mask_src = np.zeros(MAX_P, bool)
    mask_tgt = np.zeros(MAX_P, bool)
    for i in range(nslot):
        owner = int(owners[i])
        sh = float(ships[i])
        own_mine = owner == me
        under_attack = inc_en_ships[i] > sh
        mask_alive[i] = True
        mask_src[i] = own_mine and sh >= 2
        mask_tgt[i] = (not own_mine) or under_attack

    # ---- global vector --------------------------------------------------
    glob = _global_vector(planets, owners, prods, ships, fleets, me, n_players,
                          enemy_seats, seat_to_eslot, step, av, inc_fr_ships,
                          inc_en_ships, is_neutral if P else np.zeros(0, bool))

    return {
        "planets": feats,
        "glob": glob,
        "mask_alive": mask_alive,
        "mask_src": mask_src,
        "mask_tgt": mask_tgt,
        "planet_ids": planet_ids,
        "theta": float(theta),
        "meta": {
            "n_players": n_players,
            "me": me,
            "home_id": home_id,
            "enemy_seats": enemy_seats,
            "feat_version": FEAT_VERSION,
        },
    }


def _global_vector(planets, owners, prods, ships, fleets, me, n_players,
                   enemy_seats, seat_to_eslot, step, av, inc_fr_ships,
                   inc_en_ships, is_neutral):
    g = np.zeros(N_GLOBAL_FEATS, np.float32)
    P = planets.shape[0]
    F = fleets.shape[0]

    # per-seat aggregates over planets and in-flight fleets
    seat_planets = {sd: 0 for sd in range(4)}
    seat_garrison = {sd: 0.0 for sd in range(4)}
    seat_prod = {sd: 0.0 for sd in range(4)}
    seat_inflight = {sd: 0.0 for sd in range(4)}
    seat_fleets = {sd: 0 for sd in range(4)}
    for i in range(P):
        o = int(owners[i])
        if o >= 0:
            seat_planets[o] += 1
            seat_garrison[o] += float(ships[i])
            seat_prod[o] += float(prods[i])
    for j in range(F):
        o = int(fleets[j, 1])
        if o >= 0:
            seat_inflight[o] += float(fleets[j, 6])
            seat_fleets[o] += 1

    seat_score = {sd: seat_garrison[sd] + seat_inflight[sd] for sd in range(4)}
    total_planets = max(1, P)
    total_prod = max(1e-6, sum(seat_prod[sd] for sd in range(4))
                     + float(prods[is_neutral].sum()) if P else 1e-6)
    total_ships = max(1e-6, float(ships.sum()) if P else 1e-6)
    my_score = seat_score[me]
    scores = [seat_score[sd] for sd in range(n_players)]
    max_score = max(scores) if scores else 0.0

    # clock / format [0..5]
    g[0] = step / 500.0
    g[1] = (500 - step) / 500.0
    g[2] = float(n_players == 2)
    g[3] = float(n_players == 4)
    g[4] = n_players / 4.0
    g[5] = float(step > 350)
    # my standing [6..15]
    n_alive_planets = int((owners >= -1).sum()) if P else 0  # all rows alive
    g[6] = seat_planets[me] / MAX_P
    g[7] = math.log1p(seat_garrison[me])
    g[8] = math.log1p(seat_prod[me])
    g[9] = math.log1p(seat_fleets[me])
    g[10] = math.log1p(seat_inflight[me])
    g[11] = math.log1p(my_score)
    g[12] = seat_planets[me] / total_planets
    g[13] = seat_prod[me] / total_prod
    g[14] = seat_garrison[me] / total_ships
    rank = 1 + sum(1 for sd in range(n_players) if seat_score[sd] > my_score)
    g[15] = rank / 4.0
    # per-enemy standing [16..36]
    base = 16
    for es in range(MAX_ENEMIES):
        seat = enemy_seats[es]
        off = base + es * 6
        if seat >= 0:
            es_score = seat_score[seat]
            g[off + 0] = seat_planets[seat] / total_planets
            g[off + 1] = math.log1p(seat_garrison[seat])
            g[off + 2] = math.log1p(seat_prod[seat])
            g[off + 3] = math.log1p(es_score)
            g[off + 4] = float((seat_planets[seat] > 0) or (seat_inflight[seat] > 0))
            g[off + 5] = min(es_score / max(1.0, my_score), 10.0)
        # else zero-padded
    g[34] = (max(seat_score[s] for s in [e for e in enemy_seats if e >= 0]) /
             max(1.0, my_score)) if any(e >= 0 for e in enemy_seats) else 0.0
    n_alive_en = sum(1 for s in enemy_seats if s >= 0 and
                     (seat_planets[s] > 0 or seat_inflight[s] > 0))
    g[35] = n_alive_en / 3.0
    g[36] = float(my_score >= max_score and my_score > 0)
    # board aggregates [37..45]
    n_neutral = int(is_neutral.sum()) if P else 0
    n_contested = 0
    for i in range(P):
        if inc_fr_ships[i] > 0 and inc_en_ships[i] > 0:
            n_contested += 1
    g[37] = n_neutral / MAX_P
    g[38] = P / MAX_P
    g[39] = n_contested / MAX_P
    total_inflight = sum(seat_inflight[sd] for sd in range(4))
    g[40] = math.log1p(total_inflight)
    g[41] = av * 100.0
    g[42] = (float(prods.mean()) / 6.0) if P else 0.0
    g[43] = math.log1p(float(ships.sum()) if P else 0.0)
    g[44] = float(step < 100)
    g[45] = 0.0  # reserved
    return g


# ===========================================================================
# FROZEN feature name tables (for documentation / debugging / introspection)
# ===========================================================================
PLANET_FEATURE_NAMES = [
    "is_alive", "own_mine", "own_enemy", "own_neutral", "own_dead",
    "enemy_idx_0", "enemy_idx_1", "enemy_idx_2",
    "x_norm", "y_norm", "radius_norm", "orb_radius_norm", "is_orbital",
    "orbit_cos", "orbit_sin", "ang_vel_signed", "dist_to_sun_edge",
    "tangential_speed", "sector_cos", "sector_sin",
    "ships_log", "ships_norm", "production", "prod_log", "garrison_frac",
    "is_capturable_cheap", "prod_rank_norm", "ships_rank_norm", "growth_10",
    "is_high_value",
    "inc_friendly_ships_log", "inc_enemy_ships_log", "inc_friendly_count",
    "inc_enemy_count", "nearest_friendly_eta", "nearest_enemy_eta",
    "net_inbound_log", "enemy0_inc_ships_log", "enemy1_inc_ships_log",
    "enemy2_inc_ships_log", "enemy0_nearest_eta", "enemy1_nearest_eta",
    "enemy2_nearest_eta", "will_flip_to_enemy", "will_flip_to_me",
    "garrison_at_first_enemy", "garrison_at_first_friend", "threat_margin",
    "contested", "under_attack", "reinforce_needed_log", "surplus_ships_log",
    "time_to_loss", "inbound_from_me_log", "net_after_arrivals", "any_inbound",
    "threats_resolved_eta", "is_frontier", "reserved_threat_0",
    "reserved_threat_1",
    "is_valid_source", "launchable_ships_log", "src_speed_full",
    "n_reachable_targets_norm", "nearest_enemy_planet_eta",
    "nearest_neutral_eta", "nearest_my_planet_eta", "best_capture_value",
    "outbound_pressure", "src_frontier", "reserved_src_0", "reserved_src_1",
    "is_valid_target", "capture_cost_log", "capture_value", "is_enemy_target",
    "is_neutral_target", "is_reinforce_target", "eta_from_home_norm",
    "enemy_homeworld", "defended_score", "strategic_centrality",
    "reserved_tgt_0", "reserved_tgt_1",
    "reserved_0", "reserved_1", "reserved_2", "reserved_3", "reserved_4",
    "reserved_5",
]
assert len(PLANET_FEATURE_NAMES) == N_PLANET_FEATS, len(PLANET_FEATURE_NAMES)

GLOBAL_FEATURE_NAMES = [
    "step_norm", "steps_remaining", "is_2p", "is_4p", "n_players_norm",
    "late_game",
    "my_planets_norm", "my_ships_log", "my_prod_log", "my_fleets_log",
    "my_inflight_log", "my_score_log", "my_share_planets", "my_share_prod",
    "my_share_ships", "my_rank_norm",
    "e0_planets_norm", "e0_ships_log", "e0_prod_log", "e0_score_log",
    "e0_alive", "e0_score_ratio",
    "e1_planets_norm", "e1_ships_log", "e1_prod_log", "e1_score_log",
    "e1_alive", "e1_score_ratio",
    "e2_planets_norm", "e2_ships_log", "e2_prod_log", "e2_score_log",
    "e2_alive", "e2_score_ratio",
    "strongest_enemy_ratio", "n_alive_enemies_norm", "i_am_leader",
    "neutral_planets_norm", "total_planets_norm", "contested_planets_norm",
    "total_inflight_log", "av_signed", "mean_prod_norm", "board_ship_log",
    "early_game", "reserved_global_0",
]
assert len(GLOBAL_FEATURE_NAMES) == N_GLOBAL_FEATS, len(GLOBAL_FEATURE_NAMES)


# ===========================================================================
# SMOKE TEST / __main__
# ===========================================================================
def _bitexact_threat_check(obs, me):
    """Assert the FAST (first_collision_batch) threat path matches the SLOW
    (scalar first_collision) path bit-for-bit, on a real obs."""
    s = E.state_from_obs(obs)
    phi, _hid = _home_angle(obs, me, s["planets"])
    theta = CANON_HOME_ANGLE - phi
    planets, fleets = _canonicalize(s["planets"], s["fleets"], theta)
    av = float(s["av"])
    if fleets.shape[0] == 0 or planets.shape[0] == 0:
        return 0
    fk, fs, fp, ft = _fleet_impacts(planets, fleets, av, use_fast=True)
    sk, ss, sp, st = _fleet_impacts(planets, fleets, av, use_fast=False)
    assert np.array_equal(fk, sk), f"kind mismatch\nfast={fk}\nslow={sk}"
    assert np.array_equal(fp, sp), f"pid mismatch\nfast={fp}\nslow={sp}"
    assert np.array_equal(ft, st), f"tick mismatch\nfast={ft}\nslow={st}"
    assert np.array_equal(fs, ss), f"slot mismatch\nfast={fs}\nslow={ss}"
    return int(fleets.shape[0])


def _smoke(intel_dir, n_files, per_file):
    import json
    import glob as _glob
    files = sorted(_glob.glob(os.path.join(intel_dir, "*.json")))[:n_files]
    if not files:
        print(f"[smoke] no json files in {intel_dir}")
        return

    n_feat = n_glob = 0
    nan_inf = 0
    total_examples = 0
    total_fleets_checked = 0
    src_slots = tgt_slots = 0

    for fpath in files:
        with open(fpath) as fh:
            d = json.load(fh)
        steps = d.get("steps") or []
        n_agents = len(steps[0]) if steps else 2
        # sample frames spread through the game where fleets are present
        cand = []
        for ti, fr in enumerate(steps):
            obs0 = fr[0]["observation"]
            if obs0.get("fleets"):
                cand.append(ti)
        if not cand:
            cand = list(range(len(steps)))
        idxs = cand[:: max(1, len(cand) // per_file)][:per_file]
        for ti in idxs:
            fr = steps[ti]
            for seat in range(n_agents):
                obs = fr[seat]["observation"]
                if not obs.get("planets"):
                    continue
                me = obs.get("player", seat)
                out = featurize(obs, me=me)
                total_examples += 1
                pl = out["planets"]
                gl = out["glob"]
                assert pl.shape == (MAX_P, N_PLANET_FEATS), pl.shape
                assert gl.shape == (N_GLOBAL_FEATS,), gl.shape
                assert out["mask_alive"].shape == (MAX_P,)
                assert out["mask_src"].shape == (MAX_P,)
                assert out["mask_tgt"].shape == (MAX_P,)
                assert out["planet_ids"].shape == (MAX_P,)
                if not np.isfinite(pl).all() or not np.isfinite(gl).all():
                    nan_inf += 1
                src_slots += int(out["mask_src"].sum())
                tgt_slots += int(out["mask_tgt"].sum())
                n_feat = pl.shape[1]
                n_glob = gl.shape[0]
                # bit-exact fast==slow threat check (only seat0 to bound cost)
                if seat == 0:
                    total_fleets_checked += _bitexact_threat_check(obs, me)

    print("=" * 64)
    print(f"SMOKE: files={len(files)} examples={total_examples}")
    print(f"  planet tensor shape : [MAX_P={MAX_P}, N_PLANET_FEATS={n_feat}]")
    print(f"  global vector shape : [N_GLOBAL_FEATS={n_glob}]")
    print(f"  masks               : alive/src/tgt each [MAX_P={MAX_P}]")
    print(f"  src slots (sum)      : {src_slots}   tgt slots (sum): {tgt_slots}")
    print(f"  NaN/inf examples     : {nan_inf}  (MUST be 0)")
    print(f"  fleets bit-exact     : {total_fleets_checked} fast==slow PASS")
    print(f"  feature names planet : {len(PLANET_FEATURE_NAMES)}  "
          f"global: {len(GLOBAL_FEATURE_NAMES)}")
    ok = (nan_inf == 0 and n_feat == N_PLANET_FEATS and n_glob == N_GLOBAL_FEATS)
    print(f"  RESULT: {'PASS' if ok else 'FAIL'}")
    print("=" * 64)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="features.py smoke test")
    ap.add_argument("--intel", type=str,
                    default="/home/max/kaggle/orbit-wars/recon/intel/strong_1500")
    ap.add_argument("--n_files", type=int, default=6)
    ap.add_argument("--per_file", type=int, default=8)
    args = ap.parse_args()
    _smoke(args.intel, args.n_files, args.per_file)
