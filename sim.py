"""
Standalone, faithful Orbit Wars step() for rollout/search.

Replicates kaggle_environments orbit_wars.interpreter mechanics exactly EXCEPT
comet *spawning* (the schedule is seed-hidden and unpredictable to an agent;
existing comets are still advanced/expired correctly). For short rollouts this
is the right model: we can't predict comet spawns anyway.

State is a plain dict (deep-copyable):
  {planets, fleets, initial_planets, comets, comet_planet_ids,
   angular_velocity, next_fleet_id, step}
planets/fleets are lists of mutable lists matching the obs schema.

Validated bit-for-bit against the env interpreter (see validate_sim.py): with
comet spawns disabled in both, states match every tick.
"""
import math

BOARD_SIZE = 100.0
CENTER = 50.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0


def _distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _point_to_segment_distance(p, v, w):
    l2 = (v[0] - w[0]) ** 2 + (v[1] - w[1]) ** 2
    if l2 == 0.0:
        return _distance(p, v)
    t = max(0, min(1, ((p[0]-v[0])*(w[0]-v[0]) + (p[1]-v[1])*(w[1]-v[1])) / l2))
    proj = (v[0] + t*(w[0]-v[0]), v[1] + t*(w[1]-v[1]))
    return _distance(p, proj)


def _swept_pair_hit(A, B, P0, P1, r):
    d0x, d0y = A[0]-P0[0], A[1]-P0[1]
    dvx = (B[0]-A[0]) - (P1[0]-P0[0])
    dvy = (B[1]-A[1]) - (P1[1]-P0[1])
    a = dvx*dvx + dvy*dvy
    b = 2.0 * (d0x*dvx + d0y*dvy)
    c = d0x*d0x + d0y*d0y - r*r
    if a < 1e-12:
        return c <= 0.0
    disc = b*b - 4.0*a*c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2.0*a)
    t2 = (-b + sq) / (2.0*a)
    return t2 >= 0.0 and t1 <= 1.0


def step(state, actions, num_agents, ship_speed=6.0, spawn_comets=False):
    """Advance one tick in place. `actions` is a list (len num_agents) of move
    lists [[from_id, angle, ships], ...]. Returns state. Mirrors interpreter
    ordering: expire comets -> (spawn skipped) -> launch -> production ->
    movement(swept collision) -> rotation/comet advance -> combat."""
    planets = state["planets"]
    fleets = state["fleets"]
    cur_step = state["step"]

    # 0a. Expire comets that ran off their path (before launch)
    comets = state["comets"]
    if comets:
        expired = []
        for group in comets:
            idx = group["path_index"]
            for i, pid in enumerate(group["planet_ids"]):
                if idx >= len(group["paths"][i]):
                    expired.append(pid)
        if expired:
            es = set(expired)
            state["planets"] = planets = [p for p in planets if p[0] not in es]
            state["initial_planets"] = [p for p in state["initial_planets"] if p[0] not in es]
            state["comet_planet_ids"] = [c for c in state["comet_planet_ids"] if c not in es]
            for group in comets:
                group["planet_ids"] = [c for c in group["planet_ids"] if c not in es]
            state["comets"] = comets = [g for g in comets if g["planet_ids"]]

    # 0b. (comet spawning intentionally skipped for rollout)

    # 1. Fleet launch
    pid_to_planet = {p[0]: p for p in planets}
    nfid = state["next_fleet_id"]
    for pl in range(num_agents):
        act = actions[pl] if pl < len(actions) else None
        if not act or not isinstance(act, list):
            continue
        for move in act:
            if len(move) != 3:
                continue
            from_id, angle, ships = move
            ships = int(ships)
            fp = pid_to_planet.get(from_id)
            if fp is not None and fp[1] == pl and fp[5] >= ships and ships > 0:
                fp[5] -= ships
                sx = fp[2] + math.cos(angle) * (fp[4] + 0.1)
                sy = fp[3] + math.sin(angle) * (fp[4] + 0.1)
                fleets.append([nfid, pl, sx, sy, angle, from_id, ships])
                nfid += 1
    state["next_fleet_id"] = nfid

    # 2. Production
    for p in planets:
        if p[1] != -1:
            p[5] += p[6]

    # 3. Planet end-of-tick positions (orbit) for swept collision
    av = state["angular_velocity"]
    comet_pids = set(state["comet_planet_ids"])
    init_by_id = {p[0]: p for p in state["initial_planets"]}
    planet_paths = {}
    for p in planets:
        if p[0] in comet_pids:
            continue
        old = (p[2], p[3])
        new = old
        ip = init_by_id.get(p[0])
        if ip is not None:
            dx, dy = ip[2]-CENTER, ip[3]-CENTER
            r = math.sqrt(dx*dx + dy*dy)
            if r + p[4] < ROTATION_RADIUS_LIMIT:
                ia = math.atan2(dy, dx)
                ca = ia + av*cur_step
                new = (CENTER + r*math.cos(ca), CENTER + r*math.sin(ca))
        planet_paths[p[0]] = (old, new, True)

    expired_comet_pids = []
    for group in comets:
        group["path_index"] += 1
        idx = group["path_index"]
        for i, pid in enumerate(group["planet_ids"]):
            pl = pid_to_planet.get(pid)
            if pl is None:
                continue
            pth = group["paths"][i]
            old = (pl[2], pl[3])
            if idx >= len(pth):
                expired_comet_pids.append(pid)
                planet_paths[pid] = (old, old, True)
            else:
                new = (pth[idx][0], pth[idx][1])
                planet_paths[pid] = (old, new, old[0] >= 0)

    # 4. Fleet movement + swept collision
    to_remove = []
    combat = {p[0]: [] for p in planets}
    for f in fleets:
        ang = f[4]; ships = f[6]
        sp = 1.0 + (ship_speed-1.0) * (math.log(ships)/math.log(1000))**1.5
        sp = min(sp, ship_speed)
        old = (f[2], f[3])
        f[2] += math.cos(ang)*sp
        f[3] += math.sin(ang)*sp
        new = (f[2], f[3])
        hit = False
        for p in planets:
            path = planet_paths.get(p[0])
            if path is None or not path[2]:
                continue
            if _swept_pair_hit(old, new, path[0], path[1], p[4]):
                combat[p[0]].append(f)
                to_remove.append(f)
                hit = True
                break
        if hit:
            continue
        if not (0 <= f[2] <= BOARD_SIZE and 0 <= f[3] <= BOARD_SIZE):
            to_remove.append(f)
            continue
        if _point_to_segment_distance((CENTER, CENTER), old, new) < SUN_RADIUS:
            to_remove.append(f)
            continue

    # 5. Apply planet movement
    for p in planets:
        path = planet_paths.get(p[0])
        if path is not None:
            p[2], p[3] = path[1]

    # remove expired comets
    if expired_comet_pids:
        es = set(expired_comet_pids)
        state["planets"] = planets = [p for p in planets if p[0] not in es]
        state["initial_planets"] = [p for p in state["initial_planets"] if p[0] not in es]
        state["comet_planet_ids"] = [c for c in state["comet_planet_ids"] if c not in es]
        for group in comets:
            group["planet_ids"] = [c for c in group["planet_ids"] if c not in es]
        state["comets"] = [g for g in comets if g["planet_ids"]]
        combat = {pid: v for pid, v in combat.items() if pid not in es}

    state["fleets"] = [f for f in fleets if f not in to_remove]

    # 6. Combat
    for pid, pflts in combat.items():
        planet = pid_to_planet.get(pid)
        if not planet or not pflts:
            continue
        ps = {}
        for f in pflts:
            ps[f[1]] = ps.get(f[1], 0) + f[6]
        if not ps:
            continue
        sp_sorted = sorted(ps.items(), key=lambda kv: kv[1], reverse=True)
        top_p, top_s = sp_sorted[0]
        if len(sp_sorted) > 1:
            second = sp_sorted[1][1]
            surv = top_s - second
            if top_s == second:
                surv = 0
            surv_owner = top_p if surv > 0 else -1
        else:
            surv_owner = top_p
            surv = top_s
        if surv > 0:
            if planet[1] == surv_owner:
                planet[5] += surv
            else:
                planet[5] -= surv
                if planet[5] < 0:
                    planet[1] = surv_owner
                    planet[5] = abs(planet[5])

    state["step"] = cur_step + 1
    return state


def score(state, num_agents):
    sc = [0]*num_agents
    for p in state["planets"]:
        if p[1] != -1:
            sc[p[1]] += p[5]
    for f in state["fleets"]:
        sc[f[1]] += f[6]
    return sc


def state_from_obs(obs):
    """Build a sim state from an agent observation (deep enough to roll out)."""
    import copy
    def g(k, d):
        return (obs.get(k, d) if isinstance(obs, dict) else getattr(obs, k, d))
    return {
        "planets": [list(p) for p in g("planets", [])],
        "fleets": [list(f) for f in g("fleets", [])],
        "initial_planets": [list(p) for p in g("initial_planets", [])],
        "comets": copy.deepcopy(g("comets", [])),
        "comet_planet_ids": list(g("comet_planet_ids", [])),
        "angular_velocity": g("angular_velocity", 0.0),
        "next_fleet_id": g("next_fleet_id", 0),
        "step": g("step", 0),
    }
