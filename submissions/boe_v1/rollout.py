"""
Rollout engine on top of the validated sim.step. Plays `horizon` ticks from a
state, asking each player's policy for moves each tick, and returns final scores
(and the score margin for a focus player).

A "policy" is policy(state, player, num_agents) -> moves list. Policies must be
stateless or self-contained (the rollout makes no guarantees about call order
across candidates). State passed to policy is the live sim dict; policies should
treat it read-only.
"""
import copy, math
import sim as S

CENTER = 50.0
ROTATION_RADIUS_LIMIT = 50.0
SUN_R = 10.0


def clone_state(state):
    return {
        "planets": [list(p) for p in state["planets"]],
        "fleets": [list(f) for f in state["fleets"]],
        "initial_planets": [list(p) for p in state["initial_planets"]],
        "comets": copy.deepcopy(state["comets"]),
        "comet_planet_ids": list(state["comet_planet_ids"]),
        "angular_velocity": state["angular_velocity"],
        "next_fleet_id": state["next_fleet_id"],
        "step": state["step"],
    }


def rollout(state, num_agents, policies, horizon, first_actions=None,
            ship_speed=6.0):
    """Roll out `horizon` ticks. `first_actions` (optional) overrides the move
    list for the first tick (list per player; None entries fall back to policy).
    Returns final score list."""
    st = clone_state(state)
    for h in range(horizon):
        if h == 0 and first_actions is not None:
            actions = []
            for pl in range(num_agents):
                fa = first_actions[pl] if pl < len(first_actions) else None
                actions.append(fa if fa is not None else policies[pl](st, pl, num_agents))
        else:
            actions = [policies[pl](st, pl, num_agents) for pl in range(num_agents)]
        S.step(st, actions, num_agents, ship_speed=ship_speed)
        # early terminate if <=1 player alive
        alive = set()
        for p in st["planets"]:
            if p[1] != -1:
                alive.add(p[1])
        for f in st["fleets"]:
            alive.add(f[1])
        if len(alive) <= 1:
            break
    return S.score(st, num_agents)


# ---------- a cheap, reactive greedy policy (stateless) ----------

def _orbital_r(p):
    return math.hypot(p[2]-CENTER, p[3]-CENTER)

def greedy_policy(state, player, num_agents, surplus_keep=5, min_send=8):
    """Each owned planet keeps a small garrison; sends surplus to the cheapest
    capturable non-owned planet (ships needed = garrison + prod*ETA + 1), with
    a sun-safe straight shot. Reactive enough to punish overextension."""
    planets = state["planets"]
    mine = [p for p in planets if p[1] == player]
    targets = [p for p in planets if p[1] != player]
    if not mine or not targets:
        return []
    moves = []
    for mp in mine:
        avail = mp[5] - surplus_keep
        if avail < min_send:
            continue
        best = None; best_cost = None
        mx, my = mp[2], mp[3]
        for t in targets:
            d = math.hypot(mx-t[2], my-t[3])
            sp = 6.0  # optimistic ETA bound
            eta = max(1, d/ sp)
            need = t[5] + (t[6] if t[1] != -1 else 0)*eta + 1
            if need <= avail and (best_cost is None or need < best_cost):
                # sun-safety: skip if straight path crosses sun
                ang = math.atan2(t[3]-my, t[2]-mx)
                # crude midpoint sun check
                steps = int(d//4)+1
                safe = True
                for k in range(1, steps+1):
                    fx = mx + math.cos(ang)*d*k/steps
                    fy = my + math.sin(ang)*d*k/steps
                    if math.hypot(fx-CENTER, fy-CENTER) < SUN_R + 1.5:
                        safe = False; break
                if safe:
                    best = (t, ang, int(need)); best_cost = need
        if best is not None:
            moves.append([mp[0], best[1], best[2]])
    return moves


def hold_policy(state, player, num_agents):
    return []
