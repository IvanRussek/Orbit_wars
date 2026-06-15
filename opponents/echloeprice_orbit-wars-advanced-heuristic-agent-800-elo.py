"""
Orbit Wars: Advanced Heuristic Agent (800+ Elo)
Features: Exact physics intercept, FFA Diplomacy, Tactical Retreat, and Comet Kamikaze.
"""

import math
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet, Fleet, CENTER, ROTATION_RADIUS_LIMIT

SUN_RADIUS_SAFE = 11.0
SUN_RADIUS_SAFE_SQ = SUN_RADIUS_SAFE ** 2

# [Epic Fix] Exact official fleet speed formula to perfectly match game engine physics!
def get_fleet_speed(ships):
    if ships <= 0: return 0.0
    # Official formula: speed = 1.0 + (maxSpeed - 1.0) * (log(ships) / log(1000)) ^ 1.5
    speed = 1.0 + 5.0 * ((math.log(ships) / math.log(1000.0)) ** 1.5)
    return max(1.0, min(6.0, speed))

def angle_diff(a1, a2):
    diff = abs(a1 - a2)
    return min(diff, 2 * math.pi - diff)

def intersects_sun(start_pos, end_pos):
    x1, y1 = start_pos
    x2, y2 = end_pos
    cx = cy = CENTER
    dx12, dy12 = x2 - x1, y2 - y1
    dx1c, dy1c = cx - x1, cy - y1
    len_sq = dx12*dx12 + dy12*dy12

    if len_sq < 1e-9:
        return (dx1c*dx1c + dy1c*dy1c) <= SUN_RADIUS_SAFE_SQ

    t = (dx1c*dx12 + dy1c*dy12) / len_sq
    t_clamped = max(0.0, min(1.0, t))
    closest_x = x1 + t_clamped * dx12
    closest_y = y1 + t_clamped * dy12

    return ((cx - closest_x)**2 + (cy - closest_y)**2) <= SUN_RADIUS_SAFE_SQ

def is_path_safe(start_pos, end_pos, valid_planets=None, planet_ang_vels=None, sender_id=None, target_id=None):
    if intersects_sun(start_pos, end_pos):
        return False
        
    if valid_planets is None or planet_ang_vels is None:
        return True
        
    x1, y1 = start_pos
    x2, y2 = end_pos
    dx12, dy12 = x2 - x1, y2 - y1
    len_sq = dx12*dx12 + dy12*dy12
    
    if len_sq < 1e-9:
        return True
        
    for p_id, p in valid_planets.items():
        if p_id == target_id or p_id == sender_id:
            continue
            
        angular_vel = planet_ang_vels.get(p_id, 0.0)
        if abs(angular_vel) > 1e-5:
            continue 
            
        dx1c, dy1c = p.x - x1, p.y - y1
        t = (dx1c*dx12 + dy1c*dy12) / len_sq
        
        if 0.05 < t < 0.95:
            closest_x = x1 + t * dx12
            closest_y = y1 + t * dy12
            if ((p.x - closest_x)**2 + (p.y - closest_y)**2) <= (p.radius + 1.0)**2:
                return False
                
    return True

def predict_planet_pos(px, py, angular_vel, t):
    if angular_vel == 0.0:
        return (px, py)
    
    cx = cy = CENTER
    orbit_radius = math.hypot(px - cx, py - cy)
    current_angle = math.atan2(py - cy, px - cx)
    
    future_angle = current_angle + (angular_vel * t)
    fx = cx + orbit_radius * math.cos(future_angle)
    fy = cy + orbit_radius * math.sin(future_angle)
    return (fx, fy)

# =====================================================================
# [Advanced 4.0] T1-T3 Iterative Intercept Calculation (Max 16 ticks lookahead)
# =====================================================================
def calculate_intercept_advanced(src_pos, target_planet, target_angular_vel, ships_to_send):
    speed = get_fleet_speed(ships_to_send)
    if speed == 0: return None, None, None
    
    target_radius = getattr(target_planet, 'radius', 1.0)
    
    # Static planets: Aim directly, no 16-tick limit, long-distance travel allowed
    if target_angular_vel == 0.0:
        dist = math.hypot(target_planet.x - src_pos[0], target_planet.y - src_pos[1])
        angle = math.atan2(target_planet.y - src_pos[1], target_planet.x - src_pos[0])
        return angle, (target_planet.x, target_planet.y), int(math.ceil(dist / speed))
        
    # Orbiting planets: Rigorous T1 -> T2 -> T3 iterative validation
    # 1. Target's position in the next tick
    p1_x, p1_y = predict_planet_pos(target_planet.x, target_planet.y, target_angular_vel, 1)
    dist1 = math.hypot(p1_x - src_pos[0], p1_y - src_pos[1])
    T1 = int(math.ceil(dist1 / max(0.001, speed)))
    
    # 2. Target's position after T1 + 1 ticks
    p2_x, p2_y = predict_planet_pos(target_planet.x, target_planet.y, target_angular_vel, T1 + 1)
    dist2 = math.hypot(p2_x - src_pos[0], p2_y - src_pos[1])
    T2 = int(math.ceil(dist2 / max(0.001, speed)))
    
    # 3. Target's position after T2 ticks
    p3_x, p3_y = predict_planet_pos(target_planet.x, target_planet.y, target_angular_vel, T2)
    dist3 = math.hypot(p3_x - src_pos[0], p3_y - src_pos[1])
    T3 = int(math.ceil(dist3 / max(0.001, speed)))
    
    # Abandon intercept if it takes more than 16 ticks (too risky)
    if T3 > 16:
        return None, None, None
        
    # Calculate angle to the projected T3 coordinates
    angle = math.atan2(p3_y - src_pos[1], p3_x - src_pos[0])
    
    # Validate discrete hit within radius (check T3-1 and T3 to prevent frame tunneling)
    vx = math.cos(angle) * speed
    vy = math.sin(angle) * speed
    hit = False
    
    for t in [T3 - 1, T3]:
        if t <= 0: continue
        fx = src_pos[0] + vx * t
        fy = src_pos[1] + vy * t
        pt_x, pt_y = predict_planet_pos(target_planet.x, target_planet.y, target_angular_vel, t)
        
        if math.hypot(fx - pt_x, fy - pt_y) <= target_radius + 0.5:
            hit = True
            break
            
    if hit:
        return angle, (p3_x, p3_y), T3
    else:
        return None, None, None

def simulate_planet_future(planet, planet_angular_vel, incoming_fleets, max_ticks=250):
    events = []
    hit_events = []
    for f in incoming_fleets:
        f_x, f_y = getattr(f, 'x', 0.0), getattr(f, 'y', 0.0)
        f_ships = getattr(f, 'ships', 0)
        f_speed = get_fleet_speed(f_ships)
        if f_speed == 0: continue
        
        f_angle = getattr(f, 'angle', getattr(f, 'heading', 0.0))
        vx = math.cos(f_angle) * f_speed
        vy = math.sin(f_angle) * f_speed
        
        hit_t = None
        for t in range(1, max_ticks + 1):
            fx = f_x + vx * t
            fy = f_y + vy * t
            px, py = predict_planet_pos(planet.x, planet.y, planet_angular_vel, t)
            
            if math.hypot(fx - px, fy - py) <= planet.radius + 1e-4:
                hit_t = t
                break
                
        if hit_t is not None:
            hit_events.append({'t': hit_t, 'owner': getattr(f, 'owner', -1), 'ships': f_ships})
            
    hit_events.sort(key=lambda e: e['t'])
    
    current_owner = planet.owner
    current_ships = planet.ships
    production = planet.production
    last_t = 0
    
    for hit in hit_events:
        dt = hit['t'] - last_t
        if current_owner != -1:
            current_ships += dt * production
            
        if hit['owner'] == current_owner:
            current_ships += hit['ships']
        else:
            current_ships -= hit['ships']
            if current_ships < 0:
                current_owner = hit['owner']
                current_ships = abs(current_ships)
                events.append((hit['t'], current_owner, current_ships))
                
        last_t = hit['t']
        
    return events

def agent(obs, config=None):
    actions = []
    player_id = obs.get("player", 0)
    step = obs.get("step", 0)
    raw_planets = obs.get("planets", [])
    fleets = [Fleet(*f) for f in obs.get("fleets", [])]
    comet_ids = set(obs.get("comet_planet_ids", []))
    
    # [Crucial Fix] angular_velocity is a single global float, not a list!
    global_angular_velocity = float(obs.get("angular_velocity", 0.0))
    
    valid_planets = {} 
    planet_ang_vels = {}
    
    # [New Feature] Global strength tracking & 1v1 vs FFA detection
    active_players = set()
    player_ships_total = {}
    
    for p_data in raw_planets:
        p = Planet(*p_data)
        if p.id not in comet_ids:
            orbit_radius = math.hypot(p.x - CENTER, p.y - CENTER)
            # Official rule: orbital_radius + planet_radius < 50 means the planet orbits
            if orbit_radius + p.radius < 50.0:
                ang_vel = global_angular_velocity
            else:
                ang_vel = 0.0
                
            valid_planets[p.id] = p
            planet_ang_vels[p.id] = ang_vel
            
            if p.owner != -1:
                active_players.add(p.owner)
                player_ships_total[p.owner] = player_ships_total.get(p.owner, 0) + p.ships

    for f in fleets:
        if f.owner != -1:
            active_players.add(f.owner)
            player_ships_total[f.owner] = player_ships_total.get(f.owner, 0) + f.ships

    is_ffa = len(active_players) > 2
    strongest_enemy = None
    weakest_enemy = None
    
    if is_ffa:
        enemy_strengths = {k: v for k, v in player_ships_total.items() if k != player_id}
        if enemy_strengths:
            strongest_enemy = max(enemy_strengths, key=enemy_strengths.get)
            weakest_enemy = min(enemy_strengths, key=enemy_strengths.get)
            
    my_planets = [p for p in valid_planets.values() if p.owner == player_id]
    if not my_planets:
        pass # Allow comet evacuation to trigger below even if no regular planets remain

    # --- Turn 1-20: Rapid Expansion (Early Game) ---
    if step < 20 and my_planets:
        early_actions = []
        available_ships = {p.id: int(p.ships) for p in my_planets}
        neutral_planets = [p for p in valid_planets.values() if p.owner == -1]
        
        target_candidates = []
        for target in neutral_planets:
            my_min_dist = min([math.hypot(target.x - p.x, target.y - p.y) for p in my_planets], default=float('inf'))
            
            # [Precision] In FFA, avoid highly contested zones early on. In 1v1, aggressively contest.
            if is_ffa:
                enemies_in_30 = 0
                allies_in_30 = 0
                for p in valid_planets.values():
                    d = math.hypot(p.x - target.x, p.y - target.y)
                    if d <= 30.0:
                        if p.owner == player_id: allies_in_30 += p.ships
                        elif p.owner != -1: enemies_in_30 += p.ships
                for f in fleets:
                    d = math.hypot(f.x - target.x, f.y - target.y)
                    if d <= 30.0:
                        if f.owner == player_id: allies_in_30 += f.ships
                        elif f.owner != -1: enemies_in_30 += f.ships
                        
                if enemies_in_30 > allies_in_30:
                    continue
                
            target_ang_vel = planet_ang_vels[target.id]
            
            incoming_ally_ships = 0
            for f in fleets:
                if getattr(f, 'owner', -1) == player_id:
                    f_x, f_y = getattr(f, 'x', 0.0), getattr(f, 'y', 0.0)
                    f_ships = getattr(f, 'ships', 0)
                    f_speed = get_fleet_speed(f_ships)
                    if f_speed == 0: continue
                    vx = math.cos(getattr(f, 'angle', getattr(f, 'heading', 0.0))) * f_speed
                    vy = math.sin(getattr(f, 'angle', getattr(f, 'heading', 0.0))) * f_speed
                    for t in range(1, 200):
                        if math.hypot((f_x + vx*t) - predict_planet_pos(target.x, target.y, target_ang_vel, t)[0], 
                                      (f_y + vy*t) - predict_planet_pos(target.x, target.y, target_ang_vel, t)[1]) <= target.radius + 1e-4:
                            incoming_ally_ships += f_ships
                            break
            
            required_ships = int(math.ceil(target.ships)) + 1 - incoming_ally_ships
            if required_ships <= 0: continue 
            
            # [Core Limit] Minimum dispatch of 5 ships in early game
            required_ships = max(5, required_ships)
            cost_eff = (required_ships / max(1.0, float(target.radius))) * ((1.0 + my_min_dist / 40.0) ** 2)
            
            target_candidates.append({
                'target': target,
                'req_ships': required_ships,
                'cost_eff': cost_eff,
                'ang_vel': target_ang_vel
            })
            
        target_candidates.sort(key=lambda x: x['cost_eff'])
        
        for cand in target_candidates:
            req_ships = cand['req_ships']
            target = cand['target']
            ang_vel = cand['ang_vel']
            
            capable_planets = [p for p in my_planets if available_ships[p.id] >= req_ships]
            if not capable_planets: continue 
                
            best_p = min(capable_planets, key=lambda p: math.hypot(target.x - p.x, target.y - p.y))
            ans_angle, ans_pos, _ = calculate_intercept_advanced((best_p.x, best_p.y), target, ang_vel, req_ships)
            
            if ans_angle is not None and is_path_safe((best_p.x, best_p.y), ans_pos, valid_planets, planet_ang_vels, best_p.id, target.id):
                early_actions.append([best_p.id, ans_angle, req_ships])
                available_ships[best_p.id] -= req_ships
                
        return early_actions

    # ========================== Mid-Late Game God-View Simulation ==========================
    planet_future_events = {
        p.id: simulate_planet_future(p, planet_ang_vels[p.id], fleets) 
        for p in valid_planets.values()
    }

    frontline_allied_planets = []
    safe_allied_planets = set()

    for p in my_planets:
        is_frontline = False
        for other_p in valid_planets.values():
            if other_p.owner != player_id: 
                dist = math.hypot(p.x - other_p.x, p.y - other_p.y)
                # [Optimization] Frontline detection radius set to 40
                if dist <= 40.0:
                    is_frontline = True
                    break
        
        if is_frontline: frontline_allied_planets.append(p)
        else: safe_allied_planets.add(p.id)
        
    frontline_ids = {p.id for p in frontline_allied_planets}
    targeted_enemy_planets = set() 

    for my_p in my_planets:
        current_ships = int(my_p.ships)
        my_pos = (my_p.x, my_p.y)
        my_ang_vel = planet_ang_vels[my_p.id]
        
        # --- 0. Tactical Retreat Simulation (FFA Survival Core) ---
        is_doomed = False
        if is_ffa and current_ships > 0:
            future_events = planet_future_events[my_p.id]
            will_be_captured = any(ev[1] != player_id and ev[1] != -1 for ev in future_events)
            if will_be_captured:
                has_allied_reinforcement = False
                for f in fleets:
                    if getattr(f, 'owner', -1) == player_id and getattr(f, 'from_planet_id', -1) != my_p.id:
                        f_x, f_y = getattr(f, 'x', 0.0), getattr(f, 'y', 0.0)
                        f_ships = getattr(f, 'ships', 0)
                        f_speed = get_fleet_speed(f_ships)
                        if f_speed == 0: continue
                        vx = math.cos(getattr(f, 'angle', getattr(f, 'heading', 0.0))) * f_speed
                        vy = math.sin(getattr(f, 'angle', getattr(f, 'heading', 0.0))) * f_speed
                        for t in range(1, 200):
                            if math.hypot((f_x + vx*t) - predict_planet_pos(my_p.x, my_p.y, my_ang_vel, t)[0], 
                                          (f_y + vy*t) - predict_planet_pos(my_p.x, my_p.y, my_ang_vel, t)[1]) <= my_p.radius + 1e-4:
                                has_allied_reinforcement = True
                                break
                        if has_allied_reinforcement:
                            break
                            
                if not has_allied_reinforcement:
                    is_doomed = True
                    
        if is_doomed:
            # If doomed and without reinforcements, evacuate all garrison to nearest ally. Deny the enemy trade value!
            other_allies = [p for p in my_planets if p.id != my_p.id]
            if other_allies:
                best_retreat = min(other_allies, key=lambda p: math.hypot(p.x - my_p.x, p.y - my_p.y))
                retreat_angle, retreat_pos, _ = calculate_intercept_advanced(my_pos, best_retreat, planet_ang_vels[best_retreat.id], current_ships)
                if retreat_angle is not None and is_path_safe(my_pos, retreat_pos, valid_planets, planet_ang_vels, my_p.id, best_retreat.id):
                    actions.append([my_p.id, retreat_angle, current_ships])
            continue # Skip standard defense/offense logic if retreating
        
        # --- 1. Defense Simulation ---
        incoming_enemy_ships = 0
        min_arrival_time = float('inf')
        
        for f in fleets:
            f_owner = getattr(f, 'owner', -1)
            if f_owner == player_id or f_owner == -1: continue
            
            f_x, f_y = getattr(f, 'x', 0.0), getattr(f, 'y', 0.0)
            f_ships = getattr(f, 'ships', 0)
            f_speed = get_fleet_speed(f_ships)
            if f_speed == 0: continue
            
            vx = math.cos(getattr(f, 'angle', getattr(f, 'heading', 0.0))) * f_speed
            vy = math.sin(getattr(f, 'angle', getattr(f, 'heading', 0.0))) * f_speed
            
            for t in range(1, 200):
                if math.hypot((f_x + vx*t) - predict_planet_pos(my_p.x, my_p.y, my_ang_vel, t)[0], 
                              (f_y + vy*t) - predict_planet_pos(my_p.x, my_p.y, my_ang_vel, t)[1]) <= my_p.radius + 1e-4:
                    incoming_enemy_ships += f_ships
                    if t < min_arrival_time: min_arrival_time = t
                    break
        
        required_reserve = 0
        if incoming_enemy_ships > 0:
            produced = min_arrival_time * my_p.production
            required_reserve = int(max(0, incoming_enemy_ships - produced + 5))
            
        # [Strategy] Border deterrence in FFA: keep 10-turns worth of production on frontlines
        if is_ffa and (my_p.id in frontline_ids):
            required_reserve = max(required_reserve, int(my_p.production * 10))
            
        if required_reserve >= current_ships:
            continue
            
        send_ships = int(current_ships - required_reserve)
        if send_ships < 10: 
            continue
        
        # --- 1.5 Logistics / Support Logic ---
        if my_p.id in safe_allied_planets and incoming_enemy_ships == 0:
            best_ally = None
            best_ally_score = float('-inf')
            best_ally_angle = None
            
            for ally_p in frontline_allied_planets:
                # [Precision] In FFA preserve strength (don't feed doomed frontlines).
                if is_ffa:
                    enemies_in_30 = 0
                    allies_in_30 = 0
                    for p in valid_planets.values():
                        d = math.hypot(p.x - ally_p.x, p.y - ally_p.y)
                        if d <= 30.0:
                            if p.owner == player_id: allies_in_30 += p.ships
                            elif p.owner != -1: enemies_in_30 += p.ships
                    for f in fleets:
                        d = math.hypot(f.x - ally_p.x, f.y - ally_p.y)
                        if d <= 30.0:
                            if f.owner == player_id: allies_in_30 += f.ships
                            elif f.owner != -1: enemies_in_30 += f.ships
                            
                    if enemies_in_30 > allies_in_30:
                        continue
                        
                ally_ang_vel = planet_ang_vels[ally_p.id]
                intercept_angle, intercept_pos, _ = calculate_intercept_advanced(my_pos, ally_p, ally_ang_vel, send_ships)
                
                if intercept_angle is None or not is_path_safe(my_pos, intercept_pos, valid_planets, planet_ang_vels, my_p.id, ally_p.id):
                    continue
                    
                dist = math.hypot(ally_p.x - my_pos[0], ally_p.y - my_pos[1])
                score = -dist 
                    
                if score > best_ally_score:
                    best_ally_score = score
                    best_ally = ally_p
                    best_ally_angle = intercept_angle
                    
            if best_ally is not None:
                actions.append([my_p.id, best_ally_angle, send_ships])
                continue 

        # --- 2. Offensive Scoring ---
        best_target = None
        best_angle = None
        best_dispatch = None
        best_score = float('-inf')
        best_target_shortage = 0  
        
        for other_p in valid_planets.values():
            if other_p.id == my_p.id: continue
            if other_p.id in targeted_enemy_planets: continue
            
            other_ang_vel = planet_ang_vels[other_p.id]
            dispatch_margin = 1 if other_p.owner == -1 else 3
            prelim_dispatch = max(10, int(other_p.ships + dispatch_margin))
            
            intercept_angle, intercept_pos, t_arrive = calculate_intercept_advanced(my_pos, other_p, other_ang_vel, prelim_dispatch)
            if intercept_angle is None or not is_path_safe(my_pos, intercept_pos, valid_planets, planet_ang_vels, my_p.id, other_p.id):
                continue
                
            future_events = planet_future_events[other_p.id]
            target_owner_at_arrival = other_p.owner
            target_ships_at_arrival = other_p.ships
            
            if not future_events:
                 if other_p.owner != -1: target_ships_at_arrival += t_arrive * other_p.production
            else:
                 last_event_before_arrival = None
                 for event in future_events:
                     if event[0] <= t_arrive: last_event_before_arrival = event
                 if last_event_before_arrival:
                     target_owner_at_arrival = last_event_before_arrival[1]
                     time_since_event = t_arrive - last_event_before_arrival[0]
                     target_ships_at_arrival = last_event_before_arrival[2]
                     if target_owner_at_arrival != -1:
                         target_ships_at_arrival += time_since_event * other_p.production
                 else:
                     if other_p.owner != -1: target_ships_at_arrival += t_arrive * other_p.production
            
            if target_owner_at_arrival == player_id: continue
            
            target_dispatch = max(10, int(math.ceil(target_ships_at_arrival)) + dispatch_margin)
            
            if target_dispatch != prelim_dispatch:
                alt_angle, alt_pos, alt_t = calculate_intercept_advanced(my_pos, other_p, other_ang_vel, target_dispatch)
                if alt_angle is None or not is_path_safe(my_pos, alt_pos, valid_planets, planet_ang_vels, my_p.id, other_p.id):
                    continue
                intercept_angle = alt_angle
                t_arrive = alt_t
            
            # [Precision] Danger zone avoidance in FFA
            if is_ffa:
                enemies_in_30 = 0
                allies_in_30 = 0
                unique_enemies_in_25 = set()
                
                for p in valid_planets.values():
                    d = math.hypot(p.x - other_p.x, p.y - other_p.y)
                    if d <= 30.0:
                        if p.owner == player_id: allies_in_30 += p.ships
                        elif p.owner != -1: enemies_in_30 += p.ships
                    if d <= 25.0 and p.owner != player_id and p.owner != -1:
                        unique_enemies_in_25.add(p.owner)
                        
                for f in fleets:
                    d = math.hypot(f.x - other_p.x, f.y - other_p.y)
                    if d <= 30.0:
                        if f.owner == player_id: allies_in_30 += f.ships
                        elif f.owner != -1: enemies_in_30 += f.ships
                    if d <= 25.0 and f.owner != player_id and f.owner != -1:
                        unique_enemies_in_25.add(f.owner)
                        
                if target_owner_at_arrival == -1 and enemies_in_30 > allies_in_30:
                    continue

            if other_ang_vel != 0.0:
                dist = get_fleet_speed(target_dispatch) * t_arrive
            else:
                dist = math.hypot(other_p.x - my_pos[0], other_p.y - my_pos[1])
            
            time_penalty = 0.0
            ship_shortage = target_dispatch - send_ships
            if ship_shortage > 0:
                wait_turns = ship_shortage / max(1.0, my_p.production)
                if wait_turns > 3.0: continue 
                time_penalty = wait_turns * 15.0 
            
            base_score = other_p.radius * 100.0 
            priority_bonus = 0
            
            # [Strategy] Linear radius scoring
            if other_p.owner == player_id and target_owner_at_arrival != player_id:
                priority_bonus += base_score * other_p.radius 
            else:
                snipe_threshold = 8.0 * other_p.radius
                if target_ships_at_arrival < snipe_threshold:
                    bonus_ratio = 1.0 - (target_ships_at_arrival / snipe_threshold)
                    distance_ratio = max(0.0, 1.0 - (dist / 100.0))
                    priority_bonus += base_score * 2.0 * bonus_ratio * distance_ratio
                    
            # [Strategy] FFA Diplomacy (Fear the strongest, bully the weakest, avoid heavily contested 25-radius zones)
            if is_ffa:
                if target_owner_at_arrival == strongest_enemy:
                    priority_bonus -= base_score * 1.5 
                elif target_owner_at_arrival == weakest_enemy and target_owner_at_arrival != -1:
                    priority_bonus += base_score * 1.5 
                    
                if len(unique_enemies_in_25) >= 2:
                    priority_bonus -= base_score * 2.0 
                
            dist_penalty = dist * 2.0 
            
            # Strict separation: Treat neutral equally in FFA, but penalize neutral targets in 1v1 to force aggression
            if is_ffa and target_owner_at_arrival == -1:
                defense_penalty = target_ships_at_arrival * 1.0
            else:
                defense_penalty = target_ships_at_arrival * (1.5 if target_owner_at_arrival == -1 else 1.0)
                
            score = base_score + priority_bonus - dist_penalty - defense_penalty - time_penalty
            
            if score > best_score:
                best_score = score
                best_target = other_p
                best_angle = intercept_angle
                best_dispatch = target_dispatch
                best_target_shortage = ship_shortage
        
        # --- 3. Action Execution ---
        if best_target is not None and best_angle is not None:
            if best_target_shortage > 0:
                continue 
            else:
                final_dispatch = int(min(current_ships, best_dispatch)) 
                actions.append([my_p.id, best_angle, final_dispatch])
                targeted_enemy_planets.add(best_target.id) 

    # --- 4. Comet Emergency Evacuation / Kamikaze Protocol ---
    # If we accidentally capture a comet, evacuate immediately before it leaves the map.
    my_comets = [Planet(*p) for p in raw_planets if p[0] in comet_ids and p[1] == player_id]
    for comet in my_comets:
        comet_ships = int(comet.ships)
        if comet_ships <= 0: continue
            
        action_found = False
        comet_pos = (comet.x, comet.y)
        
        # Option 1: Evacuate to standard allied planets (closest first)
        allies_sorted = sorted(my_planets, key=lambda p: math.hypot(p.x - comet.x, p.y - comet.y))
        for ally in allies_sorted:
            ally_ang_vel = planet_ang_vels[ally.id]
            intercept_angle, intercept_pos, _ = calculate_intercept_advanced(comet_pos, ally, ally_ang_vel, comet_ships)
            
            if intercept_angle is not None and is_path_safe(comet_pos, intercept_pos, valid_planets, planet_ang_vels, comet.id, ally.id):
                actions.append([comet.id, intercept_angle, comet_ships])
                action_found = True
                break
                
        # Option 2: Kamikaze Protocol. If no safe route home, crash into closest ENEMY planet (never neutral)!
        if not action_found:
            enemies_only = [p for p in valid_planets.values() if p.owner != player_id and p.owner != -1]
            enemies_sorted = sorted(enemies_only, key=lambda p: math.hypot(p.x - comet.x, p.y - comet.y))
            for target in enemies_sorted:
                target_ang_vel = planet_ang_vels[target.id]
                intercept_angle, intercept_pos, _ = calculate_intercept_advanced(comet_pos, target, target_ang_vel, comet_ships)
                
                if intercept_angle is not None and is_path_safe(comet_pos, intercept_pos, valid_planets, planet_ang_vels, comet.id, target.id):
                    actions.append([comet.id, intercept_angle, comet_ships])
                    break
                
    return actions