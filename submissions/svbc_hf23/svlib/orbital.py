"""
Orbital-mechanics toolkit for Orbit Wars.

The competition action is [from_planet, ANGLE, ships] — a continuous launch
angle — but the meaningful decision is "hit planet T from planet S with N
ships". Fleet speed scales with ship count and orbital targets move, so the
angle that connects S->T is an interception solve. This module collapses
  (src, angle, size)  ->  (src, target, size)
so downstream logic "never misses".

All functions read straight from the live obs (current x,y + angular_velocity
+ step), so no hidden state is needed.
"""
import math

CENTER = 50.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_SPEED_DEFAULT = 6.0


def fleet_speed(ships, max_speed=MAX_SPEED_DEFAULT):
    """Engine: speed = 1 + (max-1)*(ln(ships)/ln(1000))^1.5, capped at max."""
    if ships <= 1:
        return 1.0
    return min(1.0 + (max_speed - 1.0) * (math.log(ships) / math.log(1000)) ** 1.5, max_speed)


def orbital_radius(x, y):
    return math.hypot(x - CENTER, y - CENTER)


def is_orbital(x, y, radius):
    """A planet rotates iff orbital_radius + body_radius < ROTATION_RADIUS_LIMIT."""
    return orbital_radius(x, y) + radius < ROTATION_RADIUS_LIMIT


def planet_pos_at(x, y, radius, av, dt):
    """Position of a planet dt ticks in the future (current pos + rotation)."""
    if not is_orbital(x, y, radius):
        return (x, y)
    r = orbital_radius(x, y)
    ang = math.atan2(y - CENTER, x - CENTER) + av * dt
    return (CENTER + r * math.cos(ang), CENTER + r * math.sin(ang))


def crosses_sun(sx, sy, ex, ey):
    """True iff the straight segment S->E passes within SUN_RADIUS of center."""
    vx, vy = ex - sx, ey - sy
    l2 = vx * vx + vy * vy
    if l2 == 0:
        return math.hypot(sx - CENTER, sy - CENTER) < SUN_RADIUS
    t = max(0.0, min(1.0, ((CENTER - sx) * vx + (CENTER - sy) * vy) / l2))
    px, py = sx + t * vx, sy + t * vy
    return math.hypot(px - CENTER, py - CENTER) < SUN_RADIUS


def solve_intercept(sx, sy, tgt, ships, av, max_speed=MAX_SPEED_DEFAULT,
                    max_eta=300, check_sun=True):
    """Find (angle, eta_ticks, aim_x, aim_y) so a fleet of `ships` launched from
    (sx,sy) intersects target planet `tgt` = [id,owner,x,y,r,ships,prod].
    Returns None if unreachable (or path crosses the sun)."""
    tx, ty, trad = tgt[2], tgt[3], tgt[4]
    v = fleet_speed(ships, max_speed)
    if not is_orbital(tx, ty, trad):
        d = math.hypot(tx - sx, ty - sy)
        eta = d / v
        aimx, aimy = tx, ty
    else:
        # Fixed-point: eta = dist(S, T(eta)) / v. Target rotation is slow
        # relative to fleet speed, so this contracts quickly for reachable
        # targets. Damp to stabilise far/opposite-side targets.
        eta = math.hypot(tx - sx, ty - sy) / v
        ok = False
        for _ in range(60):
            px, py = planet_pos_at(tx, ty, trad, av, eta)
            new_eta = math.hypot(px - sx, py - sy) / v
            if abs(new_eta - eta) < 1e-2:
                eta = new_eta
                ok = True
                break
            eta = 0.5 * eta + 0.5 * new_eta  # damped update
        if not ok:
            return None
        aimx, aimy = planet_pos_at(tx, ty, trad, av, eta)
        if eta > max_eta:
            return None
    if check_sun and crosses_sun(sx, sy, aimx, aimy):
        return None
    angle = math.atan2(aimy - sy, aimx - sx)
    return angle, eta, aimx, aimy


def _swept_hit(A, B, P0, P1, r):
    """Mirror of engine swept_pair_hit: fleet A->B vs planet P0->P1 within r."""
    d0x, d0y = A[0] - P0[0], A[1] - P0[1]
    dvx = (B[0] - A[0]) - (P1[0] - P0[0])
    dvy = (B[1] - A[1]) - (P1[1] - P0[1])
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    if a < 1e-12:
        return c <= 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    return t2 >= 0.0 and t1 <= 1.0


def first_collision(src, angle, ships, planets, av, max_speed=MAX_SPEED_DEFAULT,
                    max_t=300):
    """Discretely simulate a fleet launched from planet `src` at `angle` and
    report what it hits FIRST, exactly per the engine's per-tick rules
    (continuous swept collision vs every planet, then sun, then bounds).
    Returns (kind, planet_id, tick): kind in {'planet','sun','oob','none'}."""
    v = fleet_speed(ships, max_speed)
    dx, dy = math.cos(angle), math.sin(angle)
    fx = src[2] + dx * (src[4] + 0.1)
    fy = src[3] + dy * (src[4] + 0.1)
    # cache each planet's rotation params
    pp = []
    for p in planets:
        r0 = orbital_radius(p[2], p[3])
        rot = (r0 + p[4] < ROTATION_RADIUS_LIMIT)
        ang0 = math.atan2(p[3] - CENTER, p[2] - CENTER) if rot else 0.0
        pp.append((p[0], p[4], r0, rot, ang0, p[2], p[3]))
    for t in range(1, max_t + 1):
        ox, oy = fx, fy
        fx += dx * v
        fy += dy * v
        # planets: pos at tick (t-1) -> t
        for pid, prad, r0, rot, ang0, px0, py0 in pp:
            if rot:
                a_old = ang0 + av * (t - 1)
                a_new = ang0 + av * t
                P0 = (CENTER + r0 * math.cos(a_old), CENTER + r0 * math.sin(a_old))
                P1 = (CENTER + r0 * math.cos(a_new), CENTER + r0 * math.sin(a_new))
            else:
                P0 = P1 = (px0, py0)
            if _swept_hit((ox, oy), (fx, fy), P0, P1, prad):
                return ("planet", pid, t)
        # sun
        if point_to_seg((CENTER, CENTER), (ox, oy), (fx, fy)) < SUN_RADIUS:
            return ("sun", -1, t)
        # bounds
        if not (0 <= fx <= 100.0 and 0 <= fy <= 100.0):
            return ("oob", -1, t)
    return ("none", -1, max_t)


def point_to_seg(p, v, w):
    l2 = (v[0] - w[0]) ** 2 + (v[1] - w[1]) ** 2
    if l2 == 0.0:
        return math.hypot(p[0] - v[0], p[1] - v[1])
    t = max(0.0, min(1.0, ((p[0]-v[0])*(w[0]-v[0]) + (p[1]-v[1])*(w[1]-v[1])) / l2))
    return math.hypot(p[0] - (v[0]+t*(w[0]-v[0])), p[1] - (v[1]+t*(w[1]-v[1])))


def garrison_at(tgt, eta, my_player):
    """Defending ships a fleet must beat on arrival. Enemy/neutral planets grow
    by production each tick (neutral prod still accrues? no — only owned grow).
    Owner -1 = neutral (no growth); owned-by-enemy grows by prod*eta."""
    owner, ships, prod = tgt[1], tgt[5], tgt[6]
    if owner == my_player:
        return -(ships + prod * eta)  # negative => reinforcing, not contested
    if owner == -1:
        return ships  # neutral garrison does not grow
    return ships + prod * eta  # enemy garrison grows


def ships_needed(tgt, eta, my_player, margin=1):
    """Min ships to capture tgt at arrival (must exceed future garrison)."""
    g = garrison_at(tgt, eta, my_player)
    if g < 0:
        return 1
    return int(math.ceil(g)) + margin


def robust_aim(src, tgt, ships, planets, av, max_speed=MAX_SPEED_DEFAULT):
    """Lossless-ish aimer: geometric intercept angle, VERIFIED via first_collision (exact swept),
    with a local angular search to fix the sun/oob fidelity mismatch. Returns a confirmed-hitting
    angle or None (only genuinely-occluded/unreachable targets fail)."""
    sol = solve_intercept(src[2], src[3], tgt, ships, av, max_speed=max_speed, check_sun=False)
    if sol is None:
        return None
    ang0 = sol[0]
    k, hit, _ = first_collision(src, ang0, ships, planets, av, max_speed=max_speed)
    if k == "planet" and hit == tgt[0]:
        return ang0
    for d in (0.008, -0.008, 0.016, -0.016, 0.03, -0.03, 0.05, -0.05, 0.08, -0.08, 0.12, -0.12, 0.18, -0.18):
        k, hit, _ = first_collision(src, ang0 + d, ships, planets, av, max_speed=max_speed)
        if k == "planet" and hit == tgt[0]:
            return ang0 + d
    return None
