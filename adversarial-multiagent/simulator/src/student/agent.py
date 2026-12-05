# Your agent goes here. The Agent1 class must hold your final submission.

import math
import time
from itertools import permutations

from pyrusgeom.geom_2d import Sector2D, Vector2D
from src.student.interface import StarterAgent, Action, Tools, note


# milestone 1: state and kinematics
TABLE_LEN = 130
NEVER = 1000


def _norm(a):
    return (a + 180.0) % 360.0 - 180.0


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _sig(z):
    if z < -40.0:
        return 0.0
    if z > 40.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


class _P:
    __slots__ = ("unum", "x", "y", "vx", "vy", "body", "stamina", "effort",
                 "goalie", "me")

    def __init__(self, p, me=False, goalie=False, stamina=8000.0, effort=1.0):
        pos, vel = p.position, p.velocity
        self.unum = p.uniform_number
        self.x, self.y = pos.x(), pos.y()
        self.vx, self.vy = vel.x(), vel.y()
        self.body = float(p.body_direction)
        self.stamina = stamina
        self.effort = effort
        self.goalie = goalie
        self.me = me


class _S:
    __slots__ = ("me", "mates", "goalie", "opps", "ofield", "bx", "by",
                 "bvx", "bvy", "offside", "kick_rate", "stamina",
                 "mate_kick", "opp_kick", "cheap")


def _mk(unum, x, y, vx, vy, body, goalie, me, effort=1.0):
    p = _P.__new__(_P)
    p.unum, p.x, p.y, p.vx, p.vy, p.body = unum, x, y, vx, vy, body
    p.stamina, p.effort, p.goalie, p.me = 8000.0, effort, goalie, me
    return p


def _at(p, x, y):
    return _mk(p.unum, x, y, 0.0, 0.0, p.body, p.goalie, p.me, p.effort)


class _A:
    __slots__ = ("kind", "p", "tx", "ty", "n", "mode", "sx", "sy", "lx", "ly",
                 "unum", "T", "rr", "oreach", "flag", "sub", "e_end",
                 "u0", "vs", "vt", "u", "vs1", "u1")

    def __init__(self, kind, tx, ty):
        self.kind, self.tx, self.ty = kind, tx, ty
        self.p, self.n, self.mode = 0.0, 1, None
        self.sx, self.sy, self.lx, self.ly = tx, ty, tx, ty
        self.unum, self.T, self.rr, self.oreach = 0, 1, 1, None
        self.flag, self.sub, self.e_end = None, None, 1.5
        self.u0 = self.vs = self.vt = self.u = 0.0
        self.vs1 = self.u1 = 0.0


class _W:
    __slots__ = ("bx", "by", "holder", "mates", "goalie", "opps")


# value functions for a state
class FootballHeuristics:
    POSS_OURS = (-0.37, 0.82, 0.71, -0.40)
    POSS_THEM = (0.29, 0.04, 0.35, -0.31)

    def __init__(self, half_length=52.5, half_width=34.0, goal_width=14.02, stamina_max=8000.0):
        self.HL = half_length
        self.HW = half_width
        self.GW = goal_width / 2.0
        self.our_goal_x = -half_length
        self.their_goal_x = half_length
        self.stamina_max = stamina_max

    def _stamina_factor(self, player):
        stamina = getattr(player, "stamina", self.stamina_max)
        return 0.5 + 0.5 * max(0.0, min(1.0, stamina / self.stamina_max))


    # expected threat of a ball position
    def expected_threat(self, x, y):
        prog = (x + self.HL) / (2.0 * self.HL)
        dx = max(0.5, self.their_goal_x - x)

        top_ang = math.atan2(self.GW - y, dx)
        bot_ang = math.atan2(-self.GW - y, dx)
        mouth_angle = abs(top_ang - bot_ang)

        dist_goal = math.hypot(dx, y)
        shot_danger = (mouth_angle / math.pi) * math.exp(-dist_goal / 16.0)
        centrality = 1.0 - (abs(y) / self.HW) ** 2

        return 0.25 * (prog ** 2) + 0.65 * shot_danger + 0.10 * max(0.0, centrality)

    def wide_penalty(self, x, y):
        return (abs(y) / self.HW) ** 2 * max(0.0, min(1.0, (x + 10.0) / self.HL))

    def possession_value(self, x, y, coef):
        a, b, c, d = coef
        prog = (x + self.HL) / (2.0 * self.HL)
        return a + b * self.expected_threat(x, y) + c * prog + d * self.wide_penalty(x, y)

    # how many good passing options the carrier has
    def passing_options_value(self, carrier, teammates, opponents, offside_line_x):
        bx, by = carrier.x, carrier.y
        valid_options = []

        for m in teammates:
            if m.unum == carrier.unum or getattr(m, "goalie", False):
                continue

            if m.x > offside_line_x and m.x > 0.0 and m.x > bx:
                continue

            dx, dy = m.x - bx, m.y - by
            d2 = dx * dx + dy * dy
            if d2 < 6.25 or d2 > 1600.0:
                continue

            dist = math.sqrt(d2)
            ux, uy = dx / dist, dy / dist

            lane_clear = True
            for o in opponents:
                ox, oy = o.x - bx, o.y - by
                proj = ox * ux + oy * uy
                if 0.5 < proj < dist - 0.5:
                    perp = abs(ox * uy - oy * ux)
                    opp_reach = 1.1 * self._stamina_factor(o)
                    if perp < opp_reach:
                        lane_clear = False
                        break

            if lane_clear:
                delta_x = m.x - bx
                dest_xt = self.expected_threat(m.x, m.y)
                pass_utility = dest_xt + (0.35 * (delta_x / self.HL))
                valid_options.append(pass_utility)

        if not valid_options:
            return -0.15

        return 0.15 * max(valid_options)

    # keep one man behind the ball, reward crashing the box on shots 
    def rest_defense_and_rebound(self, carrier, teammates, is_shooting=False):
        score = 0.0
        bx = carrier.x
        outfield_mates = [m for m in teammates if not getattr(m, "goalie", False) and m.unum != carrier.unum]

        if not outfield_mates:
            return 0.0

        deepest_x = min(m.x for m in outfield_mates)
        if bx > -20.0 and deepest_x > (bx - 4.0):
            score -= 0.35

        if is_shooting:
            for m in outfield_mates:
                dist_box = math.hypot(self.their_goal_x - m.x, m.y)
                if dist_box < 14.0:
                    score += 0.10 * self._stamina_factor(m)

        return score


    # how many of our goal the defenders block
    def blocked_goal_fraction(self, bx, by, defenders):
        gx = self.our_goal_x
        top_ang = math.atan2(self.GW - by, gx - bx)
        bot_ang = math.atan2(-self.GW - by, gx - bx)

        total_span = (top_ang - bot_ang + math.pi) % (2.0 * math.pi) - math.pi
        if abs(total_span) < 1e-4:
            return 1.0

        n_rays = 7
        blocked_rays = 0

        for i in range(n_rays):
            ray_ang = bot_ang + (i / (n_rays - 1)) * total_span
            cos_r, sin_r = math.cos(ray_ang), math.sin(ray_ang)

            ray_blocked = False
            for d in defenders:
                dx, dy = d.x - bx, d.y - by
                t = dx * cos_r + dy * sin_r
                if t > 0.4:
                    perp = abs(dx * sin_r - dy * cos_r)
                    block_radius = (1.8 if getattr(d, "goalie", False) else 1.1) * self._stamina_factor(d)
                    if perp <= block_radius:
                        ray_blocked = True
                        break

            if ray_blocked:
                blocked_rays += 1

        return blocked_rays / float(n_rays)

    def marking_spot(self, receiver, ball_pos):
        rx, ry = receiver.x, receiver.y
        bx, by = ball_pos[0], ball_pos[1]

        dist_goal = math.hypot(self.our_goal_x - rx, ry)
        dist_ball = math.hypot(bx - rx, by - ry)

        ugx = (self.our_goal_x - rx) / max(1e-4, dist_goal)
        ugy = (-ry) / max(1e-4, dist_goal)

        ubx = (bx - rx) / max(1e-4, dist_ball)
        uby = (by - ry) / max(1e-4, dist_ball)

        alpha = max(0.0, min(1.0, 1.0 - (dist_goal - 14.0) / 16.0))

        vx = alpha * ugx + (1.0 - alpha) * ubx
        vy = alpha * ugy + (1.0 - alpha) * uby
        v_norm = math.hypot(vx, vy) or 1.0
        vx, vy = vx / v_norm, vy / v_norm

        return rx + vx * 1.8, ry + vy * 1.8

    def eval_receiver_coverage(self, receiver, ball_pos, defenders):
        rx, ry = receiver.x, receiver.y
        dist_goal = math.hypot(self.our_goal_x - rx, ry)
        target_x, target_y = self.marking_spot(receiver, ball_pos)

        best_def_dist = min(
            (math.hypot(d.x - target_x, d.y - target_y) for d in defenders if not getattr(d, "goalie", False)),
            default=30.0
        )

        coverage = math.exp(-best_def_dist / 2.5)
        receiver_shot_threat = math.exp(-dist_goal / 16.0)

        return receiver_shot_threat * (1.0 - 0.85 * coverage)

    def rank_defensive_position(self, cand_x, cand_y, bx, by):
        gx, gy = self.our_goal_x, 0.0
        dx, dy = gx - bx, gy - by
        L = math.hypot(dx, dy) or 1.0
        ux, uy = dx / L, dy / L

        cx, cy = cand_x - bx, cand_y - by
        proj = cx * ux + cy * uy
        perp = abs(cx * uy - cy * ux)

        if proj <= 0.0:
            return -1.0 - abs(proj) / 10.0

        ideal_dist = min(3.5, 0.3 * L)
        dist_err = abs(proj - ideal_dist)

        return math.exp(-perp / 1.5) * math.exp(-dist_err / 3.0)

    # how good our defensive shape 
    def defensive_state_value(self, bx, by, carrier, teammates, opponents):
        dist_to_goal = math.hypot(self.our_goal_x - bx, by)
        raw_carrier_threat = math.exp(-dist_to_goal / 15.0)

        block_ratio = self.blocked_goal_fraction(bx, by, teammates)
        carrier_threat = raw_carrier_threat * (1.0 - 0.85 * block_ratio)

        min_p_dist = min((math.hypot(p.x - bx, p.y - by) for p in teammates), default=20.0)
        pressure = 1.0 / (1.0 + math.exp(1.2 * (min_p_dist - 2.5)))
        penetration_risk = (1.0 - pressure) * math.exp(-dist_to_goal / 25.0)

        secondary_threat = 0.0
        for o in opponents:
            if o.unum == carrier.unum or getattr(o, "goalie", False):
                continue
            threat = self.eval_receiver_coverage(o, (bx, by), teammates)
            secondary_threat = max(secondary_threat, threat)

        total_conceded_hazard = (
            0.45 * carrier_threat +
            0.25 * penetration_risk +
            0.30 * secondary_threat
        )

        return -min(1.0, total_conceded_hazard)


class Agent1(StarterAgent):
    def __init__(self):
        super().__init__()
        self.h = FootballHeuristics()
        self._ready = False
        self._mem = {}

    def _my(self, agent):
        return self._mem.setdefault(agent.wm.self.uniform_number, {})


    # read server params once  
    def _setup(self, agent):
        if self._ready:
            return
        sp = agent.server_params

        def g(name, default):
            try:
                v = float(getattr(sp, name))
            except (AttributeError, TypeError, ValueError):
                return default
            return v if v > 0.0 else default

        self.HL = g("pitch_half_length", 52.5)
        self.HW = g("pitch_half_width", 34.0)
        self.GH = g("goal_width", 14.02) / 2.0
        self.PEN_X = self.HL - g("penalty_area_length", 16.5)
        self.PEN_Y = g("penalty_area_half_width", 20.16)
        self.BDECAY = g("ball_decay", 0.94)
        self.PDECAY = g("player_decay", 0.4)
        self.INERTIA = g("inertia_moment", 5.0)
        self.KICKABLE = g("kickable_area", 1.085)
        self.CATCH = g("catchable_area", 1.3)
        self.STAMINA_MAX = g("stamina_max", 8000.0)
        self.BSPEED = g("ball_speed_max", 3.0)
        self.BACCEL = g("ball_accel_max", 2.7)
        self.MAXPOW = g("max_power", 100.0)
        half = g("half_time", 75.0)
        step = g("simulator_step", 100.0)
        self.MATCH_CYCLES = 2.0 * (half * 1000.0 / step if half < 500.0 else half)
        self.OPP_CTL = self.KICKABLE + 0.3
        self.RECV_CTL = self.KICKABLE - 0.25
        self.GOALIE_CTL = self.CATCH + 0.3
        self.h = FootballHeuristics(self.HL, self.HW, 2.0 * self.GH, self.STAMINA_MAX)

        pd, bd = self.PDECAY, self.BDECAY
        self.PIN = [(1.0 - pd ** t) / (1.0 - pd) for t in range(TABLE_LEN + 1)]
        self.BIN = [(1.0 - bd ** t) / (1.0 - bd) for t in range(TABLE_LEN + 1)]

        accel = g("dash_power_rate", 0.006) * g("max_dash_power", 100.0)
        vmax = g("player_speed_max", 1.05)
        self.VMAX = min(vmax, accel / (1.0 - pd))
        dash, v, d = [0.0], 0.0, 0.0
        for _ in range(TABLE_LEN):
            v = min(vmax, v + accel)
            d += v
            dash.append(d)
            v *= pd
        self.DASH = dash
        self._ready = True


    # copy the world model in number
    def _snap(self, agent):
        wm = agent.wm
        S = _S()
        me = wm.self
        S.me = _P(me, me=True, stamina=float(me.stamina), effort=float(me.effort))
        S.mates, S.goalie = [S.me], None
        our_g = wm.our_goalie_uniform_number
        for t in wm.teammates:
            if t.uniform_number <= 0 or t.uniform_number == S.me.unum:
                continue
            if t.is_goalie or t.uniform_number == our_g:
                S.goalie = _P(t, goalie=True)
            else:
                S.mates.append(_P(t))
        S.mates.sort(key=lambda p: p.unum)
        their_g = wm.their_goalie_uniform_number
        S.opps, S.ofield = [], []
        for o in wm.opponents:
            gk = o.is_goalie or (o.uniform_number > 0 and o.uniform_number == their_g)
            p = _P(o, goalie=gk)
            S.opps.append(p)
            if not gk:
                S.ofield.append(p)
        b = wm.ball
        S.bx, S.by = b.position.x(), b.position.y()
        S.bvx, S.bvy = b.velocity.x(), b.velocity.y()
        S.offside = float(wm.offside_line_x)
        S.kick_rate = float(me.kick_rate)
        S.stamina = float(me.stamina)
        S.mate_kick = bool(wm.kickable_teammate_existance)
        S.opp_kick = bool(wm.kickable_opponent_existance)
        try:
            S.cheap = agent.budget.remaining_ms < 6000.0
        except AttributeError:
            S.cheap = False
        return S


    def _ball_path(self, x, y, vx, vy, n, delay=0):
        BIN = self.BIN
        path = [(x, y)] * (min(delay, n) + 1)
        for t in range(delay + 1, n + 1):
            k = t - delay
            f = BIN[k if k < TABLE_LEN else TABLE_LEN]
            path.append((x + vx * f, y + vy * f))
        return path

    def _turns(self, p, dx, dy, dist, ctl):
        if dist < 1.5:
            return 0
        diff = abs(_norm(math.degrees(math.atan2(dy, dx)) - p.body))
        tol = max(12.0, math.degrees(math.asin(min(1.0, ctl / dist))))
        speed = math.hypot(p.vx, p.vy)
        n = 0
        while diff > tol and n < 3:
            diff -= 180.0 / (1.0 + self.INERTIA * speed)
            speed *= self.PDECAY
            n += 1
        return n

    def _dash_dist(self, p, n):
        if n <= 0:
            return 0.0
        if n > TABLE_LEN:
            run = self.DASH[TABLE_LEN] + (n - TABLE_LEN) * self.VMAX
        else:
            run = self.DASH[n]
        return run * p.effort

    # can our player get to (tx, ty) in t cycles 
    def _can_reach(self, p, tx, ty, t, ctl):
        f = self.PIN[t if t < TABLE_LEN else TABLE_LEN]
        dx = tx - (p.x + p.vx * f)
        dy = ty - (p.y + p.vy * f)
        d2 = dx * dx + dy * dy
        if d2 <= ctl * ctl:
            return True
        dist = math.sqrt(d2) - ctl
        if self._dash_dist(p, t) < dist:
            return False
        n = t - self._turns(p, dx, dy, dist + ctl, ctl)
        return self._dash_dist(p, n) >= dist

    def _first_reach(self, p, path, ctl, t_min=1, t_max=None):
        n = len(path) if t_max is None else min(len(path), t_max + 1)
        for t in range(t_min, n):
            x, y = path[t]
            if self._can_reach(p, x, y, t, ctl):
                return t
        return NEVER

    def _ctl(self, o, x, y):
        if o.goalie and x > self.PEN_X and abs(y) < self.PEN_Y:
            return self.GOALIE_CTL
        return self.OPP_CTL

    def _opp_can_reach(self, o, tx, ty, t, ctl):
        dx, dy = tx - o.x, ty - o.y
        d2 = dx * dx + dy * dy
        if d2 <= ctl * ctl:
            return True
        d = math.sqrt(d2)
        toward = max(0.0, (o.vx * dx + o.vy * dy) / d)
        f = self.PIN[t if t < TABLE_LEN else TABLE_LEN]
        return self._dash_dist(o, t) + toward * f >= d - ctl

    def _first_reach_opp(self, o, path, t_min=1, t_max=None):
        n = len(path) if t_max is None else min(len(path), t_max + 1)
        for t in range(t_min, n):
            x, y = path[t]
            if self._opp_can_reach(o, x, y, t, self._ctl(o, x, y)):
                return t
        return NEVER


    DEF_W = 0.5

    def _offside_line(self, x, opps):
        xs = sorted((o.x for o in opps), reverse=True)
        return max(0.0, xs[1] if len(xs) > 1 else 0.0, x)

    def _press_cycles(self, x, y, opps, cap=12):
        best = cap
        for o in opps:
            for t in range(1, best):
                if self._opp_can_reach(o, x, y, t, self._ctl(o, x, y) + 0.3):
                    best = t
                    break
        return best

    # value of losing the ball 
    def _v_theirs(self, x, y, mates, goalie, opps):
        h = self.h
        field = [o for o in opps if not o.goalie] or opps
        carrier = min(field, key=lambda o: (o.x - x) ** 2 + (o.y - y) ** 2)
        defenders = mates + ([goalie] if goalie is not None else [])
        base = -h.possession_value(-x, -y, h.POSS_THEM)
        adj = self.DEF_W * h.defensive_state_value(x, y, carrier, defenders, opps)
        return _clamp(base + adj, -1.0, 1.0)

    # value of having the ball 
    def _v_ours(self, x, y, holder, mates, goalie, opps, offside=None):
        h = self.h
        at = _P.__new__(_P)
        at.unum, at.x, at.y, at.vx, at.vy = holder.unum, x, y, 0.0, 0.0
        at.body, at.stamina, at.effort = holder.body, holder.stamina, holder.effort
        at.goalie, at.me = False, holder.me
        team = [at if m.unum == holder.unum else m for m in mates]
        if offside is None:
            offside = self._offside_line(x, opps)
        base = (h.possession_value(x, y, h.POSS_OURS)
                + h.passing_options_value(at, team, opps, offside))
        keep = _sig(1.3 * (min(self._press_cycles(x, y, opps), 7) - 1.5))
        if keep > 0.999:
            return _clamp(base, -1.0, 1.0)
        lose = self._v_theirs(x, y, team, goalie, opps)
        return _clamp(keep * base + (1.0 - keep) * lose, -1.0, 1.0)


    # milestone 2: candidate actions
    K_ROOT = 10
    HOLD_COST = 0.03
    REBOUND_W = 0.5
    REST_W = 0.3

    def _travel_cycles(self, speed, dist):
        if speed <= 0.0:
            return None
        r = 1.0 - dist * (1.0 - self.BDECAY) / speed
        if r <= 0.0:
            return None
        return max(1, int(math.ceil(math.log(r) / math.log(self.BDECAY))))

    def _one_kick_speed(self, S, ang):
        acc = min(self.BACCEL, S.kick_rate * self.MAXPOW)
        r = math.radians(ang)
        ux, uy = math.cos(r), math.sin(r)
        along = S.bvx * ux + S.bvy * uy
        perp = S.bvx * uy - S.bvy * ux
        disc = acc * acc - perp * perp
        if disc <= 0.0:
            return 0.0
        return _clamp(along + math.sqrt(disc), 0.0, self.BSPEED)

    def _ctx(self, W):
        S = _S()
        S.me, S.mates, S.goalie, S.opps = W.holder, W.mates, W.goalie, W.opps
        S.ofield = [o for o in W.opps if not o.goalie]
        S.bx, S.by, S.bvx, S.bvy = W.bx, W.by, 0.0, 0.0
        S.offside = self._offside_line(W.bx, W.opps)
        S.kick_rate = 0.022
        S.stamina = self.STAMINA_MAX
        S.mate_kick, S.opp_kick, S.cheap = True, False, True
        return S

    def _root(self, S):
        W = _W()
        W.bx, W.by, W.holder = S.bx, S.by, S.me
        W.mates, W.goalie, W.opps = S.mates, S.goalie, S.opps
        return W


    SHOT_SURE = 18.0
    SHOT_FAR = 25.0

    # shots
    def _shot_actions(self, S, pressure):
        HL, GH = self.HL, self.GH
        dgoal = math.hypot(HL - S.bx, S.by)
        if dgoal > self.SHOT_FAR or S.bx > HL:
            return []
        margin = 0.5 + 0.05 * dgoal
        if GH - margin <= 0.0:
            return []
        k = 3 if S.cheap else 5
        out = []
        for i in range(k):
            ty = -GH + margin + i * (2.0 * (GH - margin)) / (k - 1)
            out.extend(self._shot_target(S, ty, pressure))
        return out

    def _shot_target(self, S, ty, pressure):
        HL = self.HL
        bx, by = S.bx, S.by
        dx, dy = HL - bx, ty - by
        dist = math.hypot(dx, dy)
        if dist < 0.5:
            return []
        dgoal = math.hypot(HL - bx, by)
        ux, uy = dx / dist, dy / dist
        u1 = self._one_kick_speed(S, math.degrees(math.atan2(dy, dx)))
        opts = []
        if u1 >= 1.5:
            opts.append((u1, 0, "one"))
        if pressure >= 4 and u1 < 2.6:
            opts.append((self.BSPEED, 2, "smart"))
        out = []
        gk = next((o for o in S.opps if o.goalie), None)
        for speed, delay, mode in opts:
            n = self._travel_cycles(speed, dist)
            if n is None:
                continue
            n += delay
            path = self._ball_path(bx, by, speed * ux, speed * uy, n + 2, delay)
            worst = NEVER
            for o in S.opps:
                if o.goalie:
                    ctl = self.CATCH if path[-1][0] > self.PEN_X else self.KICKABLE
                    t = self._first_reach(o, path, ctl, 2, n + 2)
                else:
                    t = self._first_reach_opp(o, path, 1, n + 2)
                worst = min(worst, t)
            slack = min(worst, n + 3) - n
            p = _sig(1.6 * slack - 0.6)
            if gk is not None and dgoal <= 21.5 and abs(gk.y - ty) >= 2.8 and (ty * gk.y <= 0 or abs(ty) > abs(gk.y)):
                p = max(p, 0.58)
            p *= _clamp((self.SHOT_FAR - dgoal) / (self.SHOT_FAR - self.SHOT_SURE), 0.0, 1.0)
            a = _A("shoot", HL, ty)
            a.p, a.mode, a.n, a.T = p, mode, n, n
            a.sx, a.sy = HL, ty
            a.lx, a.ly = path[min(worst, len(path) - 1)]
            out.append(a)
        return out


    # passes to feet and leading the receiver
    def _pass_actions(self, S, pressure):
        HL, HW = self.HL, self.HW
        trapped = pressure <= 3 or abs(S.by) > 18.0
        if S.cheap:
            leads = (5.0,)
        else:
            leads = (3.5, 7.0)
        out = []
        for r in S.mates:
            if r.me or r is S.me:
                continue
            if r.x > S.offside - 0.3 and r.x > 0.0 and r.x > S.bx:
                continue
            rx, ry = r.x + r.vx * 1.5, r.y + r.vy * 1.5
            sub = "escape" if (trapped and r.x < S.bx - 3.0 and abs(r.y) < abs(S.by)) else "direct"
            targets = [(rx, ry, 1.6, sub)]
            sp = math.hypot(r.vx, r.vy)
            base = math.atan2(r.vy, r.vx) if sp > 0.2 else 0.0
            for L in leads:
                for da in ((0.0,) if S.cheap else (0.0, 0.6, -0.6)):
                    ang = base + da
                    targets.append((rx + L * math.cos(ang), ry + L * math.sin(ang), 0.8, "lead"))
            for tx, ty, e_end, sb in targets:
                if abs(tx) > HL - 1.5 or abs(ty) > HW - 1.5:
                    continue
                a = self._pass_target(S, r, tx, ty, e_end, sb, pressure)
                # no back passes into our own box
                if (a is not None and a.sx < -self.PEN_X and abs(a.sy) < self.PEN_Y
                        and a.sx < S.bx and ((sb == "lead" and a.sx < S.bx - 3.0)
                                             or a.sx < -HL + 8.0)):
                    continue
                if a is not None:
                    out.append(a)
            # Edge-of-box cutbacks into central corridor when attacking out wide:
            if S.bx > 20.0 and abs(S.by) > 10.0 and r.x < S.bx - 1.5 and abs(r.y) <= 12.0:
                cx = _clamp(r.x + r.vx * 1.5, 22.0, 36.0)
                cy = _clamp(r.y * 0.75, -8.0, 8.0)
                a_cut = self._pass_target(S, r, cx, cy, 1.2, "lead", pressure)
                if a_cut is not None:
                    a_cut.sub = "cutback"
                    out.append(a_cut)
        out.extend(self._self_pass_actions(S, pressure))
        return out

    # knock it into space and run onto it   
    def _self_pass_actions(self, S, pressure):
        if pressure < 2:
            return []
        HL, HW = self.HL, self.HW
        bx, by = S.bx, S.by
        base = math.atan2(-by, HL - bx)
        lens = (6.0,) if S.cheap else (3.5, 6.0, 9.0, 12.0, 16.0)
        out = []
        for L in lens:
            if L > 10.0 and S.stamina < 3500.0:
                continue
            if L > 6.0 and pressure < 3:
                continue
            if S.cheap:
                angs = (0.0,)
            elif L <= 6.0:
                angs = (0.0, 0.52, -0.52, 1.05, -1.05)
            else:
                angs = (0.0, 0.52, -0.52)
            for da in angs:
                tx, ty = bx + L * math.cos(base + da), by + L * math.sin(base + da)
                if abs(tx) > HL - 1.5 or abs(ty) > HW - 1.5:
                    continue
                a = self._pass_target(S, S.me, tx, ty, 0.6, "self", pressure)
                if a is not None:
                    out.append(a)
        return out

    def _pass_target(self, S, r, tx, ty, e_end, sub, pressure):
        HL, HW = self.HL, self.HW
        bx, by = S.bx, S.by
        dx, dy = tx - bx, ty - by
        D = math.hypot(dx, dy)
        if D < 3.0 or D > 40.0:
            return None
        ux, uy = dx / D, dy / D
        lag = 0
        if sub == "self":
            if S.stamina < 2600.0:
                r = _mk(r.unum, r.x, r.y, r.vx, r.vy, r.body, False, r.me, r.effort * 0.45)
            lag = 1
            t_me = NEVER
            for t in range(2, 40):
                if self._can_reach(r, tx, ty, t - 1, self.KICKABLE):
                    t_me = t
                    break
            if t_me >= NEVER:
                return None
            speed = D * (1.0 - self.BDECAY) / (1.0 - self.BDECAY ** t_me)
            if speed > self.BSPEED:
                return None
        else:
            speed = min(self.BSPEED, D * (1.0 - self.BDECAY) + e_end)
        u1 = self._one_kick_speed(S, math.degrees(math.atan2(dy, dx)))
        if pressure <= 1 and sub != "self":
            if u1 < 1.0:
                return None
            speed, delay, mode = u1, 0, "one"
        elif u1 >= speed * 0.92:
            delay, mode = 0, "smart"
        elif pressure >= 3:
            delay, mode = 2, "smart"
        elif u1 >= 1.4 and sub != "self":
            speed, delay, mode = u1, 0, "one"
        else:
            return None
        n = self._travel_cycles(speed, D)
        if n is None:
            return None
        horizon = min(45, n + delay + 8)
        path = self._ball_path(bx, by, speed * ux, speed * uy, horizon, delay)
        if lag:
            rr = NEVER
            for t in range(delay + 2, horizon + 1):
                x, y = path[t]
                if self._can_reach(r, x, y, t - delay - lag, self.KICKABLE):
                    rr = t
                    break
        else:
            rr = NEVER
            for t in range(delay + 2, horizon + 1):
                x, y = path[t]
                if self._can_reach(r, x, y, t - 1, self.RECV_CTL):
                    rr = t
                    break
        if rr >= NEVER:
            return None
        px, py = path[rr]
        if abs(px) > HL - 0.5 or abs(py) > HW - 0.5:
            return None
        oreach = [self._first_reach_opp(o, path, 1, rr + 3) for o in S.opps]
        oo = min(oreach, default=NEVER)
        a = _A("pass", tx, ty)
        a.mode, a.n, a.T, a.rr, a.oreach = mode, n + delay, rr, rr, oreach
        a.unum, a.sub, a.e_end = r.unum, sub, e_end
        a.sx, a.sy = px, py
        a.lx, a.ly = path[min(oo, len(path) - 1)]
        a.p = _sig(1.3 * (min(oo, rr + 4) - rr) - 0.5)
        g = S.goalie
        if g is not None and min(x for x, _ in path[:rr + 1]) < -HL + 17.0:
            if self._first_reach(g, path, self.CATCH, 1, rr) < NEVER:
                a.flag = "backpass"
        return a


    # dribbles
    def _dribble_actions(self, S):
        HL, HW = self.HL, self.HW
        bx, by = S.bx, S.by
        goal_ang = math.degrees(math.atan2(-by, HL - bx))
        if S.cheap:
            angs = (goal_ang, 0.0, 45.0, -45.0)
        else:
            angs = (goal_ang, 0.0, 30.0, -30.0, 45.0, -45.0, 75.0, -75.0)
        speed = 0.75
        out = []
        for ang in angs:
            ar = math.radians(ang)
            ux, uy = math.cos(ar), math.sin(ar)
            diff = abs(_norm(ang - S.me.body))
            turn = 0 if diff < 15.0 else (1 if diff < 90.0 else 2)
            for L in (4.0, 6.5):
                ex, ey = bx + ux * L, by + uy * L
                if abs(ex) > HL - 1.5 or abs(ey) > HW - 1.5:
                    continue
                n = turn + int(math.ceil(L / speed))
                path = [(bx + ux * speed * max(0, t - turn), by + uy * speed * max(0, t - turn))
                        for t in range(n + 3)]
                oreach = [self._first_reach_opp(o, path, 1, n + 2) for o in S.opps]
                oo = min(oreach, default=NEVER)
                a = _A("dribble", ex, ey)
                a.T, a.rr, a.oreach, a.unum = n, n, oreach, S.me.unum
                a.sx, a.sy = ex, ey
                a.lx, a.ly = path[min(oo, len(path) - 1)]
                a.p = _sig(1.0 * (min(oo, n + 3) - n) + 0.3)
                open_lane = True
                for o in S.ofield:
                    t = _clamp(((o.x - bx) * ux + (o.y - by) * uy) / L, 0.0, 1.0)
                    if math.hypot(o.x - (bx + ux * L * t), o.y - (by + uy * L * t)) < 2.5:
                        open_lane = False
                        break
                if open_lane:
                    a.p = min(0.98, a.p + 0.15)
                out.append(a)
        return out


    def _hold_action(self, S, pressure):
        a = _A("hold", S.bx, S.by)
        a.p = _sig(1.2 * pressure - 1.5)
        a.T, a.unum = 2, S.me.unum
        a.sx, a.sy, a.lx, a.ly = S.bx, S.by, S.bx, S.by
        return a

    CLEAR_X = -25.0

    # clear only in our third under pressure
    def _clear_action(self, S):
        cx = min(S.bx + 35.0, self.HL - 10.0)
        if abs(S.by) > 2.0:
            side = 1.0 if S.by > 0.0 else -1.0
        else:
            side = 1.0 if sum(1 for o in S.ofield if o.y > 0.0) <= len(S.ofield) / 2.0 else -1.0
        a = _A("clear", cx, side * 28.0)
        a.p = 0.0
        return a

    def _long_ball_actions(self, S, pressure):
        HL, HW = self.HL, self.HW
        best = None
        for L in (20.0, 28.0, 36.0):
            for ang in (0.0, 25.0, -25.0, 45.0, -45.0):
                r = math.radians(ang)
                tx, ty = S.bx + L * math.cos(r), S.by + L * math.sin(r)
                if abs(tx) > HL - 6.0 or abs(ty) > HW - 3.0:
                    continue
                for m in S.mates:
                    if m.me or m is S.me:
                        continue
                    if m.x > S.offside - 0.3 and m.x > 0.0 and m.x > S.bx:
                        continue
                    a = self._pass_target(S, m, tx, ty, 1.2, "long", pressure)
                    if a is None:
                        continue
                    a.u0 = self._quick_u(a)
                    if best is None or a.u0 > best.u0:
                        best = a
        return [best] if best is not None else []


    def _quick_u(self, a):
        h = self.h
        lose = -h.possession_value(-a.lx, -a.ly, h.POSS_THEM)
        win = 1.0 if a.kind == "shoot" else h.possession_value(a.sx, a.sy, h.POSS_OURS)
        return a.p * win + (1.0 - a.p) * lose - (0.25 if a.flag == "backpass" else 0.0)

    # keep at most K_ROOT candidates
    def _candidates(self, S, pressure):
        shots = self._shot_actions(S, pressure)
        passes = self._pass_actions(S, pressure)
        dribbles = self._dribble_actions(S)
        for a in shots + passes + dribbles:
            a.u0 = self._quick_u(a)
        selfs = [a for a in passes if a.sub == "self"]
        passes = [a for a in passes if a.sub != "self"]
        out = []
        if shots:
            out.append(max(shots, key=lambda a: a.u0))
        out.extend(sorted(dribbles, key=lambda a: -a.u0)[:2])
        out.extend(sorted(selfs, key=lambda a: -a.u0)[:2])
        if pressure >= 2:
            out.append(self._hold_action(S, pressure))
        if S.bx < 0.0:
            out.extend(self._long_ball_actions(S, pressure))
        if S.bx < self.CLEAR_X and (pressure <= 1 or (S.bx < -self.PEN_X and pressure <= 4)):
            out.append(self._clear_action(S))
        best = {}
        for a in passes:
            k = (a.unum, a.sub == "lead")
            if k not in best or a.u0 > best[k].u0:
                best[k] = a
        ps = sorted(best.values(), key=lambda a: -a.u0)
        room = max(0, self.K_ROOT - len(out))
        keep = ps[:room]
        esc = [a for a in passes if a.sub == "escape"]
        if esc and not any(a.sub == "escape" for a in keep):
            e = max(esc, key=lambda a: a.u0)
            keep = (keep[:-1] if len(keep) >= room and keep else keep) + [e]
        out.extend(keep)
        if not out:
            out.append(self._hold_action(S, pressure))
        return out


    # milestone 3: on ball search
    ON_BALL_MS = 60.0
    OFF_BALL_MS = 4.0
    CHASE_SPEED = 0.6
    HOLD_T = 3
    TIE = 0.02
    RANK = {"shoot": 0, "fpass": 1, "fdribble": 2, "hold": 3, "bpass": 4,
            "bdribble": 4, "clear": 5}

    def on_ball(self, agent) -> None:
        self._setup(agent)
        try:
            S = self._snap(agent)
            primary = self._decide_on_ball(agent, S)
        
        except Exception as e:
            note(agent, "error_on_ball", err=type(e).__name__, msg=str(e)[:80])
            primary = "error"
        if primary in ("dribble", "error"):
            Action.hold(agent)
        if primary != "clear":
            Action.clear(agent)

    def _time_cap_ms(self, agent, on_ball):
        cap = self.ON_BALL_MS if on_ball else self.OFF_BALL_MS
        try:
            rem = agent.budget.remaining_ms
            wall = agent.budget.decision_remaining_ms
        except AttributeError:
            return cap
        if rem != float("inf"):
            left = max(150.0, self.MATCH_CYCLES + 50.0 - agent.wm.cycle)
            cap = min(cap, (3.0 if on_ball else 0.5) * rem / left)
        return max(0.5, min(cap, wall - 100.0))

    def _decide_on_ball(self, agent, S):
        mem = self._my(agent)
        t0 = time.perf_counter()
        deadline = t0 + self._time_cap_ms(agent, True) / 1000.0
        holds = mem.get("holds", 0) if mem.get("last_on_ball") == agent.wm.cycle - 1 else 0
        hold_cost = self.HOLD_COST * (1 + holds)
        pressure = self._press_cycles(S.bx, S.by, S.opps)

        plan = self._continue_plan(agent, S, mem, pressure)
        if plan is not None:
            return self._execute(agent, S, plan, mem, "plan", t0)

        W = self._root(S)
        acts = self._candidates(S, pressure)
        best, depth = self._search(S, W, acts, hold_cost, deadline)
        return self._execute(agent, S, best, mem, depth, t0)

    def _turnover_value(self, x, y, W, loser):
        lost = self._v_theirs(x, y, W.mates, W.goalie, W.opps)
        rest = self.h.rest_defense_and_rebound(_at(loser, x, y), W.mates)
        return _clamp(lost + self.REST_W * rest, -1.0, 1.0)

    # state after the action works
    def _project(self, W, a, T=None, chase=None):
        T = max(1, a.T if T is None else T)
        chase = self.CHASE_SPEED if chase is None else chase
        f = self.PIN[T if T < TABLE_LEN else TABLE_LEN]
        holder2, mates2 = None, []
        for m in W.mates:
            if m.unum == a.unum:
                body = math.degrees(math.atan2(-a.sy, self.HL - a.sx))
                holder2 = _mk(m.unum, a.sx, a.sy, 0.0, 0.0, body, False, m.me, m.effort)
                mates2.append(holder2)
            else:
                mates2.append(_mk(m.unum, m.x + m.vx * f, m.y + m.vy * f, 0.0, 0.0,
                                  m.body, False, m.me, m.effort))
        field = [j for j, o in enumerate(W.opps) if not o.goalie]
        jn = min(field, key=lambda j: (W.opps[j].x - a.sx) ** 2 + (W.opps[j].y - a.sy) ** 2) \
            if field else -1
        opps2 = []
        for j, o in enumerate(W.opps):
            x, y, vx, vy = o.x + o.vx * f, o.y + o.vy * f, 0.0, 0.0
            if j == jn:
                dx, dy = a.sx - x, a.sy - y
                d = math.hypot(dx, dy)
                if d > 1e-6:
                    step = min(max(0.0, d - 1.0), T * self.VMAX * chase)
                    x, y = x + dx / d * step, y + dy / d * step
                    vx, vy = dx / d * 0.5, dy / d * 0.5
            opps2.append(_mk(o.unum, x, y, vx, vy, o.body, o.goalie, False))
        W2 = _W()
        W2.bx, W2.by = a.sx, a.sy
        W2.holder = holder2 if holder2 is not None else _at(W.holder, a.sx, a.sy)
        W2.mates, W2.goalie, W2.opps = mates2, W.goalie, opps2
        return W2

    def _leaf(self, W, a, hold_cost):
        h = self.h
        if a.kind == "hold":
            W2 = self._project(W, a, self.HOLD_T, 1.0)
            a.vs = self._v_ours(W.bx, W.by, W2.holder, W2.mates, W2.goalie, W2.opps) - hold_cost
            a.vt = self._turnover_value(W.bx, W.by, W, W.holder)
            a.u = a.vs
            return None
        if a.kind == "clear":
            a.vs = h.possession_value(a.tx, a.ty, h.POSS_OURS)
            a.vt = self._v_theirs(a.tx, a.ty, W.mates, W.goalie, W.opps)
            a.u = a.p * a.vs + (1.0 - a.p) * a.vt
            return None
        if a.kind == "shoot":
            team = W.mates
            reb = (h.rest_defense_and_rebound(W.holder, team, True)
                   - h.rest_defense_and_rebound(W.holder, team, False))
            a.vs = 1.0
            a.vt = _clamp(self._v_theirs(a.lx, a.ly, W.mates, W.goalie, W.opps)
                          + self.REBOUND_W * reb, -1.0, 1.0)
            a.u = a.p * a.vs + (1.0 - a.p) * a.vt
            return None
        W2 = self._project(W, a)
        a.vs = self._v_ours(a.sx, a.sy, W2.holder, W2.mates, W2.goalie, W2.opps)
        a.vt = self._turnover_value(a.lx, a.ly, W, W.holder)
        a.u = a.p * a.vs + (1.0 - a.p) * a.vt - (0.25 if a.flag == "backpass" else 0.0)
        return W2

    # best follow up for the new holder
    def _follow_up(self, W, floor, alpha, deadline, levels=1):
        if time.perf_counter() > deadline:
            self._cut = True
            return floor
        S2 = self._ctx(W)
        pressure = self._press_cycles(W.bx, W.by, W.opps)
        in_box = W.bx > self.PEN_X and abs(W.by) < self.PEN_Y
        shots = self._shot_actions(S2, pressure)
        passes = self._pass_actions(S2, pressure)
        for a in passes:
            a.u0 = self._quick_u(a)
        if in_box:
            cands = sorted(shots, key=lambda a: -a.p)[:2] + sorted(passes, key=lambda a: -a.u0)[:1]
        else:
            fwd = [a for a in passes if a.sx > W.bx + 2.0]
            cands = sorted(shots, key=lambda a: -a.p)[:1] + sorted(fwd, key=lambda a: -a.u0)[:2]
        v = floor
        for a in cands:
            if time.perf_counter() > deadline:
                self._cut = True
                break
            if a.kind == "shoot":
                a.vs = 1.0
                a.vt = self._v_theirs(a.lx, a.ly, W.mates, W.goalie, W.opps)
            else:
                a.vt = self._turnover_value(a.lx, a.ly, W, W.holder)
            bar = max(v, alpha)
            if a.p + (1.0 - a.p) * a.vt <= bar:
                continue
            if a.kind != "shoot":
                W3 = self._project(W, a)
                a.vs = self._v_ours(a.sx, a.sy, W3.holder, W3.mates, W3.goalie, W3.opps)
                if levels > 1 and a.p > 0.05:
                    sub_alpha = (bar - (1.0 - a.p) * a.vt) / a.p
                    a.vs = max(a.vs, self._follow_up(W3, a.vs, sub_alpha, deadline, levels - 1))
            v = max(v, a.p * a.vs + (1.0 - a.p) * a.vt)
        return v

    MAX_DEPTH = 4

    def _deepen(self, acts, child, levels, deadline):
        self._cut = False
        res = {}
        best_u = max(a.u1 for a in acts)
        for a in sorted(acts, key=lambda a: -a.u):
            if id(a) not in child or a.p < 0.05:
                continue
            if time.perf_counter() > deadline:
                return None
            if a.p * 1.0 + (1.0 - a.p) * a.vt <= best_u:
                continue
            alpha = (best_u - (1.0 - a.p) * a.vt) / a.p
            fol = self._follow_up(child[id(a)], a.vs1, alpha, deadline, levels)
            if self._cut:
                return None
            vs = max(a.vs1, fol)
            u = a.u1 + a.p * (vs - a.vs1)
            res[id(a)] = (vs, u)
            best_u = max(best_u, u)
        return res

    # iterative deepening expectimax with star pruning
    def _search(self, S, W, acts, hold_cost, deadline):
        h = self.h
        for a in acts:
            if a.kind in ("hold", "clear"):
                a.u0 = h.possession_value(a.sx, a.sy, h.POSS_OURS) * a.p
        acts = sorted(acts, key=lambda a: -a.u0)
        child, done = {}, []
        for a in acts:
            if done and time.perf_counter() > deadline:
                break
            W2 = self._leaf(W, a, hold_cost)
            if W2 is not None:
                child[id(a)] = W2
            done.append(a)
        acts = done
        for a in acts:
            a.vs1, a.u1 = a.vs, a.u
        depth = 1
        self._cut = False
        best_u = max(a.u for a in acts)
        for a in sorted(acts, key=lambda a: -a.u):
            if id(a) not in child or a.p < 0.05:
                continue
            if time.perf_counter() > deadline:
                break
            if a.p * 1.0 + (1.0 - a.p) * a.vt <= best_u:
                continue
            alpha = (best_u - (1.0 - a.p) * a.vt) / a.p
            fol = self._follow_up(child[id(a)], a.vs1, alpha, deadline, 1)
            if fol > a.vs:
                a.u += a.p * (fol - a.vs)
                a.vs = fol
            best_u = max(best_u, a.u)
            depth = 2
        if depth == 2 and not self._cut:
            for d in range(3, self.MAX_DEPTH + 1):
                res = self._deepen(acts, child, d - 1, deadline)
                if res is None:
                    break
                for a in acts:
                    if id(a) in res:
                        a.vs, a.u = res[id(a)]
                    else:
                        a.vs, a.u = a.vs1, a.u1
                depth = d
        return self._choose(S, acts), depth

    def _category(self, S, a):
        if a.kind == "pass":
            return "fpass" if a.sx > S.bx + 2.0 else "bpass"
        if a.kind == "dribble":
            return "fdribble" if a.tx > S.bx + 1.0 else "bdribble"
        return a.kind

    # best utility, ties go to shots and forward passes
    def _choose(self, S, acts):
        best_u = max(a.u for a in acts)
        dgoal = math.hypot(self.HL - S.bx, S.by)
        shots = [a for a in acts if a.kind == "shoot" and a.p >= 0.4]
        gk = next((o for o in S.opps if o.goalie), None)
        if shots:
            s = max(shots, key=lambda a: a.u)
            gk_open = gk is not None and dgoal <= 21.5 and abs(gk.y - s.ty) >= 2.8
            if (dgoal <= 18.0 or gk_open) and s.u >= best_u - 0.1:
                return s
        close = [a for a in acts if a.u >= best_u - self.TIE]
        return min(close, key=lambda a: (self.RANK[self._category(S, a)], -a.u))

    def _execute(self, agent, S, a, mem, depth, t0):
        kind = a.kind
        if kind in ("shoot", "pass"):
            dx, dy = a.tx - S.bx, a.ty - S.by
            d = math.hypot(dx, dy) or 1.0
            ext = 2.0 if kind == "shoot" else 0.0
            target = Vector2D(S.bx + dx / d * (d + ext), S.by + dy / d * (d + ext))
            if a.mode == "one":
                Action.kick_one_step(agent, target)
            elif kind == "shoot":
                Action.kick(agent, target, 1)
            else:
                Action.kick(agent, target, a.n, accept_late=3)
        elif kind == "dribble":
            Action.dribble(agent, Vector2D(a.tx, a.ty))
        elif kind == "hold":
            Action.hold(agent)
        else:
            Action.clear(agent)

        if kind in ("shoot", "pass") and a.mode == "smart":
            old = mem.get("plan")
            age = old["age"] + 1 if depth == "plan" and old else 0
            mem["plan"] = {"kind": kind, "unum": a.unum, "tx": a.tx, "ty": a.ty,
                           "e_end": a.e_end, "sub": a.sub,
                           "p0": a.p if age == 0 or not old else old["p0"],
                           "cycle": agent.wm.cycle, "age": age}
        else:
            mem.pop("plan", None)
        mem["holds"] = mem.get("holds", 0) + 1 if kind == "hold" else 0
        mem["last_on_ball"] = agent.wm.cycle
        note(agent, kind, depth=depth, u=round(a.u, 3), p=round(a.p, 2), to=a.unum,
             sub=a.sub, ms=round((time.perf_counter() - t0) * 1000.0, 2))
        return kind

    def _continue_plan(self, agent, S, mem, pressure):
        plan = mem.get("plan")
        if plan is None or plan["cycle"] != agent.wm.cycle - 1 or plan["age"] >= 2:
            mem.pop("plan", None)
            return None
        if plan["kind"] == "shoot":
            cands = [a for a in self._shot_target(S, plan["ty"], pressure) if a.mode == "smart"]
            a = cands[0] if cands else None
        else:
            if plan["sub"] == "self":
                r = S.me
            else:
                r = next((m for m in S.mates if m.unum == plan["unum"] and not m.me), None)
            a = None if r is None else self._pass_target(
                S, r, plan["tx"], plan["ty"], plan["e_end"], plan["sub"], pressure)
        if a is None or a.p < max(0.3, 0.6 * plan["p0"]):
            mem.pop("plan", None)
            return None
        a.u = a.p
        return a


    # milestone 3: off ball
    ROLE_BIAS = 2.5
    OFFSIDE_MARGIN = 2.5
    TACKLE_MIN = 0.75
    FOUL_ZONE = 32.0
    FOULS_MAX = 1

    def _foul_ok(self, agent, S):
        wm = agent.wm
        if not S.opp_kick or self._my(agent).get("fouls", 0) >= self.FOULS_MAX:
            return False
        if math.hypot(S.bx + self.HL, S.by) > self.FOUL_ZONE:
            return False
        if S.bx < -self.PEN_X + 0.5 and abs(S.by) < self.PEN_Y + 0.5:
            return False
        fp = float(wm.self.foul_probability)
        return fp >= self.TACKLE_MIN and fp > float(wm.self.tackle_probability)

    def off_ball(self, agent) -> None:
        self._setup(agent)
        try:
            S = self._snap(agent)
            self._decide_off_ball(agent, S)
        # fallback if something breaks
        except Exception as e:
            note(agent, "error_off_ball", err=type(e).__name__, msg=str(e)[:80])
            Action.go_to_point(agent, Tools.home_position(agent))
        Action.turn_to_ball(agent)

    # dash power by urgency, save stamina
    def _power(self, S, urgency):
        st = S.stamina / self.STAMINA_MAX
        if urgency >= 3:
            return 100.0 if S.stamina > 2600.0 else 45.0
        if st < 0.35:
            return 45.0
        if urgency >= 2:
            return 100.0
        if urgency == 1:
            return 75.0 if st > 0.5 else 50.0
        return 60.0 if st > 0.7 else 40.0

    def _reach_est(self, p, path, ctl):
        t = self._first_reach(p, path, ctl)
        if t < NEVER:
            return t
        x, y = path[-1]
        d = math.hypot(x - p.x, y - p.y) - ctl
        return len(path) + max(0.0, d - self.DASH[min(len(path), TABLE_LEN)])

    def _goal_side(self, x, y, d):
        gx, gy = -self.HL, _clamp(y, -self.GH * 0.5, self.GH * 0.5)
        dx, dy = gx - x, gy - y
        n = math.hypot(dx, dy)
        if n < 1e-6:
            return x, y
        return x + dx / n * d, y + dy / n * d

    # min cost assignment of players to slots
    def _assign(self, players, slots, cost, prev):
        k = min(len(players), len(slots))
        best, best_c = None, float("inf")
        for perm in permutations(range(len(slots)), k):
            c = 0.0
            for i in range(k):
                p, sl = players[i], slots[perm[i]]
                c += cost(p, sl)
                if prev.get(p.unum) == sl[0]:
                    c -= self.ROLE_BIAS
            if c < best_c - 1e-9:
                best, best_c = perm, c
        return {players[i].unum: slots[best[i]] for i in range(k)} if best else {}

    def _roles_prev(self, agent, key):
        mem = self._my(agent)
        old = mem.get(key)
        if old is None or old[0] != agent.wm.cycle - 1:
            return {}
        return old[1]

    # count who receives their passes
    def _track_receivers(self, agent, S):
        mem = self._my(agent)
        recv = mem.setdefault("opp_recv", {})
        if S.mate_kick:
            mem["opp_holder"] = None
            return
        if not S.opp_kick:
            return
        o = min(S.opps, key=lambda p: (p.x - S.bx) ** 2 + (p.y - S.by) ** 2)
        last = mem.get("opp_holder")
        if last is not None and last != o.unum and not o.goalie:
            recv[o.unum] = recv.get(o.unum, 0) + 1
        mem["opp_holder"] = o.unum

    def _decide_off_ball(self, agent, S):
        self._track_receivers(agent, S)
        if S.mate_kick:
            cands = S.mates + ([S.goalie] if S.goalie is not None else [])
            holder = min(cands, key=lambda p: (p.x - S.bx) ** 2 + (p.y - S.by) ** 2)
            near = math.hypot(holder.x - S.bx, holder.y - S.by) <= self.KICKABLE + 0.5
            unum = holder.unum if near and not holder.goalie else None
            self._support(agent, S, (S.bx, S.by), unum)
            return
        if S.opp_kick and float(agent.wm.self.tackle_probability) >= self.TACKLE_MIN:
            Action.tackle(agent, self._tackle_dir(S), False)
            note(agent, "tackle", prob=round(float(agent.wm.self.tackle_probability), 2))
            return
        if self._foul_ok(agent, S):
            mem = self._my(agent)
            mem["fouls"] = mem.get("fouls", 0) + 1
            Action.tackle(agent, self._tackle_dir(S), True)
            note(agent, "tackle_foul", prob=round(float(agent.wm.self.foul_probability), 2))
            return
        if S.opp_kick:
            carrier = min(S.ofield or S.opps,
                          key=lambda p: (p.x - S.bx) ** 2 + (p.y - S.by) ** 2)
            self._defend(agent, S, carrier, (S.bx, S.by), None)
            return

        path = [(_clamp(x, -self.HL, self.HL), _clamp(y, -self.HW, self.HW))
                for x, y in self._ball_path(S.bx, S.by, S.bvx, S.bvy, 45)]
        reach = {p.unum: self._reach_est(p, path, self.KICKABLE) for p in S.mates}
        chaser = min(S.mates, key=lambda p: (reach[p.unum], p.unum))
        ours = reach[chaser.unum]
        theirs, first_opp = NEVER, None
        for o in S.opps:
            t = self._first_reach_opp(o, path, 1, 45)
            if t < theirs:
                theirs, first_opp = t, o
        if first_opp is not None and theirs + 3 < ours:
            self._defend(agent, S, first_opp, path[min(theirs, len(path) - 1)], None)
            return
        if chaser.me:
            Action.intercept(agent)
            note(agent, "chase", ours=ours, theirs=theirs)
            return
        if ours + 2 <= theirs:
            self._support(agent, S, path[int(min(ours, len(path) - 1))], chaser.unum)
        else:
            self._defend(agent, S, first_opp, path[min(theirs, len(path) - 1)], chaser.unum)


    # who presses the carrier 
    def _pick_presser(self, S, carrier, B, prev):
        bx, by = B
        cvx, cvy = carrier.vx, carrier.vy
        sp = math.hypot(cvx, cvy)
        if sp > 0.8:
            cvx, cvy = cvx / sp * 0.8, cvy / sp * 0.8
        cpath = [(bx + cvx * min(t, 12), by + cvy * min(t, 12)) for t in range(45)]

        def key(p):
            t = self._reach_est(p, cpath, self.KICKABLE + 0.5)
            return (t - (2.0 if prev.get("presser") == p.unum else 0.0), p.unum)
        return min(S.mates, key=key).unum

    RECV_W = 15.0
    MARK_GS = 1.8
    MARK_AHEAD = 6.0
    ZONE_BACK = 12.0
    CUT_T = 10

    # blocker, markers and zone spots
    def _def_slots(self, S, carrier, B, k, recv=None, beaten=False):
        h = self.h
        bx, by = B
        gx, gy = -self.HL, _clamp(by * 0.3, -2.0, 2.0)
        d = math.hypot(gx - bx, gy - by) or 1.0
        if d < 24.0:
            c = _clamp(0.22 * d, 2.2, 4.2)
        else:
            c = _clamp(0.35 * d, 5.0, 10.0)
        c = min(c, max(0.5, d - 1.0))
        wide = abs(by) > 14.0 and bx > 0.0
        slots = [] if wide else [("block", bx + (gx - bx) / d * c, by + (gy - by) / d * c)]
        sp = math.hypot(carrier.vx, carrier.vy) if beaten and carrier is not None else 0.0
        if beaten:
            if sp > 0.2:
                f = min(1.0, self.VMAX / sp) * self.CUT_T
                rx, ry = self._goal_side(carrier.x + carrier.vx * f, carrier.y + carrier.vy * f, 3.0)
            else:
                rx, ry = -self.HL + 6.0, _clamp(by * 0.3, -2.5, 2.5)
            slots = [("block", _clamp(rx, -self.HL + 1.0, self.HL - 1.0),
                      _clamp(ry, -self.HW + 1.0, self.HW - 1.0))]
        counts = recv or {}
        total = sum(counts.values()) + 4.0
        cands = [o for o in S.ofield if o is not carrier
                 and (o.x < bx + self.MARK_AHEAD or o.x < -self.HL + 35.0)]
        cands.sort(key=lambda o: (math.hypot(o.x + self.HL, o.y)
                                  - self.RECV_W * counts.get(o.unum, 0) / total, o.unum))
        for o in cands[:max(0, k - len(slots))]:
            ahead = _mk(o.unum, o.x + o.vx * 2.0, o.y + o.vy * 2.0, 0.0, 0.0, o.body, False, False)
            if o.x < bx - 2.0:
                mx, my = self._goal_side(ahead.x, ahead.y, self.MARK_GS)
            else:
                mx, my = h.marking_spot(ahead, B)
            slots.append(("mark%d" % o.unum, _clamp(mx, -self.HL + 1.0, self.HL - 1.0),
                          _clamp(my, -self.HW + 1.0, self.HW - 1.0)))
        while len(slots) < k:
            zy = _clamp(0.5 * by + (9.0 if len(slots) % 2 else -9.0), -self.HW + 5.0, self.HW - 5.0)
            zx = max(-self.HL + 6.0, 0.5 * (bx - self.HL), bx - self.ZONE_BACK)
            slots.append(("zone%d" % len(slots), zx, zy))
        return slots

    def _defend(self, agent, S, carrier, B, presser):
        h = self.h
        bx, by = B
        prev = self._roles_prev(agent, "def_roles")
        if presser is None:
            presser = self._pick_presser(S, carrier, B, prev)
        others = [p for p in S.mates if p.unum != presser]
        pm = next((p for p in S.mates if p.unum == presser), None)
        beaten = (pm is not None and carrier is not None
                  and math.hypot(pm.x - carrier.x, pm.y - carrier.y) > 1.5
                  and h.rank_defensive_position(pm.x, pm.y, carrier.x, carrier.y) < 0.0)
        slots = self._def_slots(S, carrier, B, len(others), self._my(agent).get("opp_recv"), beaten)

        def cost(p, sl):
            c = math.hypot(p.x - sl[1], p.y - sl[2])
            if sl[0] == "block" and h.rank_defensive_position(p.x, p.y, bx, by) < 0.0:
                c += 5.0
            return c
        roles = self._assign(others, slots, cost, prev)
        mem = self._my(agent)
        mem["def_roles"] = (agent.wm.cycle, dict({u: sl[0] for u, sl in roles.items()},
                                                 presser=presser))
        if presser == S.me.unum:
            self._press(agent, S, carrier)
            return
        mine = roles.get(S.me.unum)
        if mine is None:
            Action.go_to_point(agent, Tools.home_position(agent), self._power(S, 0))
            note(agent, "def_home")
            return
        sid, tx, ty = mine
        urg = 3 if (bx < 0.0 or S.me.x > bx + 2.0) else 1
        Action.go_to_point(agent, Vector2D(tx, ty), self._power(S, urg),
                           distance_threshold=0.6)
        note(agent, "def_" + sid.rstrip("0123456789"))

    # contain first, tackle late
    def _press(self, agent, S, carrier):
        wm = agent.wm
        me = S.me
        prob = float(wm.self.tackle_probability)
        near_goal = math.hypot(S.bx + self.HL, S.by) < 25.0
        if S.opp_kick and prob >= self.TACKLE_MIN:
            Action.tackle(agent, self._tackle_dir(S), False)
            note(agent, "tackle", prob=round(prob, 2))
            return
        if S.opp_kick and prob > 0.0:
            note(agent, "tackle_skip", prob=round(prob, 2))
        d = math.hypot(carrier.x - me.x, carrier.y - me.y)
        to_me = math.degrees(math.atan2(me.y - carrier.y, me.x - carrier.x))
        facing = abs(_norm(to_me - carrier.body)) < 60.0
        goal_side = self.h.rank_defensive_position(me.x, me.y, carrier.x, carrier.y) > 0.0
        # In our defensive third or inside 28m, aggressively close down to prevent uncontested shots:
        reach = 7.5 if near_goal or S.bx < -self.HL + 30.0 or abs(S.by) > 14.0 else 4.5
        engage_d = 4.2 if near_goal else 3.2
        if d <= engage_d or (d <= reach and (facing or goal_side or S.bx < -self.HL + 28.0)):
            Action.intercept(agent)
            note(agent, "press_engage")
            return
        cvx, cvy = carrier.vx, carrier.vy
        sp = math.hypot(cvx, cvy)
        if sp > 0.8:
            cvx, cvy = cvx / sp * 0.8, cvy / sp * 0.8
        f = min(1.0, self.VMAX / sp) if sp > 1e-6 else 0.0
        rvx, rvy = carrier.vx * f, carrier.vy * f
        gs_d = 1.0 if near_goal else 2.0
        cut = None
        for t in range(1, 25):
            gx, gy = self._goal_side(carrier.x + rvx * t, carrier.y + rvy * t, gs_d)
            if self._can_reach(me, gx, gy, t, 0.5):
                cut = (_clamp(gx, -self.HL, self.HL), _clamp(gy, -self.HW, self.HW))
                break
        if cut is not None:
            tx, ty = cut
        else:
            k = min(6.0, d / max(self.VMAX, 0.5))
            px, py = carrier.x + cvx * k, carrier.y + cvy * k
            tx, ty = self._goal_side(px, py, (1.2 if near_goal else 2.5) if d > 4.0 else gs_d)
        Action.go_to_point(agent, Vector2D(tx, ty), self._power(S, 3 if S.bx < 0.0 else 2),
                           distance_threshold=0.5)
        Action.turn_to_point(agent, Vector2D(carrier.x, carrier.y))
        note(agent, "press_contain")

    def _tackle_dir(self, S):
        ax, ay = S.bx + self.HL, S.by
        an = math.hypot(ax, ay) or 1.0
        best, best_v = 0.0, -1.0
        for rel in range(-180, 180, 15):
            g = math.radians(S.me.body + rel)
            eff = 1.0 - 0.5 * abs(rel) / 180.0
            q = (math.cos(g) * ax + math.sin(g) * ay) / an
            v = eff * (1.0 + q) * 0.5
            if v > best_v:
                best, best_v = float(rel), v
        return best


    # support positions that move with the ball
    def _anchors(self, S, B):
        HL, HW = self.HL, self.HW
        bx, by = B
        lim = min(max(S.offside - self.OFFSIDE_MARGIN, 0.0), HL - 5.0)
        if abs(by) > 2.0:
            wy = -18.0 if by > 0.0 else 18.0
        else:
            wy = 18.0 if sum(1 for o in S.ofield if o.y > 0.0) <= len(S.ofield) / 2.0 else -18.0
        strikers = [o for o in S.ofield if o.x < bx - 2.5]
        if strikers:
            o = min(strikers, key=lambda q: q.x)
            first = ("rest", max(o.x - 4.0, -HL + 8.0), o.y * 0.85)
        else:
            first = ("pivot", max(bx - 7.0, -HL + 8.0), by * 0.3)
        if abs(by) > 15.0:
            out = [first, ("width", bx - 5.0, by * 0.55)]
        else:
            out = [first, ("width", bx + 2.0, wy)]
        if bx > 20.0:
            out.append(("runner", min(lim, 44.0), by * 0.3))
        else:
            line = [o.x for o in S.ofield if o.x > bx + 2.0]
            px = bx + 6.0
            if line and max(line) < bx + 15.0:
                px = max(px, max(line) + 5.0)
            out.append(("pocket", px, by * 0.5))
        return [(i, _clamp(x, -HL + 3.0, lim), _clamp(y, -HW + 3.0, HW - 3.0)) for i, x, y in out]

    def _support(self, agent, S, B, holder):
        me = S.me
        prev = self._roles_prev(agent, "sup_roles")
        players = [p for p in S.mates if p.unum != holder]
        anchors = self._anchors(S, B)
        roles = self._assign(players, anchors,
                             lambda p, sl: math.hypot(p.x - sl[1], p.y - sl[2]), prev)
        mem = self._my(agent)
        mem["sup_roles"] = (agent.wm.cycle, {u: sl[0] for u, sl in roles.items()})
        mine = roles.get(me.unum)
        if mine is None:
            Action.go_to_point(agent, Tools.home_position(agent), self._power(S, 0))
            note(agent, "sup_home")
            return
        aid, ax, ay = mine
        t0 = time.perf_counter()
        deadline = t0 + self._time_cap_ms(agent, False) / 1000.0
        tx, ty = self._best_spot(S, aid, ax, ay, B, holder, mem, deadline)
        urgent = ((tx - me.x > 4.0 and (B[0] > 0.0 or aid == "pocket"))
                  or (aid == "rest" and me.x - tx > 4.0))
        attack = aid in ("runner", "width", "pocket") and B[0] > 17.0 and tx - me.x > 2.0
        Action.go_to_point(agent, Vector2D(tx, ty),
                           self._power(S, 2 if attack else (1 if urgent else 0)),
                           distance_threshold=1.5)
        note(agent, "sup_" + aid)

    # pick the best spot near the anchor
    def _best_spot(self, S, aid, ax, ay, B, holder, mem, deadline):
        HL, HW = self.HL, self.HW
        bx, by = B
        h = self.h
        me = S.me
        if aid == "rest":
            return ax, ay
        lim = min(max(S.offside - self.OFFSIDE_MARGIN, 0.0), HL - 5.0)
        xmax = min(lim, bx - 4.0) if aid == "pivot" else lim
        pts = [(ax, ay)] + [(q.x(), q.y()) for q in
                            Tools.points_around(Vector2D(ax, ay), 4.0, 8, 0.0)]
        if aid == "pocket":
            pts += [(ax, ay + dy) for dy in (-10.0, -7.0, 7.0, 10.0)]
        hp = next((m for m in S.mates if m.unum == holder), None)
        if hp is None:
            hp = S.goalie if S.goalie is not None and holder is not None else me
        ctx = _S()
        ctx.me, ctx.mates, ctx.goalie, ctx.opps = _at(hp, bx, by), S.mates, S.goalie, S.opps
        ctx.ofield = S.ofield
        ctx.bx, ctx.by, ctx.bvx, ctx.bvy = bx, by, 0.0, 0.0
        ctx.offside, ctx.kick_rate, ctx.stamina = S.offside, 0.022, S.stamina
        ctx.mate_kick, ctx.opp_kick, ctx.cheap = True, False, True
        old = mem.get("spot")
        best, best_s = None, -1e9
        for x, y in pts:
            if best is not None and time.perf_counter() > deadline:
                break
            x = _clamp(x, -HL + 3.0, xmax)
            if aid == "pocket":
                x = max(x, min(ax, xmax) - 1.0)
            y = _clamp(y, -HW + 3.0, HW - 3.0)
            rv = _at(me, x, y)
            a = self._pass_target(ctx, rv, x, y, 1.6, "direct", 3)
            s = self._quick_u(a) if a is not None else -0.6
            s -= 0.005 * math.hypot(x - me.x, y - me.y)
            s -= 0.04 * max(0.0, 6.0 - math.hypot(x - bx, y - by))
            if old is not None and math.hypot(x - old[0], y - old[1]) < 1.0:
                s += 0.02
            if s > best_s:
                best, best_s = (x, y), s
        mem["spot"] = best
        return best


class Agent2(StarterAgent):
    def on_ball(self, agent) -> None:
        return None

    def off_ball(self, agent) -> None:
        return None

# STARTER CODE ENDS HERE #
