"""Flight controller and waypoint mission for the drone lessons (standard library only).

Cascade: position and velocity errors → desired acceleration (+ gravity) → thrust vector and yaw → attitude error
on SO(3) → body torques (Lee, Leok and McClamroch's geometric controller, without its feed-forward terms), plus the
collective thrust along the current body z. Whatever it is given as the drone's state is what it flies on: the
simulator's truth, or the navigation filter's estimate.

The mission moves a set point along straight legs at a limited speed and advances to the next waypoint only when the
drone *believes* it is there (by the state it flies on), then lands. A failsafe lands in place when the filter's 95%
horizontal radius grows past a limit: a filter that knows it is lost is still useful.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from quat import q_to_rotmat

GRAVITY = 9.81


@dataclass(frozen=True)
class Gains:
    kp_h: float = 2.0                 # 1/s² horizontal position
    kd_h: float = 2.8                 # 1/s horizontal velocity
    kp_v: float = 4.0
    kd_v: float = 4.0
    max_tilt: float = math.radians(30.0)
    att_wn: float = 15.0              # rad/s, roll/pitch attitude loop
    yaw_wn: float = 5.0               # rad/s, yaw loop
    att_zeta: float = 0.8


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _unit(a):
    n = math.sqrt(sum(x * x for x in a))
    return [x / n for x in a]


class Controller:
    def __init__(self, mass: float, inertia, gains: Gains | None = None):
        self.mass, self.inertia, self.g = mass, inertia, gains or Gains()

    def command(self, p, v, q, w_body, p_ref, v_ref, yaw_ref: float, a_ff=(0.0, 0.0, 0.0)):
        """Collective thrust (N) and body torques (N m) that steer state (p, v, q, w_body) toward the reference."""
        g = self.g
        a = [g.kp_h * (p_ref[i] - p[i]) + g.kd_h * (v_ref[i] - v[i]) + a_ff[i] for i in range(2)]
        a.append(g.kp_v * (p_ref[2] - p[2]) + g.kd_v * (v_ref[2] - v[2]) + a_ff[2] + GRAVITY)
        a[2] = max(a[2], 0.2 * GRAVITY)                           # never command a dive through zero thrust
        b3 = _unit(a)
        if b3[2] < math.cos(g.max_tilt):                         # clamp the tilt, keep its direction
            hn = math.hypot(b3[0], b3[1])
            s = math.sin(g.max_tilt) / hn
            b3 = [b3[0] * s, b3[1] * s, math.cos(g.max_tilt)]
        b1c = [math.cos(yaw_ref), math.sin(yaw_ref), 0.0]
        b2 = _unit(_cross(b3, b1c))
        b1 = _cross(b2, b3)
        r_des = [[b1[i], b2[i], b3[i]] for i in range(3)]          # columns b1, b2, b3
        r = q_to_rotmat(q)
        rt_rd = [[sum(r[k][i] * r_des[k][j] for k in range(3)) for j in range(3)] for i in range(3)]   # Rᵀ R_des
        # e_R = ½ vee(R_desᵀ R - Rᵀ R_des) = -½ vee(M - Mᵀ) with M = Rᵀ R_des
        e_r = [-0.5 * (rt_rd[2][1] - rt_rd[1][2]), -0.5 * (rt_rd[0][2] - rt_rd[2][0]), -0.5 * (rt_rd[1][0] - rt_rd[0][1])]
        wn = (g.att_wn, g.att_wn, g.yaw_wn)
        torque = [-self.inertia[i] * (wn[i] ** 2 * e_r[i] + 2 * g.att_zeta * wn[i] * w_body[i]) for i in range(3)]
        thrust = self.mass * sum(a[i] * r[i][2] for i in range(3))
        return max(thrust, 0.0), torque


@dataclass(frozen=True)
class Waypoint:
    x: float
    y: float
    z: float
    yaw: float = 0.0
    hold: float = 1.0                 # s to stay before the next leg


SQUARE = (Waypoint(0, 0, 5, 0.0, 2.0), Waypoint(20, 0, 5, 0.0), Waypoint(20, 20, 5, math.pi / 2),
          Waypoint(0, 20, 5, math.pi), Waypoint(0, 0, 5, -math.pi / 2, 2.0))

SHORT = (Waypoint(0, 0, 3, 0.0, 1.0), Waypoint(6, 0, 3, 0.0, 0.5), Waypoint(6, 0, 3, math.pi, 0.5))
MISSIONS = {"square": SQUARE, "short": SHORT}


class Mission:
    """Set point along the legs at `speed`; next waypoint once the flown-on state is within `reach`; then land."""

    def __init__(self, waypoints=SQUARE, speed: float = 3.0, climb: float = 1.0, reach: float = 0.5,
                 failsafe_radius: float = 5.0):
        self.wps, self.speed, self.climb, self.reach, self.failsafe_radius = list(waypoints), speed, climb, reach, failsafe_radius
        self.index, self.set_point, self.held, self.phase = 0, None, 0.0, "takeoff"
        self.events = []

    def reference(self, t: float, dt: float, p, ring95: float | None = None):
        """(p_ref, v_ref, yaw_ref, phase) for the state p the drone flies on; ring95: filter's 95% radius (m)."""
        if self.set_point is None:
            self.set_point, self.yaw = list(p), self.wps[0].yaw if self.wps else 0.0
        if ring95 is not None and ring95 > self.failsafe_radius and self.phase not in ("failsafe", "landed"):
            self.phase = "failsafe"
            self.events.append((t, f"failsafe: 95% radius {ring95:.1f} m"))
        if self.phase in ("land", "failsafe", "landed"):
            self.set_point[2] = max(self.set_point[2] - 0.5 * dt, -0.5)
            if p[2] < 0.05 and self.phase != "landed":
                self.events.append((t, "landed" + (" (failsafe)" if self.phase == "failsafe" else "")))
                self.phase = "landed"
            return list(self.set_point), [0.0, 0.0, -0.5 if self.phase != "landed" else 0.0], self.yaw, self.phase
        wp = self.wps[self.index]
        goal = [wp.x, wp.y, wp.z]
        gap = [goal[i] - self.set_point[i] for i in range(3)]
        dist = math.sqrt(sum(x * x for x in gap))
        limit = self.climb if self.phase == "takeoff" else self.speed
        step = min(dist, limit * dt)
        v_ref = [0.0, 0.0, 0.0] if dist < 1e-9 else [gap[i] / dist * (step / dt) for i in range(3)]
        if dist > 1e-9:
            self.set_point = [self.set_point[i] + gap[i] / dist * step for i in range(3)]
        self.yaw = wp.yaw
        if dist <= limit * dt and math.dist(p, goal) < self.reach:
            self.held += dt
            if self.held >= wp.hold:
                self.events.append((t, f"reached waypoint {self.index}"))
                self.index, self.held, self.phase = self.index + 1, 0.0, "fly"
                if self.index >= len(self.wps):
                    self.phase = "land"
        return list(self.set_point), v_ref, self.yaw, self.phase
