"""Hamilton quaternions in (w, x, y, z) order, standard library only.

Convention used throughout the course: q rotates body-frame vectors into the
world frame, v_world = R(q) v_body. Isaac Sim's Core Experimental prim API also
returns (w, x, y, z); ROS messages and Isaac Lab use (x, y, z, w). Reorder at
the boundary, never inside the filter.
"""
from __future__ import annotations

import math

Quat = tuple[float, float, float, float]


def q_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def q_conj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def q_normalize(q: Quat) -> Quat:
    n = math.sqrt(sum(c * c for c in q))
    if not n > 0.0:
        raise ValueError("zero quaternion")
    w, x, y, z = (c / n for c in q)
    return (w, x, y, z) if w >= 0.0 else (-w, -x, -y, -z)


def q_from_rotvec(v) -> Quat:
    """Exp map: rotation vector (axis * angle, rad) to unit quaternion."""
    angle = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if angle < 1e-12:
        return q_normalize((1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]))
    s = math.sin(0.5 * angle) / angle
    return (math.cos(0.5 * angle), v[0] * s, v[1] * s, v[2] * s)


def q_to_rotvec(q: Quat) -> tuple[float, float, float]:
    """Log map: unit quaternion to rotation vector, angle in [0, pi]."""
    w, x, y, z = q_normalize(q)
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-12:
        return (2.0 * x, 2.0 * y, 2.0 * z)
    angle = 2.0 * math.atan2(n, w)
    return (x * angle / n, y * angle / n, z * angle / n)


def q_to_rotmat(q: Quat) -> list[list[float]]:
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def rotvec_to_rotmat(v) -> list[list[float]]:
    return q_to_rotmat(q_from_rotvec(v))


def rotate(q: Quat, v) -> tuple[float, float, float]:
    r = q_to_rotmat(q)
    return tuple(sum(r[i][j] * v[j] for j in range(3)) for i in range(3))


def rotate_inverse(q: Quat, v) -> tuple[float, float, float]:
    r = q_to_rotmat(q)
    return tuple(sum(r[j][i] * v[j] for j in range(3)) for i in range(3))


def skew(v) -> list[list[float]]:
    return [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]


def yaw_of(q: Quat) -> float:
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def local_error(q_est: Quat, q_true: Quat) -> tuple[float, float, float]:
    """δθ with q_true = q_est ⊗ Exp(δθ): the body-frame (local) attitude error."""
    return q_to_rotvec(q_mul(q_conj(q_est), q_true))
