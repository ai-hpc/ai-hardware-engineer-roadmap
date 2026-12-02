"""Small dense linear algebra for the Kalman labs (standard library only).

Matrices are lists of row lists of floats. The filters in this course have at
most six states, so clarity matters more than speed. Every function returns a
new object and never mutates its inputs.
"""
from __future__ import annotations

import math

Matrix = list[list[float]]
Vector = list[float]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def eye(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def diag(values: Vector) -> Matrix:
    n = len(values)
    return [[float(values[i]) if i == j else 0.0 for j in range(n)] for i in range(n)]


def shape(a: Matrix) -> tuple[int, int]:
    return len(a), len(a[0]) if a else 0


def transpose(a: Matrix) -> Matrix:
    return [list(col) for col in zip(*a)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    if shape(a)[1] != len(b):
        raise ValueError(f"shape mismatch {shape(a)} x {shape(b)}")
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def matvec(a: Matrix, v: Vector) -> Vector:
    if shape(a)[1] != len(v):
        raise ValueError(f"shape mismatch {shape(a)} x {len(v)}")
    return [sum(x * y for x, y in zip(row, v)) for row in a]


def add(a: Matrix, b: Matrix) -> Matrix:
    if shape(a) != shape(b):
        raise ValueError(f"shape mismatch {shape(a)} + {shape(b)}")
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def sub(a: Matrix, b: Matrix) -> Matrix:
    if shape(a) != shape(b):
        raise ValueError(f"shape mismatch {shape(a)} - {shape(b)}")
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def scale(a: Matrix, s: float) -> Matrix:
    return [[x * s for x in row] for row in a]


def vadd(a: Vector, b: Vector) -> Vector:
    return [x + y for x, y in zip(a, b)]


def vsub(a: Vector, b: Vector) -> Vector:
    return [x - y for x, y in zip(a, b)]


def symmetrize(p: Matrix) -> Matrix:
    n = len(p)
    return [[0.5 * (p[i][j] + p[j][i]) for j in range(n)] for i in range(n)]


def max_asymmetry(p: Matrix) -> float:
    n = len(p)
    return max((abs(p[i][j] - p[j][i]) for i in range(n) for j in range(n)), default=0.0)


def cholesky(a: Matrix) -> Matrix:
    """Lower-triangular L with L Lᵀ = a. Raises ValueError if a is not positive definite."""
    n = len(a)
    low = zeros(n, n)
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if not s > 0.0 or not math.isfinite(s):
                    raise ValueError(f"matrix not positive definite at pivot {i}: {s!r}")
                low[i][j] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


def is_positive_definite(a: Matrix) -> bool:
    try:
        cholesky(a)
    except ValueError:
        return False
    return True


def solve_lower(low: Matrix, b: Vector) -> Vector:
    y = [0.0] * len(b)
    for i in range(len(b)):
        y[i] = (b[i] - sum(low[i][k] * y[k] for k in range(i))) / low[i][i]
    return y


def solve_upper_from_lower(low: Matrix, y: Vector) -> Vector:
    """Solve Lᵀ x = y using the lower factor L."""
    n = len(y)
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(low[k][i] * x[k] for k in range(i + 1, n))) / low[i][i]
    return x


def inv_spd(a: Matrix) -> Matrix:
    """Inverse of a symmetric positive-definite matrix via Cholesky."""
    low = cholesky(a)
    n = len(a)
    cols = []
    for j in range(n):
        e = [1.0 if i == j else 0.0 for i in range(n)]
        cols.append(solve_upper_from_lower(low, solve_lower(low, e)))
    return transpose(cols)


def quad_inv(v: Vector, a: Matrix) -> float:
    """vᵀ a⁻¹ v for SPD a, without forming the inverse."""
    y = solve_lower(cholesky(a), v)
    return sum(t * t for t in y)


def wrap_angle(angle: float) -> float:
    """Wrap to (-pi, pi]."""
    wrapped = math.remainder(angle, 2.0 * math.pi)
    return math.pi if wrapped == -math.pi else wrapped


def all_finite(values) -> bool:
    return all(math.isfinite(v) for v in values)
