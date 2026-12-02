/* Portable float32 Kalman filter core. See kf_core.h for the contract. */
#include "kf_core.h"

#include <math.h>
#include <string.h>

#ifdef KF_USE_DOUBLE
#define KF_SIN sin
#define KF_COS cos
#define KF_SQRT sqrt
#define KF_REMAINDER remainder
#define KF_FABS fabs
#define KF_PI 3.14159265358979323846
#define KF_SMALL_ANGLE 1e-12
#define KF_R(x) x
#else
#define KF_SIN sinf
#define KF_COS cosf
#define KF_SQRT sqrtf
#define KF_REMAINDER remainderf
#define KF_FABS fabsf
#define KF_PI 3.14159265358979323846f
#define KF_SMALL_ANGLE 1e-6f
#define KF_R(x) x##f
#endif
#define N KF_N

/* ------------------------------------------------------------------ small dense helpers */

/* C[n x k] = A[n x m] * B[m x k] */
static void mat_mul(const kf_real *a, const kf_real *b, kf_real *c, int n, int m, int k) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < k; ++j) {
            kf_real s = 0.0f;
            for (int t = 0; t < m; ++t) s += a[i * m + t] * b[t * k + j];
            c[i * k + j] = s;
        }
    }
}

/* C[n x k] = A[n x m] * B[k x m]^T */
static void mat_mul_bt(const kf_real *a, const kf_real *b, kf_real *c, int n, int m, int k) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < k; ++j) {
            kf_real s = 0.0f;
            for (int t = 0; t < m; ++t) s += a[i * m + t] * b[j * m + t];
            c[i * k + j] = s;
        }
    }
}

static void symmetrize(kf_real *p) {
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            kf_real s = 0.5f * (p[i * N + j] + p[j * N + i]);
            p[i * N + j] = s;
            p[j * N + i] = s;
        }
    }
}

static int all_finite(const kf_real *v, int n) {
    for (int i = 0; i < n; ++i)
        if (!isfinite(v[i])) return 0;
    return 1;
}

/* Inverse of a symmetric positive-definite m x m matrix (m <= 3). Returns 0 on failure. */
static int inv_spd_small(const kf_real *s, kf_real *out, int m) {
    if (m == 1) {
        if (!(s[0] > 0.0f)) return 0;
        out[0] = 1.0f / s[0];
        return isfinite(out[0]);
    }
    if (m == 2) {
        kf_real det = s[0] * s[3] - s[1] * s[2];
        if (!(s[0] > 0.0f) || !(det > 0.0f)) return 0;
        out[0] = s[3] / det;
        out[1] = -s[1] / det;
        out[2] = -s[2] / det;
        out[3] = s[0] / det;
        return all_finite(out, 4);
    }
    if (m == 3) {
        kf_real c00 = s[4] * s[8] - s[5] * s[7], c01 = s[5] * s[6] - s[3] * s[8], c02 = s[3] * s[7] - s[4] * s[6];
        kf_real det = s[0] * c00 + s[1] * c01 + s[2] * c02;
        if (!(s[0] > 0.0f) || !(s[0] * s[4] - s[1] * s[3] > 0.0f) || !(det > 0.0f)) return 0;
        out[0] = c00 / det;
        out[1] = (s[2] * s[7] - s[1] * s[8]) / det;
        out[2] = (s[1] * s[5] - s[2] * s[4]) / det;
        out[3] = c01 / det;
        out[4] = (s[0] * s[8] - s[2] * s[6]) / det;
        out[5] = (s[2] * s[3] - s[0] * s[5]) / det;
        out[6] = c02 / det;
        out[7] = (s[1] * s[6] - s[0] * s[7]) / det;
        out[8] = (s[0] * s[4] - s[1] * s[3]) / det;
        return all_finite(out, 9);
    }
    return 0;
}

/*
 * Gated Joseph-form update of an N-state filter with an m-dimensional
 * measurement (m <= 3). y is the innovation z - h(x). On success dx = K y is
 * written to dx and P is replaced; on any failure nothing is modified.
 */
static kf_status_t joseph_update(kf_real *P, const kf_real *H, const kf_real *R, const kf_real *y, int m,
                                 kf_real gate, kf_real *dx, kf_real *nis_out) {
    kf_real pht[N * 3], s[9], sinv[9], k[N * 3], ikh[N * N], tmp[N * N], p1[N * N], kr[N * 3];
    mat_mul_bt(P, H, pht, N, N, m);            /* P H^T            N x m */
    mat_mul(H, pht, s, m, N, m);               /* H P H^T          m x m */
    for (int i = 0; i < m * m; ++i) s[i] += R[i];
    if (!inv_spd_small(s, sinv, m)) return KF_SINGULAR;
    kf_real nis = 0.0f;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) nis += y[i] * sinv[i * m + j] * y[j];
    if (nis_out) *nis_out = nis;
    if (!isfinite(nis)) return KF_SINGULAR;
    if (nis > gate) return KF_GATED;
    mat_mul(pht, sinv, k, N, m, m);            /* K = P H^T S^-1   N x m */
    for (int i = 0; i < N; ++i) {
        kf_real acc = 0.0f;
        for (int j = 0; j < m; ++j) acc += k[i * m + j] * y[j];
        dx[i] = acc;
    }
    mat_mul(k, H, ikh, N, m, N);               /* K H */
    for (int i = 0; i < N * N; ++i) ikh[i] = ((i / N) == (i % N) ? 1.0f : 0.0f) - ikh[i];
    mat_mul(ikh, P, tmp, N, N, N);             /* (I-KH) P */
    mat_mul_bt(tmp, ikh, p1, N, N, N);         /* (I-KH) P (I-KH)^T */
    mat_mul(k, R, kr, N, m, m);                /* K R */
    mat_mul_bt(kr, k, tmp, N, m, N);           /* K R K^T */
    for (int i = 0; i < N * N; ++i) P[i] = p1[i] + tmp[i];
    symmetrize(P);
    return KF_OK;
}

kf_real kf_wrap_angle(kf_real a) {
    kf_real w = KF_REMAINDER(a, 2.0f * KF_PI);
    return (w == -KF_PI) ? KF_PI : w;
}

/* ------------------------------------------------------------------ planar EKF */

void kf_planar_init(kf_planar_t *f, const kf_planar_params_t *p, const kf_real x0[N], const kf_real p0_diag[N]) {
    memset(f, 0, sizeof *f);
    f->p = *p;
    for (int i = 0; i < N; ++i) {
        f->x[i] = x0[i];
        f->P[i * N + i] = p0_diag[i];
    }
}

kf_status_t kf_planar_predict(kf_planar_t *f, kf_real dt) {
    if (!isfinite(dt) || !(dt > 0.0f)) return KF_BAD_ARG;
    const kf_real th = f->x[2], v = f->x[3], c = KF_COS(th), s = KF_SIN(th);
    kf_real F[N * N] = {0}, tmp[N * N], P1[N * N];
    for (int i = 0; i < N; ++i) F[i * N + i] = 1.0f;
    F[0 * N + 2] = -v * s * dt;  F[0 * N + 3] = c * dt;      /* Jacobian at the prior */
    F[1 * N + 2] = v * c * dt;   F[1 * N + 3] = s * dt;
    F[2 * N + 4] = dt;
    f->x[0] += v * c * dt;
    f->x[1] += v * s * dt;
    f->x[2] = kf_wrap_angle(th + f->x[4] * dt);
    mat_mul(F, f->P, tmp, N, N, N);
    mat_mul_bt(tmp, F, P1, N, N, N);
    P1[3 * N + 3] += f->p.sigma_a * f->p.sigma_a * dt;
    P1[4 * N + 4] += f->p.sigma_alpha * f->p.sigma_alpha * dt;
    P1[5 * N + 5] += f->p.sigma_bw * f->p.sigma_bw * dt;
    memcpy(f->P, P1, sizeof P1);
    symmetrize(f->P);
    return KF_OK;
}

static kf_status_t planar_update(kf_planar_t *f, const kf_real *z, const kf_real *H, const kf_real *R, int m,
                                 kf_real gate, kf_real *nis) {
    kf_real y[3], dx[N];
    if (!all_finite(z, m)) return KF_NON_FINITE;
    for (int i = 0; i < m; ++i) {
        kf_real hx = 0.0f;
        for (int j = 0; j < N; ++j) hx += H[i * N + j] * f->x[j];
        y[i] = z[i] - hx;
    }
    kf_status_t st = joseph_update(f->P, H, R, y, m, gate, dx, nis);
    if (st != KF_OK) return st;
    for (int i = 0; i < N; ++i) f->x[i] += dx[i];
    f->x[2] = kf_wrap_angle(f->x[2]);
    return KF_OK;
}

kf_status_t kf_planar_update_wheels(kf_planar_t *f, kf_real v, kf_real w, kf_real *nis) {
    static const kf_real H[2 * N] = {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0};
    const kf_real R[4] = {f->p.sigma_wheel_v * f->p.sigma_wheel_v, 0.0f, 0.0f, f->p.sigma_wheel_w * f->p.sigma_wheel_w};
    const kf_real z[2] = {v, w};
    return planar_update(f, z, H, R, 2, f->p.gate_wheel, nis);
}

kf_status_t kf_planar_update_gyro(kf_planar_t *f, kf_real gz, kf_real *nis) {
    static const kf_real H[N] = {0, 0, 0, 0, 1, 1};
    const kf_real R[1] = {f->p.gyro_sigma * f->p.gyro_sigma};
    return planar_update(f, &gz, H, R, 1, f->p.gate_gyro, nis);
}

kf_status_t kf_planar_update_fix(kf_planar_t *f, kf_real x, kf_real y, kf_real *nis) {
    static const kf_real H[2 * N] = {1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0};
    const kf_real s2 = f->p.sigma_fix * f->p.sigma_fix;
    const kf_real R[4] = {s2, 0.0f, 0.0f, s2};
    const kf_real z[2] = {x, y};
    return planar_update(f, z, H, R, 2, f->p.gate_fix, nis);
}

/* ------------------------------------------------------------------ quaternions */

static void q_mul(const kf_real a[4], const kf_real b[4], kf_real out[4]) {
    kf_real r[4];
    r[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    r[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    r[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    r[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
    memcpy(out, r, sizeof r);
}

static void q_normalize(kf_real q[4]) {
    kf_real n = KF_SQRT(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    kf_real sgn = (q[0] < 0.0f) ? -1.0f : 1.0f;     /* keep w >= 0, as the Python reference does */
    for (int i = 0; i < 4; ++i) q[i] = sgn * q[i] / n;
}

static void q_from_rotvec(const kf_real v[3], kf_real q[4]) {
    kf_real angle = KF_SQRT(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (angle < KF_SMALL_ANGLE) {                          /* first-order small-angle form */
        q[0] = 1.0f; q[1] = 0.5f * v[0]; q[2] = 0.5f * v[1]; q[3] = 0.5f * v[2];
        q_normalize(q);
        return;
    }
    kf_real s = KF_SIN(0.5f * angle) / angle;
    q[0] = KF_COS(0.5f * angle); q[1] = v[0] * s; q[2] = v[1] * s; q[3] = v[2] * s;
}

static void q_to_rotmat(const kf_real q[4], kf_real r[9]) {
    const kf_real w = q[0], x = q[1], y = q[2], z = q[3];
    r[0] = 1 - 2 * (y * y + z * z); r[1] = 2 * (x * y - w * z);     r[2] = 2 * (x * z + w * y);
    r[3] = 2 * (x * y + w * z);     r[4] = 1 - 2 * (x * x + z * z); r[5] = 2 * (y * z - w * x);
    r[6] = 2 * (x * z - w * y);     r[7] = 2 * (y * z + w * x);     r[8] = 1 - 2 * (x * x + y * y);
}

/* ------------------------------------------------------------------ attitude ESKF */

void kf_att_init(kf_att_t *f, const kf_att_params_t *p, const kf_real q0[4], const kf_real b0[3],
                 kf_real p_theta, kf_real p_bias) {
    memset(f, 0, sizeof *f);
    f->p = *p;
    memcpy(f->q, q0, sizeof f->q);
    q_normalize(f->q);
    memcpy(f->b, b0, sizeof f->b);
    for (int i = 0; i < 3; ++i) {
        f->P[i * N + i] = p_theta;
        f->P[(i + 3) * N + (i + 3)] = p_bias;
    }
}

kf_status_t kf_att_predict(kf_att_t *f, const kf_real gyro[3], kf_real dt) {
    if (!all_finite(gyro, 3) || !isfinite(dt) || !(dt > 0.0f)) return KF_NON_FINITE;
    kf_real phi[3], dq[4], r[9], F[N * N] = {0}, tmp[N * N], P1[N * N];
    for (int i = 0; i < 3; ++i) {
        kf_real rate = (f->p.trapezoid && f->have_last) ? KF_R(0.5) * (f->last_gyro[i] + gyro[i]) : gyro[i];
        f->last_gyro[i] = gyro[i];
        phi[i] = (rate - f->b[i]) * dt;
    }
    f->have_last = 1;
    q_from_rotvec(phi, dq);
    q_mul(f->q, dq, f->q);
    q_normalize(f->q);
    q_to_rotmat(dq, r);                             /* R(phi); the block is its transpose */
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) F[i * N + j] = r[j * 3 + i];
        F[i * N + (i + 3)] = -dt;
        F[(i + 3) * N + (i + 3)] = 1.0f;
    }
    mat_mul(F, f->P, tmp, N, N, N);
    mat_mul_bt(tmp, F, P1, N, N, N);
    for (int i = 0; i < 3; ++i) {
        P1[i * N + i] += f->p.gyro_density * f->p.gyro_density * dt;
        P1[(i + 3) * N + (i + 3)] += f->p.bias_rw * f->p.bias_rw * dt;
    }
    memcpy(f->P, P1, sizeof P1);
    symmetrize(f->P);
    return KF_OK;
}

kf_status_t kf_att_update_accel(kf_att_t *f, const kf_real acc[3], kf_real *nis) {
    if (!all_finite(acc, 3)) return KF_NON_FINITE;
    const kf_real g = f->p.gravity;
    kf_real norm = KF_SQRT(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
    if (KF_FABS(norm - g) > f->p.accel_gate) return KF_DYNAMIC;
    kf_real r[9], h[3], y[3], H[3 * N] = {0}, R[9] = {0}, dx[N];
    q_to_rotmat(f->q, r);
    for (int i = 0; i < 3; ++i) {
        h[i] = r[6 + i] * g;                        /* R^T [0, 0, g] */
        y[i] = acc[i] - h[i];
        R[i * 3 + i] = f->p.accel_sigma * f->p.accel_sigma;
    }
    /* H = [[h]x, 0] */
    H[0 * N + 1] = -h[2]; H[0 * N + 2] = h[1];
    H[1 * N + 0] = h[2];  H[1 * N + 2] = -h[0];
    H[2 * N + 0] = -h[1]; H[2 * N + 1] = h[0];
    kf_status_t st = joseph_update(f->P, H, R, y, 3, f->p.nis_gate, dx, nis);
    if (st != KF_OK) return st;
    kf_real dq[4], G[N * N] = {0}, tmp[N * N];
    q_from_rotvec(dx, dq);                          /* inject: q <- q (x) Exp(dtheta) */
    q_mul(f->q, dq, f->q);
    q_normalize(f->q);
    for (int i = 0; i < 3; ++i) f->b[i] += dx[3 + i];
    /* reset: G = blockdiag(I - [dtheta/2]x, I) */
    for (int i = 0; i < N; ++i) G[i * N + i] = 1.0f;
    G[0 * N + 1] = 0.5f * dx[2];  G[0 * N + 2] = -0.5f * dx[1];
    G[1 * N + 0] = -0.5f * dx[2]; G[1 * N + 2] = 0.5f * dx[0];
    G[2 * N + 0] = 0.5f * dx[1];  G[2 * N + 1] = -0.5f * dx[0];
    mat_mul(G, f->P, tmp, N, N, N);
    mat_mul_bt(tmp, G, f->P, N, N, N);
    symmetrize(f->P);
    return KF_OK;
}
