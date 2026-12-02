/*
 * Portable float32 Kalman filter core: one source for ESP32 (ESP-IDF), Jetson
 * (Linux user space or ROS 2) and the host parity tests.
 *
 * Rules: C11, kf_real is float (build with -Wdouble-promotion), fixed-size arrays,
 * no malloc, no I/O, no globals. Every update returns a status; on any status
 * other than KF_OK the filter state is left exactly as it was.
 *
 * Planar EKF state x = [px, py, theta, v, omega, gyro_bias_z] (z-up world).
 * Attitude ESKF: nominal q (w,x,y,z body->world) and gyro bias; error state
 * [dtheta (local), dbias]; accelerometer reports specific force (+g at rest).
 * The Python references are labs/ekf_planar.py and labs/eskf_attitude.py.
 */
#ifndef KF_CORE_H
#define KF_CORE_H

#ifdef __cplusplus
extern "C" {
#endif

#define KF_N 6

/* float by default (firmware); -DKF_USE_DOUBLE builds the identical logic in double for exactness tests. */
#ifdef KF_USE_DOUBLE
typedef double kf_real;
#else
typedef float kf_real;
#endif

typedef enum {
    KF_OK = 0,
    KF_GATED = 1,       /* innovation failed the chi-square gate */
    KF_NON_FINITE = 2,  /* a measurement or argument was NaN/Inf */
    KF_DYNAMIC = 3,     /* accelerometer magnitude far from g: not a gravity reading */
    KF_BAD_ARG = 4,     /* e.g. dt <= 0 */
    KF_SINGULAR = 5     /* innovation covariance not positive definite */
} kf_status_t;

typedef struct {
    kf_real sigma_a;        /* speed random walk density, m/s^2/sqrt(Hz) */
    kf_real sigma_alpha;    /* yaw-rate random walk density, rad/s^2/sqrt(Hz) */
    kf_real sigma_bw;       /* gyro bias random walk density, rad/s^2/sqrt(Hz) */
    kf_real gyro_sigma;     /* per-sample gyro std, rad/s (density / sqrt(imu_dt)) */
    kf_real sigma_wheel_v;  /* wheel-odometry speed std, m/s */
    kf_real sigma_wheel_w;  /* wheel-odometry yaw-rate std, rad/s */
    kf_real sigma_fix;      /* position-fix std, m */
    kf_real gate_wheel;     /* chi-square(2) threshold, precomputed on the host */
    kf_real gate_gyro;      /* chi-square(1) threshold */
    kf_real gate_fix;       /* chi-square(2) threshold */
} kf_planar_params_t;

typedef struct {
    kf_real x[KF_N];
    kf_real P[KF_N * KF_N];  /* row-major */
    kf_planar_params_t p;
} kf_planar_t;

void kf_planar_init(kf_planar_t *f, const kf_planar_params_t *p, const kf_real x0[KF_N],
                    const kf_real p0_diag[KF_N]);
kf_status_t kf_planar_predict(kf_planar_t *f, kf_real dt);
kf_status_t kf_planar_update_wheels(kf_planar_t *f, kf_real v, kf_real w, kf_real *nis);
kf_status_t kf_planar_update_gyro(kf_planar_t *f, kf_real gz, kf_real *nis);
kf_status_t kf_planar_update_fix(kf_planar_t *f, kf_real x, kf_real y, kf_real *nis);

typedef struct {
    kf_real gyro_density;  /* rad/s/sqrt(Hz) */
    kf_real bias_rw;       /* rad/s^2/sqrt(Hz) */
    kf_real accel_sigma;   /* per-sample accelerometer std, m/s^2 */
    kf_real gravity;       /* m/s^2 */
    kf_real accel_gate;    /* reject when | |a| - g | exceeds this, m/s^2 */
    kf_real nis_gate;      /* chi-square(3) threshold */
    int trapezoid;         /* 1: integrate the mean of consecutive gyro samples; 0: current sample */
} kf_att_params_t;

typedef struct {
    kf_real q[4];          /* w, x, y, z; body -> world */
    kf_real b[3];          /* gyro bias, rad/s */
    kf_real P[KF_N * KF_N];
    kf_real last_gyro[3];  /* previous gyro sample, for trapezoidal integration */
    int have_last;
    kf_att_params_t p;
} kf_att_t;

void kf_att_init(kf_att_t *f, const kf_att_params_t *p, const kf_real q0[4], const kf_real b0[3],
                 kf_real p_theta, kf_real p_bias);
kf_status_t kf_att_predict(kf_att_t *f, const kf_real gyro[3], kf_real dt);
kf_status_t kf_att_update_accel(kf_att_t *f, const kf_real acc[3], kf_real *nis);

/* Wrap an angle to (-pi, pi], matching Python's math.remainder-based wrap. */
kf_real kf_wrap_angle(kf_real a);

#ifdef __cplusplus
}
#endif

#endif /* KF_CORE_H */
