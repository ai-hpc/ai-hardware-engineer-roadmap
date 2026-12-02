/*
 * Fixed-period estimator loop for Linux (Jetson Orin Nano or any PC).
 *
 * Wakes on an absolute CLOCK_MONOTONIC schedule (no drift from sleep(period)),
 * runs one planar-EKF step on a synthetic sensor stream, and records wake-up
 * latency and execution time for every period. SCHED_FIFO and mlockall are
 * best effort: without privileges the loop still runs and the JSON summary
 * says it ran as SCHED_OTHER, so a result can never be mistaken for real-time.
 *
 *   kf_rt_linux [--period-us 5000] [--iterations 2000] [--fifo-priority 80]
 *
 * On a Jetson: compare SCHED_OTHER vs SCHED_FIFO (sudo or CAP_SYS_NICE), idle vs
 * under load (stress-ng), and the stock vs PREEMPT_RT kernel. Report p50/p99/max.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "kf_core.h"

static long long ns_of(const struct timespec *t) { return (long long)t->tv_sec * 1000000000LL + t->tv_nsec; }

static void add_ns(struct timespec *t, long long ns) {
    long long total = ns_of(t) + ns;
    t->tv_sec = (time_t)(total / 1000000000LL);
    t->tv_nsec = (long)(total % 1000000000LL);
}

static int cmp_ll(const void *a, const void *b) {
    long long x = *(const long long *)a, y = *(const long long *)b;
    return (x > y) - (x < y);
}

static long long percentile(long long *sorted, int n, double p) {
    int idx = (int)(p * (n - 1) + 0.5);
    return sorted[idx < 0 ? 0 : (idx >= n ? n - 1 : idx)];
}

int main(int argc, char **argv) {
    long long period_us = 5000;
    int iterations = 2000, priority = 80;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--period-us") == 0) period_us = atoll(argv[i + 1]);
        else if (strcmp(argv[i], "--iterations") == 0) iterations = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--fifo-priority") == 0) priority = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (period_us <= 0 || iterations <= 0) { fprintf(stderr, "bad arguments\n"); return 2; }
    long long *latency = calloc((size_t)iterations, sizeof *latency);   /* allocate before the loop */
    long long *exec = calloc((size_t)iterations, sizeof *exec);
    if (!latency || !exec) return 3;

    const char *mlock_status = mlockall(MCL_CURRENT | MCL_FUTURE) == 0 ? "ok" : strerror(errno);
    struct sched_param sp = {.sched_priority = priority};
    const char *policy = "SCHED_FIFO", *policy_error = "";
    if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0) {
        policy = "SCHED_OTHER";
        policy_error = strerror(errno);
    }

    const float dt = (float)period_us * 1e-6f;
    kf_planar_params_t p = {0.5f, 1.0f, 1e-4f, 1.7e-4f / sqrtf(dt), 0.0012f, 0.0146f, 0.10f,
                            13.8155f, 10.8276f, 13.8155f};
    const float x0[KF_N] = {0, 0, 0, 0.5f, 0, 0};
    const float p0[KF_N] = {0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 4e-4f};
    kf_planar_t f;
    kf_planar_init(&f, &p, x0, p0);

    int overruns = 0, rejected = 0;
    struct timespec next, now, after;
    clock_gettime(CLOCK_MONOTONIC, &next);
    for (int i = 0; i < iterations; ++i) {
        add_ns(&next, period_us * 1000LL);
        int rc;
        do { rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL); } while (rc == EINTR);
        clock_gettime(CLOCK_MONOTONIC, &now);
        latency[i] = ns_of(&now) - ns_of(&next);
        float t = (float)i * dt, w = 0.3f * sinf(0.5f * t), nis = 0.0f;
        kf_planar_predict(&f, dt);
        if (kf_planar_update_gyro(&f, w + 0.01f, &nis) != KF_OK) ++rejected;
        if (i % 4 == 0 && kf_planar_update_wheels(&f, 0.5f, w, &nis) != KF_OK) ++rejected;
        clock_gettime(CLOCK_MONOTONIC, &after);
        exec[i] = ns_of(&after) - ns_of(&now);
        if (latency[i] + exec[i] > period_us * 1000LL) ++overruns;
    }
    qsort(latency, (size_t)iterations, sizeof *latency, cmp_ll);
    qsort(exec, (size_t)iterations, sizeof *exec, cmp_ll);
    printf("{\"iterations\": %d, \"period_us\": %lld, \"policy\": \"%s\", \"policy_error\": \"%s\", "
           "\"mlockall\": \"%s\", \"overruns\": %d, \"rejected_updates\": %d, "
           "\"latency_us\": {\"p50\": %.3f, \"p99\": %.3f, \"max\": %.3f}, "
           "\"exec_us\": {\"p50\": %.3f, \"p99\": %.3f, \"max\": %.3f}, "
           "\"final_bias\": %.6g}\n",
           iterations, period_us, policy, policy_error, mlock_status, overruns, rejected,
           (double)percentile(latency, iterations, 0.50) / 1e3, (double)percentile(latency, iterations, 0.99) / 1e3,
           (double)latency[iterations - 1] / 1e3, (double)percentile(exec, iterations, 0.50) / 1e3,
           (double)percentile(exec, iterations, 0.99) / 1e3, (double)exec[iterations - 1] / 1e3, (double)f.x[5]);
    free(latency);
    free(exec);
    return 0;
}
