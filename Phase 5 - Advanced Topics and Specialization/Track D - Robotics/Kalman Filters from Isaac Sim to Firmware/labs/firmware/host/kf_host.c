/*
 * Host harness for the parity tests: reads commands on stdin, drives the C
 * core, prints results on stdout. Used by labs/test_firmware_core.py.
 *
 *   pcfg sa salpha sbw gyro_sigma swv sww sfix gate_wheel gate_gyro gate_fix
 *   pinit x0..x5 p0..p5          (initial state and diagonal covariance)
 *   pred dt | whl v w | gyr gz | fix x y | pdump
 *   acfg gyro_density bias_rw accel_sigma g accel_gate nis_gate trapezoid(0|1)
 *   ainit qw qx qy qz bx by bz p_theta p_bias
 *   apred gx gy gz dt | aacc ax ay az | adump
 *   est seq v0..v8               (format an EST frame with the firmware encoder)
 *   $KF,...*HH                   (parse a HIL frame and echo it)
 *
 * Exit status 2 on an unknown command or malformed arguments.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kf_core.h"
#include "kf_frame.h"

static int parse_floats(char *args, kf_real *out, int n) {
    for (int i = 0; i < n; ++i) {
        char *tok = strtok(i == 0 ? args : NULL, " \t\r\n");
        if (!tok) return 0;
        char *end = NULL;
        out[i] = (kf_real)strtod(tok, &end);   /* one rounding from the decimal text to kf_real */
        if (end == tok) return 0;
    }
    return strtok(NULL, " \t\r\n") == NULL;
}

static void print_floats(const char *tag, const kf_real *v, int n) {
    fputs(tag, stdout);
    for (int i = 0; i < n; ++i) printf(" %.17g", (double)v[i]);   /* exact for float and double */
    putchar('\n');
}

int main(void) {
    char line[512];
    kf_planar_t pf;
    kf_planar_params_t pp;
    kf_att_t af;
    kf_att_params_t ap;
    memset(&pf, 0, sizeof pf);
    memset(&af, 0, sizeof af);
    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == '$') {
            kf_frame_t fr;
            kf_frame_status_t st = kf_frame_parse(line, strlen(line), &fr);
            if (st != KF_FRAME_OK) {
                printf("frame ERR %d\n", (int)st);
            } else {
                printf("frame OK %u %d", (unsigned)fr.seq, (int)fr.kind);
                for (int i = 0; i < fr.count; ++i) printf(" %.9g", (double)fr.values[i]);
                putchar('\n');
            }
            continue;
        }
        char cmd[16];
        int consumed = 0;
        if (sscanf(line, "%15s%n", cmd, &consumed) != 1) continue;
        char *args = line + consumed;
        kf_real v[16], nis = 0;
        kf_status_t st;
        if (strcmp(cmd, "pcfg") == 0 && parse_floats(args, v, 10)) {
            pp = (kf_planar_params_t){v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]};
        } else if (strcmp(cmd, "pinit") == 0 && parse_floats(args, v, 12)) {
            kf_planar_init(&pf, &pp, v, v + 6);
        } else if (strcmp(cmd, "pred") == 0 && parse_floats(args, v, 1)) {
            st = kf_planar_predict(&pf, v[0]);
            if (st != KF_OK) printf("pred %d\n", (int)st);
        } else if (strcmp(cmd, "whl") == 0 && parse_floats(args, v, 2)) {
            st = kf_planar_update_wheels(&pf, v[0], v[1], &nis);
            printf("whl %d %.9g\n", (int)st, (double)nis);
        } else if (strcmp(cmd, "gyr") == 0 && parse_floats(args, v, 1)) {
            st = kf_planar_update_gyro(&pf, v[0], &nis);
            printf("gyr %d %.9g\n", (int)st, (double)nis);
        } else if (strcmp(cmd, "fix") == 0 && parse_floats(args, v, 2)) {
            st = kf_planar_update_fix(&pf, v[0], v[1], &nis);
            printf("fix %d %.9g\n", (int)st, (double)nis);
        } else if (strcmp(cmd, "pdump") == 0) {
            print_floats("state", pf.x, KF_N);
            print_floats("cov", pf.P, KF_N * KF_N);
        } else if (strcmp(cmd, "acfg") == 0 && parse_floats(args, v, 7)) {
            ap = (kf_att_params_t){v[0], v[1], v[2], v[3], v[4], v[5], v[6] != 0};
        } else if (strcmp(cmd, "ainit") == 0 && parse_floats(args, v, 9)) {
            kf_att_init(&af, &ap, v, v + 4, v[7], v[8]);
        } else if (strcmp(cmd, "apred") == 0 && parse_floats(args, v, 4)) {
            st = kf_att_predict(&af, v, v[3]);
            if (st != KF_OK) printf("apred %d\n", (int)st);
        } else if (strcmp(cmd, "aacc") == 0 && parse_floats(args, v, 3)) {
            st = kf_att_update_accel(&af, v, &nis);
            printf("aacc %d %.9g\n", (int)st, (double)nis);
        } else if (strcmp(cmd, "adump") == 0) {
            kf_real s[7] = {af.q[0], af.q[1], af.q[2], af.q[3], af.b[0], af.b[1], af.b[2]};
            print_floats("astate", s, 7);
            print_floats("acov", af.P, KF_N * KF_N);
        } else if (strcmp(cmd, "est") == 0 && parse_floats(args, v, 10)) {
            char frame[KF_FRAME_MAX_LINE + 2];
            float est[9];                       /* the wire format is float32 by design */
            for (int i = 0; i < 9; ++i) est[i] = (float)v[1 + i];
            int n = kf_frame_format_est(frame, sizeof frame, (uint16_t)v[0], est);
            if (n < 0) puts("est ERR");
            else fputs(frame, stdout);
        } else {
            fprintf(stderr, "bad command: %s", line);
            return 2;
        }
    }
    return 0;
}
