/*
 * Host harness for the parity test. The weights header defaults to the committed example; a test
 * selects another with -DLB_WEIGHTS_HEADER='"/absolute/path/looped_weights.h"' (a quoted include
 * would otherwise find the copy next to this file first).
 * stdin:  T loops inject loop_norm tol   then T lines of d floats
 * stdout: "loops <n>", "residuals ...", then T lines of d outputs (%.9g)
 */
#include <stdio.h>
#include <stdlib.h>

#include "looped_block.h"
#ifndef LB_WEIGHTS_HEADER
#define LB_WEIGHTS_HEADER "looped_weights.h"
#endif
#include LB_WEIGHTS_HEADER

int main(void) {
    int T, loops, inject, loop_norm;
    float tol;
    if (scanf("%d %d %d %d %f", &T, &loops, &inject, &loop_norm, &tol) != 5 || T < 1 || T > LB_MAX_T) return 2;
    static float in[LB_MAX_T * LB_MAX_D], out[LB_MAX_T * LB_MAX_D];
    static lb_workspace_t ws;
    for (int i = 0; i < T * LB_D; ++i)
        if (scanf("%f", &in[i]) != 1) return 2;
    const lb_params_t p = {LB_D, LB_HEADS, LB_FF, looped_weights_wq, looped_weights_wk, looped_weights_wv,
                           looped_weights_wo, looped_weights_w1, looped_weights_w2, looped_weights_g_attn,
                           looped_weights_g_mlp, looped_weights_g_loop};
    lb_report_t report;
    if (lb_looped_forward(&p, in, T, loops, inject, loop_norm, tol, out, &ws, &report) != 0) return 3;
    printf("loops %d\nresiduals", report.loops_run);
    for (int k = 0; k < report.loops_run; ++k) printf(" %.9g", (double)report.residuals[k]);
    putchar('\n');
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < LB_D; ++i) printf("%s%.9g", i ? " " : "", (double)out[t * LB_D + i]);
        putchar('\n');
    }
    return 0;
}
