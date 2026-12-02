/*
 * Tiny looped transformer block in float32 C: the firmware twin of labs/tiny_looped.py.
 * One pre-norm block (multi-head causal attention + SiLU MLP) applied `loops` times, with
 * optional input injection and loop-boundary RMSNorm. No malloc: the caller owns all buffers.
 * The weights are read again on every loop, so the cost of a loop depends on where they live
 * (internal SRAM vs PSRAM vs flash): that is the measurement of Lecture 10.
 */
#ifndef LOOPED_BLOCK_H
#define LOOPED_BLOCK_H

#ifdef __cplusplus
extern "C" {
#endif

#define LB_MAX_D 64
#define LB_MAX_FF 256
#define LB_MAX_T 32
#define LB_MAX_LOOPS 32

typedef struct {
    int d, heads, ff;
    const float *wq, *wk, *wv, *wo;   /* d x d, row-major */
    const float *w1;                  /* ff x d */
    const float *w2;                  /* d x ff */
    const float *g_attn, *g_mlp, *g_loop;
} lb_params_t;

typedef struct {                      /* working memory, about 4 * T * d floats */
    float state[LB_MAX_T * LB_MAX_D];
    float input[LB_MAX_T * LB_MAX_D];
    float keys[LB_MAX_T * LB_MAX_D];
    float values[LB_MAX_T * LB_MAX_D];
} lb_workspace_t;

typedef struct {
    int loops_run;
    float residuals[LB_MAX_LOOPS];    /* ||h_k - h_{k-1}|| / ||h_{k-1}|| */
} lb_report_t;

/*
 * embedded: T x d inputs. out: T x d results (may not alias embedded).
 * tol > 0 stops once the relative change falls below tol. Returns 0, or -1 on bad arguments.
 */
int lb_looped_forward(const lb_params_t *p, const float *embedded, int T, int loops, int inject,
                      int loop_norm, float tol, float *out, lb_workspace_t *ws, lb_report_t *report);

#ifdef __cplusplus
}
#endif

#endif /* LOOPED_BLOCK_H */
