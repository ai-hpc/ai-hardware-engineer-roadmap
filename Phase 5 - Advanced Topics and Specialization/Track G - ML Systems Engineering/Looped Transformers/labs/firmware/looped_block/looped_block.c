/* Tiny looped transformer block (float32). Mirrors tiny_looped.py operation by operation. */
#include "looped_block.h"

#include <math.h>
#include <string.h>

static void matvec(const float *w, int rows, int cols, const float *x, float *y) {
    for (int r = 0; r < rows; ++r) {
        float s = 0.0f;
        for (int c = 0; c < cols; ++c) s += w[r * cols + c] * x[c];
        y[r] = s;
    }
}

static void rmsnorm(const float *x, const float *gain, int d, float *y) {
    float ss = 0.0f;
    for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)d + 1e-6f);
    for (int i = 0; i < d; ++i) y[i] = x[i] * inv * gain[i];
}

/* Causal pass over positions [0, T): keys/values of earlier positions come from this same pass. */
static void block_forward(const lb_params_t *p, const float *xs, int T, float *out, lb_workspace_t *ws) {
    const int d = p->d, hd = p->d / p->heads;
    const float scale = 1.0f / sqrtf((float)hd);
    float h[LB_MAX_D], q[LB_MAX_D], attn[LB_MAX_D], a[LB_MAX_D], x[LB_MAX_D], hidden[LB_MAX_FF], m[LB_MAX_D];
    float scores[LB_MAX_T];
    for (int t = 0; t < T; ++t) {
        memcpy(x, xs + t * d, (size_t)d * sizeof(float));
        rmsnorm(x, p->g_attn, d, h);
        matvec(p->wq, d, d, h, q);
        matvec(p->wk, d, d, h, ws->keys + t * d);
        matvec(p->wv, d, d, h, ws->values + t * d);
        memset(attn, 0, sizeof attn);
        for (int head = 0; head < p->heads; ++head) {
            const int off = head * hd;
            float mx = -INFINITY, total = 0.0f;
            for (int j = 0; j <= t; ++j) {
                float s = 0.0f;
                for (int i = 0; i < hd; ++i) s += q[off + i] * ws->keys[j * d + off + i];
                scores[j] = s * scale;
                if (scores[j] > mx) mx = scores[j];
            }
            for (int j = 0; j <= t; ++j) {
                scores[j] = expf(scores[j] - mx);
                total += scores[j];
            }
            for (int j = 0; j <= t; ++j)
                for (int i = 0; i < hd; ++i) attn[off + i] += scores[j] * ws->values[j * d + off + i] / total;
        }
        matvec(p->wo, d, d, attn, a);
        for (int i = 0; i < d; ++i) x[i] += a[i];
        rmsnorm(x, p->g_mlp, d, h);
        matvec(p->w1, p->ff, d, h, hidden);
        for (int i = 0; i < p->ff; ++i) hidden[i] = hidden[i] / (1.0f + expf(-hidden[i]));   /* SiLU */
        matvec(p->w2, d, p->ff, hidden, m);
        for (int i = 0; i < d; ++i) out[t * d + i] = x[i] + m[i];
    }
}

int lb_looped_forward(const lb_params_t *p, const float *embedded, int T, int loops, int inject,
                      int loop_norm, float tol, float *out, lb_workspace_t *ws, lb_report_t *report) {
    if (!p || p->d < 1 || p->d > LB_MAX_D || p->ff < 1 || p->ff > LB_MAX_FF || p->heads < 1 ||
        p->d % p->heads || T < 1 || T > LB_MAX_T || loops < 1 || loops > LB_MAX_LOOPS || out == embedded)
        return -1;
    const int n = T * p->d;
    memcpy(ws->state, embedded, (size_t)n * sizeof(float));
    report->loops_run = 0;
    for (int k = 0; k < loops; ++k) {
        for (int i = 0; i < n; ++i) ws->input[i] = ws->state[i] + (inject ? embedded[i] : 0.0f);
        if (loop_norm)
            for (int t = 0; t < T; ++t) rmsnorm(ws->input + t * p->d, p->g_loop, p->d, ws->input + t * p->d);
        block_forward(p, ws->input, T, out, ws);
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < n; ++i) {
            num += (out[i] - ws->state[i]) * (out[i] - ws->state[i]);
            den += ws->state[i] * ws->state[i];
        }
        report->residuals[k] = sqrtf(num) / (den > 0.0f ? sqrtf(den) : 1.0f);
        report->loops_run = k + 1;
        memcpy(ws->state, out, (size_t)n * sizeof(float));
        if (tol > 0.0f && report->residuals[k] < tol) break;
    }
    return 0;
}
